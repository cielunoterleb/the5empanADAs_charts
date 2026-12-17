"""Cluster the posts by their text scores, the scores themselves, and the subreddits by their links.

    Z = prepare_features(posts, SCORES)                 # log + z-score of the scores
    pc = cluster_posts(Z)                               # PCA, then k-means (pc.labels: cluster of each post)
    profile, summary = cluster_summary(Z, pc.labels)    # which scores characterise each cluster
    mod = cluster_scores(Z)                             # groups of scores that rise and fall together
    X, size = subreddit_features(df)                    # who each subreddit links to
    sc = cluster_subreddits(X)                          # sc.labels: cluster of each subreddit
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.sparse import csr_matrix, hstack
from scipy.spatial.distance import squareform
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize


# ---------------------------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------------------------
def score_columns(posts, prefixes=("LIWC_", "VADER_"), exclude=()):
    """Names of the score columns."""
    return [c for c in posts.columns if c.startswith(tuple(prefixes)) and c not in exclude]


def prepare_features(posts, score_cols, min_words=5, words_col="n_words", clip=5.0):
    """Posts x scores table ready for clustering (same index as `posts`).

    Dropped: posts with a missing score or fewer than `min_words` words (their scores are noise), constant scores.
    Scores that are never negative get log1p (they are right-skewed). Then every score is centred, scaled and clipped
    at +-`clip` so that a few extreme posts cannot dominate."""
    X = posts[score_cols].astype("float32")
    keep = X.notna().all(axis=1)
    if min_words and words_col in posts.columns:
        keep &= posts[words_col] >= min_words
    X = X[keep].copy()
    X = X.loc[:, X.std() > 0]
    nonneg = X.columns[X.min() >= 0]
    X[nonneg] = np.log1p(X[nonneg])
    return ((X - X.mean()) / X.std()).clip(-clip, clip)


# ---------------------------------------------------------------------------------------------
# posts (and any table of rows to cluster)
# ---------------------------------------------------------------------------------------------
@dataclass
class PostClusters:
    """labels: cluster of each row (1 = the biggest). k_table: silhouette and inertia for each k tried.
    stability: agreement between runs with different random starts (1 = identical).
    embedding: principal axes (PC1, PC2...) and cluster of a sample of rows, for plotting. explained: variance of each axis."""
    labels: pd.Series
    k: int
    k_table: pd.DataFrame
    stability: float
    embedding: pd.DataFrame
    explained: np.ndarray


def cluster_posts(Z, k=None, k_range=range(3, 13), n_pcs=20, sample=30000, n_runs=5, seed=0):
    """PCA on the scores, then k-means on the principal axes.

    k      : number of clusters. None = the k of `k_range` with the best silhouette (computed on a sample)
    sample : number of rows used to fit the PCA and to choose k (all rows then get a cluster)"""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z), size=min(sample, len(Z)), replace=False)
    pca = PCA(n_components=min(n_pcs, Z.shape[1]), random_state=seed).fit(Z.to_numpy()[idx])
    P = pca.transform(Z.to_numpy())
    Ps = P[idx]
    sil_idx = rng.choice(len(Ps), size=min(5000, len(Ps)), replace=False)

    rows = []
    for kk in k_range:
        km = MiniBatchKMeans(kk, n_init=5, batch_size=4096, random_state=seed).fit(Ps)
        rows.append({"k": kk, "silhouette": silhouette_score(Ps[sil_idx], km.labels_[sil_idx]), "inertia": km.inertia_})
    k_table = pd.DataFrame(rows).set_index("k")
    k = int(k_table["silhouette"].idxmax()) if k is None else k

    km = MiniBatchKMeans(k, n_init=10, batch_size=10000, random_state=seed).fit(P)
    renum = {old: new + 1 for new, old in enumerate(pd.Series(km.labels_).value_counts().index)}      # 1 = biggest
    labels = pd.Series(km.labels_, index=Z.index, name="cluster").map(renum)

    runs = [MiniBatchKMeans(k, n_init=1, batch_size=4096, random_state=seed + 1 + r).fit(Ps).labels_ for r in range(n_runs)]
    stability = np.mean([adjusted_rand_score(runs[i], runs[j]) for i in range(n_runs) for j in range(i + 1, n_runs)])

    emb_idx = rng.choice(len(Z), size=min(10000, len(Z)), replace=False)
    embedding = pd.DataFrame(P[emb_idx], columns=[f"PC{i + 1}" for i in range(P.shape[1])])
    embedding["cluster"] = labels.to_numpy()[emb_idx]
    return PostClusters(labels, k, k_table, float(stability), embedding, pca.explained_variance_ratio_)


def cluster_summary(Z, labels, n=5, unit="posts"):
    """What characterises each cluster.

    profile: cluster x score table of the mean z-score (0 = average, +1 = one standard deviation above).
    summary: one row per cluster, with its size and its `n` highest and lowest scores."""
    profile = Z.groupby(labels.reindex(Z.index)).mean()
    sizes = labels.value_counts().sort_index()
    short = lambda s: s.split("_", 1)[-1]
    rows = [{"cluster": c, unit: sizes[c], "share (%)": sizes[c] / sizes.sum() * 100,
             "higher": ", ".join(f"{short(k)} ({v:+.1f})" for k, v in row.nlargest(n).items()),
             "lower": ", ".join(f"{short(k)} ({v:+.1f})" for k, v in row.nsmallest(n).items())}
            for c, row in profile.iterrows()]
    return profile, pd.DataFrame(rows).set_index("cluster")


def cluster_members_table(labels, size, n=10):
    """One row per cluster: its number of members and the biggest ones (this is how you name the clusters)."""
    rows = [{"cluster": c, "subreddits": len(subs),
             "biggest subreddits (posts)": ", ".join(f"{s} ({int(v):,})" for s, v in size.reindex(subs.index).nlargest(n).items())}
            for c, subs in labels.groupby(labels)]
    return pd.DataFrame(rows).set_index("cluster")


# ---------------------------------------------------------------------------------------------
# scores (groups of scores that rise and fall together)
# ---------------------------------------------------------------------------------------------
@dataclass
class ScoreModules:
    """modules: module of each score. linkage, features: for the dendrogram. corr: Spearman correlation, ordered."""
    modules: pd.Series
    linkage: np.ndarray
    features: list
    corr: pd.DataFrame
    n_modules: int


def cluster_scores(Z, n_modules=8, method="average", signed=True, sample=100000, seed=0):
    """Hierarchical clustering of the scores with the correlation between them.

    signed: True = scores that move in opposite directions go to different modules (distance 1 - r)."""
    corr = Z.sample(min(sample, len(Z)), random_state=seed).rank().corr()          # Pearson on ranks = Spearman
    dist = 1 - corr if signed else 1 - corr.abs()
    d = ((dist + dist.T) / 2).clip(lower=0).to_numpy().copy()
    np.fill_diagonal(d, 0)
    link = hierarchy.linkage(squareform(d, checks=False), method=method)
    raw = hierarchy.fcluster(link, t=n_modules, criterion="maxclust")
    leaves = hierarchy.leaves_list(link)
    renum = {old: new + 1 for new, old in enumerate(dict.fromkeys(raw[leaves]))}      # numbered along the dendrogram
    modules = pd.Series(raw, index=Z.columns, name="module").map(renum)
    ordered = list(Z.columns[leaves])
    return ScoreModules(modules, link, list(Z.columns), corr.loc[ordered, ordered], int(modules.nunique()))


def module_table(mod):
    """One row per module: its scores."""
    return (mod.modules.reset_index().rename(columns={"index": "score"})
               .groupby("module")["score"].agg(n="size", scores=lambda s: ", ".join(x.split("_", 1)[-1] for x in s)))


def module_scores(Z, mod):
    """Score of each post for each module (mean z-score of its scores). Columns: theme_1, theme_2..."""
    return pd.DataFrame({f"theme_{m}": Z[list(f.index)].mean(axis=1) for m, f in mod.modules.groupby(mod.modules)})


# ---------------------------------------------------------------------------------------------
# subreddits (by the links they send and receive)
# ---------------------------------------------------------------------------------------------
def subreddit_features(df, min_links=30, n_dims=15, n_context=2000, weighting="tfidf", drop_first=True):
    """Who each subreddit links to and who links to it, reduced to `n_dims` axes. Returns (table, links per subreddit).

    Two subreddits that link to (or are linked from) the same communities get similar rows.
    df        : one row per link (SOURCE_SUBREDDIT, TARGET_SUBREDDIT)
    min_links : subreddits with fewer links are dropped
    weighting : "tfidf" = links to a community that everybody links to count for less; "log" = log(1 + links)
    drop_first: remove the first axis, which mostly measures how popular a subreddit is"""
    pairs = df[["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT"]].astype(str)
    n_links = pd.concat([pairs["SOURCE_SUBREDDIT"], pairs["TARGET_SUBREDDIT"]]).value_counts()
    size = n_links[n_links >= min_links]
    subs = size.index
    out = pairs[pairs["SOURCE_SUBREDDIT"].isin(subs)].set_axis(["sub", "other"], axis=1)
    inc = pairs[pairs["TARGET_SUBREDDIT"].isin(subs)].set_axis(["other", "sub"], axis=1)
    context = pd.concat([out["other"], inc["other"]]).value_counts().index[:n_context]      # the most linked communities

    def sparse(p):
        c = p[p["other"].isin(context)].groupby(["sub", "other"]).size()
        r, k = subs.get_indexer(c.index.get_level_values(0)), context.get_indexer(c.index.get_level_values(1))
        return csr_matrix((c.to_numpy(float), (r, k)), shape=(len(subs), len(context)))

    X = hstack([sparse(out), sparse(inc)]).tocsr()
    if weighting == "tfidf":
        X = TfidfTransformer(sublinear_tf=True).fit_transform(X)
    elif weighting == "log":
        X.data = np.log1p(X.data)
        X = normalize(X)
    else:
        raise ValueError("weighting must be 'tfidf' or 'log'")
    n_dims = min(n_dims, X.shape[1] - 1)
    Y = TruncatedSVD(n_dims + int(drop_first), random_state=0).fit_transform(X)[:, int(drop_first):]
    L = pd.DataFrame(Y, index=subs, columns=[f"LINK_svd{i + 1}" for i in range(n_dims)])
    L = (L - L.mean()).dropna()
    return L, size.reindex(L.index)


def cluster_subreddits(X, k=None, k_range=range(3, 13), n_pcs=15, seed=0):
    """K-means on the principal axes of the table of subreddit_features. Returns a PostClusters (.labels: by subreddit)."""
    return cluster_posts(X, k=k, k_range=k_range, n_pcs=n_pcs, sample=len(X), seed=seed)


def check_groups(labels, groups):
    """Do subreddits that obviously belong together land in the same cluster?

    groups: {name: [subreddits]} that YOU know are one group (e.g. the NFL teams).
    Returns for each group how many were found, the cluster most of them are in, and the share in that cluster."""
    rows = []
    for name, subs in groups.items():
        found = [s for s in subs if s in labels.index and pd.notna(labels[s])]
        counts = labels[found].value_counts() if found else None
        rows.append({"group": name, "found": f"{len(found)}/{len(subs)}" if found else 0,
                     "main cluster": counts.index[0] if found else np.nan,
                     "share in it (%)": counts.iloc[0] / len(found) * 100 if found else np.nan})
    return pd.DataFrame(rows).set_index("group")
