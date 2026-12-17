"""Control subreddits for a trend study.

For a trend, find subreddits that behaved like the exposed ones BEFORE the trend and are not touched by it: they stand for
"what would have happened without the trend".

    exposed = find_exposed(all_names, include=["pokemongo", "silph"])        # first guess: read it and correct it by hand
    ctrl    = find_controls(posts, exposed, event_start="2016-06-01")
    plot_control_check(ctrl)                                                  # did the controls follow the exposed group?
    plot_exposed_vs_controls(posts, ctrl, "2016-03-01", "2016-10-31")         # exposed vs controls, before and during

A post counts only in its SOURCE subreddit (where it was written). The scores are the LIWC emotion scores.
"""

import re
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.dates as mdates

try:
    from .plotting import COLORS, menu_plot
except ImportError:
    from plotting import COLORS, menu_plot

EMOTION_SCORES = ["LIWC_Affect", "LIWC_Posemo", "LIWC_Negemo", "LIWC_Anx", "LIWC_Anger", "LIWC_Sad"]
BY = "SOURCE_SUBREDDIT"
MIN_COVERAGE = 0.8          # a candidate must have enough posts in 80% of the weeks where the exposed group has some


def short(name):
    """'LIWC_Anger' -> 'Anger'."""
    return name.split("_", 1)[-1]


# ---------------------------------------------------------------------------------------------
# exposed subreddits
# ---------------------------------------------------------------------------------------------
def find_exposed(names, include, exclude=()):
    """Subreddit names that contain one of the `include` words (regular expressions, case ignored), minus `exclude`.

    Only a first guess: READ the list and remove what does not belong."""
    keep = re.compile("|".join(include), re.I)
    drop = re.compile("|".join(exclude), re.I) if exclude else None
    names = pd.unique(pd.Series(names).dropna().astype(str))
    return sorted(s for s in names if keep.search(s) and not (drop and drop.search(s)))


def cluster_mates(subreddits, labels):
    """All the subreddits in the same cluster as one of `subreddits` (labels: Series subreddit -> cluster).

    Communities of the same theme are probably touched by the trend too: they are bad controls."""
    labels = labels.dropna()
    labels.index = labels.index.astype(str)
    found = labels.reindex([s for s in subreddits if s in labels.index]).dropna().unique()
    return sorted(labels.index[labels.isin(found)])


def load_cluster_sets(folder="Clusters"):
    """The subreddit clusterings found in `folder`: {name: Series subreddit -> cluster}.

    "link clusters"      : subreddit_clusters.csv, from SubredditsClusters.ipynb (who links to whom)
    "embedding clusters" : subreddit_cluster_labels.csv, from the SNAP embeddings (who posts where). Its column `theme` is the name
                           of each cluster (`Unlabeled` = no name was given); it is kept in `labels.attrs["themes"]`."""
    from pathlib import Path
    sets = {}
    for name, file in [("link clusters", "subreddit_clusters.csv"), ("embedding clusters", "subreddit_cluster_labels.csv")]:
        path = Path(folder) / file
        if not path.exists():
            continue
        table = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
        table = table.loc[~table["subreddit"].duplicated()].set_index("subreddit")
        labels = pd.to_numeric(table["cluster"]).astype("Int64")
        if "theme" in table:
            labels.attrs["themes"] = table.groupby(labels)["theme"].first().to_dict()
        sets[name] = labels
    return sets


def cluster_exclusions(exposed, cluster_sets, broad=None, min_share=0.1):
    """The subreddits that share a cluster with the exposed ones, in any clustering: they cannot be controls.

    min_share : a cluster is used only if it holds at least this share of the exposed subreddits. A stray exposed subreddit
                (a name that matched by chance) would otherwise remove a whole cluster from the candidates.
    broad     : {"link clusters": [1, 2]}: catch-all clusters that hold thousands of unrelated subreddits ("same cluster"
                means nothing there): never used.
    Prints, for each clustering, which clusters were used and how many subreddits are removed."""
    out = set()
    for name, labels in cluster_sets.items():
        found = labels.reindex([s for s in exposed if s in labels.index]).dropna()
        used = found.value_counts()
        themes = labels.attrs.get("themes", {})
        skip = set((broad or {}).get(name, [])) | set(used.index[used / max(len(found), 1) < min_share])
        mates = cluster_mates(exposed, labels.mask(labels.isin(skip)))
        out |= set(mates)
        print(f"{name}: {len(mates):,} subreddits ({100 * len(mates) / len(labels):.0f}% of the clustering) share a cluster with the exposed ones")
        for cluster, n in used.items():
            why = "  -> not used (broad)" if cluster in (broad or {}).get(name, []) else "  -> not used (few exposed subreddits)" if cluster in skip else ""
            print(f"    cluster {cluster}{' (' + themes[cluster] + ')' if cluster in themes else ''}: {n} exposed subreddits{why}")
    return out


# ---------------------------------------------------------------------------------------------
# weekly tables (shared with event_impact and event_placebo)
# ---------------------------------------------------------------------------------------------
def weeks_before(event_start, n_weeks):
    """The n complete Monday-Sunday weeks before the week of event_start (the Mondays)."""
    start = pd.Timestamp(event_start).normalize()
    return pd.date_range(end=start - pd.Timedelta(days=start.weekday() + 7), periods=n_weeks, freq="7D")


def weekly_tables(posts, weeks, scores):
    """Posts of the weeks, and for each subreddit and week: the mean of each score and the number of posts.

    Returns (posts of the period with a `sub` and a `week` column, {score: subreddit x week means}, subreddit x week counts)."""
    ts = posts["TIMESTAMP"]
    d = posts.loc[((ts >= weeks[0]) & (ts < weeks[-1] + pd.Timedelta(days=7))).to_numpy(), ["TIMESTAMP", BY, *scores]]
    d = d[d[BY].notna()].copy()
    d["sub"] = d[BY].astype(str)
    day = d["TIMESTAMP"].dt.normalize()
    d["week"] = day - pd.to_timedelta(day.dt.dayofweek, unit="D")
    g = d.groupby(["sub", "week"], observed=True)
    counts = g.size().unstack("week").reindex(columns=weeks).fillna(0)
    means = {s: g[s].mean().unstack("week").reindex(columns=weeks) for s in scores}
    return d, means, counts


def group_series(d, group, weeks, scores, min_posts):
    """Weekly mean of the scores and number of posts of a group of subreddits pooled together (weeks with few posts: NaN)."""
    g = d[d["sub"].isin(group)].groupby("week")
    n = g.size().reindex(weeks).fillna(0)
    mean = g[scores].mean().reindex(weeks)
    mean.loc[(n < min_posts).to_numpy()] = np.nan
    return mean, n


def control_series(means, counts, selected, weeks, scores, min_posts):
    """Weekly mean of the scores over the controls (each control counts equally) and their number of posts."""
    ok = counts.loc[selected] >= min_posts
    mean = pd.DataFrame({s: means[s].loc[selected].where(ok).mean(axis=0) for s in scores}).reindex(weeks)
    return mean, counts.loc[selected].sum(axis=0).reindex(weeks)


def _corr(a, b):
    a, b = pd.Series(a, dtype=float), pd.Series(b, dtype=float)
    ok = (a.notna() & b.notna()).to_numpy()
    if ok.sum() < 4 or a[ok].std() == 0 or b[ok].std() == 0:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


# ---------------------------------------------------------------------------------------------
# find the controls
# ---------------------------------------------------------------------------------------------
@dataclass
class Controls:
    """treated: exposed subreddits found in the data. selected: the controls. ranking: all the eligible candidates.
    weeks_fit / weeks_check: the weeks used to choose / to test the controls (Mondays).
    treated_series, control_series: weekly mean scores over both windows. treated_posts, control_posts: posts per week.
    diagnostics: test on the check weeks. balance: exposed vs all others vs controls before the event. params: the settings."""
    treated: list
    selected: list
    ranking: pd.DataFrame
    weeks_fit: pd.DatetimeIndex
    weeks_check: pd.DatetimeIndex
    treated_series: pd.DataFrame
    control_series: pd.DataFrame
    treated_posts: pd.Series
    control_posts: pd.Series
    diagnostics: pd.DataFrame
    balance: pd.DataFrame
    params: dict


def find_controls(posts, treated, event_start, scores=EMOTION_SCORES, n_controls=15, fit_weeks=14, check_weeks=12,
                  min_posts=10, min_posts_exposed=None, exclude=(), n_random=300):
    """Choose the subreddits whose weekly scores moved like the exposed group before the event.

    treated           : names of the exposed subreddits
    event_start       : date before which the trend must not have changed anything (e.g. the first signs of it)
    fit_weeks         : weeks used to CHOOSE the controls (the oldest ones)
    check_weeks       : the weeks just before the event, used to TEST the controls (not used to choose them)
    min_posts         : a candidate needs this many posts in a week to count that week (small samples give noisy means)
    min_posts_exposed : same for the exposed group (default min_posts). The exposed group is often small, so it can be lower
    exclude           : subreddits that cannot be controls (exposed ones, cluster mates...)
    n_random          : number of random sets of controls the chosen ones are compared with, in the test
    Candidates are ranked by the correlation of their weekly scores with the exposed group's; the `n_controls` best are averaged."""
    if fit_weeks < 6 or check_weeks < 4:
        raise ValueError("fit_weeks must be at least 6 and check_weeks at least 4.")
    min_exp = min_posts if min_posts_exposed is None else min_posts_exposed
    weeks = weeks_before(event_start, fit_weeks + check_weeks)
    wf, wc = weeks[:fit_weeks], weeks[fit_weeks:]
    if weeks[0] < posts["TIMESTAMP"].min().normalize():
        warnings.warn("The windows start before the first post of the data: the first weeks are empty.")
    d, means, counts = weekly_tables(posts, weeks, scores)

    present = [s for s in map(str, treated) if s in counts.index]
    if not present:
        raise ValueError("None of the exposed subreddits wrote a post in the weeks before the event. "
                         "Make the list longer, or move event_start later.")
    t_mean, t_n = group_series(d, present, weeks, scores, min_exp)
    t_ok = (t_n >= min_exp).to_numpy()
    need = lambda n: max(3, int(np.ceil(MIN_COVERAGE * n)))
    if t_ok[:fit_weeks].sum() < need(fit_weeks) or t_ok[fit_weeks:].sum() < need(check_weeks):
        raise ValueError(
            f"The exposed group has {min_exp}+ posts in only {t_ok[:fit_weeks].sum()}/{fit_weeks} fit weeks and "
            f"{t_ok[fit_weeks:].sum()}/{check_weeks} check weeks (posts per week: {t_n.astype(int).tolist()}). "
            "Add exposed subreddits, lower min_posts_exposed (the mean of very few posts is noisy), or use shorter windows.")

    # ---- eligible candidates: enough posts, in enough of the weeks where the exposed group is observed ----
    cand = counts.index[~counts.index.isin(set(map(str, treated)) | set(map(str, exclude)))]
    valid = counts.loc[cand] >= min_posts
    tf, tc = t_ok[:fit_weeks], t_ok[fit_weeks:]
    keep = ((valid[wf].to_numpy() & tf).sum(axis=1) >= need(tf.sum())) & ((valid[wc].to_numpy() & tc).sum(axis=1) >= need(tc.sum()))
    cand, valid = cand[keep], valid[keep]
    if len(cand) < n_controls:
        raise ValueError(f"Only {len(cand)} eligible candidates for {n_controls} controls. "
                         "Lower min_posts, or exclude fewer subreddits.")

    # ---- rank: correlation of the weekly series (the shape). level_gap is only reported (a difference in level is
    #      absorbed by the difference in differences, a difference in how the series move is not) ----
    M = {s: means[s].loc[cand].where(valid) for s in scores}
    corr = pd.DataFrame({s: M[s][wf].T.corrwith(t_mean.loc[wf, s]) for s in scores})
    level_gap = pd.DataFrame({s: (M[s][wf].mean(axis=1) - t_mean.loc[wf, s].mean()).abs() / M[s][wf].mean(axis=1).std()
                              for s in scores})
    ranking = pd.DataFrame({
        "mean_corr_fit": corr.mean(axis=1),            # a score that is constant in the weeks has no correlation: it is skipped,
        "level_gap": level_gap.mean(axis=1),           # but at least half of the scores must be defined (see below)
        "posts_per_week": counts.loc[cand, wf].where(valid[wf]).median(axis=1),
        "weeks_fit": valid[wf].sum(axis=1),
        "weeks_check": valid[wc].sum(axis=1),
    })
    ranking = ranking[(corr.notna().sum(axis=1) >= len(scores) / 2).reindex(ranking.index)].dropna(subset=["mean_corr_fit", "level_gap"])
    ranking = ranking.sort_values("mean_corr_fit", ascending=False)
    if len(ranking) < n_controls:
        raise ValueError(f"Only {len(ranking)} candidates have usable scores for {n_controls} controls (the others have scores that are "
                         "constant in the weeks, often because they write too few articles). Lower n_controls or min_posts, or exclude fewer.")
    ranking.index.name = "subreddit"
    selected = ranking.head(n_controls).index.tolist()
    if ranking.loc[selected, "level_gap"].mean() > 1.5:
        warnings.warn(f"The mean scores of the controls are far from the exposed group (gap "
                      f"{ranking.loc[selected, 'level_gap'].mean():.1f} standard deviations): look at the balance table.")
    if ranking.loc[selected, "mean_corr_fit"].mean() < 0.3:
        warnings.warn(f"The controls correlate weakly with the exposed group (mean {ranking.loc[selected, 'mean_corr_fit'].mean():.2f}): "
                      "the exposed series may be mostly noise.")
    c_mean, c_n = control_series(means, counts, selected, weeks, scores, min_posts)

    # ---- test on the check weeks, which were not used to choose the controls ----
    rng = np.random.default_rng(0)
    pool = ranking.index.to_numpy()
    rows = {}
    for s in scores:
        Mc = M[s].loc[pool, wc]
        rand = np.array([_corr(t_mean.loc[wc, s], Mc.iloc[rng.choice(len(pool), n_controls, replace=False)].mean(axis=0))
                         for _ in range(n_random)], dtype=float)
        got = _corr(t_mean.loc[wc, s], c_mean.loc[wc, s])
        rows[s] = {"corr fit weeks": _corr(t_mean.loc[wf, s], c_mean.loc[wf, s]), "corr check weeks": got,
                   "random sets: median corr": np.nanmedian(rand) if n_random else np.nan,
                   "better than % of random sets": float(np.nanmean(rand < got)) * 100 if n_random and np.isfinite(got) else np.nan}
    diagnostics = pd.DataFrame(rows).T
    diagnostics.loc["mean"] = diagnostics.mean()

    # ---- balance before the event: standardised difference of the exposed group with all the others and with the controls ----
    t_posts, c_posts, others = d[d["sub"].isin(present)], d[d["sub"].isin(selected)], d[~d["sub"].isin(present)]
    sd = lambda a, b, s: np.sqrt((a[s].var() + b[s].var()) / 2)
    balance = pd.DataFrame({s: {"exposed": t_posts[s].mean(), "all others": others[s].mean(), "controls": c_posts[s].mean(),
                                "std. diff. all others": (t_posts[s].mean() - others[s].mean()) / sd(t_posts, others, s),
                                "std. diff. controls": (t_posts[s].mean() - c_posts[s].mean()) / sd(t_posts, c_posts, s)}
                            for s in scores}).T
    balance.loc["posts per week (group total)"] = [t_n.mean(), np.nan, c_n.mean(), np.nan, np.nan]

    return Controls(present, selected, ranking, wf, wc, t_mean, c_mean, t_n, c_n, diagnostics, balance,
                    dict(event_start=str(pd.Timestamp(event_start).date()), scores=list(scores), min_posts=min_posts,
                         min_posts_exposed=min_exp, n_controls=n_controls))


# ---------------------------------------------------------------------------------------------
# plots (one score at a time, chosen in a menu on the side)
# ---------------------------------------------------------------------------------------------
def plot_control_check(ctrl):
    """Exposed group and averaged controls over the weeks used to choose the controls and the weeks used to test them.

    Each series is in standard deviations of its own fit weeks, so only the shape matters. Left of the dashed line: used for
    the choice. Right of it: not used, this is the real test."""
    scores = ctrl.params["scores"]
    full = {short(s): s for s in scores}
    weeks = ctrl.weeks_fit.append(ctrl.weeks_check)

    def draw(name, ax):
        s = full[name]
        for series, label, col in ((ctrl.treated_series[s], "exposed", COLORS[0]), (ctrl.control_series[s], "controls", COLORS[1])):
            ref = series.loc[ctrl.weeks_fit]
            ax.plot(weeks, (series - ref.mean()) / ref.std(), color=col, lw=1.3, marker="o", ms=3, label=label)
        ax.axvline(ctrl.weeks_check[0], color="k", ls="--", lw=0.8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        ax.set_title(f"{name}: correlation {ctrl.diagnostics.loc[s, 'corr fit weeks']:.2f} on the fit weeks, "
                     f"{ctrl.diagnostics.loc[s, 'corr check weeks']:.2f} on the check weeks")
        ax.set_ylabel("standard deviations of the fit weeks")
        ax.legend(fontsize=8)

    menu_plot([short(s) for s in scores], draw, "Score")


def plot_exposed_vs_controls(posts, ctrl, start, end, marks=None, peak=None):
    """Exposed group vs controls, before and after the trend: the picture that matters.

    marks: {"first appeared": date, ...} drawn as dashed lines. peak: (start, end) shaded.
    Posts per week: each group divided by its own mean before the event (1 = normal).
    Scores: difference to the own mean before the event. Two lines parallel before the trend that split during it: there is
    something to measure. Dotted line: end of the weeks used to choose and test the controls."""
    p, scores = ctrl.params, ctrl.params["scores"]
    full = {short(s): s for s in scores}
    data_last = posts["TIMESTAMP"].max().normalize() + pd.Timedelta(days=1)
    first = pd.Timestamp(start).normalize()
    weeks = pd.date_range(first - pd.Timedelta(days=first.weekday()), pd.Timestamp(end), freq="7D")
    weeks = weeks[weeks + pd.Timedelta(days=7) <= data_last]
    d, means, counts = weekly_tables(posts, weeks, scores)
    t_mean, t_n = group_series(d, ctrl.treated, weeks, scores, p["min_posts_exposed"])
    c_mean, c_n = control_series(means, counts, [s for s in ctrl.selected if s in counts.index], weeks, scores, p["min_posts"])
    t_ref, c_ref = ctrl.treated_series.mean(), ctrl.control_series.mean()
    x = weeks + pd.Timedelta(days=3.5)

    def draw(name, ax):
        if name == "posts per week":
            ax.plot(x, t_n / ctrl.treated_posts.mean(), color=COLORS[0], label="exposed")
            ax.plot(x, c_n / ctrl.control_posts.mean(), color=COLORS[1], label="controls")
            ax.set_yscale("log")
            ax.set_ylabel("posts per week (1 = mean before the event)")
        else:
            s = full[name]
            ax.plot(x, t_mean[s] - t_ref[s], color=COLORS[0], marker="o", ms=3, label="exposed")
            ax.plot(x, c_mean[s] - c_ref[s], color=COLORS[1], marker="o", ms=3, label="controls")
            ax.axhline(0, color="k", lw=0.5)
            ax.set_ylabel(f"{name}: change vs the mean before the event")
        if peak is not None:
            ax.axvspan(pd.Timestamp(peak[0]), pd.Timestamp(peak[1]), color=COLORS[4], alpha=0.2, lw=0)
        for label, date in (marks or {}).items():
            ax.axvline(pd.Timestamp(date), color="k", ls="--", lw=0.7, alpha=0.6)
        ax.axvline(ctrl.weeks_check[-1] + pd.Timedelta(days=7), color="gray", ls=":", lw=0.8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        ax.legend(fontsize=8)

    menu_plot(["posts per week"] + [short(s) for s in scores], draw, "Show", figsize=(10, 4.2))
