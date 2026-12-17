"""Difference in differences for an exposed group that is TOO SMALL for the weekly method (less than ~3 posts a week).

The weekly method (find_controls + did_effects) needs a few exposed posts every week before the event. When there are not
enough (a newspaper that rarely talks about the topic before it is news), we compare ARTICLES instead of weeks:

    1. in each period (before the event, during a window) the mean score of the exposed articles is compared with the mean
       score of the other articles of THE SAME SECTIONS (the others are re-weighted so that they have the sections of the exposed);
    2. the effect = (difference during the window) - (difference before the event);
    3. interval: bootstrap of the exposed articles. Placebo: "twins" = random articles of the same section and week.

    effects = sparse_did(posts, mask, pre=("2015-12-01", "2016-07-05"), windows=WINDOWS, scores=SCORES)
    fake    = sparse_placebo(posts, mask, pre, WINDOWS, SCORES)
    sparse_summary(effects, fake)

The effect is in standard deviations of the score of the other articles (not the unit of the weekly method: do not mix them).
"""

import numpy as np
import pandas as pd

VOLUME = "articles (share of all articles)"


def _rows(ts, a, b):
    return ((ts >= pd.Timestamp(a)) & (ts < pd.Timestamp(b) + pd.Timedelta(days=1))).to_numpy()


def _matched_mean(others, weights, scores):
    """Mean of each score over the other articles, with the section weights of the exposed articles."""
    m = others.groupby("section")[scores].mean()
    w = weights.reindex(m.index).fillna(0)
    return (m.mul(w, axis=0).sum() / w.sum()) if w.sum() > 0 else pd.Series(np.nan, index=scores)


def sparse_did(posts, mask, pre, windows, scores, section_col="category", n_boot=1000, seed=0):
    """Effect of the event on the scores and on the volume of an exposed group of articles.

    pre: (start, end) of the weeks before the event. windows: {name: (start, end)}. mask: True for the exposed articles."""
    rng = np.random.default_rng(seed)
    d = posts[["TIMESTAMP", section_col, *scores]].rename(columns={section_col: "section"}).copy()
    d["exposed"] = np.asarray(mask, bool)
    in_pre = _rows(d["TIMESTAMP"], *pre)
    sd = d.loc[in_pre & ~d["exposed"].to_numpy(), scores].std()
    rows = []
    for name, (a, b) in windows.items():
        in_w = _rows(d["TIMESTAMP"], a, b)
        e_pre, e_w = d[in_pre & d["exposed"].to_numpy()], d[in_w & d["exposed"].to_numpy()]
        if len(e_pre) < 5 or len(e_w) < 5:
            continue
        weights = pd.concat([e_pre, e_w])["section"].value_counts(normalize=True)
        ref_pre = _matched_mean(d[in_pre & ~d["exposed"].to_numpy()], weights, scores)
        ref_w = _matched_mean(d[in_w & ~d["exposed"].to_numpy()], weights, scores)
        real = (e_w[scores].mean() - ref_w) - (e_pre[scores].mean() - ref_pre)
        boot = np.empty((n_boot, len(scores)))
        for k in range(n_boot):
            boot[k] = ((e_w[scores].iloc[rng.integers(0, len(e_w), len(e_w))].mean() - ref_w)
                       - (e_pre[scores].iloc[rng.integers(0, len(e_pre), len(e_pre))].mean() - ref_pre)).to_numpy() if n_boot else np.nan
        for j, s in enumerate(scores):
            lo, hi = np.nanpercentile(boot[:, j], [2.5, 97.5]) if n_boot else (np.nan, np.nan)
            p = min(1.0, 2 * min((boot[:, j] <= 0).mean(), (boot[:, j] >= 0).mean())) if n_boot else np.nan
            rows.append({"outcome": s, "window": name, "n pre": len(e_pre), "n window": len(e_w), "effect": real[s], "ci low": lo,
                         "ci high": hi, "p": p, "effect_sd": real[s] / sd[s], "ci low sd": lo / sd[s], "ci high sd": hi / sd[s], "ratio": np.nan})
        # volume: share of the articles that are exposed, during the window / before the event (Poisson noise on the counts)
        n_pre, n_w = in_pre.sum(), in_w.sum()
        share = lambda k, n: k / n
        ratio = share(len(e_w), n_w) / share(len(e_pre), n_pre)
        sim = (rng.poisson(len(e_w), n_boot) / n_w) / np.maximum(rng.poisson(len(e_pre), n_boot) / n_pre, 1e-12) if n_boot else np.array([np.nan])
        lo, hi = np.nanpercentile(np.log(np.maximum(sim, 1e-12)), [2.5, 97.5]) if n_boot else (np.nan, np.nan)
        rows.append({"outcome": VOLUME, "window": name, "n pre": len(e_pre), "n window": len(e_w), "effect": np.log(ratio), "ci low": lo,
                     "ci high": hi, "p": np.nan, "effect_sd": np.nan, "ci low sd": np.nan, "ci high sd": np.nan, "ratio": ratio})
    cols = ["outcome", "window", "n pre", "n window", "effect", "ci low", "ci high", "p", "effect_sd", "ci low sd", "ci high sd", "ratio"]
    return pd.DataFrame(rows, columns=cols)


def sparse_placebo(posts, mask, pre, windows, scores, section_col="category", n=300, seed=0):
    """The same analysis for "twins": each exposed article is replaced by a random other article of the same section and
    week. The twins are not about the event, so their effects show the noise of the method. Returns one row per draw and outcome."""
    rng = np.random.default_rng(seed)
    mask = np.asarray(mask, bool)
    start, end = pd.Timestamp(pre[0]), max(pd.Timestamp(b) for _, b in windows.values())
    d = posts.loc[~mask & (posts["TIMESTAMP"] >= start).to_numpy() & (posts["TIMESTAMP"] <= end + pd.Timedelta(days=1)).to_numpy()].copy()
    e = posts.loc[mask & (posts["TIMESTAMP"] >= start).to_numpy() & (posts["TIMESTAMP"] <= end + pd.Timedelta(days=1)).to_numpy()]
    week = lambda t: t["TIMESTAMP"].dt.to_period("W").astype(str)
    pool = d.groupby([d[section_col], week(d)]).indices                    # (section, week) -> positions among the other articles
    keys = list(zip(e[section_col], week(e)))
    keys = [k for k in keys if k in pool]
    rows = []
    for g in range(n):
        pick = np.zeros(len(d), bool)
        pick[[rng.choice(pool[k]) for k in keys]] = True
        r = sparse_did(d, pick, pre, windows, scores, section_col, n_boot=0)
        rows.append(r.assign(draw=g))
    return pd.concat(rows, ignore_index=True)


def sparse_summary(real, fake):
    """For each window and outcome: the real effect, the range of the placebo effects, and p placebo (the share of twins
    with an effect at least as large in absolute value, counting the real one)."""
    out = []
    for (w, o), r in real.groupby(["window", "outcome"]):
        col = "effect" if o == VOLUME else "effect_sd"
        f = fake[(fake["window"] == w) & (fake["outcome"] == o)][col].dropna()
        out.append({"window": w, "outcome": o, "real effect": r[col].iloc[0], "placebo low": f.quantile(0.025) if len(f) else np.nan,
                    "placebo high": f.quantile(0.975) if len(f) else np.nan, "runs": len(f),
                    "p placebo": (1 + (f.abs() >= abs(r[col].iloc[0])).sum()) / (1 + len(f)) if len(f) else np.nan})
    return pd.DataFrame(out).set_index(["window", "outcome"])


def plot_sparse(effects, window):
    """The effect on each score in one window (95% interval), in standard deviations of the score of the other articles."""
    import matplotlib.pyplot as plt
    t = effects[(effects["window"] == window) & (effects["outcome"] != VOLUME)].sort_values("effect_sd")
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(t) + 1.2))
    y = np.arange(len(t))
    ax.errorbar(t["effect_sd"], y, xerr=[t["effect_sd"] - t["ci low sd"], t["ci high sd"] - t["effect_sd"]], fmt="o", capsize=3)
    ax.axvline(0, color="k", lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([o.replace("LIWC_", "") for o in t["outcome"]])
    ax.set(xlabel="change of (exposed - other articles of the same sections), in standard deviations", title=f"Effect on the scores: {window}")
    fig.tight_layout()
    plt.show()
