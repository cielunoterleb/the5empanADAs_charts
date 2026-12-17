"""Look at one event in one call: volume, scores, types of posts, groups of subreddits, subreddits.

    explore_event(posts, "2016-07-06", "2016-07-26", sub_clusters=sub_labels, cluster_names=sub_names,
                  post_clusters=post_labels, post_cluster_names=post_names)
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from .plotting import COLORS, section
except ImportError:
    from plotting import COLORS, section

BY = "SOURCE_SUBREDDIT"


def name_clusters(values, names, prefix="cluster"):
    """Replace each cluster number by its name ("cluster 3" if it has none); a missing cluster is "not classified"."""
    names = names or {}
    mapping = {u: names.get(u, u if isinstance(u, str) else f"{prefix} {int(u)}") for u in values.dropna().unique()}
    return values.map(mapping).fillna("not classified")


def _group_table(label, in_ref, in_per, ref_days, period_days, adj):
    """Posts of each group during the event, its share before and during, and the posts expected from the reference weeks."""
    ref, per = label[in_ref].value_counts(), label[in_per].value_counts()
    groups = per.index.union(ref.index)
    ref, per = ref.reindex(groups, fill_value=0), per.reindex(groups, fill_value=0)
    t = pd.DataFrame({"posts": per, "share during (%)": per / per.sum() * 100, "share before (%)": ref / ref.sum() * 100})
    t["share change (pts)"] = t["share during (%)"] - t["share before (%)"]
    t["expected"] = ref / ref_days * period_days * adj
    t["extra posts"] = t["posts"] - t["expected"]
    t["ratio"] = t["posts"] / t["expected"].where(t["expected"] > 0)
    return t


def explore_event(posts, start, end, sub_clusters=None, cluster_names=None, post_clusters=None, post_cluster_names=None,
                  scores=None, weeks_before=12, top_n=10):
    """Describe what happened between two dates (both included), compared with the `weeks_before` weeks before.

    sub_clusters, cluster_names           : Series subreddit -> cluster, and {cluster: name}
    post_clusters, post_cluster_names     : cluster of each post (Series with the index of `posts`), and {cluster: name}
    scores                                : the score columns to compare (default: all the LIWC_ and VADER_ columns)
    "Expected" posts = what the reference weeks predict for the same weekdays. Shows a figure and tables, and returns the
    tables in a dict: scores, subreddits, groups, post_types."""
    start = pd.Timestamp(start).normalize()
    end_excl = pd.Timestamp(end).normalize() + pd.Timedelta(days=1)
    period_days, ref_start = (end_excl - start).days, start - pd.Timedelta(weeks=weeks_before)
    ref_days = (start - ref_start).days
    if period_days < 1:
        raise ValueError("end must not be before start")
    ts = posts["TIMESTAMP"]
    if ref_start < ts.min().normalize() or end_excl > ts.max() + pd.Timedelta(days=1):
        warnings.warn("The reference weeks or the event go outside the data: results are partial.")
    scores = scores or [c for c in posts.columns if c.startswith(("LIWC_", "VADER_"))]
    in_ref = ((ts >= ref_start) & (ts < start)).to_numpy()
    in_per = ((ts >= start) & (ts < end_excl)).to_numpy()
    ref, per = posts[in_ref], posts[in_per]

    # ---- volume: expected level = mean of the same weekday in the reference weeks ----
    days = pd.date_range(ref_start, end_excl + pd.Timedelta(days=13), freq="D")
    window = posts[((ts >= ref_start) & (ts < days[-1] + pd.Timedelta(days=1))).to_numpy()]
    daily = window["TIMESTAMP"].dt.normalize().value_counts().reindex(days, fill_value=0).sort_index().rename("posts").to_frame()
    ref_daily = daily.loc[daily.index < start, "posts"]
    daily["expected"] = ref_daily.groupby(ref_daily.index.dayofweek).mean().reindex(daily.index.dayofweek).to_numpy()
    expected = float(daily.loc[(daily.index >= start) & (daily.index < end_excl), "expected"].sum())
    adj = expected / (len(ref) / ref_days * period_days)                      # weekday adjustment of the other expectations

    # ---- scores: z = change in units of the normal week-to-week fluctuation ----
    block = ((ref["TIMESTAMP"].dt.normalize() - ref_start).dt.days // 7).to_numpy()
    ref_std = ref[scores].groupby(block).mean().std()
    scores_info = pd.DataFrame({"reference mean": ref[scores].mean(), "event mean": per[scores].mean()})
    scores_info["change (%)"] = (scores_info["event mean"] / scores_info["reference mean"] - 1) * 100
    scores_info["z"] = (scores_info["event mean"] - scores_info["reference mean"]) / ref_std
    scores_info = scores_info.sort_values("z", ascending=False)

    # ---- subreddits, groups of subreddits, types of posts ----
    name = posts[BY].astype(str)
    n_ref, n_per = name[in_ref].value_counts(), name[in_per].value_counts()
    subs = pd.DataFrame({"posts": n_per})
    subs["expected"] = n_ref.reindex(n_per.index, fill_value=0) / ref_days * period_days * adj
    subs["extra posts"] = subs["posts"] - subs["expected"]
    subs["ratio"] = subs["posts"] / subs["expected"].where(subs["expected"] > 0)
    tables = {"scores": scores_info, "subreddits": subs.sort_values("extra posts", ascending=False), "groups": None, "post_types": None}
    if sub_clusters is not None:
        cmap = sub_clusters.dropna()
        cmap.index = cmap.index.astype(str)
        label = name_clusters(name.map(cmap), cluster_names)
        tables["groups"] = _group_table(label, in_ref, in_per, ref_days, period_days, adj).sort_values("posts", ascending=False)
        tables["subreddits"].insert(0, "cluster", name_clusters(cmap.reindex(tables["subreddits"].index), cluster_names))
    if post_clusters is not None:
        label = name_clusters(post_clusters.reindex(posts.index), post_cluster_names, "post cluster")
        tables["post_types"] = _group_table(label, in_ref, in_per, ref_days, period_days, adj).sort_values("share change (pts)", ascending=False)

    # ---- figure ----
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.2])
    ax = fig.add_subplot(gs[0, :])
    ax.plot(daily.index, daily["posts"], color=COLORS[0], lw=1.2, label="posts per day")
    ax.plot(daily.index, daily["expected"], color="gray", ls="--", lw=1, label=f"expected (previous {weeks_before} weeks, same weekdays)")
    ax.axvspan(start, end_excl, color="gray", alpha=0.15)
    ax.set(ylabel="posts per day", title=f"{len(per):,} posts during the event, {expected:,.0f} expected ({len(per) / expected * 100 - 100:+.0f}%)")
    ax.legend(fontsize=8)
    sel = scores_info.reindex(scores_info["z"].abs().nlargest(top_n).index).sort_values("z")
    ax = fig.add_subplot(gs[1, 0])
    ax.barh([s.split("_", 1)[-1] for s in sel.index], sel["z"], color=np.where(sel["z"] > 0, COLORS[3], COLORS[0]), alpha=0.85)
    ax.axvline(0, color="k", lw=0.6)
    ax.set(xlabel="z: change in units of the normal weekly fluctuation", title="Scores that changed most")
    top = tables["subreddits"].head(top_n).iloc[::-1]
    ax = fig.add_subplot(gs[1, 1])
    y = np.arange(len(top))
    ax.barh(y + 0.2, top["expected"], height=0.38, color="gray", alpha=0.6, label="expected")
    ax.barh(y - 0.2, top["posts"], height=0.38, color=COLORS[3], label="during the event")
    ax.set_yticks(y)
    ax.set_yticklabels(top.index, fontsize=8)
    ax.set(xlabel="posts", title="Subreddits with the most extra posts")
    ax.legend(fontsize=8)
    fig.suptitle(f"Event {start:%Y-%m-%d} to {pd.Timestamp(end):%Y-%m-%d}")
    fig.tight_layout()
    plt.show()

    # ---- tables ----
    try:
        from IPython.display import display
    except ImportError:
        display = print
    fmt = {"posts": "{:,.0f}", "share during (%)": "{:.1f}", "share before (%)": "{:.1f}", "share change (pts)": "{:+.1f}",
           "expected": "{:,.0f}", "extra posts": "{:+,.0f}", "ratio": "{:.1f}x"}
    section(f"Scores that rose most, compared with the {weeks_before} weeks before")
    display(scores_info.head(8).style.format({"reference mean": "{:.3f}", "event mean": "{:.3f}", "change (%)": "{:+.1f}", "z": "{:+.1f}"}))
    for key, title in (("post_types", "Types of posts, most over-represented first"), ("groups", "Groups of subreddits")):
        if tables[key] is not None:
            section(title)
            display(tables[key].style.format(fmt, na_rep="new"))
    section(f"Subreddits with the most extra posts (top {top_n})")
    display(tables["subreddits"].head(top_n).style.format(fmt, na_rep="new"))
    return tables
