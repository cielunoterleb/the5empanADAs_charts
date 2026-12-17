"""Follow a trend over its whole life, not only its peak.

    tl = study_trend(posts, "Pokemon Go", first_appeared="2016-06-01", start="2016-07-01", peak_start="2016-07-06",
                     peak_end="2016-07-13", end="2016-10-31", sub_clusters=..., cluster_names=..., post_clusters=...,
                     post_cluster_names=..., scores=...)

Every week is compared with a baseline (the weeks before the trend): the volume, the types of posts, the scores, the groups of
subreddits and the subreddits. Phases: baseline | emergence (first_appeared to start) | rise (start to peak_start) | peak |
after (peak_end to end). A week belongs to the phase that contains its middle; only complete weeks are used.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

try:
    from .plotting import COLORS, section
    from .event_view import explore_event, name_clusters
except ImportError:
    from plotting import COLORS, section
    from event_view import explore_event, name_clusters

BY = "SOURCE_SUBREDDIT"
MIN_BASELINE_WEEKS = 6          # fewer baseline weeks: the normal fluctuation is unknown


@dataclass
class Timeline:
    """phases: the dates used. weeks: the weekly index. volume: posts per week and ratio to the baseline.
    tables: for each aspect (volume, post_clusters, scores, groups, subreddits), one row per item and one column per phase."""
    phases: dict
    weeks: pd.DatetimeIndex
    volume: pd.DataFrame
    tables: dict


def _phases(first, start, peak_start, peak_end, end, baseline_weeks, data_first, data_last):
    D = lambda x: pd.Timestamp(x).normalize()
    first, start, peak_start = D(first or start), D(start), D(peak_start)
    peak_end, end = D(peak_end) + pd.Timedelta(days=1), D(end) + pd.Timedelta(days=1)
    if not first <= start <= peak_start <= peak_end <= end:
        raise ValueError("dates must be in this order: first_appeared <= start <= peak_start <= peak_end <= end")
    raw = {"baseline": (first - pd.Timedelta(weeks=baseline_weeks), first), "emergence": (first, start),
           "rise": (start, peak_start), "peak": (peak_start, peak_end), "after": (peak_end, end)}
    phases = {n: (max(a, data_first), min(b, data_last)) for n, (a, b) in raw.items() if max(a, data_first) < min(b, data_last)}
    if end > data_last:
        warnings.warn(f"end ({end - pd.Timedelta(days=1):%Y-%m-%d}) is after the last post of the data: the analysis stops there.")
    missing = [n for n, (a, b) in raw.items() if b > a and n not in phases]
    if missing:
        warnings.warn(f"No data for the phase(s): {missing}.")
    if "baseline" not in phases or (phases["baseline"][1] - phases["baseline"][0]).days < 14:
        raise ValueError("Not enough data before the trend for a baseline (at least 2 weeks before first_appeared).")
    return phases


def _compare(wide, kind, masks):
    """wide: weeks x items. kind: "share", "count" or "score". Returns (value relative to the baseline, table by phase).

    score: z = (value - baseline mean) / normal weekly fluctuation. share, count: ratio to the baseline mean."""
    base = wide[masks["baseline"]]
    mean = base.mean()
    std = (base.std() if len(base) >= MIN_BASELINE_WEEKS else pd.Series(np.nan, index=wide.columns))
    std = std.clip(lower={"share": 0.002, "count": 1.0, "score": 1e-9}[kind])        # an item absent before has no fluctuation
    ref = mean.clip(lower=0.001) if kind == "share" else mean.where(mean > 0)
    if kind == "score":
        rel = (wide - mean) / std
    elif kind == "count":
        rel = (wide + 1) / (mean + 1)                                                  # +1: an item absent before stays defined
    else:
        rel = wide / ref
    cols, z = {"baseline": mean}, {}
    for p, m in masks.items():
        if p != "baseline" and m.any():
            pm = wide[m].mean()
            z[p] = (pm - mean) / std
            cols[p] = z[p] if kind == "score" else (pm + 1) / (mean + 1) if kind == "count" else pm / ref
    table = pd.DataFrame(cols)
    table["peak z"] = z.get("peak", np.nan)
    use = [p for p in ("rise", "peak", "after") if p in z] or list(z)
    table["trend z"] = pd.concat([z[p] for p in use], axis=1).mean(axis=1)
    return rel, table.loc[table["trend z"].abs().sort_values(ascending=False, na_position="last").index]


def _heatmap(rel, items, kind, title, phases, weeks):
    """One row per item, one column per week. Red = above the baseline, blue = below. Grey: baseline. Amber: peak."""
    vlim = 4.0 if kind == "score" else 1.0 if kind == "share" else 2.0
    heat = (rel[items] if kind == "score" else np.log2(rel[items].astype(float))).clip(-vlim, vlim)
    fig, ax = plt.subplots(figsize=(13, 0.27 * len(items) + 1.8))
    x0, x1 = mdates.date2num(weeks[0]), mdates.date2num(weeks[-1]) + 7
    im = ax.imshow(heat.T.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-vlim, vmax=vlim, extent=[x0, x1, len(items), 0],
                   interpolation="nearest")
    ax.set_yticks(np.arange(len(items)) + 0.5)
    ax.set_yticklabels([str(i).split("_", 1)[-1] if kind == "score" else str(i) for i in items], fontsize=8)
    for name, color in (("baseline", "gray"), ("peak", COLORS[4])):
        if name in phases:
            ax.axvspan(*map(mdates.date2num, phases[name]), color=color, alpha=0.2, lw=0)
    ax.grid(False)
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    fig.colorbar(im, ax=ax, label="z vs baseline weeks" if kind == "score" else "log2(value / baseline): +1 = twice")
    ax.set_title(title)
    fig.tight_layout()
    plt.show()


def track_event(posts, start, peak_start, peak_end, end, first_appeared=None, sub_clusters=None, cluster_names=None,
                post_clusters=None, post_cluster_names=None, scores=None, baseline_weeks=12, top_scores=12,
                top_subreddits=15, event_name="event"):
    """Follow a trend week by week, compared with the `baseline_weeks` weeks before `first_appeared` (or before `start`).

    Shows the weekly volume, one heatmap per aspect and the tables (most changed first). Dates after the last post are cut.
    sub_clusters, cluster_names: groups of subreddits and their names. post_clusters, post_cluster_names: types of posts.
    Returns a Timeline."""
    ts = posts["TIMESTAMP"]
    data_first, data_last = ts.min().normalize(), ts.max().normalize() + pd.Timedelta(days=1)
    phases = _phases(first_appeared, start, peak_start, peak_end, end, baseline_weeks, data_first, data_last)
    monday = lambda d: d - pd.Timedelta(days=d.dayofweek)
    first_day, last_excl = min(a for a, _ in phases.values()), max(b for _, b in phases.values())
    weeks = pd.date_range(monday(first_day), monday(last_excl - pd.Timedelta(days=1)), freq="7D")
    weeks = weeks[(weeks >= data_first) & (weeks + pd.Timedelta(days=7) <= data_last)]          # complete weeks only
    mid = weeks + pd.Timedelta(days=3.5)
    masks = {p: np.asarray((mid >= a) & (mid < b)) for p, (a, b) in phases.items()}
    if masks["baseline"].sum() < 2:
        raise ValueError("Fewer than 2 complete weeks in the baseline.")

    win = posts[((ts >= weeks[0]) & (ts < weeks[-1] + pd.Timedelta(days=7))).to_numpy()]
    wk = win["TIMESTAMP"].dt.normalize()
    wk = wk - pd.to_timedelta(wk.dt.dayofweek, unit="D")
    n_week = wk.value_counts().reindex(weeks, fill_value=0).astype(float)

    def counts(labels):
        c = pd.DataFrame({"w": wk.to_numpy(), "l": labels.to_numpy()}).groupby(["w", "l"]).size().unstack(fill_value=0)
        return c.reindex(weeks, fill_value=0).astype(float)

    def share_of_posts(labels):
        wide = counts(labels).div(n_week.replace(0, np.nan), axis=0)
        return wide.drop(columns="not classified", errors="ignore")

    tables, shown = {}, []                                        # shown: (title, relative values, items, kind)
    base_posts = n_week[masks["baseline"]].mean()
    volume = pd.DataFrame({"posts": n_week, "baseline": base_posts, "ratio": n_week / base_posts})
    tables["volume"] = pd.DataFrame([{"baseline posts/week": base_posts,
                                      **{p: n_week[m].mean() / base_posts for p, m in masks.items() if p != "baseline" and m.any()}}],
                                    index=["all posts"])

    if post_clusters is not None:
        wide = share_of_posts(name_clusters(post_clusters.reindex(win.index), post_cluster_names, "post cluster"))
        rel, tab = _compare(wide, "share", masks)
        tables["post_clusters"] = tab
        shown.append(("Types of posts (share of posts) vs baseline", rel, list(tab["trend z"].sort_values(ascending=False).index), "share"))

    scores = scores or [c for c in posts.columns if c.startswith(("LIWC_", "VADER_"))]
    rel, tab = _compare(win.groupby(wk)[scores].mean().reindex(weeks), "score", masks)
    tab = tab.head(top_scores)
    tables["scores"] = tab
    shown.append(("Scores vs baseline", rel, list(tab.index), "score"))

    name, cmap = win[BY].astype(str), None
    if sub_clusters is not None:
        cmap = sub_clusters.dropna()
        cmap.index = cmap.index.astype(str)
        rel, tab = _compare(share_of_posts(name_clusters(name.map(cmap), cluster_names)), "share", masks)
        tables["groups"] = tab
        shown.append(("Groups of subreddits (share of posts) vs baseline", rel, list(tab["trend z"].sort_values(ascending=False).index), "share"))

    # subreddits with the most extra posts during the trend
    trend = np.any([m for p, m in masks.items() if p != "baseline"], axis=0)
    n_base = name[wk.isin(weeks[masks["baseline"]]).to_numpy()].value_counts() / masks["baseline"].sum()
    n_trend = name[wk.isin(weeks[trend]).to_numpy()].value_counts()
    extra = (n_trend - n_base.reindex(n_trend.index, fill_value=0) * trend.sum()).sort_values(ascending=False)
    top = list(extra.head(top_subreddits).index)
    rel, tab = _compare(counts(name.where(name.isin(top))), "count", masks)
    tab["posts in the trend"], tab["extra posts"] = n_trend.reindex(tab.index), extra.reindex(tab.index)
    if cmap is not None:
        tab.insert(0, "group", name_clusters(cmap.reindex(tab.index), cluster_names))
    tab = tab.sort_values("extra posts", ascending=False)
    tables["subreddits"] = tab
    shown.append(("Subreddits with the most extra posts vs baseline", rel, list(tab.index), "count"))

    # ---- figures ----
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.plot(weeks + pd.Timedelta(days=3.5), n_week, color=COLORS[0], lw=1.4, label="posts per week")
    ax.axhline(base_posts, color="gray", ls="--", lw=1, label="baseline mean")
    for p, color in (("baseline", "gray"), ("peak", COLORS[4])):
        if p in phases:
            ax.axvspan(*phases[p], color=color, alpha=0.2, lw=0)
    ax.set(ylabel="posts per week", title=f"{event_name}: weekly volume (grey = baseline, amber = peak)")
    ax.legend(fontsize=8, loc="upper left")
    plt.show()
    for title, rel, items, kind in shown:
        _heatmap(rel, items, kind, f"{event_name}: {title}", phases, weeks)

    # ---- tables ----
    try:
        from IPython.display import display
    except ImportError:
        display = print
    section(f"{event_name}: phases used")
    display(pd.DataFrame({p: {"from": a.strftime("%Y-%m-%d"), "to": (b - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                              "weeks": int(masks[p].sum())} for p, (a, b) in phases.items()}).T)
    section("Volume: posts per week in each phase, relative to the baseline")
    display(tables["volume"].style.format({"baseline posts/week": "{:,.0f}", **{p: "{:.2f}x" for p in phases if p != "baseline"}}))
    for key, title in (("post_clusters", "Types of posts"), ("scores", "Scores (z: change in units of the normal weekly fluctuation)"),
                       ("groups", "Groups of subreddits"), ("subreddits", "Subreddits with the most extra posts")):
        if key in tables:
            kind = "score" if key == "scores" else "count" if key == "subreddits" else "share"
            fmt = {"peak z": "{:+.1f}", "trend z": "{:+.1f}", "extra posts": "{:+,.0f}", "posts in the trend": "{:,.0f}",
                   "baseline": {"share": "{:.1%}", "count": "{:.1f}", "score": "{:.3f}"}[kind],
                   **{p: "{:+.1f}" if kind == "score" else "{:.2f}x" for p in phases if p != "baseline"}}
            section(f"{title}: most changed first")
            display(tables[key].head(15).style.format(fmt, na_rep="-"))
    return Timeline(phases, weeks, volume, tables)


def study_trend(posts, name, first_appeared, start, peak_start, peak_end, end, **kwargs):
    """Everything about one trend in one call: a view of the peak (explore_event), then the whole timeline (track_event).

    kwargs: sub_clusters, cluster_names, post_clusters, post_cluster_names, scores. Returns the Timeline."""
    section(f"{name}: the peak ({pd.Timestamp(peak_start):%Y-%m-%d} to {pd.Timestamp(peak_end):%Y-%m-%d})")
    if pd.Timestamp(peak_start) > posts["TIMESTAMP"].max():
        print(f"The peak starts after the last post of the data ({posts['TIMESTAMP'].max():%Y-%m-%d}): no view of the peak.")
    else:
        explore_event(posts, peak_start, peak_end, **kwargs)
    section(f"{name}: the whole period")
    return track_event(posts, start, peak_start, peak_end, end, first_appeared, event_name=name, **kwargs)
