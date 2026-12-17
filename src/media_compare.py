"""Compare two media (Reddit and the newspaper) around the same event.

    both = coverage_ratio({"Reddit": (reddit, reddit_mask), "HuffPost": (news_posts, news_mask)}, "2016-06-01")
    plot_compare({"Reddit": effects_reddit, "HuffPost": effects_news}, "launch month")

    timelines = {name: weekly_effect(posts, ctrl, end) for name, (posts, ctrl) in ...}      # WHEN does the effect appear?
    plot_timeline(timelines, event="2016-11-08");  onset_table(timelines, event="2016-11-08")
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from .plotting import COLORS, menu_plot
    from .event_impact import VOLUME, label, period_tables, weekly_gap
except ImportError:
    from plotting import COLORS, menu_plot
    from event_impact import VOLUME, label, period_tables, weekly_gap


def coverage_ratio(media, event_start, start, end, pre_weeks=12):
    """Share of exposed posts among all the posts of the week, divided by its mean in the `pre_weeks` before `event_start`.

    media: {name: (posts, mask)}, mask = True for the exposed posts. 1 = the level before the trend: the growth of each
    dataset does not count, so the two media can be drawn on the same axis. Returns one column per medium (weeks)."""
    t0, cols = pd.Timestamp(event_start), {}
    for name, (posts, mask) in media.items():
        week = posts["TIMESTAMP"].dt.normalize().dt.to_period("W-SUN")
        share = pd.Series(np.asarray(mask, float), index=posts.index).groupby(week.to_numpy()).mean()
        before = share.loc[(t0 - pd.Timedelta(weeks=pre_weeks)).to_period("W-SUN"):(t0 - pd.Timedelta(days=1)).to_period("W-SUN")].mean()
        cols[name] = share / before
    out = pd.DataFrame(cols).loc[pd.Timestamp(start).to_period("W-SUN"):pd.Timestamp(end).to_period("W-SUN")]
    out.index = out.index.to_timestamp()
    return out


def coverage_summary(ratio):
    """For each medium: the peak week, the peak (x the level before) and the number of weeks above half the peak."""
    peak = ratio.idxmax()
    return pd.DataFrame({"peak week": peak.dt.strftime("%Y-%m-%d"), "peak (x before)": ratio.max().round(1),
                         "weeks above half the peak": [int((ratio[c] > ratio[c].max() / 2).sum()) for c in ratio]})


def compare_table(effects_by_medium, window):
    """effect_std of each outcome in a window, one column per medium (+ the volume ratio)."""
    cols = {}
    for name, e in effects_by_medium.items():
        t = e[e["window"] == window].set_index("outcome")
        cols[name] = t["effect_std"]
        cols[f"{name}: ratio"] = t["ratio"]
    if not cols:
        return pd.DataFrame()
    out = pd.DataFrame(cols)
    out.index = [label(o) for o in out.index]
    return out.dropna(axis=1, how="all")


def plot_compare(effects_by_medium, window):
    """The effect on each score (and the volume) in one window, one colour per medium, with the 95% interval.

    The unit is the normal weekly fluctuation of each medium before the event, so the two media can be read together even
    if their scores are not computed in the same way."""
    names = list(effects_by_medium)
    if not names:
        print("No medium to compare: the weekly method did not work for any of them (see the messages of the controls cell).")
        return
    first = effects_by_medium[names[0]]
    outcomes = list(first.loc[first["window"] == window, "outcome"])
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(outcomes) + 1.4))
    for k, name in enumerate(names):
        t = effects_by_medium[name]
        t = t[t["window"] == window].set_index("outcome").reindex(outcomes)
        y = np.arange(len(outcomes)) + (k - (len(names) - 1) / 2) * 0.28
        ax.errorbar(t["effect_std"], y, xerr=[t["effect_std"] - t["ci low std"], t["ci high std"] - t["effect_std"]],
                    fmt="o", color=COLORS[k], capsize=3, label=name)
    ax.axvline(0, color="k", lw=0.7)
    ax.set_yticks(range(len(outcomes)))
    ax.set_yticklabels([label(o) for o in outcomes])
    ax.set(xlabel="change of the gap exposed - controls, in standard deviations of the pre-event gap", title=f"Effect by medium: {window}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def weekly_effect(posts, ctrl, end):
    """The gap exposed - controls of EVERY week, from the first week used to choose the controls to `end`.

    Each column (the volume and the scores) is shifted and scaled with the weeks BEFORE the event (the fit and check weeks of
    the controls): 0 = the usual gap, +2 = two standard deviations above it. Between -2 and +2 is the normal weekly noise."""
    tables = period_tables(posts, ctrl, end)
    gap = weekly_gap(tables, ctrl.treated, ctrl.selected, ctrl.params)[0]
    base = gap.loc[gap.index.isin(tables[4])]
    out = (gap - base.mean()) / base.std()
    out["baseline end"] = out.index == ctrl.weeks_check[-1]
    return out


def _outcomes(timelines):
    first = next(iter(timelines.values()))
    return [c for c in first.columns if c != "baseline end"]


def plot_timeline(timelines, event, marks=None):
    """Week by week: when does the gap move away from its usual level? Choose the outcome in the menu on the left.

    timelines: {medium: weekly_effect(...)}. event: the date of the event (red line). marks: {name: date} for other dates.
    The grey band is the normal noise (+-2 standard deviations of the weeks before the event)."""
    if not timelines:
        print("No medium to show: the weekly method did not work for any of them (see the messages of the controls cell).")
        return

    def draw(outcome, ax):
        for k, (name, t) in enumerate(timelines.items()):
            ax.plot(t.index, t[outcome], marker="o", ms=3, lw=1.2, color=COLORS[k], label=name)
        ax.axhspan(-2, 2, color="grey", alpha=0.15)
        ax.axhline(0, color="grey", lw=0.6)
        ax.axvline(pd.Timestamp(event), color="red", ls="--", lw=1.2)
        for text, date in (marks or {}).items():
            ax.axvline(pd.Timestamp(date), color="k", ls=":", lw=0.8)
            ax.text(pd.Timestamp(date), ax.get_ylim()[1], " " + text, rotation=90, va="top", fontsize=7)
        ax.set(ylabel="gap exposed - controls\n(sd of the weeks before)", title=label(outcome) + ": week by week")
        ax.legend(fontsize=8, loc="upper left")
    menu_plot({label(o): o for o in _outcomes(timelines)}, lambda name, ax: draw(next(o for o in _outcomes(timelines) if label(o) == name), ax),
              title="Outcome", figsize=(10, 4.2))


def onset_table(timelines, event, threshold=2.0, run=2):
    """For each medium and outcome: the first week (after the baseline) where the gap is beyond +-threshold for `run` weeks in
    a row, the peak week, and the first week after the peak where it is back within +-1 for `run` weeks. Weeks are counted
    from the event week (negative = before the event: the effect started before the election day)."""
    event = pd.Timestamp(event)
    rows = []
    if not timelines:
        return pd.DataFrame()
    for name, t in timelines.items():
        after = t[t.index > t.index[t["baseline end"].to_numpy()][0]] if t["baseline end"].any() else t
        for o in _outcomes(timelines):
            z = after[o].dropna()
            if z.empty:
                continue
            out, back = (z.abs() > threshold).astype(int), (z.abs() < 1).astype(int)
            first = next((z.index[i] for i in range(len(z) - run + 1) if out.iloc[i:i + run].all()), None)
            peak = z.abs().idxmax()
            end = next((z.index[i] for i in range(len(z) - run + 1) if z.index[i] > peak and back.iloc[i:i + run].all()), None)
            weeks = lambda d: np.nan if d is None else round((d - event).days / 7)
            rows.append({"medium": name, "outcome": label(o), "starts (weeks from event)": weeks(first), "peak (weeks from event)": weeks(peak),
                         "peak value (sd)": round(z[peak], 1), "back to normal (weeks from event)": weeks(end)})
    return pd.DataFrame(rows).set_index(["outcome", "medium"]).sort_index()
