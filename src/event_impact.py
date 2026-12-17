"""Measure the gap between the exposed subreddits and their controls, before and during a trend.

Needs the output of controls.find_controls.

    check   = pretrend_test(posts, ctrl)             # did the two groups drift apart BEFORE the trend?
    effects = did_effects(posts, ctrl, windows)      # how much did the gap change during the trend?
    effects_table(effects, "peak");  plot_effects(effects, "peak")

Difference in differences, written on the weekly gap between the two groups:
    gap(week) = a + sum over windows of d_w * (the week is in window w) + error
    gap = exposed - controls (scores)   or   log(posts exposed) - log(posts controls) (volume)
a = the gap before the trend, d_w = how much the gap changes in window w = the effect. For the volume, exp(d_w) is a ratio:
"1.8x more posts than the controls would predict". The standard errors allow neighbouring weeks to be alike (HAC, 4 weeks).
They are a first look: the placebo tests of event_placebo are the real test.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

try:
    from .controls import weekly_tables, group_series, control_series, short, COLORS
except ImportError:
    from controls import weekly_tables, group_series, control_series, short, COLORS

VOLUME = "posts (log ratio)"
HAC_LAGS = 4


def label(outcome):
    """Name of an outcome in the tables and plots."""
    return "posts (x controls)" if outcome == VOLUME else short(outcome)


def _ols(y, X):
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})


# ---------------------------------------------------------------------------------------------
# the weekly gap
# ---------------------------------------------------------------------------------------------
def period_tables(posts, ctrl, end):
    """Weekly tables from the first pre-event week to `end` (complete weeks only): (posts, means, counts, weeks, pre-event weeks)."""
    pre = ctrl.weeks_fit.append(ctrl.weeks_check)
    data_last = posts["TIMESTAMP"].max().normalize() + pd.Timedelta(days=1)
    weeks = pd.date_range(pre[0], pd.Timestamp(end), freq="7D")
    weeks = weeks[weeks + pd.Timedelta(days=7) <= data_last]
    return (*weekly_tables(posts, weeks, ctrl.params["scores"]), weeks, pre)


def weekly_gap(tables, treated, selected, params):
    """Weekly gap exposed - controls, from tables computed once by period_tables. Returns (gap table, exposed posts, control posts).

    Repeating the analysis (placebo, bootstrap) only changes `treated` or `selected`, so the tables are not recomputed."""
    d, means, counts, weeks, _ = tables
    scores = params["scores"]
    t_mean, t_n = group_series(d, treated, weeks, scores, params["min_posts_exposed"])
    c_mean, c_n = control_series(means, counts, [s for s in selected if s in counts.index], weeks, scores, params["min_posts"])
    gap = t_mean - c_mean
    gap[VOLUME] = np.log(t_n + 1) - np.log(c_n + 1)
    return gap, t_n, c_n


# ---------------------------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------------------------
def pretrend_test(posts, ctrl):
    """Did exposed and controls drift apart BEFORE the trend? (the parallel-trend check)

    Fits a straight line to the weekly gap over the pre-event weeks. A slope clearly different from 0 means that the groups
    were already moving apart: the effects measured afterwards cannot be trusted.
    `drift` = change of the gap over all the pre-event weeks, in standard deviations of the gap (below 1 is fine)."""
    gap, _, _ = weekly_gap(period_tables(posts, ctrl, ctrl.weeks_check[-1]), ctrl.treated, ctrl.selected, ctrl.params)
    rows = {}
    for col in gap.columns:
        y = gap[col].dropna()
        if len(y) < 8:
            continue
        x = np.asarray((y.index - y.index[0]).days / 7.0, dtype=float)
        res = _ols(y.to_numpy(), sm.add_constant(x))
        lo, hi = res.conf_int()[1]
        rows[label(col)] = {"weeks": len(y), "slope per week": res.params[1], "ci low": lo, "ci high": hi,
                            "p": res.pvalues[1], "drift (sd of the gap)": res.params[1] * (x.max() - x.min()) / y.std()}
    return pd.DataFrame(rows).T


def assign_windows(weeks, windows, pre_weeks):
    """Window of every week: 'baseline' for the pre-event weeks, then the window that contains the middle of the week."""
    mid = weeks + pd.Timedelta(days=3.5)
    phase = pd.Series(np.nan, index=weeks, dtype=object)
    phase[weeks.isin(pre_weeks)] = "baseline"
    for name, (a, b) in windows.items():
        phase[(mid >= pd.Timestamp(a)) & (mid < pd.Timestamp(b) + pd.Timedelta(days=1)) & phase.isna().to_numpy()] = name
    return phase


def effects_from_gap(gap, pre, windows, quiet=False):
    """The regression of did_effects, starting from a weekly gap table (so that it can be repeated cheaply)."""
    phase = assign_windows(gap.index, windows, pre)
    names = [n for n in windows if (phase == n).any()]
    if len(names) < len(windows) and not quiet:
        print(f"No complete week in the window(s) {[n for n in windows if n not in names]}: skipped.")
    rows = []
    for col in gap.columns:
        use = (phase.notna() & gap[col].notna()).to_numpy()
        X = pd.DataFrame({n: (phase == n).astype(float) for n in names}, index=gap.index)
        X.insert(0, "baseline", 1.0)
        X, y, ph = X[use], gap[col][use], phase[use]
        X = X.loc[:, (X != 0).any()]
        if (ph == "baseline").sum() < 8:
            continue
        res = _ols(y.to_numpy(), X.to_numpy())
        ci, sd_pre = res.conf_int(), y[(ph == "baseline").to_numpy()].std()
        for j, n in enumerate(X.columns):
            if n != "baseline":
                rows.append({"outcome": col, "window": n, "weeks": int((ph == n).sum()), "effect": res.params[j],
                             "ci low": ci[j][0], "ci high": ci[j][1], "p": res.pvalues[j],
                             "effect_std": res.params[j] / sd_pre, "ci low std": ci[j][0] / sd_pre,
                             "ci high std": ci[j][1] / sd_pre, "ratio": np.exp(res.params[j]) if col == VOLUME else np.nan})
    return pd.DataFrame(rows)


def did_effects(posts, ctrl, windows):
    """Change of the gap exposed - controls in each window, compared with the pre-event weeks.

    windows: {"name": (start date, end date)}; a week belongs to the window that contains its middle.
    One row per outcome and window: effect, 95% interval, p, `effect_std` (the effect divided by the normal weekly fluctuation
    of the gap before the trend) and, for the volume, the ratio exp(effect)."""
    tables = period_tables(posts, ctrl, max(pd.Timestamp(b) for _, b in windows.values()))
    gap, _, _ = weekly_gap(tables, ctrl.treated, ctrl.selected, ctrl.params)
    return effects_from_gap(gap, tables[-1], windows)


# ---------------------------------------------------------------------------------------------
# tables and plot
# ---------------------------------------------------------------------------------------------
def effects_table(effects, window):
    """The effects of one window: one row per outcome."""
    t = effects[effects["window"] == window].set_index("outcome")
    t.index = [label(o) for o in t.index]
    return t[["weeks", "effect", "ci low", "ci high", "p", "effect_std", "ratio"]]


def plot_effects(effects, window):
    """The effect on each score in one window, in units of the normal weekly fluctuation (95% interval).

    Right of 0: the exposed group has a higher score than the controls would predict. An interval that does not cross 0
    is a first sign of an effect (not a proof: see the placebo tests)."""
    t = effects[(effects["window"] == window) & (effects["outcome"] != VOLUME)].sort_values("effect_std")
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(t) + 1.2))
    y = np.arange(len(t))
    ax.errorbar(t["effect_std"], y, xerr=[t["effect_std"] - t["ci low std"], t["ci high std"] - t["effect_std"]],
                fmt="o", color=COLORS[0], capsize=3)
    ax.axvline(0, color="k", lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([label(o) for o in t["outcome"]])
    ax.set(xlabel="change of the gap exposed - controls, in standard deviations of the pre-event gap",
           title=f"Effect on the scores: {window}")
    fig.tight_layout()
    plt.show()
    return fig
