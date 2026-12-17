"""Is the effect real? Placebo tests, bootstrap over the controls and other settings.

Needs the output of controls.find_controls and the windows used with event_impact.did_effects.

    real = did_effects(posts, ctrl, WINDOWS)
    by_date  = placebo_dates(posts, ctrl, WINDOWS, FIRST_APPEARED, exclude=NOT_CONTROLS)   # the same method at fake dates
    by_group = placebo_groups(posts, ctrl, WINDOWS, exclude=NOT_CONTROLS)                  # ... for random groups of subreddits
    boot     = bootstrap_controls(posts, ctrl, WINDOWS)                                    # ... with other controls
    other    = robustness(posts, EXPOSED, WINDOWS, FIRST_APPEARED, SETTINGS, exclude=NOT_CONTROLS)
    placebo_summary(real, by_date);  bootstrap_summary(real, boot);  add_corrected_p(real)

The idea: if the same method finds effects as large as the real one when NOTHING happened (another date, another group,
other controls), the real effect proves nothing. Effects are compared in `effect_std` (the effect divided by the normal weekly
fluctuation of the gap before the event), so that the runs are comparable.
"""

import warnings

import numpy as np
import pandas as pd

try:
    from .controls import find_controls, COLORS
    from .event_impact import period_tables, weekly_gap, effects_from_gap, VOLUME, label
    from .plotting import menu_plot
except ImportError:
    from controls import find_controls, COLORS
    from event_impact import period_tables, weekly_gap, effects_from_gap, VOLUME, label
    from plotting import menu_plot


def _end(windows):
    return max(pd.Timestamp(b) for _, b in windows.values())


def _run(posts, c, windows):
    """Effects of a Controls object c (find_controls output), over the given windows."""
    tables = period_tables(posts, c, _end(windows))
    gap, _, _ = weekly_gap(tables, c.treated, c.selected, c.params)
    return effects_from_gap(gap, tables[-1], windows, quiet=True)


def _controls_again(posts, ctrl, event_start, exclude):
    """find_controls with the settings of `ctrl` at another date (without warnings)."""
    p = ctrl.params
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return find_controls(posts, ctrl.treated, event_start, scores=p["scores"], n_controls=p["n_controls"],
                             fit_weeks=len(ctrl.weeks_fit), check_weeks=len(ctrl.weeks_check), min_posts=p["min_posts"],
                             min_posts_exposed=p["min_posts_exposed"], exclude=exclude, n_random=10)


# ---------------------------------------------------------------------------------------------
# 1. placebo dates
# ---------------------------------------------------------------------------------------------
def placebo_dates(posts, ctrl, windows, event_start, exclude=(), direction="back", shifts=None, max_placebos=40):
    """Repeat the WHOLE analysis (choice of the controls + difference in differences) at fake dates.

    A fake date is the real one moved by k weeks, with the windows moved by the same amount; the controls are chosen again
    before each fake date. The fake windows and the fake pre-event weeks do not touch the real study period, so nothing
    happened: the effects found are the size of the noise of the method.

    direction : "back" = fake dates before the real one (needs data before the event), "forward" = after the end of the real
                period (for a trend at the start of the data), "both"
    shifts    : k in weeks (positive: back, negative: forward). Default: every 2 weeks, at most `max_placebos` of them
    Fake dates where the exposed group is too small are skipped and reported. Returns the effects of all the runs (column `shift`)."""
    event_start = pd.Timestamp(event_start)
    end = _end(windows)
    span_weeks = int(np.ceil(((end - event_start).days + 1) / 7))
    n_pre = len(ctrl.weeks_fit) + len(ctrl.weeks_check)
    data_first, data_last = posts["TIMESTAMP"].min().normalize(), posts["TIMESTAMP"].max().normalize() + pd.Timedelta(days=1)
    back = (span_weeks + 1, (event_start - data_first).days // 7 - n_pre - 1)             # smallest and largest k
    forward = (n_pre + span_weeks + 2, ((data_last - end).days - 7) // 7)                  # smallest and largest -k
    if shifts is None:
        shifts = list(range(back[0], back[1] + 1, 2)) if direction in ("back", "both") else []
        shifts += [-k for k in range(forward[0], forward[1] + 1, 2)] if direction in ("forward", "both") else []
        if len(shifts) > max_placebos:
            shifts = [shifts[i] for i in np.linspace(0, len(shifts) - 1, max_placebos).round().astype(int)]
    shifts = [k for k in shifts if k >= back[0] or (k < 0 and -k >= forward[0])]
    if not shifts:
        raise ValueError(f"No fake date fits in the data (direction='{direction}'): the data would have to start {back[0] + n_pre} "
                         f"weeks before {event_start.date()}, or go on {forward[0]} weeks after the end of the windows.")
    out, failed = [], []
    for k in shifts:
        delta = pd.Timedelta(days=7 * k)
        shifted = {n: (pd.Timestamp(a) - delta, pd.Timestamp(b) - delta) for n, (a, b) in windows.items()}
        try:
            e = _run(posts, _controls_again(posts, ctrl, event_start - delta, exclude), shifted)
        except ValueError as err:
            failed.append((k, str(err).split(".")[0]))
            continue
        out.append(e.assign(shift=k, fake_event_start=(event_start - delta).date()))
    print(f"Placebo dates: {len(out)} runs done, {len(failed)} skipped (the exposed group was too small at that date).")
    for k, why in failed[:5]:
        print(f"   shift {k} weeks: {why}")
    if not out:
        raise ValueError("No placebo run worked. Use shifts closer to the real event, or a larger exposed group.")
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------------------------
# 2. placebo groups
# ---------------------------------------------------------------------------------------------
def placebo_groups(posts, ctrl, windows, n_groups=200, exclude=(), min_weekly=0.5, min_pool=20, seed=0):
    """Same dates and same controls, but a random group of subreddits in place of the exposed one.

    The groups are drawn among the subreddits that are not exposed, not controls and not in `exclude` (pass NOT_CONTROLS) and
    that wrote at least `min_weekly` posts a week before the event. A group gets subreddits until it writes about as many posts
    a week as the exposed group did before the event, so that the noise is comparable. The trend did not touch them."""
    rng = np.random.default_rng(seed)
    tables = period_tables(posts, ctrl, _end(windows))
    counts, pre = tables[2], tables[-1]
    weekly = counts[pre].mean(axis=1)
    weekly = weekly[(weekly >= min_weekly) & ~weekly.index.isin(set(ctrl.selected) | set(ctrl.treated) | set(map(str, exclude)))]
    pool, ppw, target = list(weekly.index), weekly.to_numpy(float), float(ctrl.treated_posts.mean())
    if len(pool) < min_pool:
        raise ValueError(f"Only {len(pool)} subreddits can be used for the random groups. Lower min_weekly or min_pool, or pass a shorter `exclude`.")
    rows, sizes = [], []
    for g in range(n_groups):
        perm = rng.permutation(len(pool))
        k = int(np.searchsorted(np.cumsum(ppw[perm]), target)) + 1
        gap, _, _ = weekly_gap(tables, [pool[i] for i in perm[:k]], ctrl.selected, ctrl.params)
        rows.append(effects_from_gap(gap, pre, windows, quiet=True).assign(group=g, n_subreddits=k))
        sizes.append(k)
    print(f"Placebo groups: {n_groups} random groups of {min(sizes)} to {max(sizes)} subreddits "
          f"(the exposed group: {len(ctrl.treated)} subreddits, {target:.0f} posts a week before the event).")
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------------------------
# 3. bootstrap over the controls
# ---------------------------------------------------------------------------------------------
def bootstrap_controls(posts, ctrl, windows, n_boot=500, seed=0):
    """Does the effect depend on WHICH controls were chosen?

    Each round draws as many controls as selected, WITH replacement among the selected ones, and measures the effect again.
    The spread of the results is the uncertainty due to the choice of the controls."""
    rng = np.random.default_rng(seed)
    tables = period_tables(posts, ctrl, _end(windows))
    sel = [s for s in ctrl.selected if s in tables[2].index]
    rows = []
    for b in range(n_boot):
        gap, _, _ = weekly_gap(tables, ctrl.treated, [sel[i] for i in rng.integers(0, len(sel), len(sel))], ctrl.params)
        rows.append(effects_from_gap(gap, tables[-1], windows, quiet=True).assign(boot=b))
    return pd.concat(rows, ignore_index=True)


def leave_one_out(posts, ctrl, windows):
    """The effect with each control removed in turn. A control whose removal changes the result a lot drives it."""
    tables = period_tables(posts, ctrl, _end(windows))
    sel = [s for s in ctrl.selected if s in tables[2].index]
    rows = []
    for s in sel:
        gap, _, _ = weekly_gap(tables, ctrl.treated, [c for c in sel if c != s], ctrl.params)
        rows.append(effects_from_gap(gap, tables[-1], windows, quiet=True).assign(removed=s))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------------------------
# 4. other settings
# ---------------------------------------------------------------------------------------------
def robustness(posts, treated, windows, event_start, settings, exclude=(), base=None):
    """Repeat the whole analysis with other choices, side by side.

    settings : {"name": {changes}}; a change can be any argument of find_controls (n_controls, fit_weeks, check_weeks, min_posts,
               min_posts_exposed), `treated` (another list of exposed subreddits), `exclude`, or `windows`.
               Use {"reference": {}} to include the real run.
    base     : the arguments of the real run (default: 15 controls, 14 + 12 weeks, min_posts 10, min_posts_exposed 5)."""
    base = {**dict(n_controls=15, fit_weeks=14, check_weeks=12, min_posts=10, min_posts_exposed=5), **(base or {})}
    rows = []
    for name, change in settings.items():
        kw = {**base, **change}
        group, win, ex = kw.pop("treated", treated), kw.pop("windows", windows), kw.pop("exclude", exclude)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                c = find_controls(posts, group, event_start, exclude=ex, **kw)
            rows.append(_run(posts, c, win).assign(setting=name, n_exposed=len(c.treated), n_controls=len(c.selected)))
        except ValueError as err:
            print(f"{name}: not possible ({str(err).split('.')[0]}).")
    if not rows:
        raise ValueError("None of the settings worked.")
    return pd.concat(rows, ignore_index=True)


def robustness_table(rob, window, outcome=VOLUME):
    """One window and one outcome, one row per setting."""
    t = rob[(rob["window"] == window) & (rob["outcome"] == outcome)].set_index("setting")
    return t[["n_exposed", "n_controls", "effect", "ci low", "ci high", "p", "effect_std"] + (["ratio"] if outcome == VOLUME else [])]


# ---------------------------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------------------------
def _summary(real, dist, make_row):
    r = real.set_index(["window", "outcome"])
    rows = {(w, label(o)): make_row(g["effect_std"].dropna().to_numpy(), r.loc[(w, o), "effect_std"])
            for (w, o), g in dist.groupby(["window", "outcome"]) if (w, o) in r.index}
    out = pd.DataFrame(rows).T
    out.index.names = ["window", "outcome"]
    return out


def placebo_summary(real, placebo, alpha=0.05):
    """The real effect against the effects of the placebo runs (both in effect_std).

    `p placebo` = share of the runs with an effect at least as large (in absolute value) as the real one (two-sided; +1 on both
    sides, so never 0). Below 0.05: larger than what the method finds when nothing happens."""
    def row(x, e):
        lo, hi = np.percentile(x, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        return {"runs": len(x), "real effect": e, "placebo median": np.median(x), "placebo low": lo, "placebo high": hi,
                "p placebo": (1 + (np.abs(x) >= abs(e)).sum()) / (1 + len(x)), "real is beyond": bool(e < lo or e > hi)}
    return _summary(real, placebo, row)


def bootstrap_summary(real, boot, alpha=0.05):
    """The real effect and the 95% range of the effect over the bootstrap rounds.

    `same sign` = share of the rounds with the sign of the real effect (close to 100%: the direction does not depend on the
    controls chosen). `range excludes 0` tells if 0 is outside the range."""
    def row(x, e):
        lo, hi = np.percentile(x, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        return {"rounds": len(x), "real effect": e, "bootstrap mean": x.mean(), "range low": lo, "range high": hi,
                "same sign": float((np.sign(x) == np.sign(e)).mean()), "range excludes 0": bool(lo > 0 or hi < 0)}
    return _summary(real, boot, row)


def add_corrected_p(effects, method="fdr_bh"):
    """Add `p adjusted`: the p-values corrected for the 7 outcomes tested in each window (lecture 4).

    With 7 tests, a p below 0.05 appears by chance about one time in three. method: "fdr_bh" (Benjamini-Hochberg) or "bonferroni" (stricter)."""
    from statsmodels.stats.multitest import multipletests
    out = effects.copy()
    for idx in out.groupby("window").groups.values():
        out.loc[idx, "p adjusted"] = multipletests(out.loc[idx, "p"].to_numpy(), method=method)[1]
    return out


# ---------------------------------------------------------------------------------------------
# plots (one outcome at a time, chosen in a menu on the side)
# ---------------------------------------------------------------------------------------------
def plot_distribution(real, dist, window, what="placebo runs"):
    """Effects of the placebo (or bootstrap) runs as a histogram, and the real effect as a red line.

    If the line is in the middle of the bars, the real effect looks like noise. Far in a tail: it does not."""
    outcomes = {label(o): o for o in real[real["window"] == window]["outcome"]}
    r = real[real["window"] == window].set_index("outcome")

    def draw(name, ax):
        o = outcomes[name]
        ax.hist(dist[(dist["window"] == window) & (dist["outcome"] == o)]["effect_std"].dropna(), bins=20, color=COLORS[1], alpha=0.85)
        ax.axvline(r.loc[o, "effect_std"], color=COLORS[3], lw=2.2, label="real effect")
        ax.axvline(0, color="k", lw=0.6)
        ax.set(xlabel="effect, in standard deviations of the pre-event gap", yticks=[],
               title=f"{name}, window '{window}': real effect against the {what}")
        ax.legend(fontsize=8)

    menu_plot(list(outcomes), draw, "Outcome")


def plot_robustness(rob, window):
    """The effect (95% interval) in every setting. The result is solid if the points stay on the same side of 0, close together."""
    r = rob[rob["window"] == window]
    outcomes = {label(o): o for o in dict.fromkeys(r["outcome"])}

    def draw(name, ax):
        t = r[r["outcome"] == outcomes[name]].reset_index(drop=True)
        y = np.arange(len(t))[::-1]
        ax.errorbar(t["effect_std"], y, xerr=[t["effect_std"] - t["ci low std"], t["ci high std"] - t["effect_std"]],
                    fmt="o", color=COLORS[0], capsize=3)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels(t["setting"], fontsize=8)
        ax.set(xlabel="effect, in standard deviations of the pre-event gap", title=f"{name}, window '{window}': other settings")

    menu_plot(list(outcomes), draw, "Outcome")
