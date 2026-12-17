"""One event, two media (Reddit and HuffPost): does it change something, how much, and who reacts first?

    ev = Event("Pokemon Go", first="2016-06-01", start="2016-07-06", peak_start="2016-07-06", peak_end="2016-07-13", end="2016-10-31",
               windows={"event": ("2016-07-06", "2016-08-08"), "after": ("2016-08-09", "2016-10-31")},
               reddit_words=["pokemon", "silph"], news_words=["pok[eé]mon", "nintendo"])
    reddit, news = run_event(ev, posts, news_articles, cluster_sets)       # exposed group, controls, effects, tests, start
    show_event(ev, reddit, news)                                           # table, curve, tone, verdict

The question is answered the same way for the two media:
  - Reddit: exposed = the communities about the event; HuffPost: the articles that mention it (or a section of the site);
  - controls = communities / sections that behaved like the exposed group before the event and are not touched by it;
  - effect = change of the weekly gap exposed - controls during a window, compared with the weeks before (difference in differences);
  - MAIN outcomes = the volume and the six emotion scores: significant if the p-value corrected for these 7 (Benjamini-Hochberg) AND the
    placebo p-value (fake dates) are below 0.05. EXPLORATORY outcomes = the other LIWC scores, the length of the text and (Reddit) VADER and
    the sign of the link: corrected among themselves, no placebo: to be read as leads, not as proofs;
  - start = first week where the gap is more than 2 standard deviations above its usual level, two weeks in a row.
If a medium has too few exposed posts before the event, HuffPost falls back on a comparison of the articles themselves (sparse_did.py).
"""

import contextlib
import io
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from .plotting import COLORS, section, menu_plot
    from .controls import EMOTION_SCORES, find_exposed, find_controls, cluster_exclusions
    from .event_impact import VOLUME, did_effects, label, period_tables, weekly_gap
    from .event_placebo import placebo_dates, placebo_summary, add_corrected_p
    from .newspaper import news_posts, score_coverage
    from .sparse_did import sparse_did, sparse_placebo, sparse_summary, VOLUME as SPARSE_VOLUME
except ImportError:
    from plotting import COLORS, section, menu_plot
    from controls import EMOTION_SCORES, find_exposed, find_controls, cluster_exclusions
    from event_impact import VOLUME, did_effects, label, period_tables, weekly_gap
    from event_placebo import placebo_dates, placebo_summary, add_corrected_p
    from newspaper import news_posts, score_coverage
    from sparse_did import sparse_did, sparse_placebo, sparse_summary, VOLUME as SPARSE_VOLUME

ALPHA = 0.05
GROUP = "EXPOSED_ARTICLES"          # name of the unit that pools the exposed articles of HuffPost
PRIMARY = [VOLUME, *EMOTION_SCORES]
EXTRAS = {"X_length": "n_words", "X_vader": "VADER_compound", "X_link": "LINK_SENTIMENT"}      # new name: column of the data (if it exists)
SPREAD = "links to the event from the rest of Reddit"
VOLUME_MENU = "posts (x usual, log scale)"


@dataclass
class Event:
    """first: the weeks before it choose and test the controls. start: the event. windows: where the effect is measured."""
    name: str
    first: str
    start: str
    peak_start: str
    peak_end: str
    end: str
    windows: dict
    reddit_words: list
    reddit_remove: list = field(default_factory=list)       # names found by the words that are not about the event
    reddit_add: list = field(default_factory=list)          # communities about the event that the words missed
    news_words: list = None                                 # HuffPost: articles that mention one of these (regular expressions)
    news_sections: list = None                              # HuffPost: or a whole section of the site
    news_exclude: list = field(default_factory=list)        # sections that cannot be controls
    fit_weeks: int = 14
    check_weeks: int = 12
    direction: str = "back"                                 # fake dates before the event ("back") or after ("forward")
    reddit_params: dict = field(default_factory=dict)
    news_params: dict = field(default_factory=dict)
    broad: dict = field(default_factory=lambda: {"link clusters": [1]})


@dataclass
class Medium:
    """What was found in one medium. method: "weekly" (controls), "articles" (HuffPost fallback) or "none" (not measurable)."""
    name: str
    method: str = "none"
    message: str = ""
    exposed: list = field(default_factory=list)
    controls: list = field(default_factory=list)
    effects: pd.DataFrame = None
    timeline: pd.DataFrame = None            # weekly gap of every outcome, in sd of the weeks before the event
    ratio: pd.Series = None                  # weekly volume as a multiple of its usual level (exposed vs controls)
    spread: pd.Series = None                 # Reddit: weekly share of the other communities' posts that link to the event, in sd
    ctrl: object = None


# ---------------------------------------------------------------------------------------------
# the exposed group
# ---------------------------------------------------------------------------------------------
def _exposed(posts, include, remove, add, first, pre_weeks=12):
    """(exposed names, the words' matches, names of `add` that do not exist, table of sizes, active = 1+ post a week before `first`)."""
    source = posts["SOURCE_SUBREDDIT"].astype(str)
    names = set(source.unique())
    matched = sorted(find_exposed(list(names), include))
    unknown = sorted(set(add) - names)
    exposed = sorted((set(matched) - set(remove)) | (set(add) & names))
    t0 = pd.Timestamp(first)
    pre = source[(posts["TIMESTAMP"] >= t0 - pd.Timedelta(weeks=pre_weeks)) & (posts["TIMESTAMP"] < t0)]
    weekly = pre.value_counts() / pre_weeks
    counts = source.value_counts()
    table = pd.DataFrame({"posts (all time)": counts.reindex(matched + [x for x in add if x in names]).fillna(0).astype(int),
                          "posts / week before": weekly.reindex(matched + [x for x in add if x in names]).fillna(0).round(1)})
    table = table[~table.index.duplicated()].sort_values("posts (all time)", ascending=False)
    table["status"] = ["removed" if n in set(remove) else "added" if n in set(add) and n not in set(matched) else "kept" for n in table.index]
    return exposed, matched, unknown, table, [n for n in exposed if weekly.get(n, 0) >= 1]


def choose_exposed(posts, include, remove=(), add=(), first=None, pre_weeks=12, show=60):
    """Who is exposed on Reddit? Edit `include` (words in the names), `remove` (names that are not about the event) and `add` (names the
    words missed), run, read the list. Prints the matches with their size, what was removed / added, and the final list to copy.
    Choose with the TOPIC of each community, never with the results."""
    exposed, matched, unknown, table, active = _exposed(posts, include, remove, add, first, pre_weeks)
    section(f"{len(matched)} subreddit names contain {list(include)}")
    __import__("IPython.display", fromlist=["display"]).display(table.head(show))
    if len(table) > show:
        print(f"... {len(table) - show} more, smaller ones")
    print(f"removed ({len(set(remove) & set(matched))}): {sorted(set(remove) & set(matched))}")
    print(f"added   ({len(set(add) - set(unknown))}): {sorted(set(add) - set(unknown))}")
    if unknown:
        print(f"NOT FOUND in the data (check the spelling): {unknown}")
    if set(remove) - set(matched):
        print(f"remove: not among the matches (nothing to remove): {sorted(set(remove) - set(matched))}")
    print(f"\n{len(exposed)} exposed subreddits ({len(active)} with 1+ post a week in the {pre_weeks} weeks before {first}):\n{exposed}")
    return exposed


def reddit_group(posts, ev, pre_weeks=12):
    """The exposed subreddits of an event: (all, active). `active` = the ones with 1+ post a week before the event
    (only these decide which communities cannot be controls)."""
    exposed, _, unknown, _, active = _exposed(posts, ev.reddit_words, ev.reddit_remove, ev.reddit_add, ev.first, pre_weeks)
    print(f"Reddit: {len(exposed)} exposed subreddits ({len(active)} with 1+ post a week before the event). Edit INCLUDE / REMOVE / ADD above to change them.")
    if unknown:
        print(f"NOT FOUND in the data: {unknown}")
    return exposed, active


def news_group(news, ev):
    """HuffPost: (table of posts, exposed units, mask of the exposed articles, sections that cannot be controls)."""
    if ev.news_sections:
        posts = news_posts(news, [], "")
        exposed = list(ev.news_sections)
        mask = posts["SOURCE_SUBREDDIT"].isin(exposed).to_numpy()
        exclude = set(exposed)
    else:
        posts = news_posts(news, ev.news_words, GROUP)
        exposed = [GROUP]
        mask = (posts["SOURCE_SUBREDDIT"] == GROUP).to_numpy()
        share = news.loc[mask, "category"].value_counts(normalize=True)
        exclude = set(share[share >= 0.05].index)             # the sections where the exposed articles are published
    print(f"HuffPost: {mask.sum():,} exposed articles ({'section ' + ', '.join(exposed) if ev.news_sections else 'mention ' + ', '.join(ev.news_words)})")
    return posts, exposed, mask, exclude | set(ev.news_exclude)


# ---------------------------------------------------------------------------------------------
# the weekly method
# ---------------------------------------------------------------------------------------------
def _quiet(function, *args, **kwargs):
    """Run a function that prints a lot; keep only its first line."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = function(*args, **kwargs)
    first = out.getvalue().strip().split("\n")[0]
    if first:
        print(first)
    return result


def _tidy(effects, placebo_p):
    """Same columns whatever the method: effect_std + interval, ratio (volume), p adjusted, p placebo, significant."""
    e = effects.copy()
    e["p placebo"] = [placebo_p.get((w, label(o)), placebo_p.get((w, o), np.nan)) for w, o in zip(e["window"], e["outcome"])]   # the summary names the scores without "LIWC_"
    vol = e["outcome"] == VOLUME
    for col, source in [("ratio", "ratio"), ("ratio low", "ci low"), ("ratio high", "ci high")]:
        e[col] = np.nan
    e.loc[vol, "ratio"] = np.exp(e.loc[vol, "effect"])
    e.loc[vol, "ratio low"] = np.exp(e.loc[vol, "ci low"])
    e.loc[vol, "ratio high"] = np.exp(e.loc[vol, "ci high"])
    e["significant"] = (e["p adjusted"] < ALPHA) & ~(e["p placebo"] >= ALPHA)         # no placebo for the exploratory outcomes
    return e


def _share_timeline(posts, mask, first, end, base_weeks=26):
    """Weekly share of exposed articles: in standard deviations of the `base_weeks` weeks before `first`, and as a multiple of its mean."""
    week = posts["TIMESTAMP"].dt.normalize().dt.to_period("W-SUN")
    share = pd.Series(np.asarray(mask, float), index=posts.index).groupby(week.to_numpy()).mean()
    share.index = share.index.to_timestamp()
    t0 = pd.Timestamp(first) - pd.Timedelta(days=pd.Timestamp(first).weekday())
    base = share[(share.index >= t0 - pd.Timedelta(weeks=base_weeks)) & (share.index < t0)]
    keep = slice(t0 - pd.Timedelta(weeks=base_weeks), pd.Timestamp(end))
    z = ((share - base.mean()) / base.std()).loc[keep].to_frame(VOLUME)
    z["baseline end"] = z.index == base.index[-1]
    return z, (share / base.mean()).loc[keep]


def _with_extras(posts):
    """Adds the exploratory outcomes that exist in the data: length of the text, VADER, sign of the link."""
    cols = {new: posts[old].astype(float) for new, old in EXTRAS.items() if old in posts.columns}
    return (posts.assign(**cols) if cols else posts), list(cols)


def _outcomes(posts, extra):
    """The emotion scores always; the other LIWC scores that are above 0 in at least 5% of the posts; the extra outcomes."""
    liwc = [c for c in posts.columns if c.startswith("LIWC_") and c not in EMOTION_SCORES and (posts[c] > 0).mean() >= 0.05]
    return [*EMOTION_SCORES, *liwc, *extra]


def _timeline(posts, ctrl, end):
    """Weekly gap exposed - controls of every outcome: (in sd of the pre-event weeks, volume as a multiple of its usual level)."""
    tables = period_tables(posts, ctrl, end)
    gap = weekly_gap(tables, ctrl.treated, ctrl.selected, ctrl.params)[0]
    base = gap.loc[gap.index.isin(tables[4])]
    z = (gap - base.mean()) / base.std()
    z["baseline end"] = z.index == ctrl.weeks_check[-1]
    return z, np.exp(gap[VOLUME] - base[VOLUME].mean())


def _spread(posts, exposed, first, end, base_weeks=26):
    """Reddit beyond its own communities: weekly share of the posts written OUTSIDE the exposed communities that link to one of them."""
    if "TARGET_SUBREDDIT" not in posts.columns:
        return None
    outside = posts[~posts["SOURCE_SUBREDDIT"].astype(str).isin(exposed)]
    week = outside["TIMESTAMP"].dt.normalize().dt.to_period("W-SUN")
    hit = outside["TARGET_SUBREDDIT"].astype(str).isin(exposed).astype(float)
    share = hit.groupby(week.to_numpy()).mean()
    share.index = share.index.to_timestamp()
    t0 = pd.Timestamp(first) - pd.Timedelta(days=pd.Timestamp(first).weekday())
    base = share[(share.index >= t0 - pd.Timedelta(weeks=base_weeks)) & (share.index < t0)]
    sd = max(base.std(), 0.1 * base.mean(), 1e-4)                      # a floor: a baseline with no link at all has no spread
    return ((share - base.mean()) / sd).loc[t0 - pd.Timedelta(weeks=base_weeks):pd.Timestamp(end)]


def _weekly(name, posts, exposed, ev, exclude, params, n_placebo):
    posts, extra = _with_extras(posts)
    ctrl = find_controls(posts, exposed, event_start=ev.first, scores=EMOTION_SCORES, fit_weeks=ev.fit_weeks, check_weeks=ev.check_weeks,
                         exclude=exclude, **params)                              # the controls are chosen on the six emotion scores only
    wide = replace(ctrl, params={**ctrl.params, "scores": _outcomes(posts, extra)})
    try:
        effects = did_effects(posts, wide, ev.windows)
    except Exception as err:                                                     # a sparse score can break the regression: keep the main ones
        print(f"Exploratory outcomes dropped ({str(err)[:60]}).")
        wide = ctrl
        effects = did_effects(posts, ctrl, ev.windows)
    main = effects["outcome"].isin(PRIMARY)
    parts = [add_corrected_p(effects[main], method="fdr_bh").assign(tier="main")]
    if (~main).any():
        parts.append(add_corrected_p(effects[~main], method="fdr_bh").assign(tier="exploratory"))
    effects = pd.concat(parts, ignore_index=True)
    fake = _quiet(placebo_dates, posts, ctrl, ev.windows, ev.first, exclude=exclude, direction=ev.direction, max_placebos=n_placebo)
    p = placebo_summary(effects[effects["tier"] == "main"], fake)["p placebo"] if len(fake) else pd.Series(dtype=float)
    z, ratio = _timeline(posts, wide, ev.end)
    return Medium(name, "weekly", exposed=exposed, controls=list(ctrl.selected), ctrl=ctrl, effects=_tidy(effects, p.to_dict()),
                  timeline=z, ratio=ratio)


def _articles(posts, exposed, mask, ev, n_placebo):
    """HuffPost with too few exposed articles per week: compare the articles themselves (see sparse_did.py)."""
    pre = (str((pd.Timestamp(ev.first) - pd.Timedelta(weeks=52)).date()), str((pd.Timestamp(ev.start) - pd.Timedelta(days=1)).date()))
    windows = {k: v for k, v in ev.windows.items()}
    cover = score_coverage(posts)
    usable = [s for s in EMOTION_SCORES if cover.get(s, 0) >= 5]
    real = sparse_did(posts, mask, pre, windows, usable)
    if real.empty:
        raise ValueError("Fewer than 5 exposed articles before the event or in a window: nothing to compare.")
    fake = sparse_placebo(posts, mask, pre, windows, usable, n=n_placebo * 5)
    summary = sparse_summary(real, fake)
    e = real.copy()
    vol = e["outcome"] == SPARSE_VOLUME
    e["outcome"] = e["outcome"].where(~vol, VOLUME)
    e["effect_std"], e["ci low std"], e["ci high std"] = e["effect_sd"], e["ci low sd"], e["ci high sd"]
    e["ratio low"], e["ratio high"] = np.nan, np.nan
    e.loc[vol, ["ratio low", "ratio high"]] = np.exp(e.loc[vol, ["ci low", "ci high"]]).to_numpy()
    e["p adjusted"] = np.nan
    e["tier"] = "main"
    for w, g in e[~vol].groupby("window"):
        e.loc[g.index, "p adjusted"] = pd.Series(g["p"].to_numpy(), index=g.index).pipe(
            lambda s: pd.Series(__import__("statsmodels.stats.multitest", fromlist=["multipletests"]).multipletests(s.fillna(1), method="fdr_bh")[1], index=s.index))
    e["p placebo"] = [summary["p placebo"].get((w, SPARSE_VOLUME if o == VOLUME else o), np.nan) if o != VOLUME else np.nan for w, o in zip(e["window"], e["outcome"])]
    e["significant"] = np.where(vol, (e["ratio low"] > 1) | (e["ratio high"] < 1), (e["p adjusted"] < ALPHA) & ~(e["p placebo"] >= ALPHA))
    z, ratio = _share_timeline(posts, mask, ev.first, ev.end)
    return Medium("HuffPost", "articles", message="too few exposed articles per week: the articles are compared instead of the weeks.",
                  exposed=exposed, effects=e, timeline=z, ratio=ratio)


def run_event(ev, reddit_posts, news, cluster_sets=None, n_placebo=30):
    """Both media. Returns (reddit, huffpost), two `Medium`. A medium that cannot be measured has method "none" and a message."""
    section(f"{ev.name}: Reddit")
    r = Medium("Reddit")
    try:
        exposed, active = reddit_group(reddit_posts, ev)
        exclude = set(exposed) | cluster_exclusions(active, cluster_sets or {}, ev.broad)
        params = {**dict(n_controls=15, min_posts=10, min_posts_exposed=5), **ev.reddit_params}
        r = _weekly("Reddit", reddit_posts, exposed, ev, exclude, params, n_placebo)
        r.spread = _spread(reddit_posts, exposed, ev.first, ev.end)
        print(f"{len(r.controls)} controls: {r.controls}")
    except ValueError as err:
        r.message = str(err)
        print("REDDIT NOT MEASURABLE:", err)
    section(f"{ev.name}: HuffPost")
    h = Medium("HuffPost")
    try:
        posts, exposed, mask, exclude = news_group(news, ev)
        params = {**dict(n_controls=10, min_posts=5, min_posts_exposed=3), **ev.news_params}
        try:
            h = _weekly("HuffPost", posts, exposed, ev, exclude, params, n_placebo)
            print(f"{len(h.controls)} controls: {h.controls}")
        except ValueError as err:
            if ev.news_sections:
                raise
            print(f"Weekly method not possible ({str(err)[:90]}...): comparing the articles themselves.")
            h = _articles(posts, exposed, mask, ev, n_placebo)
    except ValueError as err:
        h.message = str(err)
        print("HUFFPOST NOT MEASURABLE:", err)
    return r, h


# ---------------------------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------------------------
def start_of(medium, outcome=VOLUME, threshold=2.0, run=2, tone=False):
    """First week after the baseline where the gap is above `threshold` (or beyond it, for a tone) for `run` weeks in a row.
    Returns (start, peak, peak value) with dates, or (None, None, nan) if the medium has no timeline."""
    t = medium.timeline
    if t is None or outcome not in t:
        return None, None, np.nan
    z = t[outcome].dropna()
    z = z[z.index > t.index[t["baseline end"].to_numpy()][0]]
    out = ((z.abs() if tone else z) > threshold).astype(int)
    start = next((z.index[i] for i in range(len(z) - run + 1) if out.iloc[i:i + run].all()), None)
    peak = z.abs().idxmax() if len(z) else None
    return start, peak, (z[peak] if peak is not None else np.nan)


def _row(ev, m, window="event"):
    """The numbers of one medium: volume ratio and its interval, significance, start, peak."""
    if m.effects is None:
        return {"medium": m.name, "method": "not measurable"}
    v = m.effects[(m.effects["outcome"] == VOLUME) & (m.effects["window"] == window)]
    start, peak, peak_z = start_of(m)
    t0 = pd.Timestamp(ev.start)
    row = {"medium": m.name, "method": m.method, "exposed units": len(m.exposed), "controls": len(m.controls) or "-"}
    if len(v):
        v = v.iloc[0]
        row.update({"volume x": v["ratio"], "low": v["ratio low"], "high": v["ratio high"], "significant": bool(v["significant"]),
                    "p adj.": v["p adjusted"], "p placebo": v["p placebo"]})
    row.update({"start": start, "start (weeks from the event)": np.nan if start is None else round((start - t0).days / 7, 1),
                "peak": peak})
    return row


def tone_changes(m, window="event", top=None):
    """The outcomes (not the volume) with a significant effect: {name: effect in standard deviations}, the largest first."""
    if m.effects is None:
        return {}
    e = m.effects[(m.effects["window"] == window) & (m.effects["outcome"] != VOLUME) & (m.effects["significant"])]
    e = e.reindex(e["effect_std"].abs().sort_values(ascending=False).index)
    out = {label(o): v for o, v in zip(e["outcome"], e["effect_std"])}
    return dict(list(out.items())[:top]) if top else out


def plot_event(ev, reddit, news, window="event"):
    """Week by week, in a menu: the volume (multiple of its usual level, log scale), the links from the rest of Reddit, every score.

    The significant outcomes come first in the menu. Dotted line = start of the effect of that outcome, red = the event."""
    media = [m for m in (reddit, news) if m.timeline is not None]
    if not media:
        print("No curve: the weekly method did not work for any medium.")
        return
    sig = {}
    for m in media:
        for name, v in tone_changes(m, window).items():
            sig[name] = max(sig.get(name, 0), abs(v))
    cols = {label(c): c for m in media for c in m.timeline.columns if c not in (VOLUME, "baseline end")}
    order = sorted(cols, key=lambda n: (n not in sig, -sig.get(n, 0), n))
    options = [VOLUME_MENU] + ([SPREAD] if reddit.spread is not None else []) + [f"* {n}" if n in sig else n for n in order]

    def draw(option, ax):
        for k, m in enumerate(media):
            color = COLORS[0 if m is reddit else 1]
            if option == VOLUME_MENU:
                ax.plot(m.ratio.index, m.ratio.values, marker="o", ms=3, lw=1.2, color=color, label=m.name)
                start = start_of(m)[0]
            elif option == SPREAD:
                if m is not reddit:
                    continue
                ax.plot(m.spread.index, m.spread.values, marker="o", ms=3, lw=1.2, color=color, label=m.name)
                z = m.spread[m.spread.index >= pd.Timestamp(ev.first) - pd.Timedelta(days=pd.Timestamp(ev.first).weekday())]
                hit = (z > 2).astype(int)
                start = next((z.index[i] for i in range(len(z) - 1) if hit.iloc[i:i + 2].all()), None)
            else:
                name = option.lstrip("* ")
                if cols[name] not in m.timeline:
                    continue
                ax.plot(m.timeline.index, m.timeline[cols[name]], marker="o", ms=3, lw=1.2, color=color, label=m.name)
                start = start_of(m, cols[name], tone=True)[0]
            if start is not None:
                ax.axvline(start, color=color, ls=":", lw=1.5)
        ax.axvline(pd.Timestamp(ev.start), color="red", ls="--", lw=1.2, label="event")
        if option == VOLUME_MENU:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"x{v:g}"))
            ax.yaxis.set_minor_formatter(plt.FuncFormatter(lambda v, _: f"x{v:g}" if v in (0.2, 0.5, 2, 5, 20, 50) else ""))
            ax.axhline(1, color="grey", lw=0.8)
            ax.set(ylabel="exposed / controls, x its usual level")
        else:
            ax.axhspan(-2, 2, color="grey", alpha=0.15)
            ax.set(ylabel="sd of the weeks before")
        ax.set_title(f"{ev.name}: {option.lstrip('* ')} (dotted = start of the effect)")
        ax.legend(fontsize=8)

    menu_plot(options, draw, "Outcome (* = significant)", figsize=(10, 4.2))


def show_event(ev, reddit, news, window="event", top=10):
    """Table, curves and verdict for one event."""
    section(f"{ev.name}: what changed, how much, and when")
    rows = pd.DataFrame([_row(ev, m, window) for m in (reddit, news)]).set_index("medium")
    fmt = {"volume x": "{:.1f}", "low": "{:.1f}", "high": "{:.1f}", "p adj.": "{:.3f}", "p placebo": "{:.2f}", "start (weeks from the event)": "{:+.1f}"}
    display = __import__("IPython.display", fromlist=["display"]).display
    display(rows.style.format(fmt, na_rep="-"))
    for m in (reddit, news):
        if m.effects is None:
            print(f"{m.name}: not measurable. {m.message}")
        elif m.method == "articles":
            print(f"{m.name}: {m.message}")

    plot_event(ev, reddit, news, window)
    plot_when(ev, reddit, news, window)

    # what changed: the significant outcomes, main ones (with placebo) and exploratory ones (leads only)
    for m in (reddit, news):
        if m.effects is None:
            continue
        e = m.effects[(m.effects["window"] == window) & (m.effects["outcome"] != VOLUME)]
        sig = e[e["significant"]].copy()
        sig["start (weeks)"] = [np.nan if (s := start_of(m, o, tone=True)[0]) is None else round((s - pd.Timestamp(ev.start)).days / 7, 1)
                                for o in sig["outcome"]]
        sig = sig.reindex(sig["effect_std"].abs().sort_values(ascending=False).index).head(top)
        sig.insert(0, "score", sig["outcome"].map(label))
        print(f"\n{m.name}: {len(sig)} of {len(e)} outcomes change significantly ({window}); effect in sd of the weeks before")
        if len(sig):
            display(sig.set_index("score")[["tier", "effect_std", "ci low std", "ci high std", "p adjusted", "p placebo", "start (weeks)"]]
                    .style.format({"effect_std": "{:+.2f}", "ci low std": "{:+.2f}", "ci high std": "{:+.2f}", "p adjusted": "{:.3f}",
                                   "p placebo": "{:.2f}", "start (weeks)": "{:+.1f}"}, na_rep="-"))
    if reddit.spread is not None:
        z = reddit.spread[reddit.spread.index >= pd.Timestamp(ev.start) - pd.Timedelta(days=7)]
        print(f"\nReddit beyond its own communities: the share of posts linking to the event's communities peaks at "
              f"{z.max():+.1f} sd of its usual level (week of {z.idxmax():%Y-%m-%d}).")

    # verdict
    section(f"{ev.name}: verdict")
    tones = {m.name: tone_changes(m, window, 5) for m in (reddit, news)}
    for m in (reddit, news):
        r = _row(ev, m, window)
        if m.effects is None:
            print(f"- {m.name}: not measurable.")
        elif "volume x" not in r:
            print(f"- {m.name}: no volume result.")
        else:
            sig = "SIGNIFICANT" if r["significant"] else "not significant"
            start = f", starting {r['start']:%Y-%m-%d} ({r['start (weeks from the event)']:+.1f} weeks from the event)" if r["start"] is not None and r["significant"] else ""
            changed = ", ".join(f"{k} ({v:+.2f} sd)" for k, v in tones[m.name].items()) or "no score"
            print(f"- {m.name}: volume x{r['volume x']:.1f} [{r['low']:.1f}, {r['high']:.1f}], {sig}{start}. Largest significant changes: {changed}.")
    a, b = _row(ev, reddit, window), _row(ev, news, window)
    if a.get("significant") and b.get("significant"):
        gap = b["start (weeks from the event)"] - a["start (weeks from the event)"]
        who = "Reddit" if gap > 0 else "HuffPost"
        print(f"- Who first: {'the same week (within one week)' if abs(gap) <= 1 else f'{who} by {abs(gap):.0f} weeks'}. "
              f"Volume: {'Reddit' if a['volume x'] > b['volume x'] else 'HuffPost'} rises more (x{max(a['volume x'], b['volume x']):.1f} against x{min(a['volume x'], b['volume x']):.1f}).")
    elif a.get("significant") or b.get("significant"):
        print(f"- Only {'Reddit' if a.get('significant') else 'HuffPost'} shows a significant change of the volume.")
    else:
        print("- No significant change of the volume in either medium (with our data and our groups).")
    n_r, n_h = len(tone_changes(reddit, window)), len(tone_changes(news, window))
    if reddit.effects is not None and news.effects is not None:
        print(f"- Tone and form: {n_r} significant outcomes on Reddit, {n_h} on HuffPost.")


def synthesis(results, window="event"):
    """results: {event name: (ev, reddit, news)}. One table and two pictures: how much each medium rises, and when."""
    rows = []
    for name, (ev, r, h) in results.items():
        a, b = _row(ev, r, window), _row(ev, h, window)
        rows.append({"event": name,
                     "Reddit x": a.get("volume x", np.nan), "Reddit sig.": a.get("significant", False), "Reddit start (weeks)": a.get("start (weeks from the event)", np.nan),
                     "HuffPost x": b.get("volume x", np.nan), "HuffPost sig.": b.get("significant", False), "HuffPost start (weeks)": b.get("start (weeks from the event)", np.nan),
                     "Reddit tone": ", ".join(tone_changes(r, window)) or "-", "HuffPost tone": ", ".join(tone_changes(h, window)) or "-"})
    table = pd.DataFrame(rows).set_index("event")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ok = table.dropna(subset=["Reddit x", "HuffPost x"])
    ax.scatter(ok["Reddit x"], ok["HuffPost x"], color=COLORS[0])
    for event, r in ok.iterrows():
        ax.annotate(event, (r["Reddit x"], r["HuffPost x"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    top = max(ok[["Reddit x", "HuffPost x"]].max().max(), 2) if len(ok) else 2
    ax.plot([0.5, top], [0.5, top], color="grey", lw=0.8, ls="--")
    ax.set(xscale="log", yscale="log", xlabel="Reddit: volume x controls", ylabel="HuffPost: volume x controls", title="How much each medium reacts")
    ax = axes[1]
    ok = table.dropna(subset=["Reddit start (weeks)", "HuffPost start (weeks)"], how="all")
    y = np.arange(len(ok))
    for k, col in enumerate(["Reddit start (weeks)", "HuffPost start (weeks)"]):
        ax.scatter(ok[col], y, color=COLORS[k], label=col.split()[0], zorder=3)
    ax.axvline(0, color="red", ls="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(ok.index, fontsize=8)
    ax.set(xlabel="weeks from the event (negative = before)", title="When the effect starts")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()
    return table


# ---------------------------------------------------------------------------------------------
# a second criterion: the event changes the SCORES (the volume of Reddit is dominated by its size)
# ---------------------------------------------------------------------------------------------
N_SCORES = 3          # a medium reacts if at least this many LIWC scores change...
MIN_SD = 0.5          # ...each significantly (corrected p below 0.05) and by at least this much (sd of the weeks before)


def score_effect(m, window="event", n_min=N_SCORES, min_sd=MIN_SD):
    """The LIWC scores that changed in a window. Returns {scores: {name: effect in sd}, n, effect (True if n >= n_min), size}.

    size = mean absolute change of those scores. A score counts whether it goes up or down; the direction is reported."""
    out = {"scores": {}, "n": 0, "effect": False, "size": np.nan}
    if m.effects is None:
        return out
    e = m.effects
    e = e[(e["window"] == window) & e["outcome"].astype(str).str.startswith("LIWC_") & e["significant"] & (e["effect_std"].abs() >= min_sd)]
    e = e.reindex(e["effect_std"].abs().sort_values(ascending=False).index)
    out["scores"] = dict(zip(e["outcome"], e["effect_std"]))
    out.update(n=len(e), effect=len(e) >= n_min, size=e["effect_std"].abs().mean() if len(e) else np.nan)
    return out


def score_curve(m, window="event"):
    """Week by week: how many of the changed scores are beyond 2 sd, in the direction of their change. None if no weekly curve."""
    se = score_effect(m, window)
    t = m.timeline
    cols = [o for o in se["scores"] if t is not None and o in t]
    if not cols:
        return None
    sign = np.sign([se["scores"][o] for o in cols])
    return ((t[cols] * sign) > 2).sum(axis=1)


def score_start(m, window="event", n_min=N_SCORES, run=2):
    """First week (after the weeks used as baseline) with at least `n_min` changed scores beyond 2 sd, `run` weeks in a row."""
    count = score_curve(m, window)
    if count is None:
        return None
    t = m.timeline
    after = count[count.index > t.index[t["baseline end"].to_numpy()][0]]
    hit = (after >= n_min).astype(int)
    return next((after.index[i] for i in range(len(after) - run + 1) if hit.iloc[i:i + run].all()), None)


def _score_row(ev, m, window="event"):
    se = score_effect(m, window)
    start = score_start(m, window) if se["effect"] else None
    return {"medium": m.name, "scores changed": se["n"], "reaction (3+ scores)": se["effect"], "mean change (sd)": se["size"],
            "start": start, "start (weeks from the event)": np.nan if start is None else round((start - pd.Timestamp(ev.start)).days / 7, 1)}


def show_scores(ev, reddit, news, window="event", top=8):
    """The event seen through the scores: does it change 3+ scores, by how much, since when, and who is first."""
    section(f"{ev.name}: does it change the scores? (at least {N_SCORES} LIWC scores, each by {MIN_SD} sd or more)")
    rows = pd.DataFrame([_score_row(ev, m, window) for m in (reddit, news)]).set_index("medium")
    display = __import__("IPython.display", fromlist=["display"]).display
    display(rows.style.format({"mean change (sd)": "{:.2f}", "start (weeks from the event)": "{:+.1f}"}, na_rep="-"))
    for m in (reddit, news):
        if m.effects is None:
            print(f"{m.name}: not measurable. {m.message}")
        elif m.method == "articles":
            print(f"{m.name}: articles compared instead of weeks: no week-by-week curve for the scores, so no start date.")

    for m in (reddit, news):
        se = score_effect(m, window)
        if se["n"]:
            print(f"\n{m.name}: the scores that changed (in sd of the weeks before)")
            e = m.effects[(m.effects["window"] == window) & m.effects["outcome"].isin(list(se["scores"])[:top])].set_index("outcome")
            e = e.loc[list(se["scores"])[:top]]
            e.index = [label(o) for o in e.index]
            display(e[["tier", "effect_std", "ci low std", "ci high std", "p adjusted"]].style.format(
                {"effect_std": "{:+.2f}", "ci low std": "{:+.2f}", "ci high std": "{:+.2f}", "p adjusted": "{:.3f}"}))

    fig, ax = plt.subplots(figsize=(9, 3.6))
    for k, m in enumerate((reddit, news)):
        c = score_curve(m, window)
        if c is not None:
            ax.plot(c.index, c.values, marker="o", ms=3, lw=1.2, color=COLORS[k], label=m.name)
            s = score_start(m, window)
            if s is not None and score_effect(m, window)["effect"]:
                ax.axvline(s, color=COLORS[k], ls=":", lw=1.5)
    ax.axhline(N_SCORES, color="grey", lw=0.8, ls="--")
    ax.axvline(pd.Timestamp(ev.start), color="red", ls="--", lw=1.2, label="event")
    ax.set(title=f"{ev.name}: number of changed scores beyond 2 sd, week by week (dotted = start)", ylabel="scores")
    ax.legend(fontsize=8)
    plt.show()

    plot_when(ev, reddit, news, window)

    section(f"{ev.name}: verdict on the scores")
    a, b = _score_row(ev, reddit, window), _score_row(ev, news, window)
    for m, r in ((reddit, a), (news, b)):
        names = ", ".join(f"{label(o)} ({v:+.2f})" for o, v in list(score_effect(m, window)["scores"].items())[:5]) or "none"
        if m.effects is None:
            print(f"- {m.name}: not measurable.")
        else:
            start = f", starting {r['start']:%Y-%m-%d} ({r['start (weeks from the event)']:+.1f} weeks from the event)" if r["start"] is not None else ""
            print(f"- {m.name}: {r['scores changed']} scores changed -> {'REACTION' if r['reaction (3+ scores)'] else 'no reaction'}{start}. Largest: {names}.")
    if a["reaction (3+ scores)"] and b["reaction (3+ scores)"]:
        if a["start"] is not None and b["start"] is not None:
            gap = b["start (weeks from the event)"] - a["start (weeks from the event)"]
            first = "within the same week" if abs(gap) <= 1 else f"{'Reddit' if gap > 0 else 'HuffPost'} first, by {abs(gap):.0f} weeks"
            print(f"- Who first: {first}.")
        print(f"- Size: {'Reddit' if a['mean change (sd)'] > b['mean change (sd)'] else 'HuffPost'} changes more "
              f"({max(a['mean change (sd)'], b['mean change (sd)']):.2f} sd against {min(a['mean change (sd)'], b['mean change (sd)']):.2f} sd on average).")
    elif a["reaction (3+ scores)"] or b["reaction (3+ scores)"]:
        print(f"- Only {'Reddit' if a['reaction (3+ scores)'] else 'HuffPost'} reacts in its scores.")
    else:
        print("- Neither medium changes 3 scores or more.")


def when_events(ev, m, window="event"):
    """The dates at which the event shows in one medium: {kind: (date, text)}. Only what is significant, so a missing kind = nothing found."""
    out = {}
    if m.effects is None:
        return out
    v = m.effects[(m.effects["outcome"] == VOLUME) & (m.effects["window"] == window)]
    if len(v) and bool(v["significant"].iloc[0]):
        d = start_of(m)[0]
        if d is not None:
            out["volume"] = (d, "posts")
    se = score_effect(m, window)
    d = score_start(m, window) if se["effect"] else None
    if d is not None:
        out["3+ scores"] = (d, f"{se['n']} scores")
    if se["scores"] and m.timeline is not None:
        top = next(iter(se["scores"]))
        d = start_of(m, top, tone=True)[0]
        if d is not None:
            out["strongest score"] = (d, label(top))
    return out


def plot_when(ev, reddit, news, window="event"):
    """One clear picture: when does the event show in each medium? One line per medium and per way of measuring it.

    x axis = weeks from the event (0 = the event). A line without a dot = nothing significant with that measure."""
    kinds = [("volume", "number of posts"), ("3+ scores", "3+ scores change"), ("strongest score", "strongest score")]
    rows, ticks, first = [], [], {}
    y = 0
    for m in (reddit, news):
        found = when_events(ev, m, window)
        for kind, name in kinds:
            rows.append((y, m, found.get(kind)))
            detail = f" ({found[kind][1]})" if kind == "strongest score" and kind in found else ""
            ticks.append((y, f"{m.name}: {name}{detail}"))
            y -= 1
        if found:
            first[m.name] = min(d for d, _ in found.values())
        y -= 0.6
    fig, ax = plt.subplots(figsize=(9, 3.6))
    xs = []
    for y, m, hit in rows:
        color = COLORS[0 if m is reddit else 1]
        if hit is None:
            ax.text(0.15, y, "nothing significant", color="grey", fontsize=8, va="center", style="italic")
            continue
        x = (hit[0] - pd.Timestamp(ev.start)).days / 7
        xs.append(x)
        ax.scatter(x, y, s=110, color=color, edgecolor="k", zorder=3)
        ax.annotate(f"{hit[0]:%d %b} ({x:+.1f} w)", (x, y), xytext=(9, 0), textcoords="offset points", va="center", fontsize=8)
    ax.axvline(0, color="red", ls="--", lw=1.2)
    ax.set_yticks([t[0] for t in ticks])
    ax.set_yticklabels([t[1] for t in ticks], fontsize=8)
    ax.set_ylim(min(t[0] for t in ticks) - 0.7, 0.7)
    low, high = min(xs + [-1]), max(xs + [1])
    ax.set_xlim(low - 1, high + 2.5)
    ax.grid(axis="x", alpha=0.3)
    title = f"{ev.name}: when does it show? (red = event, {pd.Timestamp(ev.start):%d %b %Y})"
    if len(first) == 2:
        gap = (first["Reddit"] - first["HuffPost"]).days / 7
        title += "\n" + ("the two media within the same week" if abs(gap) <= 1 else f"{'HuffPost' if gap > 0 else 'Reddit'} first by {abs(gap):.0f} weeks")
    ax.set(xlabel="weeks from the event (negative = before)", title=title)
    ax.title.set_fontsize(10)
    fig.tight_layout()
    plt.show()


def synthesis_scores(results, window="event"):
    """results: {event name: (ev, reddit, news)}. Table + two pictures: size of the change of the scores, and when it starts."""
    rows = []
    for name, (ev, r, h) in results.items():
        a, b = _score_row(ev, r, window), _score_row(ev, h, window)
        rows.append({"event": name,
                     "Reddit scores": a["scores changed"], "Reddit reacts": a["reaction (3+ scores)"], "Reddit change (sd)": a["mean change (sd)"],
                     "Reddit start (weeks)": a["start (weeks from the event)"],
                     "HuffPost scores": b["scores changed"], "HuffPost reacts": b["reaction (3+ scores)"], "HuffPost change (sd)": b["mean change (sd)"],
                     "HuffPost start (weeks)": b["start (weeks from the event)"]})
    table = pd.DataFrame(rows).set_index("event")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ok = table.dropna(subset=["Reddit change (sd)", "HuffPost change (sd)"])
    ax.scatter(ok["Reddit change (sd)"], ok["HuffPost change (sd)"], color=COLORS[0])
    for event, r in ok.iterrows():
        ax.annotate(event, (r["Reddit change (sd)"], r["HuffPost change (sd)"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    top = max(ok[["Reddit change (sd)", "HuffPost change (sd)"]].max().max(), 1) * 1.1 if len(ok) else 1
    ax.plot([0, top], [0, top], color="grey", lw=0.8, ls="--")
    ax.set(xlabel="Reddit: mean change of the scores (sd)", ylabel="HuffPost: mean change of the scores (sd)", title="How much the scores change")
    ax = axes[1]
    ok = table.dropna(subset=["Reddit start (weeks)", "HuffPost start (weeks)"], how="all")
    y = np.arange(len(ok))
    for k, col in enumerate(["Reddit start (weeks)", "HuffPost start (weeks)"]):
        ax.scatter(ok[col], y, color=COLORS[k], label=col.split()[0], zorder=3)
    ax.axvline(0, color="red", ls="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(ok.index, fontsize=8)
    ax.set(xlabel="weeks from the event (negative = before)", title="When the scores start to change")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()
    return table
