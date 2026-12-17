"""Plot helpers: the colours of the project, simple plots, and `menu_plot` (one plot with a menu on the side)."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from cycler import cycler

COLORS = ["#00a5e3", "#8dd7bf", "#ff96c5", "#ff5768", "#ffbf65", "#6c88c4"]
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3, "axes.prop_cycle": cycler(color=COLORS)})


def section(title):
    """Print a title between two lines."""
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def _ax(ax, figsize):
    """(axis, standalone): creates a figure when no axis is given."""
    if ax is None:
        return plt.subplots(figsize=figsize)[1], True
    return ax, False


def _finish(standalone):
    if standalone:
        plt.tight_layout()
        plt.show()


def _color(c):
    """An int is an index in COLORS; anything else (name, hex, list of colours) is used as it is."""
    return COLORS[c % len(COLORS)] if isinstance(c, (int, np.integer)) else c


# ---------------------------------------------------------------------------------------------
# one plot with a menu on the side
# ---------------------------------------------------------------------------------------------
def menu_plot(options, draw, title="Choose", figsize=(8, 4.2)):
    """Menu on the left, one plot on the right (Jupyter, needs ipywidgets).

    options : the choices shown in the menu (for example the names of the scores)
    draw    : function draw(choice, ax) that draws the chosen option on the axis `ax`
    """
    try:
        import ipywidgets as widgets
        from IPython.display import display
    except ImportError as e:
        raise ImportError("Interactive plots need ipywidgets: pip install ipywidgets") from e
    options = list(options)
    menu = widgets.Select(options=options, rows=min(len(options), 10), layout=widgets.Layout(width="190px"))
    out = widgets.Output()

    def show(*_):
        with out:
            out.clear_output(wait=True)
            fig, ax = plt.subplots(figsize=figsize)
            draw(menu.value, ax)
            fig.tight_layout()
            plt.show()

    menu.observe(show, names="value")
    display(widgets.HBox([widgets.VBox([widgets.HTML(f"<b>{title}</b>"), menu]), out]))
    show()


# ---------------------------------------------------------------------------------------------
# simple plots (called alone they show themselves; with ax=... they only draw)
# ---------------------------------------------------------------------------------------------
def plot_area(df, title="", xlabel="", ylabel="", alpha=0.7, ax=None, figsize=(6.5, 3.8)):
    """One area per column of a DataFrame."""
    ax, alone = _ax(ax, figsize)
    df.plot.area(ax=ax, alpha=alpha)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    _finish(alone)
    return ax


def plot_line(data, color=None, label=None, ls="-", lw=1.2, title="", xlabel="", ylabel="",
              ax=None, show=True, figsize=(6.5, 3.8)):
    """Line of a Series, or one line per column of a DataFrame. Returns the axis so that other layers can be added."""
    ax, alone = _ax(ax, figsize)
    kw = {} if color is None else {"color": _color(color)}
    if hasattr(data, "columns"):
        for col in data.columns:
            ax.plot(data.index, data[col], ls=ls, lw=lw, label=str(col), **kw)
        label = True
    else:
        ax.plot(data.index, data, ls=ls, lw=lw, label=label, **kw)
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if label:
        ax.legend(fontsize=8)
    _finish(alone and show)
    return ax


def plot_loglog(deg, label="", color=0, ax=None, figsize=(5.5, 3.8)):
    """Degree distribution on log-log axes. deg: Series with one degree per node."""
    ax, alone = _ax(ax, figsize)
    counts = deg.value_counts().sort_index()
    ax.loglog(counts.index, counts.values, ".", color=_color(color), alpha=0.7)
    ax.set(xlabel=f"{label}  [log scale]", ylabel="number of subreddits  [log scale]", title=label)
    _finish(alone)
    return ax


def plot_bar(x, height, color=0, width=0.8, alpha=0.7, hline=None, title="", xlabel="", ylabel="",
             percent=False, ax=None, figsize=(6.5, 3.8)):
    """Bars. hline: dashed reference line(s). percent: y axis as +50%, -20%..."""
    ax, alone = _ax(ax, figsize)
    ax.bar(x, height, width=width, color=_color(color), alpha=alpha)
    ax.axhline(0, color="k", lw=0.6)
    for h in np.atleast_1d(hline if hline is not None else []):
        ax.axhline(h, color=COLORS[3], ls="--", lw=0.8)
    if percent:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.0%}"))
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    _finish(alone)
    return ax


def plot_scatter(x, y, color=0, size=25, alpha=1.0, label=None, zero_lines=False, title="", xlabel="", ylabel="",
                 ax=None, figsize=(6.5, 3.8)):
    ax, alone = _ax(ax, figsize)
    ax.scatter(x, y, color=_color(color), s=size, alpha=alpha, label=label, zorder=3)
    if zero_lines:
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.5)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if label:
        ax.legend(fontsize=8)
    _finish(alone)
    return ax


def plot_volume_vs_score(weekly, score=None, volume_col="posts", figsize=(12, 3.8)):
    """Weekly volume (left axis) and the weekly mean of a score (right axis).

    weekly : DataFrame with a date index, a volume column and one column per score
    score  : the column to draw. None = a menu on the side to choose it."""
    def draw(s, ax):
        ax.plot(weekly.index, weekly[volume_col], color=COLORS[0], lw=1)
        ax.set_ylabel("posts per week", color=COLORS[0])
        twin = ax.twinx()
        twin.plot(weekly.index, weekly[s], color=COLORS[3], lw=1)
        twin.set_ylabel(s, color=COLORS[3])
        twin.grid(False)
        ax.set_title(f"Weekly volume and weekly mean {s}")

    if score is None:
        menu_plot([c for c in weekly.columns if c != volume_col], draw, "Score", figsize=figsize)
    else:
        fig, ax = plt.subplots(figsize=figsize)
        draw(score, ax)
        plt.tight_layout()
        plt.show()


def plot_heatmap(df, vmin=-4, vmax=4, cbar_label="z-score", title="", ax=None, figsize=(12, 4.5)):
    """One row per column of df, one column per date (df: date index)."""
    ax, alone = _ax(ax, figsize)
    x = mdates.date2num(df.index)
    im = ax.imshow(df.T.values, aspect="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax,
                   extent=[x[0], x[-1], len(df.columns), 0], interpolation="nearest")
    ax.set_yticks(np.arange(len(df.columns)) + 0.5)
    ax.set_yticklabels(df.columns, fontsize=8)
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.grid(False)
    ax.figure.colorbar(im, ax=ax, label=cbar_label)
    ax.set_title(title)
    _finish(alone)
    return ax


def plot_matrix_heatmap(df, vmin=-1.5, vmax=1.5, cbar_label="mean z-score", title="", ylabel="", xlabel="",
                        ax=None, figsize=(11, 4.5)):
    """Heatmap of any table (rows x columns), e.g. cluster x score."""
    ax, alone = _ax(ax, figsize)
    im = ax.imshow(df.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks(range(df.shape[1]))
    ax.set_xticklabels([str(c).split("_", 1)[-1] for c in df.columns], rotation=90, fontsize=7)
    ax.set_yticks(range(df.shape[0]))
    ax.set_yticklabels([str(i).split("_", 1)[-1] for i in df.index], fontsize=8)
    ax.grid(False)
    ax.figure.colorbar(im, ax=ax, label=cbar_label)
    ax.set(title=title, ylabel=ylabel, xlabel=xlabel)
    _finish(alone)
    return ax


def plot_dendrogram(mod, title="Scores grouped by how they co-vary", ax=None, figsize=(6, 9)):
    """Dendrogram of the ScoreModules of clustering.cluster_scores."""
    from scipy.cluster import hierarchy
    ax, alone = _ax(ax, figsize)
    thr = mod.linkage[-(mod.n_modules - 1), 2] - 1e-9 if mod.n_modules > 1 else 0     # colours = modules
    hierarchy.dendrogram(mod.linkage, labels=[f.split("_", 1)[-1] for f in mod.features], orientation="right",
                         leaf_font_size=7, color_threshold=thr, above_threshold_color="gray", ax=ax)
    ax.set(title=title, xlabel="distance (1 - correlation)")
    ax.grid(False)
    _finish(alone)
    return ax


# ---------------------------------------------------------------------------------------------
# clusters on two principal axes
# ---------------------------------------------------------------------------------------------
def _cluster_colors(n):
    return (list(COLORS) + [plt.cm.tab20(i) for i in range(20)])[:n]


def plot_embedding(emb, x="PC1", y="PC2", hue="cluster", size=4, alpha=0.5, title="", ax=None, figsize=(6.5, 5),
                   names=None, color_map=None):
    """Points on two principal axes, coloured by cluster. names: {cluster: name} for the legend."""
    ax, alone = _ax(ax, figsize)
    groups = sorted(emb[hue].dropna().unique())
    color_map = color_map or dict(zip(groups, _cluster_colors(len(groups))))
    for c in groups:
        sub = emb[emb[hue] == c]
        ax.scatter(sub[x], sub[y], s=size, alpha=alpha, color=color_map[c], linewidths=0,
                   label=names.get(c, str(c)) if names else str(c))
    ax.set(xlabel=x, ylabel=y, title=title)
    if groups:
        ax.legend(title=hue, fontsize=8, title_fontsize=8, markerscale=3, ncol=2)
    _finish(alone)
    return ax


def plot_embedding_interactive(emb, explained=None, hue="cluster", names=None, size=6, alpha=0.5, figsize=(7.5, 5.5)):
    """Same plot with menus for the two axes, the clusters shown, the point size and the opacity (needs ipywidgets)."""
    try:
        import ipywidgets as w
        from IPython.display import display
    except ImportError as e:
        raise ImportError("This plot needs ipywidgets: pip install ipywidgets") from e
    pcs = [c for c in emb.columns if c.startswith("PC")]
    clusters = sorted(emb[hue].dropna().unique())
    colors = dict(zip(clusters, _cluster_colors(len(clusters))))       # the same colour for a cluster in every view

    def label(pc):
        i = int(pc[2:]) - 1
        return f"{pc} ({explained[i] * 100:.1f}% of the variance)" if explained is not None and i < len(explained) else pc

    wx = w.Dropdown(options=[(label(p), p) for p in pcs], value=pcs[0], description="x axis:")
    wy = w.Dropdown(options=[(label(p), p) for p in pcs], value=pcs[1], description="y axis:")
    wc = w.SelectMultiple(options=[(names.get(c, str(c)) if names else str(c), c) for c in clusters],
                          value=tuple(clusters), description="clusters:", rows=min(len(clusters), 8))
    ws = w.FloatSlider(value=size, min=1, max=30, step=1, description="point size:")
    wa = w.FloatSlider(value=alpha, min=0.05, max=1, step=0.05, description="opacity:")
    out = w.Output()

    def draw(*_):
        with out:
            out.clear_output(wait=True)
            sub = emb[emb[hue].isin(wc.value)]
            if sub.empty:
                print("Select at least one cluster.")
                return
            fig, ax = plt.subplots(figsize=figsize)
            plot_embedding(sub, x=wx.value, y=wy.value, hue=hue, size=ws.value, alpha=wa.value, names=names,
                           color_map=colors, ax=ax)
            ax.set_xlabel(label(wx.value))
            ax.set_ylabel(label(wy.value))
            plt.tight_layout()
            plt.show()

    for widget in (wx, wy, wc, ws, wa):
        widget.observe(draw, names="value")
    display(w.VBox([w.HBox([wx, wy]), w.HBox([ws, wa]), wc, out]))
    draw()


# ---------------------------------------------------------------------------------------------
# weekly statistics
# ---------------------------------------------------------------------------------------------
def weekly_stats(posts, score):
    """Weekly count and mean of a score (weeks start on Monday). The first week is dropped: it is incomplete."""
    return posts.set_index("TIMESTAMP")[score].resample("W-MON", closed="left", label="left").agg(["count", "mean"]).iloc[1:]


def rolling_zscore(s, weeks=8, min_periods=None):
    """z-score of each week against the `weeks` weeks before it (the week itself is excluded)."""
    previous = s.shift(1).rolling(weeks, min_periods=weeks // 2 if min_periods is None else min_periods)
    return (s - previous.mean()) / previous.std()
