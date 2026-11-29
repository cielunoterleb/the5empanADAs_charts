"""Analysis helpers: weekly aggregates, spike detection, event study, difference-in-differences."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata


# ---------- descriptive ----------
def auc_vs_label(x, is_negative):
    """P(score is higher for a negative link than for a positive one) (Mann-Whitney AUC). 0.5 = no signal."""
    x, y = np.asarray(x), np.asarray(is_negative, dtype=bool)
    r = rankdata(x)
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def temporal_profile(df, score, by):
    """Mean +- sem of `score` grouped by 'hour', 'dayofweek' or 'month'."""
    t = df["TIMESTAMP"].dt
    key = {"hour": t.hour, "dayofweek": t.dayofweek, "month": t.month}[by]
    return df.groupby(key)[score].agg(["mean", "sem", "count"])


def weekly_stats(df, score, min_posts=30, freq="W-MON"):
    """Weekly mean / count / sem (weeks start on Monday). Weeks with < min_posts posts are set to NaN."""
    w = (df.set_index("TIMESTAMP")[score]
           .resample(freq, closed="left", label="left").agg(["mean", "count", "sem"]))
    w.loc[w["count"] < min_posts, ["mean", "sem"]] = np.nan
    return w


# ---------- spikes ----------
def rolling_zscore(series, window=8, min_periods=4):
    """z_t = (x_t - mean of the previous `window` values) / std of the previous `window` values."""
    base = series.shift(1).rolling(window, min_periods=min_periods)
    return (series - base.mean()) / base.std()


# ---------- subreddit categories ----------
def subreddit_to_category(names, patterns):
    """Map each subreddit name to the FIRST category whose regex matches its (lower-cased) name."""
    low = pd.Series(pd.unique(pd.Series(names).astype(str)))
    cat = pd.Series(np.nan, index=low.values, dtype=object)
    for c, pat in patterns.items():
        hit = cat.isna().values & low.str.lower().str.contains(pat, regex=True).values
        cat[hit] = c
    return cat


# ---------- event analysis ----------
def weekly_gap(df, score, treat, ctrl, start, weeks_before=8, weeks_after=8, category_col="category"):
    """Event study: weekly (treated - control) gap relative to its pre-event average.
    Week k = days [7k, 7k+7) after `start`. se = sqrt(se_treat^2 + se_ctrl^2) (independent weekly means)."""
    start = pd.Timestamp(start)
    d = df[(df["TIMESTAMP"] >= start - pd.Timedelta(weeks=weeks_before))
           & (df["TIMESTAMP"] < start + pd.Timedelta(weeks=weeks_after))
           & df[category_col].isin([treat, ctrl])]
    rel = ((d["TIMESTAMP"] - start).dt.days // 7).rename("rel_week")
    g = d.groupby([rel, d[category_col]])[score].agg(["mean", "sem", "count"]).unstack(category_col)
    gap = g["mean"][treat] - g["mean"][ctrl]
    out = pd.DataFrame({
        "gap": gap - gap[gap.index < 0].mean(),
        "se": np.sqrt(g["sem"][treat] ** 2 + g["sem"][ctrl] ** 2),
        "n_treat": g["count"][treat], "n_ctrl": g["count"][ctrl]})
    return out


def did_regression(df, score, treat, ctrl, start, end, pre_days=28, covariates=("n_words",),
                   category_col="category"):
    """score_i = a + b1*Treated + b2*Post + delta*Treated:Post + g*covariates + e, SEs clustered by day."""
    import statsmodels.formula.api as smf
    start, end = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    d = df[(df[category_col].isin([treat, ctrl]))
           & (df["TIMESTAMP"] >= start - pd.Timedelta(days=pre_days)) & (df["TIMESTAMP"] < end)].copy()
    d["treated"] = (d[category_col] == treat).astype(int)
    d["post"] = (d["TIMESTAMP"] >= start).astype(int)
    d["day"] = d["TIMESTAMP"].dt.normalize().astype("int64")
    formula = f"{score} ~ treated * post" + "".join(f" + {c}" for c in covariates)
    return smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": d["day"]})


def did_row(res, **meta):
    """Tidy one-row summary of the Treated:Post coefficient."""
    lo, hi = res.conf_int().loc["treated:post"]
    return {**meta, "delta": res.params["treated:post"], "se": res.bse["treated:post"],
            "ci_low": lo, "ci_high": hi, "p": res.pvalues["treated:post"], "n": int(res.nobs)}


# ---------- lead-lag ----------
def lagged_xcorr(a, b, max_lag=14):
    """corr(a_t, b_{t+k}) for k in [-max_lag, max_lag]. Peak at k > 0  =>  `a` leads `b` by k days."""
    return pd.Series({k: a.corr(b.shift(-k)) for k in range(-max_lag, max_lag + 1)}, name="xcorr")


# ---------- score quality ----------
def weekly_snr(df, score, min_posts=30, freq="W-MON"):
    """Signal-to-noise of the weekly mean: Var(weekly means) / mean(sampling variance of those means).
    ~1 means week-to-week variation is pure sampling noise; clearly > 1 means a real temporal signal."""
    g = df.groupby(pd.Grouper(key="TIMESTAMP", freq=freq))[score].agg(["mean", "var", "count"])
    g = g[g["count"] >= min_posts]
    return g["mean"].var() / (g["var"] / g["count"]).mean()



def placebo_in_time(df, score, treat, ctrl, start, end, shifts_days, pre_days=28, covariates=("n_words",)):
    """DiD effect (delta) for fake events: the real window shifted back by each value in `shifts_days`.
    Fake windows that overlap the real event or fall before the data starts are skipped."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    for k in shifts_days:
        s, e = start - pd.Timedelta(days=k), end - pd.Timedelta(days=k)
        if e >= start or s - pd.Timedelta(days=pre_days) < df["TIMESTAMP"].min():
            continue
        res = did_regression(df, score, treat, ctrl, s, e, pre_days=pre_days, covariates=covariates)
        out.append({"shift_days": k, "delta": res.params["treated:post"]})
    return pd.DataFrame(out)


