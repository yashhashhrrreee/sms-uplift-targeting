"""Propensity model, normalised inverse-propensity weighting, and diagnostics.

The propensity model only sees pre-SMS features and the treatment flag. It never sees the
outcome or the sampling probabilities used to create the biased copy.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SPEND_COLS = ("log_monetary", "log_avg_receipt", "log_frequency",
              "asinh_spend_last_30d", "asinh_spend_prev_30d", "asinh_spend_trend")
# name -> (columns left out, add squared log_monetary?)
BASE_COLUMNS = ["age", "age_missing", "is_f", "is_m", "recency_days", "log_frequency", "log_monetary",
                "log_avg_receipt", "log_avg_lines", "avg_gap_days", "gap_missing",
                "asinh_spend_last_30d", "asinh_spend_prev_30d", "asinh_spend_trend"]
SPECS = {
    "primary": ((), False),
    "secondary": ((), True),                          # adds standardised log(monetary) squared
    "F1_no_monetary": (("log_monetary",), False),
    "F2_no_spend": (SPEND_COLS, False),
}


def analyst_features(df):
    """Columns an analyst could build from the pre-SMS feature table. Missing values stay missing here."""
    out = pd.DataFrame(index=df.index)
    out["age"] = df.age
    out["age_missing"] = df.age.isna().astype(int)
    out["is_f"] = (df.gender == "F").astype(int)
    out["is_m"] = (df.gender == "M").astype(int)
    out["recency_days"] = df.recency_days
    out["log_frequency"] = np.log1p(df.frequency)
    out["log_monetary"] = np.log1p(df.monetary)
    out["log_avg_receipt"] = np.log1p(df.avg_receipt)
    out["log_avg_lines"] = np.log1p(df.avg_lines)
    out["avg_gap_days"] = df.avg_gap_days
    out["gap_missing"] = df.avg_gap_days.isna().astype(int)
    out["asinh_spend_last_30d"] = np.arcsinh(df.spend_last_30d)
    out["asinh_spend_prev_30d"] = np.arcsinh(df.spend_prev_30d)
    out["asinh_spend_trend"] = np.arcsinh(df.spend_trend)
    lm = out.log_monetary
    out["log_monetary_sq"] = ((lm - lm.mean()) / lm.std()) ** 2     # standardised within the data passed in
    return out


def columns_for(spec):
    """Feature columns the propensity model uses under a given spec."""
    drop, add_square = SPECS[spec]
    cols = [c for c in BASE_COLUMNS if c not in drop]
    return cols + (["log_monetary_sq"] if add_square else [])


def fit_propensity(df, spec="primary"):
    """Fit a logistic regression of treatment on the spec's features; return P(treated) for each row of df."""
    X = analyst_features(df)[columns_for(spec)]
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X, df.treatment_flg)
    return model.predict_proba(X)[:, 1]


def ipw_weights(treated, e):
    """Treated: 1/e. Control: 1/(1-e)."""
    treated, e = np.asarray(treated), np.asarray(e)
    return np.where(treated == 1, 1 / e, 1 / (1 - e))


def weighted_lift(y, treated, w):
    """Normalised (Hajek) estimate: weighted mean in treated minus weighted mean in control,
    each divided by its own weight total, so the overall scale of the weights does not matter."""
    y, treated, w = np.asarray(y, dtype=float), np.asarray(treated), np.asarray(w, dtype=float)
    t, c = treated == 1, treated == 0
    return np.sum(w[t] * y[t]) / np.sum(w[t]) - np.sum(w[c] * y[c]) / np.sum(w[c])


def effective_sample_size(w):
    """Kish effective sample size: (sum w)^2 / sum w^2. Equals n when all weights are equal."""
    w = np.asarray(w, dtype=float)
    return w.sum() ** 2 / np.sum(w ** 2)


def weighted_smd(x, treated, w):
    """Weighted standardised mean difference (treated minus control); rows with missing x are ignored."""
    x, treated, w = np.asarray(x, dtype=float), np.asarray(treated), np.asarray(w, dtype=float)
    ok = ~np.isnan(x)
    stats = []
    for arm in (1, 0):
        m = ok & (treated == arm)
        mean = np.sum(w[m] * x[m]) / np.sum(w[m])
        var = np.sum(w[m] * (x[m] - mean) ** 2) / np.sum(w[m])
        stats.append((mean, var))
    spread = np.sqrt((stats[0][1] + stats[1][1]) / 2)
    return np.nan if not spread > 0 else (stats[0][0] - stats[1][0]) / spread


def top_share(w, share=0.01):
    """Fraction of the total weight carried by the largest `share` of clients."""
    w = np.sort(np.asarray(w, dtype=float))[::-1]
    k = max(1, int(np.ceil(share * len(w))))
    return w[:k].sum() / w.sum()


def _one_bootstrap(df, spec, seed):
    rng = np.random.default_rng(seed)
    resample = df.iloc[rng.integers(0, len(df), len(df))]
    e = fit_propensity(resample, spec)
    return weighted_lift(resample.target, resample.treatment_flg, ipw_weights(resample.treatment_flg, e))


def bootstrap_interval(df, spec, n_boot, seed, n_jobs=1, level=0.95):
    """Percentile interval. Each resample refits the propensity model, so the uncertainty from
    estimating the weights is included. Returns (low, high)."""
    seeds = np.random.SeedSequence(seed).generate_state(n_boot)
    lifts = Parallel(n_jobs=n_jobs)(delayed(_one_bootstrap)(df, spec, int(s)) for s in seeds)
    tail = (1 - level) / 2
    return tuple(np.quantile(lifts, [tail, 1 - tail]))
