"""Uplift models and the curve maths used to judge them.

Vocabulary:
- "depth" f = the share of clients we text, taking those with the highest predicted uplift first.
- "lift in the top f" = purchase rate of treated minus control among those clients. It is a valid
  causal estimate because treatment was randomised, whichever clients we look at.
- uplift curve U(f) = f x (lift in the top f): extra purchases per client of the WHOLE group.
- random line R(f) = f x (overall lift): what picking clients at random gives.
- Qini coefficient = area between U and R: extra purchases per client, averaged over depths, that
  the ranking gains over random picking. Zero means no better than random.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import ipw

_trapezoid = getattr(np, "trapezoid", None) or np.trapz     # numpy 2 renamed trapz

GRID = np.round(np.arange(0, 101) / 100, 2)      # depths 0%, 1%, ..., 100%
DEPTHS = GRID[::5]                               # depths used for choosing and reporting: 0%, 5%, ..., 100%

EXTRA_COLUMNS = ["tenure_days", "log_freq_last_30d", "log_freq_prev_30d", "log_n_stores", "log_n_products",
                 "share_points_spent", "weekend_share"]
RAW_COLUMNS = ["client_id", "treatment_flg", "target", "gender", "age", "recency_days", "frequency", "monetary",
               "avg_receipt", "avg_lines", "avg_gap_days", "spend_last_30d", "spend_prev_30d", "spend_trend",
               "tenure_days", "frequency_last_30d", "frequency_prev_30d", "n_stores", "n_products",
               "share_receipts_with_points_spent", "weekend_share"]


# ---------------------------------------------------------------- split and features
def make_split(treatment, target, seed=42, test_size=0.3):
    """Boolean mask of test clients, stratified by treatment and outcome together."""
    treatment, target = np.asarray(treatment), np.asarray(target)
    idx = np.arange(len(treatment))
    _, test_idx = train_test_split(idx, test_size=test_size, random_state=seed, stratify=treatment * 2 + target)
    mask = np.zeros(len(treatment), dtype=bool)
    mask[test_idx] = True
    return mask


def model_features(df):
    """Pre-SMS features only, with fixed transforms (nothing here is fitted, so nothing can leak)."""
    out = ipw.analyst_features(df)[ipw.BASE_COLUMNS].copy()
    out["tenure_days"] = df.tenure_days
    out["log_freq_last_30d"] = np.log1p(df.frequency_last_30d)
    out["log_freq_prev_30d"] = np.log1p(df.frequency_prev_30d)
    out["log_n_stores"] = np.log1p(df.n_stores)
    out["log_n_products"] = np.log1p(df.n_products)
    out["share_points_spent"] = df.share_receipts_with_points_spent
    out["weekend_share"] = df.weekend_share
    return out


# ---------------------------------------------------------------- models
def logistic_model(C):
    """Median imputing and scaling are fitted inside the pipeline, so only on the rows it is trained on."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def boosting_model(max_depth, max_iter):
    return HistGradientBoostingClassifier(max_depth=max_depth, max_iter=max_iter, learning_rate=0.05,
                                          min_samples_leaf=200, l2_regularization=1.0, random_state=0)


class TLearner:
    """Two-model uplift: one purchase model for treated clients, one for control. Uplift = difference."""

    def __init__(self, make_model):
        self.make_model = make_model

    def fit(self, X, treated, y):
        treated, y = np.asarray(treated), np.asarray(y)
        self.model_treated = self.make_model().fit(X[treated == 1], y[treated == 1])
        self.model_control = self.make_model().fit(X[treated == 0], y[treated == 0])
        self.make_model = None                     # keep only the fitted models, so the object can be saved to disk
        return self

    def predict_uplift(self, X):
        return self.model_treated.predict_proba(X)[:, 1] - self.model_control.predict_proba(X)[:, 1]


# ---------------------------------------------------------------- curves
def order_by_score(score):
    """Indices from highest to lowest predicted uplift (ties keep their original order)."""
    return np.argsort(-np.asarray(score, dtype=float), kind="stable")


def lift_by_depth(y, treated, order, weights=None, grid=GRID):
    """Observed lift (treated rate minus control rate) among the top-f clients for each depth f in `grid`.

    `weights` are optional bootstrap counts. The value at depth 0 is set to 0.
    """
    y, treated = np.asarray(y, dtype=float), np.asarray(treated, dtype=float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    yo, to, wo = y[order], treated[order], w[order]
    n_t, y_t = np.cumsum(wo * to), np.cumsum(wo * to * yo)
    n_c, y_c = np.cumsum(wo * (1 - to)), np.cumsum(wo * (1 - to) * yo)
    k = np.maximum(np.ceil(np.asarray(grid) * len(y)).astype(int), 1) - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = y_t[k] / n_t[k] - y_c[k] / n_c[k]
    return np.where(np.asarray(grid) == 0, 0.0, lift)


def qini_coefficient(lift, grid=GRID):
    """Area between the uplift curve and the random line. `lift` may be 1-D or (n_resamples, len(grid))."""
    lift = np.asarray(lift)
    gap = grid * (lift - lift[..., -1:])          # U(f) - R(f), with the overall lift being the last value
    return _trapezoid(gap, grid, axis=-1)


def net_profit(lift, depth, profit, cost):
    """Net profit per client of the whole group when texting the top `depth` share."""
    return depth * (lift * profit - cost)


def choose_depth(depths, net):
    """Depth with the highest net profit; 0 (text no one) if nothing makes money; the smaller depth on ties."""
    net = np.asarray(net)
    best = int(np.argmax(net))
    return float(depths[best]) if net[best] > 0 else 0.0


# ---------------------------------------------------------------- cross-validation
def cv_qini(make_model, X, treated, y, strata, n_splits=5, seed=42):
    """Mean validation Qini coefficient over stratified folds, plus out-of-fold uplift scores for every client."""
    treated, y = np.asarray(treated), np.asarray(y)
    oof, fold_scores = np.zeros(len(y)), []
    for train, valid in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, strata):
        model = TLearner(make_model).fit(X.iloc[train], treated[train], y[train])
        scores = model.predict_uplift(X.iloc[valid])
        oof[valid] = scores
        lift = lift_by_depth(y[valid], treated[valid], order_by_score(scores))
        fold_scores.append(float(qini_coefficient(lift)))
    return float(np.mean(fold_scores)), fold_scores, oof


# ---------------------------------------------------------------- bootstrap on a fixed test set
def bootstrap_lifts(y, treated, orders, n_boot, seed):
    """Lift-by-depth for each policy on `n_boot` resamples of the clients, same resample for every policy.

    Resampling is done with counts (how many times each client is drawn), so the fixed ranking
    does not have to be re-sorted. Returns {policy: array (n_boot, len(GRID))}.
    """
    n = len(y)
    rng = np.random.default_rng(seed)
    out = {name: np.empty((n_boot, len(GRID))) for name in orders}
    for b in range(n_boot):
        counts = rng.multinomial(n, np.full(n, 1 / n))
        for name, order in orders.items():
            out[name][b] = lift_by_depth(y, treated, order, weights=counts)
    return out


def percentile_interval(x, level=0.95):
    tail = (1 - level) / 2
    return tuple(np.quantile(x, [tail, 1 - tail], axis=0))


# ---------------------------------------------------------------- calibration by group
def quantile_groups(score, n_groups=5):
    """Group id 0..n_groups-1 by rank of predicted uplift: 0 = highest-scored fifth, and so on."""
    rank = np.empty(len(score), dtype=int)
    rank[order_by_score(score)] = np.arange(len(score))
    return (rank * n_groups // len(score)).astype(int)


def group_summary(y, treated, score, group, n_groups=5, weights=None):
    """Per group: total weight, mean predicted uplift, and observed lift (treated rate minus control rate)."""
    y, treated, score, group = (np.asarray(a) for a in (y, treated, score, group))
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    size, mean_score, lift = np.zeros(n_groups), np.zeros(n_groups), np.zeros(n_groups)
    for g in range(n_groups):
        m = group == g
        size[g] = w[m].sum()
        mean_score[g] = np.sum(w[m] * score[m]) / size[g]
        t, c = m & (treated == 1), m & (treated == 0)
        lift[g] = np.sum(w[t] * y[t]) / np.sum(w[t]) - np.sum(w[c] * y[c]) / np.sum(w[c])
    return size, mean_score, lift


def calibration_slope(mean_score, lift, size):
    """Size-weighted least-squares slope of observed lift on mean predicted uplift. 1 = predictions are on the right scale."""
    mean_score, lift, size = (np.asarray(a, dtype=float) for a in (mean_score, lift, size))
    xm, ym = np.average(mean_score, weights=size), np.average(lift, weights=size)
    return np.sum(size * (mean_score - xm) * (lift - ym)) / np.sum(size * (mean_score - xm) ** 2)
