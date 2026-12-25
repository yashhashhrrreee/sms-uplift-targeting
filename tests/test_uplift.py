import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import uplift as up
import step5_criteria as crit
from biased_sample import expit


def synthetic(n, seed, effect=0.8):
    """Randomised experiment with a KNOWN, varying uplift: x1 raises the effect of treatment."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["x0", "x1", "x2"])
    treated = rng.integers(0, 2, n)
    logit0 = -0.2 + 0.5 * X.x0
    p0, p1 = expit(logit0), expit(logit0 + effect * X.x1 + 0.1)
    y = (rng.random(n) < np.where(treated == 1, p1, p0)).astype(int)
    return X, treated, y, (p1 - p0).to_numpy()


# ----------------------------------------------------------------------------- curves
def test_lift_by_depth_hand_example():
    # ranking order = as given. top 2: treated y=1, control y=0 -> lift 1. top 4: treated [1,1] control [0,1] -> 1 - 0.5
    y = np.array([1, 0, 1, 1, 0, 0]); t = np.array([1, 0, 1, 0, 1, 0]); order = np.arange(6)
    lift = up.lift_by_depth(y, t, order, grid=np.array([0.0, 2 / 6, 4 / 6, 1.0]))
    assert lift[0] == 0                                    # defined as 0 at depth 0
    assert lift[1] == pytest.approx(1.0)                   # clients 0,1: treated rate 1, control rate 0
    assert lift[2] == pytest.approx(1.0 - 0.5)             # clients 0..3: treated [1,1], control [0,1]
    assert lift[3] == pytest.approx(2 / 3 - 1 / 3)         # everyone: treated [1,1,0], control [0,1,0]


def test_qini_is_zero_when_lift_is_the_same_at_every_depth():
    assert up.qini_coefficient(np.full(len(up.GRID), 0.03)) == pytest.approx(0)


def test_qini_hand_value():
    # lift 0.10 in the top half and 0.02 overall (last value): U - R = f*(lift - 0.02)
    lift = np.where(up.GRID <= 0.5, 0.10, 0.10 - (up.GRID - 0.5) * 0.16)
    lift[-1] = 0.02
    expected = float(np.sum((up.GRID[1:] - up.GRID[:-1]) * (up.GRID[1:] * (lift[1:] - 0.02) + up.GRID[:-1] * (lift[:-1] - 0.02)) / 2))
    assert up.qini_coefficient(lift) == pytest.approx(expected)
    assert up.qini_coefficient(lift) > 0


def test_good_ranking_beats_random_ranking_on_known_uplift():
    X, t, y, true_uplift = synthetic(40_000, seed=1)
    good = up.qini_coefficient(up.lift_by_depth(y, t, up.order_by_score(true_uplift)))
    rng = np.random.default_rng(2)
    random = up.qini_coefficient(up.lift_by_depth(y, t, up.order_by_score(rng.random(len(y)))))
    assert good > 0.01                                     # perfect knowledge of uplift pays
    assert abs(random) < 0.004                             # random scores are about zero (noise level)
    assert good > 5 * abs(random)


def test_net_profit_formula():
    # text the top 20%; their lift is 5 points; profit 80 per extra purchase; cost 3: 0.2 * (0.05*80 - 3) = 0.2
    assert up.net_profit(0.05, 0.2, 80, 3) == pytest.approx(0.2)
    assert up.net_profit(0.05, 0.0, 80, 3) == 0


def test_choose_depth():
    d = np.array([0, .25, .5, .75, 1.0])
    assert up.choose_depth(d, [0, 0.3, 0.5, 0.2, -0.1]) == 0.5
    assert up.choose_depth(d, [0, -0.1, -0.2, -0.3, -0.4]) == 0.0      # nothing makes money: text no one
    assert up.choose_depth(d, [0, 0.2, 0.2, 0.1, 0.0]) == 0.25         # ties go to the smaller depth
    assert up.choose_depth(d, [0, 0, 0, 0, 0]) == 0.0                  # zero is not a profit
    assert up.choose_depth(np.array([0.25, 0.5]), [0.0, 0.0]) == 0.0   # even when 0 is not on the grid


# ----------------------------------------------------------------------------- models
@pytest.mark.parametrize("make_model", [lambda: up.logistic_model(1.0), lambda: up.boosting_model(2, 100)])
def test_t_learner_finds_the_known_uplift_pattern(make_model):
    X, t, y, true_uplift = synthetic(30_000, seed=3)
    model = up.TLearner(make_model).fit(X.iloc[:20_000], t[:20_000], y[:20_000])
    pred = model.predict_uplift(X.iloc[20_000:])
    assert np.corrcoef(pred, true_uplift[20_000:])[0, 1] > 0.5
    q = up.qini_coefficient(up.lift_by_depth(y[20_000:], t[20_000:], up.order_by_score(pred)))
    assert q > 0.003


def test_models_handle_missing_values_inside_the_pipeline():
    X, t, y, _ = synthetic(4000, seed=4)
    X.loc[::7, "x1"] = np.nan
    for make in (lambda: up.logistic_model(1.0), lambda: up.boosting_model(2, 50)):
        pred = up.TLearner(make).fit(X, t, y).predict_uplift(X)
        assert np.isfinite(pred).all()


def test_cross_validation_scores_use_only_held_out_clients():
    X, t, y, _ = synthetic(6000, seed=5)
    mean_q, folds, oof = up.cv_qini(lambda: up.logistic_model(1.0), X, t, y, t * 2 + y, n_splits=3, seed=0)
    assert len(folds) == 3 and np.isfinite(mean_q)
    assert np.all(oof != 0)                      # every client got a score from a model that did not train on them


# ----------------------------------------------------------------------------- split
def test_split_is_stratified_disjoint_and_repeatable():
    rng = np.random.default_rng(0)
    t, y = rng.integers(0, 2, 10_000), rng.integers(0, 2, 10_000)
    m = up.make_split(t, y, seed=42)
    assert (m == up.make_split(t, y, seed=42)).all()
    assert m.mean() == pytest.approx(0.3, abs=0.001)
    for tt in (0, 1):
        for yy in (0, 1):
            cell = (t == tt) & (y == yy)
            assert m[cell].mean() == pytest.approx(0.3, abs=0.005)       # each of the four groups is 30% test


# ----------------------------------------------------------------------------- bootstrap
def test_bootstrap_is_reproducible_and_brackets_the_point_estimate():
    X, t, y, true_uplift = synthetic(5000, seed=6)
    orders = {"truth": up.order_by_score(true_uplift)}
    a = up.bootstrap_lifts(y, t, orders, 40, seed=1)["truth"]
    b = up.bootstrap_lifts(y, t, orders, 40, seed=1)["truth"]
    assert (a == b).all()
    point = up.lift_by_depth(y, t, orders["truth"])
    lo, hi = up.percentile_interval(a)
    inside = (lo[10:] <= point[10:]) & (point[10:] <= hi[10:])
    assert inside.mean() > 0.9
    assert (up.lift_by_depth(y, t, orders["truth"], weights=np.ones(len(y))) == point).all()


# ----------------------------------------------------------------------------- decision rules
def test_criteria_rules_each_fail_on_their_own():
    rng = np.random.default_rng(0)
    pos = lambda mean: mean + 0.01 * rng.standard_normal(1000)      # tightly above 0 if mean is large
    base = dict(qini_model=pos(0.1), net_model=pos(0.5), net_everyone=pos(0.0), net_spenders=pos(0.0), depth_model=0.3)
    ok = crit.evaluate(**base)
    assert ok["S0_signal"] and ok["S1_beats_everyone"] and ok["S2_beats_big_spenders"] and ok["S3_makes_money"]
    assert ok["worth_using"] and ok["beats_everyone"] and ok["beats_big_spenders"]
    assert not crit.evaluate(**{**base, "qini_model": pos(0.0)})["worth_using"]               # no signal
    assert not crit.evaluate(**{**base, "net_model": pos(0.0)})["S3_makes_money"]             # does not make money
    assert not crit.evaluate(**{**base, "net_everyone": pos(0.5)})["S1_beats_everyone"]       # a tie with everyone
    assert not crit.evaluate(**{**base, "net_spenders": pos(0.5)})["S2_beats_big_spenders"]
    assert not crit.evaluate(**{**base, "depth_model": 0.0})["S1_beats_everyone"]             # "text no one" is not targeting
    # S3 can hold while S1 does not: it makes money but no more than texting everyone does
    both = crit.evaluate(**{**base, "net_everyone": pos(0.5)})
    assert both["S3_makes_money"] and not both["S1_beats_everyone"]


def test_zero_depth_policy_can_never_pass_s3():
    z = np.zeros(1000)
    r = crit.evaluate(qini_model=np.full(1000, 0.01), net_model=z, net_everyone=z - 0.2, net_spenders=z - 0.2, depth_model=0.0)
    assert not r["S3_makes_money"] and not r["worth_using"]          # its net profit is exactly 0, not above 0


def test_predictions_match_needs_all_three_parts():
    rng = np.random.default_rng(1)
    tb = 0.05 + 0.01 * rng.standard_normal(1000)
    slope = 1.0 + 0.2 * rng.standard_normal(1000)
    obs = 0.033 + 0.004 * rng.standard_normal(1000)
    assert crit.predictions_match(tb, slope, 0.034, obs)["predictions_match"]
    assert not crit.predictions_match(tb - 0.05, slope, 0.034, obs)["a_top_beats_bottom"]
    assert not crit.predictions_match(tb, slope - 0.6, 0.034, obs)["b_slope_contains_1"]          # over-confident predictions
    assert not crit.predictions_match(tb, slope, 0.06, obs)["c_overall_mean_inside_interval"]


# ----------------------------------------------------------------------------- calibration groups
def test_quantile_groups_are_equal_and_ordered():
    score = np.array([0.5, 0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 0.0])
    g = up.quantile_groups(score, n_groups=5)
    assert np.bincount(g).tolist() == [2, 2, 2, 2, 2]
    assert g[2] == 0 and g[6] == 0 and g[9] == 4 and g[1] == 4         # 0.9 and 0.8 are the top fifth; 0.0 and 0.1 the bottom


def test_group_summary_hand_example():
    # group 0: treated y [1, 1], control y [0, 1]  -> lift 1 - 0.5 = 0.5 ; group 1: treated [0], control [0] -> 0
    y = np.array([1, 1, 0, 1, 0, 0]); t = np.array([1, 1, 0, 0, 1, 0])
    score = np.array([0.4, 0.4, 0.4, 0.4, 0.1, 0.1]); group = np.array([0, 0, 0, 0, 1, 1])
    size, mean_score, lift = up.group_summary(y, t, score, group, n_groups=2)
    assert size.tolist() == [4, 2] and mean_score.tolist() == pytest.approx([0.4, 0.1])
    assert lift.tolist() == pytest.approx([0.5, 0.0])


def test_calibration_slope():
    s = np.array([0.0, 0.02, 0.04, 0.06, 0.08]); n = np.full(5, 100.0)
    assert up.calibration_slope(s, s, n) == pytest.approx(1.0)          # observed = predicted
    assert up.calibration_slope(s, 0.5 * s + 0.01, n) == pytest.approx(0.5)   # predictions twice as spread out as reality
    assert up.calibration_slope(s, np.full(5, 0.03), n) == pytest.approx(0.0) # predictions carry no information


def test_calibration_slope_weights_larger_groups_more():
    s = np.array([0.0, 0.1, 0.2]); lift = np.array([0.0, 0.1, 0.0])
    assert up.calibration_slope(s, lift, np.array([1, 1, 1])) == pytest.approx(0.0)
    assert up.calibration_slope(s, lift, np.array([1, 100, 1])) == pytest.approx(0.0)   # symmetric around the middle
    assert up.calibration_slope(s, np.array([0.0, 0.0, 0.2]), np.array([100, 1, 100])) == pytest.approx(1.0, abs=0.05)
