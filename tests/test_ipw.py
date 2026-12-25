import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ipw
from balance import smd
from biased_sample import expit


def test_weighted_lift_hand_example():
    # treated y = [1, 0] with e = [0.5, 0.25] -> weights [2, 4] -> (2*1 + 4*0) / 6 = 1/3
    # control y = [1, 0] with e = [0.5, 0.8]  -> weights [2, 5] -> (2*1 + 5*0) / 7 = 2/7
    t = np.array([1, 1, 0, 0]); y = np.array([1, 0, 1, 0]); e = np.array([0.5, 0.25, 0.5, 0.8])
    assert ipw.weighted_lift(y, t, ipw.ipw_weights(t, e)) == pytest.approx(1 / 3 - 2 / 7)


def test_equal_weights_give_the_plain_difference_in_rates():
    t = np.array([1, 1, 1, 0, 0]); y = np.array([1, 1, 0, 1, 0])
    assert ipw.weighted_lift(y, t, np.ones(5)) == pytest.approx(2 / 3 - 1 / 2)


def test_estimate_does_not_depend_on_the_overall_scale_of_the_weights():
    t = np.array([1, 1, 0, 0]); y = np.array([1, 0, 1, 0]); w = np.array([2.0, 4.0, 2.0, 5.0])
    assert ipw.weighted_lift(y, t, w) == pytest.approx(ipw.weighted_lift(y, t, 10 * w))


def test_effective_sample_size():
    assert ipw.effective_sample_size(np.ones(50)) == pytest.approx(50)
    assert ipw.effective_sample_size([1, 1, 2]) == pytest.approx(16 / 6)       # (1+1+2)^2 / (1+1+4)


def test_top_share():
    assert ipw.top_share([1] * 99 + [101], share=0.01) == pytest.approx(101 / 200)    # the top 1 of 100 clients holds 101 of 200


def test_weighted_smd_matches_plain_smd_with_equal_weights():
    rng = np.random.default_rng(0)
    x = rng.normal(size=4000); t = rng.integers(0, 2, 4000); x[t == 1] += 0.3
    assert ipw.weighted_smd(x, t, np.ones(4000)) == pytest.approx(smd(x[t == 1], x[t == 0]), rel=5e-3)


def test_weighted_smd_hand_example_and_missing_values():
    # treated x = [0, 2] equal weights: mean 1, var 1. control x = [0, 0, 4] weights [1, 1, 0]: mean 0, var 0
    x = np.array([0.0, 2.0, 0.0, 0.0, 4.0]); t = np.array([1, 1, 0, 0, 0]); w = np.array([1, 1, 1, 1, 0.0])
    assert ipw.weighted_smd(x, t, w) == pytest.approx((1 - 0) / np.sqrt((1 + 0) / 2))
    x_nan = x.copy(); x_nan[4] = np.nan
    assert ipw.weighted_smd(x_nan, t, np.array([1, 1, 1, 1, 1.0])) == pytest.approx((1 - 0) / np.sqrt(0.5))


def test_weighted_smd_constant_column_is_nan():
    assert np.isnan(ipw.weighted_smd(np.ones(4), np.array([1, 1, 0, 0]), np.ones(4)))


def _synthetic_frame(n, seed):
    """Confounded experiment with a KNOWN effect. Spend raises both treatment chance and purchase chance."""
    rng = np.random.default_rng(seed)
    monetary = np.exp(rng.normal(8, 1, n))
    z = (np.log(monetary) - 8)
    treated = rng.random(n) < expit(1.0 * z)
    p0, p1 = expit(-0.2 + 0.8 * z), expit(0.3 + 0.8 * z)
    y = rng.random(n) < np.where(treated, p1, p0)
    df = pd.DataFrame({"age": rng.integers(20, 70, n).astype(float), "gender": rng.choice(["F", "M", "U"], n),
                       "recency_days": rng.integers(0, 22, n), "frequency": rng.integers(1, 50, n),
                       "monetary": monetary, "avg_receipt": monetary / 10, "avg_lines": rng.uniform(1, 8, n),
                       "avg_gap_days": rng.uniform(1, 20, n), "spend_last_30d": monetary / 3,
                       "spend_prev_30d": monetary / 4, "spend_trend": monetary / 12,
                       "treatment_flg": treated.astype(int), "target": y.astype(int)})
    return df, float(np.mean(p1 - p0))


def test_weighting_recovers_a_known_effect_where_the_naive_estimate_fails():
    df, true_effect = _synthetic_frame(60_000, seed=1)
    naive = df.target[df.treatment_flg == 1].mean() - df.target[df.treatment_flg == 0].mean()
    e = ipw.fit_propensity(df, "primary")
    est = ipw.weighted_lift(df.target, df.treatment_flg, ipw.ipw_weights(df.treatment_flg, e))
    assert abs(naive - true_effect) > 0.05            # confounding really biases the naive estimate
    assert abs(est - true_effect) < 0.02              # and the weighting removes it


def test_leaving_out_the_confounder_leaves_the_bias():
    df, true_effect = _synthetic_frame(60_000, seed=2)
    df = df.assign(avg_receipt=1.0, spend_last_30d=0.0, spend_prev_30d=0.0, spend_trend=0.0, frequency=1)  # no proxies
    e = ipw.fit_propensity(df, "F2_no_spend")
    est = ipw.weighted_lift(df.target, df.treatment_flg, ipw.ipw_weights(df.treatment_flg, e))
    assert abs(est - true_effect) > 0.05


def test_specs_use_the_columns_they_say_they_use():
    primary, secondary = ipw.columns_for("primary"), ipw.columns_for("secondary")
    assert "log_monetary" in primary and "log_monetary_sq" not in primary
    assert secondary == primary + ["log_monetary_sq"]
    assert "log_monetary" not in ipw.columns_for("F1_no_monetary") and "log_avg_receipt" in ipw.columns_for("F1_no_monetary")
    f2 = ipw.columns_for("F2_no_spend")
    assert not set(ipw.SPEND_COLS) & set(f2) and {"age", "recency_days", "avg_gap_days", "log_avg_lines"} <= set(f2)


def test_propensities_are_probabilities_and_features_handle_missing_values():
    df, _ = _synthetic_frame(3000, seed=3)
    df.loc[:50, "age"] = np.nan; df.loc[:80, "avg_gap_days"] = np.nan
    for spec in ipw.SPECS:
        e = ipw.fit_propensity(df, spec)
        assert len(e) == len(df) and ((e > 0) & (e < 1)).all()


def test_bootstrap_interval_is_reproducible_and_contains_the_estimate():
    df, _ = _synthetic_frame(4000, seed=4)
    a = ipw.bootstrap_interval(df, "primary", n_boot=12, seed=7)
    b = ipw.bootstrap_interval(df, "primary", n_boot=12, seed=7)
    assert a == b and a[0] < a[1]
    e = ipw.fit_propensity(df, "primary")
    est = ipw.weighted_lift(df.target, df.treatment_flg, ipw.ipw_weights(df.treatment_flg, e))
    assert a[0] < est < a[1]
