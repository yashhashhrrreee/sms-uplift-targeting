import sys
from pathlib import Path

import pytest
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ab_test import lift_test, verdict_vs_break_even


def test_hand_example():
    # 60/100 vs 40/100. Pooled rate 0.5, pooled SE = sqrt(0.25 * 2/100) = 0.07071, z = 0.2 / 0.07071 = 2.828
    # unpooled SE = sqrt(0.24/100 + 0.24/100) = 0.06928, so CI = 0.2 +/- 1.96 * 0.06928
    r = lift_test(60, 100, 40, 100)
    assert r["lift"] == pytest.approx(0.2)
    assert r["z"] == pytest.approx(2.8284, abs=1e-3)
    assert r["p_value"] == pytest.approx(0.00468, abs=1e-4)
    assert r["ci_low"] == pytest.approx(0.2 - 1.96 * 0.069282, abs=1e-3)
    assert r["ci_high"] == pytest.approx(0.2 + 1.96 * 0.069282, abs=1e-3)
    assert r["relative_lift"] == pytest.approx(0.5)


def test_sign_is_treated_minus_control():
    assert lift_test(40, 100, 60, 100)["lift"] < 0


def test_equal_rates_give_p_of_one_and_ci_around_zero():
    r = lift_test(50, 100, 50, 100)
    assert r["p_value"] == pytest.approx(1.0)
    assert r["ci_low"] < 0 < r["ci_high"]


def test_agrees_with_statsmodels_on_unequal_groups():
    x_t, n_t, x_c, n_c = 6300, 10000, 6050, 9900
    r = lift_test(x_t, n_t, x_c, n_c)
    _, p = proportions_ztest([x_t, x_c], [n_t, n_c])
    assert r["p_value"] == pytest.approx(p, rel=1e-6)
    low, high = confint_proportions_2indep(x_t, n_t, x_c, n_c, method="wald")
    assert r["ci_low"] == pytest.approx(low, abs=1e-6)
    assert r["ci_high"] == pytest.approx(high, abs=1e-6)


def test_verdict_needs_the_whole_interval_on_one_side():
    assert verdict_vs_break_even(0.04, 0.06, 0.035) == "profitable"
    assert verdict_vs_break_even(0.01, 0.03, 0.035) == "not profitable"
    assert verdict_vs_break_even(0.02, 0.05, 0.035) == "uncertain"
    assert verdict_vs_break_even(0.035, 0.05, 0.035) == "uncertain"     # touching the threshold is not clearing it
