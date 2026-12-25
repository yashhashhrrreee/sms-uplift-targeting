import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ab_design import break_even_lift, power_of_test, min_detectable_lift


def test_break_even_lift_hand_example():
    # 2 per SMS, 50 profit per extra purchase: need 4 extra purchases per 100 clients texted
    assert break_even_lift(2, 50) == pytest.approx(0.04)


def test_power_is_alpha_when_there_is_no_effect():
    assert power_of_test(0.0, 1000, 1000, 0.5, alpha=0.05) == pytest.approx(0.05)


def test_min_detectable_lift_matches_textbook_case():
    # textbook: about 1,565 per group to tell 50% from 55% (two-sided 5%, 80% power)
    assert min_detectable_lift(1565, 1565, 0.5) == pytest.approx(0.05, abs=0.001)


def test_min_detectable_lift_reaches_the_requested_power():
    d = min_detectable_lift(5000, 4000, 0.3, power=0.9)
    assert power_of_test(d, 5000, 4000, 0.3) == pytest.approx(0.9, abs=1e-6)


def test_bigger_groups_detect_smaller_lifts():
    assert min_detectable_lift(100_000, 100_000, 0.6) < min_detectable_lift(10_000, 10_000, 0.6)


def test_n_per_group_textbook_and_round_trip():
    from ab_design import n_per_group
    n = n_per_group(0.5, 0.05)
    assert n == pytest.approx(1565, abs=5)
    # with that many per group the test has about the requested power
    assert power_of_test(0.05, n, n, 0.5) == pytest.approx(0.8, abs=0.01)
