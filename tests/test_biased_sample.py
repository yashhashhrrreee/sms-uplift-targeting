import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import biased_sample as bs


def test_every_client_has_a_real_chance_in_both_arms():
    z = np.linspace(-3, 3, 601)
    for arm in (0, 1):
        p = bs.keep_probabilities(np.full_like(z, arm), z)
        assert p.min() >= 0.04 and p.max() < 1


def test_score_is_clipped_and_standardised():
    monetary = np.exp(np.random.default_rng(0).normal(8, 1, 10_000))
    z = bs.confounder_score(monetary)
    assert z.min() >= -3 and z.max() <= 3
    assert abs(z.mean()) < 0.05 and abs(z.std() - 1) < 0.05


def test_treated_high_spenders_and_control_low_spenders_are_favoured():
    assert bs.keep_probabilities([1], [2.0])[0] > bs.keep_probabilities([1], [-2.0])[0]
    assert bs.keep_probabilities([0], [-2.0])[0] > bs.keep_probabilities([0], [2.0])[0]


def test_sampling_cannot_see_the_outcome():
    # the only inputs are the treatment flag, the score and a seed
    assert list(inspect.signature(bs.draw_sample).parameters) == ["treated", "z", "seed"]
    assert list(inspect.signature(bs.keep_probabilities).parameters) == ["treated", "z"]


def test_same_seed_same_sample_different_seed_different_sample():
    rng = np.random.default_rng(1)
    t, z = rng.integers(0, 2, 5000), rng.normal(size=5000)
    assert (bs.draw_sample(t, z, 1) == bs.draw_sample(t, z, 1)).all()
    assert (bs.draw_sample(t, z, 1) != bs.draw_sample(t, z, 2)).any()


def test_empirical_keep_rate_matches_the_probabilities():
    rng = np.random.default_rng(2)
    t, z = rng.integers(0, 2, 200_000), np.clip(rng.normal(size=200_000), -3, 3)
    kept = bs.draw_sample(t, z, 3)
    assert kept.mean() == pytest.approx(bs.keep_probabilities(t, z).mean(), abs=0.005)


def test_selection_probability_and_true_propensity_hand_values():
    # z = 0: treated keep expit(0.5) = 0.62246, control keep expit(-1) = 0.26894
    assert bs.selection_probability(0.0) == pytest.approx((0.62246 + 0.26894) / 2, abs=1e-4)
    assert bs.true_propensity(0.0) == pytest.approx(0.62246 / (0.62246 + 0.26894), abs=1e-4)


def test_true_propensity_is_not_exactly_logistic_linear_in_z():
    """Recorded on purpose: the logit of the true propensity is not a straight line in z."""
    z = np.array([-3.0, 0.0, 3.0])
    logit = np.log(bs.true_propensity(z) / (1 - bs.true_propensity(z)))
    assert abs((logit[2] - logit[1]) - (logit[1] - logit[0])) > 0.1
