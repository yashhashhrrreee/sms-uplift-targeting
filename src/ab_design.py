"""Planning numbers for the A/B test. Nothing here reads the outcome.

Both functions use the normal approximation for a difference of two proportions.
"""
from scipy.optimize import brentq
from scipy.stats import norm


def break_even_lift(cost_per_sms, profit_per_extra_purchase):
    """Smallest lift (as a proportion, 0.02 = 2 points) at which the extra profit pays for the SMS.

    Every client in the treated group costs `cost_per_sms`; only the extra purchases caused by
    the SMS earn profit. So the lift must be at least cost / profit per extra purchase.
    """
    return cost_per_sms / profit_per_extra_purchase


def power_of_test(lift, n_treated, n_control, baseline, alpha=0.05):
    """Chance a two-sided z-test flags a true difference of `lift` when the control rate is `baseline`."""
    p0, p1 = baseline, baseline + lift
    se = (p0 * (1 - p0) / n_control + p1 * (1 - p1) / n_treated) ** 0.5
    z = norm.ppf(1 - alpha / 2)
    return norm.cdf(lift / se - z) + norm.cdf(-lift / se - z)


def n_per_group(baseline, lift, alpha=0.05, power=0.8):
    """Clients needed in EACH group to detect `lift` over `baseline` (two-sided z-test, equal groups)."""
    p0, p1 = baseline, baseline + lift
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return z ** 2 * (p0 * (1 - p0) + p1 * (1 - p1)) / lift ** 2


def min_detectable_lift(n_treated, n_control, baseline, alpha=0.05, power=0.8):
    """Smallest positive lift the test would detect with the given power."""
    return brentq(lambda d: power_of_test(d, n_treated, n_control, baseline, alpha) - power,
                  1e-6, min(0.5, 1 - baseline - 1e-6))
