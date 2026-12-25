"""Lift, confidence interval and p-value for a two-group purchase experiment.

Plain functions on counts, so they can be tested without any data files.
"""
from scipy.stats import norm


def lift_test(purchases_treated, n_treated, purchases_control, n_control, alpha=0.05):
    """Treated minus control purchase rate, with a two-sided z-test and a confidence interval.

    p-value: pooled standard error, because the null hypothesis is that both groups share one rate.
    Confidence interval: unpooled standard error, because the interval is about the observed
    difference, where the two rates may differ.
    """
    p_t, p_c = purchases_treated / n_treated, purchases_control / n_control
    lift = p_t - p_c

    pooled = (purchases_treated + purchases_control) / (n_treated + n_control)
    se_pooled = (pooled * (1 - pooled) * (1 / n_treated + 1 / n_control)) ** 0.5
    z = lift / se_pooled
    p_value = 2 * norm.sf(abs(z))

    se_unpooled = (p_t * (1 - p_t) / n_treated + p_c * (1 - p_c) / n_control) ** 0.5
    half_width = norm.ppf(1 - alpha / 2) * se_unpooled
    return {"rate_treated": p_t, "rate_control": p_c, "lift": lift, "z": z, "p_value": p_value,
            "ci_low": lift - half_width, "ci_high": lift + half_width,
            "relative_lift": lift / p_c}


def verdict_vs_break_even(ci_low, ci_high, break_even):
    """'profitable' only if the whole interval is above break-even; 'not profitable' only if it is all below."""
    if ci_low > break_even:
        return "profitable"
    if ci_high < break_even:
        return "not profitable"
    return "uncertain"
