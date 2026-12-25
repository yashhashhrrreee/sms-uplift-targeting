"""The Step 5 pass/fail rules, fixed before any model saw the outcome.

Each input is an array of bootstrap values of one quantity, one value per resample of the test clients.
A bound "above 0" means the lower end of the 95% percentile interval is strictly greater than 0.
"""
import numpy as np


def lower_bound(x, level=0.95):
    return float(np.quantile(x, (1 - level) / 2))


def evaluate(qini_model, net_model, net_everyone, net_spenders, depth_model):
    """S0 to S3 for the selected model in one assumption case.

    S0 signal: Qini coefficient lower bound > 0.
    S1 beats texting everyone: depth > 0 and lower bound of (model - everyone) > 0.
    S2 beats recent big spenders: lower bound of (model - spenders, each at its own train-chosen depth) > 0.
    S3 makes money: lower bound of the model's net profit per client > 0 (the profit of texting no one).
    Worth using only if S0 and S3 both hold.
    """
    s0 = lower_bound(qini_model) > 0
    s1 = depth_model > 0 and lower_bound(net_model - net_everyone) > 0
    s2 = lower_bound(net_model - net_spenders) > 0
    s3 = lower_bound(net_model) > 0
    return {"S0_signal": bool(s0), "S1_beats_everyone": bool(s1), "S2_beats_big_spenders": bool(s2),
            "S3_makes_money": bool(s3), "worth_using": bool(s0 and s3),
            "beats_everyone": bool(s0 and s1), "beats_big_spenders": bool(s0 and s2)}


def predictions_match(top_minus_bottom, slope, predicted_mean, observed_overall):
    """Calibration verdict from bootstrap arrays (top_minus_bottom, slope, observed_overall) and a point predicted_mean.

    (a) top-minus-bottom observed lift: interval excludes 0 (here: lower bound > 0, since the top group is predicted higher)
    (b) slope of observed on predicted lift: interval contains 1
    (c) overall predicted mean lies inside the interval of the overall observed lift
    """
    a = lower_bound(top_minus_bottom) > 0
    lo, hi = np.quantile(slope, [0.025, 0.975])
    b = lo <= 1 <= hi
    lo_o, hi_o = np.quantile(observed_overall, [0.025, 0.975])
    c = lo_o <= predicted_mean <= hi_o
    return {"a_top_beats_bottom": bool(a), "b_slope_contains_1": bool(b), "c_overall_mean_inside_interval": bool(c),
            "predictions_match": bool(a and b and c)}
