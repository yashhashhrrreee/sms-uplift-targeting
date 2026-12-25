import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import step4_criteria as c


def make_results(naive_err, primary_err, covered_primary=10, n=10, naive_covers=False):
    rows = []
    for i in range(n):
        rows.append({"seed": i, "spec": "naive", "error": naive_err, "ci_contains_benchmark": naive_covers,
                     "unweighted_smd_z": 0.8})
        rows.append({"seed": i, "spec": "primary", "error": primary_err, "ci_contains_benchmark": i < covered_primary})
    return pd.DataFrame(rows)


def test_good_method_passes_every_rule():
    r = c.recovery(make_results(0.03, 0.001), "primary")
    assert r["recovered"] and not r["failure_shown"]


def test_each_rule_can_fail_on_its_own():
    assert not c.recovery(make_results(0.03, 0.0035), "primary")["rule1_mean_error"]            # biased on average
    mixed = make_results(0.03, 0.0)
    mixed.loc[(mixed.spec == "primary") & (mixed.seed == 0), "error"] = 0.008                  # one bad seed, mean still fine
    r = c.recovery(mixed, "primary")
    assert r["rule1_mean_error"] and not r["rule2_every_seed"] and not r["recovered"]
    assert not c.recovery(make_results(0.03, 0.001, covered_primary=7), "primary")["rule3_interval_cover"]
    assert not c.recovery(make_results(0.004, 0.002), "primary")["rule4_bias_removed"]         # removed only half the bias


def test_boundary_values_follow_the_stated_inequalities():
    assert c.recovery(make_results(0.03, 0.003), "primary")["rule1_mean_error"]                 # 0.30 points is allowed
    assert not c.recovery(make_results(0.03, 0.0031), "primary")["rule1_mean_error"]
    assert c.recovery(make_results(0.03, 0.0075), "primary")["rule2_every_seed"]
    assert c.recovery(make_results(0.03, 0.001, covered_primary=8), "primary")["rule3_interval_cover"]


def test_failure_shown_is_about_the_average_error_only():
    r = c.recovery(make_results(0.03, -0.02), "primary")
    assert r["failure_shown"] and not r["recovered"]


def test_naive_must_be_wrong_by_a_point_and_miss_in_every_seed():
    assert c.naive_clearly_wrong(make_results(0.02, 0.0))["pass"]
    assert not c.naive_clearly_wrong(make_results(0.009, 0.0))["pass"]                          # error under 1 point
    assert not c.naive_clearly_wrong(make_results(0.02, 0.0, naive_covers=True))["pass"]        # interval covers the benchmark


def test_bias_strength_and_balance():
    assert c.bias_strength(make_results(0.02, 0.0))["pass"]
    smd = pd.DataFrame({"seed": [1, 1, 1], "spec": ["primary"] * 3,
                        "feature": ["log_monetary", "age", "log_monetary_sq"], "smd": [0.04, 0.09, 0.30]})
    ok = c.balance_after_weighting(smd, ["log_monetary", "age"])
    assert ok["pass"]                                                                         # the squared term is not a base feature
    smd.loc[0, "smd"] = 0.06
    assert not c.balance_after_weighting(smd, ["log_monetary", "age"])["pass"]                # confounder limit is 0.05
    smd.loc[0, "smd"] = 0.01; smd.loc[1, "smd"] = 0.10
    assert not c.balance_after_weighting(smd, ["log_monetary", "age"])["pass"]                # any feature must be under 0.10
