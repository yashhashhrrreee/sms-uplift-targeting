"""The pass/fail rules for Step 4, written down before the outcome was used.

All differences are in proportions (0.003 = 0.30 percentage points). Do not change the numbers
below after seeing results; if a rule fails, report that it failed.
"""

BIAS_MIN_UNWEIGHTED_SMD = 0.5        # the designed imbalance on the confounder score must be at least this
NAIVE_MIN_ERROR = 0.010              # naive estimate must be off by at least 1.0 point, and its CI must miss the benchmark
BALANCE_MAX_SMD = 0.10               # every base feature, after weighting
BALANCE_MAX_SMD_CONFOUNDER = 0.05    # log(monetary), after weighting
MEAN_ERROR_MAX = 0.003               # average error over seeds within +/- 0.30 points
SEED_ERROR_MAX = 0.0075              # every seed within 0.75 points
MIN_SEEDS_CI_COVER = 8               # at least 8 of 10 intervals contain the benchmark
BIAS_REMOVED_SHARE = 0.75            # mean |error| at most (1 - 0.75) of the naive mean |error|


def bias_strength(results):
    naive = results[results.spec == "naive"]
    return {"min_abs_unweighted_smd_z": float(naive.unweighted_smd_z.abs().min()),
            "pass": bool(naive.unweighted_smd_z.abs().min() >= BIAS_MIN_UNWEIGHTED_SMD)}


def naive_clearly_wrong(results):
    naive = results[results.spec == "naive"]
    smallest = float(naive.error.abs().min())
    covered = int(naive.ci_contains_benchmark.sum())
    return {"smallest_abs_error": smallest, "seeds_ci_contains_benchmark": covered,
            "pass": bool(smallest >= NAIVE_MIN_ERROR and covered == 0)}


def balance_after_weighting(smd, base_columns, spec="primary"):
    """`smd` is the long table of standardised differences (seed, spec, feature, smd)."""
    s = smd[(smd.spec == spec) & smd.feature.isin(base_columns)]
    worst_any = float(s.smd.abs().max())
    worst_conf = float(s[s.feature == "log_monetary"].smd.abs().max())
    return {"worst_abs_smd_any_feature": worst_any, "worst_abs_smd_log_monetary": worst_conf,
            "pass": bool(worst_any < BALANCE_MAX_SMD and worst_conf < BALANCE_MAX_SMD_CONFOUNDER)}


def recovery(results, spec):
    """The four recovery rules for one propensity model."""
    r = results[results.spec == spec]
    naive_mae = float(results[results.spec == "naive"].error.abs().mean())
    out = {"mean_error": float(r.error.mean()), "worst_seed_abs_error": float(r.error.abs().max()),
           "seeds_ci_contains_benchmark": int(r.ci_contains_benchmark.sum()), "n_seeds": int(len(r)),
           "mean_abs_error": float(r.error.abs().mean()), "naive_mean_abs_error": naive_mae}
    out["rule1_mean_error"] = abs(out["mean_error"]) <= MEAN_ERROR_MAX
    out["rule2_every_seed"] = out["worst_seed_abs_error"] <= SEED_ERROR_MAX
    out["rule3_interval_cover"] = out["seeds_ci_contains_benchmark"] >= MIN_SEEDS_CI_COVER
    out["rule4_bias_removed"] = out["mean_abs_error"] <= (1 - BIAS_REMOVED_SHARE) * naive_mae
    out["recovered"] = bool(out["rule1_mean_error"] and out["rule2_every_seed"]
                            and out["rule3_interval_cover"] and out["rule4_bias_removed"])
    out["failure_shown"] = not out["rule1_mean_error"]
    return out
