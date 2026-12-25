"""Step 5, part 2: score the TEST set, exactly once, using only what step5_train.py froze.

usage: python src/step5_test.py raw

This is the only place test outcomes are read. It refuses to run if its results already exist.
Writes reports/step5_test_*.csv and, last of all, reports/step5_test_summary.json.
"""
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_criteria as crit
import uplift as up
from step5_train import load_labelled, out_dirs

ROOT = Path(__file__).resolve().parents[1]
N_BOOT = 1000
BOOT_SEED = 20190318
POLICIES = ["logistic", "gradient_boosting", "recent_big_spenders"]


def guard(summary_path, allow_rerun=False):
    """The test set is used once. If results already exist, stop."""
    if Path(summary_path).exists() and not allow_rerun:
        raise RuntimeError(f"{summary_path} exists: the test set has already been scored. "
                           "It is used once; rerunning needs allow_rerun=True and must be reported.")


def interval(x):
    lo, hi = np.quantile(x, [0.025, 0.975], axis=0)
    return lo, hi


def run(kind="raw", allow_rerun=False, n_boot=N_BOOT):
    reports, data_dir = out_dirs(kind)
    summary_path = reports / "step5_test_summary.json"
    guard(summary_path, allow_rerun)
    frozen = json.loads((reports / "step5_frozen.json").read_text())
    split = pd.read_csv(data_dir / "step5_split.csv")
    test_ids = sorted(split.client_id[split.is_test])
    assert hashlib.sha256("\n".join(test_ids).encode()).hexdigest() == frozen["test_ids_sha256"], "test set differs from the frozen one"

    df, _ = load_labelled(kind)                          # the first and only place test outcomes are read
    test = df[df.client_id.isin(set(test_ids))].reset_index(drop=True)
    assert len(test) == frozen["n_test"]
    t, y = test.treatment_flg.to_numpy(), test.target.to_numpy()

    models = joblib.load(data_dir / "step5_models.joblib")
    X = up.model_features(test)
    scores = {name: models[name].predict_uplift(X) for name in models}
    scores["recent_big_spenders"] = test.spend_last_30d.to_numpy(dtype=float)
    orders = {p: up.order_by_score(scores[p]) for p in POLICIES}

    point = {p: up.lift_by_depth(y, t, orders[p]) for p in POLICIES}
    boot = up.bootstrap_lifts(y, t, orders, n_boot, BOOT_SEED)
    if kind == "raw":      # fail before writing anything, so a bad run does not use up the one-shot
        assert all(np.isfinite(boot[p]).all() and np.isfinite(point[p]).all() for p in POLICIES), "NaN in lift curves"
    overall_pt, overall_b = point[POLICIES[0]][-1], boot[POLICIES[0]][:, -1]
    selected = frozen["selected_model"]

    # ---- curves
    rows = []
    for p in POLICIES:
        lo, hi = interval(boot[p])
        u_lo, u_hi = interval(up.GRID * boot[p])
        for i, f in enumerate(up.GRID):
            rows.append({"policy": p, "depth": f, "lift_in_top_f": point[p][i], "lift_lo": lo[i], "lift_hi": hi[i],
                         "uplift_curve": f * point[p][i], "uplift_lo": u_lo[i], "uplift_hi": u_hi[i],
                         "random_line": f * overall_pt})
    pd.DataFrame(rows).to_csv(reports / "step5_test_curves.csv", index=False)

    # ---- Qini coefficients
    qini_pt = {p: float(up.qini_coefficient(point[p])) for p in POLICIES}
    qini_b = {p: up.qini_coefficient(boot[p]) for p in POLICIES}
    qrows = []
    for p in POLICIES:
        lo, hi = interval(qini_b[p])
        qrows.append({"policy": p, "qini": qini_pt[p], "lo": lo, "hi": hi, "comparison": "vs random line"})
    for p in ("logistic", "gradient_boosting"):
        d = qini_b[p] - qini_b["recent_big_spenders"]
        lo, hi = interval(d)
        qrows.append({"policy": p, "qini": qini_pt[p] - qini_pt["recent_big_spenders"], "lo": lo, "hi": hi,
                      "comparison": "minus recent_big_spenders"})
    pd.DataFrame(qrows).to_csv(reports / "step5_test_qini.csv", index=False)

    # ---- profit per assumption cell, and the success criteria
    profit_rows, criteria_rows, curve_rows = [], [], []
    for cell in frozen["cells"]:
        cost, profit, key = cell["cost"], cell["profit"], cell["key"]
        everyone_pt = float(up.net_profit(overall_pt, 1.0, profit, cost))
        everyone_b = up.net_profit(overall_b, 1.0, profit, cost)
        nets_pt, nets_b = {}, {}
        for p in POLICIES:
            d = frozen["depths"][p][key]
            idx = int(round(d * 100))
            nets_pt[p] = float(up.net_profit(point[p][idx], d, profit, cost))
            nets_b[p] = up.net_profit(boot[p][:, idx], d, profit, cost)
            # net profit across all depths, for the curve plots
            net_all_pt = up.net_profit(point[p][::5], up.DEPTHS, profit, cost)
            net_all_b = up.net_profit(boot[p][:, ::5], up.DEPTHS, profit, cost)
            lo, hi = interval(net_all_b)
            curve_rows += [{"cost": cost, "profit": profit, "policy": p, "depth": f, "net": n, "lo": a, "hi": b}
                           for f, n, a, b in zip(up.DEPTHS, net_all_pt, lo, hi)]
        for p in POLICIES:
            d = frozen["depths"][p][key]
            random_b = d * (overall_b * profit - cost)
            row = {"cost": cost, "profit": profit, "is_main": bool(cost == frozen["main_cost"] and abs(profit - frozen["main_profit"]) < 1e-9),
                   "policy": p, "train_chosen_depth": d}
            for name, pt, b in (("net", nets_pt[p], nets_b[p]),
                                ("minus_everyone", nets_pt[p] - everyone_pt, nets_b[p] - everyone_b),
                                ("minus_big_spenders", nets_pt[p] - nets_pt["recent_big_spenders"], nets_b[p] - nets_b["recent_big_spenders"]),
                                ("minus_random_same_depth", nets_pt[p] - d * everyone_pt, nets_b[p] - random_b)):
                lo, hi = interval(b)
                row.update({name: pt, f"{name}_lo": lo, f"{name}_hi": hi})
            profit_rows.append(row)
        lo, hi = interval(everyone_b)
        profit_rows.append({"cost": cost, "profit": profit, "policy": "text_everyone", "train_chosen_depth": 1.0,
                            "net": everyone_pt, "net_lo": lo, "net_hi": hi,
                            "is_main": bool(cost == frozen["main_cost"] and abs(profit - frozen["main_profit"]) < 1e-9)})
        profit_rows.append({"cost": cost, "profit": profit, "policy": "text_no_one", "train_chosen_depth": 0.0,
                            "net": 0.0, "net_lo": 0.0, "net_hi": 0.0,
                            "is_main": bool(cost == frozen["main_cost"] and abs(profit - frozen["main_profit"]) < 1e-9)})
        for p in ("logistic", "gradient_boosting"):
            verdict = crit.evaluate(qini_b[p], nets_b[p], everyone_b, nets_b["recent_big_spenders"], frozen["depths"][p][key])
            criteria_rows.append({"cost": cost, "profit": profit, "model": p, "selected": p == selected,
                                  "is_main": bool(cost == frozen["main_cost"] and abs(profit - frozen["main_profit"]) < 1e-9),
                                  **verdict})
    pd.DataFrame(profit_rows).to_csv(reports / "step5_test_profit.csv", index=False)
    pd.DataFrame(criteria_rows).to_csv(reports / "step5_test_criteria.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(reports / "step5_test_profit_curves.csv", index=False)

    # ---- does predicted uplift match observed lift? (five groups by predicted uplift)
    calib_rows, calib_summary = [], {}
    rng = np.random.default_rng(BOOT_SEED)
    counts = [rng.multinomial(len(y), np.full(len(y), 1 / len(y))) for _ in range(n_boot)]   # same style of resampling
    for p in ("logistic", "gradient_boosting"):
        group = up.quantile_groups(scores[p])
        size, mean_score, lift = up.group_summary(y, t, scores[p], group)
        slope = up.calibration_slope(mean_score, lift, size)
        lifts_b, slopes_b, tb_b, obs_b = [], [], [], []
        for m in counts:
            s_b, ms_b, l_b = up.group_summary(y, t, scores[p], group, weights=m)
            lifts_b.append(l_b); slopes_b.append(up.calibration_slope(ms_b, l_b, s_b)); tb_b.append(l_b[0] - l_b[-1])
            obs_b.append(up.lift_by_depth(y, t, orders[p], weights=m)[-1])
        lifts_b = np.array(lifts_b)
        lo, hi = interval(lifts_b)
        for g in range(5):
            calib_rows.append({"model": p, "group": g + 1, "n": int(size[g]), "mean_predicted_uplift": mean_score[g],
                               "observed_lift": lift[g], "observed_lo": lo[g], "observed_hi": hi[g]})
        pred_mean = float(np.mean(scores[p]))
        verdict = crit.predictions_match(np.array(tb_b), np.array(slopes_b), pred_mean, np.array(obs_b))
        calib_summary[p] = {"slope": float(slope), "slope_lo": float(np.quantile(slopes_b, .025)), "slope_hi": float(np.quantile(slopes_b, .975)),
                            "top_minus_bottom": float(lift[0] - lift[-1]),
                            "top_minus_bottom_lo": float(np.quantile(tb_b, .025)), "top_minus_bottom_hi": float(np.quantile(tb_b, .975)),
                            "mean_predicted": pred_mean, "observed_overall": float(overall_pt),
                            "observed_overall_lo": float(np.quantile(obs_b, .025)), "observed_overall_hi": float(np.quantile(obs_b, .975)),
                            **verdict}
    pd.DataFrame(calib_rows).to_csv(reports / "step5_test_calibration.csv", index=False)

    main = [r for r in criteria_rows if r["is_main"] and r["selected"]][0]
    summary_path.write_text(json.dumps({"n_test": len(test), "n_boot": n_boot, "selected_model": selected,
                                   "overall_test_lift": float(overall_pt), "qini": qini_pt,
                                   "main_case_criteria_selected_model": main, "calibration": calib_summary}, indent=2, default=float))
    print("test set scored once. main-case criteria for", selected, ":", {k: v for k, v in main.items() if k.startswith(("S", "worth", "beats"))})


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "raw")
