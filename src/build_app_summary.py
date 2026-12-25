"""Build app_data/summary.json: the small, aggregate-only file the app and the docs rely on.

Run locally after Steps 1 to 5 (it needs the saved reports and the raw feature table once):
    python src/build_app_summary.py raw

It reads saved results only. It never scores the test set. The file holds aggregates (curves, tables,
headline numbers) and no client IDs or client-level rows. Before writing, it checks that app_logic
reproduces the saved Step 5 depths and test profits for all 12 cost/profit cells.
"""
import json
import sys
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app_logic as logic
import balance
import step4_criteria as crit4
import ipw
import uplift
from ab_test import lift_test
from ab_design import break_even_lift

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = ROOT / "app_data" / "summary.json"
POLICIES = ["logistic", "gradient_boosting", "recent_big_spenders"]
LIST_SIZE, BUDGET = 100_000, 300_000


def triple(row, prefix):
    return {"est": float(row[prefix]), "lo": float(row[prefix + "_lo"]), "hi": float(row[prefix + "_hi"])}


def reference_table(profit, criteria, frozen):
    ref = {}
    for cell in frozen["cells"]:
        rows = profit[(profit.cost == cell["cost"]) & ((profit.profit - cell["profit"]).abs() < 1e-9)]
        entry = {}
        for p in POLICIES:
            r = rows[rows.policy == p].iloc[0]
            entry[p] = {"depth": float(r.train_chosen_depth), "net": triple(r, "net"),
                        "minus_everyone": triple(r, "minus_everyone"),
                        "minus_big_spenders": triple(r, "minus_big_spenders"),
                        "minus_random_same_depth": triple(r, "minus_random_same_depth")}
        entry["everyone"] = triple(rows[rows.policy == "text_everyone"].iloc[0], "net")
        crows = criteria[(criteria.cost == cell["cost"]) & ((criteria.profit - cell["profit"]).abs() < 1e-9)]
        entry["criteria"] = {m: {k: bool(crows[crows.model == m].iloc[0][k]) for k in
                                 ("S0_signal", "S1_beats_everyone", "S2_beats_big_spenders", "S3_makes_money",
                                  "worth_using", "beats_everyone", "beats_big_spenders")}
                             for m in ("logistic", "gradient_boosting")}
        ref[cell["key"]] = entry
    return ref


def step3_numbers(con, frozen):
    g = con.execute("""SELECT treatment_flg, SUM(target)::INT AS purchasers, COUNT(*) AS n
                       FROM features GROUP BY 1 ORDER BY 1""").df().set_index("treatment_flg")
    r = lift_test(int(g.loc[1, "purchasers"]), int(g.loc[1, "n"]), int(g.loc[0, "purchasers"]), int(g.loc[0, "n"]))
    profit = frozen["main_profit"]
    return {"n_total": int(g.n.sum()), "n_control": int(g.loc[0, "n"]), "n_treated": int(g.loc[1, "n"]),
            "purchasers_control": int(g.loc[0, "purchasers"]), "purchasers_treated": int(g.loc[1, "purchasers"]),
            "rate_control": r["rate_control"], "rate_treated": r["rate_treated"], "lift": r["lift"],
            "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p_value": r["p_value"], "relative_lift": r["relative_lift"],
            "mean_receipt": frozen["mean_receipt"], "margin": 0.20, "main_cost": frozen["main_cost"], "main_profit": profit,
            "break_even_lift": break_even_lift(frozen["main_cost"], profit)}


def step4_numbers():
    res = pd.read_csv(REPORTS / "step4_results.csv")
    smd = pd.read_csv(REPORTS / "step4_smd.csv")
    bench = pd.read_csv(REPORTS / "step4_benchmark.csv").iloc[0]
    naive, primary = res[res.spec == "naive"], res[res.spec == "primary"]
    rec = crit4.recovery(res, "primary")
    bal = crit4.balance_after_weighting(smd, ipw.BASE_COLUMNS, "primary")
    return {"benchmark_kept": float(bench.benchmark_kept_population), "original_population": float(bench.randomized_original_population),
            "n_seeds": int(len(primary)), "naive_mean_estimate": float(naive.estimate.mean()), "naive_mean_error": float(naive.error.mean()),
            "naive_mean_abs_error": float(naive.error.abs().mean()), "primary_mean_estimate": float(primary.estimate.mean()),
            "primary_mean_error": rec["mean_error"], "primary_mean_abs_error": rec["mean_abs_error"],
            "primary_worst_seed_abs_error": rec["worst_seed_abs_error"], "primary_ci_cover": rec["seeds_ci_contains_benchmark"],
            "rules": {"mean_error": rec["rule1_mean_error"], "every_seed": rec["rule2_every_seed"],
                      "interval_cover": rec["rule3_interval_cover"], "bias_removed": rec["rule4_bias_removed"],
                      "balance": bal["pass"]},
            "rules_passed_of_recovery": int(sum([rec["rule1_mean_error"], rec["rule2_every_seed"],
                                                 rec["rule3_interval_cover"], rec["rule4_bias_removed"]])),
            "worst_balance_smd_log_monetary": bal["worst_abs_smd_log_monetary"],
            "bias_removed_share": 1 - rec["mean_abs_error"] / rec["naive_mean_abs_error"]}


BALANCE_COLUMNS = ["age", "recency_days", "frequency", "monetary", "avg_receipt", "avg_lines", "avg_gap_days",
                   "spend_last_30d", "spend_prev_30d", "spend_trend"]
PROFILE_COLUMNS = ["age", "frequency", "monetary", "spend_last_30d", "share_receipts_with_points_spent",
                   "recency_days", "tenure_days"]


def step2_numbers(con):
    """Are the two groups alike before the SMS? Pre-SMS features and the treatment flag only; no outcome."""
    df = con.execute("SELECT treatment_flg, " + ", ".join(BALANCE_COLUMNS) + " FROM features").df()
    n_t, n_c = int((df.treatment_flg == 1).sum()), int((df.treatment_flg == 0).sum())
    srm = balance.srm_test(n_t, n_c, expected_treated_share=0.5)
    smd = balance.smd_table(df, BALANCE_COLUMNS)
    return {"n_treated": n_t, "n_control": n_c, "expected_treated_share": 0.5, "srm_p_value": float(srm["p_value"]),
            "max_abs_smd": float(smd.abs().max()), "largest_smd_feature": str(smd.abs().idxmax()),
            "n_features_compared": len(BALANCE_COLUMNS)}


def data_facts(con):
    return {"n_purchase_lines": int(con.execute("SELECT COUNT(*) FROM purchases").fetchone()[0]),
            "n_clients_file": int(con.execute("SELECT COUNT(*) FROM clients").fetchone()[0])}


def top_group_profile(con, selected, share=0.25):
    """Medians of pre-SMS features for the model's top `share` of TEST clients and for all other test clients.

    The saved model is used only to rank clients; no outcome is read and nothing is rescored for evaluation.
    This describes who the model picks. It says nothing about why they respond.
    """
    models = joblib.load(ROOT / "data" / "step5_models.joblib")
    split = pd.read_csv(ROOT / "data" / "step5_split.csv")
    test_ids = set(split.client_id[split.is_test])
    cols = [c for c in uplift.RAW_COLUMNS if c != "target"]               # explicit list: the outcome is not loaded
    df = con.execute("SELECT " + ", ".join(cols) + " FROM features").df()
    test = df[df.client_id.isin(test_ids)].reset_index(drop=True)
    score = models[selected].predict_uplift(uplift.model_features(test))
    top = np.zeros(len(test), dtype=bool)
    top[np.argsort(-score, kind="stable")[: int(share * len(test))]] = True
    assert "target" not in test.columns
    return {"share": share, "n_top": int(top.sum()), "n_rest": int((~top).sum()),
            "top_median": {c: float(test.loc[top, c].median()) for c in PROFILE_COLUMNS},
            "rest_median": {c: float(test.loc[~top, c].median()) for c in PROFILE_COLUMNS}}


def build(kind="raw"):
    frozen = json.loads((REPORTS / "step5_frozen.json").read_text())
    test_summary = json.loads((REPORTS / "step5_test_summary.json").read_text())
    train = pd.read_csv(REPORTS / "step5_train_oof_curves.csv")
    test = pd.read_csv(REPORTS / "step5_test_curves.csv")
    profit = pd.read_csv(REPORTS / "step5_test_profit.csv")
    criteria = pd.read_csv(REPORTS / "step5_test_criteria.csv")
    qini = pd.read_csv(REPORTS / "step5_test_qini.csv")
    cv = pd.read_csv(REPORTS / "step5_cv.csv")
    selected = frozen["selected_model"]

    def at(policy, depth):
        r = test[(test.policy == policy) & np.isclose(test.depth, depth)].iloc[0]
        return {"est": float(r.lift_in_top_f), "lo": float(r.lift_lo), "hi": float(r.lift_hi)}

    summary = {
        "selected_model": selected, "list_size": LIST_SIZE, "budget": BUDGET,
        "grid": {"costs": [1, 3, 5], "profits": [40, 80, 120]},
        "defaults": {"cost": frozen["main_cost"], "profit": round(frozen["main_profit"], 2), "margin": 0.20,
                     "mean_receipt": frozen["mean_receipt"], "list_size": LIST_SIZE, "budget": BUDGET},
        "cells": frozen["cells"],
        "train_lift": {p: [float(x) for x in train[train.policy == p].sort_values("depth").lift_in_top_f] for p in POLICIES},
        "test": {p: {"lift": [float(x) for x in test[test.policy == p].sort_values("depth").lift_in_top_f],
                     "lo": [float(x) for x in test[test.policy == p].sort_values("depth").lift_lo],
                     "hi": [float(x) for x in test[test.policy == p].sort_values("depth").lift_hi]} for p in POLICIES},
        "reference": reference_table(profit, criteria, frozen),
        "step5": {"n_train": frozen["n_train"], "n_test": frozen["n_test"], "overall_test_lift": test_summary["overall_test_lift"],
                  "overall_test_lift_lo": at(selected, 1.0)["lo"], "overall_test_lift_hi": at(selected, 1.0)["hi"],
                  "qini": {r.policy: {"est": float(r.qini), "lo": float(r.lo), "hi": float(r.hi)} for r in qini[qini.comparison == "vs random line"].itertuples()},
                  "qini_model_minus_spenders": {r.policy: {"est": float(r.qini), "lo": float(r.lo), "hi": float(r.hi)} for r in qini[qini.comparison == "minus recent_big_spenders"].itertuples()},
                  "lift_in_top": {p: {str(int(d * 100)): at(p, d) for d in (0.1, 0.25, 0.5, 1.0)} for p in POLICIES},
                  "calibration": test_summary["calibration"][selected],
                  "cv_best": {m: v for m, v in frozen["best_config"].items()},
                  "cv_means": {f"{r.model}|{r.config}": float(r.mean_cv_qini) for r in cv.itertuples()}},
    }
    con = duckdb.connect(str(ROOT / "data" / f"{kind}.duckdb"), read_only=True)
    summary["step3"] = step3_numbers(con, frozen)
    summary["step4"] = step4_numbers()
    summary["step2"] = step2_numbers(con)
    summary["data_facts"] = data_facts(con)
    summary["profile"] = top_group_profile(con, selected)
    check_against_saved_results(summary, frozen, profit)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=1))
    print("wrote", OUT, f"({OUT.stat().st_size / 1024:.0f} KB)")


def check_against_saved_results(summary, frozen, profit):
    """app_logic must reproduce the saved depths and the saved test profits for every cell and policy."""
    for cell in frozen["cells"]:
        out = logic.evaluate(summary, cell["cost"], cell["profit"], list_size=1, budget=1e12)
        assert out["cell"] and abs(out["profit_used"] - cell["profit"]) < 1e-12
        rows = profit[(profit.cost == cell["cost"]) & ((profit.profit - cell["profit"]).abs() < 1e-9)]
        for policy, key in ((summary["selected_model"], "model"), ("recent_big_spenders", "spenders_own")):
            saved = rows[rows.policy == policy].iloc[0]
            got = out["rows"][key]
            assert abs(got["share"] - frozen["depths"][policy][cell["key"]]) < 1e-12, (cell["key"], policy, "depth")
            for mine, theirs in ((got["net_per_client"], saved.net), (got["net_lo"], saved.net_lo), (got["net_hi"], saved.net_hi)):
                assert abs(mine - theirs) < 1e-9, (cell["key"], policy, mine, theirs)
        ev = rows[rows.policy == "text_everyone"].iloc[0]
        for mine, theirs in ((out["rows"]["everyone"]["net_per_client"], ev.net), (out["rows"]["everyone"]["net_lo"], ev.net_lo),
                             (out["rows"]["everyone"]["net_hi"], ev.net_hi)):
            assert abs(mine - theirs) < 1e-9, (cell["key"], "everyone")
    print("app_logic reproduces the saved Step 5 depths and test profits for all", len(frozen["cells"]), "cells")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "raw")
