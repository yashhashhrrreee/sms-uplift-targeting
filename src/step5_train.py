"""Step 5, part 1: split, cross-validate on TRAIN only, and freeze every choice.

usage: python src/step5_train.py raw

Writes reports/step5_frozen.json (settings, targeting depths, test-client hash) and
data/step5_models.joblib. The outcome of test clients is never read or used here: after the split,
only train rows are kept.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uplift as up

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SEED = 42
LOGISTIC_C = [0.01, 0.1, 1, 10]
BOOSTING = [(depth, trees) for depth in (2, 3) for trees in (100, 300)]
MARGIN = 0.20                                   # ASSUMPTION (see README): 20% of a receipt is profit
COSTS = [1, 3, 5]                               # ASSUMPTION: rubles per SMS
PROFITS = [40, 80, 120]                         # ASSUMPTION: rubles of profit per extra purchase
MAIN_COST = 3


def out_dirs(kind):
    """Real data writes to reports/ and data/. Any other kind (the made-up sample) writes to its own scratch folder."""
    if kind == "raw":
        return REPORTS, ROOT / "data"
    d = ROOT / "data" / f"smoke_{kind}"
    d.mkdir(parents=True, exist_ok=True)
    return d, d


def cell_key(cost, profit):
    return f"cost{cost:g}_profit{profit:.2f}"


def assumption_cells(mean_receipt):
    main_profit = MARGIN * mean_receipt
    return [(c, p) for c in COSTS for p in PROFITS + [main_profit]], main_profit


def load_labelled(kind):
    con = duckdb.connect(str(ROOT / "data" / f"{kind}.duckdb"), read_only=True)
    df = con.execute("SELECT " + ", ".join(up.RAW_COLUMNS) + " FROM features").df()
    mean_receipt = con.execute("""SELECT AVG(total) FROM receipts
                                  WHERE client_id IN (SELECT client_id FROM uplift_train)""").fetchone()[0]
    return df, mean_receipt


def run(kind="raw"):
    reports, data_dir = out_dirs(kind)
    reports.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)
    df, mean_receipt = load_labelled(kind)
    cells, main_profit = assumption_cells(mean_receipt)

    test_mask = up.make_split(df.treatment_flg, df.target, SEED)
    test_ids = sorted(df.client_id[test_mask])
    pd.DataFrame({"client_id": df.client_id, "is_test": test_mask}).to_csv(data_dir / "step5_split.csv", index=False)
    train = df[~test_mask].reset_index(drop=True)
    del df                                       # from here on there is no object holding test outcomes
    print(f"train {len(train):,} clients, test {len(test_ids):,} clients (test outcomes not touched)", flush=True)

    X = up.model_features(train)
    t, y = train.treatment_flg.to_numpy(), train.target.to_numpy()
    strata = t * 2 + y

    # ---- cross-validation on train
    configs = ([("logistic", f"C={c}", lambda c=c: up.logistic_model(c), {"C": c}) for c in LOGISTIC_C] +
               [("gradient_boosting", f"depth={d},trees={n}", lambda d=d, n=n: up.boosting_model(d, n),
                 {"max_depth": d, "max_iter": n}) for d, n in BOOSTING])
    rows, oof = [], {}
    for model, label, make, params in configs:
        t0 = time.time()
        mean_q, folds, scores = up.cv_qini(make, X, t, y, strata, n_splits=5, seed=SEED)
        oof[(model, label)] = scores
        rows.append({"model": model, "config": label, "params": json.dumps(params), "mean_cv_qini": mean_q,
                     "sd_across_folds": float(np.std(folds)), **{f"fold{i + 1}": q for i, q in enumerate(folds)}})
        print(f"{model:18s} {label:18s} CV Qini {mean_q:+.5f}  ({time.time() - t0:.0f}s)", flush=True)
    cv = pd.DataFrame(rows)
    cv.to_csv(reports / "step5_cv.csv", index=False)

    best = {m: cv[cv.model == m].sort_values("mean_cv_qini", ascending=False).iloc[0] for m in ("logistic", "gradient_boosting")}
    selected = "gradient_boosting" if best["gradient_boosting"].mean_cv_qini > best["logistic"].mean_cv_qini else "logistic"
    print("best logistic:", best["logistic"].config, "| best boosting:", best["gradient_boosting"].config, "| selected:", selected, flush=True)

    # ---- targeting depth per policy and assumption cell, from OUT-OF-FOLD train scores
    policy_scores = {"logistic": oof[("logistic", best["logistic"].config)],
                     "gradient_boosting": oof[("gradient_boosting", best["gradient_boosting"].config)],
                     "recent_big_spenders": train.spend_last_30d.to_numpy(dtype=float)}
    depths, curve_rows = {}, []
    for policy, score in policy_scores.items():
        lift = up.lift_by_depth(y, t, up.order_by_score(score))
        curve_rows += [{"policy": policy, "depth": f, "lift_in_top_f": l} for f, l in zip(up.GRID, lift)]
        depths[policy] = {}
        for cost, profit in cells:
            net = up.net_profit(lift[::5], up.DEPTHS, profit, cost)
            depths[policy][cell_key(cost, profit)] = up.choose_depth(up.DEPTHS, net)
    pd.DataFrame(curve_rows).to_csv(reports / "step5_train_oof_curves.csv", index=False)

    # ---- final models on all of train
    models = {}
    for name in ("logistic", "gradient_boosting"):
        params = json.loads(best[name].params)
        make = (lambda p=params: up.logistic_model(p["C"])) if name == "logistic" else \
               (lambda p=params: up.boosting_model(p["max_depth"], p["max_iter"]))
        models[name] = up.TLearner(make).fit(X, t, y)
    joblib.dump(models, data_dir / "step5_models.joblib")

    frozen = {"seed": SEED, "n_train": int(len(train)), "n_test": int(len(test_ids)),
              "test_ids_sha256": hashlib.sha256("\n".join(test_ids).encode()).hexdigest(),
              "mean_receipt": float(mean_receipt), "main_cost": MAIN_COST, "main_profit": float(main_profit),
              "cells": [{"cost": c, "profit": float(p), "key": cell_key(c, p)} for c, p in cells],
              "best_config": {m: {"config": best[m].config, "params": json.loads(best[m].params),
                                  "mean_cv_qini": float(best[m].mean_cv_qini)} for m in best},
              "selected_model": selected, "depths": depths,
              "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (reports / "step5_frozen.json").write_text(json.dumps(frozen, indent=2))
    print("frozen. depths for the main case:", {p: d[cell_key(MAIN_COST, main_profit)] for p, d in depths.items()}, flush=True)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "raw")
