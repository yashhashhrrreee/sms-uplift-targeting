"""Run the Step 4 experiment: bias a copy of the data, then try to recover the randomized effect.

usage: python src/run_step4.py raw [n_boot] [seeds...]

Writes small CSV files to reports/. The outcome (target) is used only to compute estimates, and
NEVER to decide who is kept in the biased copy (see biased_sample.py).
"""
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ab_test import lift_test
from biased_sample import confounder_score, draw_sample, selection_probability, true_propensity
from ipw import (SPECS, analyst_features, bootstrap_interval, effective_sample_size, fit_propensity, ipw_weights,
                 top_share, weighted_lift, weighted_smd)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
COLS = ["client_id", "treatment_flg", "target", "gender", "age", "recency_days", "frequency", "monetary",
        "avg_receipt", "avg_lines", "avg_gap_days", "spend_last_30d", "spend_prev_30d", "spend_trend"]
SEEDS = list(range(1, 11))


def load(kind):
    con = duckdb.connect(str(ROOT / "data" / f"{kind}.duckdb"), read_only=True)
    return con.execute("SELECT " + ", ".join(COLS) + " FROM features").df()


def benchmark(df, z):
    """Randomized lift on the full data, each client weighted by their true chance of being kept."""
    s = selection_probability(z)
    return {"randomized_original_population": weighted_lift(df.target, df.treatment_flg, np.ones(len(df))),
            "benchmark_kept_population": weighted_lift(df.target, df.treatment_flg, s)}


def diagnostics(df_b, e, features):
    t = df_b.treatment_flg.to_numpy()
    w = ipw_weights(t, e)
    row = {}
    for arm, name in ((1, "t"), (0, "c")):
        wa = w[t == arm]
        row[f"ess_{name}"] = effective_sample_size(wa)
        row[f"n_{name}"] = int((t == arm).sum())
        row[f"max_w_{name}"] = wa.max()
        row[f"top1pct_share_{name}"] = top_share(wa)
        row[f"e_min_{name}"] = e[t == arm].min()
        row[f"e_max_{name}"] = e[t == arm].max()
    smds = {c: weighted_smd(features[c], t, w) for c in features.columns}
    row["max_abs_wsmd"] = float(np.nanmax(np.abs(list(smds.values()))))
    row["wsmd_log_monetary"] = smds["log_monetary"]
    # same estimate with each arm's weights capped at that arm's 99th percentile (check only)
    capped = w.copy()
    for arm in (1, 0):
        cap = np.quantile(w[t == arm], 0.99)
        capped[t == arm] = np.minimum(w[t == arm], cap)
    row["lift_capped_w"] = weighted_lift(df_b.target, t, capped)
    return row, smds


def run(kind="raw", n_boot=200, seeds=SEEDS, n_jobs=-2):
    OUT.mkdir(exist_ok=True)
    df = load(kind)
    z = confounder_score(df.monetary)
    bench = benchmark(df, z)
    pd.DataFrame([bench]).to_csv(OUT / "step4_benchmark.csv", index=False)
    print("benchmark:", {k: round(100 * v, 3) for k, v in bench.items()}, flush=True)

    rows, smd_rows = [], []
    for seed in seeds:
        t0 = time.time()
        kept = draw_sample(df.treatment_flg, z, seed)
        d = df[kept].reset_index(drop=True)
        z_kept = z[kept]
        base = {"seed": seed, "n_kept": len(d), "treated_share": d.treatment_flg.mean()}
        feats_all = analyst_features(d)
        feats_all["z_design_score"] = z_kept
        unweighted = {c: weighted_smd(feats_all[c], d.treatment_flg, np.ones(len(d))) for c in feats_all.columns}
        smd_rows += [{"seed": seed, "spec": "unweighted", "feature": c, "smd": v} for c, v in unweighted.items()]

        # naive estimate
        g = d.groupby("treatment_flg").target.agg(["sum", "count"])
        nv = lift_test(int(g.loc[1, "sum"]), int(g.loc[1, "count"]), int(g.loc[0, "sum"]), int(g.loc[0, "count"]))
        rows.append({**base, "spec": "naive", "estimate": nv["lift"], "ci_low": nv["ci_low"], "ci_high": nv["ci_high"],
                     "max_abs_unweighted_smd": float(np.nanmax(np.abs(list(unweighted.values())))),
                     "unweighted_smd_z": unweighted["z_design_score"]})

        for i, spec in enumerate(SPECS):
            e = fit_propensity(d, spec)
            est = weighted_lift(d.target, d.treatment_flg, ipw_weights(d.treatment_flg, e))
            lo, hi = bootstrap_interval(d, spec, n_boot, seed=1000 * seed + i, n_jobs=n_jobs)
            diag, smds = diagnostics(d, e, feats_all[[c for c in feats_all.columns if c != "z_design_score"]])
            rows.append({**base, "spec": spec, "estimate": est, "ci_low": lo, "ci_high": hi, **diag,
                         "corr_with_true_propensity": float(np.corrcoef(e, true_propensity(z_kept))[0, 1])})
            smd_rows += [{"seed": seed, "spec": spec, "feature": c, "smd": v} for c, v in smds.items()]
        print(f"seed {seed} done in {time.time() - t0:.0f}s", flush=True)
        # save after every seed so a crash loses little
        res = pd.DataFrame(rows)
        res["benchmark"] = bench["benchmark_kept_population"]
        res["error"] = res.estimate - res.benchmark
        res["ci_contains_benchmark"] = (res.ci_low <= res.benchmark) & (res.benchmark <= res.ci_high)
        res.to_csv(OUT / "step4_results.csv", index=False)
        pd.DataFrame(smd_rows).to_csv(OUT / "step4_smd.csv", index=False)


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "raw"
    n_boot = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    seeds = [int(s) for s in sys.argv[3:]] or SEEDS
    run(kind, n_boot, seeds)
