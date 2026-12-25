"""Balance check: can the features predict who got the SMS?

If assignment was random, they should not (cross-validated AUC near 0.5).
This is a BALANCE check only. It does not prove the features are free of leakage:
a feature built from post-SMS purchases could still be balanced if the SMS had no
effect on it.

usage: python src/check_treatment_auc.py raw
"""
import sys
from pathlib import Path
import duckdb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["age", "recency_days", "frequency", "monetary", "avg_receipt", "avg_lines",
            "avg_gap_days", "spend_last_30d", "spend_prev_30d", "spend_trend"]

if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "sample"
    cols = ["treatment_flg", "gender"] + FEATURES      # explicit list: the outcome is not loaded
    df = duckdb.connect(str(ROOT / "data" / f"{kind}.duckdb"), read_only=True).execute(
        "SELECT " + ", ".join(cols) + " FROM features").df()
    df["is_f"] = (df.gender == "F").astype(int)
    df["is_m"] = (df.gender == "M").astype(int)
    X = df[FEATURES + ["is_f", "is_m"]]          # HistGradientBoosting accepts NaN
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    aucs = cross_val_score(HistGradientBoostingClassifier(random_state=0), X,
                           df.treatment_flg, cv=cv, scoring="roc_auc")
    print("AUC per fold:", aucs.round(4), "mean:", round(aucs.mean(), 4))
