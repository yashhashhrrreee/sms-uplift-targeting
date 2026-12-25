"""Print basic facts about the loaded tables. Read-only; run after build_features.py.

usage: python src/profile_raw.py raw
"""
import sys
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
pd.set_option("display.width", 200, "display.max_columns", 30)

QUERIES = {
    "row counts": """
        SELECT (SELECT COUNT(*) FROM clients) AS clients,
               (SELECT COUNT(*) FROM purchases) AS purchase_lines,
               (SELECT COUNT(*) FROM uplift_train) AS uplift_train""",
    "purchase date range": """
        SELECT MIN(CAST(transaction_datetime AS TIMESTAMP)) AS first_purchase,
               MAX(CAST(transaction_datetime AS TIMESTAMP)) AS last_purchase FROM purchases""",
    "client date ranges": """
        SELECT MIN(CAST(first_issue_date AS TIMESTAMP)) AS min_issue,
               MAX(CAST(first_issue_date AS TIMESTAMP)) AS max_issue,
               MIN(CAST(first_redeem_date AS TIMESTAMP)) AS min_redeem,
               MAX(CAST(first_redeem_date AS TIMESTAMP)) AS max_redeem,
               COUNT(*) FILTER (WHERE first_redeem_date IS NULL) AS null_redeem,
               COUNT(*) FILTER (WHERE CAST(first_redeem_date AS TIMESTAMP)
                    > (SELECT MAX(CAST(transaction_datetime AS TIMESTAMP)) FROM purchases)) AS redeem_after_last_purchase,
               COUNT(*) FILTER (WHERE CAST(first_issue_date AS TIMESTAMP)
                    > (SELECT MAX(CAST(transaction_datetime AS TIMESTAMP)) FROM purchases)) AS issue_after_last_purchase
        FROM clients""",
    "ids": """
        SELECT COUNT(*) - COUNT(DISTINCT client_id) AS dup_train_ids,
               COUNT(*) FILTER (WHERE client_id NOT IN (SELECT client_id FROM clients)) AS train_not_in_clients,
               COUNT(*) FILTER (WHERE client_id NOT IN (SELECT DISTINCT client_id FROM purchases)) AS train_without_purchases
        FROM uplift_train""",
    "clients duplicated ids": "SELECT COUNT(*) - COUNT(DISTINCT client_id) AS dup_client_ids FROM clients",
    # the outcome (target) is deliberately not profiled here; it is first read in Step 3
    "treatment groups": "SELECT treatment_flg, COUNT(*) AS n FROM uplift_train GROUP BY ALL ORDER BY ALL",
    "receipt totals": """
        SELECT COUNT(*) AS receipts,
               COUNT(*) FILTER (WHERE n_totals > 1) AS conflicting_totals,
               COUNT(*) FILTER (WHERE total <= 0) AS non_positive_total,
               COUNT(*) FILTER (WHERE total IS NULL) AS null_total,
               COUNT(*) FILTER (WHERE n_clients > 1) AS id_shared_by_clients
        FROM (SELECT transaction_id, COUNT(DISTINCT client_id) AS n_clients,
                     COUNT(DISTINCT purchase_sum) AS n_totals, MAX(purchase_sum) AS total
              FROM purchases GROUP BY transaction_id)""",
    "age": """
        SELECT COUNT(*) FILTER (WHERE age IS NULL) AS null_age,
               COUNT(*) FILTER (WHERE age < 14 OR age > 100) AS impossible_age,
               MIN(age) AS min_age, MAX(age) AS max_age FROM clients""",
    "gender": "SELECT gender, COUNT(*) AS n FROM clients GROUP BY ALL ORDER BY n DESC",
}

if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "sample"
    con = duckdb.connect(str(ROOT / "data" / f"{kind}.duckdb"), read_only=True)
    for title, sql in QUERIES.items():
        print(f"\n== {title}")
        print(con.execute(sql).df().to_string(index=False))
    print("\n== column types")
    for t in ["clients", "purchases", "uplift_train"]:
        print(con.execute(f"DESCRIBE {t}").df()[["column_name", "column_type"]].to_string(index=False))
