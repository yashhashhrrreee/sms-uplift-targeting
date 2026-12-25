"""Load the CSV files into DuckDB and run sql/features.sql.

usage: python src/build_features.py sample   (made-up test data)
       python src/build_features.py raw      (real X5 data)
"""
import sys
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]


def load_tables(con, folder):
    for name in ["clients", "purchases", "uplift_train"]:
        path = (Path(folder) / f"{name}.csv.gz").as_posix().replace("'", "''")
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM read_csv_auto('{path}')")


def build(folder, db_path, cutoff=None):
    """cutoff=None uses every receipt. See the note at the top of sql/features.sql."""
    con = duckdb.connect(str(db_path))
    load_tables(con, folder)
    con.execute("CREATE OR REPLACE TABLE params AS SELECT CAST(? AS TIMESTAMP) AS cutoff", [cutoff])
    con.execute((ROOT / "sql" / "features.sql").read_text())
    return con


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "sample"
    con = build(ROOT / "data" / kind, ROOT / "data" / f"{kind}.duckdb")
    print(con.execute("SELECT COUNT(*) AS clients, SUM(has_history::INT) AS with_history FROM features").df())
    # sanity check: purchase_sum should have one value per receipt
    print(con.execute("""SELECT COUNT(*) AS receipts_with_conflicting_totals FROM (
        SELECT client_id, transaction_id FROM purchases
        GROUP BY ALL HAVING COUNT(DISTINCT purchase_sum) > 1)""").df())
