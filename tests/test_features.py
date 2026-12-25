import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from build_features import build
from make_sample import make

# (client_id, age, receipts) where a receipt is (transaction_id, datetime, total, product_lines)
# Dates are chosen so every expected number below can be worked out by hand.
CLIENTS = {
    "A": (30, [("a1", "2019-01-01 12:00:00", 100.0, 2),     # Tuesday
               ("a2", "2019-01-11 12:00:00", 50.0, 1),      # Friday
               ("a3", "2019-01-21 12:00:00", 10.0, 1)]),    # Monday
    "B": (5, [("b1", "2019-02-01 00:00:00", 20.0, 1)]),     # age too low; latest receipt overall (a Friday)
    "C": (101, [("c1", "2019-01-02 00:00:00", 7.0, 1)]),    # age too high; exactly 30 days before B's receipt
    "D": (40, []),                                          # no purchases at all
    "F": (14, [("shared", "2019-01-05 10:00:00", 30.0, 1)]),   # same transaction_id as G, different client; a Saturday
    "G": (100, [("shared", "2019-01-05 10:00:00", 40.0, 1)]),
    "H": (35, [("h1", "2019-01-12 10:00:00", 1.0, 1),       # Saturday
               ("h2", "2019-01-14 10:00:00", 1.0, 1)]),     # Monday
}
# receipt -> (store, regular points spent; spent points are stored as negatives)
RECEIPT_EXTRA = {"a1": ("s1", 0.0), "a2": ("s1", -10.0), "a3": ("s2", 0.0), "b1": ("s3", 0.0),
                 "c1": ("s1", 0.0), "shared": ("s9", 0.0), "h1": ("s5", 0.0), "h2": ("s5", 0.0)}
REPEAT_PRODUCT = {"a3": "A-a1-p0"}     # A buys, on 21 Jan, a product it already bought on 1 Jan
ISSUE = {"A": "2018-02-01 10:00:00", "B": "2019-01-01 00:00:00", "C": "2018-01-01 00:00:00",
         "D": "2018-12-02 00:00:00", "F": "2019-01-01 00:00:00", "G": "2018-06-15 12:00:00",
         "H": "2018-07-01 00:00:00"}


def write_fixture(folder, drop_after=None):
    """Write the three CSV files. drop_after removes receipts at or after that date."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for cid, (_, receipts) in CLIENTS.items():
        for tid, when, total, n_lines in receipts:
            if drop_after and when >= drop_after:
                continue
            store, spent = RECEIPT_EXTRA[tid]
            for i in range(n_lines):       # every line is a different product; points repeat on each line
                product = REPEAT_PRODUCT.get(tid, f"{cid}-{tid}-p{i}")
                lines.append((cid, tid, when, total, store, product, spent, 0.0))
    ids = list(CLIENTS)
    pd.DataFrame({"client_id": ids, "age": [CLIENTS[i][0] for i in ids], "gender": "F",
                  "first_issue_date": [ISSUE[i] for i in ids]}).to_csv(folder / "clients.csv.gz", index=False)
    pd.DataFrame(lines, columns=["client_id", "transaction_id", "transaction_datetime", "purchase_sum",
                                 "store_id", "product_id", "regular_points_spent",
                                 "express_points_spent"]).to_csv(folder / "purchases.csv.gz", index=False)
    pd.DataFrame({"client_id": ids, "treatment_flg": [i % 2 for i in range(len(ids))],
                  "target": [(i // 2) % 2 for i in range(len(ids))]}).to_csv(folder / "uplift_train.csv.gz", index=False)


def features(con):
    return con.execute("SELECT * FROM features ORDER BY client_id").df().set_index("client_id")


def test_hand_checked_values(tmp_path):
    write_fixture(tmp_path)
    f = features(build(tmp_path, tmp_path / "t.duckdb"))
    # data_end = latest receipt = 2019-02-01 00:00 (client B)
    a = f.loc["A"]
    assert a.frequency == 3
    assert a.monetary == 160            # 100 + 50 + 10; the two-line receipt is counted once
    assert a.avg_receipt == pytest.approx(160 / 3)
    assert a.avg_lines == pytest.approx(4 / 3)
    assert a.avg_gap_days == 10         # gaps of 10 and 10 days
    assert a.recency_days == 11         # 21 Jan -> 1 Feb, counted in calendar-day steps
    assert a.spend_last_30d == 60       # receipts after 2 Jan 00:00: 50 + 10
    assert a.spend_prev_30d == 100      # 1 Jan receipt
    assert a.spend_trend == -40
    assert a.has_history


def test_window_edge_belongs_to_earlier_window(tmp_path):
    write_fixture(tmp_path)
    c = features(build(tmp_path, tmp_path / "t.duckdb")).loc["C"]
    # receipt is exactly data_end - 30 days: it must count as "previous", not "last"
    assert c.spend_last_30d == 0 and c.spend_prev_30d == 7


def test_single_receipt_client(tmp_path):
    write_fixture(tmp_path)
    b = features(build(tmp_path, tmp_path / "t.duckdb")).loc["B"]
    assert b.frequency == 1 and b.recency_days == 0
    assert pd.isna(b.avg_gap_days)      # one receipt means no gap to average


def test_client_without_purchases(tmp_path):
    write_fixture(tmp_path)
    d = features(build(tmp_path, tmp_path / "t.duckdb")).loc["D"]
    assert not d.has_history
    assert d.frequency == 0 and d.monetary == 0 and d.spend_trend == 0
    assert pd.isna(d.recency_days) and pd.isna(d.avg_receipt)


def test_same_transaction_id_for_two_clients_is_not_merged(tmp_path):
    write_fixture(tmp_path)
    f = features(build(tmp_path, tmp_path / "t.duckdb"))
    assert f.loc["F", "monetary"] == 30 and f.loc["G", "monetary"] == 40


def test_age_cleaning(tmp_path):
    write_fixture(tmp_path)
    f = features(build(tmp_path, tmp_path / "t.duckdb"))
    assert f.loc["A", "age"] == 30
    assert f.loc["F", "age"] == 14 and f.loc["G", "age"] == 100    # boundaries kept
    assert pd.isna(f.loc["B", "age"]) and pd.isna(f.loc["C", "age"])


def test_one_row_per_client_and_no_quintile(tmp_path):
    write_fixture(tmp_path)
    f = features(build(tmp_path, tmp_path / "t.duckdb"))
    assert len(f) == len(CLIENTS) and f.index.is_unique
    assert "spend_quintile" not in f.columns      # removed on purpose


def test_cutoff_ignores_later_receipts(tmp_path):
    """Leakage guard: features with a cutoff must equal features computed on data that
    never contained the later receipts. Changing post-cutoff data cannot change them."""
    cutoff = "2019-01-15 00:00:00"
    write_fixture(tmp_path / "full")
    write_fixture(tmp_path / "early", drop_after=cutoff)
    with_cutoff = features(build(tmp_path / "full", tmp_path / "full.duckdb", cutoff=cutoff))
    truncated = features(build(tmp_path / "early", tmp_path / "early.duckdb", cutoff=cutoff))
    pd.testing.assert_frame_equal(with_cutoff, truncated)
    assert with_cutoff.loc["A", "frequency"] == 2          # a3 (21 Jan) is after the cutoff
    assert with_cutoff.loc["A", "recency_days"] == 4       # 11 Jan -> 15 Jan
    assert not with_cutoff.loc["B", "has_history"]         # only receipt is after the cutoff


def test_sample_data_pipeline_runs(tmp_path):
    make(tmp_path, n=200)
    con = build(tmp_path, tmp_path / "t.duckdb")
    assert con.execute("SELECT COUNT(DISTINCT client_id) FROM features").fetchone()[0] == 200


def test_new_features_hand_checked(tmp_path):
    write_fixture(tmp_path)
    f = features(build(tmp_path, tmp_path / "t.duckdb"))
    a = f.loc["A"]
    assert a.frequency_last_30d == 2 and a.frequency_prev_30d == 1     # a2, a3 after 2 Jan; a1 before
    assert a.n_stores == 2                                             # s1 and s2
    assert a.n_products == 3                                           # 4 product lines, but a3 repeats a1's first product
    assert a.share_receipts_with_points_spent == pytest.approx(1 / 3)  # only a2 spent points
    assert a.weekend_share == 0                                        # Tuesday, Friday, Monday
    assert a.tenure_days == 365                                        # 1 Feb 2018 -> 1 Feb 2019
    assert f.loc["B", "tenure_days"] == 31 and f.loc["D", "tenure_days"] == 61


def test_new_feature_edges(tmp_path):
    write_fixture(tmp_path)
    f = features(build(tmp_path, tmp_path / "t.duckdb"))
    # C's receipt sits exactly 30 days before data_end: counts in the previous window, like spend does
    assert f.loc["C", "frequency_last_30d"] == 0 and f.loc["C", "frequency_prev_30d"] == 1
    assert f.loc["B", "frequency_last_30d"] == 1 and f.loc["B", "frequency_prev_30d"] == 0
    # one Saturday and one Monday receipt -> half; two clients on a Saturday -> all
    assert f.loc["H", "weekend_share"] == 0.5 and f.loc["F", "weekend_share"] == 1 and f.loc["G", "weekend_share"] == 1
    # a shared transaction_id must not mix the two clients' stores or products
    assert f.loc["F", "n_products"] == 1 and f.loc["G", "n_products"] == 1
    assert f.loc["H", "n_stores"] == 1 and f.loc["H", "n_products"] == 2


def test_new_features_for_client_without_purchases(tmp_path):
    write_fixture(tmp_path)
    d = features(build(tmp_path, tmp_path / "t.duckdb")).loc["D"]
    assert d.frequency_last_30d == 0 and d.frequency_prev_30d == 0 and d.n_stores == 0 and d.n_products == 0
    assert pd.isna(d.share_receipts_with_points_spent) and pd.isna(d.weekend_share)


def test_new_features_respect_the_cutoff(tmp_path):
    write_fixture(tmp_path / "full")
    a = features(build(tmp_path / "full", tmp_path / "full.duckdb", cutoff="2019-01-15 00:00:00")).loc["A"]
    assert a.n_stores == 1 and a.n_products == 3                       # a3 (store s2, 21 Jan) is after the cutoff
    assert a.share_receipts_with_points_spent == pytest.approx(1 / 2)  # a1 and a2 only
    assert a.tenure_days == 348                                        # 1 Feb 2018 -> 15 Jan 2019
