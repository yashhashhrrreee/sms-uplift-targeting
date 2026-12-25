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
    "A": (30, [("a1", "2019-01-01 12:00:00", 100.0, 2),
               ("a2", "2019-01-11 12:00:00", 50.0, 1),
               ("a3", "2019-01-21 12:00:00", 10.0, 1)]),
    "B": (5, [("b1", "2019-02-01 00:00:00", 20.0, 1)]),     # age too low; latest receipt overall
    "C": (101, [("c1", "2019-01-02 00:00:00", 7.0, 1)]),    # age too high; exactly 30 days before B's receipt
    "D": (40, []),                                          # no purchases at all
    "F": (14, [("shared", "2019-01-05 10:00:00", 30.0, 1)]),   # same transaction_id as G, different client
    "G": (100, [("shared", "2019-01-05 10:00:00", 40.0, 1)]),
}


def write_fixture(folder, drop_after=None):
    """Write the three CSV files. drop_after removes receipts at or after that date."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for cid, (_, receipts) in CLIENTS.items():
        for tid, when, total, n_lines in receipts:
            if drop_after and when >= drop_after:
                continue
            lines += [(cid, tid, when, total)] * n_lines
    ids = list(CLIENTS)
    pd.DataFrame({"client_id": ids, "age": [CLIENTS[i][0] for i in ids],
                  "gender": "F"}).to_csv(folder / "clients.csv.gz", index=False)
    pd.DataFrame(lines, columns=["client_id", "transaction_id", "transaction_datetime",
                                 "purchase_sum"]).to_csv(folder / "purchases.csv.gz", index=False)
    pd.DataFrame({"client_id": ids, "treatment_flg": [0, 1] * 3,
                  "target": [0, 1, 0, 1, 0, 1]}).to_csv(folder / "uplift_train.csv.gz", index=False)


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
    assert "spend_quintile" not in f.columns      # removed on purpose, see DECISIONS.md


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
