import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import app_logic as logic
import uplift

S = logic.load_summary()
MAIN = (3, S["defaults"]["profit"])
BIG = 1e12


def ev(cost, profit, list_size=100_000, budget=300_000, summary=S):
    return logic.evaluate(summary, cost, profit, list_size, budget)


def codes(out):
    return {w["code"] for w in out["warnings"]}


# ------------------------------------------------------------------ the summary file
def test_summary_is_small_and_has_no_client_level_data():
    text = (ROOT / "app_data" / "summary.json").read_text()
    assert len(text) < 200_000
    assert "client_id" not in text
    assert set(S) == {"selected_model", "list_size", "budget", "grid", "defaults", "cells", "train_lift", "test",
                      "reference", "step5", "step3", "step4", "step2", "data_facts", "profile"}
    for p in S["train_lift"]:
        assert len(S["train_lift"][p]) == 101 and len(S["test"][p]["lift"]) == 101      # curves on the 1% grid, nothing finer


# ------------------------------------------------------------------ choosing the share
def test_choose_share_hand_cases():
    flat = np.full(101, 0.05)                                 # a 5-point lift at every depth
    assert logic.choose_share(flat, cost=3, profit=100) == 1.0    # 0.05*100 = 5 > 3: text everyone
    assert logic.choose_share(flat, cost=6, profit=100) == 0.0    # 5 < 6: nothing makes money
    top = np.where(np.arange(101) <= 20, 0.12, 0.02)          # strong lift only in the top 20%
    assert logic.choose_share(top, cost=3, profit=100) == pytest.approx(0.2, abs=0.05)


def test_choose_share_is_the_same_rule_as_step_5():
    rng = np.random.default_rng(0)
    for _ in range(200):
        lift = np.sort(rng.normal(0.04, 0.03, 101))[::-1]
        cost, profit = rng.uniform(0.5, 8), rng.uniform(20, 160)
        net = uplift.net_profit(lift[::5], uplift.DEPTHS, profit, cost)
        assert logic.choose_share(lift, cost, profit) == uplift.choose_depth(uplift.DEPTHS, net)


def test_reproduces_the_frozen_train_chosen_depths_for_all_12_cells():
    frozen = json.loads((ROOT / "reports" / "step5_frozen.json").read_text())
    for cell in frozen["cells"]:
        out = ev(cell["cost"], cell["profit"], list_size=1, budget=BIG)
        assert out["train_share"][S["selected_model"]] == frozen["depths"][S["selected_model"]][cell["key"]]
        assert out["train_share"]["recent_big_spenders"] == frozen["depths"]["recent_big_spenders"][cell["key"]]


def test_the_share_is_chosen_from_train_data_and_never_from_test_data():
    scrambled = copy.deepcopy(S)
    for p in scrambled["test"]:
        scrambled["test"][p] = {k: list(np.random.default_rng(1).normal(0, 1, 101)) for k in ("lift", "lo", "hi")}
    for cost, profit in ((3, S["defaults"]["profit"]), (5, 120), (1, 40), (3.5, 70)):
        a, b = ev(cost, profit), ev(cost, profit, summary=scrambled)
        assert a["train_share"] == b["train_share"] and a["share_used"] == b["share_used"]


# ------------------------------------------------------------------ the test-set numbers match Step 5's saved results
def test_reproduces_the_saved_step_5_test_results_for_all_12_cells():
    for cell in S["cells"]:
        out = ev(cell["cost"], cell["profit"], list_size=1, budget=BIG)
        ref = S["reference"][cell["key"]]
        for policy, key in ((S["selected_model"], "model"), ("recent_big_spenders", "spenders_own")):
            r, got = ref[policy], out["rows"][key]
            assert got["share"] == r["depth"]
            for a, b in ((got["net_per_client"], r["net"]["est"]), (got["net_lo"], r["net"]["lo"]), (got["net_hi"], r["net"]["hi"])):
                assert a == pytest.approx(b, abs=1e-9)
        e = out["rows"]["everyone"]
        assert (e["net_per_client"], e["net_lo"], e["net_hi"]) == pytest.approx(
            (ref["everyone"]["est"], ref["everyone"]["lo"], ref["everyone"]["hi"]), abs=1e-9)


def test_main_case_headline_numbers():
    out = ev(*MAIN)
    m = out["rows"]["model"]
    assert out["share_used"] == 0.25 and m["clients"] == 25_000
    assert m["net_per_client"] == pytest.approx(0.613, abs=1e-3) and m["net_lo"] == pytest.approx(0.287, abs=1e-3)
    assert m["total"] == pytest.approx(m["net_per_client"] * 100_000)          # totals scale with the list size
    assert out["rows"]["everyone"]["net_per_client"] == pytest.approx(-0.162, abs=1e-3)
    assert out["rows"]["no_one"]["total"] == 0


def test_random_row_is_the_overall_lift_scaled_by_the_share():
    out = ev(*MAIN)
    ov = S["test"][S["selected_model"]]["lift"][100]
    assert out["rows"]["random"]["net_per_client"] == pytest.approx(0.25 * (ov * out["profit_used"] - 3))


def test_totals_scale_with_list_size():
    a, b = ev(*MAIN, list_size=1_000), ev(*MAIN, list_size=200_000, budget=BIG)
    assert a["rows"]["model"]["net_per_client"] == pytest.approx(b["rows"]["model"]["net_per_client"])
    assert b["rows"]["model"]["total"] == pytest.approx(200_000 * a["rows"]["model"]["total"] / 1_000)


# ------------------------------------------------------------------ budget
def test_budget_cap():
    assert logic.budget_cap_share(30_000, 3, 100_000) == pytest.approx(0.10)
    assert logic.budget_cap_share(10**9, 3, 100_000) == 1.0
    assert logic.budget_cap_share(0, 3, 100_000) == 0.0
    assert logic.budget_cap_share(29_999, 3, 100_000) == pytest.approx(0.09)        # rounds down: never overspends


def test_a_binding_budget_limits_the_share_and_says_so():
    out = ev(*MAIN, budget=30_000)
    assert out["share_used"] == pytest.approx(0.10) and out["budget_binds"]
    assert out["rows"]["model"]["sms_spend"] <= 30_000
    assert "budget_binds" in codes(out)
    assert "budget_binds" not in codes(ev(*MAIN))                                    # the default budget does not bind


# ------------------------------------------------------------------ warnings
def test_main_case_shows_the_paired_result_and_no_uncertainty_warning():
    c = codes(ev(*MAIN))
    assert "beats_everyone_paired" in c and "uncertain" not in c and "nothing_profitable" not in c


def test_nothing_profitable_warns_and_texts_no_one():
    out = ev(8, 40)                                           # break-even lift 20 points: nothing pays
    assert out["share_used"] == 0 and "nothing_profitable" in codes(out)
    assert out["rows"]["model"]["net_per_client"] == 0 and out["rows"]["model"]["clients"] == 0
    assert "outside_range" in codes(out)


def test_uncertain_when_the_test_interval_includes_zero():
    out = ev(5, S["defaults"]["profit"])                      # a tested cell where the interval is [-0.02, 0.57]
    assert out["rows"]["model"]["net_lo"] <= 0 < out["rows"]["model"]["net_hi"]
    assert "uncertain" in codes(out)


def test_tested_cell_where_targeting_is_not_shown_to_beat_everyone():
    assert "not_shown_to_beat_everyone" in codes(ev(3, 120))


def test_best_share_of_100_percent_is_called_texting_everyone():
    assert "share_is_everyone" in codes(ev(1, 120))


def test_off_the_grid_says_the_paired_comparison_is_unavailable_and_draws_no_conclusion():
    for cost, profit in ((3.5, S["defaults"]["profit"]), (2, 90), (3, 85.47)):
        out = ev(cost, profit)
        text = " ".join(w["text"] for w in out["warnings"])
        assert "paired_unavailable" in codes(out)
        assert "not available for these inputs" in text
        assert "not shown to beat" not in text                       # never concluded from overlapping separate intervals
        assert "beats_everyone_paired" not in codes(out) and "not_shown_to_beat_everyone" not in codes(out)


def test_a_budget_that_changes_the_share_also_loses_the_paired_result():
    out = ev(*MAIN, budget=30_000)
    assert "paired_unavailable" in codes(out) and out["paired"] is None


def test_inputs_close_to_a_tested_profit_are_snapped_to_it():
    assert ev(3, 85.46)["profit_used"] == S["cells"][[c["profit"] for c in S["cells"]].index(
        next(c["profit"] for c in S["cells"] if abs(c["profit"] - 85.46) < 0.005))]["profit"]
    assert ev(3, 85.47)["cell"] is None


def test_outside_the_tested_range():
    assert "outside_range" in codes(ev(6, 85.46)) and "outside_range" in codes(ev(3, 200))
    assert "outside_range" not in codes(ev(3, 85.46))


def test_population_note_is_always_shown_and_names_the_list_size():
    for args in (MAIN, (8, 40), (1, 120)):
        notes = [w["text"] for w in ev(*args, list_size=250_000)["warnings"] if w["code"] == "population_note"]
        assert len(notes) == 1 and "250,000" in notes[0] and "recently active" in notes[0] and "lapsed" in notes[0]
    assert {"assumptions_note", "calibration_note"} <= codes(ev(*MAIN))


def test_a_budget_too_small_to_send_anything():
    out = ev(*MAIN, budget=0)
    assert out["share_used"] == 0 and out["rows"]["model"]["clients"] == 0
    c = codes(out)
    assert "budget_too_small" in c and "uncertain" not in c and "nothing_profitable" not in c
