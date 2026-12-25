import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from step5_test import guard
from step5_train import cell_key, assumption_cells


def test_test_set_cannot_be_scored_twice(tmp_path):
    summary = tmp_path / "step5_test_summary.json"
    guard(summary)                                   # first use is fine
    summary.write_text("{}")
    with pytest.raises(RuntimeError, match="already been scored"):
        guard(summary)
    guard(summary, allow_rerun=True)                 # only on purpose


def test_assumption_cells_cover_the_grid_and_the_main_case():
    cells, main_profit = assumption_cells(427.294779)
    assert len(cells) == 12 and (3, main_profit) in cells
    assert main_profit == pytest.approx(0.2 * 427.294779)
    assert {c for c, _ in cells} == {1, 3, 5}
    assert len({cell_key(c, p) for c, p in cells}) == 12          # every cell has its own key
