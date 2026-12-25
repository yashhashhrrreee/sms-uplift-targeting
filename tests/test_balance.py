import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from balance import smd, smd_table, srm_test, missing_rate_by_group, category_share_by_group


def test_smd_hand_example():
    # means 2 and 4, both variances 1 -> (2 - 4) / 1 = -2
    assert smd([1, 2, 3], [3, 4, 5]) == pytest.approx(-2)


def test_smd_sign_is_treatment_minus_control():
    assert smd([10, 11, 12], [1, 2, 3]) > 0


def test_smd_ignores_missing_values():
    assert smd([1, 2, 3, np.nan], [3, 4, 5, np.nan]) == pytest.approx(-2)


def test_smd_constant_column_is_nan_not_inf():
    assert np.isnan(smd([1, 1, 1], [1, 1, 1]))


def test_smd_table_uses_the_group_column():
    df = pd.DataFrame({"treatment_flg": [1, 1, 1, 0, 0, 0], "x": [1, 2, 3, 3, 4, 5]})
    assert smd_table(df, ["x"]).loc["x"] == pytest.approx(-2)


def test_srm_even_split_gives_p_of_one():
    assert srm_test(100, 100)["p_value"] == pytest.approx(1.0)


def test_srm_hand_example():
    # 60/40 vs expected 50/50: chi2 = 10^2/50 + 10^2/50 = 4, p = 0.0455
    r = srm_test(60, 40)
    assert r["chi2"] == pytest.approx(4.0)
    assert r["p_value"] == pytest.approx(0.0455, abs=1e-4)


def test_srm_depends_on_the_assumed_split():
    # the same counts are a perfect match for a 60/40 plan
    assert srm_test(60, 40, expected_treated_share=0.6)["p_value"] == pytest.approx(1.0)


def test_missing_rate_by_group():
    df = pd.DataFrame({"treatment_flg": [1, 1, 1, 1, 0, 0, 0, 0],
                       "age": [30, np.nan, 40, 50, 30, 31, np.nan, np.nan]})
    rates, p = missing_rate_by_group(df, "age")
    assert rates.loc[1] == 0.25 and rates.loc[0] == 0.5
    assert 0 < p <= 1


def test_missing_rate_with_nothing_missing():
    df = pd.DataFrame({"treatment_flg": [1, 0, 1, 0], "age": [1, 2, 3, 4]})
    rates, p = missing_rate_by_group(df, "age")
    assert (rates == 0).all()
    assert np.isnan(p)          # no crash, and no made-up p-value


def test_category_share_rows_sum_to_one():
    df = pd.DataFrame({"treatment_flg": [1, 1, 0, 0, 0], "gender": ["F", "M", "F", "F", "M"]})
    shares, p = category_share_by_group(df, "gender")
    assert shares.sum(axis=1).tolist() == pytest.approx([1.0, 1.0])
    assert shares.loc[1, "F"] == 0.5 and shares.loc[0, "F"] == pytest.approx(2 / 3)


def test_step2_notebook_never_reads_the_outcome():
    """Step 2 must not look at the outcome. 'target' may only appear in a comment or the guard assert."""
    import json
    nb = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / "02_quality_balance.ipynb").read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for line in "".join(cell["source"]).splitlines():
            if "target" in line:
                assert line.strip().startswith("#") or "assert 'target' not in df.columns" in line, line
