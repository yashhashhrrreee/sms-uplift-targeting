"""The README and the recommendation are generated from app_data/summary.json by src/make_docs.py.

These tests check that the committed documents equal what the script produces from the saved summary, so no
number can drift from the saved results, and that the facts the wording relies on still hold.
They check that the text agrees with the saved results, not that the saved results are right.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "app_data" / "summary.json").read_text())
DOCS = ("README.md", "reports/recommendation.md", "docs/index.html")


def regenerate(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "src" / "make_docs.py"), str(tmp_path)], check=True, capture_output=True)
    return {d: (tmp_path / d).read_text(encoding="utf-8") for d in DOCS}


def test_committed_documents_equal_their_regeneration_from_the_saved_summary(tmp_path):
    for name, text in regenerate(tmp_path).items():
        committed = (ROOT / name).read_text(encoding="utf-8").replace("\r\n", "\n")
        assert committed == text, f"{name} differs from the output of src/make_docs.py: edit the script, not the document"


def test_a_changed_number_in_a_document_would_be_detected(tmp_path):
    fresh = regenerate(tmp_path)["reports/recommendation.md"]
    assert "61,000" in fresh                                                # the figure that is quoted from the saved results
    assert fresh.replace("61,000", "62,000") != fresh


def test_the_templates_have_no_hand_typed_results():
    """Numbers typed into the document templates, outside {placeholders}, may only be the scenario labels, the list size
    used in the examples, the confidence level, step counts and the labels of the share buckets. Reviewed by hand;
    anything new fails here. (Chart pixel layout lives in svg_charts.py and site_style.css, which hold no results.)"""
    found = set()
    for name in ("make_docs.py", "make_site.py", "doc_helpers.py"):
        src = (ROOT / "src" / name).read_text(encoding="utf-8")
        body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
        body = re.sub(r"\{[^{}]*\}", " ", body)
        found |= {t.rstrip(",").replace(",", "") for t in re.findall(r"(?<![\w.\[\]'#-])\d[\d,]*(?:\.\d+)?(?![\w\[\]'])", body)}
    # 10/25/50: share buckets whose keys sit next to them in the code; 6: the step number; 650: download size in MB;
    # 20: the margin in a docstring; 0.00: the net profit of texting no one; 1024: bytes per KB in a print; 30: "last 30 days" in a feature label; 3: scenario cost and the "three weeks" wording is in words
    reviewed = {"0", "1", "2", "3", "4", "5", "6", "10", "12", "25", "30", "40", "50", "80", "95", "100", "120", "100000", "650", "20", "0.00", "1024"}
    assert found <= reviewed, sorted(found - reviewed)


def test_documents_never_mention_the_local_only_files():
    """Local-only markdown files are the ones .gitignore lists by name; the documents must not point to them."""
    ignored = [l.strip() for l in (ROOT / ".gitignore").read_text().splitlines() if l.strip().endswith(".md")]
    assert ignored, "expected local-only files to be listed in .gitignore"
    for name in DOCS:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert not any(f in text for f in ignored)


def test_headline_claims_match_the_saved_verdicts():
    """The wording in the documents rests on these facts; if a saved result changes, this fails first."""
    main = [c["key"] for c in S["cells"] if c["cost"] == 3 and abs(c["profit"] - S["step3"]["main_profit"]) < 1e-9][0]
    ref = S["reference"][main]
    flags = ref["criteria"][S["selected_model"]]
    assert flags["worth_using"] and flags["beats_everyone"] and flags["S3_makes_money"]
    assert ref[S["selected_model"]]["depth"] == 0.25
    assert S["step5"]["qini"]["recent_big_spenders"]["hi"] < 0                 # ranking by recent spend is worse than random
    assert S["step5"]["calibration"]["predictions_match"] is False             # the calibration limit stated in the README
    assert S["step4"]["rules_passed_of_recovery"] == 2                         # the Step 4 miss stated in the README
    assert S["step3"]["ci_low"] <= S["step3"]["break_even_lift"] <= S["step3"]["ci_high"]   # "the 95% range includes the break-even"
    quarter = [c for c in S["cells"] if abs(S["reference"][c["key"]][S["selected_model"]]["depth"] - 0.25) < 1e-9]
    assert {(c["cost"], round(c["profit"], 2)) for c in quarter if c["cost"] == 3} == {(3, 80.0), (3, 85.46)}   # "top quarter" at 3 rubles only where supported
