"""Checks on docs/index.html: self-contained, mobile-ready, accessible, in story order, honest wording,
and consistent with the saved summary and with notebook 05."""
import json
import re
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import make_site
from doc_helpers import classify, n2, p2

S = json.loads((ROOT / "app_data" / "summary.json").read_text())
M = S["selected_model"]
HTML = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
ALLOWED_LINKS = {make_site.REPO, make_site.LINKEDIN, make_site.WEBSITE, make_site.PAGE}


def visible_text(html, with_collapsed=True):
    body = html.split("<body>", 1)[1]
    body = re.sub(r"<svg.*?</svg>", " ", body, flags=re.S)          # chart internals are covered by their captions
    if not with_collapsed:
        body = re.sub(r"<details>.*?</details>", " ", body, flags=re.S)
    body = re.sub(r"<[^>]+>", " ", body)
    return re.sub(r"\s+", " ", body)


def test_page_is_self_contained():
    assert "<script" not in HTML and "<iframe" not in HTML and "<img" not in HTML
    assert "@import" not in HTML and "url(" not in HTML and "<link rel=\"stylesheet\"" not in HTML
    assert " src=" not in HTML
    urls = set(re.findall(r"(?:href|content)=\"(https?://[^\"]+)\"", HTML))
    assert urls <= ALLOWED_LINKS, urls - ALLOWED_LINKS
    assert not re.findall(r"https?://(?!(?:github\.com/yashhashhrrreee|yashhashhrrreee\.github\.io|www\.linkedin\.com/in/yashhashhrrreee|yashashreebedmutha\.com))[^\s\"<)]+", HTML)


def test_page_is_mobile_ready():
    assert '<meta name="viewport" content="width=device-width, initial-scale=1">' in HTML
    assert '<html lang="en">' in HTML and HTML.startswith("<!doctype html>")
    assert "prefers-color-scheme: dark" in HTML
    assert "max-width: 45.99rem" in HTML                            # the narrow-screen layout for the grid table
    assert len(HTML.encode("utf-8")) < 100_000


def test_page_structure_and_story_order():
    assert HTML.count("<h1>") == 1 and 2 <= len(re.findall(r"<title>([^<]+)</title>", HTML)[0].split()) <= 4
    headings = re.findall(r"<h2 id=\"(\w+)\">", HTML)
    assert headings == ["hook", "question", "evidence", "tension", "solution", "why", "depends", "before", "built"]
    assert re.search(r"<h2>The short version</h2>", HTML)
    assert HTML.count("<section ") == 9 and HTML.count("<section aria-labelledby=") == 9


def test_every_chart_is_labelled_and_followed_by_a_plain_sentence_and_a_table():
    figures = re.findall(r"<figure>.*?</figure>", HTML, flags=re.S)
    assert len(figures) == 4
    for fig in figures:
        assert 'role="img"' in fig and "<title" in fig and "<desc" in fig
        assert "<figcaption>" in fig and "<details><summary>Show the numbers</summary>" in fig and "<table>" in fig
        assert len(re.sub(r"<[^>]+>", "", re.search(r"<figcaption>(.*?)</figcaption>", fig, flags=re.S).group(1)).split()) >= 12


def test_the_two_minute_budget():
    """Words a reader sees without expanding anything. Headlines, charts and the short-version box carry the story."""
    words = len(visible_text(HTML, with_collapsed=False).split())
    assert 350 <= words <= 1100, words


def test_author_and_links():
    assert make_site.AUTHOR == "Yashashree Bedmutha" and make_site.AUTHOR in HTML
    for url in (make_site.REPO, make_site.LINKEDIN, make_site.WEBSITE):
        assert f'<a href="{url}">' in HTML
    assert make_site.LINKEDIN.endswith("linkedin.com/in/yashhashhrrreee")
    assert make_site.WEBSITE == "https://yashashreebedmutha.com"


def test_requested_wording_and_no_overclaiming():
    s3 = S["step3"]
    be = p2(s3["break_even_lift"])
    text = visible_text(HTML)
    assert "falls just short" not in text and "just short" not in text
    assert f"includes {be}" in text and "uncertain whether texting everyone pays" in text            # the section 4 wording
    evidence = text.split("Yes. Customers who got the text bought more often.")[1].split("But the gain")[0]
    assert "uplift experiment" in evidence and "treatment flag" in evidence
    assert "look alike" in evidence and "consistent with random assignment" in evidence and "not proof" in evidence
    assert "description only" in text.lower() and "I make no claim about the cause" in text
    assert not re.search(r"\b(proves?|proved|guarantees?)\b", text, flags=re.I)
    assert "assumptions" in text and "assumed rubles" in text


def test_key_numbers_on_the_page_come_from_the_summary():
    s3, s5 = S["step3"], S["step5"]
    main = [c for c in S["cells"] if c["cost"] == 3 and abs(c["profit"] - s3["main_profit"]) < 1e-9][0]
    ref = S["reference"][main["key"]]
    text = visible_text(HTML)
    for needle in (p2(s3["rate_treated"]), p2(s3["rate_control"]), p2(s3["lift"]), p2(s3["ci_low"]), p2(s3["ci_high"]),
                   p2(s3["break_even_lift"]), n2(s3["main_profit"]), f"{s3['n_total']:,}", f"{s5['n_test']:,}",
                   n2(ref[M]["net"]["est"]), n2(ref[M]["net"]["lo"]), n2(ref[M]["net"]["hi"]), n2(abs(ref["everyone"]["est"])),
                   n2(ref[M]["minus_everyone"]["est"]), n2(S["step4"]["primary_mean_abs_error"] * 100), n2(S["step4"]["naive_mean_abs_error"] * 100),
                   n2(s5["calibration"]["slope"]), f"{S['data_facts']['n_purchase_lines']:,}"):
        assert needle in text, needle


def test_grid_on_the_page_matches_the_saved_verdicts():
    kinds = [classify(S["reference"][c["key"]], M)[0] for c in S["cells"]]
    cells = re.findall(r'<td class="(\w+)" data-label=', HTML)
    assert len(cells) == len(S["cells"]) == 12
    expected = {"win": kinds.count("top_beats"), "tie": kinds.count("everyone") + kinds.count("top_pays_tie"),
                "stop": kinds.count("none") + kinds.count("stop") + kinds.count("stop_loses_less")}
    assert {k: cells.count(k) for k in expected} == expected
    # the cases where targeting does not help must be on the page, not hidden
    assert "pays, not better" in HTML and "not shown to pay" in HTML


def test_top_group_profile_on_the_page_matches_notebook_05():
    """The description of the model's top 25% comes from the summary; the notebook printed the same table earlier."""
    nb = nbformat.read(ROOT / "notebooks" / "05_uplift_models.ipynb", 4)
    printed = "\n".join(str(o.get("text") or o.get("data", {}).get("text/plain", ""))
                        for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    table = printed.split("top 25% by predicted uplift (median)")[1]
    prof = S["profile"]
    for name in ("age", "recency_days", "frequency", "monetary", "spend_last_30d", "share_receipts_with_points_spent", "tenure_days"):
        line = [l for l in table.splitlines() if l.strip().startswith(name + " ")][0]
        top, rest = (float(x) for x in line.split()[-2:])
        assert abs(prof["top_median"][name] - top) < 0.006 and abs(prof["rest_median"][name] - rest) < 0.006, name


def test_balance_facts_on_the_page_match_notebook_02():
    nb = nbformat.read(ROOT / "notebooks" / "02_quality_balance.ipynb", 4)
    printed = "\n".join(str(o.get("text") or o.get("data", {}).get("text/plain", ""))
                        for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    assert f"{S['step2']['srm_p_value']:.3f}" in printed
    line = [l for l in printed.splitlines() if l.strip().startswith(S["step2"]["largest_smd_feature"] + " ")][-1]
    assert abs(float(line.split()[-1]) - S["step2"]["max_abs_smd"]) < 5e-5
