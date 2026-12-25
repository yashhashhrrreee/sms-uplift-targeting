"""Run the real Streamlit page headlessly and check what it shows."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def run_app(cost=None, profit=None, list_size=None, budget=None):
    at = AppTest.from_file(APP, default_timeout=120).run()
    for index, value in enumerate((cost, profit, list_size, budget)):
        if value is not None:
            at.sidebar.number_input[index].set_value(value)
    return at.run() if any(v is not None for v in (cost, profit, list_size, budget)) else at


def texts(at):
    return [m.value for group in (at.error, at.warning, at.info, at.success) for m in group]


def test_default_page_loads_and_recommends_the_top_quarter():
    at = run_app()
    assert not at.exception
    assert [s.value for s in at.subheader][0].startswith("Text the top 25% of your list: 25,000 clients")
    assert any("assumptions" in m.value for m in at.info)
    assert any("paired test shows this beats texting everyone" in t for t in texts(at))
    assert any("recently active" in t and "100,000" in t for t in texts(at))
    assert [m.label for m in at.metric][0].startswith("Expected net profit")


def test_page_says_do_not_text_when_nothing_is_profitable():
    at = run_app(cost=8.0, profit=40.0)
    assert not at.exception
    assert at.subheader[0].value.startswith("Do not text")
    assert any("do not text" in m.value for m in at.error)
    assert any("outside the range" in m.value for m in at.warning)


def test_page_warns_when_the_interval_includes_zero():
    at = run_app(cost=5.0, profit=85.46)
    assert not at.exception
    assert any("uncertain" in m.value for m in at.warning)
    assert "uncertain whether it pays" in at.subheader[0].value


def test_off_the_grid_the_page_gives_no_verdict_on_beating_everyone():
    at = run_app(cost=3.5, profit=85.46)
    assert not at.exception
    joined = " ".join(texts(at))
    assert "paired comparison with texting everyone is not available" in joined
    assert "not shown to beat" not in joined


def test_list_size_changes_the_totals_and_the_population_note():
    small, large = run_app(list_size=10_000, budget=1_000_000), run_app(list_size=1_000_000, budget=100_000_000)
    assert not small.exception and not large.exception
    assert any("1,000,000" in t for t in texts(large))
    assert small.metric[0].value != large.metric[0].value
