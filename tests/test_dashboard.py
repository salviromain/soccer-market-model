"""The public dashboard runs on the committed exports without errors."""

from pathlib import Path

import pytest

APP_DIR = Path(__file__).parents[1] / "app"


@pytest.mark.parametrize("page", ["season_page", "market_page", "forward_page", "about_page"])
def test_dashboard_page_runs(page):
    testing = pytest.importorskip("streamlit.testing.v1")
    script = (
        f"import sys\nsys.path.insert(0, {str(APP_DIR)!r})\n"
        f"import streamlit_app\nstreamlit_app.{page}()\n"
    )
    at = testing.AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize(
    ("league", "last_direct", "playoff", "first_down"),
    [
        ("EPL", 4, None, 18),
        ("La Liga", 4, None, 18),
        ("Bundesliga", 4, 16, 17),
        ("Serie A", 4, None, 18),
        ("Ligue 1", 3, 16, 17),
    ],
)
def test_standings_status_icons(league, last_direct, playoff, first_down):
    testing = pytest.importorskip("streamlit.testing.v1")
    script = (
        f"import sys\nsys.path.insert(0, {str(APP_DIR)!r})\n"
        "import streamlit_app as app\napp.season_page()\n"
    )
    at = testing.AppTest.from_string(script).run()
    at.selectbox[0].select(league).run()
    assert not at.exception
    standings = at.dataframe[0].value.set_index("projected_rank")["status"]
    assert standings.loc[last_direct].startswith("data:image/png;base64,")
    assert standings.loc[first_down] == standings.iloc[-1]
    assert standings.loc[first_down] != standings.loc[last_direct]
    if playoff:
        assert standings.loc[playoff].startswith("data:image/png;base64,")
        assert standings.loc[playoff] != standings.loc[first_down]
    else:
        assert standings.isna().loc[first_down - 1]
