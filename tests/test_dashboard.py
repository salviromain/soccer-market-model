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
