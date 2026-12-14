import numpy as np
import pandas as pd
import pytest

from soccer_model.models import xg_compare as xc


def test_compare_gap_and_groups():
    idx = [f"m{i}" for i in range(400)]
    rng = np.random.default_rng(0)
    b = pd.Series(rng.uniform(0.8, 1.2, 400), index=idx)
    a = b - 0.01
    divs = pd.Series(np.resize(["E0", "D1"], 400), index=idx)
    t = xc.compare(a, b, divs, "new", "old")
    assert t["group"].tolist() == ["EPL", "Bundesliga", "All leagues"]
    assert t["gap"].to_numpy() == pytest.approx(-0.01)
    assert (t["lo"] <= t["gap"]).all() and (t["gap"] <= t["hi"]).all()


def test_per_match_log_loss_aligns_on_match_id():
    preds = pd.DataFrame(
        {"match_id": ["b", "a"], "p_home": [0.5, 0.2], "p_draw": [0.3, 0.3], "p_away": [0.2, 0.5]}
    )
    results = pd.Series({"a": "A", "b": "H"})
    ll = xc.per_match_log_loss(preds, results)
    assert ll["a"] == pytest.approx(-np.log(0.5))
    assert ll["b"] == pytest.approx(-np.log(0.5))
