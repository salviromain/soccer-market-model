import numpy as np
import pandas as pd
import pytest

from soccer_model.forward import calibration


@pytest.mark.parametrize("outcome,index", [("home", 0), ("draw", 1)])
def test_adjustment_changes_only_the_selected_outcomes_relative_weight(outcome, index):
    p = np.array([[0.50, 0.24, 0.26]])
    adjusted = calibration.adjust(p, outcome, 1.05)
    np.testing.assert_allclose(adjusted.sum(axis=1), 1)
    remaining = [i for i in range(3) if i != index]
    assert adjusted[0, index] > p[0, index]
    assert adjusted[0, remaining[0]] / adjusted[0, remaining[1]] == pytest.approx(
        p[0, remaining[0]] / p[0, remaining[1]]
    )


def test_shadow_comparison_uses_only_fixtures_with_recorded_adjustments():
    source = pd.DataFrame(
        {"result": ["D", "H"], "p_home": [0.5, 0.5], "p_draw": [0.24, 0.24], "p_away": [0.26, 0.26]}
    )
    recorded = calibration.record(
        source.iloc[:1], {"experiment": "example", "multipliers": {"draw": 1.07, "home": 0.99}}
    )
    settled = pd.concat([recorded, source.iloc[1:]]).rename(
        columns={c: f"{c}_model" for c in ["p_home", "p_draw", "p_away"]}
    )
    scores, bins = calibration.compare(settled)
    assert scores["matches"].tolist() == [1, 1]
    assert (scores["log_loss_adjusted"] < scores["log_loss_baseline"]).all()
    assert len(bins) == 4
