from dataclasses import asdict

import pandas as pd

from soccer_model.models import xgb_tune as t
from soccer_model.models.xgb import XgbConfig


def test_candidates_start_with_defaults_and_do_not_repeat():
    c = t.candidates(20, seed=1)
    assert c[0] == XgbConfig()
    assert len({tuple(asdict(x).items()) for x in c}) == 20
    for x in c[1:]:
        for k, values in t.SPACE.items():
            assert getattr(x, k) in values


def test_to_config_round_trip():
    cfg = XgbConfig(max_depth=4, half_life_days=730.0, learning_rate=0.05)
    row = pd.Series({**cfg.params(), "log_loss_1x2": 0.97})
    assert t.to_config(row) == cfg
    row_none = pd.Series({**XgbConfig().params(), "half_life_days": float("nan")})
    assert t.to_config(row_none).half_life_days is None
