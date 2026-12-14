import numpy as np
import pandas as pd
import pytest

from soccer_model.evaluation import compare as c


def test_pool_reduces_to_market_when_model_weight_is_zero():
    mkt = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    mod = np.array([[0.3, 0.3, 0.4], [0.6, 0.2, 0.2]])
    np.testing.assert_allclose(c.pool([1.0, 0.0], mkt, mod), mkt)
    both = c.pool([0.5, 0.5], mkt, mod)
    np.testing.assert_allclose(both.sum(axis=1), 1.0)
    # equal weights: geometric mean, renormalised
    g = np.sqrt(mkt * mod)
    np.testing.assert_allclose(both, g / g.sum(axis=1, keepdims=True))


def test_pre_closing_prefers_pinnacle_then_betfair():
    cols = {}
    for p in ("pin_pre", "bfe_pre"):
        for o in ("h", "d", "a", "over", "under"):
            cols[f"{p}_{o}"] = [np.nan, np.nan, np.nan]
    m = pd.DataFrame(cols, index=["pin", "bfe", "none"])
    m.loc["pin", ["pin_pre_h", "pin_pre_d", "pin_pre_a"]] = [2.0, 3.5, 4.0]
    m.loc["bfe", ["bfe_pre_h", "bfe_pre_d", "bfe_pre_a"]] = [1.5, 4.5, 7.0]
    out = c.pre_closing(m)
    assert out.loc["pin", ["p_home", "p_draw", "p_away"]].sum() == pytest.approx(1.0)
    assert out.loc["bfe", "p_home"] > 0.6  # 1.5 odds favourite
    assert out.loc["none"].isna().all()
