import numpy as np
import pandas as pd
import pytest

from soccer_model.evaluation import devig, scoring

# Typical Pinnacle 1X2 line: favourite, draw, longshot, about 2.5% margin.
ODDS = np.array([[1.50, 4.40, 7.20], [2.45, 3.30, 3.05]])


@pytest.mark.parametrize("method", list(devig.METHODS))
def test_probabilities_sum_to_one(method):
    p = devig.METHODS[method](ODDS)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-10)
    assert (p > 0).all()


def test_multiplicative_is_plain_normalisation():
    q = 1 / ODDS
    np.testing.assert_allclose(devig.multiplicative(ODDS), q / q.sum(axis=1, keepdims=True))


@pytest.mark.parametrize("method", ["power", "shin"])
def test_fair_odds_are_left_alone(method):
    fair = 1 / np.array([[0.5, 0.3, 0.2]])
    np.testing.assert_allclose(devig.METHODS[method](fair), [[0.5, 0.3, 0.2]], atol=1e-9)


@pytest.mark.parametrize("method", ["power", "shin"])
def test_longshot_loses_more_than_under_normalisation(method):
    mult = devig.multiplicative(ODDS)[0]
    other = devig.METHODS[method](ODDS)[0]
    assert other[2] < mult[2]  # longshot probability cut further
    assert other[0] > mult[0]  # favourite gets it back


def test_power_handles_booksum_below_one():
    # Best prices across bookmakers can add up to less than 1.
    odds = np.array([[2.10, 3.80, 4.20]])
    assert devig.overround(odds)[0] < 0
    np.testing.assert_allclose(devig.power(odds).sum(axis=1), 1.0, atol=1e-10)


def test_shin_insider_share_is_small_and_positive():
    _, z = devig.shin_probabilities(ODDS)
    assert ((z > 0) & (z < 0.1)).all()


def test_missing_odds_give_missing_probabilities():
    odds = np.array([[1.5, np.nan, 7.2], [2.45, 3.30, 3.05], [1.0, 3.3, 3.05]])
    for method in devig.METHODS.values():
        p = method(odds)
        assert np.isnan(p[0]).all()
        np.testing.assert_allclose(p[1].sum(), 1.0, atol=1e-10)
        assert np.isnan(p[2]).all()  # odds of 1.0 are not a real price


def test_scores_for_a_perfect_forecast_are_zero():
    p = np.array([[1.0, 0.0, 0.0]])
    y = np.array([0])
    assert scoring.log_loss(p, y)[0] == pytest.approx(0.0)
    assert scoring.brier(p, y)[0] == 0.0
    assert scoring.rps(p, y)[0] == 0.0


def test_hand_computed_scores():
    p = np.array([[0.5, 0.3, 0.2]])
    home = np.array([0])
    assert scoring.log_loss(p, home)[0] == pytest.approx(-np.log(0.5))
    assert scoring.brier(p, home)[0] == pytest.approx(0.25 + 0.09 + 0.04)
    assert scoring.rps(p, home)[0] == pytest.approx((0.5**2 + 0.2**2) / 2)


def test_rps_punishes_distant_misses_more():
    p = np.array([[0.7, 0.2, 0.1], [0.7, 0.2, 0.1]])
    draw_then_away = scoring.rps(p, np.array([1, 2]))
    assert draw_then_away[0] < draw_then_away[1]


def test_uniform_log_loss_is_log_three():
    p = np.full((1, 3), 1 / 3)
    assert scoring.log_loss(p, np.array([2]))[0] == pytest.approx(np.log(3))


def test_result_index():
    assert scoring.result_index(pd.Series(["H", "D", "A"])).tolist() == [0, 1, 2]


def test_benchmark_prefers_pinnacle_then_betfair():
    from soccer_model.evaluation.market_baseline import benchmark_odds

    nan = float("nan")
    df = pd.DataFrame(
        {
            "pin_close_h": [1.5, nan, nan],
            "pin_close_d": [4.4, nan, nan],
            "pin_close_a": [7.2, nan, nan],
            "bfe_close_h": [1.6, 2.5, nan],
            "bfe_close_d": [4.2, 3.3, nan],
            "bfe_close_a": [7.0, 3.0, nan],
        }
    )
    x, source = benchmark_odds(df, ("h", "d", "a"))
    assert source[:2].tolist() == ["pinnacle", "betfair"] and pd.isna(source[2])
    assert x[0, 0] == 1.5 and x[1, 0] == 2.5 and np.isnan(x[2]).all()
