import numpy as np
import pandas as pd
import pytest

from soccer_model.evaluation import betting as b


def _matches():
    idx = pd.Index(["m1", "m2"], name="match_id")
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-08-12", "2023-08-13"]),
            "season": ["2324", "2324"],
            "div": ["E0", "E0"],
            "result": ["H", "D"],
            "home_goals": [2, 1],
            "away_goals": [1, 1],
            "best_pre_h": [2.2, 1.5],
            "best_pre_d": [3.4, 3.8],
            "best_pre_a": [3.6, 7.0],
            "best_pre_over": [1.9, 1.8],
            "best_pre_under": [2.0, 2.1],
            "b365_pre_h": [2.0, 1.4],
            "b365_pre_d": [3.2, 4.2],
            "b365_pre_a": [3.4, 6.5],
            "b365_pre_over": [1.8, 1.7],
            "b365_pre_under": [1.9, 2.0],
        },
        index=idx,
    )


def _probs(home, draw, away, over):
    return pd.DataFrame(
        {
            "p_home": home,
            "p_draw": draw,
            "p_away": away,
            "p_over": over,
            "p_under": 1 - np.asarray(over),
        },
        index=pd.Index(["m1", "m2"], name="match_id"),
    )


def test_candidates_prices_and_results():
    m = _matches()
    p = _probs([0.5, 0.6], [0.25, 0.25], [0.25, 0.15], [0.55, 0.5])
    c = b.candidates(p, m, close=p, price="b365")
    row = c[(c["match_id"] == "m1") & (c["outcome"] == "home")].iloc[0]
    assert row["price"] == 2.0 and row["won"]
    over = c[c["outcome"] == "over"].set_index("match_id")["won"]
    assert over["m1"] and not over["m2"]  # 3 goals vs 2 goals
    assert c[(c["match_id"] == "m2") & (c["outcome"] == "draw")]["won"].item()


def test_select_one_bet_per_match_with_capped_kelly():
    m = _matches()
    # m1: home edge 0.5*2.2-1 = 0.10, draw edge 0.3*3.4-1 = 0.02 -> home only.
    # m2: away edge 0.2*7.0-1 = 0.40 but price 7.0 > max_odds 4 -> draw edge 0.3*3.8-1 = 0.14.
    p = _probs([0.5, 0.5], [0.3, 0.3], [0.2, 0.2], [0.5, 0.5])
    c = b.candidates(p, m, close=p)
    bets = b.select(c, b.Rule(markets=("1x2",), min_edge=0.05, max_odds=4.0))
    assert list(zip(bets["match_id"], bets["outcome"], strict=True)) == [
        ("m1", "home"),
        ("m2", "draw"),
    ]
    home = bets.iloc[0]
    assert home["edge"] == pytest.approx(0.10)
    assert home["stake"] == pytest.approx(0.02)  # quarter Kelly 0.0208 hits the 2% cap
    assert home["profit"] == pytest.approx(0.02 * 1.2)
    draw = bets.iloc[1]
    assert draw["stake"] == pytest.approx(0.25 * 0.14 / 2.8)
    assert draw["profit"] == pytest.approx(draw["stake"] * 2.8)
    assert draw["clv"] == pytest.approx(3.8 * 0.3 - 1)


def test_bankroll_and_drawdown():
    bets = pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-03"]),
            "profit": [0.05, 0.05, -0.5, 0.2],
        }
    )
    path = b.bankroll_path(bets)
    assert path.to_numpy() == pytest.approx([1.1, 0.55, 0.66])
    assert b.max_drawdown(path) == pytest.approx(0.5)
    assert b.max_drawdown(pd.Series(dtype=float)) == 0.0


def test_ratio_bootstrap_point_estimate():
    roi, lo, hi = b.ratio_bootstrap([1.0, -1.0, 2.0], [1.0, 1.0, 2.0], n_boot=200)
    assert roi == pytest.approx(0.5)
    assert lo <= roi <= hi


def test_pre_registered_rules_are_unchanged():
    """config/betting_rule.yaml is the pre-registration: changing it must be deliberate."""
    rules = {r.name: r for r in b.load_rules()}
    assert set(rules) == {"model", "shopping", "shopping_bet365"}
    model = rules["model"]
    assert (model.role, model.probabilities, model.price) == ("primary", "blend", "best")
    assert model.markets == ("1x2", "ou")
    assert (model.min_edge, model.max_odds, model.kelly_fraction, model.max_stake) == (
        0.05,
        4.0,
        0.25,
        0.02,
    )
    assert rules["shopping_bet365"].price == "b365"
    assert all(r.probabilities == "market_pre" for n, r in rules.items() if n != "model")


def test_run_refuses_test_seasons():
    m = _matches()
    p = _probs([0.5, 0.5], [0.3, 0.3], [0.2, 0.2], [0.5, 0.5])
    with pytest.raises(ValueError, match="locked"):
        b.run([b.Rule()], m, {"blend": p}, p, seasons=["2425"])
