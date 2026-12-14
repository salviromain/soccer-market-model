import numpy as np
import pandas as pd
import pytest

from soccer_model.evaluation import report


def test_bootstrap_of_constant_has_no_width():
    mean, lo, hi = report.paired_bootstrap(np.full(500, 0.02), n_boot=200)
    assert mean == lo == hi == pytest.approx(0.02)


def test_bootstrap_interval_matches_standard_error():
    rng = np.random.default_rng(1)
    x = rng.normal(0.01, 0.5, 4000)
    mean, lo, hi = report.paired_bootstrap(x, n_boot=1000)
    se = x.std() / np.sqrt(len(x))
    assert lo < mean < hi
    assert (hi - lo) / 2 == pytest.approx(1.96 * se, rel=0.1)


def test_bootstrap_is_reproducible():
    x = np.random.default_rng(2).normal(size=300)
    assert report.paired_bootstrap(x, n_boot=100) == report.paired_bootstrap(x, n_boot=100)


def test_calibration_bins_have_equal_counts():
    p = np.random.default_rng(3).uniform(size=1000)
    b = report.calibration_bins(p, p > 0.5, n_bins=10)
    assert len(b) == 10
    assert (b["n"] == 100).all()
    assert b["forecast"].is_monotonic_increasing


def test_ece_small_when_calibrated_large_when_biased():
    rng = np.random.default_rng(4)
    p = rng.uniform(0.1, 0.6, 50_000)
    hit = rng.random(len(p)) < p
    assert report.ece(p, hit) < 0.01
    # Forecasts 10 points too high everywhere: ECE close to 0.10.
    assert report.ece(np.clip(p + 0.1, 0, 1), hit) == pytest.approx(0.10, abs=0.01)


def test_ece_noise_matches_calibrated_ece():
    rng = np.random.default_rng(5)
    p = rng.uniform(0.2, 0.4, 5000)
    noise = report.ece_noise(p, n_sims=100)
    observed = [report.ece(p, rng.random(len(p)) < p) for _ in range(100)]
    assert noise == pytest.approx(np.mean(observed), rel=0.2)


def _fake_files(tmp_path, n=600):
    rng = np.random.default_rng(6)
    p_home = rng.uniform(0.25, 0.65, n)
    p_draw = np.full(n, 0.26)
    p_away = 1 - p_home - p_draw
    u = rng.random(n)
    result = np.where(u < p_home, "H", np.where(u < p_home + p_draw, "D", "A"))
    p_over = rng.uniform(0.35, 0.65, n)
    common = {
        "match_id": [f"m{i}" for i in range(n)],
        "div": np.resize(["E0", "D1"], n),
        "season": np.resize(["1920", "2122"], n),
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    }
    market = pd.DataFrame(
        common
        | {
            "result": result,
            "over_2_5": rng.random(n) < p_over,
            "source_1x2": "pinnacle",
            "source_ou": "pinnacle",
            "p_home": p_home,
            "p_draw": p_draw,
            "p_away": p_away,
            "p_over": p_over,
            "p_under": 1 - p_over,
        }
    )
    market.loc[0, "source_1x2"] = None  # no benchmark: must be left out
    shrink = 0.8  # the "model" is the market pulled towards a third each
    pred = pd.DataFrame(
        common
        | {
            "p_home": shrink * p_home + (1 - shrink) / 3,
            "p_draw": shrink * p_draw + (1 - shrink) / 3,
            "p_away": shrink * p_away + (1 - shrink) / 3,
            "p_over": shrink * p_over + (1 - shrink) / 2,
            "p_under": 1 - (shrink * p_over + (1 - shrink) / 2),
            "home_promoted": False,
            "away_promoted": np.resize([True, False, False], n),
        }
    )
    pred_path, market_path = tmp_path / "pred.parquet", tmp_path / "market.parquet"
    pred.to_parquet(pred_path)
    market.to_parquet(market_path)
    return pred_path, market_path


def test_load_drops_matches_without_benchmark(tmp_path):
    pred_path, market_path = _fake_files(tmp_path)
    df = report.load(pred_path, market_path)
    assert len(df) == 599
    assert "m0" not in set(df["match_id"])
    assert {"p_home_model", "p_home_market"} <= set(df.columns)


def test_render_end_to_end(tmp_path):
    pred_path, market_path = _fake_files(tmp_path)
    df = report.load(pred_path, market_path)
    md = report.render(
        df, report.ou_subset(df), "Fake", "fake", pred_path, figures=tmp_path / "fig"
    )
    assert "## Headline" in md
    assert "| EPL |" in md and "| Bundesliga |" in md
    assert "With a promoted team" in md
    assert (tmp_path / "fig" / "fake_reliability.png").stat().st_size > 10_000
    assert (tmp_path / "fig" / "fake_gap_by_league.png").exists()
