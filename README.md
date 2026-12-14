# soccer-market-model

Predicting soccer matches in Europe's big 5 leagues and testing the predictions against the betting market (Pinnacle closing odds).

**Status:** work in progress.

## Plan

- Data: [Football-Data.co.uk](https://www.football-data.co.uk/) (results, Pinnacle odds) and [Understat](https://understat.com/) (xG), 2014/15 to 2025/26
- Models: time-weighted Dixon-Coles baseline vs an XGBoost Poisson goals model, both producing a scoreline grid
- Evaluation: walk-forward only; log loss, Brier, RPS and calibration vs the de-vigged closing line; CLV and ROI with bootstrap intervals
- Weekly forward test on Databricks, with a public dashboard

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

## Data notes

- Odds coverage per league and season: [docs/football_data_coverage.md](docs/football_data_coverage.md)
- xG per league and season: [docs/xg_coverage.md](docs/xg_coverage.md) (Understat is offline; xG comes from surviving copies)
- How good the market is (the bar to beat): [docs/market_baseline.md](docs/market_baseline.md)
- Dixon-Coles vs the closing line, by league, with calibration charts: [docs/evaluation_dc.md](docs/evaluation_dc.md)
- Does xG beat goals? Dixon-Coles on a goals-xG blend vs goals only: [docs/xg_dixon_coles.md](docs/xg_dixon_coles.md)
- XGBoost goals model, tuned time-ordered on the selection seasons (runs logged to MLflow): [docs/xgb_tuning.md](docs/xgb_tuning.md)
- Every model vs the pre-closing and closing lines, draw reliability, and where the gap comes from: [docs/model_comparison.md](docs/model_comparison.md)
- Betting backtest and the pre-registered rules ([config/betting_rule.yaml](config/betting_rule.yaml)): [docs/betting_backtest.md](docs/betting_backtest.md)
- Locked test (2024/25, 2025/26), opened once: [docs/test_results.md](docs/test_results.md)
- Season simulation (title, top 4, bottom 3) and its check on past seasons: [docs/season_simulation.md](docs/season_simulation.md)
- Match features (Elo, form, rest days including European games), all as of before kick-off: `src/soccer_model/features/build.py`. European fixtures come from a FBref copy (to 2023/24) and Wikipedia (qualifiers, and everything from 2024/25)
- Pinnacle odds stop in January 2026, so the benchmark switches to Betfair Exchange closing odds; matches without crowds (March 2020 to end of 2020/21) are dropped. Details: [docs/decisions.md](docs/decisions.md)
