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
- Pinnacle odds stop in January 2026, so the benchmark switches to Betfair Exchange closing odds; matches without crowds (March 2020 to end of 2020/21) are dropped. Details: [docs/decisions.md](docs/decisions.md)
