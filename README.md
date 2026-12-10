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
