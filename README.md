# Can a model beat the football betting market?

**[Open the live dashboard](https://soccer-market-model.streamlit.app/)**

I built match-prediction models for the Premier League, La Liga, Bundesliga, Serie A and Ligue 1 and tested them against Pinnacle and Betfair Exchange closing prices. On two locked seasons, the final model came within about 1% of the market in log loss. **The market still forecast better**, and the betting rule I registered before opening the test lost money in simulation.

## Results at a glance

1X2 log loss measures the quality of home-win, draw and away-win probabilities. Lower is better.

| Forecaster | Development 2015/16 to 2021/22 | Selection 2022/23 to 2023/24 | **Locked test 2024/25 to 2025/26** |
|---|---:|---:|---:|
| Dixon-Coles, goals | 0.9809 | 0.9856 | 0.9882 |
| Dixon-Coles, goals and xG | 0.9781 | 0.9821 | 0.9833 |
| XGBoost, Poisson goals | 0.9764 | 0.9772 | 0.9781 |
| **Final model (50/50 blend)** | **0.9748** | **0.9779** | **0.9791** |
| Market, pre-closing | 0.9636 | 0.9660 | 0.9694 |
| Market, closing | 0.9614 | 0.9635 | 0.9677 |

- **Forecast gap.** Across 3,392 matches with a closing line, the blend trailed by **0.0114 log loss** (95% CI 0.0066–0.0161), within the planned 0.01–0.02 range. The gap was 0.0134 on development and 0.0145 on selection.
- **Calibration.** Expected calibration error ranged from 1.2% for away wins to 2.7% for home wins. In 2024/25, home teams won 42.0% of matches, against 44.3% predicted by the model and 44.6% by the market. Across the locked test, the blend forecast draws at 24.2% versus 25.0% observed.
- **Market combination.** I fitted a combination of market and model probabilities on earlier seasons. The model received a negative weight (−0.15 against the closing line), and the combination failed to improve the market forecast on the locked test.
- **Betting simulation.** The [pre-registered rule](config/betting_rule.yaml) returned **−11.5%** on 1,266 simulated 1X2 bets and averaged **−2.0% closing-line value**. A price-only control beat the close by 2.8% at the best price across bookmakers and found only 26 bets at Bet365 over two seasons. [Full test results](docs/test_results.md) · [Backtest](docs/betting_backtest.md)

![Calibration on the locked test seasons](docs/figures/test_reliability.png)

## How I tried not to fool myself

- **Walk-forward training.** Dixon-Coles refit weekly and XGBoost every 28 days, using only matches already played. Leakage tests checked whether changing future results altered earlier forecasts.
- **Separate season blocks.** Development seasons informed the model design, selection seasons compared finished models, and the locked test opened once after the model and betting rule were fixed. The evaluation code guards against reopening the test, and a separate test checks that the registered rule has not changed.
- **Market comparison.** I removed the margin from Pinnacle closing odds, switching to Betfair Exchange when Pinnacle coverage ended in January 2026. I estimated uncertainty with paired bootstrap intervals and compared the betting rule with price-only and single-bookmaker controls. [Market benchmark](docs/market_baseline.md) · [Decision log](docs/decisions.md)

## Models and data

- **Dixon-Coles** estimated team attack and defence, weighted matches with a 450-day half-life and corrected for low scores. Promoted teams started with ratings learned from earlier promoted sides. The version used in the blend fitted scoring rates to a 50/50 mix of goals and expected goals (xG). [Dixon-Coles evaluation](docs/evaluation_dc.md) · [Goals vs xG](docs/xg_dixon_coles.md)
- **XGBoost** predicted Poisson scoring rates from pre-match features such as Elo, recent xG and shot form, rest days and league-table stakes. I tuned one model across leagues with 60 time-ordered trials logged in MLflow. Both models generated scoreline distributions for 1X2 and Over/Under 2.5. [Model comparison](docs/model_comparison.md) · [XGBoost tuning](docs/xgb_tuning.md)
- **Data** covered 19,292 usable matches from 2014/15 to 2025/26. Results, shots and odds came from dated [Football-Data.co.uk](https://www.football-data.co.uk/) snapshots. Understat xG came from worldfootballR copies through 2024/25 and Internet Archive captures for 2025/26, with a shots-based estimate where xG was missing. European fixtures from an FBref copy and Wikipedia supplied rest-day inputs. Matches without crowds from March 2020 to the end of 2020/21 and three abandoned or awarded matches were excluded. [Odds coverage](docs/football_data_coverage.md) · [xG coverage](docs/xg_coverage.md)

## Season simulation

The xG Dixon-Coles model ran 20,000 simulations of the rest of each season to estimate title, top-four and bottom-three chances. In historical checks at the quarter, halfway and three-quarter marks, it beat a no-model baseline by about a fifth in log loss. At halfway, its final points estimates missed by about six points on average versus nine for the baseline. [Season simulation results](docs/season_simulation.md)

![Title chances, 2026/27](docs/figures/season_sim_title.png)

## Weekly forward test

The 2026/27 forward test uses the goals-and-xG Dixon-Coles model. The [GitHub Actions workflow](.github/workflows/forward.yml) runs Fridays at 16:17 UTC, forecasts the next seven days, and keeps the first forecast for each fixture. Once results and exchange closing odds arrive, it compares model and market probabilities on the same matches. It reports log loss, Brier score and ranked probability score for 1X2 and Over/Under 2.5. The dashboard reads fixture forecasts and cumulative scores from [`reports/forward/`](reports/forward/).

On the 2022/23–2023/24 walk-forward forecasts, the weekly model predicted 24.12% draws versus 25.32% observed and 44.57% home wins versus 44.44% observed. The dashboard tracks a draw adjustment (1.07) and a separate home-win adjustment (0.99) alongside the original model on new fixtures. Any change to the scoreline grid also needs a separate Over/Under 2.5 check. [Calibration experiment](docs/decisions.md#2026-12-30-prospective-draw-and-home-win-calibration) · [Market replay pilot](docs/market_replay.md)

## Run locally

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). The Streamlit dashboard shows season odds, the locked test and the betting simulation from saved summaries in `app/exports/`. It uses country flags from [FlagCDN](https://flagcdn.com/) and club badges from [ESPN](https://www.espn.com/soccer/).

```bash
uv sync
uv run pytest
uv run --group app streamlit run app/streamlit_app.py
```

The commands below rebuild the match table, create features from information available before kickoff, and run the historical model comparisons. The XGBoost tuning step runs the full search. The last three commands validate the season simulator, simulate the current season and refresh the dashboard exports. The locked test ran once after the model and rules were fixed. [Locked test report](docs/test_results.md)

```bash
uv run python -m soccer_model.ingest.football_data
uv run python -m soccer_model.ingest.understat
uv run python -m soccer_model.ingest.european
uv run python -m soccer_model.ingest.matches
uv run python -m soccer_model.evaluation.market_baseline
uv run python -m soccer_model.features.build
uv run python -m soccer_model.models.walk_forward
uv run python -m soccer_model.models.xg_compare
uv run python -m soccer_model.models.xgb_tune
uv run python -m soccer_model.evaluation.compare
uv run python -m soccer_model.evaluation.betting
uv run python -m soccer_model.simulation.validate
uv run python -m soccer_model.simulation.live
uv run python -m soccer_model.dashboard.export
```

## Repository layout

| Path | Contents |
|---|---|
| [`src/soccer_model/`](src/soccer_model/) | Data ingestion, pre-match features, training, evaluation and season simulation |
| [`config/`](config/) | Pre-registered betting rules |
| [`docs/`](docs/) | Reports, figures and decisions |
| [`tests/`](tests/) | Unit tests and leakage checks |

## Limitations

- The model used no lineup or injury information. It trailed the market most when odds moved late or one team had little at stake.
- The backtest assumed access to the best price across bookmakers, without account limits. Football-Data recorded pre-closing prices only once per round.

## License

MIT
