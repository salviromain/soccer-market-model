# Can a model beat the football betting market?

**[Open the live dashboard](https://soccer-market-model.streamlit.app/)**

I built match-prediction models for Europe's big five leagues (Premier League, La Liga, Bundesliga, Serie A, Ligue 1) and tested them against the sharpest prices in betting: the Pinnacle and Betfair Exchange closing lines.

**Short answer:**
- **The final model comes within about 1% of the market's accuracy** on two seasons it never saw: 0.011 log loss behind the closing line, against a target of 0.01 to 0.02.
- **It does not beat the market.** It adds no information on top of the prices.
- **A betting rule fixed in advance loses money**, exactly as the backtest predicted.

The point of the project is how the answer was reached: everything walk-forward, and a locked test set opened once. The betting rule was committed before the test was opened, and control rules show where any profit really comes from.

![Calibration on the locked test seasons](docs/figures/test_reliability.png)

## Results at a glance

1X2 log loss (lower is better). Every forecast is made only from matches played before kick-off.

| Forecaster | Development 2015/16 to 2021/22 | Selection 2022/23 to 2023/24 | **Locked test 2024/25 to 2025/26** |
|---|---:|---:|---:|
| Dixon-Coles, goals | 0.9809 | 0.9856 | 0.9882 |
| Dixon-Coles, goals and xG | 0.9781 | 0.9821 | 0.9833 |
| XGBoost, Poisson goals | 0.9764 | 0.9772 | 0.9781 |
| **Final model (50/50 blend)** | **0.9748** | **0.9779** | **0.9791** |
| Market, pre-closing | 0.9636 | 0.9660 | 0.9694 |
| Market, closing | 0.9614 | 0.9635 | 0.9677 |

On the locked test (3,392 matches with a closing line):

- **Gap to the closing line:** +0.0114, 95% CI [+0.0066, +0.0161], inside the 0.01 to 0.02 target. The gap was 0.013 on the development seasons and 0.015 on the selection seasons, so there is no sign of overfitting.
- **Calibration:**
  - Away 1.2%, draw 2.1% and home 2.7% expected calibration error, against about 2% from luck alone.
  - The home miss is shared with the market. Home sides won 42.0% of matches in 2024/25; the model expected 44.3% and the market 44.6%.
  - The model under-forecasts draws by about one point, which is a known bias to fix next.
- **Does the model add anything to the market?**
  - Test: combine the two as p proportional to market^a × model^b, fitted on earlier seasons.
  - Result: the model gets a *negative* weight (b = −0.15 with the closing line), and the combination does not beat the market.
- **Betting, pre-registered rule:**
  - The rule ([config/betting_rule.yaml](config/betting_rule.yaml)): bet when the model's edge over the best available price is above 5%, odds up to 4.0, quarter Kelly stakes.
  - 1,266 bets on 1X2 returned −11.5% [−18.6%, −4.7%] and got worse prices than the close: closing-line value −2.0% [−2.5%, −1.5%].
  - $100 bet this way on 1X2 and Over/Under would have finished at about $3.
- **Where the paper profit really is:**
  - A control rule with no model at all bets whenever one bookmaker's price beats the market's own fair price. It beats the close (+2.8% CLV) at the best price across all bookmakers.
  - At a single real bookmaker (Bet365) it finds 26 bets in two seasons.
  - So the profit is price dispersion between bookmakers, not forecasting skill.

Full results: [docs/test_results.md](docs/test_results.md).

## Season simulation

The xG Dixon-Coles also drives a Monte Carlo of the rest of each season: title, top-4 and bottom-3 chances from 20,000 simulated seasons.

Checked by stopping every past season at a quarter, half and three quarters of the way through:
- It beats a no-model baseline by about a fifth in log loss.
- Its chances are calibrated.
- Halfway through a season, it misses final points by about 6, against 9 for the baseline.

![Title chances, 2026/27](docs/figures/season_sim_title.png)

Details and full tables: [docs/season_simulation.md](docs/season_simulation.md).

## Dashboard

The **Weekly forward test** page shows the recorded match forecasts, final
scores and cumulative model-versus-market metrics. It refreshes from the files
GitHub Actions publishes each week under `reports/forward/`.

A small Streamlit app with the 2026/27 title, top-4 and bottom-3 chances, the model against the market on the locked test, and the betting result, all with interactive charts. It reads only the summaries in `app/exports/`.

```bash
uv run python -m soccer_model.dashboard.export          # refresh the summaries
uv run --group app streamlit run app/streamlit_app.py   # open it locally
```

The dashboard displays country flags from [FlagCDN](https://flagcdn.com/) and club badges from [ESPN](https://www.espn.com/soccer/) alongside team names.

## How I tried not to fool myself

- **Walk-forward only.** Dixon-Coles refits every week and XGBoost every 28 days, each on matches before the forecast date. Leakage tests edit future results and check that earlier forecasts do not change.
- **Three season blocks.**
  - Development seasons choose the model design.
  - Selection seasons choose between finished models.
  - The test seasons stayed locked until every choice was made, and were opened once. The code refuses to forecast them again.
- **Pre-registration.** The betting rule and its pass mark were committed before the test was opened. A test fails if the rule file changes.
- **The right benchmark.**
  - The bar is the de-vigged closing line of a sharp bookmaker (Pinnacle until its odds stop in January 2026, then Betfair Exchange), not "accuracy".
  - Bets are scored by closing-line value, which needs far fewer bets than profit to separate skill from luck.
  - Intervals come from paired bootstrap resampling.
- **Controls.** Every bet uses the best price across bookmakers, which is optimistic, so a no-model control and a single-bookmaker version run alongside the model.
- **Every decision is written down with its evidence** in [docs/decisions.md](docs/decisions.md), including the ones that did not work.

## What is in the models

- **Dixon-Coles:**
  - Attack and defence ratings per team, time-weighted with a half-life of 450 days.
  - A low-score correction.
  - Promoted teams start from a prior learned from earlier promoted sides.
  - Scoring rates fitted to a 50/50 mix of goals and xG (chosen on the development seasons: 0.9778 vs 0.9806 for goals alone).
- **XGBoost:**
  - Poisson goals per team, one model pooled across leagues, tuned over 60 time-ordered random searches (logged to MLflow).
  - Features, all as of before kick-off: Elo, short and long xG/shot form, rest days including European fixtures, promoted flags, and league-table stakes (distance to the title, top 4, top 6 and safety).
- **Score grids.** Both models output a full scoreline grid, so 1X2 and Over/Under 2.5 are priced from the same grid.

Findings along the way:
- European midweek games show no measurable fatigue effect.
- Matches where one side has nothing to play for, and matches where the price moves late (team news), are where the model trails the market most.

## Data

- [Football-Data.co.uk](https://www.football-data.co.uk/):
  - Results, shots and odds for 2014/15 to 2025/26: 19,292 usable matches.
  - Raw files are kept as dated snapshots and never overwritten.
- xG from Understat, which is now offline:
  - Copies saved by the worldfootballR project (2014/15 to 2024/25).
  - Internet Archive captures (2025/26).
  - Missing xG falls back to an estimate from shots and shots on target.
- European fixtures (for rest days) from an FBref copy and Wikipedia.
- Dropped: matches without crowds (March 2020 to the end of 2020/21) and three abandoned or awarded matches.

Coverage notes:
- [Odds](docs/football_data_coverage.md)
- [xG](docs/xg_coverage.md)
- [How good the market is](docs/market_baseline.md)

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). Python 3.12.

```bash
uv sync
uv run pytest                                         # 127 tests, incl. leakage checks

uv run python -m soccer_model.ingest.football_data    # download raw snapshots
uv run python -m soccer_model.ingest.understat        # xG from surviving copies
uv run python -m soccer_model.ingest.european         # European fixtures
uv run python -m soccer_model.ingest.matches          # one match table
uv run python -m soccer_model.evaluation.market_baseline
uv run python -m soccer_model.features.build
uv run python -m soccer_model.models.walk_forward     # Dixon-Coles, development seasons
uv run python -m soccer_model.models.xg_compare       # goals vs xG, selection seasons
uv run python -m soccer_model.models.xgb_tune         # XGBoost search (slow)
uv run python -m soccer_model.evaluation.compare      # all models vs the market
uv run python -m soccer_model.evaluation.betting      # backtest of the registered rules
uv run python -m soccer_model.evaluation.test_set     # the locked test
uv run python -m soccer_model.simulation.validate     # season simulator on past seasons
uv run python -m soccer_model.simulation.live         # current season
```

## Reports

| Step | Report |
|---|---|
| Dixon-Coles vs the closing line, by league | [evaluation_dc.md](docs/evaluation_dc.md) |
| Does xG beat goals? | [xg_dixon_coles.md](docs/xg_dixon_coles.md) |
| XGBoost tuning | [xgb_tuning.md](docs/xgb_tuning.md) |
| Every model vs the market; where the gap comes from | [model_comparison.md](docs/model_comparison.md) |
| Betting backtest and the pre-registered rules | [betting_backtest.md](docs/betting_backtest.md) |
| Locked test | [test_results.md](docs/test_results.md) |
| Season simulation | [season_simulation.md](docs/season_simulation.md) |
| Decision log | [decisions.md](docs/decisions.md) |

## Layout

```
src/soccer_model/
  ingest/       downloads, snapshots, team names, the match table
  features/     as-of features (Elo, form, rest, stakes)
  models/       Dixon-Coles, walk-forward, XGBoost
  evaluation/   scoring, de-vig, calibration, betting, the locked test
  simulation/   season Monte Carlo
config/         pre-registered betting rules
docs/           reports, figures, decision log
tests/          unit and leakage tests
```

## Weekly forward test

The 2026/27 forward test uses the 50/50 goals-and-xG Dixon–Coles model. The
[GitHub Actions workflow](.github/workflows/forward.yml) runs on Fridays at
16:17 UTC and can also run on demand. It forecasts Big Five fixtures listed
for the next seven days and keeps the first forecast for each fixture.

Once results and exchange closing odds arrive, the workflow compares the
recorded forecasts with power de-vigged closing probabilities on the same
matches. It reports log loss, Brier score and ranked probability score
separately for 1X2 and Over/Under 2.5. Forecasts and cumulative scores are
published under `reports/forward/`. The forward test tracks forecast quality
with paper predictions.

### Calibration finding and proposed fix

The historical blend forecast draws at 24.2% on average on the locked test,
while 25.0% of matches ended in a draw. That gap prompted a simple experiment:
multiply the draw probability by a fitted factor, then rescale all three 1X2
probabilities so they sum to 100%. I also proposed testing a separate home-win
adjustment.

The weekly forecast uses xG Dixon–Coles, so I measured its calibration separately.
On the 2022/23–2023/24 walk-forward forecasts, it predicted 24.12% draws versus
25.32% observed, and 44.57% home wins versus 44.44% observed. The fitted
multipliers were 1.07 for draws and 0.99 for home wins, tested as separate variants.
The dashboard tracks each against the baseline on the same new fixtures.

If fresh results support the correction, apply it to the corresponding
scoreline cells and rescale the full grid. This also changes Over/Under 2.5,
so that market needs its own check before adoption.
[Calibration experiment details](docs/decisions.md#2026-12-30-prospective-draw-and-home-win-calibration)

The optional [market replay pilot](docs/market_replay.md) audits timestamped quotes
and simulated fills separately from the Friday forecast.

## Limitations

- **Bet prices are optimistic.** The best price across bookmakers assumes accounts everywhere and no limits. Football-Data also records pre-closing prices only once per round.
- **No team news.** The model never sees lineups or injuries, which is the main reason it trails the closing line.
- **Draws are under-forecast** by about one point.


## License

MIT
