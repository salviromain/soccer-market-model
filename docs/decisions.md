# Data and evaluation decisions

Calls made during the build, with the evidence behind them. Coverage numbers: [football_data_coverage.md](football_data_coverage.md).

## 2026-12-10: Pinnacle odds stop in January 2026

**Finding.** Football-Data's Pinnacle odds (1X2 and O/U 2.5) run from 2014/15 (O/U from 2019/20) until 14 January 2026, then stop. The 2026/27 files have no Pinnacle columns. Betfair Exchange odds are available from 2024/25.

| 2025/26 matches | Pinnacle | Betfair Exchange | Dates |
|---|---|---|---|
| 898 | yes | yes | 2025-08-15 to 2026-01-14 |
| 743 | no | yes | 2025-12-15 to 2026-05-24 |
| 111 | no | no | 2026-04-20 to 2026-05-09 |

**Decisions.**

1. **Benchmark (the market we grade against):** de-vigged Pinnacle closing odds up to January 2026, de-vigged Betfair Exchange closing odds after that, and for the 2026/27 forward test. On the overlap (2024/25 to January 2026, 2,649 matches with both) the two agree closely: their de-vigged probabilities differ by 0.56 percentage points per outcome on average, and Betfair's closing line scores marginally better (1X2 log loss 0.9603 vs 0.9608). See [market_baseline.md](market_baseline.md).
2. **Bet price (the odds a backtest bet is placed at):** the best pre-closing price across bookmakers (`BbMx*` columns to 2018/19, `Max*` from 2019/20). This is optimistic: it assumes access to every bookmaker and no account limits. The write-up must say so.
3. **Matches with no benchmark** (the 111 above): still predicted, left out of market comparisons and the betting backtest.
4. **Over/Under 2.5:** evaluated against the market from 2019/20 only, since Pinnacle O/U odds start there. The goals models still train on every season.

## 2026-12-10: Matches without crowds are dropped

**Decision.** Drop matches played behind closed doors, because home advantage largely disappeared and would distort the home-advantage estimate. Rule, applied to all five leagues: drop every match from 2020-03-01 to the end of 2020/21.

| League | 2019/20 from March 2020 | 2020/21 | Dropped | Of total |
|---|---:|---:|---:|---:|
| Premier League | 104 | 380 | 484 | 4,560 |
| La Liga | 126 | 380 | 506 | 4,560 |
| Bundesliga | 94 | 306 | 400 | 3,672 |
| Serie A | 132 | 380 | 512 | 4,560 |
| Ligue 1 | 12 | 380 | 392 | 4,237 |
| **Total** | | | **2,294** | **21,589** |

**Known simplifications.** One cutoff for all leagues, so a few early-March 2020 matches with crowds are dropped. Partial-capacity periods (some of 2020/21 had small crowds; some leagues had restrictions again in winter 2021/22) are not modelled. Ligue 1 2019/20 was stopped after 279 matches, so it simply has fewer matches.

## 2026-12-14: xG without Understat

**Finding.** Understat has been offline since about early November 2026 ("We will come back soon", no date given). Its data survives in two copies, and Football-Data added its own xG from 2026/27. Coverage per league-season: [xg_coverage.md](xg_coverage.md).

| Seasons | Source | Coverage |
|---|---|---|
| 2014/15 to 2024/25 | [worldfootballR_data](https://github.com/JaseZiv/worldfootballR_data/releases/tag/understat_shots) copy of Understat's shots | All leagues; 14 matches missing |
| 2025/26 | Internet Archive captures of Understat's league data | EPL, La Liga, Serie A complete; Bundesliga 188 of 306; Ligue 1 only the first 36 matches |
| 2026/27 onward | Football-Data `HxG` / `AxG` | Every match, but a different xG model |

**Decision.** Keep xG and handle the gaps.

1. Match xG = sum of shot xG; npxG leaves out penalties. Understat's published totals (the 2025/26 archive) run about 0.02 xG lower per team-match, because they appear to discount follow-up shots. Each league-season uses one source only, recorded in `xg_source`.
2. A match with zero total xG is treated as missing (its shots are absent from the copy, e.g. Man City 0-2 Liverpool, February 2025).
3. Where xG is missing, models fall back on goals and shots (Football-Data has shots for every match).
4. Football-Data's xG is rescaled to Understat's before use. On 40 early-2026/27 EPL matches present in both, it correlates at 0.95 but averages about 10% lower (1.48 vs 1.64 per team-match). The rescaling is fitted on the 2026/27 matches the Archive holds for EPL, La Liga and Bundesliga (141 matches).

## 2026-12-14: Results decided off the pitch are dropped

**Decision.** Matches whose official result was decided off the pitch are excluded (`exclude_reason = "awarded"`). They were found where Football-Data's official score and Understat's on-pitch score disagree, or where Football-Data has no match statistics.

| Match | Date | Official | On the pitch | Why |
|---|---|---|---|---|
| Bastia v Lyon (Ligue 1) | 2017-04-16 | 0-3 | Abandoned at 0-0 | Fans attacked Lyon players |
| Sassuolo v Pescara (Serie A) | 2016-08-28 | 0-3 | 2-1 | Sassuolo fielded an ineligible player |
| Union Berlin v Bochum (Bundesliga) | 2024-12-14 | 0-2 | 1-1 | A lighter thrown from the crowd hit Bochum's goalkeeper |

Matches that were suspended and finished on a later day keep their result, because it was decided on the pitch (e.g. Udinese 1-2 Roma, April 2024, finished 11 days after Evan Ndicka collapsed).

**Match table** (`data/processed/matches.parquet`, built by `ingest/matches.py`): 21,589 matches, 21,192 with Understat xG, 2,294 excluded for no crowd and 3 for awarded results. Team names are mapped through the reviewed `src/soccer_model/ingest/team_names.csv` (168 rows; Parma has two Understat names, before and after its 2015 refounding).

## 2026-12-14: Power de-vig confirmed

On 18,421 Pinnacle closing 1X2 lines, the three methods score almost the same overall (log loss 0.9629 to 0.9631), but differ on longshots. For outcomes priced at 10% or less, plain normalisation overstates the chance by 1.12 points (7.10% predicted, 5.98% happened); power by 0.47 points; Shin by 0.58. Power stays the default, as planned. Details: [market_baseline.md](market_baseline.md).

## 2026-12-14: Dixon-Coles validated against penaltyblog

Our Dixon-Coles fit (`models/dixon_coles.py`, maximum likelihood with an analytic gradient) matches penaltyblog 1.13.2 on the same data: home advantage and rho to 4 decimals, log-likelihood equal (EPL 2014/15: -1049.031), and 1X2 probabilities within 0.06 percentage points. penaltyblog's default fit (its analytic gradient) stops slightly short of the optimum (log-likelihood -1049.046; probabilities off by up to 2 points on Bundesliga 2019/20); with its numerical gradient it converges to our solution. Fitted per league-season, the parameters are sensible: median home advantage 1.28x goals, falling from about 1.35x (2014/15) to 1.10x (2024/25); rho negative in 46 of 55 league-seasons. See [dixon_coles_season_fits.md](dixon_coles_season_fits.md).

## 2026-12-14: Promoted teams start as a typical promoted team

**Evidence.** Over 150 promoted team-seasons, promoted sides averaged 1.00 points per game and a goal difference of -0.60 per match in their first season. The teams they replaced had averaged 0.76 points and -0.92 in their last season (too pessimistic as a starting point); an average team gets 1.37 points (too optimistic). Clubs returning to the top flight did no better or worse than newcomers (both 1.00 points per game). 38% of promoted teams went straight back down; 15% finished in the top half.

**Decision.** Each promoted team starts at the average first season of past promoted teams (all five leagues pooled, earlier seasons only, so no look-ahead), measured against this season's established teams: about 28% fewer goals scored and 19% more conceded (2021/22 values). The prior is worth about 6 matches, so a team's own results take over within weeks. A returning club's earlier top-flight spell is kept under a separate name: it still rates old opponents but not the club. In 2015/16 no past promoted team exists in our data, so that season starts from the teams relegated in 2014/15. "Promoted" is judged against the last season we use: clubs that came up during 2020/21 (dropped, no crowds) start 2021/22 as promoted.

## 2026-12-14: Dixon-Coles half-life of 450 days

Walk-forward on the development seasons (2015/16 to 2021/22, 10,385 matches; refit weekly, past matches only), 1X2 log loss by half-life of the time decay:

| Half-life (days) | 90 | 180 | 270 | 365 | 450 | 550 | 730 | 1460 |
|---|---|---|---|---|---|---|---|---|
| Log loss | 0.9989 | 0.9853 | 0.9817 | 0.9807 | **0.9806** | 0.9808 | 0.9813 | 0.9827 |

450 days is best, with a flat optimum from about one year to 18 months. On the same matches the market close scores 0.9613, so Dixon-Coles trails it by 0.0195 (the plan's target is within 0.01 to 0.02).

Fitting safeguards (no measurable effect on normal fits): a light pull of every rating towards average worth half a match per team, so fits stay stable when old matches carry almost no weight; scoring rates capped far outside football; and the low-score correction kept positive with a smooth penalty rather than a hard clip.

## 2026-12-14: Week 1 gate, Dixon-Coles vs the closing line

**Result.** On 10,383 development-season matches, Dixon-Coles trails the de-vigged close by **+0.0194 log loss (95% CI +0.0158 to +0.0230)**. The market is better in every league, and every league's interval excludes zero. The gap is smallest in the EPL (+0.0146) and largest in Serie A (+0.0259). The point estimate sits inside the plan's target band (0.01 to 0.02), but the interval reaches 0.023. On Over/Under 2.5 (2019/20 and 2021/22, 3,079 matches) the gap is +0.0130 (CI +0.0078 to +0.0178), and the model ties the market in the EPL (-0.0019, CI -0.0125 to +0.0088). Full report: [evaluation_dc.md](evaluation_dc.md).

**Calibration.** Home and away forecasts are as well calibrated as luck allows (ECE about 1.1%, against a luck level of about 1.1%). The weak spot is low-scoring games, where the model is too sure:
- **Draws:** when the model calls a draw most likely (32.6% on average), it happens 28.6% of the time.
- **Over 2.5:** when the model gives over 2.5 its lowest chance (32.4%), it happens 40.3% of the time.

This is what xG (Day 10) and XGBoost (Day 11) should improve.

**Method choices.**
- Intervals come from a paired bootstrap of matches (2,000 resamples).
- Calibration uses 10 equal-count bins, because draw forecasts sit in a narrow 15% to 35% band.
- ECE is shown next to the "luck level" a perfectly calibrated forecaster would show on the same matches.

## 2026-12-14: Match features (Day 9)

One row per team per match, using only what was known before kick-off (`features/build.py`, output `data/processed/features.parquet`). A leakage test changes every result and stat from a cutoff date on, and adds fake European games after it. Every feature up to the cutoff stays identical.

**Rest days include European games.** Only league fixtures are in Football-Data, so a team that played on Wednesday in Europe would look fully rested on Saturday. Before 2025 this happens before 8.9% of team-matches. On 2015/16 to 2021/22 there was no measurable fatigue effect: after a European game on 3 days' rest, teams did +0.07 goal difference better than Dixon-Coles expected (±0.11, 962 cases). European games are added anyway, so the models can find an effect if one exists. Sources:
- 2014/15 to 2023/24: the FBref results copy (worldfootballR_data). It stops in February 2025 and has no qualifying rounds.
- Qualifying rounds in every season, and everything from 2024/25: Wikipedia's competition pages (qualifying, league phase, knockout phase, final), refreshed in the forward test. Some seasons keep qualifying matches on linked sub-pages, which are followed. Team names map to Football-Data's through the reviewed `src/soccer_model/ingest/european_team_names.csv`.
- Check: from September to December 2024, when both sources were live, they agree on all 216 big-5 European matches. Neither has a match the other lacks.
- Result: 4,422 European team-matches of big-5 clubs since July 2014. A European game comes before 8% to 10% of team-matches up to 2023/24, and 12% to 13% from 2024/25 (the new format has more matches).
- Domestic cups (FA Cup, Copa del Rey...) are not included.

**Form over 5 and 20 matches.** Exponentially weighted averages of goals, xG, npxG, shots and shots on target, for and against. A 20-match half-life predicted next-match goal difference best (R² 0.235; 3 matches 0.195, 80 matches 0.228). Adding 5 matches barely helped (0.2351 vs 0.2349), but both go in and XGBoost decides. A team's history runs across seasons while it stays up.

**Promoted teams start from a typical promoted team,** as in Dixon-Coles: last season's league averages times the ratio past promoted teams achieved in their first season (earlier seasons only), worth 6 matches. Their Elo starts at the average end-of-first-season rating of past promoted teams (about 100 points below average).

**Elo:** per league, goal-difference weighted (World Football Elo margin rule), centred on 1500 every summer. Tuned on the development seasons by the squared error of the expected result: K = 12, home advantage 60 points, 90% of a rating kept over the summer (flat optimum: K 12 to 15, home 60 to 65).

**Missing xG** (802 of 38,584 team-matches, almost all Bundesliga and Ligue 1 2025/26): estimated from shots and shots on target, xG = -0.04 + 0.049 x shots + 0.168 x on target. The formula is fitted on 2014/15 only, so it uses nothing from later seasons. It is rough (correlation 0.73 with real xG per match, mean error 0.48), so each form average also carries the share of estimated matches in it.

**Rescaling Football-Data's xG is postponed** until 2026/27 enters the match table (forward test). No season in the history needs it.

## 2026-12-14: xG Dixon-Coles, a 50/50 blend of goals and xG (Day 10)

**Method.** The scoring rates are fitted to (1 - w) x goals + w x xG. The low-score correction (0-0, 1-0, 0-1, 1-1) still uses the real score, because it describes real scorelines. Missing xG is estimated from shots and shots on target, as in the features. Everything else matches the goals-only model (half-life 450 days, promoted-team prior, weekly refits on past matches only). The leakage test now also runs with the blend and with future xG edited.

**Choosing w (development seasons, 10,385 matches, 1X2 log loss).**

| w (share of xG) | 0 (goals only) | 0.25 | **0.5** | 0.75 | 1 (xG only) |
|---|---|---|---|---|---|
| Log loss | 0.9806 | 0.9785 | **0.9778** | 0.9783 | 0.9802 |

Pure xG is barely better than goals; the mix beats both. xG removes finishing luck, but goals still carry real information xG misses (finishers and goalkeepers who beat their xG). Small checks:
- Full xG beats non-penalty xG (0.9778 vs 0.9781 at w = 0.5).
- With xG, a one-year half-life is marginally better than 450 days (0.97750 vs 0.97777). That difference is noise-sized, so 450 days stays. This way the comparison changes only one thing: xG.

**Test (selection seasons 2022/23 and 2023/24, 3,578 matches, never used for any choice).** The blend scores 0.9821 against 0.9856 for goals-only: **-0.0036 (95% CI -0.0058 to -0.0013)**. xG helps in 4 of 5 leagues (most in La Liga, -0.0078); Serie A is flat (+0.0005). Against the closing line, the gap shrinks from +0.0222 to +0.0186. Full tables: [xg_dixon_coles.md](xg_dixon_coles.md).

**Decision.** The xG blend (w = 0.5) becomes the Dixon-Coles model to beat for XGBoost. Its predictions are in `data/processed/predictions_dcxg.parquet` (development and selection seasons).

## 2026-12-14: XGBoost goals model (Day 11)

**Method.** One XGBoost model (Poisson objective) predicts each team's goals from the Day 9 features. Home and away rates feed a scoreline grid with the Dixon-Coles low-score correction; rho is estimated from the model's own earlier out-of-sample predictions only. Walk-forward: refitted every 28 days on all matches before the window (features are as of kick-off, so a month-old model still sees each team's latest form). A leakage test changes every future goal and checks earlier predictions stay identical.

**Tuning (decided: 60 random candidates, 1X2 log loss, pooled vs per league both tried).** Each candidate is a full time-ordered walk-forward over the selection seasons (2022/23 and 2023/24, 3,578 matches); 2021/22 is predicted first only to estimate rho. All runs are logged to MLflow.
- The search is flat at the top: best 0.9765, 5th best 0.9769, median 0.9790, the default settings 0.9776.
- Chosen: depth 4, learning rate 0.02, 800 trees, min child weight 1, subsample 0.8, column sample 0.8, L2 5, no time decay (`src/soccer_model/models/xgb_config.json`). No time decay won in all of the top 10.
- One pooled model beats one model per league clearly (0.9765 vs 0.9824): five times the data matters more than league-specific fits.

**How it compares (1X2 log loss, paired bootstrap 95% CI).**

| Seasons | XGBoost | xG Dixon-Coles | Gap | Market | XGBoost minus market |
|---|---:|---:|---|---:|---|
| Development (not used to tune XGBoost), 10,383 | 0.9772 | 0.9778 | -0.0007 [-0.0031, +0.0020] | 0.9613 | +0.0159 [+0.0128, +0.0190] |
| Selection (used to tune XGBoost), 3,578 | 0.9765 | 0.9821 | -0.0055 [-0.0091, -0.0020] | 0.9634 | +0.0131 [+0.0086, +0.0173] |

On the seasons XGBoost never saw while tuning, it ties the xG Dixon-Coles. The selection-season win is flattered by tuning on those seasons. The locked test (Day 14) decides.

**What it uses.** Elo win expectancy carries 40% of the total gain, then recent xG and npxG (about 6% each) and shots on target. Rest days, European games and the promoted flag get well under 1% each, consistent with the Day 9 finding of no measurable fatigue effect. Details: [xgb_tuning.md](xgb_tuning.md).

## 2026-12-14: Final model = 50/50 blend with stakes features; where the gap comes from (Day 12)

**Diagnosis first.** Splitting the XGBoost-minus-closing-line gap by situation (development and selection seasons) showed:
- **May is the worst month** (+0.035, against +0.011 to +0.016 in every other month).
- **Matches where one team has nothing left to play for** have a gap of +0.036, against +0.015 elsewhere.
- **Late team news hurts most:** when the price moved more than 6 points between pre-closing and closing, the gap is +0.026.

**Decided before the test seasons open:** add stakes features and use a 50/50 blend.
- **Stakes features:** from an as-of league table, the signed points distance to four cuts (title, top 4, top 6, safety), games left, and how many cuts are still within reach. Every league result counts, including no-crowd matches. XGBoost was retrained with the same settings, without re-tuning. Effect on 1X2 log loss:
  - development: -0.0010 [-0.0019, -0.0003];
  - selection: +0.0006 [-0.0003, +0.0016].

  A small real gain on development, neutral on selection (where the old settings were tuned, which flatters them). The effect in nothing-at-stake matches is real, but they are only 3% of the data, and XGBoost recovers little of it: the gap there falls from +0.033 to +0.030 on development.
- **Blend:** 0.5 x XGBoost + 0.5 x xG Dixon-Coles, weight chosen on development (0.25: 0.9757, 0.5: 0.9746, 0.75: 0.9747). It beats XGBoost alone on development (-0.0015 [-0.0029, -0.0002]) and ties it on selection (+0.0008 [-0.0010, +0.0026]). This is the model the locked test and the betting backtest use (`data/processed/predictions_blend.parquet`).

**Comparison (1X2 log loss; full tables, O/U and draw reliability in [model_comparison.md](model_comparison.md)).**

| Forecaster | Development (10,370) | Selection (3,578) |
|---|---:|---:|
| Dixon-Coles, goals | 0.9809 | 0.9856 |
| Dixon-Coles, xG blend | 0.9781 | 0.9821 |
| XGBoost | 0.9764 | 0.9772 |
| **Blend (final)** | **0.9748** | **0.9779** |
| Market, pre-closing | 0.9636 | 0.9660 |
| Market, closing | 0.9614 | 0.9635 |

- **Market gap:** the blend trails the close by 0.013 to 0.015, inside the plan's 0.01 to 0.02 band. It trails the pre-closing line by 0.011 to 0.012, so it does not reach the plan's "matching the pre-closing line" bar.
- **Calibration:** the blend has the best draw calibration on development (draw ECE 0.75%; the luck level is about 1%).

**The model knows nothing the market does not.** Combining the two as p proportional to market^a x model^b (fitted on development, scored on selection) gives the model a *negative* weight (b about -0.13), and the combination does not beat the market: -0.0004 [-0.0009, +0.0001] for the pre-closing line, -0.0003 [-0.0008, +0.0003] for the close. Expect betting on every disagreement to lose to the margin; Day 13 tests it properly.

**Improvements for later (not before the test):**
- **Team news.** The gap more than doubles when the price moves late, which is the market learning lineups and injuries. Confirmed lineups for the forward test would be the biggest single lever.
- **Motivation.** The stakes effect is real but thin in the data; a dedicated model for end-of-season matches could do better than one tree model.
- **Market-anchored betting.** Since the model adds nothing on top of the price, a betting model should start from the pre-closing price and learn only adjustments (team news, motivation), instead of comparing two independent forecasts.

## 2026-12-14: Pre-registered betting rules (Day 13)

**Locked in before the test seasons open:** [config/betting_rule.yaml](../config/betting_rule.yaml). Day 14 runs these rules once on 2024/25 and 2025/26, unchanged, and reports every number. A test (`test_pre_registered_rules_are_unchanged`) fails if the file drifts.

| Rule | Role | Bets on | Price | Edge | Odds |
|---|---|---|---|---:|---|
| model | primary | final blend | best across bookmakers | > 5% | 1.01 to 4.0 |
| shopping | control | market's own fair pre-closing price, no model | best across bookmakers | > 2% | 1.01 to 10 |
| shopping_bet365 | control | same | Bet365 only | > 2% | 1.01 to 10 |

All rules: 1X2 and Over/Under 2.5, scored separately; quarter Kelly capped at 2% of the bankroll per bet; at most one outcome per match and market. **Pass mark for the model:** mean closing-line value (CLV) with the lower end of its 95% interval above 0, in each market.

**Evidence (development 2015/16 to 2021/22 / selection 2022/23 to 2023/24; full tables in [betting_backtest.md](betting_backtest.md)):**
- **The model loses.** At the chosen rule, 1X2 ROI is -5.0% [-8.7%, -1.3%] / -4.3% [-10.4%, +1.7%]. CLV is +0.4% [+0.2%, +0.6%] on development, but -1.0% [-1.4%, -0.6%] on selection. Over/Under ROI is -1.8% / -5.3%, with negative CLV in both. Every edge threshold (2%, 5%, 10%) loses.
- **Why a 5% edge and an odds cap of 4.0.** The thresholds hardly differ. Long shots lose most: with the 5% edge on selection, ROI is -9.3% uncapped against -4.3% capped. The capped versions were the only ones that beat the close on development. Big disagreements on outsiders are mostly the model missing what the market knows.
- **Price shopping is where the paper profit is.** The control uses no model, only the best price against the market's fair price. On 1X2 it makes +6.5% [+3.0%, +10.0%] / +6.4% [-2.3%, +15.3%], with CLV of about +3.4% in both period sets. At Bet365 alone the opportunity almost disappears: 327 bets in six seasons instead of 4,118, ROI +4.0% [-17.5%, +26.2%] and CLV +0.4% [-0.8%, +1.7%]. The profit sits in the single most generous quote out of dozens, which may be stale or limited, so it is not a forecasting edge.
- **Why controls.** If the model rule shows a profit on the test, the controls show how much of it comes from cheap prices rather than from the forecast. This keeps the optimistic best-price assumption honest.

**Small choices:**
- Bet365 prices were added to the match table (`b365_pre_*`); all existing columns were checked unchanged. Bet365 has O/U prices only from 2019/20.
- The bankroll compounds daily, with no cap on a day's total stakes.
- ROI intervals resample bets as independent.

**Considered and dropped:**
- A market-anchored rule: pre-closing^1.12 x model^-0.14, fitted on development. It made +4.9% on both period sets, but it fades the model, and its profit is the same price-shopping effect.

## 2026-12-14: Locked test opened once (Day 14)

The test seasons (2024/25 and 2025/26, 3,503 matches) were opened once, with every setting fixed beforehand. The forecasts are saved in `data/processed/predictions_test_*.parquet`. `test_set.predict` refuses to run again, so later runs only re-render the report. Full results: [test_results.md](test_results.md).

**Week 2 gate:**

| Check | Target | Test result | |
|---|---|---|---|
| Gap to closing line (1X2 log loss) | 0.01 to 0.02 | +0.0114 [+0.0066, +0.0161] | pass |
| 1X2 calibration (worst outcome) | ECE about 2% or less | home 2.73% (luck level 2.00%) | miss |
| Draw calibration | near the diagonal | 2.07% (luck level 1.90%) | miss, at the luck level |
| Gap to pre-closing line | matching is a strong result | +0.0096 [+0.0056, +0.0138] | miss |
| Pre-registered model bets, CLV | 95% CI above 0 | 1X2 -2.0% [-2.5%, -1.5%]; O/U -3.0% [-3.4%, -2.5%] | miss |

**Reading:**
- **The forecasting goal is met and held up out of sample.** The gap to the close was 0.013 on development, 0.015 on selection and 0.011 on the test.
- **The home miss is shared with the market.** In 2024/25 home teams won 42.0% of matches, while the model expected 44.3% and the market 44.6%.
- **The draw shortfall is the model's own.** It has forecast about one point fewer draws than happened since 2021/22.
- **The model adds nothing to the market.** In the combination test it again gets a negative weight: b = -0.18 with the pre-closing line, -0.15 with the close.
- **The pre-registered betting rule fails, as the backtest said it would.** 1X2: 1,266 bets, ROI -11.5% [-18.6%, -4.7%].
- **The controls behave as before.** At the best price they beat the close (+2.8% CLV on 1X2). At Bet365 they find almost nothing (26 bets).
- **XGBoost alone did slightly better than the blend** (0.9781 vs 0.9791), within the noise. The blend stays the model of record because it was chosen beforehand.

**Not changed after seeing the test:** no model, weight or rule was refitted on these seasons. Gate thresholds were applied as written in the plan, strictly ("about 2%" read as 2.00%).

**Allowed for the 2026/27 forward test (new data, so no leakage):**
- A draw adjustment learned on all seasons up to 2025/26, for example a fitted draw multiplier or a refit of rho on the full history.
- Lineups and team news, the biggest lever found on Day 12.
- Both would be decided and recorded before the 2026/27 forward test starts.

## 2026-12-14: Season Monte Carlo (Day 15)

**What it does.** At a given date, it fits the xG Dixon-Coles on everything played before that date, the same way as the walk-forward. It plays each remaining fixture by drawing a scoreline from the model's score grid, and ranks the final table by points, then goal difference, then goals scored. It runs 20,000 simulated seasons. Full report: [season_simulation.md](season_simulation.md).

**Choices:**
- **Model: the xG Dixon-Coles, not the blend.** It is a team-strength model, so it can price any future fixture from today's ratings. XGBoost would need its form and rest features frozen at today's date. On the test, the xG Dixon-Coles was 0.004 log loss behind the blend.
- **Rating uncertainty: standard deviation 0.1 in log goals**, chosen on development seasons. Each simulated season shifts every team's attack and defence a little. The effect is tiny: development total log loss is 0.3797 without it and 0.3790 with it.
- **Head-to-head tie-breaks and point deductions are ignored.** "Bottom 3" is the last three places, even though in Germany and France the third-last place goes to a play-off.

**Evidence from past seasons.** Each season was stopped at 1/4, 1/2 and 3/4. Seasons 2019/20 and 2020/21 were skipped because of no-crowd matches. Results:
- **Log loss for title, top 4 and bottom 3 is about a fifth lower than a no-model baseline** (every team equally strong) in every group of seasons:

  | Seasons | Model | Baseline |
  |---|---:|---:|
  | Development | 0.379 | 0.478 |
  | Selection | 0.389 | 0.482 |
  | Test | 0.408 | 0.497 |
- **The chances are calibrated.** Events given 25–50% happened about 34% of the time, and those given 75–90% about 81–91%.
- **Average miss on final points, at the halfway point: 5.8 points**, against 9.1 for the baseline.

**2026/27 data added (results up to 7 December 2026):**
- 657 matches. The four clubs new to our data are Coventry, Elversberg, Le Mans and Racing Santander. Every older season is unchanged.
- Only Understat archive captures have xG this season (about 20% of matches). The rest use the shots fallback. Rescaling Football-Data's own xG is left to the forward-test setup.

**Title chances now:** PSG 95%, Barcelona 90%, Bayern 80%, Arsenal 65% (Man City 25%), Inter 64% (Roma 16%).

## 2026-12-29: Weekly forward test

**Forecast.** Use xG Dixon–Coles, reusing the season simulator's team ratings.
On the locked test it scored 0.9833 in 1X2 log loss, versus 0.9791 for the blend.
Dixon–Coles can forecast from the teams and fixture schedule. The existing
XGBoost pipeline also needs pre-match feature rows for unplayed games.

**Inputs and timing.** The published Football-Data fixture list supplies
kickoff times in UK local time. Train through the previous UK calendar day.
The first forecast is retained with a UTC timestamp, kickoff, input fixture
file hash and Git revision. Forecasts require a 30-minute lead at recording
time. Each weekly run can forecast fixtures listed up to seven days ahead.
When Understat xG is missing in 2026/27, use Football-Data xG multiplied by the
ratio of the providers' mean xG on paired archive matches available before
the run. The local dry run found a multiplier of 1.1109 on 141 matches. The
existing shots estimate remains the fallback when both providers lack xG.

**Scoring and schedule.** A Friday GitHub Actions run and manual dispatch
use the same command. The log records paper forecasts, with each market scored
against the power de-vigged close when both the result and the corresponding
odds are available. If a fixture moved earlier, the recorded time must also
precede kickoff in the results feed. Coverage depends on the fixture list and
closing odds available each week. The published ledger is the prospective record.

## 2026-12-29: Forward test on the dashboard

The dashboard reads the same forecast and score files the weekly job commits.
The job also exports final scores for recorded forecasts with valid pre-kickoff
timestamps. Match results can appear before closing odds. The cumulative
comparison includes only matches with closing odds for that market. The page
rechecks the files every minute while open.

## 2026-12-30: Prospective draw and home-win calibration

The historical 24.2% versus 25.0% draw gap was for the two-model blend.
The weekly forecast uses xG Dixon–Coles. Its own earlier walk-forward results are:

| Split | Matches | Home forecast / observed | Draw forecast / observed |
|---|---:|---:|---:|
| Development | 10,385 | 44.81% / 45.14% | 25.12% / 24.95% |
| Selection (2022/23–2023/24) | 3,578 | 44.57% / 44.44% | 24.12% / 25.32% |

Fit two separate one-parameter variants. Each multiplies one outcome's probability
and renormalises the 1X2 vector. Evaluate a grid from 0.90 to 1.10 in 0.01 steps,
including 1.00, using 1X2 log loss. The recent selection seasons fix the candidates
for the prospective experiment. The two earlier periods differ in direction, and a
pooled fit picks 1.01 for each. The historical fit scores describe the sample used
to select the settings.

| Candidate | Frozen multiplier | Selection baseline log loss | Selection adjusted log loss |
|---|---:|---:|---:|
| Draw | 1.07 | 0.982061 | 0.981667 |
| Home win | 0.99 | 0.982061 | 0.982059 |

GitHub Actions records both adjusted 1X2 vectors alongside newly recorded weekly
forecasts. Each is evaluated separately against the baseline on the same settled
fixtures, including fixtures with a final result but no closing odds. The dashboard
shows paired log loss, an interval for the change, and draw or home-win reliability
in fixed probability bands. Earlier ledger rows have no experimental forecasts.
The locked historical test stays outside calibration fitting.

Consider a grid adjustment after comparable prospective 1X2 performance and
reliability support it. Multiplying scoreline cells affects totals, so evaluate the
Over/Under 2.5 impact on future data before adopting that version.

## 2026-12-30 — Prospective hot-streak forecast adjustment

Test whether xG Dixon–Coles underprices strong favourites whose recent play
exceeds expectations. A favourite qualifies at a baseline win probability of
at least 60% and an average xG difference at least 0.50 goals above expectation
over its last five consecutive usable league matches this season. Each expectation
uses both teams' pre-match ratings, built from a 20-match half-life average of
venue-adjusted xG difference, with a fixed 0.25 xG home advantage. Use only
earlier dates. A missing xG measurement in the five-match window prevents a trigger.

On 2022/23–2023/24 walk-forward forecasts, 130 of 3,578 fixtures qualified
(106 home favourites and 24 away). Favourites won 72.31% against 69.24%
forecast. A grid of 1.00 to 1.25 in steps of 0.05 picked 1.15, reducing 1X2
log loss from 0.77798 to 0.77568 on the qualifying fixtures used for fitting.
The trigger thresholds were fixed before the multiplier fit. The small sample
and fit-sample improvement make this an experiment. The locked test was
outside the fit.

Record the adjusted 1X2 forecast alongside the baseline on newly forecast
fixtures and compare paired log loss on settled qualifying matches. Review
prospective results and calibration before considering a scoreline-grid version,
which would also need a separate check on Over/Under 2.5.

### Fixed-multiplier check on earlier seasons

Applied the same trigger and frozen 1.15 multiplier to the development
walk-forward forecasts (2015/16–2019/20 and 2021/22). Of 10,385 matches,
365 qualified. The favourites won 74.25%, versus 69.63% forecast before
the adjustment and 72.43% after. Log loss fell from 0.72595 to 0.72147
on qualifying fixtures (adjusted minus baseline −0.00448, paired match
bootstrap 95% interval [−0.01053, +0.00175]). Five of six seasons improved.
The exploratory split was −0.00735 for 288 home favourites and +0.00626
for 77 away favourites.

The development seasons informed the underlying model, so this check is
a historical robustness check. The interval includes zero. Keep the
existing experiment settings and assess both sides on new fixtures before
making any adoption decision.

### Home and away favourite tracking

The weekly test reports paired 1X2 log loss and bootstrap intervals for all
qualifying favourites and separately for home and away favourites. Keep the
live shadow multiplier at 1.15 for both groups.

For an offline sensitivity check, fit separate multipliers and a pooled
multiplier on the six development seasons. The grid ran from 0.75 to 1.50
in 0.05 steps. Freeze those choices and score them on 2022/23–2023/24.

| Group | Selection fixtures | Development pick | Selection log loss at pick | Selection log loss at 1.15 |
|---|---:|---:|---:|---:|
| Home | 106 | 1.40 | 0.76015 | 0.75794 |
| Away | 24 | 0.85 | 0.85850 | 0.85403 |
| Pooled | 130 | 1.25 | 0.77615 | 0.77568 |

The development picks scored worse than 1.15 in each comparison. The away
sample is small. The comparison is retrospective because 1.15 was originally
chosen on the selection seasons. The locked test stays outside this analysis.

## 2026-12-30 — Dashboard form and European qualification bands

Show the last five completed league results, oldest first, through the season
projection's results date or strictly before the weekly forecast's UK date.
The weekly job publishes the result history used for these displays.

Label standard European league places for 2027/28 in the projected standings.
France has three direct Champions League places and a qualifying place in
fourth. The other four leagues have four direct places. Fifth is the standard
Europa League place. Sixth is the standard Conference League place in Spain,
Germany, Italy and France. England's Conference League place comes via the
EFL Cup. Domestic cup results, European titleholders and European Performance
Spots can move the boundaries. These colors describe projected rank bands.
[UEFA access list](https://www.uefa.com/nationalassociations/uefarankings/accesslist/allcompetitions/)

### Standings status icons

Use distinct trophy silhouettes for the three European competitions and a
separate color for Champions League qualifying. Mark direct relegation in red
and a scheduled relegation playoff in amber. In the Bundesliga and Ligue 1,
16th is the playoff place and 17th–18th are the direct relegation places.
In England, Spain and Italy the standard relegation places are 18th–20th.
Explain Italy's playoff if 17th and 18th finish level on points in the legend.
The bands describe projected table positions and do not estimate playoff outcomes.
[Bundesliga rules](https://www.bundesliga.com/en/faq/what-are-the-rules-and-regulations-of-soccer/how-does-promotion-and-relegation-work-in-the-bundesliga-10645) ·
[Ligue 1 playoff rules](https://ligue1.com/en/articles/l1_article_5074-) ·
[Serie A regulations](https://images.legaseriea.it/image/private/fl_attachment/prd/aegoankwttfmjaamki5o.pdf#page=43)

## Timestamped market replay pilot

Keep the existing Friday forecast and locked historical test. Build a separate
Premier League 1X2 quote replay first. The replay distinguishes observed receipt
time from archival provider time, requires post-delay prices and logs missed or
indicative fills. Use calendar blocks for uncertainty and reserve unsettled
flat stakes. Actual venue coverage and execution settings still need approval
and a real matchweek. The coarse Football-Data diagnostic found a football
increment of −0.000038 in 1X2 log loss relative to calibrated prices, with the
two-week interval including zero, and no useful totals increment.
[Protocol and data gate](market_replay.md)

## EPL expected attackers and striker form pilot

Use earlier FPL player minutes and xG to test expected attacker minutes and
striker form on top of the existing Dixon–Coles rates. In 380 EPL matches in
2023/24, the combined model changed 1X2 log loss by +0.000299 and totals by
−0.000079. The two-week paired interval includes zero for totals. Keep the
adjustment offline and preserve the weekly forecast and live 1.15 experiment.
[Data coverage, walk-forward protocol and results](attacker_pilot.md)

## EPL starting XI timing pilot

Test player identities from archived EPL starting XIs separately from the
expected-minutes pilot. Fit prior-date player rates and a regular-starter
absence signal. Across 380 later 2023/24 fixtures, both signals together
changed 1X2 log loss by −0.000917 and totals by +0.002774. Two-week block
intervals included zero for both. These results use reconstructed XIs;
the archive does not establish match-specific announcement times.
The verified mode requires complete timestamped sheets from both teams
by T−15. Keep the lineup adjustment offline.
[Lineup timing, coverage and results](lineup_pilot.md)

## Prospective EPL starting XI experiment

Record both complete ESPN starting XIs as observed before T−15 for fixtures
with a weekly EPL forecast. Freeze the prior-season regular-starter absence
effect (+0.00489955 on each team's log scoring rate per equivalent regular
missing) and rebuild the weekly score grid with those rates. Track paired
1X2 and Over/Under 2.5 log loss once the same event settles. Keep the
experimental forecast separate from the baseline and fixed 1.15 experiment.
Skip retrospective backfill and do not estimate an attacking-quality feature
without a verified player-level data join.
[Capture rules and evaluation](lineup_pilot.md#prospective-epl-experiment)
