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
