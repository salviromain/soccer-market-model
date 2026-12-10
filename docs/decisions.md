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

1. **Benchmark (the market we grade against):** de-vigged Pinnacle closing odds up to January 2026, de-vigged Betfair Exchange closing odds after that, and for the 2026/27 forward test. On the overlap (2024/25 to January 2026, about 2,650 matches with both) we report how closely the two agree, to justify the switch.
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
