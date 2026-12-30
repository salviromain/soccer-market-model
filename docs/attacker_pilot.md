# EPL expected attackers and striker form

This offline pilot adjusts the archived walk-forward scoring rates from
xG Dixon–Coles. It estimates the expected contribution of different players
and keeps the same team ratings and low-score adjustment. It derives 1X2
and Over/Under 2.5 probabilities from the adjusted scoreline grid.

## Inputs and walk-forward design

Use FPL player minutes, listed position, and player xG from completed
fixtures. Match the FPL and Football-Data records by season and clubs,
then verify the UK date and final score. Use only fixtures strictly
earlier than the forecast's UK date when assembling player features.
There is no confirmed lineup input and the xG includes penalties.
The FPL archive zero-fills player xG for 136 fixtures before 12 November
2022; treat those xG entries as missing while retaining their minutes.
The pilot uses season-local player IDs and starts each season without
assuming roster continuity. Players are attributed to their last club
observed in a prior appearance.

- **Expected attackers:** Estimate MID/FWD minutes from their last five
  club matches and compare with their usual minutes in up to 15 club
  matches. Multiply the difference by their longer-run xG per 90.
  Rates shrink toward fixed position averages, with 450 prior minutes.
- **Striker form:** Compare a striker's last-five xG rate with the
  longer-run rate, shrinking the short rate toward the long rate by
  450 prior minutes. Weight by expected minutes and sum across FPL
  forwards.
- Fit the effects on top of the base goal rates via ridge-regularized
  Poisson regression, sharing coefficients for home and away. In
  2023/24 refit monthly on all earlier 2022/23–2023/24 matches.
  Use a neutral adjustment when player history is missing. Compare
  variants with the baseline on exactly the same 380 matches. Both
  teams have player features on 329 of those fixtures.

## Results

| Variant | 1X2 log loss | Over/Under 2.5 log loss |
|---|---:|---:|
| Baseline | 0.922940 | 0.656452 |
| Expected attackers | 0.923021 | 0.656447 |
| Striker form | 0.923158 | 0.656378 |
| Both | 0.923239 | 0.656373 |

For both features together, the paired log-loss change was +0.000299
in 1X2 (95% interval +0.000079 to +0.000513 using two-week blocks)
and −0.000079 in totals (−0.000295 to +0.000145). One-week blocks
gave the same interpretation. The small totals improvement is uncertain
and comes with a worse 1X2 score. Keep this offline. Expected minutes
from recent appearances may miss an abrupt absence or returning player.
Confirmed lineups would be a separate timing experiment.

## Reproduce

Save `fixtures.csv`, `teams.csv`, and `gws/merged_gw.csv` under each
of `data/raw/fpl_pilot/2022-23/` and `data/raw/fpl_pilot/2023-24/`,
preserving the source paths under the season directory. Use the
[FPL archive at revision 7ca01d3](https://github.com/vaastav/Fantasy-Premier-League/tree/7ca01d3821a68ced454cd1f2195be40ed697629b/data).
With the project's historical matches and Dixon–Coles prediction Parquet
files in place, run `uv run python -m soccer_model.evaluation.attacker_pilot`.
