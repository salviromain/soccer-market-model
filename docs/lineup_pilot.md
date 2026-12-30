# EPL starting XI changes

This pilot compares the saved xG Dixon–Coles baseline with rate
adjustments informed by the starting XI. It retains the original team
ratings and low-score correction and evaluates 1X2 and Over/Under 2.5
from the same adjusted score grid.

## Timing and data coverage

The public FPL archive has 11 starter flags per side for all 380
2023/24 fixtures and 244 of 380 2022/23 fixtures. It records the XI
that started, without a match-specific publication timestamp or
pre-kickoff version history. This makes it possible to reconstruct a
late pre-match feature, with a risk that a late change would not have
been visible at a fixed cutoff. The competition moved public lineup
release to 75 minutes before kickoff in 2024/25; the ordinary timing
before that was 60 minutes. The publication rule alone does not
verify the contents of a particular historical sheet.
[Premier League announcement](https://www.premierleague.com/en/news/4081650)

I spot-checked archived match reports from
[Arsenal–Liverpool](https://www.theguardian.com/football/live/2024/feb/04/arsenal-v-liverpool-premier-league-live?page=with%3Ablock-65bfbf208f087d8b7094fa44)
and [Arsenal–Nottingham Forest](https://www.fantasyfootballscout.co.uk/2023/08/12/arsenal-v-forest-team-news-gabriel-benched).
The surviving lineup content had a later edit time, so publication time
alone was insufficient to certify the exact XI at T−15.

Only past games before the forecast's UK date contribute to player
rates or selection frequencies. Current fixture inputs for lineup
adjustments are player IDs in the XI. Goals, shots, minutes played and
substitutions from that fixture do not enter the forecast.
Use same-season histories and fall back to the unadjusted baseline
where a team has fewer than five earlier known XIs. Both sides had
features on 193 fixtures in 2022/23 and 329 in 2023/24.

## Models and scoring

- **Attacking change:** Estimate each usual starter's xG per 90 using
  up to 15 earlier club matches and a 450-minute position prior.
  Compare the named XI's attacking quality with the lineup weighted
  by past start frequencies over five matches. Assign an unfamiliar
  starter the average contribution of the club's usual XI.
- **Regulars missing:** Sum the recent start probabilities of players
  absent from the named XI. This weights the omission of an every-week
  starter more than the omission of a rotation player.
- **Both:** Fit the two inputs together. Reuse the previous pilot's
  ridge-regularized Poisson rate adjustment and monthly expanding
  fitting schedule. Score the same 380 fixtures for each variant.

| Model | 1X2 log loss | Over/Under 2.5 log loss |
|---|---:|---:|
| xG Dixon–Coles | 0.922940 | 0.656452 |
| Attacking change | 0.922403 | 0.657660 |
| Regulars missing | 0.922669 | 0.657811 |
| Both | 0.922023 | 0.659225 |

With both features, the change was −0.000917 in 1X2 (paired two-week
block 95% interval −0.002867 to +0.000769) and +0.002774 in totals
(−0.000819 to +0.006022). The result is inconclusive for both markets
and does not establish a timing-verified improvement. Keep the
weekly model and its existing calibration experiments in place.

## Reproduce and verify at a fixed horizon

Use the same pinned archive as the [attacker pilot](attacker_pilot.md)
and its historical forecasts. Run:

```sh
uv run python -m soccer_model.evaluation.lineup_pilot --reconstructed
```

For a strict fixed-horizon replay, supply a CSV with
`match_id,team,element,announced_at,source` via `--announcements`.
Use season-local FPL player IDs. Each team-sheet version must contain
all 11 players at the same timestamp, with an explicit timezone and
an auditable source whose content was observed by then. Use the
time at which that exact version was observed; there is no imputed
announcement time. The loader takes the latest complete version
observed by T−15 for each club and scores only fixtures with both
lineups and sufficient earlier player history. The report requires
at least 100 eligible 2022/23 fixtures before scoring 2023/24. No
full-season timestamped XI archive was established for this replay.
