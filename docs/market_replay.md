# Timestamped market replay

The first pilot is Premier League full-time 1X2 at T−90 minutes. Its purpose
is to verify quote coverage, timing, and paper execution on one completed
matchweek. A matchweek can validate the recording and replay. It cannot
establish a profitable strategy. The original locked report and Friday
forward test remain separate.

## Data gate

[OddsPapi documents free settled-fixture history](https://oddspapi.io/en/docs/get-historical-odds)
from January 2026 for up to three venues per fixture. Its history includes
archive creation time, prices, and activity, with order-book depth where
provided. Venue coverage and availability at T−90 still need to be checked
on a real batch. The API requires a free key. [Betfair Basic](https://betfair-datascientists.github.io/modelling/dataSources/)
is a fallback for exchange price history, with one-minute observations and
no volume. One exchange archive alone cannot supply an independent reference
and a target book. Football-Data's aggregate quotes can support the
forecast diagnostic below, but cannot replay a fill.

Before a real pilot, select a target venue accessible to the user and a
distinct sharp reference. A candidate pair is Pinnacle and Betfair Exchange
if coverage and venue access permit. Confirm the stake currency, actual
commission, and acceptable latency. Compare at least three manually
matched fixtures across the two feeds before running the entire matchweek.
Verify home and away orientation, scheduled kickoff, full-time settlement,
quote completeness, spread, and visible size. Keep provider files in the
ignored data directory. Check source terms before sharing any data exports.

## Run the pilot

Create these inputs in `data/replay/`.

- `mapping.csv` with `match_id,provider_fixture_id`. Verify each match ID
  against league, home/away orientation and kickoff instead of fuzzy matching.
- `fixtures.csv` with `match_id,kickoff_at,settled_at,result`. Times need an
  explicit timezone. Use full-time regulation results H/D/A, or `void` for
  a cancelled/voided selection. Leave both settlement fields blank until the
  result is available. For exposure replay use when settlement was known.
  For a postponed match, supply the verified kickoff for the event instance
  being replayed or exclude it from the pilot.
- `config.json` with the policy assumptions. The example below is a
  smoke-test configuration. Set commission and currency for the chosen venue
  and freeze the settings before a scored evaluation.

```json
{
  "reference": "pinnacle", "target": "betfair-ex", "mode": "archive",
  "horizon_minutes": 90, "max_age_seconds": 120, "latency_seconds": 15,
  "fill_window_seconds": 60, "archive_lag_seconds": 0, "min_edge": 0.02,
  "commission": 0.05, "stake": 1, "bankroll": 100,
  "currency": "EUR", "require_size": true
}
```

Set `ODDSPAPI_API_KEY` in the local environment. The downloader stores data
and the retrieval timestamp, respects the documented request spacing, and
skips previously downloaded fixtures. Keep raw exports and credentials private.

```sh
uv run python -m soccer_model.replay.download data/replay/mapping.csv \
  data/replay/archive --reference pinnacle --target betfair-ex
uv run python -m soccer_model.replay.quotes data/replay/mapping.csv \
  data/replay/archive data/replay/quotes.csv
uv run python -m soccer_model.replay.evaluate \
  --fixtures data/replay/fixtures.csv --quotes data/replay/quotes.csv \
  --config data/replay/config.json --out data/replay/pilot-01
```

Archive mode uses the provider's creation time plus the configured assumed
lag. It neither recovers exchange-native timestamps nor establishes when our
collector would have received the update. Rerun with plausible lag assumptions
in new output folders. Observed mode takes the same normalized schema with
an actual `observed_at` for every update, reflecting first receipt by the
collector. The archive importer leaves this field blank. A scheduled live
collector is still pending real feed validation.

The replay snapshots both boards from information available at T−90.
It retains all three prices on each valid board through the referenced quote
IDs, checks the selected outcome on its first update after the delay, and
rejects a stale, suspended, insufficient-size, or worse-than-limit update.
A price that simply persists without a subsequent observed update does not
get a fill. The test uses the available back price, with commission applied
to winnings. `paper_depth` means the snapshot showed sufficient size at the
best back price in the configured currency. `paper_indicative` means size
was unverified and strict size checking was disabled. Both are simulations.
No venue orders are sent. Each policy has a separate flat-stake bankroll,
with one position per match and unsettled stakes reserved.

Output directories are written once. `report.json` records the configuration,
input hashes, coverage and policy metrics. The CSVs record passes, input
quote IDs, post-delay outcomes and closing reference quote IDs. Net CLV uses
the commission-adjusted simulated fill price multiplied by the independent
fair closing probability, minus one. It is available only with a fresh
three-way reference quote at the close. Reports include stake-weighted CLV,
turnover, settled ROI and drawdown on settled equity. One- and two-week
calendar block intervals are omitted with fewer than four contributing blocks.
Those are reporting floors, not evidence thresholds.

## Calibration and the next experiment

When there are enough fixtures with genuine pre-decision football forecasts
and known settlement times, add `--forecasts reports/forward/forecasts.csv
--fit-before 2027-03-01T00:00:00Z` (replace the date with the frozen split).
The fit uses fixtures settled before the split. Later scoring and policy
comparisons use the same fixtures with pre-decision football forecasts.
Compare raw power de-vig, a regularized market-only adjustment, and the same
adjustment with football-versus-market disagreement. Run the raw replay
without forecasts to audit unconditional quote coverage separately. The
weekly ledger only records the forecasts actually made, so archival price
coverage alone does not supply earlier football forecasts for this experiment.

An offline check used the existing development and selection sets and the
Football-Data pre-close snapshot. This is exploratory and the timestamps and
fills needed for the pilot remain unavailable in this source.

| Market | Selection fixtures | Raw pre-close loss | Calibrated market | Market plus blend |
|---|---:|---:|---:|---:|
| 1X2 | 3,578 | 0.966005 | 0.965924 | 0.965886 |
| Over/Under 2.5 | 3,536 | 0.668030 | 0.667875 | 0.667876 |

For 1X2 the football-minus-market difference was −0.000038
(two-week block 95% interval −0.000076 to +0.000001). For totals it was
+0.000001 (−0.000007 to +0.000010). This is too small and sensitive to
support changing the production forecast. Reproduce with
`uv run python -m soccer_model.replay.diagnostic`.

After the real timing pilot, pre-register the evaluation split, decision
rule, costs, and comparable turnover definition. Check paired log loss
against the calibrated market and net CLV against the market-only rule,
including latency and freshness sensitivity. The lineup study additionally
needs timestamped expected and confirmed XIs, frozen player ratings, and
fresh post-release quotes. Use a common decision time for market movement,
lineup surprise, and their combination. Defer adoption, totals execution,
and Kelly sizing until those data and comparisons exist.
