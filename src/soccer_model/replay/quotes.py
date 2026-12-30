"""Normalise full-time soccer 1X2 quote updates from saved OddsPapi history."""

import argparse
import json
from pathlib import Path

import pandas as pd

OUTCOMES = ("H", "D", "A")
IDS = dict(zip(("101", "102", "103"), OUTCOMES, strict=True))
COLUMNS = [
    "quote_id",
    "match_id",
    "venue",
    "outcome",
    "source_at",
    "observed_at",
    "active",
    "back",
    "lay",
    "available",
    "currency",
]


def history_updates(payload: dict, match_id: str) -> pd.DataFrame:
    """Archive creation time is source time; local receipt time is unknown."""
    rows = []
    for venue, book in payload["bookmakers"].items():
        market = book["markets"].get("101", {})
        for outcome_id, selection in market.get("outcomes", {}).items():
            if outcome_id not in IDS:
                continue
            for update in selection["players"].get("0", []):
                time = update["createdAt"]
                exchange = update.get("exchangeMeta") or {}
                backs = exchange.get("availableToBack") or []
                lays = exchange.get("availableToLay") or []
                # Sportsbook maximums and balance descriptions do not verify available size.
                is_exchange = venue == "betfair-ex"
                rows.append(
                    {
                        "quote_id": f"{payload['fixtureId']}:{venue}:{outcome_id}:{time}",
                        "match_id": match_id,
                        "venue": venue,
                        "outcome": IDS[outcome_id],
                        "source_at": time,
                        "observed_at": None,
                        "active": update["active"],
                        "back": (backs[0]["price"] if backs else None)
                        if is_exchange
                        else update.get("price"),
                        "lay": lays[0]["price"] if is_exchange and lays else None,
                        "available": backs[0].get("size") if is_exchange and backs else None,
                        "currency": "EUR" if is_exchange else None,
                    }
                )
    return pd.DataFrame(rows, columns=COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mapping", type=Path, help="CSV with match_id and provider_fixture_id")
    parser.add_argument("archive", type=Path, help="Directory of raw JSON named by provider ID")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    fixtures = pd.read_csv(args.mapping, dtype=str)
    if fixtures.empty or fixtures[["match_id", "provider_fixture_id"]].isna().any().any():
        parser.error("Provide a nonempty, complete fixture mapping")
    if (
        fixtures["match_id"].duplicated().any()
        or fixtures["provider_fixture_id"].duplicated().any()
    ):
        parser.error("Fixture mapping must be one-to-one")
    frames = []
    for row in fixtures.itertuples(index=False):
        if not row.provider_fixture_id.isalnum():
            parser.error("Invalid provider fixture ID")
        payload = json.loads((args.archive / f"{row.provider_fixture_id}.json").read_text())
        if payload["fixtureId"] != row.provider_fixture_id:
            parser.error("Archive fixture ID differs from the mapping")
        frames.append(history_updates(payload, row.match_id))
    pd.concat(frames, ignore_index=True).to_csv(args.out, index=False, mode="x")


if __name__ == "__main__":
    main()
