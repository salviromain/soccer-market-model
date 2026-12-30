"""Download settled-fixture OddsPapi archives to private, immutable local files."""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import pandas as pd
import requests

from soccer_model.ingest.snapshots import USER_AGENT, utc_now

ENDPOINT = "https://api.oddspapi.io/v4/historical-odds"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--target", required=True)
    args = parser.parse_args()
    if (
        not args.reference
        or not args.target
        or args.target == args.reference
        or any("," in venue for venue in (args.reference, args.target))
    ):
        parser.error("Choose two distinct individual bookmaker slugs")
    key = os.environ.get("ODDSPAPI_API_KEY")
    if not key:
        parser.error("Set ODDSPAPI_API_KEY in the local environment")
    ids = pd.read_csv(args.mapping, dtype=str)["provider_fixture_id"]
    if ids.empty or ids.isna().any() or ids.duplicated().any() or not ids.str.isalnum().all():
        parser.error("Provide unique provider fixture IDs")
    args.archive.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        for fixture in ids:
            output = args.archive / f"{fixture}.json"
            if output.exists():
                saved = json.loads(output.read_text())
                if saved.get("_requested_venues") != [args.reference, args.target]:
                    parser.error("Existing archive uses different venues; choose a fresh directory")
                continue
            try:
                response = session.get(
                    ENDPOINT,
                    params={
                        "apiKey": key,
                        "fixtureId": fixture,
                        "bookmakers": f"{args.reference},{args.target}",
                    },
                    timeout=30,
                    allow_redirects=False,
                )
            except requests.RequestException:
                # Request exception messages can embed the secret query parameter.
                parser.error(f"Network error for fixture {fixture}")
            if response.status_code != 200:
                parser.error(
                    f"Archive request for fixture {fixture} returned {response.status_code}"
                )
            try:
                body = response.json()
            except ValueError:
                parser.error(f"Invalid archive JSON for fixture {fixture}")
            if body.get("fixtureId") != fixture or not isinstance(body.get("bookmakers"), dict):
                parser.error(f"Unexpected archive schema for fixture {fixture}")
            body["_retrieved_at"] = utc_now().isoformat()
            body["_requested_venues"] = [args.reference, args.target]
            with tempfile.TemporaryDirectory(dir=args.archive) as temp:
                path = Path(temp) / "archive.json"
                path.write_text(json.dumps(body))
                os.link(path, output)
            time.sleep(3.1)


if __name__ == "__main__":
    main()
