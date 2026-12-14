"""Download raw Football-Data.co.uk league-season CSVs.

Raw files are immutable snapshots in a Hive-style layout:

    {root}/season=1415/div=E0/2026-12-10.csv

- The file name is the UTC download date (ISO, YYYY-MM-DD), so snapshots sort by name.
- A snapshot is never overwritten. A new one is written only when the content changed
  since the latest snapshot; at most one snapshot per file per UTC day.
- Every download attempt appends a row to {root}/_manifest.csv (timestamp, hash, outcome).
- Downstream code picks a version with `latest_snapshot(..., as_of=...)`, so a backtest can
  pin the exact data it ran on.

Run: uv run python -m soccer_model.ingest.football_data
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from soccer_model.ingest import snapshots
from soccer_model.ingest.snapshots import (
    HttpGetter,
    SaveStatus,
    append_manifest,
    fetch,
    make_session,
    sha256,
    utc_now,
)

BASE_URL = "https://www.football-data.co.uk/mmz4281"
DEFAULT_ROOT = Path("data/raw/football_data")

LEAGUES: dict[str, str] = {
    "E0": "Premier League",
    "SP1": "La Liga",
    "D1": "Bundesliga",
    "I1": "Serie A",
    "F1": "Ligue 1",
}
FIRST_SEASON_START = 2014  # 2014/15
LAST_SEASON_START = 2025  # 2025/26

MANIFEST_FIELDS = [
    "downloaded_at_utc",
    "season",
    "div",
    "url",
    "status",
    "bytes",
    "sha256",
    "path",
]

# --- URLs ---------------------------------------------------------------------------


def season_code(start_year: int) -> str:
    """2014 -> '1415' (the season starting in August 2014)."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_codes(first: int = FIRST_SEASON_START, last: int = LAST_SEASON_START) -> list[str]:
    """Season codes from `first` to `last` start years, inclusive."""
    if first > last:
        raise ValueError(f"first ({first}) must be <= last ({last})")
    return [season_code(y) for y in range(first, last + 1)]


def build_url(season: str, div: str) -> str:
    if len(season) != 4 or not season.isdigit():
        raise ValueError(f"season must look like '1415', got {season!r}")
    if div not in LEAGUES:
        raise ValueError(f"unknown division {div!r}; expected one of {sorted(LEAGUES)}")
    return f"{BASE_URL}/{season}/{div}.csv"


@dataclass(frozen=True)
class Target:
    season: str
    div: str

    @property
    def url(self) -> str:
        return build_url(self.season, self.div)


def targets(
    seasons: Iterable[str] | None = None, divs: Iterable[str] | None = None
) -> list[Target]:
    """Every (season, div) pair to download; defaults to the big 5, 2014/15 to 2025/26."""
    seasons = list(seasons) if seasons is not None else season_codes()
    divs = list(divs) if divs is not None else list(LEAGUES)
    return [Target(s, d) for s in seasons for d in divs]


# --- Storage -----------------------------------------------------------------------


def snapshot_dir(root: Path, season: str, div: str) -> Path:
    return Path(root) / f"season={season}" / f"div={div}"


def snapshot_path(root: Path, season: str, div: str, day: str) -> Path:
    """`day` is an ISO date string, YYYY-MM-DD (UTC)."""
    return snapshot_dir(root, season, div) / f"{day}.csv"


def list_snapshots(root: Path, season: str, div: str) -> list[Path]:
    return snapshots.list_snapshots(snapshot_dir(root, season, div), ".csv")


def latest_snapshot(root: Path, season: str, div: str, as_of: str | None = None) -> Path | None:
    return snapshots.latest_snapshot(snapshot_dir(root, season, div), ".csv", as_of)


def save_snapshot(
    content: bytes, root: Path, season: str, div: str, day: str
) -> tuple[SaveStatus, Path]:
    return snapshots.save_snapshot(content, snapshot_dir(root, season, div), day, ".csv")


# --- Orchestration ------------------------------------------------------------------


def download_all(
    root: Path = DEFAULT_ROOT,
    to_fetch: Iterable[Target] | None = None,
    session: HttpGetter | None = None,
    delay: float = 1.5,
    now: datetime | None = None,
) -> Iterator[tuple[Target, SaveStatus, Path]]:
    """Download each target, save it, log it to the manifest. Yields per-file outcomes.

    Skips the request entirely when today's snapshot already exists, so reruns are cheap.
    """
    session = session or make_session()
    now = now or utc_now()
    day = now.date().isoformat()

    first_request = True
    for t in to_fetch if to_fetch is not None else targets():
        if snapshot_path(root, t.season, t.div, day).exists():
            yield t, "exists_today", snapshot_path(root, t.season, t.div, day)
            continue

        if not first_request:
            time.sleep(delay)
        first_request = False

        content = fetch(t.url, session)
        status, path = save_snapshot(content, root, t.season, t.div, day)
        append_manifest(
            Path(root) / "_manifest.csv",
            MANIFEST_FIELDS,
            {
                "downloaded_at_utc": utc_now().isoformat(timespec="seconds"),
                "season": t.season,
                "div": t.div,
                "url": t.url,
                "status": status,
                "bytes": len(content),
                "sha256": sha256(content),
                "path": path.as_posix(),
            },
        )
        yield t, status, path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--seasons", nargs="*", help="season codes, e.g. 2425 2526")
    parser.add_argument("--divs", nargs="*", choices=sorted(LEAGUES))
    parser.add_argument("--delay", type=float, default=1.5, help="seconds between requests")
    args = parser.parse_args(argv)

    for t, status, path in download_all(
        root=args.root, to_fetch=targets(args.seasons, args.divs), delay=args.delay
    ):
        print(f"{t.season} {t.div:<3} {status:<12} {path}")


if __name__ == "__main__":
    main()
