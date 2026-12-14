"""Understat xG, from copies that survive Understat's outage (offline since about Nov 2026).

Two sources, both raw and immutable under {root}:

1. Shots, 2014/15 to 2024/25 (all five leagues): the worldfootballR_data GitHub release
   "understat_shots", one R data file per league with every shot and its xG.
       {root}/shots/league=EPL/2026-12-14.rds
2. League data, 2025/26 and early 2026/27: Internet Archive captures of Understat's
   getLeagueData endpoint. The capture timestamps are pinned below, so the data is fixed.
       {root}/archive/league=EPL/season=2025/20260807140724.json

Match xG from shots = sum of shot xG; npxG leaves out penalties. Understat's published
match totals (the archive) run about 0.02 xG lower per team-match than the shot sum, so each
league-season uses one source only, recorded in `xg_source`. See docs/decisions.md.

Run: uv run python -m soccer_model.ingest.understat
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from soccer_model.ingest import snapshots
from soccer_model.ingest.football_data import season_code
from soccer_model.ingest.snapshots import HttpGetter, append_manifest, make_session, sha256

DEFAULT_ROOT = Path("data/raw/understat")
DEFAULT_COVERAGE_OUT = Path("docs/xg_coverage.md")

# Understat league name -> Football-Data division
LEAGUE_TO_DIV = {
    "EPL": "E0",
    "La_liga": "SP1",
    "Bundesliga": "D1",
    "Serie_A": "I1",
    "Ligue_1": "F1",
}

SHOTS_RELEASE_URL = (
    "https://github.com/JaseZiv/worldfootballR_data/releases/download/understat_shots"
)
SHOT_FILES = {
    "EPL": "epl",
    "La_liga": "la_liga",
    "Bundesliga": "bundesliga",
    "Serie_A": "serie_a",
    "Ligue_1": "ligue_1",
}

MANIFEST_FIELDS = [
    "downloaded_at_utc",
    "source",
    "league",
    "season",
    "url",
    "status",
    "bytes",
    "sha256",
    "path",
]


@dataclass(frozen=True)
class ArchiveCapture:
    league: str
    season: int  # start year, as Understat counts seasons
    timestamp: str  # Internet Archive capture time, YYYYMMDDhhmmss
    archived_path: str  # the path exactly as archived (some use "La%20liga")

    @property
    def url(self) -> str:
        return (
            f"https://web.archive.org/web/{self.timestamp}id_/"
            f"https://understat.com/getLeagueData/{self.archived_path}"
        )


# Latest full-size capture of each, found with the Archive's CDX index on 2026-12-10.
# 2025/26: EPL, La Liga, Serie A complete; Bundesliga only to February 2026; Ligue 1 none.
# 2026/27: early-season captures, used to line up Football-Data's xG with Understat's.
ARCHIVE_CAPTURES = [
    ArchiveCapture("EPL", 2025, "20260807140724", "EPL/2025"),
    ArchiveCapture("La_liga", 2025, "20260807132623", "La%20liga/2025"),
    ArchiveCapture("Serie_A", 2025, "20260808002316", "Serie%20A/2025"),
    ArchiveCapture("Bundesliga", 2025, "20260208205450", "Bundesliga/2025"),
    ArchiveCapture("EPL", 2026, "20260916221922", "EPL/2026"),
    ArchiveCapture("La_liga", 2026, "20260920175907", "La%20liga/2026"),
    ArchiveCapture("Bundesliga", 2026, "20260920175944", "Bundesliga/2026"),
]

MATCH_COLUMNS = [
    "league",
    "div",
    "season",
    "understat_id",
    "kickoff",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "home_xg",
    "away_xg",
    "home_npxg",
    "away_npxg",
    "xg_source",
]


# --- Paths --------------------------------------------------------------------------


def shots_dir(root: Path, league: str) -> Path:
    return Path(root) / "shots" / f"league={league}"


def archive_path(root: Path, capture: ArchiveCapture) -> Path:
    return (
        Path(root)
        / "archive"
        / f"league={capture.league}"
        / f"season={capture.season}"
        / f"{capture.timestamp}.json"
    )


# --- Download -----------------------------------------------------------------------


def download_all(
    root: Path = DEFAULT_ROOT,
    session: HttpGetter | None = None,
    delay: float = 5.0,
    refresh_shots: bool = False,
) -> Iterator[tuple[str, str, str, Path]]:
    """Fetch whatever is not cached yet. Yields (source, league, status, path).

    The sources are frozen copies, so a file on disk is never fetched again: a second run
    makes zero requests. `refresh_shots` re-checks the GitHub release for an update.
    """
    session = session or make_session()
    now = snapshots.utc_now()
    day = now.date().isoformat()
    manifest = Path(root) / "_manifest.csv"
    first_request = True

    def log(source: str, league: str, season: str, url: str, status: str, content: bytes, path):
        append_manifest(
            manifest,
            MANIFEST_FIELDS,
            {
                "downloaded_at_utc": snapshots.utc_now().isoformat(timespec="seconds"),
                "source": source,
                "league": league,
                "season": season,
                "url": url,
                "status": status,
                "bytes": len(content),
                "sha256": sha256(content),
                "path": Path(path).as_posix(),
            },
        )

    def pause() -> None:
        nonlocal first_request
        if not first_request:
            time.sleep(delay)
        first_request = False

    for league, stem in SHOT_FILES.items():
        directory = shots_dir(root, league)
        cached = snapshots.latest_snapshot(directory, ".rds")
        if cached is not None and not refresh_shots:
            yield "shots", league, "cached", cached
            continue
        url = f"{SHOTS_RELEASE_URL}/{stem}_shot_data.rds"
        pause()
        content = snapshots.fetch(url, session, timeout=300)
        status, path = snapshots.save_snapshot(content, directory, day, ".rds")
        log("shots", league, "", url, status, content, path)
        yield "shots", league, status, path

    for capture in ARCHIVE_CAPTURES:
        path = archive_path(root, capture)
        if path.exists():
            yield "archive", capture.league, "cached", path
            continue
        pause()
        content = snapshots.fetch(capture.url, session)
        if content[:2] == b"\x1f\x8b":  # archived body still gzip-compressed
            content = gzip.decompress(content)
        data = json.loads(content)  # refuse to store an error page
        if not {"dates", "teams"} <= set(data):
            raise ValueError(f"{capture.url} is not Understat league data")
        snapshots.write_atomic(path, content)
        log("archive", capture.league, str(capture.season), capture.url, "new", content, path)
        yield "archive", capture.league, "new", path


# --- Parse --------------------------------------------------------------------------


def read_shots(path: Path) -> pd.DataFrame:
    import pyreadr

    return next(iter(pyreadr.read_r(str(path)).values()))


def shots_to_matches(shots: pd.DataFrame, league: str) -> pd.DataFrame:
    """One row per match: xG = sum of shot xG per side, npxG = the same without penalties.

    `league` is our key (e.g. "La_liga"): the files' own league column changes spelling in
    2022/23 ("La liga", "Ligue 1"). The shooting side is in `h_a` up to 2021/22 and in
    `home_away` from 2022/23.
    """
    side = shots["h_a"] if "home_away" not in shots else shots["h_a"].fillna(shots["home_away"])
    if side.isna().any() or not set(side.unique()) <= {"h", "a"}:
        bad = shots.loc[side.isna() | ~side.isin(["h", "a"]), "season"].unique()
        raise ValueError(f"{league}: shots without a home/away side in seasons {bad}")
    shots = shots.assign(
        side=side,
        match_id=shots["match_id"].astype("int64").astype(str),
        npxg=shots["xG"].where(shots["situation"] != "Penalty", 0.0),
    )
    per_side = shots.pivot_table(
        index="match_id", columns="side", values=["xG", "npxg"], aggfunc="sum", fill_value=0.0
    )
    per_side = per_side.reindex(
        columns=pd.MultiIndex.from_product([["xG", "npxg"], ["h", "a"]]), fill_value=0.0
    )
    per_side.columns = ["home_xg", "away_xg", "home_npxg", "away_npxg"]
    # Zero xG for both sides means the copy lost that match's shots (e.g. Man City 0-2
    # Liverpool, Feb 2025), not a match without chances: mark it missing.
    per_side.loc[per_side["home_xg"] + per_side["away_xg"] == 0, :] = float("nan")

    meta = shots.drop_duplicates("match_id").set_index("match_id")
    out = pd.DataFrame(
        {
            "league": league,
            "season": meta["season"].astype(int).map(season_code),
            "understat_id": meta.index,
            "kickoff": pd.to_datetime(meta["date"]),
            "home_team": meta["home_team"],
            "away_team": meta["away_team"],
            "home_goals": meta["home_goals"].astype(int),
            "away_goals": meta["away_goals"].astype(int),
        }
    ).join(per_side)
    out["div"] = out["league"].map(LEAGUE_TO_DIV)
    out["xg_source"] = "shots"
    return out[MATCH_COLUMNS].reset_index(drop=True)


def archive_to_matches(data: dict, league: str, season: int) -> pd.DataFrame:
    """One row per finished match from getLeagueData JSON (Understat's published totals)."""
    npxg = {
        (team_id, row["date"]): float(row["npxG"])
        for team_id, team in data["teams"].items()
        for row in team["history"]
    }
    rows = [
        {
            "league": league,
            "div": LEAGUE_TO_DIV[league],
            "season": season_code(season),
            "understat_id": str(m["id"]),
            "kickoff": pd.Timestamp(m["datetime"]),
            "home_team": m["h"]["title"],
            "away_team": m["a"]["title"],
            "home_goals": int(m["goals"]["h"]),
            "away_goals": int(m["goals"]["a"]),
            "home_xg": float(m["xG"]["h"]),
            "away_xg": float(m["xG"]["a"]),
            "home_npxg": npxg.get((str(m["h"]["id"]), m["datetime"]), float("nan")),
            "away_npxg": npxg.get((str(m["a"]["id"]), m["datetime"]), float("nan")),
            "xg_source": "archive",
        }
        for m in data["dates"]
        if m["isResult"]
    ]
    return pd.DataFrame(rows, columns=MATCH_COLUMNS)


def xg_matches(root: Path = DEFAULT_ROOT) -> pd.DataFrame:
    """Match-level xG for every league-season we have, one source per league-season.

    Where both sources cover a league-season, the one with more matches wins (ties go to
    shots, the source used for most seasons).
    """
    frames = []
    for league in SHOT_FILES:
        path = snapshots.latest_snapshot(shots_dir(root, league), ".rds")
        if path is not None:
            frames.append(shots_to_matches(read_shots(path), league))
    for capture in ARCHIVE_CAPTURES:
        path = archive_path(root, capture)
        if path.exists():
            data = json.loads(path.read_bytes())
            frames.append(archive_to_matches(data, capture.league, capture.season))
    if not frames:
        return pd.DataFrame(columns=MATCH_COLUMNS)

    matches = pd.concat(frames, ignore_index=True)
    counts = matches.groupby(["league", "season", "xg_source"]).size().rename("n").reset_index()
    counts["priority"] = (counts["xg_source"] == "shots").astype(int)
    chosen = counts.sort_values(["n", "priority"]).groupby(["league", "season"]).tail(1)
    keep = chosen[["league", "season", "xg_source"]]
    return (
        matches.merge(keep, on=["league", "season", "xg_source"])
        .sort_values(["kickoff", "league", "understat_id"])
        .reset_index(drop=True)
    )


# --- Coverage report ----------------------------------------------------------------


def render_coverage(xg: pd.DataFrame, expected: pd.DataFrame) -> str:
    """Seasons x leagues: xG matches / Football-Data matches, with the source used.

    `expected` has columns season, div, matches (from the Football-Data coverage table).
    """
    got = xg.groupby(["season", "div"]).agg(n=("home_xg", "count"), src=("xg_source", "first"))
    table = expected.set_index(["season", "div"])[["matches"]].join(got, how="outer")
    divs = [d for d in LEAGUE_TO_DIV.values() if d in table.index.get_level_values("div")]
    seasons = sorted(table.index.get_level_values("season").unique())

    def cell(season: str, div: str) -> str:
        if (season, div) not in table.index:
            return ""
        r = table.loc[(season, div)]
        n = 0 if pd.isna(r["n"]) else int(r["n"])
        if pd.isna(r["matches"]):
            return f"{n} ({r['src'][0].upper()})" if n else ""
        if n == 0:
            return f"**0 / {int(r['matches'])}**"
        mark = "" if n >= r["matches"] else "**"
        return f"{mark}{n} / {int(r['matches'])}{mark} ({r['src'][0].upper()})"

    names = {v: k for k, v in LEAGUE_TO_DIV.items()}
    lines = [
        "# xG coverage",
        "",
        "Matches with xG / matches in Football-Data, per league and season. Source: "
        "(S) shot sums from the worldfootballR Understat copy, (A) Internet Archive copy "
        "of Understat's published totals. Bold = incomplete.",
        "Regenerate with `uv run python -m soccer_model.ingest.understat`.",
        "",
        "| Season | " + " | ".join(f"{names[d]} ({d})" for d in divs) + " |",
        "|---|" + "---:|" * len(divs),
    ]
    for s in seasons:
        label = f"20{s[:2]}/{s[2:]}"
        lines.append(f"| {label} | " + " | ".join(cell(s, d) for d in divs) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    from soccer_model.ingest import coverage
    from soccer_model.ingest.football_data import DEFAULT_ROOT as FD_ROOT

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--fd-root", type=Path, default=FD_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_COVERAGE_OUT)
    parser.add_argument("--delay", type=float, default=5.0)
    parser.add_argument("--refresh-shots", action="store_true")
    args = parser.parse_args(argv)

    for source, league, status, path in download_all(
        args.root, delay=args.delay, refresh_shots=args.refresh_shots
    ):
        print(f"{source:<8} {league:<11} {status:<9} {path}")

    xg = xg_matches(args.root)
    expected = coverage.coverage_table(args.fd_root)[["season", "div", "matches"]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_coverage(xg, expected))
    print(f"wrote {args.out} ({len(xg)} matches with xG)")


if __name__ == "__main__":
    main()
