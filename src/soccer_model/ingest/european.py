"""European club matches (Champions League, Europa League, Conference League) of big-5 clubs.

Used for rest days: a team that played in Europe on Wednesday is not fully rested on
Saturday. Two sources, one per season (docs/decisions.md):

- 2014/15 to 2023/24: a frozen copy of FBref results (worldfootballR_data on GitHub). It
  stops in February 2025.
- 2024/25 onward: Wikipedia's competition pages, one match box per match. These pages
  keep updating, so the forward test refreshes them.

Raw files are snapshots, never overwritten:
    data/raw/european/fbref/comp=<file>/YYYY-MM-DD.rds
    data/raw/european/wikipedia/season=2425/page=<slug>/YYYY-MM-DD.json

Output: data/processed/european_matches.parquet (div, team, date, competition, source),
with team names in Football-Data spelling via src/soccer_model/ingest/european_team_names.csv.

Run: uv run python -m soccer_model.ingest.european
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pyreadr

from soccer_model.ingest import snapshots
from soccer_model.ingest.snapshots import HttpGetter, append_manifest, make_session, sha256

DEFAULT_ROOT = Path("data/raw/european")
DEFAULT_OUT = Path("data/processed/european_matches.parquet")
NAMES_CSV = Path(__file__).with_name("european_team_names.csv")

FBREF_URL = "https://github.com/JaseZiv/worldfootballR_data/releases/download/match_results_cups"
FBREF_FILES = (
    "uefa_champions_league",
    "uefa_europa_league",
    "uefa_europa_conference_league",  # the Conference League's first name (2021/22-2023/24)
    "uefa_conference_league",
)
FBREF_LAST_SEASON = "2324"  # the copy stops in February 2025; Wikipedia from 2024/25
WIKI_FIRST_START = 2024  # every phase from Wikipedia from 2024/25
QUALIFYING_FROM = 2014  # the FBref copy has no qualifying rounds: Wikipedia fills them
WIKI_API = "https://en.wikipedia.org/w/api.php"
COMPETITIONS = ("UEFA Champions League", "UEFA Europa League", "UEFA Conference League")
PHASES = ("qualifying phase and play-off round", "league phase", "knockout phase")

# Country codes of the big 5 in each source -> Football-Data division.
FBREF_CODES = {"eng": "E0", "es": "SP1", "de": "D1", "it": "I1", "fr": "F1"}
WIKI_CODES = {"ENG": "E0", "ESP": "SP1", "GER": "D1", "ITA": "I1", "FRA": "F1"}

MANIFEST_FIELDS = ["downloaded_at_utc", "source", "item", "url", "status", "bytes", "sha256"]


# --- Wikipedia pages ---------------------------------------------------------------------


def season_label(start: int) -> str:
    """2025 -> '2025–26' (en dash, as Wikipedia titles use)."""
    return f"{start}–{(start + 1) % 100:02d}"


def season_code(start: int) -> str:
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def competitions(start: int) -> tuple[str, ...]:
    """Competitions running in a season, as Wikipedia titles them."""
    if start < 2021:
        return COMPETITIONS[:2]
    if start < 2024:
        return (*COMPETITIONS[:2], "UEFA Europa Conference League")
    return COMPETITIONS


def wiki_titles(start: int) -> list[str]:
    """Pages holding a season's matches. From 2024/25: three phases per competition plus
    the final, which has its own page (e.g. '2025 UEFA Europa League final'). Before:
    only the qualifying rounds, which the FBref copy lacks."""
    comps = competitions(start)
    if start < WIKI_FIRST_START:
        return [f"{season_label(start)} {c} {PHASES[0]}" for c in comps]
    phases = [f"{season_label(start)} {c} {p}" for c in comps for p in PHASES]
    return phases + [f"{start + 1} {c} final" for c in comps]


def slug(title: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")


def wiki_url(title: str) -> str:
    query = {
        "action": "parse",
        "format": "json",
        "formatversion": "2",
        "prop": "wikitext",
        "redirects": "1",
        "page": title,
    }
    return f"{WIKI_API}?{urllib.parse.urlencode(query)}"


def fetch_polite(url: str, session: HttpGetter, retries: int = 6) -> bytes:
    """GET with retries on 429 (Wikipedia rate-limits anonymous clients)."""
    for attempt in range(retries):
        resp = session.get(url, timeout=60)
        if getattr(resp, "status_code", 200) != 429:
            resp.raise_for_status()
            return resp.content
        wait = float(resp.headers.get("retry-after", 0) or 0)
        time.sleep(max(wait, 15.0 * (attempt + 1)))
    raise RuntimeError(f"still rate-limited after {retries} tries: {url}")


def current_season_start(today: pd.Timestamp) -> int:
    """Seasons start in July: 14 Dec 2026 -> 2026."""
    return today.year if today.month >= 7 else today.year - 1


def download_all(
    root: Path = DEFAULT_ROOT,
    session: HttpGetter | None = None,
    delay: float = 10.0,
    last_start: int | None = None,
) -> Iterator[tuple[str, str, str]]:
    """Fetch what is missing. Yields (source, item, status).

    FBref files and finished Wikipedia seasons are fetched once. The current season's
    Wikipedia pages are re-fetched (a new snapshot only if the page changed).
    """
    session = session or make_session()
    day = snapshots.utc_now().date().isoformat()
    now_start = current_season_start(pd.Timestamp(day))
    last_start = now_start if last_start is None else last_start
    manifest = Path(root) / "_manifest.csv"
    first = True

    def pause() -> None:
        nonlocal first
        if not first:
            time.sleep(delay)
        first = False

    def log(source: str, item: str, url: str, status: str, content: bytes) -> None:
        append_manifest(
            manifest,
            MANIFEST_FIELDS,
            {
                "downloaded_at_utc": snapshots.utc_now().isoformat(timespec="seconds"),
                "source": source,
                "item": item,
                "url": url,
                "status": status,
                "bytes": len(content),
                "sha256": sha256(content),
            },
        )

    for name in FBREF_FILES:
        directory = Path(root) / "fbref" / f"comp={name}"
        if snapshots.latest_snapshot(directory, ".rds") is not None:
            yield "fbref", name, "cached"
            continue
        url = f"{FBREF_URL}/{name}_match_results.rds"
        pause()
        content = snapshots.fetch(url, session, timeout=300)
        status, _ = snapshots.save_snapshot(content, directory, day, ".rds")
        log("fbref", name, url, status, content)
        yield "fbref", name, status

    for start in range(QUALIFYING_FROM, last_start + 1):
        queue, seen = list(wiki_titles(start)), set()
        while queue:
            title = queue.pop(0)
            if title in seen:
                continue
            seen.add(title)
            directory = wiki_dir(root, start, title)
            finished = start < now_start
            cached = snapshots.latest_snapshot(directory, ".json")
            if finished and cached is not None:
                content, status = cached.read_bytes(), "cached"
            else:
                url = wiki_url(title)
                pause()
                content = fetch_polite(url, session)
                if "parse" not in json.loads(content):
                    yield "wikipedia", title, "missing"
                    continue
                status, _ = snapshots.save_snapshot(content, directory, day, ".json")
                log("wikipedia", title, url, status, content)
            yield "wikipedia", title, status
            wikitext = json.loads(content)["parse"]["wikitext"]
            queue += [t for t in linked_subpages(wikitext, start) if t not in seen]


_MAIN = re.compile(r"\{\{\s*[Mm]ain\s*\|([^}]*)\}\}")


def linked_subpages(wikitext: str, start: int) -> list[str]:
    """Qualifying sub-pages named in {{Main|...}} links: some seasons keep their qualifying
    matches there, e.g. '2019–20 UEFA Europa League qualifying (third and play-off round
    matches)'. Only page arguments count (1=, 2=, ...), not display labels (l1=, ...)."""
    label, out = season_label(start), []
    for body in _MAIN.findall(wikitext):
        for part in body.split("|"):
            key, _, value = part.rpartition("=") if "=" in part else ("", "", part)
            if key.strip() and not key.strip().isdigit():
                continue
            title = value.split("#")[0].strip()
            if title.startswith(label) and "qualifying" in title and title not in out:
                out.append(title)
    return out


def wiki_dir(root: Path, start: int, title: str) -> Path:
    return Path(root) / "wikipedia" / f"season={season_code(start)}" / f"page={slug(title)}"


# --- Parsing -------------------------------------------------------------------------------

_BOX = re.compile(r"\{\{\s*(?:#invoke:\s*)?[Ff]ootball ?box(?: collapsible)?\s*\|(.*?)\n\}\}", re.S)
_DATE = re.compile(r"\|\s*date\s*=\s*\{\{\s*[Ss]tart date\s*\|\s*(\d{4})\s*\|\s*(\d+)\s*\|\s*(\d+)")
_SCORE = re.compile(r"\|\s*score\s*=\s*(?:\[\[[^]|]*\|)?\s*\d+\s*[–-]\s*\d+")
_LINK = re.compile(r"\[\[([^]|]+)(?:\|([^]]+))?\]\]")
_CODE = re.compile(r"fbaicon\|([A-Z]{3})")


def _field(box: str, name: str) -> str:
    m = re.search(rf"\|\s*{name}\s*=(.*?)(?=\n\|\s*\w+\s*=|\Z)", box, re.S)
    return m.group(1) if m else ""


def _team_name(text: str) -> str:
    """Link target if the name is linked, else the plain name (Wikipedia links a team only
    on its first mention in a section, so return legs often show 'Lazio', not a link)."""
    link = _LINK.search(text)
    if link:
        return link.group(1).strip()
    plain = re.sub(r"\{\{.*?\}\}|<[^>]+>|&nbsp;", " ", text)
    return re.sub(r"\s+", " ", plain).strip()


def parse_wiki(wikitext: str, competition: str) -> pd.DataFrame:
    """Played matches on one page: one row per big-5 side (date, div, name, competition)."""
    rows = []
    for body in _BOX.findall(wikitext):
        box = "|" + body  # the first field follows the template name without its own "|"
        date = _DATE.search(box)
        if not date or not _SCORE.search(box):
            continue  # undated, or not played yet
        for side in ("team1", "team2"):
            text = _field(box, side)
            code, name = _CODE.search(text), _team_name(text)
            if code and name and code.group(1) in WIKI_CODES:
                rows.append(
                    {
                        "date": pd.Timestamp(*map(int, date.groups())),
                        "div": WIKI_CODES[code.group(1)],
                        "name": name,
                        "competition": competition,
                    }
                )
    return pd.DataFrame(rows, columns=["date", "div", "name", "competition"])


def parse_fbref(df: pd.DataFrame) -> pd.DataFrame:
    """FBref writes 'Arsenal eng' at home and 'eng Arsenal' away."""
    df = df[df["HomeGoals"].notna()]
    home = df["Home"].str.rsplit(" ", n=1, expand=True)
    away = df["Away"].str.split(" ", n=1, expand=True)
    both = pd.concat(
        [
            pd.DataFrame({"code": home[1], "name": home[0], "date": df["Date"]}),
            pd.DataFrame({"code": away[0], "name": away[1], "date": df["Date"]}),
        ]
    ).assign(competition=pd.concat([df["Competition_Name"]] * 2).to_numpy())
    both = both[both["code"].isin(FBREF_CODES)]
    return pd.DataFrame(
        {
            "date": pd.to_datetime(both["date"]),
            "div": both["code"].map(FBREF_CODES),
            "name": both["name"],
            "competition": both["competition"].str.replace("Europa Conference", "Conference"),
        }
    ).reset_index(drop=True)


def season_of(dates: pd.Series) -> pd.Series:
    start = dates.dt.year - (dates.dt.month < 7)
    return (start % 100).map("{:02d}".format) + ((start + 1) % 100).map("{:02d}".format)


def _competition(page: str) -> str:
    for key, comp in (("Conference", COMPETITIONS[2]), ("Champions", COMPETITIONS[0])):
        if key in page:
            return comp
    return COMPETITIONS[1]


def raw_matches(root: Path = DEFAULT_ROOT) -> pd.DataFrame:
    """Every big-5 side's European match from both sources, before choosing per season."""
    parts = []
    for name in FBREF_FILES:
        path = snapshots.latest_snapshot(Path(root) / "fbref" / f"comp={name}", ".rds")
        if path is not None:
            df = next(iter(pyreadr.read_r(path).values()))
            parts.append(parse_fbref(df).assign(source="fbref", phase="main"))
    for season_dir in sorted((Path(root) / "wikipedia").glob("season=*")):
        for page_dir in sorted(season_dir.glob("page=*")):
            path = snapshots.latest_snapshot(page_dir, ".json")
            text = json.loads(path.read_bytes())["parse"]["wikitext"]
            phase = "qualifying" if "qualifying" in page_dir.name else "main"
            parts.append(
                parse_wiki(text, _competition(page_dir.name)).assign(
                    source="wikipedia", phase=phase
                )
            )
    out = pd.concat(parts, ignore_index=True)
    out["date"] = out["date"].astype("datetime64[us]")
    out["season"] = season_of(out["date"])
    return out


def read_names(path: Path = NAMES_CSV) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str)


def european_matches(raw: pd.DataFrame, names: pd.DataFrame) -> pd.DataFrame:
    """One source per season, names mapped to Football-Data spelling, one row per team-date."""
    use = raw[
        ((raw["source"] == "fbref") & (raw["season"] <= FBREF_LAST_SEASON))
        | ((raw["source"] == "wikipedia") & (raw["season"] > FBREF_LAST_SEASON))
        | ((raw["source"] == "wikipedia") & (raw["phase"] == "qualifying"))
    ]
    use = use[use["date"] >= "2014-07-01"]  # the FBref copy goes back to 1990
    mapped = use.merge(names, on=["source", "div", "name"], how="left", validate="many_to_one")
    missing = mapped.loc[mapped["team"].isna(), ["source", "div", "name"]].drop_duplicates()
    if len(missing):
        raise ValueError(f"European team names without a mapping:\n{missing.to_string()}")
    out = mapped[["div", "team", "date", "season", "competition", "source"]]
    return out.drop_duplicates(["div", "team", "date"]).sort_values(["date", "div", "team"])


def compare_overlap(raw: pd.DataFrame, names: pd.DataFrame) -> dict[str, int]:
    """Where both sources cover the same months (2024/25 until Feb 2025), do they agree?"""
    r = raw.merge(names, on=["source", "div", "name"], how="inner")
    r = r[(r["season"] == "2425") & (r["date"] <= "2025-02-20")]
    keys = {s: set(zip(g["team"], g["date"], strict=True)) for s, g in r.groupby("source")}
    fb, wk = keys.get("fbref", set()), keys.get("wikipedia", set())
    return {"both": len(fb & wk), "fbref_only": len(fb - wk), "wikipedia_only": len(wk - fb)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args(argv)
    if not args.skip_download:
        for source, item, status in download_all(args.root):
            print(f"{source:9} {status:9} {item}")
    raw = raw_matches(args.root)
    names = read_names()
    out = european_matches(raw, names)
    DEFAULT_OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(DEFAULT_OUT, index=False)
    print(f"wrote {DEFAULT_OUT}: {len(out):,} team-matches")
    print("overlap check (2024/25 to Feb 2025):", compare_overlap(raw, names))
    print(out.groupby("season").size().to_string())


if __name__ == "__main__":
    main()
