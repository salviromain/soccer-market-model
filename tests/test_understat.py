"""Offline tests for the Understat xG ingest."""

import gzip
import json

import pandas as pd
import pytest

from soccer_model.ingest import understat as us


def shot(match_id, h_a, xg, situation="OpenPlay", league="EPL", season=2014):
    return {
        "match_id": float(match_id),
        "h_a": h_a,
        "xG": xg,
        "situation": situation,
        "league": league,
        "season": float(season),
        "date": "2014-08-16 12:45:00",
        "home_team": "Manchester United",
        "away_team": "Swansea",
        "home_goals": 1.0,
        "away_goals": 2.0,
    }


def test_shots_to_matches_sums_xg_and_drops_penalties_from_npxg():
    shots = pd.DataFrame(
        [
            shot(1, "h", 0.3),
            shot(1, "h", 0.76, situation="Penalty"),
            shot(1, "a", 0.2),
            shot(1, "a", 0.1),
        ]
    )
    m = us.shots_to_matches(shots, "EPL").iloc[0]
    assert (m["div"], m.season, m.understat_id) == ("E0", "1415", "1")
    assert m.home_xg == pytest.approx(1.06)
    assert m.home_npxg == pytest.approx(0.3)
    assert (m.away_xg, m.away_npxg) == (pytest.approx(0.3), pytest.approx(0.3))
    assert (m.home_goals, m.away_goals) == (1, 2)


def test_side_without_shots_gets_zero_xg():
    m = us.shots_to_matches(pd.DataFrame([shot(7, "h", 0.5)]), "EPL").iloc[0]
    assert (m.away_xg, m.away_npxg) == (0.0, 0.0)


def test_2022_format_side_in_home_away_and_league_spelled_with_space():
    # From 2022/23 the files leave h_a empty, use home_away, and write "La liga".
    rows = [
        shot(9, None, 0.4, league="La liga", season=2022),
        shot(9, None, 0.2, league="La liga", season=2022),
    ]
    df = pd.DataFrame(rows).assign(home_away=["h", "a"])
    m = us.shots_to_matches(df, "La_liga").iloc[0]
    assert (m.league, m["div"], m.season) == ("La_liga", "SP1", "2223")
    assert (m.home_xg, m.away_xg) == (pytest.approx(0.4), pytest.approx(0.2))


def test_match_with_zero_total_xg_is_missing_not_zero():
    m = us.shots_to_matches(pd.DataFrame([shot(3, "h", 0.0), shot(3, "a", 0.0)]), "EPL").iloc[0]
    assert pd.isna(m.home_xg) and pd.isna(m.away_npxg)


def test_shot_without_side_is_an_error():
    df = pd.DataFrame([shot(9, None, 0.4)]).assign(home_away=[None])
    with pytest.raises(ValueError, match="without a home/away side"):
        us.shots_to_matches(df, "EPL")


def league_data(results=True):
    return {
        "teams": {
            "1": {"title": "Arsenal", "history": [{"date": "2026-08-21 19:00:00", "npxG": 1.1}]},
            "2": {"title": "Coventry", "history": [{"date": "2026-08-21 19:00:00", "npxG": 0.5}]},
        },
        "dates": [
            {
                "id": "100",
                "isResult": results,
                "datetime": "2026-08-21 19:00:00",
                "h": {"id": "1", "title": "Arsenal"},
                "a": {"id": "2", "title": "Coventry"},
                "goals": {"h": "3", "a": "0"},
                "xG": {"h": "1.85", "a": "0.56"},
            },
            {
                "id": "101",
                "isResult": False,
                "datetime": "2026-08-28 19:00:00",
                "h": {"id": "2", "title": "Coventry"},
                "a": {"id": "1", "title": "Arsenal"},
                "goals": {"h": None, "a": None},
                "xG": {"h": None, "a": None},
            },
        ],
        "players": [],
    }


def test_archive_to_matches_keeps_finished_matches_and_joins_npxg():
    df = us.archive_to_matches(league_data(), "EPL", 2026)
    assert len(df) == 1
    m = df.iloc[0]
    assert (m.season, m.home_team, m.home_xg, m.home_npxg, m.away_npxg) == (
        "2627",
        "Arsenal",
        1.85,
        1.1,
        0.5,
    )
    assert m.xg_source == "archive"


def test_xg_matches_uses_one_source_per_league_season(tmp_path, monkeypatch):
    # Shots: 2 matches in 2025/26. Archive: 1 match in 2025/26 -> shots win on count.
    shots = pd.DataFrame([shot(1, "h", 0.3, season=2025), shot(2, "h", 0.4, season=2025)])
    monkeypatch.setattr(us, "read_shots", lambda path: shots)
    shots_file = us.shots_dir(tmp_path, "EPL") / "2026-12-14.rds"
    shots_file.parent.mkdir(parents=True)
    shots_file.write_bytes(b"stub")
    capture = us.ArchiveCapture("EPL", 2025, "20260807140724", "EPL/2025")
    monkeypatch.setattr(us, "ARCHIVE_CAPTURES", [capture])
    path = us.archive_path(tmp_path, capture)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(league_data()))

    xg = us.xg_matches(tmp_path)
    assert set(xg.xg_source) == {"shots"}
    assert len(xg) == 2


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass


class FakeSession:
    def __init__(self, body):
        self.body = body
        self.calls = []

    def get(self, url, *, timeout):
        self.calls.append(url)
        return FakeResponse(self.body(url))


def fake_body(url):
    if url.endswith(".rds"):
        return b"rds bytes"
    return gzip.compress(json.dumps(league_data()).encode())


def test_download_then_second_run_makes_no_requests(tmp_path):
    session = FakeSession(fake_body)
    first = list(us.download_all(tmp_path, session=session, delay=0))
    assert len(session.calls) == len(us.SHOT_FILES) + len(us.ARCHIVE_CAPTURES)
    assert {status for *_, status, _ in first} == {"new"}
    saved = us.archive_path(tmp_path, us.ARCHIVE_CAPTURES[0])
    assert json.loads(saved.read_bytes())["dates"][0]["id"] == "100"  # stored decompressed

    session.calls.clear()
    second = list(us.download_all(tmp_path, session=session, delay=0))
    assert session.calls == []
    assert {status for *_, status, _ in second} == {"cached"}


def test_archive_error_page_is_not_stored(tmp_path):
    session = FakeSession(lambda url: b"rds" if url.endswith(".rds") else b"<html>down</html>")
    with pytest.raises(ValueError):
        list(us.download_all(tmp_path, session=session, delay=0))
    assert not us.archive_path(tmp_path, us.ARCHIVE_CAPTURES[0]).exists()


def test_render_coverage_marks_gaps():
    xg = pd.DataFrame(
        {
            "season": ["2526"] * 2,
            "div": ["E0", "E0"],
            "understat_id": ["1", "2"],
            "home_xg": [1.2, 0.8],
            "xg_source": ["archive", "archive"],
        }
    )
    expected = pd.DataFrame({"season": ["2526", "2526"], "div": ["E0", "F1"], "matches": [2, 306]})
    md = us.render_coverage(xg, expected)
    assert "| 2025/26 | 2 / 2 (A) | **0 / 306** |" in md
