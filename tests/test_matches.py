"""Match table: unit tests on small frames, plus integrity tests on the real data (skipped
when data/raw has not been downloaded, e.g. in CI)."""

from pathlib import Path

import pandas as pd
import pytest

from soccer_model.ingest import matches as mt
from soccer_model.ingest import understat as us
from soccer_model.ingest.football_data import DEFAULT_ROOT as FD_ROOT

# --- Unit ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"), [("16/08/14", "2014-08-16"), ("04/05/2019", "2019-05-04")]
)
def test_parse_date_handles_both_formats(raw, expected):
    assert mt.parse_date(raw) == pd.Timestamp(expected)


def raw_fd(**extra):
    row = {
        "Div": "E0",
        "season": "1415",
        "Date": "16/08/14",
        "HomeTeam": "Man United ",
        "AwayTeam": "Swansea",
        "FTR": "A",
        "FTHG": "1",
        "FTAG": "2",
        "snapshot": "2026-12-10",
    }
    row.update(extra)
    return pd.DataFrame([row])


def test_clean_uses_old_best_price_columns_when_new_ones_are_absent():
    out = mt.clean_football_data(raw_fd(BbMxH="1.9", BbMxD="3.6", BbMxA="4.5")).iloc[0]
    assert (out.best_pre_h, out.best_pre_d, out.best_pre_a) == (1.9, 3.6, 4.5)
    assert out.home_team == "Man United"  # whitespace stripped
    assert pd.isna(out.pin_close_h)  # column absent from this file


def test_clean_prefers_new_best_price_columns():
    out = mt.clean_football_data(raw_fd(MaxH="2.0", BbMxH="1.9")).iloc[0]
    assert out.best_pre_h == 2.0


def test_exclude_reason_boundaries():
    df = pd.DataFrame(
        {
            "div": ["E0", "E0", "E0", "F1"],
            "season": ["1920", "1920", "2122", "1617"],
            "date": pd.to_datetime(["2020-02-29", "2020-03-01", "2021-08-14", "2017-04-16"]),
            "home_team": ["A", "A", "A", "Bastia"],
            "away_team": ["B", "B", "B", "Lyon"],
        }
    )
    assert mt.exclude_reason(df).tolist() == [pd.NA, "no_crowd", pd.NA, "awarded"]


def fd_rows(rows):
    return pd.DataFrame(
        rows,
        columns=["div", "season", "home_team", "away_team", "home_goals", "away_goals", "date"],
    )


def xg_rows(rows):
    df = pd.DataFrame(
        rows,
        columns=[
            "div",
            "season",
            "home_team",
            "away_team",
            "home_goals",
            "away_goals",
            "understat_id",
        ],
    )
    return df.assign(
        kickoff=pd.Timestamp("2014-09-14"),
        home_xg=1.0,
        away_xg=1.0,
        home_npxg=1.0,
        away_npxg=1.0,
        xg_source="shots",
    )


def test_build_matches_picks_the_understat_name_used_that_season():
    fd = fd_rows(
        [
            ("I1", "1415", "Parma", "Milan", 4, 5, pd.Timestamp("2014-09-14")),
            ("I1", "1819", "Parma", "Milan", 2, 1, pd.Timestamp("2018-09-14")),
        ]
    )
    xg = xg_rows(
        [
            ("I1", "1415", "Parma", "AC Milan", 4, 5, "1"),
            ("I1", "1819", "Parma Calcio 1913", "AC Milan", 2, 1, "2"),
        ]
    )
    names = pd.DataFrame(
        {
            "div": ["I1"] * 3,
            "fd_name": ["Parma", "Parma", "Milan"],
            "understat_name": ["Parma", "Parma Calcio 1913", "AC Milan"],
        }
    )
    out = mt.build_matches(fd, xg, names)
    assert out.understat_id.tolist() == ["1", "2"]
    assert out.match_id.tolist() == ["I1-1415-parma-milan", "I1-1819-parma-milan"]


def test_build_matches_fails_on_unknown_team():
    fd = fd_rows([("E0", "1415", "Newco", "Arsenal", 1, 0, pd.Timestamp("2014-09-14"))])
    names = pd.DataFrame({"div": ["E0"], "fd_name": ["Arsenal"], "understat_name": ["Arsenal"]})
    with pytest.raises(ValueError, match="Newco"):
        mt.build_matches(fd, xg_rows([]), names)


# --- Integrity on the real data -----------------------------------------------------

has_data = Path(FD_ROOT).exists() and Path(us.DEFAULT_ROOT).exists()
real = pytest.mark.skipif(not has_data, reason="raw data not downloaded")


@pytest.fixture(scope="module")
def built():
    fd = mt.clean_football_data(mt.read_football_data())
    xg = us.xg_matches()
    xg = xg[xg["season"].isin(set(fd["season"]))]
    return fd, xg, mt.build_matches(fd, xg, mt.load_team_names())


@real
def test_every_football_data_match_has_exactly_one_row(built):
    fd, _, m = built
    assert len(m) == len(fd)
    assert m["match_id"].is_unique


@real
def test_every_understat_match_joins(built):
    _, xg, m = built
    missing = set(xg["understat_id"]) - set(m["understat_id"].dropna())
    assert not missing, f"{len(missing)} Understat matches did not join"


@real
def test_joined_scores_agree_except_awarded(built):
    _, _, m = built
    j = m[m["understat_id"].notna() & (m["exclude_reason"] != "awarded").fillna(True)]
    bad = j[(j["home_goals"] != j["us_home_goals"]) | (j["away_goals"] != j["us_away_goals"])]
    assert bad.empty, bad[["match_id", "home_goals", "away_goals", "us_home_goals"]]


@real
def test_every_awarded_match_exists(built):
    _, _, m = built
    assert (m["exclude_reason"] == "awarded").sum() == len(mt.AWARDED)


@real
def test_team_names_are_one_to_one_within_each_league():
    names = mt.load_team_names()
    assert not names.duplicated(["div", "understat_name"]).any()
