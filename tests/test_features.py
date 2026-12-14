from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from soccer_model.features import build as b

MATCHES = Path("data/processed/matches.parquet")
EUROPEAN = Path("data/processed/european_matches.parquet")


def test_goal_multiplier():
    assert b.goal_multiplier(np.array([0, 1, -1, 2, 3, -5])).tolist() == [
        1.0,
        1.0,
        1.0,
        1.5,
        1.75,
        2.0,
    ]


def _tm(rows):
    stats = [f"{s}_{side}" for s in b.STATS for side in ("for", "against")]
    df = pd.DataFrame(rows, columns=["div", "season", "team", "value"])
    for c in stats:
        df[c] = df["value"]
    df["xg_is_proxy"] = 0.0
    return df.drop(columns="value")


def test_form_is_exponentially_weighted_and_excludes_the_match_itself():
    tm = _tm([("E0", "1415", "X", 1.0), ("E0", "1415", "X", 3.0), ("E0", "1415", "X", 5.0)])
    promoted = pd.DataFrame(columns=["div", "season", "team"])
    f = b.form_features(tm, promoted, b.Config(half_lives=(5,)))["goals_for_hl5"].tolist()
    lam = 0.5 ** (1 / 5)
    assert np.isnan(f[0])  # nothing known before the first match
    assert f[1] == pytest.approx(1.0)
    assert f[2] == pytest.approx((lam * 1 + 3) / (lam + 1))


def test_promoted_team_starts_from_the_prior():
    # Season 1: X, Y, Z (Z goes down). Season 2: X, Y, W (W comes up).
    tm = _tm(
        [
            ("E0", "1415", "X", 2.0),
            ("E0", "1415", "Y", 1.0),
            ("E0", "1415", "Z", 0.5),
            ("E0", "1516", "W", 9.0),
            ("E0", "1516", "X", 2.0),
            ("E0", "1516", "Y", 1.0),
        ]
    )
    promoted = pd.DataFrame({"div": ["E0"], "season": ["1516"], "team": ["W"]})
    f = b.form_features(tm, promoted, b.Config(half_lives=(5,)))["goals_for_hl5"]
    # No past promoted team yet: fall back to the relegated team (Z) relative to the rest.
    ratio = 0.5 / np.mean([2.0, 1.0])
    league_avg = np.mean([2.0, 1.0, 0.5])
    assert f.iloc[3] == pytest.approx(ratio * league_avg)
    # X keeps its history across the summer.
    assert f.iloc[4] == pytest.approx(2.0)


def test_rest_counts_european_games():
    tm = pd.DataFrame(
        {
            "div": ["E0", "E0"],
            "team": ["A", "A"],
            "date": pd.to_datetime(["2020-01-04", "2020-01-11"]).astype("datetime64[us]"),
        }
    )
    league = pd.DataFrame(
        {
            "div": ["E0", "E0"],
            "home_team": ["A", "B"],
            "away_team": ["B", "A"],
            "date": pd.to_datetime(["2020-01-04", "2020-01-11"]),
        }
    )
    euro = pd.DataFrame({"div": ["E0"], "team": ["A"], "date": pd.to_datetime(["2020-01-08"])})
    r = b.rest_features(tm, league, euro, b.Config())
    assert r["rest_league_days"].tolist()[1] == 7
    assert r["rest_days"].tolist()[1] == 3
    assert r["europe_since_last"].tolist() == [0.0, 1.0]


@pytest.fixture(scope="module")
def real():
    if not MATCHES.exists():
        pytest.skip("no processed match table")
    m = pd.read_parquet(MATCHES)
    m = m[(m["div"] == "E0") & m["season"].isin(["1415", "1516", "1617", "1718"])].copy()
    eu = pd.read_parquet(EUROPEAN) if EUROPEAN.exists() else None
    if eu is None:
        eu = pd.DataFrame({"div": [], "team": [], "date": pd.to_datetime([])})
    return m, eu[eu["div"] == "E0"] if len(eu) else eu


def test_no_leakage_from_future_matches(real):
    """Change every result and stat from the cutoff on, and add European games after it:
    features of every match up to and including the cutoff date must not move."""
    m, eu = real
    cutoff = pd.Timestamp("2017-01-01")
    base = b.build(m, eu)

    rng = np.random.default_rng(0)
    future = m["date"] >= cutoff
    m2 = m.copy()
    for col in ("home_goals", "away_goals", "home_shots", "away_shots", "home_sot", "away_sot"):
        m2.loc[future, col] = rng.integers(0, 9, future.sum())
    for col in ("home_xg", "away_xg", "home_npxg", "away_npxg"):
        m2.loc[future, col] = rng.uniform(0, 4, future.sum())
    teams = sorted(set(m["home_team"]))
    extra = pd.DataFrame(
        {
            "div": "E0",
            "team": rng.choice(teams, 50),
            "date": cutoff + pd.to_timedelta(rng.integers(0, 300, 50), unit="D"),
        }
    )
    eu2 = pd.concat([eu, extra], ignore_index=True)
    changed = b.build(m2, eu2)

    key = ["match_id", "team"]
    features = [c for c in base.columns if c not in ("goals_for", "goals_against", *key)]
    past_base = base[base["date"] <= cutoff].set_index(key)[features].sort_index()
    past_changed = changed[changed["date"] <= cutoff].set_index(key)[features].sort_index()
    assert len(past_base) > 1000
    pd.testing.assert_frame_equal(past_base, past_changed)
    # And the change did reach later matches, so the test can fail.
    later = base["date"] > cutoff + pd.Timedelta(days=30)
    assert not np.allclose(
        base.loc[later, "xg_for_hl20"].to_numpy(), changed.loc[later, "xg_for_hl20"].to_numpy()
    )


def test_one_row_per_team_per_match(real):
    m, eu = real
    f = b.build(m, eu)
    assert not f.duplicated(["match_id", "team"]).any()
    assert len(f) == 2 * m["exclude_reason"].isna().sum()
    # Every season starts centred on 1500: each team's first rating of the season.
    first = f.sort_values("date").groupby(["season", "team"]).head(1)
    assert first.groupby("season")["elo"].mean().to_numpy() == pytest.approx(1500)
