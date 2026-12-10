"""Coverage table on tiny hand-made snapshots."""

import pytest

from soccer_model.ingest import coverage
from soccer_model.ingest.football_data import snapshot_path

PIN = "Pinnacle closing 1X2 (benchmark to Jan 2026)"
PIN_OU = "Pinnacle closing O/U 2.5"
BEST = "Best price pre-closing 1X2 (bet price)"


def write(root, season, div, day, text):
    path = snapshot_path(root, season, div, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def root(tmp_path):
    # 2014/15: Pinnacle 1X2 for 1 of 2 matches, old best-price columns, no O/U, a blank row.
    write(
        tmp_path,
        "1415",
        "E0",
        "2026-12-10",
        "Div,HomeTeam,AwayTeam,PSCH,PSCD,PSCA,BbMxH,BbMxD,BbMxA\n"
        "E0,Arsenal,Chelsea,2.1,3.4,3.5,2.2,3.5,3.6\n"
        "E0,Leeds,Everton,,,,2.0,3.3,3.9\n"
        ",,,,,,,,\n",
    )
    # 2019/20: an old snapshot with no odds, and a newer one with full odds incl. O/U.
    header = "Div,HomeTeam,AwayTeam,PSCH,PSCD,PSCA,PC>2.5,PC<2.5,MaxH,MaxD,MaxA\n"
    write(tmp_path, "1920", "D1", "2026-12-01", header + "D1,Bayern,Koln,,,,,,,,\n")
    write(
        tmp_path,
        "1920",
        "D1",
        "2026-12-10",
        header + "D1,Bayern,Koln,1.2,7,12,1.5,2.6,1.25,7.5,13\n",
    )
    return tmp_path


def row(table, season, div):
    return table.set_index(["season", "div"]).loc[(season, div)]


def test_counts_matches_and_ignores_blank_rows(root):
    t = coverage.coverage_table(root)
    assert row(t, "1415", "E0")["matches"] == 2


def test_shares(root):
    t = coverage.coverage_table(root)
    r = row(t, "1415", "E0")
    assert r[PIN] == 50.0
    assert r[PIN_OU] == 0.0  # columns absent from this file
    assert r[BEST] == 100.0  # old BbMx columns count as the best price


def test_uses_latest_snapshot(root):
    t = coverage.coverage_table(root)
    r = row(t, "1920", "D1")
    assert r["snapshot"] == "2026-12-10"
    assert (r[PIN], r[PIN_OU], r[BEST]) == (100.0, 100.0, 100.0)


def test_as_of_pins_older_snapshot(root):
    t = coverage.coverage_table(root, as_of="2026-12-05")
    r = row(t, "1920", "D1")
    assert r["snapshot"] == "2026-12-01"
    assert r[PIN] == 0.0
    assert ("1415", "E0") not in set(zip(t["season"], t["div"], strict=True))


def test_render_markdown_has_one_section_per_group(root):
    md = coverage.render_markdown(coverage.coverage_table(root))
    for name in coverage.ODDS_GROUPS:
        assert f"## {name}" in md
    assert "| 2014/15 |" in md
