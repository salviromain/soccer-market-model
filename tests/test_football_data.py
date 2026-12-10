"""Offline tests for the Football-Data downloader: no test touches the network."""

import csv
from datetime import UTC, datetime

import pytest

from soccer_model.ingest import football_data as fd

# --- URLs ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "code"), [(2014, "1415"), (2025, "2526"), (1999, "9900"), (2009, "0910")]
)
def test_season_code(start, code):
    assert fd.season_code(start) == code


def test_default_targets_cover_big5_2014_to_2025():
    ts = fd.targets()
    assert len(ts) == 60
    assert len(set(ts)) == 60
    assert {t.div for t in ts} == {"E0", "SP1", "D1", "I1", "F1"}
    assert {t.season for t in ts} == {fd.season_code(y) for y in range(2014, 2026)}


def test_build_url():
    assert fd.build_url("1415", "E0") == "https://www.football-data.co.uk/mmz4281/1415/E0.csv"


@pytest.mark.parametrize(("season", "div"), [("2014", "XX"), ("14/15", "E0"), ("141", "E0")])
def test_build_url_rejects_bad_input(season, div):
    with pytest.raises(ValueError):
        fd.build_url(season, div)


# --- Storage ------------------------------------------------------------------------


def test_snapshot_path_is_hive_layout(tmp_path):
    p = fd.snapshot_path(tmp_path, "1415", "E0", "2026-12-10")
    assert p == tmp_path / "season=1415" / "div=E0" / "2026-12-10.csv"


def test_save_new_then_same_day_is_not_overwritten(tmp_path):
    status, path = fd.save_snapshot(b"v1", tmp_path, "1415", "E0", "2026-12-10")
    assert status == "new"

    status, path2 = fd.save_snapshot(b"v2", tmp_path, "1415", "E0", "2026-12-10")
    assert status == "exists_today"
    assert path2 == path
    assert path.read_bytes() == b"v1"


def test_unchanged_content_is_not_duplicated(tmp_path):
    fd.save_snapshot(b"v1", tmp_path, "1415", "E0", "2026-12-10")
    status, path = fd.save_snapshot(b"v1", tmp_path, "1415", "E0", "2026-12-14")
    assert status == "unchanged"
    assert path.stem == "2026-12-10"
    assert len(fd.list_snapshots(tmp_path, "1415", "E0")) == 1


def test_changed_content_gets_new_snapshot_and_old_one_survives(tmp_path):
    fd.save_snapshot(b"v1", tmp_path, "1415", "E0", "2026-12-10")
    status, _ = fd.save_snapshot(b"v2", tmp_path, "1415", "E0", "2026-12-14")
    assert status == "new"
    old, new = fd.list_snapshots(tmp_path, "1415", "E0")
    assert (old.read_bytes(), new.read_bytes()) == (b"v1", b"v2")


def test_latest_snapshot_as_of(tmp_path):
    for day, content in [("2026-12-01", b"a"), ("2026-12-08", b"b"), ("2026-12-15", b"c")]:
        fd.save_snapshot(content, tmp_path, "2526", "D1", day)

    assert fd.latest_snapshot(tmp_path, "2526", "D1").stem == "2026-12-15"
    assert fd.latest_snapshot(tmp_path, "2526", "D1", as_of="2026-12-08").stem == "2026-12-08"
    assert fd.latest_snapshot(tmp_path, "2526", "D1", as_of="2026-12-10").stem == "2026-12-08"
    assert fd.latest_snapshot(tmp_path, "2526", "D1", as_of="2026-11-30") is None
    assert fd.latest_snapshot(tmp_path, "9900", "D1") is None


# --- Orchestration with a fake session ----------------------------------------------


class FakeResponse:
    def __init__(self, content: bytes, status: int = 200):
        self.content = content
        self.status = status

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")


class FakeSession:
    def __init__(self, pages: dict[str, bytes]):
        self.pages = pages
        self.calls: list[str] = []

    def get(self, url: str, *, timeout: float) -> FakeResponse:
        self.calls.append(url)
        if url not in self.pages:
            return FakeResponse(b"", status=404)
        return FakeResponse(self.pages[url])


NOW = datetime(2026, 12, 10, 23, 30, tzinfo=UTC)


def test_download_all_writes_files_and_manifest(tmp_path):
    ts = fd.targets(["2425", "2526"], ["E0"])
    session = FakeSession({t.url: f"data {t.season}".encode() for t in ts})

    results = list(fd.download_all(tmp_path, ts, session=session, delay=0, now=NOW))

    assert [s for _, s, _ in results] == ["new", "new"]
    assert fd.snapshot_path(tmp_path, "2526", "E0", "2026-12-10").read_bytes() == b"data 2526"
    with (tmp_path / "_manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["status"] for r in rows] == ["new", "new"]
    assert rows[0]["sha256"] == fd.sha256(b"data 2425")


def test_rerun_same_day_makes_no_requests(tmp_path):
    ts = fd.targets(["2526"], ["E0", "D1"])
    session = FakeSession({t.url: b"x" for t in ts})
    list(fd.download_all(tmp_path, ts, session=session, delay=0, now=NOW))

    session.calls.clear()
    results = list(fd.download_all(tmp_path, ts, session=session, delay=0, now=NOW))

    assert session.calls == []
    assert {s for _, s, _ in results} == {"exists_today"}


def test_http_error_raises_and_writes_nothing(tmp_path):
    ts = fd.targets(["2526"], ["E0"])
    with pytest.raises(RuntimeError, match="404"):
        list(fd.download_all(tmp_path, ts, session=FakeSession({}), delay=0, now=NOW))
    assert fd.list_snapshots(tmp_path, "2526", "E0") == []
