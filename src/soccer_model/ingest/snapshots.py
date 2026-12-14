"""Immutable raw-file snapshots shared by every source.

A snapshot directory holds one file per version, named by the UTC date it was downloaded
(YYYY-MM-DD.<ext>), so names sort chronologically. Files are never overwritten: a new one
is written only when the content differs from the latest; at most one per day.
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

SaveStatus = Literal["new", "unchanged", "exists_today"]
USER_AGENT = "soccer-market-model/0.1 (research project)"


class _Response(Protocol):
    content: bytes

    def raise_for_status(self) -> None: ...


class HttpGetter(Protocol):
    """Anything with requests.Session's `get`; lets tests pass a fake without the network."""

    def get(self, url: str, *, timeout: float) -> _Response: ...


def make_session() -> HttpGetter:
    import requests

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    return session


def fetch(url: str, session: HttpGetter, timeout: float = 60.0) -> bytes:
    """Return the bytes at `url`. Raises on HTTP errors."""
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    return response.content


def utc_now() -> datetime:
    return datetime.now(UTC)


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def list_snapshots(directory: Path, suffix: str) -> list[Path]:
    """All snapshots in `directory`, oldest first."""
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(directory.glob(f"????-??-??{suffix}"))


def latest_snapshot(directory: Path, suffix: str, as_of: str | None = None) -> Path | None:
    """Newest snapshot on or before `as_of` (ISO date, inclusive), or newest overall."""
    snapshots = list_snapshots(directory, suffix)
    if as_of is not None:
        snapshots = [p for p in snapshots if p.name[:10] <= as_of]
    return snapshots[-1] if snapshots else None


def write_atomic(path: Path, content: bytes) -> None:
    """Write via a temp file and rename, so a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(content)
    tmp.rename(path)


def save_snapshot(
    content: bytes, directory: Path, day: str, suffix: str
) -> tuple[SaveStatus, Path]:
    """Store `content` as `directory/<day><suffix>` unless that duplicates or overwrites.

    Returns (status, path):
      - "exists_today": a snapshot for `day` already exists; nothing written.
      - "unchanged": identical to the latest snapshot; nothing written (path = that snapshot).
      - "new": written.
    """
    target = Path(directory) / f"{day}{suffix}"
    if target.exists():
        return "exists_today", target

    latest = latest_snapshot(directory, suffix)
    if latest is not None and sha256(latest.read_bytes()) == sha256(content):
        return "unchanged", latest

    write_atomic(target, content)
    return "new", target


def append_manifest(path: Path, fields: Sequence[str], row: dict[str, object]) -> None:
    """Append one row to a CSV log, writing the header the first time."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        if is_new:
            writer.writeheader()
        writer.writerow(row)
