#!/usr/bin/env python3
"""Shared read-only helpers for the WebSocket L2 tape (multi-day, .jsonl and .jsonl.gz).

Used by research/sim_l2_book_walk.py and research/stress_ws_depth.py. Never writes, never
touches the recorder. Tape layout: data/ws_l2_tape/<YYYY-MM-DD>/raw_events.jsonl[.gz], where the
directory date is the America/New_York calendar date (ws_recorder rolls files at ET midnight).

Day files are contiguous: the first line of day D+1 carries seq = last seq of day D + 1, and day
D+1 starts with deltas (no fresh snapshots). So replaying a day other than the first recorded day
requires replaying the preceding day files first to rebuild book state ("warmup").
"""
from __future__ import annotations

import datetime as dt
import gzip
import io
import re
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
RAW_STEM = "raw_events.jsonl"


def today_et() -> dt.date:
    return dt.datetime.now(ET).date()


def resolve_raw(tape_root: Path, day: dt.date) -> Path | None:
    """Prefer raw_events.jsonl.gz; fall back to raw_events.jsonl. None if neither exists."""
    d = Path(tape_root) / day.isoformat()
    gz = d / (RAW_STEM + ".gz")
    plain = d / RAW_STEM
    if gz.exists():
        return gz
    if plain.exists():
        return plain
    return None


def available_days(tape_root: Path) -> list[dt.date]:
    out = []
    root = Path(tape_root)
    if not root.exists():
        return out
    for p in sorted(root.iterdir()):
        if p.is_dir() and DATE_RE.match(p.name):
            day = dt.date.fromisoformat(p.name)
            if resolve_raw(root, day) is not None:
                out.append(day)
    return out


def is_closed(day: dt.date, today: dt.date | None = None) -> bool:
    """A day file is closed once its ET date is strictly before today (ET)."""
    return day < (today or today_et())


def parse_dates(spec: str) -> list[dt.date]:
    days = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if not DATE_RE.match(tok):
            raise ValueError(f"bad date {tok!r}; expected YYYY-MM-DD")
        days.append(dt.date.fromisoformat(tok))
    return sorted(set(days))


def select_days(tape_root: Path, dates: str | None, scan_closed: bool, include_open: bool,
                default: list[dt.date]) -> tuple[list[dt.date], list[str]]:
    """Return (analysis days, notes)."""
    notes: list[str] = []
    today = today_et()
    if scan_closed:
        days = [d for d in available_days(tape_root) if is_closed(d, today) or include_open]
        skipped = [d for d in available_days(tape_root) if not is_closed(d, today) and not include_open]
        if skipped:
            notes.append("skipped still-open day(s): " + ",".join(d.isoformat() for d in skipped))
    elif dates:
        days = parse_dates(dates)
        for d in days:
            if not is_closed(d, today) and not include_open:
                notes.append(f"{d.isoformat()} is the still-open active day (partial tape); included because explicitly requested")
    else:
        days = list(default)
    missing = [d for d in days if resolve_raw(tape_root, d) is None]
    if missing:
        raise FileNotFoundError("no raw tape for: " + ",".join(d.isoformat() for d in missing))
    if not days:
        raise FileNotFoundError("no tape days selected")
    return sorted(days), notes


def plan_replay(tape_root: Path, days: list[dt.date]) -> tuple[list[tuple[dt.date, Path]], list[dt.date]]:
    """Files to replay in order: warmup day files (recorded days before the first analysis day,
    needed to rebuild books) followed by every recorded day from the first to the last analysis day
    (so book state stays continuous across gaps). Returns ([(day, path)], warmup_days)."""
    avail = available_days(tape_root)
    first, last = min(days), max(days)
    warm = [d for d in avail if d < first]
    span = [d for d in avail if first <= d <= last]
    plan = [(d, resolve_raw(tape_root, d)) for d in warm + span]
    return plan, warm


def open_text(path: Path):
    # Detect gzip by magic bytes, so .jsonl.gz and plain .jsonl both work regardless of name.
    with open(path, "rb") as fh:
        magic = fh.read(2)
    if magic == b"\x1f\x8b":
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def iter_lines(plan: list[tuple[dt.date, Path]]):
    """Yield (day, line) across the replay plan in chronological order."""
    for day, path in plan:
        with open_text(path) as f:
            for line in f:
                yield day, line


def same_day_tag(day: dt.date) -> str:
    """Kalshi ticker date token, e.g. 2026-12-21 -> '26DEC21'."""
    return day.strftime("%y%b%d").upper()


def next_day_tag(day: dt.date) -> str:
    return same_day_tag(day + dt.timedelta(days=1))
