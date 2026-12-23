#!/usr/bin/env python3
"""Safely gzip closed daily WebSocket L2 tape files (idempotent, nightly-safe).

Compresses uncompressed *.jsonl files under data/ws_l2_tape/<YYYY-MM-DD>/ only when ALL hold:
  * the directory date is strictly older than today in America/New_York (ws_recorder rollover tz),
  * the file is not held open by any process (checked with lsof before and again right before removal),
  * no <file>.gz already exists.
Each file is written to <file>.gz.tmp by `nice -n 10 gzip`, verified with `gzip -t`, atomically renamed
to <file>.gz, and only then is the original removed. Never touches the active day's files, never signals
any process. Prints one JSON summary.

Usage: python research/compress_closed_ws_tape.py [--dry-run] [--root DIR] [--today YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ROOT = os.path.join(os.environ.get("SPORTS_DATA_DIR", os.path.join(REPO, "data")), "ws_l2_tape")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TAPE_NAMES = ("raw_events.jsonl", "l2_tob_and_trades.jsonl")


def free_gib(path: str) -> float:
    return round(shutil.disk_usage(path).free / 2**30, 2)


def open_paths(paths: list[str]) -> set[str]:
    """Return the subset of paths currently open by any process, via lsof. Fails closed."""
    if not paths:
        return set()
    p = subprocess.run(["lsof", "-F", "n", "--"] + paths, capture_output=True, text=True)
    # lsof exit 1 just means none of the files are open; other codes are errors.
    if p.returncode not in (0, 1):
        raise RuntimeError(f"lsof failed rc={p.returncode}: {p.stderr.strip()[:200]}")
    found = {ln[1:] for ln in p.stdout.splitlines() if ln.startswith("n")}
    real = {os.path.realpath(x) for x in found}
    return {x for x in paths if x in found or os.path.realpath(x) in real}


def recorder_health(root: str) -> dict:
    out: dict = {}
    ps = subprocess.run(["pgrep", "-f", "sports.shadow.ws_recorder"], capture_output=True, text=True)
    pids = [int(x) for x in ps.stdout.split()]
    out["ws_recorder_pids"] = pids
    out["ws_recorder_alive"] = bool(pids)
    try:
        with open(os.path.join(root, "status.json")) as fh:
            s = json.load(fh)
        for k in ("pid", "connected", "updated_at_et", "subscribed_tickers", "valid_books", "seq_gaps",
                  "reconnects", "disk_mode", "free_disk_gib", "raw_dropped_disk_guard",
                  "norm_dropped_disk_guard", "write_errors"):
            out[k] = s.get(k)
        upd = s.get("updated_at_et")
        if upd:
            age = (dt.datetime.now(ET) - dt.datetime.fromisoformat(upd)).total_seconds()
            out["status_age_s"] = round(age, 1)
    except Exception as e:
        out["status_error"] = repr(e)
    return out


def compress_one(src: str) -> dict:
    gz = src + ".gz"
    tmp = src + ".gz.tmp"
    before = os.path.getsize(src)
    rec = {"file": src, "before_bytes": before}
    if os.path.exists(tmp):
        os.remove(tmp)
    with open(tmp, "wb") as fo:
        r = subprocess.run(["nice", "-n", "10", "gzip", "-6", "-c", src], stdout=fo, stderr=subprocess.PIPE)
    if r.returncode != 0:
        rec.update(status="error_gzip", error=r.stderr.decode()[:300])
        if os.path.exists(tmp):
            os.remove(tmp)
        return rec
    t = subprocess.run(["gzip", "-t", tmp], capture_output=True)
    if t.returncode != 0:
        rec.update(status="error_gzip_test", error=t.stderr.decode()[:300])
        os.remove(tmp)
        return rec
    if os.path.exists(gz):
        rec.update(status="skipped_gz_appeared")
        os.remove(tmp)
        return rec
    os.replace(tmp, gz)
    # Re-check handles and size right before removing the original.
    if src in open_paths([src]):
        rec.update(status="kept_original_became_open", after_bytes=os.path.getsize(gz))
        return rec
    if os.path.getsize(src) != before:
        rec.update(status="kept_original_grew", after_bytes=os.path.getsize(gz))
        return rec
    os.remove(src)
    after = os.path.getsize(gz)
    rec.update(status="compressed", after_bytes=after, freed_bytes=before - after,
               ratio=round(before / after, 2) if after else None)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="list candidates, compress nothing")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--today", default=None, help="override ET today (testing only; must not be after real ET today)")
    a = ap.parse_args()

    root = os.path.abspath(a.root)
    real_today = dt.datetime.now(ET).date().isoformat()
    today = a.today or real_today
    if today > real_today:
        print(json.dumps({"error": "--today may not be later than real ET today"}))
        return 2

    summary: dict = {
        "ran_at_et": dt.datetime.now(ET).isoformat(timespec="seconds"),
        "rollover_tz": "America/New_York",
        "today_et": today,
        "dry_run": a.dry_run,
        "root": root,
        "free_disk_gib_before": free_gib(root),
    }
    candidates, skipped = [], []
    for date in sorted(os.listdir(root)):
        d = os.path.join(root, date)
        if not os.path.isdir(d) or not DATE_RE.match(date):
            continue
        for name in sorted(os.listdir(d)):
            if not name.endswith(".jsonl"):
                continue
            f = os.path.join(d, name)
            if date >= today:
                skipped.append({"file": f, "reason": "active_or_future_date"})
            elif os.path.exists(f + ".gz"):
                skipped.append({"file": f, "reason": "gz_already_exists"})
            else:
                candidates.append(f)

    try:
        opened = open_paths(candidates)
    except Exception as e:
        summary.update(error=str(e), ws_recorder=recorder_health(root))
        print(json.dumps(summary, indent=1))
        return 1
    todo = []
    for f in candidates:
        if f in opened:
            skipped.append({"file": f, "reason": "open_in_lsof"})
        else:
            todo.append(f)

    results = []
    if a.dry_run:
        results = [{"file": f, "status": "would_compress", "before_bytes": os.path.getsize(f)} for f in todo]
    else:
        for f in todo:
            results.append(compress_one(f))

    freed = sum(r.get("freed_bytes", 0) for r in results if r.get("status") == "compressed")
    summary.update(
        files_to_compress=len(todo),
        files_compressed=sum(1 for r in results if r.get("status") == "compressed"),
        mb_freed=round(freed / 1e6, 1),
        results=results,
        skipped=skipped,
        free_disk_gib_after=free_gib(root),
        ws_recorder=recorder_health(root),
    )
    print(json.dumps(summary, indent=1))
    return 0 if all(r.get("status") in ("compressed", "would_compress") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
