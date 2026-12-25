#!/usr/bin/env python3
"""Paced public Kalshi REST pull for the non-weather / sports market scout.

Hard pacing: >= 1.05 s between requests, one request at a time, hard cap on
total requests. Public unauthenticated endpoints only. Raw pages are cached
under data/nonweather_scout/ (never committed).
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://api.elections.kalshi.com/trade-api/v2"
OUT = Path(__file__).resolve().parents[1] / "data" / "nonweather_scout"
MIN_GAP = 1.15
MAX_CALLS = 120
_last = [0.0]
_calls = [0]
_log = OUT / "request_log.jsonl"


def get(path: str, params: dict | None = None) -> dict:
    if _calls[0] >= MAX_CALLS:
        raise SystemExit(f"call budget {MAX_CALLS} exhausted")
    wait = MIN_GAP - (time.monotonic() - _last[0])
    if wait > 0:
        time.sleep(wait)
    url = BASE + path + ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "research-scout"})
    status = None
    for attempt in range(3):
        _last[0] = time.monotonic()
        _calls[0] += 1
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                status = r.status
                body = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            status = e.code
            with open(_log, "a") as f:
                f.write(json.dumps({"t": time.time(), "path": path, "status": status}) + "\n")
            if status == 429:
                time.sleep(5.0 * (attempt + 1))
                continue
            raise
    with open(_log, "a") as f:
        f.write(json.dumps({"t": time.time(), "path": path, "status": status}) + "\n")
    return body


def pull_open_markets() -> None:
    cursor = ""
    page = 0
    total = 0
    while True:
        params = {"status": "open", "limit": 1000, "mve_filter": "exclude"}
        if cursor:
            params["cursor"] = cursor
        d = get("/markets", params)
        (OUT / f"open_markets_p{page:03d}.json").write_text(json.dumps(d))
        n = len(d.get("markets", []))
        total += n
        cursor = d.get("cursor") or ""
        print(f"page {page}: {n} markets (total {total}) calls={_calls[0]}", flush=True)
        page += 1
        if not cursor or n == 0:
            break
    print("DONE pages", page, "markets", total, "calls", _calls[0])


def pull_orderbooks(tickers: list[str]) -> None:
    res = {}
    for t in tickers:
        res[t] = {"fetched_at": time.time(), "book": get(f"/markets/{t}/orderbook")}
        print("book", t, "calls", _calls[0], flush=True)
    (OUT / "orderbooks.json").write_text(json.dumps(res))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "markets":
        pull_open_markets()
    elif cmd == "books":
        pull_orderbooks(sys.argv[2:])
    elif cmd == "get":
        name = sys.argv[2]
        d = get(sys.argv[3], dict(a.split("=", 1) for a in sys.argv[4:]))
        (OUT / name).write_text(json.dumps(d))
        print("saved", name, "calls", _calls[0])
