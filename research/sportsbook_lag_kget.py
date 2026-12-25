#!/usr/bin/env python3
"""Paced public Kalshi GET helper for the sportsbook-lag falsification.
>= 1.7 s between requests (shared across invocations via a stamp file), global cap of 75 calls
persisted in data/sportsbook_lag/call_count.json. Public unauthenticated endpoints only."""
import json, sys, time, urllib.parse, urllib.request, urllib.error
from pathlib import Path
D = Path(__file__).resolve().parent
CNT = D / "call_count.json"
STAMP = D / "last_call.txt"
GAP = 1.7
CAP = 75
BASE = "https://api.elections.kalshi.com/trade-api/v2"

def calls():
    return json.loads(CNT.read_text())["n"] if CNT.exists() else 0

def get(path, params=None):
    n = calls()
    if n >= CAP:
        raise SystemExit("call cap reached")
    if STAMP.exists():
        w = GAP - (time.time() - float(STAMP.read_text()))
        if w > 0:
            time.sleep(w)
    url = BASE + path + ("?" + urllib.parse.urlencode(params) if params else "")
    for attempt in range(3):
        STAMP.write_text(str(time.time()))
        n += 1
        CNT.write_text(json.dumps({"n": n}))
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "research"})
            with urllib.request.urlopen(req, timeout=90) as r:
                body = json.loads(r.read())
            with open(D / "request_log.jsonl", "a") as f:
                f.write(json.dumps({"t": time.time(), "path": path, "params": params, "status": 200, "n": n}) + "\n")
            return body
        except urllib.error.HTTPError as e:
            with open(D / "request_log.jsonl", "a") as f:
                f.write(json.dumps({"t": time.time(), "path": path, "params": params, "status": e.code, "n": n}) + "\n")
            if e.code == 429:
                time.sleep(6.0 * (attempt + 1))
                if n >= CAP:
                    raise SystemExit("call cap reached")
                continue
            raise
    raise SystemExit("429 retries exhausted")

if __name__ == "__main__":
    out = sys.argv[1]
    path = sys.argv[2]
    params = dict(a.split("=", 1) for a in sys.argv[3:])
    d = get(path, params)
    (D / out).write_text(json.dumps(d))
    keys = {k: (len(v) if isinstance(v, list) else v) for k, v in d.items()} if isinstance(d, dict) else len(d)
    print("saved", out, keys, "calls", calls())
