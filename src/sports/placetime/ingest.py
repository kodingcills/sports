"""Ingest one store of the place-versus-time diagnostic with the frozen research ingest code.

    python -m sports.placetime.ingest clone-cache dev5   # APFS clone of the root HTTP cache (zero copy, read-only source)
    python -m sports.placetime.ingest m1 <store>         # Kalshi markets + hourly candles, IEM obs / CLI / DSM, NODD
    python -m sports.placetime.ingest m3 <store>         # IEM MOS, AIGFS, Kalshi 1-minute candles, decision snapshots
    python -m sports.placetime.ingest drop-cache <store> # delete the store's raw HTTP cache after the store is built

Exactly the calls of ``sports.spatial17.ingest`` (``run_ingest`` + ``run_m3_ingest``) with this store's cities and
windows, inside the store's unlock scope, writing only under ``data/placetime/<store>/``.

Shared-IP safety: Kalshi candle calls at ``SPORTS_KALSHI_CANDLE_RATE`` = 1.3 calls/s with the 350-unit bucket brake.
A monitor thread reads the two live daemons' heartbeat files (never their stores, never a signal) every 5 s, sums
their per-cycle ``requests`` / ``rate_limited``, logs every 5 minutes, and pauses every outgoing request of this
process for 10 minutes when either daemon's 429 share over the last 5 minutes exceeds 1 %.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time

from . import config as C

RUN_ENV = {"SPORTS_KALSHI_CANDLE_RATE": "1.3", "SPORTS_KALSHI_BUCKET_FLOOR": "350"}
PAUSE_UNTIL = [0.0]
SHARE_MAX, PAUSE_S, WINDOW_S = 0.01, 600.0, 300.0


def install_pause() -> None:
    """Every rate-limited request of this process first waits out an active daemon-protection pause."""
    from sports.ingest import http

    if getattr(http.RateLimiter.wait, "_placetime", False):
        return
    orig = http.RateLimiter.wait

    def wait(self):
        while time.time() < PAUSE_UNTIL[0]:
            time.sleep(5.0)
        orig(self)

    wait._placetime = True
    http.RateLimiter.wait = wait


def daemon_heartbeats() -> dict:
    out = {}
    for name, rel in (("baseline", "shadow_l2/heartbeat.json"), ("challenger", "shadow_l2_m3_compA/heartbeat.json")):
        try:
            h = json.loads((C.ROOT_DATA / rel).read_text())
            out[name] = {k: h.get(k) for k in ("ts", "pid", "cycle", "requests", "rate_limited", "errors", "status")}
        except (OSError, ValueError) as e:
            out[name] = {"unreadable": type(e).__name__}
    return out


class DaemonMonitor:
    def __init__(self, path, sample_s: float = 5.0, log_s: float = WINDOW_S):
        self.path, self.sample_s, self.log_s = path, sample_s, log_s
        self.last_cycle: dict = {}
        self.win: dict = {"baseline": collections.deque(), "challenger": collections.deque()}
        self.total = {k: [0, 0] for k in self.win}
        self.pauses = 0

    def sample(self, now: float) -> dict:
        hb = daemon_heartbeats()
        for k, h in hb.items():
            cyc = h.get("cycle")
            if cyc is None or self.last_cycle.get(k) == cyc:
                continue
            self.last_cycle[k] = cyc
            r, q = int(h.get("requests") or 0), int(h.get("rate_limited") or 0)
            self.win[k].append((now, r, q))
            self.total[k][0] += r
            self.total[k][1] += q
        for k, dq in self.win.items():
            while dq and dq[0][0] < now - WINDOW_S:
                dq.popleft()
        return hb

    def shares(self) -> dict:
        out = {}
        for k, dq in self.win.items():
            r = sum(x[1] for x in dq)
            q = sum(x[2] for x in dq)
            out[k] = {"requests_5m": r, "rate_limited_5m": q, "share_5m": (q / r) if r else 0.0,
                      "requests_total": self.total[k][0], "rate_limited_total": self.total[k][1]}
        return out

    def start(self) -> None:
        def run():
            next_log = time.time()
            while True:
                now = time.time()
                hb = self.sample(now)
                sh = self.shares()
                hot = [k for k, v in sh.items() if v["requests_5m"] >= 50 and v["share_5m"] > SHARE_MAX]
                if hot and now >= PAUSE_UNTIL[0]:
                    PAUSE_UNTIL[0] = now + PAUSE_S
                    self.pauses += 1
                    self._write({"ts": C.stamp(), "event": "pause", "seconds": PAUSE_S, "daemons": hot, "shares": sh})
                if now >= next_log:
                    self._write({"ts": C.stamp(), "free_gib": round(C.free_gib(), 2), "shares": sh,
                                 "paused": now < PAUSE_UNTIL[0], "pauses": self.pauses, "heartbeats": hb})
                    next_log = now + self.log_s
                time.sleep(self.sample_s)

        threading.Thread(target=run, daemon=True).start()

    def _write(self, rec: dict) -> None:
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")


def _watchdog(period_s: float = 20.0) -> None:
    def run():
        while True:
            f = C.free_gib()
            if f < C.MIN_FREE_GIB:
                print(f"DISK WATCHDOG: {f:.2f} GiB free < {C.MIN_FREE_GIB} GiB, aborting", flush=True)
                os._exit(3)
            time.sleep(period_s)

    threading.Thread(target=run, daemon=True).start()


def clone_cache(st: C.Store, log=print) -> dict:
    """APFS copy-on-write clone of the root HTTP cache: no bytes are duplicated and the root cache is never written
    (new responses land only in the clone)."""
    if st.name != "dev5":
        raise ValueError("only the development store is rebuilt from the root cache")
    if st.cache.exists():
        raise FileExistsError(f"{st.cache} exists")
    st.dir.mkdir(parents=True, exist_ok=True)
    f0 = C.free_gib()
    subprocess.run(["cp", "-Rc", str(C.ROOT_CACHE), str(st.cache)], check=True)
    out = {"source": str(C.ROOT_CACHE), "clone": str(st.cache), "free_gib_before": round(f0, 2),
           "free_gib_after": round(C.free_gib(), 2)}
    log(json.dumps(out))
    return out


def ingest(stage: str, st: C.Store, log=print) -> dict:
    for k, v in RUN_ENV.items():
        os.environ[k] = v
    install_pause()
    from sports.ingest.cities import resolve_cities
    from sports.ingest.m3 import run_m3_ingest
    from sports.ingest.pipeline import KALSHI_CANDLE_RATE, run_ingest

    assert KALSHI_CANDLE_RATE <= 1.3, KALSHI_CANDLE_RATE
    st.dir.mkdir(parents=True, exist_ok=True)
    st.logs.mkdir(parents=True, exist_ok=True)
    free0 = C.assert_disk(f"before {st.name} {stage}")
    _watchdog()
    mon = DaemonMonitor(st.logs / f"daemons_during_{stage}.jsonl")
    mon.start()
    t0 = time.time()
    log(f"[{st.name} {stage}] start {C.stamp()} free {free0:.2f} GiB env {RUN_ENV}")
    with st.scope():
        if stage == "m1":
            cities = resolve_cities(list(st.series))
            assert {c.series_ticker: c.station_id for c in cities} == st.series_station
            res = run_ingest(cities, st.weather[0], st.weather[1], st.db, cache_dir=st.cache, kalshi_start=st.kalshi[0])
        else:
            res = run_m3_ingest(st.db, cache_dir=st.cache)
    free1 = C.free_gib()
    out = {"store": st.name, "stage": stage, "finished": C.stamp(), "seconds": round(time.time() - t0, 1),
           "free_gib_before": round(free0, 2), "free_gib_after": round(free1, 2), "daemon_shares": mon.shares(),
           "daemon_pauses": mon.pauses, "daemons": daemon_heartbeats(), "result": res}
    (st.logs / f"ingest_{stage}.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
    log(json.dumps(out, indent=1, sort_keys=True, default=str)[:4000])
    log(f"[{st.name} {stage}] done {time.time() - t0:.0f}s free {free1:.2f} GiB")
    return out


def drop_cache(st: C.Store, log=print) -> dict:
    f0 = C.free_gib()
    if st.cache.exists():
        shutil.rmtree(st.cache)
    out = {"store": st.name, "dropped": str(st.cache), "free_gib_before": round(f0, 2),
           "free_gib_after": round(C.free_gib(), 2), "ts": C.stamp()}
    st.logs.mkdir(parents=True, exist_ok=True)
    (st.logs / "cache_dropped.json").write_text(json.dumps(out, indent=1) + "\n")
    log(json.dumps(out))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sports.placetime.ingest")
    p.add_argument("stage", choices=["clone-cache", "m1", "m3", "drop-cache"])
    p.add_argument("store", choices=["dev5", "phllax", "p13"])
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    st = C.stores(C.frozen())[a.store]
    if a.stage == "clone-cache":
        clone_cache(st, log)
    elif a.stage == "drop-cache":
        drop_cache(st, log)
    else:
        ingest(a.stage, st, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
