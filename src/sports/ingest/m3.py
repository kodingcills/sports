"""Milestone-3 additions to an ingested store (run after ``python -m sports.ingest``).

    python -m sports.ingest.m3 --db data/sports.duckdb [--summary-json data/m3_ingest.json]

Over the store's slice (``ingest_meta.slice``) and in one transaction:

1. Station guidance from the IEM MOS archive (``mos.py``: LAMP, GFS MOS, NBS, NBE) and NOAA AIGFS from
   NODD S3 (``noaa.aigfs_specs``) into ``nwp_point_forecasts`` (rows of those sources are replaced).
2. Observation availability re-stamped to the current ``schemas.OBS_AVAILABILITY_LAG`` (Milestone 3:
   HFMETAR 25 min, METAR/SPECI 25 min; ``available_at_ts = obs_ts + lag`` exactly), then
   ``decision_snapshots`` (whose running-max columns depend on it) rewritten.
3. Kalshi 1-minute candles around the decision anchors (``kalshi_minute``) into ``kalshi_candles``
   (``period_interval_min = 1`` rows are replaced; 60-minute rows are untouched).
4. ``nwp_publish_lags`` refreshed; the event-driven spine is built once to record its trigger counts.

Every network response is cached under ``<db dir>/cache`` (1-minute candles gzip-compressed), so a
re-run with a warm cache makes no network call. Re-running ``python -m sports.ingest`` afterwards
deletes the station's NWP rows and the markets' candles of the slice; run this module again after it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
import time
from pathlib import Path

import duckdb

from sports.contracts.schemas import OBS_AVAILABILITY_LAG, create_tables

from . import events, kalshi_minute, mos, noaa, snapshots
from .cities import resolve_cities
from .http import CachedClient
from .pipeline import KALSHI_CANDLE_RATE
from .store import bulk_insert, set_meta

log = logging.getLogger("sports.ingest.m3")
M3_SOURCES = ("LAMP", "GFS_MOS", "NBS", "NBE", "AIGFS")


def run_m3_ingest(db: str | Path, *, cache_dir: str | Path | None = None, skip_minute: bool = False) -> dict:
    db = Path(db)
    cache = Path(cache_dir) if cache_dir else db.parent / "cache"
    con = duckdb.connect(str(db))
    sl = json.loads(con.execute("SELECT value FROM ingest_meta WHERE key = 'slice'").fetchone()[0])
    cities = resolve_cities(sl["cities"])
    start, end = dt.date.fromisoformat(sl["start"]), dt.date.fromisoformat(sl["end"])
    t0 = time.time()
    summary: dict = {"slice": sl}
    ic = CachedClient(cache, per_second=0.2)
    nc = CachedClient(cache, per_second=60.0, pool=24)
    kc = CachedClient(cache, per_second=KALSHI_CANDLE_RATE)

    t = time.time()
    g_rows, g_stats = mos.collect_guidance(ic, cities, start, end)
    summary["guidance"] = {"rows": len(g_rows), "by_station_source": g_stats, "seconds": round(time.time() - t, 1)}
    t = time.time()
    days = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    a_rows, a_stats = noaa.collect_nwp(nc, cities, days, workers=16, sources=("AIGFS",))
    summary["aigfs"] = {"rows": len(a_rows), **{k: v for k, v in a_stats.items() if k != "missing_keys"},
                        "missing_examples": a_stats.get("missing_keys", [])[:10], "seconds": round(time.time() - t, 1)}
    minute_rows, m_stats = [], {"skipped": True}
    if not skip_minute:
        t = time.time()
        mk = con.execute("""SELECT ticker, series_ticker, climate_date, source_tier FROM kalshi_markets
                            WHERE event_ticker IN (SELECT event_ticker FROM settlement_labels)
                            ORDER BY ticker""").fetchall()
        minute_rows, m_stats = kalshi_minute.collect_minute_candles(kc, mk)
        m_stats["seconds"] = round(time.time() - t, 1)
    summary["kalshi_1m"] = m_stats

    con.execute("BEGIN")
    try:
        create_tables(con)  # refreshes nwp_publish_lags with the Milestone-3 sources
        con.execute("DELETE FROM nwp_point_forecasts WHERE source IN (SELECT unnest(?))", [list(M3_SOURCES)])
        n = {"guidance": bulk_insert(con, "nwp_point_forecasts", g_rows),
             "aigfs": bulk_insert(con, "nwp_point_forecasts", a_rows)}
        for kind, lag in OBS_AVAILABILITY_LAG.items():
            con.execute("UPDATE asos_observations SET available_at_ts = obs_ts + to_seconds(?) WHERE report_kind = ?",
                        [int(lag.total_seconds()), kind])
        if not skip_minute:
            con.execute("DELETE FROM kalshi_candles WHERE period_interval_min = 1")
            n["kalshi_1m"] = bulk_insert(con, "kalshi_candles", minute_rows)
        series = [c.series_ticker for c in cities]
        spine = snapshots.build_spine(con, series, start, end)
        n.update(snapshots.write_decision_snapshots(con, spine))
        ev_spine, ev_stats = events.build_event_spine(con, series, start, end)
        summary["event_spine"] = ev_stats
        set_meta(con, "obs_availability_lag_s",
                 json.dumps({k: int(v.total_seconds()) for k, v in OBS_AVAILABILITY_LAG.items()}, sort_keys=True))
        summary["rows_written"] = n
        summary["seconds"] = round(time.time() - t0, 1)
        set_meta(con, "m3_ingest", json.dumps(summary, sort_keys=True, default=str))
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.close()
    summary["http"] = {"iem": ic.stats, "nodd": nc.stats, "kalshi": kc.stats}
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sports.ingest.m3", description=__doc__)
    p.add_argument("--db", default="data/sports.duckdb")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--skip-minute", action="store_true", help="do not (re)load 1-minute Kalshi candles")
    p.add_argument("--summary-json", default=None)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = run_m3_ingest(a.db, cache_dir=a.cache_dir, skip_minute=a.skip_minute)
    text = json.dumps(s, indent=1, sort_keys=True, default=str)
    if a.summary_json:
        Path(a.summary_json).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
