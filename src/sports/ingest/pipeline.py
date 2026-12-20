"""End-to-end ingest of one city/date slice into the DuckDB store.

    python -m sports.ingest --cities NY CHI MIA AUS DEN \
        --start-date 2026-09-20 --end-date 2026-12-18 --db data/sports.duckdb

Idempotent: every source response is cached under ``<db dir>/cache`` and each
table's rows for the slice are deleted and rewritten in one transaction, so a
re-run over the same slice produces the same rows (and, with a warm cache,
makes no network calls except the always-live ``/historical/cutoff`` read).
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
import logging
import os
import time
from pathlib import Path

import duckdb

from sports.contracts.schemas import OBS_AVAILABILITY_LAG, PUBLISH_LAG_SECONDS, create_tables

from . import iem, kalshi, noaa, snapshots
from .cities import City
from .http import CachedClient
from .kalshi import market_row
from .store import bulk_insert, set_meta

log = logging.getLogger("sports.ingest")
# Measured 2026-12-19: every /historical/markets/{t}/candlesticks call costs 50
# tokens (x-ratelimit-cost) from a 600-token bucket that refills at ~200
# tokens/s, so the sustained ceiling is ~4 calls/s regardless of the window.
KALSHI_CANDLE_RATE_MAX = 3.8
# ``SPORTS_KALSHI_CANDLE_RATE`` can only slow the candle reader down (e.g. 2.0 calls/s = 100 units/s, so other
# processes on the same IP keep half of the bucket's refill); it is capped at the measured ceiling above.
KALSHI_CANDLE_RATE = min(KALSHI_CANDLE_RATE_MAX,
                         float(os.environ.get("SPORTS_KALSHI_CANDLE_RATE", KALSHI_CANDLE_RATE_MAX)))


def _days(a: dt.date, b: dt.date) -> list[dt.date]:
    return [a + dt.timedelta(days=i) for i in range((b - a).days + 1)]


def run_ingest(cities: list[City], start: dt.date, end: dt.date, db: str | Path, *,
               cache_dir: str | Path | None = None, refresh: bool = False, skip_nwp: bool = False,
               kalshi_start: dt.date | None = None) -> dict:
    """``kalshi_start`` (default ``start``): first climate date of the Kalshi markets / candles. The weather sources
    always cover ``start .. end`` (the station-history features need the month before the first traded date)."""
    db = Path(db)
    db.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(cache_dir) if cache_dir else db.parent / "cache"
    t0 = time.time()
    summary: dict = {"cities": [c.key for c in cities], "start": start.isoformat(), "end": end.isoformat(),
                     "kalshi_start": (kalshi_start or start).isoformat(), "kalshi_candle_rate": KALSHI_CANDLE_RATE}
    kc = CachedClient(cache, per_second=KALSHI_CANDLE_RATE, refresh=refresh)
    ic = CachedClient(cache, per_second=0.4, refresh=refresh)  # IEM AFOS throttles hard
    nc = CachedClient(cache, per_second=100.0, refresh=refresh, pool=48)

    series = [c.series_ticker for c in cities]
    stations = [c.station_id for c in cities]
    station_of_series = {c.series_ticker: c.station_id for c in cities}

    # The three source groups hit different hosts, so they run concurrently;
    # each keeps its own rate limit (Kalshi: 50-token candle calls against a
    # 600-token bucket refilled at ~200 tokens/s, i.e. <= 4 candle calls/s).
    def do_kalshi() -> dict:
        t = time.time()
        cutoff = kalshi.fetch_cutoff(kc)
        log.info("historical cutoff %s", cutoff)
        raw_markets, tiers, mcounts = kalshi.collect_markets(kc, series, kalshi_start or start, end)
        settled = kalshi.settled_scope(raw_markets)
        markets = [market_row(m, m["_tier"]) for m in settled]
        log.info("markets: %d listed in scope, %d in fully settled events (%s)", len(raw_markets), len(markets), mcounts)
        net0 = kc.stats["network"]
        candles, cstats = kalshi.collect_candles(kc, settled, tiers)
        log.info("candles: %s", cstats)
        el = time.time() - t
        return {"cutoff": cutoff, "markets": markets, "candles": candles,
                "summary": {"cutoff": cutoff, **mcounts, "markets_settled_scope": len(markets),
                            "events": len({m.event_ticker for m in markets}), **cstats,
                            "seconds": round(el, 1), "candle_network_requests": kc.stats["network"] - net0}}

    def do_iem() -> dict:
        t = time.time()
        cli_all, dsm_all, obs_all, st_all = [], [], [], {}
        afos_lo, afos_hi = start - dt.timedelta(days=2), end + dt.timedelta(days=9)
        obs_lo, obs_hi = start - dt.timedelta(days=1), end + dt.timedelta(days=2)
        for c in cities:
            cli, s1 = iem.cli_rows(c, iem.afos_products(ic, c.cli_pil, afos_lo, afos_hi))
            dsm, s2 = iem.dsm_rows(c, iem.afos_products(ic, c.dsm_pil, afos_lo, afos_hi))
            st = {"cli": {**s1, "rows": len(cli)}, "dsm": {**s2, "rows": len(dsm)}}
            for kind in ("METAR", "SPECI", "HFMETAR"):
                if kind == "HFMETAR" and c.station_id == "KNYC":
                    continue  # probe 2: KNYC has no HFMETAR (schema enforces)
                rows, s3 = iem.asos_rows_chunked(c, kind, iem.asos_csv_chunks(ic, c, kind, obs_lo, obs_hi))
                obs_all += rows
                st[kind] = {**s3, "kept": len(rows)}
            cli_all += cli
            dsm_all += dsm
            st_all[c.station_id] = st
            log.info("IEM %s %s", c.station_id, st)
        return {"cli": cli_all, "dsm": dsm_all, "obs": obs_all, "summary": st_all, "seconds": round(time.time() - t, 1)}

    def do_nwp() -> dict:
        t = time.time()
        rows, st = ([], {"skipped": True}) if skip_nwp else noaa.collect_nwp(nc, cities, _days(start, end))
        return {"rows": rows, "stats": st, "seconds": round(time.time() - t, 1)}

    with cf.ThreadPoolExecutor(3) as ex:
        fk, fi, fn = ex.submit(do_kalshi), ex.submit(do_iem), ex.submit(do_nwp)
        K, I, N = fk.result(), fi.result(), fn.result()
    cutoff, markets, candles = K["cutoff"], K["markets"], K["candles"]
    cli_all, dsm_all, obs_all = I["cli"], I["dsm"], I["obs"]
    summary["kalshi"] = K["summary"]
    summary["iem"] = {**I["summary"], "seconds": I["seconds"]}

    labels, exceptions = iem.oracle_statuses(markets, cli_all, station_of_series)
    gate = iem.oracle_gate(labels, len(exceptions))
    summary["oracle"] = {
        "event_days": len(labels), "exceptions": len(exceptions),
        "status_counts": {s: sum(1 for x in labels if x.oracle_status == s)
                          for s in sorted({x.oracle_status for x in labels})},
        "comparable": gate.comparable, "first_final_matches": gate.first_final_matches,
        "pre_settlement_matches": gate.pre_settlement_matches,
        "first_final_rate": f"{gate.first_final_rate.numerator}/{gate.first_final_rate.denominator}",
        "pre_settlement_rate": f"{gate.pre_settlement_rate.numerator}/{gate.pre_settlement_rate.denominator}",
        "gate_passed": gate.passed, "gate_reasons": list(gate.reasons),
    }
    log.info("oracle %s", summary["oracle"])

    nwp_rows, nstats = N["rows"], N["stats"]
    summary["nwp"] = {**{k: v for k, v in nstats.items() if k != "missing_keys"},
                      "missing_keys": nstats.get("missing_keys", [])[:50], "rows": len(nwp_rows),
                      "seconds": N["seconds"]}
    log.info("nwp %s", summary["nwp"])

    # ---------------- write ----------------
    con = duckdb.connect(str(db))
    create_tables(con)
    tickers = sorted({m.ticker for m in markets})
    events = sorted({m.event_ticker for m in markets})
    cli_pils = [c.cli_pil for c in cities]
    dsm_pils = [c.dsm_pil for c in cities]
    con.execute("BEGIN")
    try:
        con.execute("DELETE FROM kalshi_markets WHERE series_ticker IN (SELECT unnest(?)) AND climate_date BETWEEN ? AND ?",
                    [series, start, end])
        con.execute("DELETE FROM kalshi_candles WHERE market_ticker IN (SELECT unnest(?))", [tickers])
        con.execute("DELETE FROM cli_reports WHERE pil IN (SELECT unnest(?))", [cli_pils])
        con.execute("DELETE FROM dsm_reports WHERE pil IN (SELECT unnest(?))", [dsm_pils])
        con.execute("DELETE FROM asos_observations WHERE station_id IN (SELECT unnest(?))", [stations])
        con.execute("DELETE FROM settlement_labels WHERE event_ticker IN (SELECT unnest(?))", [events])
        con.execute("DELETE FROM settlement_exceptions WHERE event_ticker IN (SELECT unnest(?))", [events])
        if not skip_nwp:
            con.execute("DELETE FROM nwp_point_forecasts WHERE station_id IN (SELECT unnest(?))", [stations])
        n = {
            "kalshi_markets": bulk_insert(con, "kalshi_markets", markets),
            "kalshi_candles": bulk_insert(con, "kalshi_candles", candles),
            "cli_reports": bulk_insert(con, "cli_reports", cli_all),
            "dsm_reports": bulk_insert(con, "dsm_reports", dsm_all),
            "asos_observations": bulk_insert(con, "asos_observations", obs_all),
            "settlement_labels": bulk_insert(con, "settlement_labels", labels),
            "settlement_exceptions": bulk_insert(con, "settlement_exceptions", exceptions),
            "nwp_point_forecasts": bulk_insert(con, "nwp_point_forecasts", nwp_rows),
        }
        spine = snapshots.build_spine(con, series, start, end)
        n.update(snapshots.write_decision_snapshots(con, spine))
        set_meta(con, "kalshi_historical_cutoff", json.dumps(cutoff, sort_keys=True))
        set_meta(con, "obs_availability_lag_s",
                 json.dumps({k: int(v.total_seconds()) for k, v in OBS_AVAILABILITY_LAG.items()}, sort_keys=True))
        set_meta(con, "nwp_publish_lag_s", json.dumps(PUBLISH_LAG_SECONDS, sort_keys=True))
        set_meta(con, "ingest_throughput", json.dumps({
            "kalshi_seconds": summary["kalshi"]["seconds"],
            "kalshi_candle_network_requests": summary["kalshi"]["candle_network_requests"],
            "kalshi_candle_rate_limit_per_s": KALSHI_CANDLE_RATE, "iem_seconds": summary["iem"]["seconds"],
            "nwp_seconds": summary["nwp"]["seconds"], "nwp_messages_ok": summary["nwp"].get("messages_ok"),
            "http": {"kalshi": kc.stats, "iem": ic.stats, "nodd": nc.stats}}, sort_keys=True))
        set_meta(con, "slice", json.dumps({"cities": [c.key for c in cities], "start": start.isoformat(),
                                           "end": end.isoformat()}, sort_keys=True))
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.close()
    summary["rows_written"] = n
    summary["http"] = {"kalshi": kc.stats, "iem": ic.stats, "nodd": nc.stats}
    summary["seconds"] = round(time.time() - t0, 1)
    return summary
