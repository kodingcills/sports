"""Point-in-time M3 feature rows for one (event, anchor), built live from the backtest's own collectors.

``build_live_frame`` fills an in-memory store with exactly the tables the M3 feature code reads, for one
city and climate date, from the same functions the research ingest uses:

* ``kalshi_markets`` (``kalshi.market_row``), 60-minute candles (``kalshi.collect_candles``) and 1-minute
  candles around the anchors (``kalshi_minute.collect_minute_candles``), listed by event ticker;
* ``asos_observations`` (METAR / SPECI / HFMETAR, ``iem.asos_rows_chunked``; availability = obs + 25 min);
* ``dsm_reports`` (``iem.dsm_rows``);
* ``nwp_point_forecasts``: HRRR / NBM / GEFS and AIGFS (``noaa.collect_nwp``) and LAMP / GFS MOS / NBS / NBE
  (``mos.collect_guidance``), each stamped ``available_at = init + publish lag``;

then writes the decision-snapshot spine at the anchor (``as_of`` = the anchor instant, exactly the
backtest's fixed-clock snapshot) and runs ``arena3.load_features3`` (``build_features(m3=True)``), which
filters every source on ``available_at_ts <= as_of``. Collection windows match ``ingest.pipeline`` /
``ingest.m3`` for a one-day slice. Responses are cached per anchor under ``data/shadow_l2/cache/`` (never
reused across anchors, so a file that was missing earlier is fetched again); every HTTP request goes
through ``client.ReadOnlySession`` (GET only, no account / order path, no signed request).
"""

from __future__ import annotations

import datetime as dt
import logging
import shutil
import time
from pathlib import Path

import duckdb
import pandas as pd
from requests.adapters import HTTPAdapter

from sports.contracts.schemas import create_tables
from sports.ingest import iem, kalshi, kalshi_minute, mos, noaa, snapshots
from sports.ingest.cities import resolve_cities
from sports.ingest.http import CachedClient
from sports.ingest.kalshi import KALSHI_API
from sports.ingest.store import bulk_insert

from .client import ReadOnlySession
from .m4_config import REPO, assert_shadow_path

log = logging.getLogger("sports.shadow.features")
UTC = dt.timezone.utc
CACHE_ROOT = Path("data/shadow_l2/cache")
RESEARCH_GRID_CACHE = REPO / "data" / "cache" / "nwp"  # nearest-grid-point indices (read only)


def _client(cache: Path, per_second: float, pool: int = 8) -> CachedClient:
    c = CachedClient(cache, per_second=per_second, pool=pool, timeout=60.0, max_retries=5)
    s = ReadOnlySession()
    ad = HTTPAdapter(pool_connections=pool, pool_maxsize=pool)
    s.mount("https://", ad)
    s.mount("http://", ad)
    c.session = s
    return c


def anchor_cache_dir(event_ticker: str, as_of: dt.datetime, root: Path = CACHE_ROOT) -> Path:
    d = root / f"{as_of.astimezone(UTC):%Y%m%dT%H%MZ}" / event_ticker
    assert_shadow_path(REPO / d / "x")
    return REPO / d


def prune_cache(keep_days: int = 2, root: Path = CACHE_ROOT, now: dt.datetime | None = None) -> int:
    """Delete per-anchor caches older than ``keep_days`` (disk is tight); returns the number removed."""
    now = now or dt.datetime.now(UTC)
    base = REPO / root
    n = 0
    if not base.exists():
        return 0
    for p in base.iterdir():
        try:
            ts = dt.datetime.strptime(p.name, "%Y%m%dT%H%MZ").replace(tzinfo=UTC)
        except ValueError:
            continue
        if now - ts > dt.timedelta(days=keep_days):
            shutil.rmtree(p, ignore_errors=True)
            n += 1
    return n


def list_event_markets(kc: CachedClient, event_ticker: str, tier: str) -> list[dict]:
    path = "/historical/markets" if tier == "historical" else "/markets"
    d = kc.get_json(f"kalshi/markets/{tier}/{event_ticker}.json", KALSHI_API + path,
                    {"event_ticker": event_ticker, "limit": 200})
    return [{**m, "_tier": tier} for m in (d or {}).get("markets", [])]


def build_live_store(series: str, event_ticker: str, climate_date: dt.date, as_of: dt.datetime, *,
                     tier: str = "live", cache: Path | None = None) -> tuple[duckdb.DuckDBPyConnection, dict]:
    t0 = time.time()
    city = resolve_cities([series])[0]
    cache = cache or anchor_cache_dir(event_ticker, as_of)
    (cache / "nwp").mkdir(parents=True, exist_ok=True)
    for g in RESEARCH_GRID_CACHE.glob("grid_*.json"):  # identical nearest-point indices to the backtest
        if not (cache / "nwp" / g.name).exists():
            shutil.copyfile(g, cache / "nwp" / g.name)
    kc, ic, nc = _client(cache, 1.5), _client(cache, 0.3, pool=2), _client(cache, 60.0, pool=24)  # Kalshi pace kept low: the recorder polls concurrently
    D = climate_date
    meta: dict = {"series": series, "event": event_ticker, "as_of": as_of.isoformat(), "tier": tier}

    markets = list_event_markets(kc, event_ticker, tier)
    if not markets:
        raise RuntimeError(f"no {tier} markets listed for {event_ticker}")
    rows_m = [kalshi.market_row(m, tier) for m in markets]
    tiers = {m["ticker"]: {tier} for m in markets}
    c60, s60 = kalshi.collect_candles(kc, markets, tiers, workers=2)
    c1, s1 = kalshi_minute.collect_minute_candles(kc, [(m["ticker"], series, D, tier) for m in markets], workers=2)
    meta["kalshi"] = {"markets": len(rows_m), "candles_60m": len(c60), "candles_1m": len(c1), "s1": s1}

    obs = []
    for kind in ("METAR", "SPECI", "HFMETAR"):
        if kind == "HFMETAR" and city.station_id == "KNYC":
            continue
        r, _ = iem.asos_rows_chunked(city, kind, iem.asos_csv_chunks(ic, city, kind, D - dt.timedelta(days=1),
                                                                      D + dt.timedelta(days=2)))
        obs += r
    dsm, _ = iem.dsm_rows(city, iem.afos_products(ic, city.dsm_pil, D - dt.timedelta(days=2), D + dt.timedelta(days=9)))
    nwp, nst = noaa.collect_nwp(nc, [city], [D], workers=16)
    aig, ast = noaa.collect_nwp(nc, [city], [D], workers=8, sources=("AIGFS",))
    gui, gst = mos.collect_guidance(ic, [city], D, D)
    meta["obs"], meta["dsm"] = len(obs), len(dsm)
    meta["nwp"] = {"rows": len(nwp), "ok": nst.get("messages_ok"), "missing": nst.get("messages_missing"),
                   "aigfs_rows": len(aig), "guidance_rows": len(gui)}

    con = duckdb.connect(":memory:")
    create_tables(con)
    bulk_insert(con, "kalshi_markets", rows_m)
    bulk_insert(con, "kalshi_candles", c60 + c1)
    bulk_insert(con, "asos_observations", obs)
    bulk_insert(con, "dsm_reports", dsm)
    bulk_insert(con, "nwp_point_forecasts", nwp + aig + gui)
    a = as_of.astimezone(UTC)
    spine = pd.DataFrame([(snapshots.snapshot_id(event_ticker, a, m.ticker), m.ticker, event_ticker, city.station_id, D,
                           a.replace(tzinfo=None)) for m in rows_m],
                         columns=["snapshot_id", "market_ticker", "event_ticker", "station_id", "climate_date", "as_of_ts"])
    snapshots.write_decision_snapshots(con, spine)
    meta["store_seconds"] = round(time.time() - t0, 1)
    return con, meta


def build_live_frame(series: str, event_ticker: str, climate_date: dt.date, as_of: dt.datetime, *, cfg,
                     tier: str = "live", cache: Path | None = None) -> tuple[pd.DataFrame | None, dict]:
    from sports.backtest.arena3 import load_features3

    con, meta = build_live_store(series, event_ticker, climate_date, as_of, tier=tier, cache=cache)
    try:
        f = load_features3(con, cfg)
    finally:
        con.close()
    meta["rows"] = int(len(f))
    if f.empty:
        meta["reason"] = "feature builder returned no rows"
        return None, meta
    return f, meta
