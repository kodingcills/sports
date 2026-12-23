"""Live causal feature rows for the frozen d0_00z_rev (h5_stack) champion. PAPER / RESEARCH ONLY.

Builds the exact step2b_arm2_wn3_rev inputs the frozen artifact expects (103 event + 24 bracket features,
plus the market-microstructure columns the residual heads and the stack read, plus p_market) for one
station-local anchor (06h / 10h):

1. Base rows (M3 feature path): an in-memory DuckDB store holding exactly the point-in-time tables the
   research feature code reads (kalshi_markets, kalshi_candles, asos_observations, dsm_reports,
   nwp_point_forecasts, decision_snapshots), then build_features(m3=True), the same function that produced
   the locked research frames. Every source is filtered on available_at_ts <= as_of_ts there.
2. WeatherNext 3 d0 00Z + d-1 17Z revision features via wn3_bq_live.revision_features (the formulas of
   research/train_wn3_d0_00z.py).

Market microstructure (yes_bid, yes_ask, p_market, momentum, volume, open interest) comes from Kalshi
candles exactly as in training. The live WS L2 book is used for execution pricing and sizing only; it is
never substituted into the model inputs, because that would change the features the model was fit on.

Live collection reuses the read-only collectors used by live_features (GET-only HTTP session). Nothing in
this module places orders. Missing inputs are reported in the returned audit (never silently zero-filled):
WeatherNext rows that are absent stay NaN, as they were in training, and are counted.
"""
from __future__ import annotations

import datetime as dt
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd

from sports.contracts.schemas import STATIONS, Station, create_tables
from sports.features.store import build_features
from sports.ingest import snapshots
from sports.ingest.cities import City
from sports.ingest.store import bulk_insert

from . import wn3_bq_live as W
from .d0_rev_model import BRACKET_MARKET_FEATURES, FEATURE_SET, FEATURE_SETS, MARKET_EVENT_FEATURES

UTC = dt.timezone.utc
DEV_END = dt.date(2026, 12, 18)  # locked holdout guard: parity checks never read later climate dates

EVENT_FEATURES_REV: list[str] = list(FEATURE_SETS[FEATURE_SET]["event"])
BRACKET_FEATURES_REV: list[str] = list(FEATURE_SETS[FEATURE_SET]["bracket"])
MODEL_INPUT_COLUMNS: list[str] = (EVENT_FEATURES_REV + list(MARKET_EVENT_FEATURES) + BRACKET_FEATURES_REV
                                  + list(BRACKET_MARKET_FEATURES))
WN3_EVENT_COLUMNS = [c for c in EVENT_FEATURES_REV if c.startswith("wn3_")]
WN3_BRACKET_COLUMNS = ["b_rel_wn3", "b_p_wn3", "b_p_wn3_minus_mkt", "wn3_rev_prob"]

ENTRY_LOCAL_HOURS = (6, 10)

# 24-station registry (series, CLI PIL, station, IANA tz, LST offset, lat, lon). schemas.STATIONS on this tree
# lacks KSDF (added on the spatial-OOS tree that built the 17-city frames), so the registry is kept here and
# KSDF is registered into the snapshot offset tables at import time (same values as that tree).
STATION_REGISTRY: dict[str, dict[str, Any]] = {
    "KNYC": dict(series="KXHIGHNY", pil="CLINYC", tz="America/New_York", off=-5, lat=40.7789, lon=-73.9692),
    "KMDW": dict(series="KXHIGHCHI", pil="CLIMDW", tz="America/Chicago", off=-6, lat=41.7860, lon=-87.7524),
    "KMIA": dict(series="KXHIGHMIA", pil="CLIMIA", tz="America/New_York", off=-5, lat=25.7906, lon=-80.3164),
    "KAUS": dict(series="KXHIGHAUS", pil="CLIAUS", tz="America/Chicago", off=-6, lat=30.1830, lon=-97.6799),
    "KLAX": dict(series="KXHIGHLAX", pil="CLILAX", tz="America/Los_Angeles", off=-8, lat=33.9382, lon=-118.3866),
    "KDEN": dict(series="KXHIGHDEN", pil="CLIDEN", tz="America/Denver", off=-7, lat=39.8466, lon=-104.6562),
    "KPHL": dict(series="KXHIGHPHIL", pil="CLIPHL", tz="America/New_York", off=-5, lat=39.8683, lon=-75.2311),
    "KATL": dict(series="KXHIGHTATL", pil="CLIATL", tz="America/New_York", off=-5, lat=33.6403, lon=-84.4269),
    "KBOS": dict(series="KXHIGHTBOS", pil="CLIBOS", tz="America/New_York", off=-5, lat=42.3606, lon=-71.0106),
    "KDCA": dict(series="KXHIGHTDC", pil="CLIDCA", tz="America/New_York", off=-5, lat=38.8483, lon=-77.0342),
    "KDFW": dict(series="KXHIGHTDAL", pil="CLIDFW", tz="America/Chicago", off=-6, lat=32.8974, lon=-97.0220),
    "KHOU": dict(series="KXHIGHTHOU", pil="CLIHOU", tz="America/Chicago", off=-6, lat=29.6375, lon=-95.2825),
    "KSEA": dict(series="KXHIGHTSEA", pil="CLISEA", tz="America/Los_Angeles", off=-8, lat=47.4447, lon=-122.3136),
    "KSFO": dict(series="KXHIGHTSFO", pil="CLISFO", tz="America/Los_Angeles", off=-8, lat=37.6196, lon=-122.3656),
    "KPHX": dict(series="KXHIGHTPHX", pil="CLIPHX", tz="America/Phoenix", off=-7, lat=33.4278, lon=-112.0035),
    "KLAS": dict(series="KXHIGHTLV", pil="CLILAS", tz="America/Los_Angeles", off=-8, lat=36.0719, lon=-115.1634),
    "KMSP": dict(series="KXHIGHTMIN", pil="CLIMSP", tz="America/Chicago", off=-6, lat=44.8831, lon=-93.2289),
    "KSAT": dict(series="KXHIGHTSATX", pil="CLISAT", tz="America/Chicago", off=-6, lat=29.5328, lon=-98.4636),
    "KOKC": dict(series="KXHIGHTOKC", pil="CLIOKC", tz="America/Chicago", off=-6, lat=35.3886, lon=-97.6003),
    "KMSY": dict(series="KXHIGHTNOLA", pil="CLIMSY", tz="America/Chicago", off=-6, lat=29.9928, lon=-90.2508),
    "KSAN": dict(series="KXHIGHTSAN", pil="CLISAN", tz="America/Los_Angeles", off=-8, lat=32.7336, lon=-117.1831),
    "KEWR": dict(series="KXHIGHTEWR", pil="CLIEWR", tz="America/New_York", off=-5, lat=40.6825, lon=-74.1694),
    "KTTN": dict(series="KXHIGHTTTN", pil="CLITTN", tz="America/New_York", off=-5, lat=40.2764, lon=-74.8164),
    "KSDF": dict(series="KXHIGHTSDF", pil="CLISDF", tz="America/Kentucky/Louisville", off=-5, lat=38.1741,
                 lon=-85.7365),
}

MAIN_DATA = Path("/Users/tofuinparis/Projects/sports/data")
RESEARCH_GRID_CACHE = MAIN_DATA / "cache" / "nwp"


class FeatureInputError(RuntimeError):
    """A required model-input column is missing from the built frame."""


def register_station_offsets() -> list[str]:
    """Register any registry station missing from the snapshot offset tables (KSDF on this tree)."""
    added = []
    for stn, r in STATION_REGISTRY.items():
        if stn not in snapshots._STATION_OFF:
            snapshots._STATION_OFF[stn] = int(r["off"])
            snapshots._STATION_TZ[stn] = r["tz"]
            snapshots._SERIES_STATION[r["series"]] = stn
            added.append(stn)
    return added


register_station_offsets()


def station_city(station_id: str) -> City:
    r = STATION_REGISTRY[station_id]
    st = STATIONS.get(r["series"]) or Station(series_ticker=r["series"], cli_pil=r["pil"], station_id=station_id,
                                              iana_tz=r["tz"], lst_utc_offset_h=int(r["off"]))
    return City(station_id[1:], st, float(r["lat"]), float(r["lon"]), station_id[1:])


def anchor_utc(station_id: str, climate_date: dt.date, local_hour: int) -> dt.datetime:
    """Station-local clock hour on the climate date (DST-aware, as the research decision snapshots)."""
    tz = ZoneInfo(STATION_REGISTRY[station_id]["tz"])
    return dt.datetime.combine(climate_date, dt.time(int(local_hour)), tzinfo=tz).astimezone(UTC)


# ---------------------------------------------------------------------------------------------------
# Base rows from a point-in-time store
# ---------------------------------------------------------------------------------------------------

def build_base_rows(con: duckdb.DuckDBPyConnection, spine: str = "decision_snapshots") -> pd.DataFrame:
    """M3 base feature rows (everything except WeatherNext) from a store with the research tables."""
    register_station_offsets()
    f = build_features(con, spine=spine, m3=True)
    f["climate_date"] = pd.to_datetime(f["climate_date"]).dt.date
    return f


# ---------------------------------------------------------------------------------------------------
# WeatherNext revision features
# ---------------------------------------------------------------------------------------------------

WN3_RECORD_COLUMNS = ["station_id", "climate_date", "wn3_tmax_mean_f", "wn3_tmax_spread_f",
                      "wn3_tmax_upper_skew_f", "wn3_tmax_lower_skew_f", "wn3_dtr_f", "wn3_peak_hour_lst"]


def _records_frame(recs: pd.DataFrame | Iterable[Mapping[str, Any]] | None) -> pd.DataFrame:
    if recs is None:
        return pd.DataFrame(columns=WN3_RECORD_COLUMNS)
    df = recs.copy() if isinstance(recs, pd.DataFrame) else pd.DataFrame(list(recs))
    for c in WN3_RECORD_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    return df[WN3_RECORD_COLUMNS]


def attach_wn3(base: pd.DataFrame, d0, dm1) -> tuple[pd.DataFrame, dict]:
    """Add d0 00Z WN3 + revision features to base rows. Absent WN3 stays NaN (as in training) and is counted."""
    a, b = _records_frame(d0), _records_frame(dm1)
    br = base.drop(columns=[c for c in base.columns if c.startswith("wn3_")
                            or c in ("b_rel_wn3", "b_p_wn3", "b_p_wn3_minus_mkt")]).copy()
    br["_cdate_orig"] = br["climate_date"]
    out = W.revision_features(a, b, br)
    out["climate_date"] = out["_cdate_orig"]
    out = out.drop(columns=["_cdate_orig"])
    keys = out[["station_id", "climate_date"]].astype(str).drop_duplicates()
    have0 = set(zip(a["station_id"].astype(str), a["climate_date"].astype(str)))
    have1 = set(zip(b["station_id"].astype(str), b["climate_date"].astype(str)))
    sd = list(zip(keys["station_id"], keys["climate_date"]))
    audit = {
        "station_days": len(sd),
        "missing_d0_00z": sorted(f"{s}@{d}" for s, d in sd if (s, d) not in have0),
        "missing_dm1_17z": sorted(f"{s}@{d}" for s, d in sd if (s, d) not in have1),
        "rows_wn3_d0_nan": int(out["wn3_tmax_mean_f"].isna().sum()) if len(out) else 0,
        "rows_wn3_rev_nan": int(out["wn3_rev_mean"].isna().sum()) if len(out) else 0,
    }
    return out, audit


def check_model_inputs(df: pd.DataFrame) -> None:
    missing = [c for c in MODEL_INPUT_COLUMNS + ["event_ticker", "as_of_ts", "station_id", "local_hour",
                                                  "bracket_lo", "bracket_hi", "bracket_rank"]
               if c not in df.columns]
    if missing:
        raise FeatureInputError(f"missing model input columns: {missing}")


def finalize_rows(df: pd.DataFrame) -> pd.DataFrame:
    check_model_inputs(df)
    return df.sort_values(["climate_date", "station_id", "event_ticker", "as_of_ts", "snapshot_id"],
                          kind="mergesort").reset_index(drop=True)


def build_feature_rows(con: duckdb.DuckDBPyConnection, d0, dm1, *,
                       climate_dates: Sequence[dt.date] | None = None,
                       local_hours: Sequence[int] | None = None) -> tuple[pd.DataFrame, dict]:
    """Full model-input rows from a point-in-time store plus WN3 records."""
    base = build_base_rows(con)
    if climate_dates is not None:
        base = base[base["climate_date"].isin(list(climate_dates))]
    if local_hours is not None:
        base = base[base["local_hour"].isin(list(local_hours))]
    out, audit = attach_wn3(base, d0, dm1)
    out = finalize_rows(out)
    audit["rows"] = int(len(out))
    return out, audit


# ---------------------------------------------------------------------------------------------------
# Live collection (read-only GET collectors; same windows as live_features.build_live_store)
# ---------------------------------------------------------------------------------------------------

@dataclass
class LiveStoreResult:
    con: duckdb.DuckDBPyConnection
    meta: dict = field(default_factory=dict)


def _client(cache: Path, per_second: float, pool: int = 8):
    from requests.adapters import HTTPAdapter

    from sports.ingest.http import CachedClient

    from .client import ReadOnlySession

    c = CachedClient(cache, per_second=per_second, pool=pool, timeout=60.0, max_retries=5)
    s = ReadOnlySession()
    ad = HTTPAdapter(pool_connections=pool, pool_maxsize=pool)
    s.mount("https://", ad)
    s.mount("http://", ad)
    c.session = s
    return c


def collect_live_store(station_id: str, event_ticker: str, climate_date: dt.date, as_of: dt.datetime, *,
                       cache: Path, tier: str = "live") -> LiveStoreResult:
    """In-memory store for one event at one anchor from the research collectors (network, GET only)."""
    from sports.ingest import iem, kalshi, kalshi_minute, mos, noaa
    from sports.ingest.kalshi import KALSHI_API

    t0 = time.time()
    city = station_city(station_id)
    cache = Path(cache)
    (cache / "nwp").mkdir(parents=True, exist_ok=True)
    for g in RESEARCH_GRID_CACHE.glob("grid_*.json"):
        if not (cache / "nwp" / g.name).exists():
            shutil.copyfile(g, cache / "nwp" / g.name)
    kc, ic, nc = _client(cache, 1.5), _client(cache, 0.3, pool=2), _client(cache, 60.0, pool=24)
    D = climate_date
    meta: dict = {"station_id": station_id, "event": event_ticker, "as_of": as_of.isoformat(), "tier": tier}

    path = "/historical/markets" if tier == "historical" else "/markets"
    d = kc.get_json(f"kalshi/markets/{tier}/{event_ticker}.json", KALSHI_API + path,
                    {"event_ticker": event_ticker, "limit": 200})
    markets = [{**m, "_tier": tier} for m in (d or {}).get("markets", [])]
    if not markets:
        raise RuntimeError(f"no {tier} markets listed for {event_ticker}")
    rows_m = [kalshi.market_row(m, tier) for m in markets]
    tiers = {m["ticker"]: {tier} for m in markets}
    c60, _ = kalshi.collect_candles(kc, markets, tiers, workers=2)
    c1, _ = kalshi_minute.collect_minute_candles(kc, [(m["ticker"], city.series_ticker, D, tier) for m in markets],
                                                 workers=2)
    obs = []
    for kind in ("METAR", "SPECI", "HFMETAR"):
        if kind == "HFMETAR" and station_id == "KNYC":
            continue
        r, _ = iem.asos_rows_chunked(city, kind, iem.asos_csv_chunks(ic, city, kind, D - dt.timedelta(days=1),
                                                                      D + dt.timedelta(days=2)))
        obs += r
    dsm, _ = iem.dsm_rows(city, iem.afos_products(ic, city.dsm_pil, D - dt.timedelta(days=2),
                                                 D + dt.timedelta(days=9)))
    nwp, _ = noaa.collect_nwp(nc, [city], [D], workers=16)
    aig, _ = noaa.collect_nwp(nc, [city], [D], workers=8, sources=("AIGFS",))
    gui, _ = mos.collect_guidance(ic, [city], D, D)
    meta.update(markets=len(rows_m), candles_60m=len(c60), candles_1m=len(c1), obs=len(obs), dsm=len(dsm),
                nwp=len(nwp), aigfs=len(aig), guidance=len(gui))

    con = duckdb.connect(":memory:")
    create_tables(con)
    bulk_insert(con, "kalshi_markets", rows_m)
    bulk_insert(con, "kalshi_candles", c60 + c1)
    bulk_insert(con, "asos_observations", obs)
    bulk_insert(con, "dsm_reports", dsm)
    bulk_insert(con, "nwp_point_forecasts", nwp + aig + gui)
    a = as_of.astimezone(UTC)
    spine = pd.DataFrame([(snapshots.snapshot_id(event_ticker, a, m.ticker), m.ticker, event_ticker, station_id, D,
                           a.replace(tzinfo=None)) for m in rows_m],
                         columns=["snapshot_id", "market_ticker", "event_ticker", "station_id", "climate_date",
                                  "as_of_ts"])
    snapshots.write_decision_snapshots(con, spine)
    meta["collect_seconds"] = round(time.time() - t0, 1)
    return LiveStoreResult(con, meta)


def build_live_feature_rows(station_id: str, event_ticker: str, climate_date: dt.date, as_of: dt.datetime, *,
                            d0, dm1, cache: Path, tier: str = "live") -> tuple[pd.DataFrame, dict]:
    res = collect_live_store(station_id, event_ticker, climate_date, as_of, cache=cache, tier=tier)
    try:
        base = build_base_rows(res.con)
    finally:
        res.con.close()
    out, audit = attach_wn3(base, d0, dm1)
    out = finalize_rows(out)
    audit.update(res.meta)
    audit["rows"] = int(len(out))
    return out, audit


# ---------------------------------------------------------------------------------------------------
# Parity comparison
# ---------------------------------------------------------------------------------------------------

def compare_frames(built: pd.DataFrame, ref: pd.DataFrame, cols: Sequence[str], key: str = "snapshot_id") -> dict:
    a = built.set_index(key)
    b = ref.set_index(key)
    if a.index.has_duplicates or b.index.has_duplicates:
        raise ValueError("duplicate keys in parity comparison")
    common = b.index.intersection(a.index)
    a, b = a.loc[common], b.loc[common]
    per: dict[str, dict] = {}
    worst = 0.0
    nan_mismatch_total = 0
    for c in cols:
        if c not in a.columns or c not in b.columns:
            per[c] = {"missing": True}
            worst = float("inf")
            continue
        xa = pd.to_numeric(a[c], errors="coerce").to_numpy(dtype="float64")
        xb = pd.to_numeric(b[c], errors="coerce").to_numpy(dtype="float64")
        nm = int((np.isnan(xa) != np.isnan(xb)).sum())
        both = ~np.isnan(xa) & ~np.isnan(xb)
        d = float(np.max(np.abs(xa[both] - xb[both]))) if both.any() else 0.0
        per[c] = {"max_abs_diff": d, "nan_mismatch": nm, "ref_nan": int(np.isnan(xb).sum())}
        worst = max(worst, d)
        nan_mismatch_total += nm
    return {"n_rows": int(len(common)), "n_built": int(len(built)), "n_ref": int(len(ref)),
            "max_abs_diff": worst, "nan_mismatch_total": nan_mismatch_total, "per_feature": per}
