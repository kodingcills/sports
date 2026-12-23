"""WeatherNext 3 live fetcher for d0_00z_rev: d0 00Z + d-1 17Z runs and their revision features.

Query pattern (research/backfill_wn3_d1.py, research/backfill_wn3_d0_fall.py):
* SELECT init_time, grid lon/lat, f.hours, mean/p10/p90 temperature FROM table, UNNEST(forecast) f
* WHERE init_time IN (TIMESTAMP literals) AND ( ST_DWITHIN(geography, ST_GEOGPOINT(lon, lat), 4000) OR ... ),
  one literal ST_DWITHIN per station joined by OR, no JOIN and no CTE.
* Always dry-run first; the billed query carries maximum_bytes_billed = int(dry_est * 1.1) + 100 MB, and is
  refused before submission if the dry-run estimate exceeds the configured per-query byte cap.
* d0 00Z: init = D 00Z, hours 4..32. d-1 17Z: init = (D-1) 17Z, hours 11..40.

Revision features (research/train_wn3_d0_00z.py):
  wn3_rev_mean   = tmax_mean(00Z) - tmax_mean(d-1 17Z)
  wn3_rev_spread = tmax_spread(00Z) - tmax_spread(d-1 17Z)
  wn3_rev_prob   = gaussian bracket prob(00Z) - gaussian bracket prob(d-1 17Z),
                   sd = spread / 2.563103 clipped to [0.75, 15].

Arrival gating: a d0 00Z row is usable at an anchor only if the run's OBSERVED arrival time is <= the anchor
time. If 00Z has not been observed by a station's 06h anchor, that station-day 06h entry is skipped (never
back-filled with d-1).

This module never creates credentials or clients itself; the caller passes a BigQuery client. Importing it
does not import google.cloud.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

TABLE = "weather-518407.weathernext_3.weathernext_3_0_0_0p05deg"
RADIUS_M = 4000
MAX_GRID_DIST_KM = 6.0
MIN_DAY_HOURS = 18
BYTES_CAP_SLACK = 100_000_000
DEFAULT_PER_QUERY_CAP_BYTES = 20_000_000_000  # refuse any single billed query whose dry run exceeds 20 GB

STATIONS: dict[str, tuple[float, float]] = {  # station: (lat, lon)
    "KATL": (33.6403, -84.4269), "KAUS": (30.1830, -97.6799), "KBOS": (42.3606, -71.0106),
    "KDCA": (38.8483, -77.0342), "KDEN": (39.8466, -104.6562), "KDFW": (32.8974, -97.022),
    "KEWR": (40.6825, -74.1694), "KHOU": (29.6375, -95.2825), "KLAS": (36.0719, -115.1634),
    "KLAX": (33.9382, -118.3866), "KMDW": (41.7860, -87.7524), "KMIA": (25.7906, -80.3164),
    "KMSP": (44.8831, -93.2289), "KMSY": (29.9928, -90.2508), "KNYC": (40.7789, -73.9692),
    "KOKC": (35.3886, -97.6003), "KPHL": (39.8683, -75.2311), "KPHX": (33.4278, -112.0035),
    "KSAN": (32.7336, -117.1831), "KSAT": (29.5328, -98.4636), "KSDF": (38.1741, -85.7365),
    "KSEA": (47.4447, -122.3136), "KSFO": (37.6196, -122.3656), "KTTN": (40.2764, -74.8164),
}

# NWS CLI climate days are defined on Local Standard Time (LST) year-round.
LST_OFFSET_H: dict[str, int] = {
    "KATL": -5, "KBOS": -5, "KDCA": -5, "KEWR": -5, "KMIA": -5, "KNYC": -5, "KPHL": -5, "KSDF": -5, "KTTN": -5,
    "KAUS": -6, "KDFW": -6, "KHOU": -6, "KMDW": -6, "KMSP": -6, "KMSY": -6, "KOKC": -6, "KSAT": -6,
    "KDEN": -7, "KPHX": -7,
    "KLAS": -8, "KLAX": -8, "KSAN": -8, "KSEA": -8, "KSFO": -8,
}

RUN_D0_00Z = "d0_00z"
RUN_DM1_17Z = "dm1_17z"


class BytesCapExceeded(RuntimeError):
    """The dry-run estimate exceeds the configured per-query byte cap; nothing was billed."""


class WN3NotArrived(RuntimeError):
    """The requested WeatherNext run has not been observed to arrive; no query was issued."""


def run_init_utc(climate_date: dt.date, run: str) -> dt.datetime:
    if run == RUN_D0_00Z:
        return dt.datetime.combine(climate_date, dt.time(0, 0), tzinfo=dt.timezone.utc)
    if run == RUN_DM1_17Z:
        return dt.datetime.combine(climate_date - dt.timedelta(days=1), dt.time(17, 0), tzinfo=dt.timezone.utc)
    raise ValueError(f"unknown run {run!r}")


def run_hours(run: str) -> tuple[int, int]:
    if run == RUN_D0_00Z:
        return 4, 32
    if run == RUN_DM1_17Z:
        return 11, 40
    raise ValueError(f"unknown run {run!r}")


def build_clustered_sql(climate_dates: Sequence[dt.date], stations: Sequence[str], run: str,
                        table: str = TABLE) -> str:
    """Clustered SQL with literal ST_DWITHIN predicates joined by OR (no JOIN, no CTE)."""
    if not climate_dates or not stations:
        raise ValueError("need at least one climate date and one station")
    unknown = [s for s in stations if s not in STATIONS]
    if unknown:
        raise KeyError(f"unknown stations {unknown}")
    lits = []
    for d in sorted(set(climate_dates)):
        init = run_init_utc(d, run)
        lits.append("TIMESTAMP('" + init.strftime("%Y-%m-%d %H:00:00+00:00") + "')")
    ors = " OR ".join(
        f"ST_DWITHIN(geography, ST_GEOGPOINT({STATIONS[s][1]!r}, {STATIONS[s][0]!r}), {RADIUS_M})"
        for s in stations
    )
    h_min, h_max = run_hours(run)
    bt = chr(96)
    return (
        "SELECT\n"
        "  init_time,\n"
        "  ST_X(geography) AS glon,\n"
        "  ST_Y(geography) AS glat,\n"
        "  f.hours,\n"
        "  f.station_head_temperature_2m_mean AS t_mean,\n"
        "  f.station_head_temperature_2m_p10 AS t_p10,\n"
        "  f.station_head_temperature_2m_p90 AS t_p90\n"
        f"FROM {bt}{table}{bt}, UNNEST(forecast) AS f\n"
        f"WHERE init_time IN ({', '.join(lits)})\n"
        f"  AND ({ors})\n"
        f"  AND f.hours BETWEEN {h_min} AND {h_max}\n"
    )


def billed_cap_for(dry_est_bytes: int) -> int:
    return int(int(dry_est_bytes) * 1.1) + BYTES_CAP_SLACK


def _job_config(dry_run: bool, maximum_bytes_billed: int | None = None):
    from google.cloud import bigquery  # imported lazily; tests inject a fake module/client

    kw: dict[str, Any] = {"dry_run": dry_run, "use_query_cache": False}
    if maximum_bytes_billed is not None:
        kw["maximum_bytes_billed"] = int(maximum_bytes_billed)
    return bigquery.QueryJobConfig(**kw)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def k_to_f(k):
    return (np.asarray(k, dtype="float64") - 273.15) * 9.0 / 5.0 + 32.0


def process_rows(rows: Iterable[Mapping[str, Any]], climate_dates: Sequence[dt.date], stations: Sequence[str],
                 run: str) -> list[dict]:
    """Nearest grid cell per station (<= 6 km), LST climate-day hours, tmax/tmin aggregates (deg F)."""
    rows = list(rows)
    if not rows:
        return []
    df = pd.DataFrame(rows)
    df["init_time"] = pd.to_datetime(df["init_time"], utc=True)
    init_to_cdate = {pd.Timestamp(run_init_utc(d, run)): d for d in climate_dates}
    out: list[dict] = []
    for init_ts, g_init in df.groupby("init_time"):
        cdate = init_to_cdate.get(pd.Timestamp(init_ts))
        if cdate is None:
            continue
        cells = g_init[["glat", "glon"]].drop_duplicates().to_records(index=False)
        for stn in stations:
            slat, slon = STATIONS[stn]
            best_cell, best_dist = None, 1e9
            for glat, glon in cells:
                dist = haversine_km(slat, slon, float(glat), float(glon))
                if dist < best_dist:
                    best_dist, best_cell = dist, (glat, glon)
            if best_cell is None or best_dist > MAX_GRID_DIST_KM:
                continue
            sub = g_init[(g_init["glat"] == best_cell[0]) & (g_init["glon"] == best_cell[1])].copy()
            valid_utc = pd.Timestamp(init_ts) + pd.to_timedelta(sub["hours"].astype(int), unit="h")
            valid_lst = valid_utc + pd.to_timedelta(LST_OFFSET_H[stn], unit="h")
            sub["lst_date"] = valid_lst.dt.date
            sub["lst_hour"] = valid_lst.dt.hour
            day_sub = sub[sub["lst_date"] == cdate]
            if len(day_sub) < MIN_DAY_HOURS:
                continue
            t_mean_f = k_to_f(day_sub["t_mean"].to_numpy(dtype="float64"))
            t_p10_f = k_to_f(day_sub["t_p10"].to_numpy(dtype="float64"))
            t_p90_f = k_to_f(day_sub["t_p90"].to_numpy(dtype="float64"))
            lst_h = day_sub["lst_hour"].to_numpy(dtype="int64")
            pk = int(np.argmax(t_mean_f))
            tmax_mean, tmin_mean = float(t_mean_f[pk]), float(np.min(t_mean_f))
            tmax_p10, tmax_p90 = float(np.max(t_p10_f)), float(np.max(t_p90_f))
            out.append({
                "station_id": stn,
                "climate_date": cdate.isoformat(),
                "run": run,
                "wn3_init_time_utc": pd.Timestamp(init_ts).isoformat(),
                "wn3_grid_dist_km": round(best_dist, 3),
                "wn3_n_hours": int(len(day_sub)),
                "wn3_tmax_mean_f": tmax_mean,
                "wn3_tmax_p10_f": tmax_p10,
                "wn3_tmax_p90_f": tmax_p90,
                "wn3_tmax_spread_f": tmax_p90 - tmax_p10,
                "wn3_tmax_upper_skew_f": tmax_p90 - tmax_mean,
                "wn3_tmax_lower_skew_f": tmax_mean - tmax_p10,
                "wn3_tmin_mean_f": tmin_mean,
                "wn3_dtr_f": tmax_mean - tmin_mean,
                "wn3_peak_hour_lst": int(lst_h[pk]),
            })
    return out


def _norm_cdf(x):
    from scipy.special import ndtr

    return ndtr(x)


def gaussian_bracket_prob(mu, spread_p90_p10, lo, hi, stype) -> tuple[np.ndarray, np.ndarray]:
    mu = np.asarray(mu, dtype="float64")
    spread_p90_p10 = np.asarray(spread_p90_p10, dtype="float64")
    lo = np.asarray(lo, dtype="float64")
    hi = np.asarray(hi, dtype="float64")
    stype = np.asarray(stype).astype(str)
    sd = np.clip(spread_p90_p10 / 2.563103, 0.75, 15.0)
    mid = np.where(stype == "between", 0.5 * (lo + hi), np.where(stype == "greater", lo + 0.5, hi - 0.5))
    b_rel = (mid - mu) / sd
    p = np.full(len(mu), np.nan, dtype="float64")
    m_bet, m_gt, m_lt = stype == "between", stype == "greater", stype == "less"
    p[m_bet] = _norm_cdf((hi[m_bet] + 0.5 - mu[m_bet]) / sd[m_bet]) - _norm_cdf((lo[m_bet] - 0.5 - mu[m_bet]) / sd[m_bet])
    p[m_gt] = 1.0 - _norm_cdf((lo[m_gt] + 0.5 - mu[m_gt]) / sd[m_gt])
    p[m_lt] = _norm_cdf((hi[m_lt] - 0.5 - mu[m_lt]) / sd[m_lt])
    return b_rel, np.clip(p, 1e-4, 1.0 - 1e-4)


def revision_features(d0: pd.DataFrame, dm1: pd.DataFrame, brackets: pd.DataFrame) -> pd.DataFrame:
    """Bracket-level frame with d0 00Z WN3 features and wn3_rev_mean / wn3_rev_spread / wn3_rev_prob.

    d0, dm1: one row per (station_id, climate_date) from process_rows for each run.
    brackets: rows with station_id, climate_date, floor_strike, cap_strike, strike_type, p_market,
              nbm_tmax_f, hrrr_day_max_f, temp_now_f, nbm_sd_f (the non-WN3 columns are passed through).
    """
    keys = ["station_id", "climate_date"]
    a = d0[keys + ["wn3_tmax_mean_f", "wn3_tmax_spread_f", "wn3_tmax_upper_skew_f", "wn3_tmax_lower_skew_f",
                   "wn3_dtr_f", "wn3_peak_hour_lst"]].copy()
    b = dm1[keys + ["wn3_tmax_mean_f", "wn3_tmax_spread_f"]].rename(
        columns={"wn3_tmax_mean_f": "wn3_tmax_mean_f_d1", "wn3_tmax_spread_f": "wn3_tmax_spread_f_d1"})
    for f in (a, b):
        f["climate_date"] = f["climate_date"].astype(str)
    br = brackets.copy()
    br["climate_date"] = br["climate_date"].astype(str)
    df = br.merge(a, on=keys, how="left").merge(b, on=keys, how="left")
    df["wn3_minus_nbm"] = df["wn3_tmax_mean_f"] - df["nbm_tmax_f"]
    df["wn3_minus_hrrr"] = df["wn3_tmax_mean_f"] - df["hrrr_day_max_f"]
    df["wn3_minus_temp_now"] = df["wn3_tmax_mean_f"] - df["temp_now_f"]
    df["wn3_spread_ratio_nbm"] = df["wn3_tmax_spread_f"] / (2.563103 * df["nbm_sd_f"].clip(lower=0.5))
    lo = df["floor_strike"].to_numpy(dtype="float64")
    hi = df["cap_strike"].to_numpy(dtype="float64")
    stype = df["strike_type"].astype(str).to_numpy()
    b_rel_00, b_p_00 = gaussian_bracket_prob(df["wn3_tmax_mean_f"], df["wn3_tmax_spread_f"], lo, hi, stype)
    _, b_p_d1 = gaussian_bracket_prob(df["wn3_tmax_mean_f_d1"], df["wn3_tmax_spread_f_d1"], lo, hi, stype)
    df["b_rel_wn3"] = b_rel_00
    df["b_p_wn3"] = b_p_00
    df["b_p_wn3_minus_mkt"] = df["b_p_wn3"] - df["p_market"]
    df["wn3_rev_mean"] = df["wn3_tmax_mean_f"] - df["wn3_tmax_mean_f_d1"]
    df["wn3_rev_spread"] = df["wn3_tmax_spread_f"] - df["wn3_tmax_spread_f_d1"]
    df["wn3_rev_prob"] = df["b_p_wn3"] - b_p_d1
    return df


def d0_usable_at_anchor(observed_arrival_utc: dt.datetime | None, anchor_utc: dt.datetime) -> bool:
    """True only if the d0 00Z run was OBSERVED present at or before the anchor (no init+8.5h assumption)."""
    if observed_arrival_utc is None:
        return False
    if observed_arrival_utc.tzinfo is None or anchor_utc.tzinfo is None:
        raise ValueError("arrival and anchor times must be timezone-aware")
    return observed_arrival_utc <= anchor_utc


@dataclass
class FetchResult:
    records: list[dict]
    dry_run_bytes: int
    maximum_bytes_billed: int
    bytes_billed: int
    from_cache: bool


class WN3LiveFetcher:
    """Cached, dry-run-first, byte-capped fetcher. The client is injected (never built here)."""

    def __init__(self, client: Any, cache_dir: Path | str, per_query_cap_bytes: int = DEFAULT_PER_QUERY_CAP_BYTES,
                 job_config_factory=_job_config):
        self.client = client
        self.cache_dir = Path(cache_dir)
        self.per_query_cap_bytes = int(per_query_cap_bytes)
        self._cfg = job_config_factory
        self.bytes_billed_total = 0

    def _cache_path(self, climate_date: dt.date, run: str) -> Path:
        return self.cache_dir / f"wn3_{run}_{climate_date.isoformat()}.json"

    def fetch_run(self, climate_date: dt.date, run: str, stations: Sequence[str] = tuple(STATIONS),
                  observed_arrival_utc: dt.datetime | None = None, require_observed_arrival: bool = True) -> FetchResult:
        stations = list(stations)
        cp = self._cache_path(climate_date, run)
        if cp.exists():
            cached = json.loads(cp.read_text())
            if set(stations) <= set(cached["stations_requested"]):
                recs = [r for r in cached["records"] if r["station_id"] in set(stations)]
                return FetchResult(recs, 0, 0, 0, True)
        if require_observed_arrival and observed_arrival_utc is None:
            raise WN3NotArrived(f"{run} for {climate_date} not observed; refusing to query")
        sql = build_clustered_sql([climate_date], stations, run)
        dry = self.client.query(sql, job_config=self._cfg(True))
        dry_est = int(getattr(dry, "total_bytes_processed", 0) or 0)
        if dry_est > self.per_query_cap_bytes:
            raise BytesCapExceeded(f"dry-run estimate {dry_est} B exceeds cap {self.per_query_cap_bytes} B")
        cap = billed_cap_for(dry_est)
        job = self.client.query(sql, job_config=self._cfg(False, cap))
        rows = [dict(r) for r in job.result()]
        billed = int(getattr(job, "total_bytes_billed", 0) or 0)
        self.bytes_billed_total += billed
        recs = process_rows(rows, [climate_date], stations, run)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_suffix(".tmp")
        tmp.write_text(json.dumps({"climate_date": climate_date.isoformat(), "run": run,
                                   "stations_requested": stations,
                                   "observed_arrival_utc": None if observed_arrival_utc is None
                                   else observed_arrival_utc.isoformat(),
                                   "dry_run_bytes": dry_est, "maximum_bytes_billed": cap,
                                   "bytes_billed": billed, "records": recs}, indent=1))
        os.replace(tmp, cp)
        return FetchResult(recs, dry_est, cap, billed, False)
