"""Challenger v1.1 point-in-time feature groups (``features.v11_names``), merged onto the Milestone-3 frame.

Every source row is read through ``available_at_ts <= as_of_ts`` of its own snapshot, and every
aggregate is computed per snapshot over the rows that snapshot may see (never across snapshots), so a
snapshot's features are a pure function of what was available at its as_of; G1 perturbs every later row
of every table read here (``asos_observations``, ``nwp_point_forecasts`` incl. NBM qmd, ``cli_reports``,
``afd_products``). Floating-point aggregates are done in pandas on sorted rows (SQL returns rows or exact
integer aggregates only), so results do not depend on DuckDB's thread scheduling.

* ``intra``: OLS temperature slopes over 30 min / 1 / 2 / 3 h of every T-group row (5-min HFMETAR + hourly
  METAR/SPECI), curvature, drop of the 15-min mean below the day's observed max, minutes since that max,
  max of the last hour vs the day max, a "has peaked" indicator, obs count, 3-h trends of dew point,
  wind speed / direction (shift), altimeter and sky cover, ceiling, visibility, present-weather flags, and
  solar geometry (elevation now and at noon, hours since solar noon, hours to sunset, remaining
  clear-sky insolation fraction, day length).
* ``afd``: lexicon flags (``v11.afd``) of the newest Area Forecast Discussion of the station's office.
* ``ens``: NBM qmd TMAX percentiles of the newest available cycle (median, IQR, 10-90 width, Bowley
  skew, upside over M_t, mass below M_t), multi-source skewness / MAD / MOS-minus-dynamical disagreement,
  distance of the consensus and of the qmd median to the nearest exact bracket edge, and per bracket the
  qmd-implied probability conditioned on T >= M_t and its log-odds gap to the market.
* ``stn``: static descriptors (``v11.stations``) and walk-forward station climate: 30-day NBM TMAX bias
  and error spread against the first final CLI known at as_of, 30-day mean / sd of the CLI high, mean
  diurnal range and median local hour of the daily max from hourly METAR T-groups, anomaly of the
  consensus vs the recent mean, hours to the station's recent peak hour, and a water-relative onshore
  wind component (generic across stations).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.stats import norm

from sports.contracts.metar import parse_metar_weather
from sports.features.guidance import MAX_SOURCES
from sports.features.v11_names import V11_BRACKET_COLUMNS, V11_EVENT_COLUMNS
from sports.ingest.snapshots import _EVENTS_SQL, _STATION_OFF

from . import afd as afd_lex
from . import guard
from .stations import descriptors, solar_position

KEY = ["event_ticker", "as_of_ts"]
QMD_Q = (10, 25, 50, 75, 90)
_Z = norm.ppf(np.array(QMD_Q) / 100.0)
ROLL_DAYS = 30
MIN_HOURLY_PER_DAY = 18


def _tc_to_f(tc):
    return np.asarray(tc, dtype="float64") / 10.0 * 9.0 / 5.0 + 32.0


def _k_to_f(k):
    return (np.asarray(k, dtype="float64") - 273.15) * 9.0 / 5.0 + 32.0


def _ev_sql(con, spine: str) -> str:
    con.execute("CREATE OR REPLACE TEMP TABLE _snap_offsets (station_id VARCHAR, off INTEGER)")
    con.executemany("INSERT INTO _snap_offsets VALUES (?, ?)", sorted(_STATION_OFF.items()))
    return _EVENTS_SQL.format(spine=spine)


def _events(con, ev: str) -> pd.DataFrame:
    return con.execute(f"SELECT * FROM ({ev}) ORDER BY event_ticker, as_of_ts").df()


# --------------------------------------------------------------------------
# METAR text helpers (body only, before RMK)
# --------------------------------------------------------------------------
_ALT = re.compile(r"\bA(\d{4})\b")
_CEIL = re.compile(r"\b(BKN|OVC|VV)(\d{3})\b")
_VIS = re.compile(r"\s(M?)(?:(\d{1,2}) )?(?:(\d{1,2})/(\d{1,2})|(\d{1,2}))SM\b")
_WX = re.compile(r"^(?:[-+]|VC)?(?:MI|BC|PR|DR|BL|SH|TS|FZ)?(?:DZ|RA|SN|SG|IC|PL|GR|GS|UP|BR|FG|FU|VA|DU|SA|HZ|PY|PO|SQ|FC|SS|DS)+$|^(?:[-+]|VC)?TS$")


def metar_extras(raw: str) -> dict:
    body = raw.partition(" RMK")[0]
    a = _ALT.search(body)
    c = [int(m.group(2)) * 100 for m in _CEIL.finditer(body)]
    v = _VIS.search(" " + body)
    vis = np.nan
    if v:
        whole = float(v.group(2)) if v.group(2) else 0.0
        if v.group(3):
            vis = whole + float(v.group(3)) / max(float(v.group(4)), 1.0)
        elif v.group(5):
            vis = float(v.group(5))
    toks = [t for t in body.split() if _WX.match(t)]
    wx = " ".join(toks)
    w = parse_metar_weather(raw)
    return {"alt": float(a.group(1)) / 100.0 if a else np.nan, "ceiling_kft": (min(c) / 1000.0) if c else 30.0,
            "vis_sm": vis, "wx_precip": float(bool(re.search(r"DZ|RA|SN|PL|GR|GS|UP|SG|IC", wx))),
            "wx_ts": float("TS" in wx), "wx_fog": float(bool(re.search(r"FG|BR|HZ", wx))),
            "wdir": np.nan if w.wind_dir_deg is None else w.wind_dir_deg,
            "wspd": np.nan if w.wind_speed_kt is None else w.wind_speed_kt,
            "sky": np.nan if w.sky_cover is None else w.sky_cover,
            "dew_f": np.nan if w.dewpoint_tenth_c is None else float(_tc_to_f(w.dewpoint_tenth_c))}


# --------------------------------------------------------------------------
# intra: intraday physics + censoring + solar
# --------------------------------------------------------------------------
def _ols_slope(g: pd.DataFrame, x: str, y: str, mask: np.ndarray, keys: pd.DataFrame, span_min: float) -> pd.Series:
    s = g[mask]
    k = s[KEY]
    xx, yy = s[x].to_numpy(), s[y].to_numpy()
    t = pd.DataFrame({"n": 1.0, "sx": xx, "sy": yy, "sxx": xx * xx, "sxy": xx * yy, "xmin": xx, "xmax": xx})
    t[KEY] = k.to_numpy()
    a = t.groupby(KEY, sort=True).agg(n=("n", "sum"), sx=("sx", "sum"), sy=("sy", "sum"), sxx=("sxx", "sum"),
                                       sxy=("sxy", "sum"), xmin=("xmin", "min"), xmax=("xmax", "max"))
    den = a["n"] * a["sxx"] - a["sx"] ** 2
    slope = (a["n"] * a["sxy"] - a["sx"] * a["sy"]) / den.where(den > 1e-12)
    ok = (a["n"] >= 3) & ((a["xmax"] - a["xmin"]) >= span_min)
    return slope.where(ok).reindex(pd.MultiIndex.from_frame(keys))


def intra_features(con, ev: str) -> pd.DataFrame:
    e = _events(con, ev)
    d = con.execute(f"""
        WITH ev AS ({ev})
        SELECT e.event_ticker, e.as_of_ts, e.d0, r.obs_ts, r.report_kind, r.tgroup_tenth_c,
               CASE WHEN r.report_kind <> 'HFMETAR' THEN r.raw_text END AS raw_text
        FROM ev e JOIN asos_observations r
          ON r.station_id = e.station_id AND r.available_at_ts <= e.as_of_ts
         AND r.obs_ts >= least(e.d0, e.as_of_ts - INTERVAL 4 HOUR)
         AND r.report_kind IN ('METAR', 'SPECI', 'HFMETAR')""").df()
    keys = e[KEY]
    out = pd.DataFrame(index=pd.MultiIndex.from_frame(keys))
    if not d.empty:
        kr = d["report_kind"].map({"METAR": 0, "SPECI": 1, "HFMETAR": 2})
        d = d.assign(_k=kr).sort_values(KEY + ["obs_ts", "_k"], kind="mergesort").reset_index(drop=True)
        d["obs_ts"] = pd.to_datetime(d["obs_ts"])
        t = d[d["tgroup_tenth_c"].notna()].copy()
        t["T"] = _tc_to_f(t["tgroup_tenth_c"])
        last = t.groupby(KEY, sort=True)["obs_ts"].transform("max")
        t["x"] = (t["obs_ts"] - last).dt.total_seconds() / 3600.0  # hours relative to the newest T row (<= 0)
        for name, w in (("tslope_30m", 0.5), ("tslope_1h", 1.0), ("tslope_2h", 2.0), ("tslope_3h", 3.0)):
            out[name] = _ols_slope(t, "x", "T", (t["x"] >= -w - 1e-9).to_numpy(), keys, w / 2.0).to_numpy()
        out["tcurv_1h3h"] = out["tslope_1h"] - out["tslope_3h"]
        day = t[t["obs_ts"] >= pd.to_datetime(t["d0"])]
        g = day.groupby(KEY, sort=True)
        dmax = g["T"].max()
        day = day.assign(_dmax=g["T"].transform("max"))
        at_max = day[day["T"] >= day["_dmax"] - 1e-9].groupby(KEY, sort=True)["obs_ts"].max()
        asof = pd.to_datetime(pd.Series(dmax.index.get_level_values("as_of_ts"), index=dmax.index))
        msm = (asof - at_max.reindex(dmax.index)).dt.total_seconds() / 60.0
        now15 = t[t["x"] >= -0.25].groupby(KEY, sort=True)["T"].mean()
        max1h = t[t["x"] >= -1.0].groupby(KEY, sort=True)["T"].max()
        n1h = t[t["x"] >= -1.0].groupby(KEY, sort=True)["T"].size()
        idx = out.index
        out["min_since_tmax"] = msm.reindex(idx).to_numpy()
        out["t_drop_15m"] = (now15.reindex(idx) - dmax.reindex(idx)).to_numpy()
        out["max_1h_minus_daymax"] = (max1h.reindex(idx) - dmax.reindex(idx)).to_numpy()
        out["n_obs_1h"] = n1h.reindex(idx).fillna(0).to_numpy(dtype="float64")
        out["peaked"] = ((out["min_since_tmax"] >= 60) & (out["tslope_1h"] < 0) & (out["t_drop_15m"] <= -1.0)
                         ).astype("float64").where(out["min_since_tmax"].notna())
        # hourly METAR / SPECI text: newest vs ~3 h earlier
        h = d[d["report_kind"].isin(["METAR", "SPECI"]) & d["raw_text"].notna()].copy()
        if not h.empty:
            ex = pd.DataFrame([metar_extras(x) for x in h["raw_text"]], index=h.index)
            h = pd.concat([h[KEY + ["obs_ts"]], ex], axis=1)
            newest = h.groupby(KEY, sort=True).tail(1).set_index(KEY)
            q = newest.reset_index()[KEY + ["obs_ts"]].assign(target=lambda z: z["obs_ts"] - pd.Timedelta(hours=3))
            q["_g"] = q["event_ticker"] + "|" + q["as_of_ts"].astype(str)
            r = h.rename(columns={"obs_ts": "ref_ts"}).copy()
            r["_g"] = r["event_ticker"] + "|" + r["as_of_ts"].astype(str)
            j = pd.merge_asof(q.sort_values("target"), r.sort_values("ref_ts").drop(columns=KEY), left_on="target",
                              right_on="ref_ts", by="_g", direction="nearest", tolerance=pd.Timedelta(minutes=40))
            j = j.set_index(KEY).reindex(newest.index)
            for c in ("ceiling_kft", "vis_sm", "wx_precip", "wx_ts", "wx_fog"):
                out[c] = newest[c].reindex(idx).to_numpy()
            out["dew_trend_3h"] = (newest["dew_f"] - j["dew_f"]).reindex(idx).to_numpy()
            out["wind_speed_trend_3h"] = (newest["wspd"] - j["wspd"]).reindex(idx).to_numpy()
            dd = np.abs(((newest["wdir"] - j["wdir"]) + 180.0) % 360.0 - 180.0)
            out["wind_shift_3h"] = dd.reindex(idx).to_numpy()
            out["alt_trend_3h"] = ((newest["alt"] - j["alt"]) * 100.0).reindex(idx).to_numpy()
            out["sky_trend_3h"] = (newest["sky"] - j["sky"]).reindex(idx).to_numpy()
    for c in ("tslope_30m", "tslope_1h", "tslope_2h", "tslope_3h", "tcurv_1h3h", "t_drop_15m", "min_since_tmax",
              "max_1h_minus_daymax", "peaked", "n_obs_1h", "dew_trend_3h", "wind_shift_3h", "wind_speed_trend_3h",
              "alt_trend_3h", "sky_trend_3h", "ceiling_kft", "vis_sm", "wx_precip", "wx_ts", "wx_fog"):
        if c not in out:
            out[c] = np.nan
    st = descriptors(e["station_id"])
    sol = solar_position(st["lat"].to_numpy(), st["lon"].to_numpy(), e["as_of_ts"])
    for k, v in sol.items():
        out[k] = v
    return out.reset_index()


# --------------------------------------------------------------------------
# afd
# --------------------------------------------------------------------------
def afd_features(con, ev: str) -> pd.DataFrame:
    e = _events(con, ev)
    tabs = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    out = pd.DataFrame(index=pd.MultiIndex.from_frame(e[KEY]))
    if "afd_products" in tabs:
        con.execute("CREATE OR REPLACE TEMP TABLE _wfo (station_id VARCHAR, wfo VARCHAR)")
        con.executemany("INSERT INTO _wfo VALUES (?, ?)", sorted(guard.DEV_WFO.items()))
        a = con.execute(f"""
            WITH ev AS ({ev})
            SELECT e.event_ticker, e.as_of_ts, a.issued_utc, a.raw_text_sha256, a.raw_text
            FROM ev e JOIN _wfo w ON w.station_id = e.station_id
            JOIN afd_products a ON a.wfo = w.wfo AND a.available_at_ts <= e.as_of_ts
             AND a.available_at_ts >= e.as_of_ts - INTERVAL 2 DAY
            QUALIFY row_number() OVER (PARTITION BY e.event_ticker, e.as_of_ts
                                       ORDER BY a.issued_utc DESC, a.raw_text_sha256) = 1""").df()
        if not a.empty:
            uniq = a.drop_duplicates("raw_text_sha256")
            fl = pd.DataFrame([afd_lex.flags(t) for t in uniq["raw_text"]], index=uniq["raw_text_sha256"].to_numpy())
            a = a.drop(columns="raw_text").merge(fl, left_on="raw_text_sha256", right_index=True, how="left")
            a["afd_age_h"] = (pd.to_datetime(a["as_of_ts"]) - pd.to_datetime(a["issued_utc"])).dt.total_seconds() / 3600
            a = a.set_index(KEY)
            for c in list(fl.columns) + ["afd_age_h"]:
                out[c] = a[c].reindex(out.index).to_numpy()
    for c in ["afd_age_h"] + afd_lex.FLAG_NAMES + ["afd_update", "afd_n_flags"]:
        if c not in out:
            out[c] = np.nan
    out["has_afd"] = out["afd_age_h"].notna().astype("float64")
    return out.reset_index()


# --------------------------------------------------------------------------
# ens: NBM qmd percentiles (raw); derived with the M3 frame in ``derive``
# --------------------------------------------------------------------------
def qmd_raw(con, ev: str) -> pd.DataFrame:
    e = _events(con, ev)
    d = con.execute(f"""
        WITH ev AS ({ev})
        SELECT e.event_ticker, e.as_of_ts, r.init_ts, r.quantile, r.value, r.available_at_ts
        FROM ev e JOIN nwp_point_forecasts r
          ON r.station_id = e.station_id AND r.available_at_ts <= e.as_of_ts AND r.source = 'NBM_QMD'
         AND r.var = 'TMAX' AND r.valid_ts = CAST(e.climate_date AS TIMESTAMP) + INTERVAL 30 HOUR
        QUALIFY r.init_ts = max(r.init_ts) OVER (PARTITION BY e.event_ticker, e.as_of_ts)""").df()
    out = pd.DataFrame(index=pd.MultiIndex.from_frame(e[KEY]))
    if not d.empty:
        d["q"] = (d["quantile"] * 100).round().astype(int)
        d = d.sort_values(KEY + ["q"], kind="mergesort")
        p = d.pivot_table(index=KEY, columns="q", values="value", aggfunc="first")
        av = d.groupby(KEY, sort=True)["available_at_ts"].max()
        for q in QMD_Q:
            out[f"qmd_q{q}_f"] = _k_to_f(p[q].reindex(out.index)) if q in p else np.nan
        out["qmd_avail"] = av.reindex(out.index).to_numpy()
    else:
        for q in QMD_Q:
            out[f"qmd_q{q}_f"] = np.nan
        out["qmd_avail"] = pd.NaT
    return out.reset_index()


def qmd_cdf(x: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """CDF of the NBM qmd distribution at x (one row of five increasing quantiles per x).

    Piecewise linear in z = Phi^-1(F) through (q_k, z_k), the first and last segments extended beyond
    q10 / q90 (normal-shaped tails), F = Phi(z); +-inf map to 1 / 0; NaN where a quantile is missing."""
    x = np.asarray(x, dtype="float64")
    Q = np.maximum.accumulate(np.asarray(Q, dtype="float64"), axis=1) + np.arange(len(QMD_Q)) * 1e-3
    n = len(x)
    xf = np.where(np.isfinite(x), x, 0.0)
    k = np.clip((xf[:, None] >= Q[:, 1:-1]).sum(axis=1), 0, len(QMD_Q) - 2)
    r = np.arange(n)
    lo, hi = Q[r, k], Q[r, k + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        z = _Z[k] + (xf - lo) * (_Z[k + 1] - _Z[k]) / (hi - lo)
    F = norm.cdf(z)
    ok = np.all(np.isfinite(Q), axis=1)
    F = np.where(np.isposinf(x), 1.0, np.where(np.isneginf(x), 0.0, F))
    return np.where(ok & ~np.isnan(x), F, np.nan)


# --------------------------------------------------------------------------
# stn: walk-forward station climate (raw)
# --------------------------------------------------------------------------
def station_raw(con, ev: str) -> pd.DataFrame:
    e = _events(con, ev)
    lab = con.execute(f"""
        WITH ev AS ({ev}),
        cli AS (
            SELECT e.event_ticker, e.as_of_ts, c.summary_date AS d,
                   arg_min(c.maximum_f, c.available_at_ts) AS tmax
            FROM ev e JOIN cli_reports c
              ON c.station_id = e.station_id AND c.available_at_ts <= e.as_of_ts AND NOT c.is_preliminary
             AND c.maximum_f IS NOT NULL AND c.summary_date < e.climate_date
             AND c.summary_date >= e.climate_date - INTERVAL {ROLL_DAYS} DAY
            GROUP BY ALL),
        nbm AS (
            SELECT e.event_ticker, e.as_of_ts, CAST(r.init_ts AS DATE) AS d, r.value AS nbm_k
            FROM ev e JOIN nwp_point_forecasts r
              ON r.station_id = e.station_id AND r.available_at_ts <= e.as_of_ts AND r.source = 'NBM_CORE'
             AND r.var = 'TMAX' AND r.member = 'det' AND hour(r.init_ts) = 0
             AND r.valid_ts = r.init_ts + INTERVAL 24 HOUR
             AND CAST(r.init_ts AS DATE) < e.climate_date
             AND CAST(r.init_ts AS DATE) >= e.climate_date - INTERVAL {ROLL_DAYS} DAY)
        SELECT c.event_ticker, c.as_of_ts, c.d, c.tmax, n.nbm_k
        FROM cli c LEFT JOIN nbm n USING (event_ticker, as_of_ts, d)""").df()
    # hourly METAR T-groups of the previous ROLL_DAYS LST days (exact integer aggregates in SQL)
    day = con.execute(f"""
        WITH ev AS ({ev}),
        o AS (
            SELECT e.event_ticker, e.as_of_ts,
                   CAST(r.obs_ts + to_hours(so.off) AS DATE) AS d,
                   r.tgroup_tenth_c AS t,
                   hour(r.obs_ts + to_hours(so.off)) * 60 + minute(r.obs_ts + to_hours(so.off)) AS mday
            FROM ev e JOIN _snap_offsets so ON so.station_id = e.station_id
            JOIN asos_observations r
              ON r.station_id = e.station_id AND r.available_at_ts <= e.as_of_ts AND r.report_kind = 'METAR'
             AND r.tgroup_tenth_c IS NOT NULL AND r.obs_ts >= e.d0 - INTERVAL {ROLL_DAYS} DAY AND r.obs_ts < e.d0)
        SELECT event_ticker, as_of_ts, d, max(t) AS tx, min(t) AS tn, count(*) AS n,
               9999 - max((CAST(t AS BIGINT) + 1000) * 10000 + (9999 - mday)) % 10000 AS mod_at_max
        FROM o GROUP BY ALL HAVING count(*) >= {MIN_HOURLY_PER_DAY}""").df()
    idx = pd.MultiIndex.from_frame(e[KEY])
    out = pd.DataFrame(index=idx)
    if not lab.empty:
        lab = lab.sort_values(KEY + ["d"], kind="mergesort")
        lab["err"] = _k_to_f(lab["nbm_k"]) - lab["tmax"]
        g = lab.groupby(KEY, sort=True)
        out["stn_tmax_mean_30d"] = g["tmax"].mean().reindex(idx).to_numpy()
        out["stn_tmax_sd_30d"] = g["tmax"].std().reindex(idx).to_numpy()
        n_err = g["err"].count().reindex(idx)
        out["stn_nbm_bias_30d"] = g["err"].mean().reindex(idx).where(n_err >= 7).to_numpy()
        out["stn_nbm_err_sd_30d"] = g["err"].std().reindex(idx).where(n_err >= 7).to_numpy()
    if not day.empty:
        day = day.sort_values(KEY + ["d"], kind="mergesort")
        day["dtr"] = (day["tx"] - day["tn"]) * 0.18
        day["hx"] = day["mod_at_max"] / 60.0
        g = day.groupby(KEY, sort=True)
        nd = g["dtr"].count().reindex(idx)
        out["stn_dtr_30d"] = g["dtr"].mean().reindex(idx).where(nd >= 7).to_numpy()
        out["stn_peak_hour_30d"] = g["hx"].median().reindex(idx).where(nd >= 7).to_numpy()
    for c in ("stn_tmax_mean_30d", "stn_tmax_sd_30d", "stn_nbm_bias_30d", "stn_nbm_err_sd_30d", "stn_dtr_30d",
              "stn_peak_hour_30d"):
        if c not in out:
            out[c] = np.nan
    return out.reset_index()


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------
def build_v11_raw(con, spine: str) -> pd.DataFrame:
    """Event-level raw v1.1 columns keyed by (event_ticker, as_of_ts)."""
    ev = _ev_sql(con, spine)
    parts = [intra_features(con, ev), afd_features(con, ev), qmd_raw(con, ev), station_raw(con, ev)]
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on=KEY, how="outer")
    return out.sort_values(KEY, kind="mergesort").reset_index(drop=True)


def _logit(p):
    q = np.clip(np.asarray(p, dtype="float64"), 1e-4, 1 - 1e-4)
    return np.log(q / (1 - q))


def derive(frame: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Merge the raw v1.1 columns onto the market-level Milestone-3 frame and derive the rest."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        return _derive(frame.merge(raw, on=KEY, how="left", suffixes=("", "_v11")).copy()).copy()


def _derive(f: pd.DataFrame) -> pd.DataFrame:
    st = descriptors(f["station_id"])
    for c in ("stn_lat", "stn_elev_m", "stn_water_logkm", "stn_water_w"):
        f[c] = st[c].to_numpy()
    # generic water-relative onshore component (calm / variable wind -> 0)
    # (wind_sin, wind_cos) is the unit vector of the direction the wind blows FROM, (0, 0) when calm or
    # variable; the projection on the water body's onshore bearing is 0 for an inland station (weight ~0)
    bear = np.deg2rad(np.nan_to_num(st["water_bearing_deg"].to_numpy(dtype="float64"), nan=0.0))
    ws = f["wind_speed_kt"].to_numpy(dtype="float64")
    proj = f["wind_sin"].to_numpy(dtype="float64") * np.sin(bear) + f["wind_cos"].to_numpy(dtype="float64") * np.cos(bear)
    w = np.where(np.isfinite(st["water_bearing_deg"].to_numpy(dtype="float64")), f["stn_water_w"].to_numpy(), 0.0)
    f["onshore_comp_generic"] = ws * proj * w
    f["stn_anom_cons"] = f["cons_mean_f"] - f["stn_tmax_mean_30d"]
    f["hours_to_stn_peak"] = f["stn_peak_hour_30d"] - f["lst_hour"]
    # multi-source distribution shape
    mx = f[MAX_SOURCES].to_numpy(dtype="float64")
    n = np.isfinite(mx).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.nanmean(mx, axis=1)
        sd = np.sqrt(np.nanmean((mx - mu[:, None]) ** 2, axis=1))
        sk = np.nanmean((mx - mu[:, None]) ** 3, axis=1) / sd ** 3
        med = np.nanmedian(mx, axis=1)
        mad = np.nanmedian(np.abs(mx - med[:, None]), axis=1)
    f["cons_skew"] = np.where((n >= 3) & (sd > 0.05), sk, np.nan)
    f["cons_mad_f"] = np.where(n >= 2, mad, np.nan)
    mos = f[["lamp_max_f", "gfsmos_tmax_f", "nbs_tmax_f", "nbe_tmax_f"]].astype("float64").mean(axis=1, skipna=True)
    dyn = f[["nbm_tmax_f", "hrrr_day_max_f", "gefs_mean_f", "aigfs_max_f"]].astype("float64").mean(axis=1, skipna=True)
    f["mos_minus_dyn"] = mos - dyn
    # NBM qmd
    Q = f[[f"qmd_q{q}_f" for q in QMD_Q]].to_numpy(dtype="float64")
    has = np.all(np.isfinite(Q), axis=1)
    f["has_qmd"] = has.astype("float64")
    q10, q25, q50, q75, q90 = (Q[:, i] for i in range(5))
    w80 = q90 - q10
    f["qmd_iqr_f"] = q75 - q25
    f["qmd_w80_f"] = w80
    with np.errstate(invalid="ignore", divide="ignore"):
        f["qmd_skew"] = np.where(w80 > 0.05, ((q90 - q50) - (q50 - q10)) / w80, 0.0)
    f.loc[~has, "qmd_skew"] = np.nan
    f["qmd_q50_minus_nbm"] = q50 - f["nbm_tmax_f"].to_numpy(dtype="float64")
    M = f["running_max_f"].to_numpy(dtype="float64")
    f["qmd_up_q50"] = q50 - M
    f["qmd_up_q90"] = q90 - M
    f["qmd_p_below_mt"] = np.where(has & np.isfinite(M), qmd_cdf(np.where(np.isfinite(M), M, 0.0), Q), np.nan)
    f["qmd_age_h"] = (pd.to_datetime(f["as_of_ts"]) - pd.to_datetime(f["qmd_avail"])).dt.total_seconds() / 3600.0
    # bracket edges (exact 0.1 C -> F cells; open tails infinite)
    lo = f["b_exact_lo_edge"].to_numpy(dtype="float64")
    hi = f["b_exact_hi_edge"].to_numpy(dtype="float64")
    lo_i = np.where(np.isfinite(lo), lo, -np.inf)
    hi_i = np.where(np.isfinite(hi), hi, np.inf)
    cons = f["cons_mean_f"].to_numpy(dtype="float64")
    with np.errstate(invalid="ignore"):
        dc = np.fmin(np.abs(cons - lo), np.abs(cons - hi))
        dq = np.fmin(np.abs(q50 - lo), np.abs(q50 - hi))
    f["b_edge_dist_q50"] = dq
    f["cons_edge_dist_f"] = pd.Series(dc, index=f.index).groupby([f["event_ticker"], f["as_of_ts"]]).transform("min")
    sc = np.maximum(f["qmd_iqr_f"].to_numpy(dtype="float64") / 1.349, 0.5)
    f["qmd_edge_dist_z"] = pd.Series(dq, index=f.index).groupby([f["event_ticker"], f["as_of_ts"]]).transform(
        "min").to_numpy() / sc
    f["b_z_qmd"] = (f["b_center"].to_numpy(dtype="float64") - q50) / sc
    # qmd bracket probability conditioned on T >= M_t (atom bracket if the qmd tail is exhausted)
    Mc = np.where(np.isfinite(M), M, -np.inf)
    a = np.maximum(lo_i, Mc)
    Fa = np.where(np.isneginf(a), 0.0, qmd_cdf(np.where(np.isfinite(a), a, 0.0), Q))
    Fb = np.where(np.isposinf(hi_i), 1.0, qmd_cdf(np.where(np.isfinite(hi_i), hi_i, 0.0), Q))
    FM = np.where(np.isneginf(Mc), 0.0, qmd_cdf(np.where(np.isfinite(Mc), Mc, 0.0), Q))
    tail = 1.0 - FM
    raw_p = np.where(hi_i > a, np.maximum(Fb - Fa, 0.0), 0.0)
    atom = f["b_contains_atom"].to_numpy(dtype="float64")
    p = np.where(tail > 1e-6, raw_p / np.where(tail > 1e-6, tail, 1.0), np.nan_to_num(atom))
    p = pd.Series(np.where(has, p, np.nan), index=f.index)
    s = p.groupby([f["event_ticker"], f["as_of_ts"]]).transform("sum")
    p = (p / s.where(s > 0)).clip(1e-4, 1 - 1e-4)
    f["b_p_qmd"] = p.to_numpy()
    f["b_lp_qmd_minus_mkt"] = _logit(f["b_p_qmd"]) - _logit(f["p_market"])
    f.loc[~has, ["b_p_qmd", "b_lp_qmd_minus_mkt", "b_z_qmd", "b_edge_dist_q50"]] = np.nan
    missing = [c for c in V11_EVENT_COLUMNS + V11_BRACKET_COLUMNS if c not in f]
    if missing:
        raise KeyError(f"v1.1 feature columns not built: {missing}")
    return f


def add_v11_features(con, frame: pd.DataFrame, spine: str) -> pd.DataFrame:
    """The Milestone-3 frame (``arena3.load_features3``) plus every Challenger v1.1 column."""
    guard.assert_frame_dates(frame, name="v1.1 feature frame")
    guard.assert_frame_stations(frame, name="v1.1 feature frame")
    raw = build_v11_raw(con, spine)
    out = derive(frame, raw)
    return out.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)
