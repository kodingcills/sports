"""Point-in-time feature store for every event and bracket (market) snapshot.

Every input row is read through ``available_at_ts <= as_of_ts`` (candles:
``available_at_ts = end_period_ts``; NWP: ``init_ts + publish lag``; METAR /
HFMETAR: ``obs_ts + OBS_AVAILABILITY_LAG``). No table outside the five
point-in-time tables (plus the static market structure in ``kalshi_markets``)
is read, and nothing is aggregated across snapshots, so a row's features are a
pure function of what was available at its own ``as_of_ts``; G1 checks this by
perturbing every later row (``tests/test_feature_store_leakage.py``).

Three groups (SPEC 11.2):

* Multi-model NWP: HRRR composite day max / remaining max (Milestone 1), the
  latest HRRR cycle's own max and afternoon trajectory (valid 18Z, 21Z, 00Z),
  the cycle-to-cycle jump (latest cycle minus the cycle 6 h earlier, over the
  valid hours both cover), NBM TMAX mean/spread and its jump vs the previous
  NBM cycle, GEFS ensemble mean/spread of the 12Z-00Z TMAX and its 6-h jump,
  HRRR - NBM and GEFS - NBM divergence, uncertainty ratios, the across-model
  mean/std, and the age of the newest NWP input.
* Intraday physics (METAR/SPECI 0.1 C T-groups, HFMETAR whole C): running max
  M_t (Milestone 1 rule), current temperature, 1-h and 3-h heating rates from
  hourly T-groups, dew point and depression, wind speed, sin/cos direction, a
  city-specific onshore (sea/lake-breeze) indicator and component for
  KNYC/KMDW/KMIA, sky-cover fraction, hours to the climatological peak, sin/cos
  day of year, and the distance from M_t to the next NWS whole-F rounding
  cliff.
* Kalshi microstructure at as_of: bid, ask, raw mid, spread, one-sided flag,
  normalised microprice (Milestone-1 rule), its 1-h and 3-h momentum (the same
  rule evaluated at as_of - 1 h / - 3 h), candle volume and open interest,
  bracket-sum overround, market-implied mean/std, NWP-minus-market-mean
  divergence, and bracket-relative positions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import duckdb

from sports.backtest.engine import MarketConfig, market_baseline
from sports.contracts.metar import parse_metar_weather
from sports.ingest.snapshots import _EVENTS_SQL, event_features, market_quotes

from .guidance import (BRACKET_CLIFF_FEATURES, CLIFF_FEATURES, GUIDANCE_FEATURES, bracket_cliff_features,
                       derive_guidance, guidance_event_features)

KEY = ["event_ticker", "as_of_ts"]
NWP_JUMP_H = 6
# Onshore sectors (direction the wind blows FROM, degrees true): KNYC Atlantic /
# New York Harbor sea breeze from the south; KMDW Lake Michigan lake breeze from
# the east; KMIA Atlantic sea breeze from the east-southeast.
ONSHORE_SECTORS: dict[str, tuple[float, float]] = {"KNYC": (130.0, 230.0), "KMDW": (30.0, 130.0),
                                                    "KMIA": (60.0, 160.0)}
ONSHORE_MIN_KT = 3.0
CLIM_PEAK_LST_HOUR = 15.0  # typical time of the daily maximum (15:00 LST); a fixed constant, not fitted
RATE_TOL_1H = pd.Timedelta(minutes=20)
RATE_TOL_3H = pd.Timedelta(minutes=30)
TAIL_STEP_F = 1.0  # representative value of an open tail: its finite edge -/+ 1 F
MOMENTUM_LAGS_H = (1, 3)


def _k_to_f(k):
    return (np.asarray(k, dtype="float64") - 273.15) * 9.0 / 5.0 + 32.0


def _tc_to_f(tc):
    return np.asarray(tc, dtype="float64") / 10.0 * 9.0 / 5.0 + 32.0


# --------------------------------------------------------------------------
# NWP
# --------------------------------------------------------------------------
def _nwp_rows(con, ev: str, where: str, window_h: int) -> pd.DataFrame:
    """Rows of the newest available cycle and any cycle up to ``window_h`` hours older."""
    return con.execute(f"""
        WITH ev AS ({ev})
        SELECT e.event_ticker, e.as_of_ts, e.climate_date, r.init_ts, r.valid_ts, r.member, r.var, r.value,
               r.available_at_ts
        FROM ev e JOIN nwp_point_forecasts r
          ON r.station_id = e.station_id AND r.available_at_ts <= e.as_of_ts AND {where}
        QUALIFY r.init_ts >= max(r.init_ts) OVER (PARTITION BY e.event_ticker, e.as_of_ts)
                             - INTERVAL {window_h} HOUR""").df()


def _hrrr(con, ev: str) -> pd.DataFrame:
    d = _nwp_rows(con, ev, "r.source = 'HRRR' AND r.var = 'TMP' AND r.member = 'det' "
                           "AND r.valid_ts >= e.w0 AND r.valid_ts <= e.w1", NWP_JUMP_H)
    if d.empty:
        return pd.DataFrame(columns=KEY)
    d["vh"] = ((pd.to_datetime(d["valid_ts"]) - pd.to_datetime(d["climate_date"])).dt.total_seconds() // 3600
               ).astype(int)
    c1 = d.groupby(KEY)["init_ts"].transform("max")
    a = d[d["init_ts"] == c1]
    b = d[d["init_ts"] == c1 - pd.Timedelta(hours=NWP_JUMP_H)]
    g = a.groupby(KEY)
    out = g.agg(hrrr_c1_init=("init_ts", "first"), hrrr_c1_max_k=("value", "max"),
                hrrr_c1_avail=("available_at_ts", "first")).reset_index()
    traj = a[a["vh"].isin([18, 21, 24])].pivot_table(index=KEY, columns="vh", values="value", aggfunc="first")
    traj = traj.rename(columns={18: "hrrr_v18_k", 21: "hrrr_v21_k", 24: "hrrr_v24_k"}).reset_index()
    m = a[KEY + ["vh", "value"]].merge(b[KEY + ["vh", "value"]], on=KEY + ["vh"], suffixes=("", "_prev"))
    jump = m.groupby(KEY).agg(_c=("value", "max"), _p=("value_prev", "max")).reset_index()
    jump["hrrr_jump_k"] = jump["_c"] - jump["_p"]
    # value of the latest cycle at the current valid hour (for the obs - HRRR nowcast error)
    asof_h = ((pd.to_datetime(a["as_of_ts"]) - pd.to_datetime(a["climate_date"])).dt.total_seconds() // 3600)
    now = a[a["vh"] == asof_h.astype(int)].groupby(KEY)["value"].first().rename("hrrr_now_k").reset_index()
    for part in (traj, jump[KEY + ["hrrr_jump_k"]], now):
        out = out.merge(part, on=KEY, how="left")
    for c in ("hrrr_v18", "hrrr_v21", "hrrr_v24", "hrrr_now"):
        if f"{c}_k" not in out:
            out[f"{c}_k"] = np.nan
    return out


def _nbm(con, ev: str) -> pd.DataFrame:
    d = _nwp_rows(con, ev, "r.source = 'NBM_CORE' AND r.var = 'TMAX' AND r.member = 'det' "
                           "AND r.valid_ts = e.w1", 12)
    if d.empty:
        return pd.DataFrame(columns=KEY)
    d = d.sort_values(KEY + ["init_ts"], kind="mergesort")
    last = d.groupby(KEY).tail(1).set_index(KEY)
    prev = d.groupby(KEY).nth(-2)
    prev = prev.set_index(KEY) if not isinstance(prev.index, pd.MultiIndex) else prev
    out = pd.DataFrame({"nbm_c1_avail": last["available_at_ts"]})
    out["nbm_jump_k"] = last["value"] - prev["value"].reindex(last.index)
    return out.reset_index()


def _gefs(con, ev: str) -> pd.DataFrame:
    d = _nwp_rows(con, ev, "r.source = 'GEFS' AND r.var = 'TMAX' AND r.member IN ('mean', 'spread') "
                           "AND r.valid_ts IN (e.w0 + INTERVAL 3 HOUR, e.w1)", NWP_JUMP_H)
    if d.empty:
        return pd.DataFrame(columns=KEY)
    c1 = d.groupby(KEY)["init_ts"].transform("max")
    # window position relative to the climate date (18 = 12-18Z window, 24 = 18-00Z): never pivot on the
    # absolute valid_ts, which differs between events
    d["win"] = ((pd.to_datetime(d["valid_ts"]) - pd.to_datetime(d["climate_date"])).dt.total_seconds() // 3600
                ).astype(int)

    def per_cycle(x: pd.DataFrame) -> pd.DataFrame:
        mean = x[x["member"] == "mean"].pivot_table(index=KEY, columns="win", values="value", aggfunc="first")
        spr = x[x["member"] == "spread"].pivot_table(index=KEY, columns="win", values="value", aggfunc="first")
        if mean.empty:
            return pd.DataFrame(columns=["mean_k", "spread_k"])
        m = mean.to_numpy()
        filled = np.where(np.isnan(m), -np.inf, m)
        arg = filled.argmax(axis=1)
        mx = np.where(np.isfinite(filled.max(axis=1)), filled.max(axis=1), np.nan)
        sp = spr.reindex(index=mean.index, columns=mean.columns).to_numpy()
        return pd.DataFrame({"mean_k": mx, "spread_k": sp[np.arange(len(arg)), arg]}, index=mean.index)

    a = per_cycle(d[d["init_ts"] == c1])
    b = per_cycle(d[d["init_ts"] == c1 - pd.Timedelta(hours=NWP_JUMP_H)])
    avail = d[d["init_ts"] == c1].groupby(KEY)["available_at_ts"].first()
    out = pd.DataFrame({"gefs_mean_k": a["mean_k"], "gefs_spread_k": a["spread_k"]})
    out["gefs_jump_k"] = out["gefs_mean_k"] - b["mean_k"].reindex(out.index)
    out["gefs_c1_avail"] = avail.reindex(out.index)
    return out.reset_index()


# --------------------------------------------------------------------------
# Observations (intraday physics)
# --------------------------------------------------------------------------
def _obs(con, ev: str) -> pd.DataFrame:
    d = con.execute(f"""
        WITH ev AS ({ev})
        SELECT e.event_ticker, e.as_of_ts, e.station_id, r.obs_ts, r.report_kind, r.tgroup_tenth_c, r.raw_text
        FROM ev e JOIN asos_observations r
          ON r.station_id = e.station_id AND r.available_at_ts <= e.as_of_ts
         AND r.obs_ts >= e.as_of_ts - INTERVAL 6 HOUR
         AND r.report_kind IN ('METAR', 'SPECI', 'HFMETAR')""").df()
    if d.empty:
        return pd.DataFrame(columns=KEY)
    kind_rank = d["report_kind"].map({"METAR": 0, "SPECI": 1, "HFMETAR": 2})
    d = d.assign(_k=kind_rank).sort_values(KEY + ["obs_ts", "_k"], ascending=[True, True, True, False],
                                           kind="mergesort")
    # current state: newest row overall (temperature from the newest row with a T-group)
    latest = d.groupby(KEY).tail(1).set_index(KEY)
    tg = d[d["tgroup_tenth_c"].notna()]
    latest_t = tg.groupby(KEY).tail(1).set_index(KEY)
    out = pd.DataFrame(index=latest.index)
    age = pd.to_datetime(out.index.get_level_values("as_of_ts")) - pd.DatetimeIndex(pd.to_datetime(latest["obs_ts"]))
    out["obs_age_min"] = np.asarray(age.total_seconds(), dtype="float64") / 60.0
    out["temp_now_f"] = _tc_to_f(latest_t["tgroup_tenth_c"].reindex(out.index))
    wx = [parse_metar_weather(t) for t in latest["raw_text"]]
    out["wind_speed_kt"] = [np.nan if w.wind_speed_kt is None else w.wind_speed_kt for w in wx]
    out["wind_gust_kt"] = [np.nan if w.wind_gust_kt is None else w.wind_gust_kt for w in wx]
    out["wind_dir_deg"] = [np.nan if w.wind_dir_deg is None else w.wind_dir_deg for w in wx]
    out["sky_cover"] = [np.nan if w.sky_cover is None else w.sky_cover for w in wx]
    # dew point: newest hourly METAR/SPECI (0.1 C T-group dew point when present)
    hm = d[d["report_kind"].isin(["METAR", "SPECI"])]
    hl = hm.groupby(KEY).tail(1).set_index(KEY)
    dew = pd.Series([parse_metar_weather(t).dewpoint_tenth_c for t in hl["raw_text"]], index=hl.index, dtype="float64")
    out["dewpoint_f"] = _tc_to_f(dew.reindex(out.index))
    # heating rates from hourly T-groups (real tenths): newest vs ~1 h and ~3 h earlier
    ht = hm[hm["tgroup_tenth_c"].notna()][KEY + ["obs_ts", "tgroup_tenth_c"]].copy()
    if not ht.empty:
        ht["obs_ts"] = pd.to_datetime(ht["obs_ts"])
        newest = ht.groupby(KEY).tail(1).reset_index(drop=True)
        for hours, tol, name in ((1, RATE_TOL_1H, "heat_rate_1h"), (3, RATE_TOL_3H, "heat_rate_3h")):
            q = newest.assign(target=newest["obs_ts"] - pd.Timedelta(hours=hours)).sort_values("target")
            ref = ht.rename(columns={"obs_ts": "ref_ts", "tgroup_tenth_c": "ref_tc"}).sort_values("ref_ts")
            q["_g"] = q["event_ticker"] + "|" + q["as_of_ts"].astype(str)
            ref["_g"] = ref["event_ticker"] + "|" + ref["as_of_ts"].astype(str)
            j = pd.merge_asof(q, ref[["_g", "ref_ts", "ref_tc"]], left_on="target", right_on="ref_ts", by="_g",
                              direction="nearest", tolerance=tol)
            dh = (j["obs_ts"] - j["ref_ts"]).dt.total_seconds() / 3600.0
            rate = (_tc_to_f(j["tgroup_tenth_c"]) - _tc_to_f(j["ref_tc"])) / dh.where(dh > 0.25)
            out[name] = pd.Series(rate.to_numpy(), index=pd.MultiIndex.from_frame(j[KEY])).reindex(out.index)
    for c in ("heat_rate_1h", "heat_rate_3h"):
        if c not in out:
            out[c] = np.nan
    return out.reset_index()


# --------------------------------------------------------------------------
# Market microstructure
# --------------------------------------------------------------------------
def _quotes_at(con, spine: str, lag_h: int, intervals: tuple[int, ...] = (1, 60)) -> pd.DataFrame:
    """Latest candle known at as_of - lag_h (1-min and 60-min eligible, tie -> 60-min; see market_quotes)."""
    return con.execute(f"""
        SELECT s.snapshot_id, r.end_period_ts AS q_end,
               CAST(r.yes_bid_close AS DOUBLE) AS yes_bid, CAST(r.yes_ask_close AS DOUBLE) AS yes_ask,
               CAST(r.volume AS DOUBLE) AS volume, CAST(r.open_interest AS DOUBLE) AS open_interest
        FROM {spine} s JOIN kalshi_candles r
          ON r.market_ticker = s.market_ticker AND r.period_interval_min IN ({", ".join(map(str, intervals))})
         AND r.available_at_ts <= s.as_of_ts - INTERVAL {lag_h} HOUR
         AND r.yes_bid_close IS NOT NULL AND r.yes_ask_close IS NOT NULL
        QUALIFY row_number() OVER (PARTITION BY s.snapshot_id
                                   ORDER BY r.end_period_ts DESC, r.period_interval_min DESC) = 1""").df()


def _bracket_value(lo: pd.Series, hi: pd.Series) -> np.ndarray:
    lo_, hi_ = lo.astype("float64"), hi.astype("float64")
    return np.where(lo_.isna(), hi_ - TAIL_STEP_F, np.where(hi_.isna(), lo_ + TAIL_STEP_F, (lo_ + hi_) / 2.0))


def _implied_moments(f: pd.DataFrame, pcol: str) -> pd.DataFrame:
    v = f["_bval"].to_numpy()
    p = f[pcol].to_numpy()
    t = pd.DataFrame({"event_ticker": f["event_ticker"], "as_of_ts": f["as_of_ts"], "pv": p * v, "pv2": p * v * v,
                      "p": p})
    g = t.groupby(KEY, sort=False).agg(pv=("pv", "sum"), pv2=("pv2", "sum"), n=("p", "count"), sz=("p", "size"))
    mean = g["pv"].where(g["n"] == g["sz"])
    var = (g["pv2"] - g["pv"] ** 2).clip(lower=0.0)
    return pd.DataFrame({"mean": mean, "std": np.sqrt(var).where(g["n"] == g["sz"])})


def _market(con, spine: str, mcfg: MarketConfig) -> pd.DataFrame:
    q = market_quotes(con, spine)
    q["_bval"] = _bracket_value(q["bracket_lo"], q["bracket_hi"])
    # volume / open interest keep the 60-min candle's meaning (hourly volume) for every snapshot kind
    v0 = _quotes_at(con, spine, 0, intervals=(60,))[["snapshot_id", "volume", "open_interest"]]
    q = q.merge(v0, on="snapshot_id", how="left")
    base = market_baseline(q, mcfg)
    q["raw_mid"] = base["raw_mid"].to_numpy()
    q["p_market"] = base["p_market"].to_numpy()
    q["two_sided"] = base["two_sided"].to_numpy()
    q["event_covered"] = base["event_covered"].to_numpy()
    q["event_n_one_sided"] = base["event_n_one_sided"].to_numpy()
    mom = _implied_moments(q, "p_market").rename(columns={"mean": "mkt_mean", "std": "mkt_std"})
    for lag in MOMENTUM_LAGS_H:
        ql = _quotes_at(con, spine, lag)
        lagf = q[["snapshot_id", "event_ticker", "as_of_ts", "_bval"]].merge(ql, on="snapshot_id", how="left")
        lagf["quote_age_min"] = ((pd.to_datetime(lagf["as_of_ts"]) - pd.Timedelta(hours=lag))
                                 - pd.to_datetime(lagf["q_end"])).dt.total_seconds() / 60.0
        bl = market_baseline(lagf, mcfg)
        q[f"p_market_lag{lag}h"] = bl["p_market"].to_numpy()
        lm = _implied_moments(lagf.assign(_p=bl["p_market"].to_numpy()), "_p")
        mom[f"mkt_mean_lag{lag}h"] = lm["mean"].reindex(mom.index)
    mom = mom.reset_index()
    q = q.merge(mom, on=KEY, how="left")
    b, a = q["yes_bid"], q["yes_ask"]
    q["spread"] = a - b
    q["one_sided"] = (~q["two_sided"].fillna(False)).astype("float64").where(b.notna())
    q["logit_p_market"] = np.log(q["p_market"].clip(1e-4, 1 - 1e-4) / (1 - q["p_market"].clip(1e-4, 1 - 1e-4)))
    for lag in MOMENTUM_LAGS_H:
        q[f"mom_{lag}h"] = q["p_market"] - q[f"p_market_lag{lag}h"]
        q[f"mkt_mean_mom_{lag}h"] = q["mkt_mean"] - q[f"mkt_mean_lag{lag}h"]
    g = q.groupby(KEY, sort=False)
    q["overround_ask"] = g["yes_ask"].transform("sum") - 1.0
    q["overround_mid"] = g["raw_mid"].transform("sum") - 1.0
    q["mkt_p_max"] = g["p_market"].transform("max")
    q["bracket_rank"] = g["_bval"].rank(method="first")
    q["n_brackets"] = g["_bval"].transform("size")
    return q


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------
EVENT_FEATURES = [
    # NWP
    "nbm_tmax_f", "nbm_sd_f", "nbm_jump_f", "hrrr_day_max_f", "hrrr_rem_max_f", "hrrr_c1_max_f", "hrrr_jump_f",
    "hrrr_v18_f", "hrrr_v21_f", "hrrr_v24_f", "hrrr_slope_18_21", "gefs_mean_f", "gefs_spread_f", "gefs_jump_f",
    "hrrr_minus_nbm", "gefs_minus_nbm", "nwp_mean_f", "nwp_std_f", "unc_ratio_hrrr_nbm", "spread_ratio_gefs_nbm",
    "hrrr_age_h", "nbm_age_h", "gefs_age_h", "nwp_min_age_h", "up_nbm", "up_hrrr_rem", "up_gefs", "up_nwp_mean",
    # physics
    "running_max_f", "obs_n", "temp_now_f", "temp_minus_max", "obs_age_min", "heat_rate_1h", "heat_rate_3h",
    "dewpoint_f", "dew_depression_f", "wind_speed_kt", "wind_gust_kt", "wind_sin", "wind_cos", "onshore",
    "onshore_component_kt", "sky_cover", "obs_minus_hrrr_now", "lst_hour", "hours_to_1800_lst", "hours_to_peak",
    "doy_sin", "doy_cos", "cliff_up_f", "cliff_down_f", "dsm_max_f", "local_hour", "city_code",
]
MARKET_EVENT_FEATURES = [
    "mkt_mean", "mkt_std", "mkt_mean_mom_1h", "mkt_mean_mom_3h", "overround_ask", "overround_mid",
    "event_n_one_sided", "mkt_p_max", "nwp_minus_mkt", "nbm_minus_mkt", "hrrr_minus_mkt", "mkt_minus_max",
]
BRACKET_FEATURES = [
    "b_center", "b_is_lower_tail", "b_is_upper_tail", "b_lo_edge", "b_hi_edge", "b_rel_nwp", "b_rel_nbm",
    "b_rel_hrrr", "b_z_nwp", "b_hi_minus_max", "b_dead", "bracket_rank", "n_brackets",
]
BRACKET_MARKET_FEATURES = [
    "yes_bid", "yes_ask", "raw_mid", "spread", "one_sided", "p_market", "logit_p_market", "mom_1h", "mom_3h",
    "quote_age_min", "volume", "open_interest", "b_rel_mkt", "b_z_mkt",
]
MARKET_FEATURES = EVENT_FEATURES + MARKET_EVENT_FEATURES + BRACKET_FEATURES + BRACKET_MARKET_FEATURES
# Milestone 3 (build_features(..., m3=True))
M3_EVENT_FEATURES = EVENT_FEATURES + GUIDANCE_FEATURES + CLIFF_FEATURES
M3_BRACKET_FEATURES = BRACKET_FEATURES + BRACKET_CLIFF_FEATURES


class _FeatureSets(dict):
    """``m2`` / ``m3`` as before; composite Challenger v1.1 names (``m3+intra+...``) resolve on first use."""

    def __missing__(self, key: str) -> dict:
        from .v11_names import compose

        v = compose(key, {k: dict.__getitem__(self, k) for k in ("m2", "m3")})
        self[key] = v
        return v


FEATURE_SETS = _FeatureSets({
    "m2": {"event": EVENT_FEATURES, "bracket": BRACKET_FEATURES},
    "m3": {"event": M3_EVENT_FEATURES, "bracket": M3_BRACKET_FEATURES},
})
CITY_CODES = {"KAUS": 0, "KDEN": 1, "KMDW": 2, "KMIA": 3, "KNYC": 4}


def _derive(f: pd.DataFrame) -> pd.DataFrame:
    asof = pd.to_datetime(f["as_of_ts"])
    for c in ("hrrr_c1_max", "hrrr_v18", "hrrr_v21", "hrrr_v24", "hrrr_now", "gefs_mean"):
        f[f"{c}_f"] = _k_to_f(f[f"{c}_k"])
    for c in ("hrrr_jump", "nbm_jump", "gefs_jump", "gefs_spread"):
        f[f"{c}_f"] = np.asarray(f[f"{c}_k"], dtype="float64") * 9.0 / 5.0
    f["hrrr_slope_18_21"] = f["hrrr_v21_f"] - f["hrrr_v18_f"]
    f["hrrr_minus_nbm"] = f["hrrr_day_max_f"] - f["nbm_tmax_f"]
    f["gefs_minus_nbm"] = f["gefs_mean_f"] - f["nbm_tmax_f"]
    mm = f[["nbm_tmax_f", "hrrr_day_max_f", "gefs_mean_f"]]
    f["nwp_mean_f"] = mm.mean(axis=1, skipna=True)
    f["nwp_std_f"] = mm.std(axis=1, ddof=0, skipna=True).where(mm.notna().sum(axis=1) >= 2)
    sd = f["nbm_sd_f"].where(f["nbm_sd_f"] > 0.1)
    f["unc_ratio_hrrr_nbm"] = (f["hrrr_day_max_f"] - f["nbm_tmax_f"]).abs() / sd
    f["spread_ratio_gefs_nbm"] = f["gefs_spread_f"] / sd
    for src in ("hrrr", "nbm", "gefs"):
        f[f"{src}_age_h"] = (asof - pd.to_datetime(f[f"{src}_c1_avail"])).dt.total_seconds() / 3600.0
    f["nwp_min_age_h"] = f[["hrrr_age_h", "nbm_age_h", "gefs_age_h"]].min(axis=1, skipna=True)
    m = f["running_max_f"]
    for name, col in (("up_nbm", "nbm_tmax_f"), ("up_hrrr_rem", "hrrr_rem_max_f"), ("up_gefs", "gefs_mean_f"),
                      ("up_nwp_mean", "nwp_mean_f")):
        f[name] = f[col] - m
    f["temp_minus_max"] = f["temp_now_f"] - m
    f["dew_depression_f"] = f["temp_now_f"] - f["dewpoint_f"]
    rad = np.deg2rad(f["wind_dir_deg"].astype("float64"))
    calm = f["wind_speed_kt"].notna() & f["wind_dir_deg"].isna()
    f["wind_sin"] = np.where(calm, 0.0, np.sin(rad))
    f["wind_cos"] = np.where(calm, 0.0, np.cos(rad))
    on, comp = np.zeros(len(f)), np.zeros(len(f))
    for i, (stn, d, s) in enumerate(zip(f["station_id"], f["wind_dir_deg"], f["wind_speed_kt"])):
        sec = ONSHORE_SECTORS.get(stn)
        if sec is None or pd.isna(d) or pd.isna(s):
            continue
        on[i] = float(sec[0] <= d <= sec[1] and s >= ONSHORE_MIN_KT)
        comp[i] = s * np.cos(np.deg2rad(d - (sec[0] + sec[1]) / 2.0))
    f["onshore"] = on
    f["onshore_component_kt"] = comp
    f["obs_minus_hrrr_now"] = f["temp_now_f"] - f["hrrr_now_f"]
    f["hours_to_peak"] = CLIM_PEAK_LST_HOUR - f["lst_hour"]
    doy = pd.to_datetime(f["climate_date"]).dt.day_of_year.astype("float64")
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    r = np.floor(m + 0.5)
    f["cliff_up_f"] = r + 0.5 - m  # warming needed before the reported integer steps up
    f["cliff_down_f"] = m - (r - 0.5)
    f["city_code"] = f["station_id"].map(CITY_CODES).astype("float64")
    return f


def build_features(con: duckdb.DuckDBPyConnection, spine: str = "decision_snapshots",
                   mcfg: MarketConfig = MarketConfig(), m3: bool = False) -> pd.DataFrame:
    """One row per market snapshot (sorted by snapshot_id) with every feature group.

    ``m3=True`` adds the Milestone-3 groups (``features.guidance``): station guidance (LAMP, GFS MOS,
    NBS, NBE), AIGFS, multi-source consensus and exact 0.1 C -> whole F cliff features.
    """
    ev_base = event_features(con, spine)  # Milestone-1 block: M_t, HRRR composite, NBM (also creates _snap_offsets)
    ev = _EVENTS_SQL.format(spine=spine)
    e = ev_base
    parts = [_hrrr(con, ev), _nbm(con, ev), _gefs(con, ev), _obs(con, ev)]
    if m3:
        parts.append(guidance_event_features(con, ev))
    for part in parts:
        if len(part.columns) > len(KEY):
            e = e.merge(part, on=KEY, how="left")
    for c in ("hrrr_c1_max_k", "hrrr_v18_k", "hrrr_v21_k", "hrrr_v24_k", "hrrr_now_k", "hrrr_jump_k",
              "hrrr_c1_avail", "nbm_jump_k", "nbm_c1_avail", "gefs_mean_k", "gefs_spread_k", "gefs_jump_k",
              "gefs_c1_avail", "temp_now_f", "obs_age_min", "wind_speed_kt", "wind_gust_kt", "wind_dir_deg",
              "sky_cover", "dewpoint_f", "heat_rate_1h", "heat_rate_3h"):
        if c not in e:
            e[c] = np.nan
    e = _derive(e)
    if m3:
        e = derive_guidance(e)
    q = _market(con, spine, mcfg)
    cols = ["event_ticker", "as_of_ts", "climate_date", "station_id"] + [c for c in EVENT_FEATURES if c != "local_hour"]
    if m3:
        cols += GUIDANCE_FEATURES + CLIFF_FEATURES
    diag = ["local_hour", "running_max_source", "hrrr_c1_init"]  # diagnostics, not model inputs
    if m3:
        diag += ["running_max_tenth_c"]
    out = q.merge(e[cols + diag], on=["event_ticker", "as_of_ts"], how="left",
                  suffixes=("", "_ev"))
    out = out.drop(columns=[c for c in out.columns if c.endswith("_ev")]).copy()
    out["nwp_minus_mkt"] = out["nwp_mean_f"] - out["mkt_mean"]
    out["nbm_minus_mkt"] = out["nbm_tmax_f"] - out["mkt_mean"]
    out["hrrr_minus_mkt"] = out["hrrr_day_max_f"] - out["mkt_mean"]
    out["mkt_minus_max"] = out["mkt_mean"] - out["running_max_f"]
    lo, hi = out["bracket_lo"].astype("float64"), out["bracket_hi"].astype("float64")
    out["b_center"] = out["_bval"]
    out["b_is_lower_tail"] = lo.isna().astype("float64")
    out["b_is_upper_tail"] = hi.isna().astype("float64")
    out["b_lo_edge"] = lo - 0.5
    out["b_hi_edge"] = hi + 0.5
    out["b_rel_nwp"] = out["b_center"] - out["nwp_mean_f"]
    out["b_rel_nbm"] = out["b_center"] - out["nbm_tmax_f"]
    out["b_rel_hrrr"] = out["b_center"] - out["hrrr_day_max_f"]
    scale = out["nbm_sd_f"].clip(lower=1.0)
    out["b_z_nwp"] = out["b_rel_nwp"] / scale
    out["b_rel_mkt"] = out["b_center"] - out["mkt_mean"]
    out["b_z_mkt"] = out["b_rel_mkt"] / out["mkt_std"].clip(lower=0.5)
    # reported high R >= nws_round(M_t): a bracket whose top is below that is already lost
    out["b_hi_minus_max"] = (hi + 0.5) - out["running_max_f"]
    out["b_dead"] = ((hi + 0.5) <= out["running_max_f"]).astype("float64").where(out["running_max_f"].notna(), 0.0)
    if m3:
        out = bracket_cliff_features(out)
    out = out.drop(columns=["_bval"])
    return out.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)
