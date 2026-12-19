"""Milestone-3 feature groups: station guidance, AIGFS, multi-source consensus, exact rounding cliffs.

Every source row is read through ``available_at_ts <= as_of_ts`` (``nwp_point_forecasts``; sources
LAMP, GFS_MOS, NBS, NBE from the IEM MOS archive and AIGFS from NODD S3, all with
``available_at_ts = init_ts + publish lag``, SPEC 4.1 / 12.2). Nothing is aggregated across snapshots.

* LAMP (hourly TMP): max over the LST day's 07:00-19:00 valid hours from the newest run, the max over
  hours still ahead of as_of, the value at the current hour, and the jump vs the run 6 h earlier.
* GFS MOS: daytime max (``n_x`` 00Z column) and its jump vs the previous run carrying it.
* NBS / NBE: daytime max (``txn``) and its std dev (``xnd``); NBS 3-hourly TMP remaining max.
* AIGFS: max of the 18Z and 00Z TMAX proxies (6-hourly TMP) from the newest cycle, jump vs 6 h earlier;
  explicit availability indicator ``has_aigfs`` (NaN features before the S3 archive starts on
  2026-04-16, or when the cycle is not yet available under the 1383-min publish lag).
* Consensus over NBM / HRRR / GEFS / LAMP / GFS MOS / NBS / NBE / AIGFS: mean, median, inter-model
  std and range, count, mean cycle-to-cycle revision, remaining-max consensus, upside over M_t.
* Exact 0.1 C -> whole F cliffs (``contracts.cli_rounding``): tenths of C until the reported value of
  M_t steps up, the F gap to that step, the number of tenths owned by M_t's integer (5 or 6), and per
  bracket the tenths still needed to enter it and the exact continuous F edges of the bracket.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sports.contracts import cli_rounding as cr

KEY = ["event_ticker", "as_of_ts"]
JUMP_H = 6


def _k_to_f(k):
    return (np.asarray(k, dtype="float64") - 273.15) * 9.0 / 5.0 + 32.0


def _rows(con, ev: str, source: str, var: str, where: str) -> pd.DataFrame:
    return con.execute(f"""
        WITH ev AS ({ev})
        SELECT e.event_ticker, e.as_of_ts, e.d0, r.init_ts, r.valid_ts, r.value, r.available_at_ts
        FROM ev e JOIN nwp_point_forecasts r
          ON r.station_id = e.station_id AND r.available_at_ts <= e.as_of_ts
         AND r.source = '{source}' AND r.var = '{var}' AND r.member = 'det' AND {where}""").df()


def _latest_and_prev(d: pd.DataFrame, hours: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows of the newest init per snapshot and of the init ``hours`` earlier (or the previous init)."""
    c1 = d.groupby(KEY)["init_ts"].transform("max")
    a = d[d["init_ts"] == c1]
    if hours is not None:
        b = d[d["init_ts"] == c1 - pd.Timedelta(hours=hours)]
    else:
        prev = d[d["init_ts"] < c1]
        c0 = prev.groupby(KEY)["init_ts"].transform("max")
        b = prev[prev["init_ts"] == c0]
    return a, b


def _lamp(con, ev) -> pd.DataFrame:
    d = _rows(con, ev, "LAMP", "TMP", "r.valid_ts >= e.d0 + INTERVAL 7 HOUR AND r.valid_ts <= e.d0 + INTERVAL 19 HOUR")
    if d.empty:
        return pd.DataFrame(columns=KEY)
    a, b = _latest_and_prev(d, JUMP_H)
    g = a.groupby(KEY)
    out = g.agg(lamp_max_k=("value", "max"), lamp_avail=("available_at_ts", "first")).reset_index()
    rem = a[a["valid_ts"] > a["as_of_ts"]].groupby(KEY)["value"].max().rename("lamp_rem_max_k").reset_index()
    now = a[(a["valid_ts"] >= a["as_of_ts"].dt.floor("h")) & (a["valid_ts"] < a["as_of_ts"].dt.floor("h")
                                                              + pd.Timedelta(hours=1))]
    now = now.groupby(KEY)["value"].first().rename("lamp_now_k").reset_index()
    m = a[KEY + ["valid_ts", "value"]].merge(b[KEY + ["valid_ts", "value"]], on=KEY + ["valid_ts"], suffixes=("", "_p"))
    j = m.groupby(KEY).agg(_c=("value", "max"), _p=("value_p", "max")).reset_index()
    j["lamp_jump_k"] = j["_c"] - j["_p"]
    for part in (rem, now, j[KEY + ["lamp_jump_k"]]):
        out = out.merge(part, on=KEY, how="left")
    return out


def _tmax(con, ev, source: str, prefix: str, with_sd: bool) -> pd.DataFrame:
    d = _rows(con, ev, source, "TMAX", "r.valid_ts = e.w1")
    if d.empty:
        return pd.DataFrame(columns=KEY)
    a, b = _latest_and_prev(d, None)
    out = a.groupby(KEY).agg(**{f"{prefix}_tmax_k": ("value", "first"), f"{prefix}_init": ("init_ts", "first"),
                                f"{prefix}_avail": ("available_at_ts", "first")}).reset_index()
    pb = b.groupby(KEY)["value"].first().rename("_prev").reset_index()
    out = out.merge(pb, on=KEY, how="left")
    out[f"{prefix}_jump_k"] = out[f"{prefix}_tmax_k"] - out["_prev"]
    out = out.drop(columns="_prev")
    if with_sd:
        s = _rows(con, ev, source, "TMAX_SD", "r.valid_ts = e.w1")
        if not s.empty:
            s = s.rename(columns={"init_ts": f"{prefix}_init", "value": f"{prefix}_sd_k"})
            out = out.merge(s[KEY + [f"{prefix}_init", f"{prefix}_sd_k"]], on=KEY + [f"{prefix}_init"], how="left")
    return out


def _nbs_rem(con, ev) -> pd.DataFrame:
    d = _rows(con, ev, "NBS", "TMP", "r.valid_ts >= e.d0 + INTERVAL 7 HOUR AND r.valid_ts <= e.d0 + INTERVAL 19 HOUR")
    if d.empty:
        return pd.DataFrame(columns=KEY)
    a, _ = _latest_and_prev(d, None)
    out = a.groupby(KEY)["value"].max().rename("nbs_tmp_max_k").reset_index()
    rem = a[a["valid_ts"] > a["as_of_ts"]].groupby(KEY)["value"].max().rename("nbs_rem_max_k").reset_index()
    return out.merge(rem, on=KEY, how="left")


def _aigfs(con, ev) -> pd.DataFrame:
    d = _rows(con, ev, "AIGFS", "TMP", "r.valid_ts IN (e.w1 - INTERVAL 6 HOUR, e.w1)")
    if d.empty:
        return pd.DataFrame(columns=KEY)
    a, b = _latest_and_prev(d, JUMP_H)
    out = a.groupby(KEY).agg(aigfs_max_k=("value", "max"), aigfs_avail=("available_at_ts", "first")).reset_index()
    pb = b.groupby(KEY)["value"].max().rename("_p").reset_index()
    out = out.merge(pb, on=KEY, how="left")
    out["aigfs_jump_k"] = out["aigfs_max_k"] - out["_p"]
    return out.drop(columns="_p")


GUIDANCE_FEATURES = [
    "lamp_max_f", "lamp_rem_max_f", "lamp_now_f", "lamp_jump_f", "lamp_age_h", "has_lamp",
    "gfsmos_tmax_f", "gfsmos_jump_f", "has_gfsmos",
    "nbs_tmax_f", "nbs_sd_f", "nbs_jump_f", "nbs_rem_max_f", "has_nbs",
    "nbe_tmax_f", "nbe_sd_f", "nbe_jump_f", "has_nbe",
    "aigfs_max_f", "aigfs_jump_f", "has_aigfs",
    "cons_mean_f", "cons_median_f", "cons_std_f", "cons_range_f", "cons_n", "cons_jump_f", "cons_rem_max_f",
    "cons_sd_mean_f", "up_cons", "up_cons_rem", "lamp_minus_nbm", "nbs_minus_nbm", "aigfs_minus_cons",
    "obs_minus_lamp_now",
]
CLIFF_FEATURES = ["mt_tenths_to_next", "mt_next_gap_f", "mt_tenths_owned", "mt_exact_f_frac"]
BRACKET_CLIFF_FEATURES = ["b_tenths_to_enter", "b_contains_atom", "b_atom_at_top", "b_exact_lo_edge",
                          "b_exact_hi_edge", "b_cons_rel", "b_z_cons"]
MAX_SOURCES = ["nbm_tmax_f", "hrrr_day_max_f", "gefs_mean_f", "lamp_max_f", "gfsmos_tmax_f", "nbs_tmax_f",
               "nbe_tmax_f", "aigfs_max_f"]
JUMP_SOURCES = ["nbm_jump_f", "hrrr_jump_f", "gefs_jump_f", "lamp_jump_f", "gfsmos_jump_f", "nbs_jump_f",
                "nbe_jump_f", "aigfs_jump_f"]


def guidance_event_features(con, ev: str) -> pd.DataFrame:
    """Raw guidance columns per (event_ticker, as_of_ts)."""
    parts = [_lamp(con, ev), _tmax(con, ev, "GFS_MOS", "gfsmos", False), _tmax(con, ev, "NBS", "nbs", True),
             _tmax(con, ev, "NBE", "nbe", True), _nbs_rem(con, ev), _aigfs(con, ev)]
    out = None
    for p in parts:
        if len(p.columns) <= len(KEY):
            continue
        out = p if out is None else out.merge(p, on=KEY, how="outer")
    return out if out is not None else pd.DataFrame(columns=KEY)


def derive_guidance(f: pd.DataFrame) -> pd.DataFrame:
    """Deterministic derived guidance / consensus / cliff columns (event level)."""
    for c in ("lamp_max", "lamp_rem_max", "lamp_now", "gfsmos_tmax", "nbs_tmax", "nbe_tmax", "nbs_rem_max",
              "aigfs_max"):
        f[f"{c}_f"] = _k_to_f(f[f"{c}_k"]) if f"{c}_k" in f else np.nan
    for c in ("lamp_jump", "gfsmos_jump", "nbs_jump", "nbe_jump", "aigfs_jump", "nbs_sd", "nbe_sd"):
        f[f"{c}_f"] = np.asarray(f[f"{c}_k"], dtype="float64") * 9.0 / 5.0 if f"{c}_k" in f else np.nan
    asof = pd.to_datetime(f["as_of_ts"])
    f["lamp_age_h"] = ((asof - pd.to_datetime(f["lamp_avail"])).dt.total_seconds() / 3600.0
                       if "lamp_avail" in f else np.nan)
    for name, col in (("has_lamp", "lamp_max_f"), ("has_gfsmos", "gfsmos_tmax_f"), ("has_nbs", "nbs_tmax_f"),
                      ("has_nbe", "nbe_tmax_f"), ("has_aigfs", "aigfs_max_f")):
        f[name] = f[col].notna().astype("float64")
    mx = f[MAX_SOURCES].astype("float64")
    n = mx.notna().sum(axis=1)
    f["cons_n"] = n.astype("float64")
    f["cons_mean_f"] = mx.mean(axis=1, skipna=True)
    f["cons_median_f"] = mx.median(axis=1, skipna=True)
    f["cons_std_f"] = mx.std(axis=1, ddof=0, skipna=True).where(n >= 2)
    f["cons_range_f"] = (mx.max(axis=1) - mx.min(axis=1)).where(n >= 2)
    f["cons_jump_f"] = f[JUMP_SOURCES].astype("float64").mean(axis=1, skipna=True)
    f["cons_rem_max_f"] = f[["hrrr_rem_max_f", "lamp_rem_max_f", "nbs_rem_max_f"]].astype("float64").mean(
        axis=1, skipna=True)
    f["cons_sd_mean_f"] = f[["nbm_sd_f", "nbs_sd_f", "nbe_sd_f", "gefs_spread_f"]].astype("float64").mean(
        axis=1, skipna=True)
    m = f["running_max_f"].astype("float64")
    f["up_cons"] = f["cons_mean_f"] - m
    f["up_cons_rem"] = f["cons_rem_max_f"] - m
    f["lamp_minus_nbm"] = f["lamp_max_f"] - f["nbm_tmax_f"]
    f["nbs_minus_nbm"] = f["nbs_tmax_f"] - f["nbm_tmax_f"]
    f["aigfs_minus_cons"] = f["aigfs_max_f"] - f["cons_mean_f"]
    f["obs_minus_lamp_now"] = f["temp_now_f"] - f["lamp_now_f"]
    # exact 0.1 C -> whole F cliffs of the running max
    t = f["running_max_tenth_c"]
    has = t.notna()
    ti = t.fillna(0).astype("int64").to_numpy()
    nxt = cr.tenths_to_next_report(ti).astype("float64")
    gap = 9.0 * nxt / 50.0
    owned = cr.tenths_owned(cr.reported_f(ti)).astype("float64")
    exact = (9.0 * ti + 1600.0) / 50.0
    f["mt_tenths_to_next"] = np.where(has, nxt, np.nan)
    f["mt_next_gap_f"] = np.where(has, gap, np.nan)
    f["mt_tenths_owned"] = np.where(has, owned, np.nan)
    f["mt_exact_f_frac"] = np.where(has, exact - cr.reported_f(ti), np.nan)  # in [-0.5, 0.5)
    return f


def bracket_cliff_features(out: pd.DataFrame) -> pd.DataFrame:
    """Per-bracket exact-cliff and consensus-relative features (market-level frame)."""
    lo = out["bracket_lo"].astype("float64")
    hi = out["bracket_hi"].astype("float64")
    t = out["running_max_tenth_c"]
    has = t.notna().to_numpy()
    ti = t.fillna(0).astype("int64").to_numpy()
    r = cr.reported_f(ti).astype("float64")
    lo_i = lo.fillna(-999).astype("int64").to_numpy()
    hi_i = hi.fillna(999).astype("int64").to_numpy()
    enter = (cr.first_tenth_reporting(lo_i) - ti).astype("float64")
    out["b_tenths_to_enter"] = np.where(has & lo.notna().to_numpy(), enter, np.where(has, -99.0, np.nan))
    inside = (lo.fillna(-np.inf).to_numpy() <= r) & (r <= hi.fillna(np.inf).to_numpy())
    out["b_contains_atom"] = np.where(has, inside.astype("float64"), np.nan)
    out["b_atom_at_top"] = np.where(has, (inside & (hi.to_numpy() == r)).astype("float64"), np.nan)
    out["b_exact_lo_edge"] = np.where(lo.notna(), cr.exact_lower_edge_f(lo_i), np.nan)
    out["b_exact_hi_edge"] = np.where(hi.notna(), cr.exact_lower_edge_f(hi_i + 1), np.nan)
    out["b_cons_rel"] = out["b_center"] - out["cons_mean_f"]
    out["b_z_cons"] = out["b_cons_rel"] / out["cons_std_f"].fillna(0).clip(lower=1.0)
    return out
