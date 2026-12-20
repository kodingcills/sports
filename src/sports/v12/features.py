"""Challenger v1.2 point-in-time features (``features.v12_names``), merged onto the M3 + v1.1 frame.

Source rows are read only through ``available_at_ts <= as_of_ts`` of each snapshot; the two newest
bulletins / cycles a snapshot may see are selected per snapshot (never across snapshots), and every
float aggregate is computed in pandas on sorted rows. The availability time of every bulletin / cycle
used is kept (``lamph_avail``, ``lamph_prev_avail``, ``ifs_avail``, ``ifs_prev_avail``) and
``guard.assert_pit`` refuses the frame if any of them is later than its snapshot's ``as_of_ts``.

LAMP (table ``lamp_hourly``; newest cycle at most 6 h old):
    remaining hours = valid hours in [as_of, end of the LST day). ``lamph_rem_max_f`` max TMP over them,
    ``lamph_now_f`` TMP at as_of, ``lamph_imp_max_f`` = max(observed running max, rem max), ``lamph_up_f``
    rem max - running max, ``lamph_slope3_f`` TMP(as_of + 3 h) - TMP(as_of), ``lamph_h_to_peak`` hours to the
    first remaining argmax, ``lamph_dpd_peak_f`` TMP - DPT at that hour, ``lamph_cld_6h`` / ``lamph_cig_6h``
    mean sky-cover fraction / ceiling category over [as_of, as_of + 6 h], ``lamph_rev_f`` rem max of the
    newest minus the previous bulletin over the valid hours both cover, ``lamph_minus_cons_f`` implied max -
    multi-source consensus, ``lamph_now_err_f`` latest observation - ``lamph_now_f``.
IFS (table ``ifs_point``; target day = climate date):
    ``ifs_max_f`` max ``mx2t3`` of the newest available cycle, ``ifs_up_f`` minus the running max,
    ``ifs_minus_nbm_f`` / ``ifs_minus_cons_f`` disagreement with NBM / the consensus, ``ifs_dpd_f`` 2t - 2d at
    21Z, ``ifs_rev_f`` newest minus the previous cycle's ``ifs_max_f`` (12-h revision).
Bracket: ``b_lamph_dist_f`` / ``b_ifs_dist_f`` = bracket centre minus the implied max.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sports.features.v12_names import AVAIL_COLUMNS, V12_BRACKET_COLUMNS, V12_EVENT_COLUMNS
from sports.v11.features import KEY, _ev_sql, _events

from . import guard

LAMP_MAX_AGE_H = 6
AVAIL = "r.available_at_ts"  # the only availability expression production code uses
LAMP_TABLE = "lamp_hourly"
IFS_TABLE = "ifs_point"


def _k_to_f(k):
    return (np.asarray(k, dtype="float64") - 273.15) * 9.0 / 5.0 + 32.0


# --------------------------------------------------------------------------
# LAMP
# --------------------------------------------------------------------------
LAMP_SQL = """
    WITH ev AS ({ev}),
    cyc AS (
        SELECT e.event_ticker, e.as_of_ts, r.cycle_ts, max(r.available_at_ts) AS avail
        FROM ev e JOIN {table} r
          ON r.station_id = e.station_id AND {avail} <= e.as_of_ts
         AND r.cycle_ts >= e.as_of_ts - INTERVAL {max_age} HOUR
        GROUP BY 1, 2, 3
        QUALIFY row_number() OVER (PARTITION BY e.event_ticker, e.as_of_ts ORDER BY r.cycle_ts DESC) <= 2
    )
    SELECT c.event_ticker, c.as_of_ts, c.cycle_ts, c.avail, r.valid_ts, r.tmp_f, r.dpt_f, r.cld_frac, r.cig_cat,
           e.d1
    FROM cyc c JOIN ev e ON e.event_ticker = c.event_ticker AND e.as_of_ts = c.as_of_ts
    JOIN {table} r ON r.station_id = e.station_id AND r.cycle_ts = c.cycle_ts AND {avail} <= e.as_of_ts
     AND r.valid_ts >= e.as_of_ts AND r.valid_ts < e.d1
"""


def lamp_raw(con, ev: str, table: str = LAMP_TABLE, avail: str = AVAIL) -> pd.DataFrame:
    e = _events(con, ev)
    out = pd.DataFrame(index=pd.MultiIndex.from_frame(e[KEY]))
    cols = ["lamph_now_f", "lamph_rem_max_f", "lamph_slope3_f", "lamph_h_to_peak", "lamph_dpd_peak_f",
            "lamph_cld_6h", "lamph_cig_6h", "lamph_rev_f"]
    d = con.execute(LAMP_SQL.format(ev=ev, table=table, max_age=LAMP_MAX_AGE_H, avail=avail)).df()
    if d.empty:
        for c in cols:
            out[c] = np.nan
        out["lamph_avail"] = pd.NaT
        out["lamph_prev_avail"] = pd.NaT
        return out.reset_index()
    d = d.sort_values(KEY + ["cycle_ts", "valid_ts"], kind="mergesort").reset_index(drop=True)
    newest = d.groupby(KEY, sort=False)["cycle_ts"].transform("max")
    d["rk"] = np.where(d["cycle_ts"] == newest, 1, 2)
    a = d[d["rk"] == 1].copy()
    b = d[d["rk"] == 2].copy()
    a["lead_h"] = (a["valid_ts"] - a["as_of_ts"]).dt.total_seconds() / 3600.0
    g = a.groupby(KEY, sort=True)
    res = pd.DataFrame({"lamph_rem_max_f": g["tmp_f"].max()})
    res["lamph_avail"] = g["avail"].first()
    now = a[a["lead_h"] == 0].groupby(KEY)["tmp_f"].first()
    p3 = a[a["lead_h"] == 3].groupby(KEY)["tmp_f"].first()
    res["lamph_now_f"] = now
    res["lamph_slope3_f"] = p3 - now
    tmp_ok = a.dropna(subset=["tmp_f"])
    pk = tmp_ok.loc[tmp_ok.groupby(KEY, sort=True)["tmp_f"].idxmax()].set_index(KEY)
    res["lamph_h_to_peak"] = pk["lead_h"]
    res["lamph_dpd_peak_f"] = pk["tmp_f"] - pk["dpt_f"]
    six = a[a["lead_h"] <= 6].groupby(KEY)
    res["lamph_cld_6h"] = six["cld_frac"].mean()
    res["lamph_cig_6h"] = six["cig_cat"].mean()
    if len(b):
        j = a[KEY + ["valid_ts", "tmp_f"]].merge(b[KEY + ["valid_ts", "tmp_f"]], on=KEY + ["valid_ts"],
                                                 suffixes=("", "_p"))
        j = j.dropna(subset=["tmp_f", "tmp_f_p"])
        gj = j.groupby(KEY, sort=True)
        res["lamph_rev_f"] = gj["tmp_f"].max() - gj["tmp_f_p"].max()
        res["lamph_prev_avail"] = b.groupby(KEY, sort=True)["avail"].first()
    else:
        res["lamph_rev_f"] = np.nan
        res["lamph_prev_avail"] = pd.NaT
    out = out.join(res, how="left")
    return out.reset_index()


# --------------------------------------------------------------------------
# IFS
# --------------------------------------------------------------------------
IFS_SQL = """
    WITH ev AS ({ev}),
    cyc AS (
        SELECT e.event_ticker, e.as_of_ts, r.init_ts, max(r.available_at_ts) AS avail
        FROM ev e JOIN {table} r
          ON r.station_id = e.station_id AND {avail} <= e.as_of_ts AND r.target_date = e.climate_date
        GROUP BY 1, 2, 3
        QUALIFY row_number() OVER (PARTITION BY e.event_ticker, e.as_of_ts ORDER BY r.init_ts DESC) <= 2
    )
    SELECT c.event_ticker, c.as_of_ts, c.init_ts, c.avail, r.step, r.valid_ts, r.param, r.value_k
    FROM cyc c JOIN ev e ON e.event_ticker = c.event_ticker AND e.as_of_ts = c.as_of_ts
    JOIN {table} r ON r.station_id = e.station_id AND r.init_ts = c.init_ts AND r.target_date = e.climate_date
     AND {avail} <= e.as_of_ts
"""


def ifs_raw(con, ev: str, table: str = IFS_TABLE, avail: str = AVAIL) -> pd.DataFrame:
    e = _events(con, ev)
    out = pd.DataFrame(index=pd.MultiIndex.from_frame(e[KEY]))
    d = con.execute(IFS_SQL.format(ev=ev, table=table, avail=avail)).df()
    if d.empty:
        for c in ("ifs_max_f", "ifs_dpd_f", "ifs_rev_f"):
            out[c] = np.nan
        out["ifs_avail"] = pd.NaT
        out["ifs_prev_avail"] = pd.NaT
        return out.reset_index()
    d = d.sort_values(KEY + ["init_ts", "step", "param"], kind="mergesort").reset_index(drop=True)
    d["f"] = _k_to_f(d["value_k"])
    newest = d.groupby(KEY, sort=False)["init_ts"].transform("max")
    d["rk"] = np.where(d["init_ts"] == newest, 1, 2)
    mx = d[d["param"] == "mx2t3"]
    m1 = mx[mx["rk"] == 1].groupby(KEY, sort=True)["f"].max()
    m2 = mx[mx["rk"] == 2].groupby(KEY, sort=True)["f"].max()
    res = pd.DataFrame({"ifs_max_f": m1})
    res["ifs_rev_f"] = m1 - m2.reindex(m1.index)
    a = d[d["rk"] == 1]
    t2 = a[a["param"] == "2t"].groupby(KEY)["f"].first()
    d2 = a[a["param"] == "2d"].groupby(KEY)["f"].first()
    res["ifs_dpd_f"] = t2 - d2.reindex(t2.index)
    res["ifs_avail"] = a.groupby(KEY, sort=True)["avail"].first()
    res["ifs_prev_avail"] = d[d["rk"] == 2].groupby(KEY, sort=True)["avail"].first()
    out = out.join(res, how="left")
    return out.reset_index()


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------
def build_v12_raw(con, spine: str, lamp_table: str = LAMP_TABLE, ifs_table: str = IFS_TABLE,
                  lamp_avail: str = AVAIL, ifs_avail: str = AVAIL) -> pd.DataFrame:
    """``lamp_avail`` / ``ifs_avail`` exist only so the negative controls can plant a leak (a reader that
    trusts an earlier time than the true availability); production always uses ``AVAIL``."""
    ev = _ev_sql(con, spine)
    out = lamp_raw(con, ev, lamp_table, lamp_avail).merge(ifs_raw(con, ev, ifs_table, ifs_avail), on=KEY, how="outer")
    return out.sort_values(KEY, kind="mergesort").reset_index(drop=True)


def derive(f: pd.DataFrame) -> pd.DataFrame:
    asof = pd.to_datetime(f["as_of_ts"])
    M = f["running_max_f"].to_numpy(dtype="float64")
    cons = f["cons_mean_f"].to_numpy(dtype="float64")
    rem = f["lamph_rem_max_f"].to_numpy(dtype="float64")
    f["has_lamph"] = np.isfinite(rem).astype("float64")
    f["lamph_age_h"] = (asof - pd.to_datetime(f["lamph_avail"])).dt.total_seconds() / 3600.0
    imp = np.where(np.isfinite(rem), np.fmax(rem, M), np.nan)
    f["lamph_imp_max_f"] = imp
    f["lamph_up_f"] = rem - M
    f["lamph_minus_cons_f"] = imp - cons
    f["lamph_now_err_f"] = f["temp_now_f"].to_numpy(dtype="float64") - f["lamph_now_f"].to_numpy(dtype="float64")
    ifs = f["ifs_max_f"].to_numpy(dtype="float64")
    f["has_ifs"] = np.isfinite(ifs).astype("float64")
    f["ifs_age_h"] = (asof - pd.to_datetime(f["ifs_avail"])).dt.total_seconds() / 3600.0
    f["ifs_up_f"] = ifs - M
    f["ifs_minus_nbm_f"] = ifs - f["nbm_tmax_f"].to_numpy(dtype="float64")
    f["ifs_minus_cons_f"] = ifs - cons
    bc = f["b_center"].to_numpy(dtype="float64")
    f["b_lamph_dist_f"] = bc - imp
    f["b_ifs_dist_f"] = bc - ifs
    missing = [c for c in V12_EVENT_COLUMNS + V12_BRACKET_COLUMNS + AVAIL_COLUMNS if c not in f]
    if missing:
        raise KeyError(f"v1.2 feature columns not built: {missing}")
    return f


def add_v12_features(con, frame: pd.DataFrame, spine: str, lamp_table: str = LAMP_TABLE,
                     ifs_table: str = IFS_TABLE) -> pd.DataFrame:
    """The M3 (+ v1.1) frame plus every Challenger v1.2 column; refuses any non-point-in-time row."""
    guard.assert_frame(frame, name="v1.2 feature frame")
    raw = build_v12_raw(con, spine, lamp_table, ifs_table)
    clash = [c for c in raw.columns if c in frame.columns and c not in KEY]
    if clash:
        raise KeyError(f"v1.2 columns already in the frame: {clash}")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        out = derive(frame.merge(raw, on=KEY, how="left").copy()).copy()
    guard.assert_pit(out, AVAIL_COLUMNS, name="v1.2 feature frame")
    return out.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)
