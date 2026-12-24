#!/usr/bin/env python3
"""Track 1 leakage audit for Open-Meteo Previous-Runs leads used as multi-NWP features.

Open-Meteo docs: temperature_2m_previous_dayK(valid=T) is the value predicted 24*K hours before T,
i.e. from a run initialized at T - 24K h. For each station x climate day (LST day) x model:
  - day0: generating run init = T (post-00Z of D for every hour)  -> excluded from all arms.
  - day1: generating run init = T - 24h. Checked against (a) 00Z of climate date D and (b) the 06:00
    local-wall-clock entry on D, with 0/3/4/6 h publication lag.
  - day2: generating run init = T - 48h.
Also reports station-day MAE vs the settled CLI high per lead, and the bias-correction causality.
Reads only <= 2026-12-18 data. Output: data/track1_multinwp/leakage_audit.json
"""
from __future__ import annotations
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
OUT = REPO / "data/track1_multinwp"
DEV_END = dt.date(2026, 12, 18)
LST_OFF = {"KNYC": -5, "KMDW": -6, "KMIA": -5, "KAUS": -6, "KLAX": -8, "KDEN": -7, "KPHL": -5, "KATL": -5,
           "KBOS": -5, "KDCA": -5, "KDFW": -6, "KHOU": -6, "KSEA": -8, "KSFO": -8, "KPHX": -7, "KLAS": -8,
           "KMSP": -6, "KSAT": -6, "KOKC": -6, "KMSY": -6, "KSAN": -8, "KEWR": -5, "KTTN": -5, "KSDF": -5}


def dst_flag(ts: pd.Series) -> pd.Series:
    y = ts.dt.year
    start = pd.to_datetime(y.astype(str) + "-03-08")
    start = start + pd.to_timedelta((6 - start.dt.day_of_week) % 7, unit="D")
    end = pd.to_datetime(y.astype(str) + "-11-01")
    end = end + pd.to_timedelta((6 - end.dt.day_of_week) % 7, unit="D")
    return ((ts >= start) & (ts < end)).astype(int)


def main():
    H = pd.read_parquet(OUT / "openmeteo_prevruns_hourly.parquet")
    assert H.time_utc.max() < pd.Timestamp("2026-12-20")
    off = H.station_id.map(LST_OFF)
    H["lst"] = H.time_utc + pd.to_timedelta(off, unit="h")
    H["cd"] = H.lst.dt.date
    H = H[(H.cd >= dt.date(2025, 5, 16)) & (H.cd <= DEV_END)].copy()
    off = H.station_id.map(LST_OFF)
    H["dst"] = dst_flag(pd.to_datetime(H.cd))
    H["z00"] = pd.to_datetime(H.cd)
    H["t06utc"] = pd.to_datetime(H.cd) + pd.Timedelta(hours=6) - pd.to_timedelta(off + H.dst, unit="h")
    res = {"hourly_share_run_init_after_00z_D": {}, "daily_max": {}}
    for k, lead in (("t_day0", 0), ("t_day1", 24), ("t_day2", 48)):
        H[k + "_init"] = H.time_utc - pd.Timedelta(hours=lead)
        res["hourly_share_run_init_after_00z_D"][k] = round(float((H[k + "_init"] > H.z00).mean()), 4)
    lags = (0, 3, 4, 6)
    rows = []
    for (st, cd, m), g in H.groupby(["station_id", "cd", "model"]):
        r = {"st": st, "cd": cd, "m": m}
        for k in ("t_day0", "t_day1", "t_day2"):
            gg = g.dropna(subset=[k])
            if len(gg) < 20:
                continue
            full = gg[k].max()
            r[k] = full
            c = gg[gg[k + "_init"] <= gg.z00]
            r[k + "_cz"] = c[k].max() if len(c) else np.nan
            if k == "t_day1":
                for L in lags:
                    c = gg[gg[k + "_init"] + pd.Timedelta(hours=L) <= gg.t06utc]
                    r[f"d1_c06_lag{L}"] = c[k].max() if len(c) else np.nan
        rows.append(r)
    R = pd.DataFrame(rows)
    for k in ("t_day0", "t_day1", "t_day2"):
        d = R[k] - R[k + "_cz"]
        res["daily_max"][k] = {
            "n_station_model_days": int(R[k].notna().sum()),
            "share_no_causal_hour_at_00z": round(float((R[k].notna() & R[k + "_cz"].isna()).mean()), 4),
            "share_full_max_gt_00z_causal_max": round(float((d > 1e-6).mean()), 4),
            "mean_diff_F": round(float(d.mean()), 4) if d.notna().any() else None,
        }
    res["daily_max"]["t_day1_vs_06h_local"] = {
        f"pub_lag_{L}h": {"share_days_differ": round(float(((R.t_day1 - R[f"d1_c06_lag{L}"]) > 1e-6).mean()), 4),
                          "mean_diff_F": round(float((R.t_day1 - R[f"d1_c06_lag{L}"]).mean()), 4)}
        for L in lags}
    dd = R.t_day1 - R.t_day1_cz
    R["mon"] = pd.to_datetime(R.cd).dt.month
    res["daily_max"]["t_day1_00z_affected_share_by_month"] = {
        int(k): round(float(v), 4) for k, v in R.assign(a=dd > 1e-6).groupby("mon").a.mean().items()}

    # skill per lead vs settled CLI high (station-day)
    import train_wn3_d0_00z as T
    df, _ = T.load_unified_with_d0_00z_and_rev()
    df = df[df.climate_date <= DEV_END].copy()
    df["climate_date"] = pd.to_datetime(df.climate_date).dt.date
    W = pd.read_parquet(OUT / "openmeteo_daily_max.parquet")
    W["climate_date"] = pd.to_datetime(W.climate_date).dt.date
    sd = df.drop_duplicates(["station_id", "climate_date"]).merge(W, on=["station_id", "climate_date"], how="left")
    skill = {}
    for c in [c for c in sd.columns if c.startswith("om_")] + ["wn3_tmax_mean_f", "nbm_tmax_f", "hrrr_day_max_f",
                                                             "gefs_mean_f", "aigfs_max_f"]:
        m = sd[c].notna() & sd.label_f.notna()
        e = sd.loc[m, c] - sd.loc[m, "label_f"]
        skill[c] = {"n": int(m.sum()), "mae": round(float(e.abs().mean()), 3), "bias": round(float(e.mean()), 3),
                    "corr": round(float(sd.loc[m, c].corr(sd.loc[m, "label_f"])), 4)}
    res["station_day_skill_vs_cli"] = skill
    res["bias_correction"] = "per station x model rolling median error over previous 60 station-days with climate_date <= D-2"
    (OUT / "leakage_audit.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "station_day_skill_vs_cli"}, indent=1))
    for k, v in skill.items():
        print(k, v)


if __name__ == "__main__":
    main()
