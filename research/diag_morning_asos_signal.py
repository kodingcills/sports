#!/usr/bin/env python3
"""Orthogonal morning ASOS/METAR signal feasibility diagnostic.

Question: do *actual* morning surface observations (06h / 10h local snapshots, causal with a
reporting lag) predict the WeatherNext 3 d0 00Z daily-high error (actual_high - wn3_tmax_mean),
and do they add anything beyond the Kalshi market-implied mean and the d0_00z_rev (h5_stack)
model?

Inputs (read-only, all already on disk):
  - IEM ASOS obs in the placetime/spatial-oos worktree duckdbs (METAR/SPECI/HFMETAR, raw text)
  - settlement labels (label_f) from the same duckdbs
  - data/wn3_24stn_d0_00z.parquet (wn3 d0 00Z tmax mean)
  - frame parquets (Kalshi market-implied mean mkt_mean per snapshot)
  - data/train_wn3_d0_00z_preds.parquet (d0_rev_h5_stack bracket probabilities)

Strictly climate_date <= 2026-12-18. $0 BigQuery, $0 capital. Writes data/diag_morning_asos_signal.json.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
OUT = REPO / "data" / "diag_morning_asos_signal.json"
EVAL_END = pd.Timestamp("2026-12-18")
PT = Path("/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146/data/placetime")
OOS = Path("/Users/tofuinparis/.t3/worktrees/sports/spatial-oos-17-cities-8a784f356ea3f0ee/data/spatial_oos17")
DBS = [PT / "dev5/sports.duckdb", PT / "p13/sports.duckdb", PT / "phllax/sports.duckdb", OOS / "sports_oos17.duckdb"]
FRAMES = [PT / "dev5/frame.parquet", PT / "p13/frame.parquet", PT / "phllax/frame.parquet", OOS / "frame_oos17.parquet"]
LAG = pd.Timedelta(minutes=10)          # reporting lag required by the spec
LAG_STORED = pd.Timedelta(minutes=25)   # availability lag stored by the ingest (sensitivity)
SKY = {"SKC": 0.0, "CLR": 0.0, "NCD": 0.0, "NSC": 0.0, "FEW": 0.2, "SCT": 0.4, "BKN": 0.75, "OVC": 1.0, "VV": 1.0}

RE_TGRP = re.compile(r"\bT([01])(\d{3})([01])(\d{3})\b")
RE_BODY = re.compile(r"^(M?\d{2})/(M?\d{2})?$")
RE_WIND = re.compile(r"^(\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?KT$")
RE_SKY = re.compile(r"^(SKC|CLR|NCD|NSC|FEW|SCT|BKN|OVC|VV)(\d{3})?")


def c_to_f(c):
    return c * 9.0 / 5.0 + 32.0


def signed(s):
    return -float(s[1:]) if s.startswith("M") else float(s)


def parse_metar(raw: str):
    body = raw.split(" RMK")[0]
    toks = body.split()
    temp = dew = None
    m = RE_TGRP.search(raw)
    if m:
        temp = c_to_f((-1 if m.group(1) == "1" else 1) * int(m.group(2)) / 10.0)
        dew = c_to_f((-1 if m.group(3) == "1" else 1) * int(m.group(4)) / 10.0)
    wspd = None
    sky = None
    for t in toks:
        if temp is None or dew is None:
            mb = RE_BODY.match(t)
            if mb and "/" in t:
                if temp is None:
                    temp = c_to_f(signed(mb.group(1)))
                if dew is None and mb.group(2):
                    dew = c_to_f(signed(mb.group(2)))
        mw = RE_WIND.match(t)
        if mw and wspd is None:
            wspd = float(mw.group(2))
        ms = RE_SKY.match(t)
        if ms:
            v = SKY[ms.group(1)]
            sky = v if sky is None else max(sky, v)
    if sky is None and ("CLR" in toks or "SKC" in toks):
        sky = 0.0
    return temp, dew, wspd, sky


def load_obs():
    parts = []
    inv = []
    for db in DBS:
        c = duckdb.connect(str(db), read_only=True)
        d = c.execute("select station_id, obs_ts, report_kind, raw_text from asos_observations "
                      "where obs_ts < '2026-12-19 12:00:00'").df()
        inv.append({"db": str(db), "rows": int(len(d)), "stations": sorted(d.station_id.unique()),
                    "min_obs_utc": str(d.obs_ts.min()), "max_obs_utc": str(d.obs_ts.max())})
        parts.append(d)
        c.close()
    obs = pd.concat(parts, ignore_index=True).drop_duplicates(["station_id", "obs_ts", "report_kind"])
    parsed = [parse_metar(r) for r in obs.raw_text.astype(str)]
    obs[["t_f", "dew_f", "wspd_kt", "sky"]] = pd.DataFrame(parsed, index=obs.index)
    obs = obs.sort_values(["station_id", "obs_ts"]).reset_index(drop=True)
    return obs, inv


def load_labels():
    parts = []
    for db in DBS:
        c = duckdb.connect(str(db), read_only=True)
        parts.append(c.execute("select station_id, climate_date, label_f from settlement_labels").df())
        c.close()
    lab = pd.concat(parts, ignore_index=True)
    lab["climate_date"] = pd.to_datetime(lab["climate_date"])
    lab = lab.dropna(subset=["label_f"]).drop_duplicates(["station_id", "climate_date"])
    return lab[lab.climate_date <= EVAL_END]


def load_market_means():
    parts = []
    for f in FRAMES:
        d = pd.read_parquet(f, columns=["station_id", "climate_date", "as_of_ts", "local_hour", "mkt_mean", "mkt_std"])
        parts.append(d.drop_duplicates(["station_id", "climate_date", "local_hour"]))
    m = pd.concat(parts, ignore_index=True)
    m["climate_date"] = pd.to_datetime(m["climate_date"])
    # prefer rows with non-null mkt_mean when duplicated across stores
    m = m.sort_values("mkt_mean", na_position="last").drop_duplicates(["station_id", "climate_date", "local_hour"])
    return m[m.climate_date <= EVAL_END]


def model_implied_mean():
    """Implied daily-high mean from d0_rev_h5_stack bracket probabilities (bracket midpoints)."""
    P = pd.read_parquet(REPO / "data" / "train_wn3_d0_00z_preds.parquet",
                        columns=["station_id", "climate_date", "local_hour", "market_ticker", "p_market",
                                 "d0_rev_h5_stack", "d0_00z_h5_stack", "y"])
    P["climate_date"] = pd.to_datetime(P["climate_date"])
    P = P[P.climate_date <= EVAL_END]
    br = []
    for f in FRAMES:
        br.append(pd.read_parquet(f, columns=["station_id", "climate_date", "local_hour", "market_ticker",
                                              "strike_type", "bracket_lo", "bracket_hi"])
                  .drop_duplicates(["station_id", "climate_date", "local_hour", "market_ticker"]))
    B = pd.concat(br, ignore_index=True)
    B["climate_date"] = pd.to_datetime(B["climate_date"])
    B = B.drop_duplicates(["station_id", "climate_date", "local_hour", "market_ticker"])
    P = P.merge(B, on=["station_id", "climate_date", "local_hour", "market_ticker"], how="left")
    st = P["strike_type"].astype(str)
    lo = P["bracket_lo"].astype(float)
    hi = P["bracket_hi"].astype(float)
    mid = np.where(st == "between", (lo + hi) / 2.0,
                   np.where(st == "greater", lo + 1.0, np.where(st == "less", hi - 1.0, np.nan)))
    # tail strikes: 'greater' floor_strike -> >= floor+1 ; 'less' cap -> <= cap-1. Approximate tail centre 1.5F beyond edge.
    mid = np.where(st == "greater", lo + 1.5, np.where(st == "less", hi - 1.5, mid))
    P["mid"] = mid
    P = P[P["mid"].notna()]
    out = []
    for col, name in [("d0_rev_h5_stack", "model_mean"), ("d0_00z_h5_stack", "model00z_mean"), ("p_market", "mkt_mean_from_preds")]:
        g = P[P[col].notna()].copy()
        g["w"] = g[col].clip(lower=0)
        s = g.groupby(["station_id", "climate_date", "local_hour"]).apply(
            lambda x: np.sum(x["w"] * x["mid"]) / np.sum(x["w"]) if np.sum(x["w"]) > 0 else np.nan,
            include_groups=False).rename(name).reset_index()
        out.append(s)
    M = out[0]
    for s in out[1:]:
        M = M.merge(s, on=["station_id", "climate_date", "local_hour"], how="outer")
    return M


def seasonal_clim(panel, col, half_window=15, min_n=5):
    out = pd.Series(np.nan, index=panel.index)
    doy = panel.climate_date.dt.day_of_year.to_numpy()
    pos = {ix: i for i, ix in enumerate(panel.index)}
    for stn, g in panel.groupby("station_id"):
        idx = g.index.to_numpy()
        dd = np.array([doy[pos[ix]] for ix in idx])
        vals = g[col].to_numpy(float)
        dates = g["climate_date"].to_numpy()
        for i in range(len(g)):
            diff = np.abs(dd[:i] - dd[i])
            diff = np.minimum(diff, 366 - diff)
            m = (diff <= half_window) & np.isfinite(vals[:i]) & (dates[:i] < dates[i])
            if m.sum() >= min_n:
                out.loc[idx[i]] = vals[:i][m].mean()
    return out


def snapshot_features(obs_by_stn, snaps, lag):
    rows = []
    for stn, g in snaps.groupby("station_id"):
        o = obs_by_stn.get(stn)
        if o is None:
            continue
        ts = o["obs_ts"].values
        for r in g.itertuples():
            cutoff = r.as_of_ts - lag
            j = np.searchsorted(ts, np.datetime64(cutoff), side="right") - 1
            if j < 0:
                continue
            # latest obs with a temperature at or before cutoff (look back up to 90 min)
            k = j
            while k >= 0 and not np.isfinite(o["t_f"].iat[k]) and (cutoff - o["obs_ts"].iat[k]) <= pd.Timedelta(minutes=90):
                k -= 1
            if k < 0 or not np.isfinite(o["t_f"].iat[k]) or (cutoff - o["obs_ts"].iat[k]) > pd.Timedelta(minutes=90):
                continue
            cur = o.iloc[k]
            # obs ~3h earlier (target time = current obs time - 3h, nearest within 40 min, at or before)
            tgt = cur.obs_ts - pd.Timedelta(hours=3)
            j3 = np.searchsorted(ts, np.datetime64(tgt), side="right") - 1
            t3 = np.nan
            if j3 >= 0:
                kk = j3
                while kk >= 0 and not np.isfinite(o["t_f"].iat[kk]) and (tgt - o["obs_ts"].iat[kk]) <= pd.Timedelta(minutes=40):
                    kk -= 1
                if kk >= 0 and np.isfinite(o["t_f"].iat[kk]) and abs(o["obs_ts"].iat[kk] - tgt) <= pd.Timedelta(minutes=40):
                    t3 = o["t_f"].iat[kk]
            # running max / min since 00 LST of the climate day (LST = standard time; use as_of to infer)
            day_start = r.lst_day_start_utc
            w = o[(o.obs_ts >= day_start) & (o.obs_ts <= cutoff)]
            rows.append({
                "station_id": stn, "climate_date": r.climate_date, "local_hour": r.local_hour,
                "obs_ts": cur.obs_ts, "obs_age_min": (r.as_of_ts - cur.obs_ts).total_seconds() / 60.0,
                "t_now": cur.t_f, "dew_now": cur.dew_f, "wspd_now": cur.wspd_kt, "sky_now": cur.sky,
                "t_3h_ago": t3, "run_max_so_far": np.nanmax(w["t_f"].values) if w["t_f"].notna().any() else np.nan,
                "run_min_so_far": np.nanmin(w["t_f"].values) if w["t_f"].notna().any() else np.nan,
            })
    return pd.DataFrame(rows)


def rmse(e):
    e = np.asarray(e, float)
    return float(np.sqrt(np.mean(e ** 2)))


def r4(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 4)


def ridge_fit(X, y, alpha):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    A = np.c_[np.ones(len(Xs)), Xs]
    R = np.eye(A.shape[1]) * alpha
    R[0, 0] = 0
    b = np.linalg.solve(A.T @ A + R, A.T @ y)
    return {"mu": mu, "sd": sd, "b": b}


def ridge_pred(m, X):
    Xs = (np.asarray(X, float) - m["mu"]) / m["sd"]
    return np.c_[np.ones(len(Xs)), Xs] @ m["b"]


def walk_forward(df, target, base_feats, add_feats, alpha=10.0, min_train_days=60, refit_days=14):
    """ Expanding-window, date-blocked walk-forward. Returns OOS predictions for base and base+add. """
    d = df.dropna(subset=[target] + base_feats + add_feats).sort_values("climate_date").copy()
    dates = np.array(sorted(d.climate_date.unique()))
    if len(dates) <= min_train_days + 5:
        return None
    preds = []
    i = min_train_days
    while i < len(dates):
        tr_end = dates[i - 1]
        te_dates = dates[i:i + refit_days]
        tr = d[d.climate_date <= tr_end]
        te = d[d.climate_date.isin(te_dates)]
        mb = ridge_fit(tr[base_feats], tr[target], alpha)
        ma = ridge_fit(tr[base_feats + add_feats], tr[target], alpha)
        p = te[["station_id", "climate_date", target]].copy()
        p["pred_base"] = ridge_pred(mb, te[base_feats])
        p["pred_add"] = ridge_pred(ma, te[base_feats + add_feats])
        # naive baseline: per-station mean target on train (bias correction only)
        sm = tr.groupby("station_id")[target].mean()
        p["pred_station_mean"] = te["station_id"].map(sm).fillna(tr[target].mean()).values
        preds.append(p)
        i += refit_days
    P = pd.concat(preds, ignore_index=True)
    e0 = P[target] - P["pred_station_mean"]
    eb = P[target] - P["pred_base"]
    ea = P[target] - P["pred_add"]
    # date-block bootstrap of RMSE reduction
    rng = np.random.default_rng(7)
    ud = P.climate_date.unique()
    by = {dd: idx.values for dd, idx in P.groupby("climate_date").groups.items()}
    diffs = []
    for _ in range(1000):
        samp = rng.choice(ud, size=len(ud), replace=True)
        idx = np.concatenate([by[s] for s in samp])
        diffs.append(rmse(eb.loc[idx]) - rmse(ea.loc[idx]))
    diffs = np.array(diffs)
    return {
        "n_oos": int(len(P)), "n_oos_dates": int(len(ud)),
        "oos_start": str(pd.Timestamp(ud.min()).date()), "oos_end": str(pd.Timestamp(ud.max()).date()),
        "rmse_station_mean_only": r4(rmse(e0)),
        "rmse_base": r4(rmse(eb)), "rmse_base_plus_asos": r4(rmse(ea)),
        "rmse_reduction_asos": r4(rmse(eb) - rmse(ea)),
        "rmse_reduction_asos_pct": r4(100 * (rmse(eb) - rmse(ea)) / rmse(eb)),
        "boot_ci95_reduction": [r4(np.percentile(diffs, 2.5)), r4(np.percentile(diffs, 97.5))],
        "boot_p_reduction_le_0": r4(np.mean(diffs <= 0)),
        "mae_base": r4(np.mean(np.abs(eb))), "mae_base_plus_asos": r4(np.mean(np.abs(ea))),
    }, P


ASOS_FEATS_COMMON = ["t_anom", "dew_dep", "wspd_now", "sky_now", "runmax_minus_wn3"]


def build_panel(lag):
    obs, inv = load_obs()
    lab = load_labels()
    mk = load_market_means()
    wn = pd.read_parquet(REPO / "data" / "wn3_24stn_d0_00z.parquet",
                         columns=["station_id", "climate_date", "wn3_tmax_mean_f", "wn3_tmax_spread_f", "wn3_tmin_mean_f"])
    wn["climate_date"] = pd.to_datetime(wn["climate_date"])
    wn = wn[wn.climate_date <= EVAL_END]
    snaps = mk[mk.local_hour.isin([6, 10])][["station_id", "climate_date", "as_of_ts", "local_hour"]].drop_duplicates()
    # LST day start in UTC: LST offset (standard) ; climate day starts 00 LST = 01 local during DST, but obs window
    # from 00 LST is fine for running max/min since midnight LST.
    LST = {"KATL": -5, "KBOS": -5, "KDCA": -5, "KEWR": -5, "KMIA": -5, "KNYC": -5, "KPHL": -5, "KSDF": -5, "KTTN": -5,
           "KAUS": -6, "KDFW": -6, "KHOU": -6, "KMDW": -6, "KMSP": -6, "KMSY": -6, "KOKC": -6, "KSAT": -6,
           "KDEN": -7, "KPHX": -7, "KLAS": -8, "KLAX": -8, "KSAN": -8, "KSEA": -8, "KSFO": -8}
    snaps["lst_day_start_utc"] = snaps["climate_date"] - pd.to_timedelta(snaps["station_id"].map(LST), unit="h")
    obs_by = {s: g.reset_index(drop=True) for s, g in obs.groupby("station_id")}
    F = snapshot_features(obs_by, snaps, lag)
    F6 = F[F.local_hour == 6].drop(columns="local_hour").add_suffix("_06").rename(
        columns={"station_id_06": "station_id", "climate_date_06": "climate_date"})
    F10 = F[F.local_hour == 10].drop(columns="local_hour").add_suffix("_10").rename(
        columns={"station_id_10": "station_id", "climate_date_10": "climate_date"})
    panel = snaps[["station_id", "climate_date"]].drop_duplicates()
    panel = panel.merge(F6, on=["station_id", "climate_date"], how="left").merge(F10, on=["station_id", "climate_date"], how="left")
    panel = panel.merge(lab, on=["station_id", "climate_date"], how="inner")
    panel = panel.merge(wn, on=["station_id", "climate_date"], how="inner")
    for h in (6, 10):
        m = mk[mk.local_hour == h][["station_id", "climate_date", "mkt_mean", "mkt_std"]].rename(
            columns={"mkt_mean": f"mkt_mean_{h:02d}", "mkt_std": f"mkt_std_{h:02d}"})
        panel = panel.merge(m, on=["station_id", "climate_date"], how="left")
    panel = panel[panel.climate_date <= EVAL_END].copy()
    panel["err_wn3"] = panel["label_f"] - panel["wn3_tmax_mean_f"]
    # station-month climatology of morning temps, causal: expanding mean over prior dates only, same station & month
    panel["month"] = panel.climate_date.dt.month
    panel = panel.sort_values(["station_id", "climate_date"])
    for h in ("06", "10"):
        col = f"t_now_{h}"
        # seasonal climatology: mean of the same station's morning temp on STRICTLY PRIOR dates within
        # +/- 15 days of year (handles the first days of each month; never uses the annual mean)
        panel[f"t_clim_{h}"] = seasonal_clim(panel, col)
        panel[f"t_anom_{h}"] = panel[col] - panel[f"t_clim_{h}"]
        panel[f"dew_dep_{h}"] = panel[f"t_now_{h}"] - panel[f"dew_now_{h}"]
        panel[f"t_minus_wn3_{h}"] = panel[col] - panel["wn3_tmax_mean_f"]
        panel[f"runmax_minus_wn3_{h}"] = panel[f"run_max_so_far_{h}"] - panel["wn3_tmax_mean_f"]
        panel[f"trend3h_{h}"] = panel[f"t_now_{h}"] - panel[f"t_3h_ago_{h}"]
    panel["warm_06_10"] = panel["t_now_10"] - panel["t_now_06"]
    cov = {"obs_inventory": inv, "obs_rows_union": int(len(obs)),
           "stations_with_obs": sorted(obs.station_id.unique()),
           "panel_station_days": int(len(panel)),
           "panel_with_06_obs": int(panel.t_now_06.notna().sum()),
           "panel_with_10_obs": int(panel.t_now_10.notna().sum()),
           "median_obs_age_min_06": r4(panel.obs_age_min_06.median()),
           "median_obs_age_min_10": r4(panel.obs_age_min_10.median()),
           "date_range": [str(panel.climate_date.min().date()), str(panel.climate_date.max().date())],
           "by_station": panel.groupby("station_id").agg(n=("label_f", "size"), n06=("t_now_06", "count"),
                                                         n10=("t_now_10", "count"),
                                                         start=("climate_date", "min"), end=("climate_date", "max"))
           .reset_index().astype(str).to_dict("records")}
    return panel, cov


def corr_block(d, feats, target):
    out = {}
    for f in feats:
        x = d[[f, target]].dropna()
        if len(x) < 20:
            out[f] = {"n": int(len(x))}
            continue
        r = float(np.corrcoef(x[f], x[target])[0, 1])
        out[f] = {"n": int(len(x)), "pearson_r": r4(r), "r2": r4(r * r),
                  "spearman_r": r4(x[f].corr(x[target], method="spearman"))}
    return out


def partial_corr(d, f, target, controls):
    x = d[[f, target] + controls].dropna()
    if len(x) < 30:
        return {"n": int(len(x))}
    C = np.c_[np.ones(len(x)), x[controls].values]
    rf = x[f].values - C @ np.linalg.lstsq(C, x[f].values, rcond=None)[0]
    rt = x[target].values - C @ np.linalg.lstsq(C, x[target].values, rcond=None)[0]
    return {"n": int(len(x)), "partial_r": r4(np.corrcoef(rf, rt)[0, 1])}


def bracket_logloss_test(panel, hour):
    """Does an ASOS-corrected centre improve bracket log loss beyond market and d0_rev? Walk-forward."""
    P = pd.read_parquet(REPO / "data" / "train_wn3_d0_00z_preds.parquet",
                        columns=["station_id", "climate_date", "local_hour", "market_ticker", "p_market",
                                 "d0_rev_h5_stack", "y", "snapshot_id"])
    P["climate_date"] = pd.to_datetime(P["climate_date"])
    P = P[(P.climate_date <= EVAL_END) & (P.local_hour == hour) & P.d0_rev_h5_stack.notna()].copy()
    h = f"{hour:02d}"
    feats = [f"t_anom_{h}", f"trend3h_{h}", f"dew_dep_{h}", f"wspd_now_{h}", f"sky_now_{h}", f"runmax_minus_wn3_{h}"]
    if hour == 10:
        feats.append("warm_06_10")
    pan = panel[["station_id", "climate_date", "label_f"] + feats].copy()
    # OOS ASOS correction of model centre error and market centre error
    res = {}
    for tgt, base in [("model_err", ["model_mean", "wn3_tmax_mean_f"]), ("mkt_err", ["mkt_mean_h"])]:
        pass
    return P, feats


def main():
    t0 = time.time()
    out = {"created_local": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "eval_end_guard": "2026-12-18", "reporting_lag_min": 10}
    panel, cov = build_panel(LAG)
    out["coverage"] = cov
    mm = model_implied_mean()
    for h in (6, 10):
        m = mm[mm.local_hour == h].drop(columns="local_hour")
        m = m.rename(columns={c: f"{c}_{h:02d}" for c in m.columns if c not in ("station_id", "climate_date")})
        panel = panel.merge(m, on=["station_id", "climate_date"], how="left")

    results = {}
    for h, hs in [(6, "06"), (10, "10")]:
        asos = [f"t_anom_{hs}", f"trend3h_{hs}", f"dew_dep_{hs}", f"wspd_now_{hs}", f"sky_now_{hs}",
                f"runmax_minus_wn3_{hs}", f"t_minus_wn3_{hs}"]
        if h == 10:
            asos.append("warm_06_10")
        d = panel.copy()
        blk = {"asos_features": asos}
        blk["n_station_days"] = int(d[f"t_now_{hs}"].notna().sum())
        blk["wn3_error_rmse_raw"] = r4(rmse(d["err_wn3"].dropna()))
        blk["wn3_error_bias"] = r4(d["err_wn3"].mean())
        blk["corr_asos_vs_wn3_error"] = corr_block(d, asos, "err_wn3")
        # 1) OOS: predict wn3 error from station/season baseline vs + ASOS
        d["month_sin"] = np.sin(2 * np.pi * d.climate_date.dt.day_of_year / 365.25)
        d["month_cos"] = np.cos(2 * np.pi * d.climate_date.dt.day_of_year / 365.25)
        st_dum = pd.get_dummies(d["station_id"], prefix="st", dtype=float)
        d = pd.concat([d, st_dum], axis=1)
        st_cols = list(st_dum.columns)
        wf = walk_forward(d, "err_wn3", st_cols + ["month_sin", "month_cos", "wn3_tmax_spread_f"], asos)
        blk["wf_wn3_error_station_season_base_vs_asos"] = wf[0] if wf else None
        # Oct-Dec slice of the same OOS predictions
        if wf:
            P = wf[1]
            s = P[P.climate_date >= "2026-10-01"]
            if len(s):
                blk["wf_wn3_error_oct_dec18"] = {
                    "n": int(len(s)),
                    "rmse_base": r4(rmse(s.err_wn3 - s.pred_base)),
                    "rmse_base_plus_asos": r4(rmse(s.err_wn3 - s.pred_add)),
                    "rmse_reduction": r4(rmse(s.err_wn3 - s.pred_base) - rmse(s.err_wn3 - s.pred_add))}
        # 2) incremental beyond Kalshi market mean and beyond d0_rev model mean
        d["mkt_err"] = d["label_f"] - d[f"mkt_mean_{hs}"]
        d["model_err"] = d["label_f"] - d[f"model_mean_{hs}"]
        d["model_minus_mkt"] = d[f"model_mean_{hs}"] - d[f"mkt_mean_{hs}"]
        d["wn3_minus_mkt"] = d["wn3_tmax_mean_f"] - d[f"mkt_mean_{hs}"]
        dd = d[d.climate_date >= "2026-03-20"]  # d0_rev OOS predictions start 2026-03-20
        blk["n_with_model_mean"] = int(dd[f"model_mean_{hs}"].notna().sum())
        blk["rmse_levels"] = {
            "wn3_raw": r4(rmse(dd["err_wn3"].dropna())),
            "market_mean": r4(rmse(dd["mkt_err"].dropna())),
            "d0_rev_model_mean": r4(rmse(dd["model_err"].dropna())),
        }
        blk["corr_asos_vs_market_error"] = corr_block(dd, asos, "mkt_err")
        blk["corr_asos_vs_model_error"] = corr_block(dd, asos, "model_err")
        blk["partial_corr_asos_vs_model_error_given_mkt"] = {
            f: partial_corr(dd, f, "model_err", [f"mkt_mean_{hs}", "model_minus_mkt"]) for f in asos}
        base_mkt = st_cols + ["month_sin", "month_cos", f"mkt_mean_{hs}", f"mkt_std_{hs}", "wn3_tmax_mean_f"]
        wf2 = walk_forward(dd, "label_f", base_mkt, asos)
        blk["wf_label_market_plus_wn3_base_vs_asos"] = wf2[0] if wf2 else None
        base_model = st_cols + ["month_sin", "month_cos", f"model_mean_{hs}", f"mkt_mean_{hs}", f"mkt_std_{hs}"]
        wf3 = walk_forward(dd, "label_f", base_model, asos)
        blk["wf_label_model_plus_market_base_vs_asos"] = wf3[0] if wf3 else None
        if wf3:
            P3 = wf3[1]
            s = P3[P3.climate_date >= "2026-10-01"]
            blk["wf_label_model_plus_market_oct_dec18"] = {
                "n": int(len(s)), "rmse_base": r4(rmse(s.label_f - s.pred_base)),
                "rmse_base_plus_asos": r4(rmse(s.label_f - s.pred_add)),
                "rmse_reduction": r4(rmse(s.label_f - s.pred_base) - rmse(s.label_f - s.pred_add))}
            per = {}
            for stn, g in P3.groupby("station_id"):
                per[stn] = {"n": int(len(g)), "rmse_base": r4(rmse(g.label_f - g.pred_base)),
                            "rmse_base_plus_asos": r4(rmse(g.label_f - g.pred_add)),
                            "reduction": r4(rmse(g.label_f - g.pred_base) - rmse(g.label_f - g.pred_add))}
            blk["wf_label_model_plus_market_by_station"] = per
            # December slice and KHOU December: where market beat model
            dec = P3[P3.climate_date >= "2026-12-01"]
            blk["wf_label_model_plus_market_dec1_18"] = {
                "n": int(len(dec)), "rmse_base": r4(rmse(dec.label_f - dec.pred_base)),
                "rmse_base_plus_asos": r4(rmse(dec.label_f - dec.pred_add))}
            kd = dec[dec.station_id == "KHOU"]
            blk["khou_dec1_18"] = {"n": int(len(kd)),
                                   "rmse_base": r4(rmse(kd.label_f - kd.pred_base)) if len(kd) else None,
                                   "rmse_base_plus_asos": r4(rmse(kd.label_f - kd.pred_add)) if len(kd) else None}
        kh = dd[dd.station_id == "KHOU"]
        blk["khou_diagnostics"] = {
            "n": int(len(kh)),
            "rmse_market_mean": r4(rmse(kh["mkt_err"].dropna())),
            "rmse_model_mean": r4(rmse(kh["model_err"].dropna())),
            "rmse_wn3": r4(rmse(kh["err_wn3"].dropna())),
            "corr_asos_vs_model_error": corr_block(kh, asos, "model_err"),
            "corr_asos_vs_market_error": corr_block(kh, asos, "mkt_err"),
        }
        khd = kh[kh.climate_date >= "2026-12-01"]
        blk["khou_diagnostics"]["dec_rows"] = khd[["climate_date", "label_f", "wn3_tmax_mean_f", f"mkt_mean_{hs}",
                                                    f"model_mean_{hs}", f"t_now_{hs}", f"t_anom_{hs}",
                                                    f"trend3h_{hs}", f"sky_now_{hs}"]].astype(str).to_dict("records")
        results[f"{h:02d}h"] = blk
    out["results"] = results

    # sensitivity: stored 25-min availability lag, 10h only, headline numbers
    panel25, cov25 = build_panel(LAG_STORED)
    for h in (6, 10):
        m = mm[mm.local_hour == h].drop(columns="local_hour")
        m = m.rename(columns={c: f"{c}_{h:02d}" for c in m.columns if c not in ("station_id", "climate_date")})
        panel25 = panel25.merge(m, on=["station_id", "climate_date"], how="left")
    sens = {}
    for h, hs in [(6, "06"), (10, "10")]:
        asos = [f"t_anom_{hs}", f"trend3h_{hs}", f"dew_dep_{hs}", f"wspd_now_{hs}", f"sky_now_{hs}",
                f"runmax_minus_wn3_{hs}", f"t_minus_wn3_{hs}"] + (["warm_06_10"] if h == 10 else [])
        d = panel25.copy()
        d["month_sin"] = np.sin(2 * np.pi * d.climate_date.dt.day_of_year / 365.25)
        d["month_cos"] = np.cos(2 * np.pi * d.climate_date.dt.day_of_year / 365.25)
        st_dum = pd.get_dummies(d["station_id"], prefix="st", dtype=float)
        d = pd.concat([d, st_dum], axis=1)
        d[f"mkt_mean_{hs}"] = d[f"mkt_mean_{hs}"]
        dd = d[d.climate_date >= "2026-03-20"]
        wf3 = walk_forward(dd, "label_f", list(st_dum.columns) + ["month_sin", "month_cos", f"model_mean_{hs}",
                                                                  f"mkt_mean_{hs}", f"mkt_std_{hs}"], asos)
        sens[f"{h:02d}h"] = wf3[0] if wf3 else None
    out["sensitivity_25min_lag_wf_label_model_plus_market"] = sens
    out["wall_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1, default=str))
    # compact print
    print(json.dumps({"coverage": {k: v for k, v in cov.items() if k not in ("obs_inventory", "by_station")}}, default=str))
    for hs, blk in results.items():
        print("=====", hs, "n", blk["n_station_days"], "wn3 rmse", blk["wn3_error_rmse_raw"], "bias", blk["wn3_error_bias"])
        print(" corr vs wn3 err:", {k: (v.get("pearson_r"), v.get("n")) for k, v in blk["corr_asos_vs_wn3_error"].items()})
        print(" wf wn3 err:", blk["wf_wn3_error_station_season_base_vs_asos"])
        print(" wf wn3 err oct-dec:", blk.get("wf_wn3_error_oct_dec18"))
        print(" rmse levels:", blk["rmse_levels"], "n model", blk["n_with_model_mean"])
        print(" corr vs mkt err:", {k: (v.get("pearson_r"), v.get("n")) for k, v in blk["corr_asos_vs_market_error"].items()})
        print(" corr vs model err:", {k: (v.get("pearson_r"), v.get("n")) for k, v in blk["corr_asos_vs_model_error"].items()})
        print(" partial:", {k: v.get("partial_r") for k, v in blk["partial_corr_asos_vs_model_error_given_mkt"].items()})
        print(" wf label | mkt+wn3:", blk["wf_label_market_plus_wn3_base_vs_asos"])
        print(" wf label | model+mkt:", blk["wf_label_model_plus_market_base_vs_asos"])
        print(" oct-dec:", blk.get("wf_label_model_plus_market_oct_dec18"), "dec:", blk.get("wf_label_model_plus_market_dec1_18"))
        print(" by station:", blk.get("wf_label_model_plus_market_by_station"))
        print(" khou:", {k: v for k, v in blk["khou_diagnostics"].items() if k != "dec_rows"}, blk.get("khou_dec1_18"))
    print("sens25:", json.dumps(sens))
    print("wall", out["wall_s"])


if __name__ == "__main__":
    main()
