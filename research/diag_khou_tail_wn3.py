#!/usr/bin/env python3
"""Offline diagnostic: (1) why KHOU (and flat KSAT/KDFW/KPHX/KMSY) trail the p_temp baseline,
(2) why |p-q| >= 10c taker trades lost on real historical quotes, (3) WeatherNext 3 same-day (d0)
init cycles / availability. Read-only on inputs; writes only data/diag_khou_tail_wn3.json.

p_temp is NOT a no-weather model: it is the Kalshi market distribution sharpened by one causal
global temperature (tau * log p, tau ~1.07-1.15 in the eval window).

BigQuery use: dry-run probes only (0 bytes) + INFORMATION_SCHEMA metadata. No data scans.
$0 capital.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import gate2a_dev_ablation as G  # noqa: E402
import ablation_2head_and_econ as A  # noqa: E402

OUT = REPO / "data" / "diag_khou_tail_wn3.json"
BQ_META_BYTES = 0


def ll(p, y):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot(vals, dates, block_len=1):
    r = G.date_bootstrap_diff(np.asarray(vals, float), None, np.asarray(dates), block_len=block_len)
    return {"mean": None if r["mean"] is None else round(float(r["mean"]), 5),
            "ci95": [None if c is None else round(float(c), 5) for c in r["ci95"]],
            "n_dates": r.get("n_dates")}


def r4(x):
    if x is None:
        return None
    x = float(x)
    return round(x, 4) if np.isfinite(x) else None


def temper(D, col, tau):
    codes, _ = pd.factorize(D["event_ticker"] + "@" + D["as_of_ts"].astype(str))
    t = D["station_id"].map(tau).to_numpy(float) if isinstance(tau, dict) else np.full(len(D), float(tau))
    z = t * np.log(np.clip(D[col].to_numpy(float), 1e-6, 1.0))
    zmax = pd.Series(z).groupby(codes).transform("max").to_numpy()
    e = np.exp(z - zmax)
    s = np.bincount(codes, weights=e)
    return e / s[codes]


def fit_tau(D, col, lo=0.6, hi=2.5):
    if len(D) == 0:
        return None
    y = D["y"].to_numpy(float)
    return float(min(((t, ll(temper(D, col, t), y).mean()) for t in np.arange(lo, hi + 1e-9, 0.025)), key=lambda x: x[1])[0])


def part_khou(df, P):
    out = {}
    from sports.contracts import schemas as S
    st = S.STATIONS.get("KXHIGHTHOU")
    try:
        sys.path.insert(0, "/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146/src")
        from sports.v11.stations import STATION_DESCRIPTORS_SPATIAL_OOS17 as D17
        desc = {k: {"lat": v["lat"], "lon": v["lon"]} for k, v in D17.items()}
    except Exception as ex:
        desc = {"error": str(ex)}
    out["station_identity"] = {
        "kalshi_series": "KXHIGHTHOU", "cli_pil": getattr(st, "cli_pil", None),
        "settlement_station": getattr(st, "station_id", None),
        "coords_used_for_nwp_and_wn3": desc.get("KHOU"),
        "reference_points": {"KHOU_hobby_approx": [29.6454, -95.2789], "KIAH_bush_approx": [29.9844, -95.3414]},
        "note": "KXHIGHTHOU settles on CLIHOU = Houston Hobby (KHOU). Descriptor 29.6375,-95.2825 is ~1 km from Hobby and ~38 km from IAH.",
    }
    ev = df[df["climate_date"] >= G.EVAL_START]
    sd = ev.drop_duplicates(["station_id", "climate_date", "local_hour"])
    feat = {}
    for s, g in sd.groupby("station_id"):
        g6 = g[g["local_hour"] == 6]
        g17 = g[g["local_hour"] == 17]
        feat[s] = {
            "n_station_anchor": int(len(g)),
            "missing_frac": {c: r4(g[c].isna().mean()) for c in
                             ["nbm_tmax_f", "nbs_tmax_f", "hrrr_day_max_f", "cons_mean_f", "gfsmos_tmax_f",
                              "lamp_max_f", "label_f", "running_max_f", "obs_age_min"]},
            "bias_06h": {c: r4((g6[c] - g6["label_f"]).mean()) for c in ["nbm_tmax_f", "nbs_tmax_f", "hrrr_day_max_f", "cons_mean_f"]},
            "rmse_06h": {c: r4(np.sqrt(((g6[c] - g6["label_f"]) ** 2).mean())) for c in ["nbm_tmax_f", "nbs_tmax_f", "hrrr_day_max_f", "cons_mean_f"]},
            "mkt_mean_bias_by_hour": {int(h): r4((x["mkt_mean"] - x["label_f"]).mean()) for h, x in g.groupby("local_hour")},
            "mkt_mean_rmse_by_hour": {int(h): r4(np.sqrt(((x["mkt_mean"] - x["label_f"]) ** 2).mean())) for h, x in g.groupby("local_hour")},
            "running_max17_gt_label_plus_0p5": int((g17["running_max_f"] > g17["label_f"] + 0.5).sum()),
            "obs_age_min_mean": r4(g["obs_age_min"].mean()),
        }
    out["features_eval_window"] = feat

    C = P[(P["p_market"] >= 0.2) & (P["p_market"] <= 0.8)].copy()
    for c in ["h5_stack", "h2_stack", "p_market", "p_temp"]:
        C["ll_" + c] = ll(C[c], C["y"])
    C["d_h5"] = C["ll_h5_stack"] - C["ll_p_temp"]
    C["d_h2"] = C["ll_h2_stack"] - C["ll_p_temp"]
    C["d_q"] = C["ll_p_market"] - C["ll_p_temp"]
    C["fav"] = C.groupby(["event_ticker", "as_of_ts"])["p_market"].transform("max") == C["p_market"]
    city = {}
    for s, g in C.groupby("station_id"):
        bd = g.groupby("climate_date")["d_h5"].sum().sort_values(ascending=False)
        tot = float(bd.sum())
        fav = g[g["fav"]]
        city[s] = {
            "n_20_80": int(len(g)),
            "dll_h5_vs_ptemp": boot(g["d_h5"], g["climate_date"]),
            "dll_h5_vs_ptemp_blk3": boot(g["d_h5"], g["climate_date"], 3),
            "dll_h2_vs_ptemp": boot(g["d_h2"], g["climate_date"]),
            "dll_raw_market_vs_ptemp": boot(g["d_q"], g["climate_date"]),
            "dll_h5_vs_raw_market": boot(g["ll_h5_stack"] - g["ll_p_market"], g["climate_date"]),
            "by_hour_h5_vs_ptemp": {int(h): r4(x["d_h5"].mean()) for h, x in g.groupby("local_hour")},
            "by_month_h5_vs_ptemp": {int(m): r4(x["d_h5"].mean()) for m, x in g.groupby(pd.to_datetime(g["climate_date"]).dt.month)},
            "top5_worst_dates_share_of_sum": r4(bd.head(5).sum() / tot) if tot > 0 else None,
            "mean_d_h5_excluding_top5_worst_dates": r4(g[~g["climate_date"].isin(bd.head(5).index)]["d_h5"].mean()),
            "favorite_rows": {"n": int(len(fav)), "hit_rate": r4(fav["y"].mean()), "mean_q": r4(fav["p_market"].mean()),
                              "mean_p_temp": r4(fav["p_temp"].mean()), "mean_h5": r4(fav["h5_stack"].mean()),
                              "d_h5": r4(fav["d_h5"].mean())},
            "reliability_by_q_bin": {
                str(b): {"n": int(len(x)), "realized": r4(x["y"].mean()), "q": r4(x["p_market"].mean()),
                         "p_temp": r4(x["p_temp"].mean()), "h5": r4(x["h5_stack"].mean()), "d_h5": r4(x["d_h5"].mean())}
                for b, x in g.groupby(pd.cut(g["p_market"], [0.2, 0.35, 0.5, 0.65, 0.8]), observed=True)},
        }
        w = P[(P["station_id"] == s) & (P["y"] == 1)]
        city[s]["b1_winner_ll"] = {c: r4(-np.log(np.clip(w[c], 1e-4, 1)).mean()) for c in ["p_market", "p_temp", "h5_stack", "h2_stack"]}
    out["per_city"] = city

    tau_glob = min(((t, float(np.mean(np.abs(temper(P, "p_market", t) - P["p_temp"].to_numpy()))))
                    for t in np.arange(1.0, 1.3, 0.005)), key=lambda x: x[1])
    out["ptemp_global_tau_recovered"] = {"tau": round(float(tau_glob[0]), 3), "mean_abs_err": float(tau_glob[1])}

    ins = {}
    for s in sorted(P["station_id"].unique()):
        D = P[P["station_id"] == s]
        mc = ((D["p_market"] >= 0.2) & (D["p_market"] <= 0.8)).to_numpy()
        row = {}
        for col in ["p_market", "h5_stack"]:
            best = min(((t, float(ll(temper(D, col, t), D["y"])[mc].mean())) for t in np.arange(0.7, 2.01, 0.025)), key=lambda x: x[1])
            row[col + "_best_tau_insample"] = round(best[0], 3)
            row[col + "_ll_best_insample"] = r4(best[1])
        ins[s] = row

    blocks = G.make_blocks(G.EVAL_START, G.EVAL_END, G.BLOCK_DAYS)
    pieces = []
    for W, We in blocks:
        cut = W - dt.timedelta(days=G.EMBARGO_DAYS)
        tr = df[(df["climate_date"] <= cut) & df["p_market"].notna()]
        te = P[(P["climate_date"] >= W) & (P["climate_date"] <= We)].copy()
        tq, th = {}, {}
        for s in te["station_id"].unique():
            tq[s] = fit_tau(tr[tr["station_id"] == s], "p_market") or 1.0
            prior = P[(P["climate_date"] <= cut) & (P["station_id"] == s)]
            th[s] = (fit_tau(prior, "h5_stack") if len(prior) else 1.0) or 1.0
        te["pt_city"] = temper(te, "p_market", tq)
        te["h5_city"] = temper(te, "h5_stack", th)
        te["tau_q_city"] = te["station_id"].map(tq)
        te["tau_h5_city"] = te["station_id"].map(th)
        pieces.append(te)
    O = pd.concat(pieces)
    Oc = O[(O["p_market"] >= 0.2) & (O["p_market"] <= 0.8)]
    for s, g in Oc.groupby("station_id"):
        y = g["y"]
        ins[s].update({
            "causal_city_tau_market_mean": r4(g["tau_q_city"].mean()),
            "causal_city_tau_h5_mean": r4(g["tau_h5_city"].mean()),
            "dll_h5_vs_city_tau_market": r4((ll(g["h5_stack"], y) - ll(g["pt_city"], y)).mean()),
            "dll_city_tau_market_vs_ptemp": r4((ll(g["pt_city"], y) - ll(g["p_temp"], y)).mean()),
            "dll_h5_city_tau_vs_ptemp": r4((ll(g["h5_city"], y) - ll(g["p_temp"], y)).mean()),
        })
    out["temperature_diagnostics"] = ins
    yall = Oc["y"]
    out["temperature_diagnostics_all24"] = {
        "dll_h5_vs_ptemp": r4((ll(Oc["h5_stack"], yall) - ll(Oc["p_temp"], yall)).mean()),
        "dll_h5_city_tau_vs_ptemp": r4((ll(Oc["h5_city"], yall) - ll(Oc["p_temp"], yall)).mean()),
        "dll_city_tau_market_vs_ptemp": r4((ll(Oc["pt_city"], yall) - ll(Oc["p_temp"], yall)).mean()),
    }

    W = pd.read_parquet(REPO / "data" / "wn3_24stn_d1.parquet")
    W["climate_date"] = pd.to_datetime(W["climate_date"]).dt.date
    s6 = df[df["local_hour"] == 6].drop_duplicates(["station_id", "climate_date"]).merge(W, on=["station_id", "climate_date"], how="inner")
    wn = {}
    for s, g in s6.groupby("station_id"):
        g = g.dropna(subset=["wn3_tmax_mean_f", "nbm_tmax_f", "label_f"])
        ew = g["wn3_tmax_mean_f"] - g["label_f"]
        en = g["nbm_tmax_f"] - g["label_f"]
        X = np.c_[g["wn3_tmax_mean_f"], g["nbm_tmax_f"], np.ones(len(g))].astype(float)
        b = np.linalg.lstsq(X, g["label_f"].to_numpy(float), rcond=None)[0]
        wn[s] = {"n": int(len(g)), "wn3_bias_f": r4(ew.mean()), "wn3_rmse_f": r4(np.sqrt((ew ** 2).mean())),
                 "wn3_rmse_debiased_f": r4(np.sqrt(((ew - ew.mean()) ** 2).mean())),
                 "nbm_bias_f": r4(en.mean()), "nbm_rmse_f": r4(np.sqrt((en ** 2).mean())),
                 "corr_wn3_minus_nbm_vs_label_minus_nbm": r4(np.corrcoef(g["wn3_tmax_mean_f"] - g["nbm_tmax_f"], -en)[0, 1]),
                 "ols_weight_wn3": r4(b[0]), "ols_weight_nbm": r4(b[1]),
                 "wn3_grid_dist_km": r4(g["wn3_grid_dist_km"].mean()),
                 "p10_p90_coverage": r4(((g["label_f"] >= g["wn3_tmax_p10_f"]) & (g["label_f"] <= g["wn3_tmax_p90_f"])).mean())}
    out["wn3_standalone_by_station_06h"] = {"window": [str(s6["climate_date"].min()), str(s6["climate_date"].max())], "by_station": wn}
    return out


def trade_frame(core, pm):
    T = A.taker_trades(core, pm, "book", None)
    T = T.merge(core[["snapshot_id", "market_ticker", "yes_bid", "yes_ask", "spread", "quote_age_min", "volume", "y", "group"]],
                on="snapshot_id", how="left")
    sel = T[(T["abs_edge"] >= 0.10) & (T["model_ev"] > 0)].sort_values(["market_ticker", "as_of_ts"], kind="mergesort")
    dd = sel.drop_duplicates("market_ticker", keep="first").copy()
    dd["win"] = np.where(dd["buy_yes"], dd["y"], 1 - dd["y"])
    dd["p_side"] = np.where(dd["buy_yes"], dd["p"], 1 - dd["p"])
    dd["q_side"] = np.where(dd["buy_yes"], dd["q"], 1 - dd["q"])
    return sel, dd


def summarize(g):
    if len(g) == 0:
        return {"n": 0}
    return {"n": int(len(g)), "pnl_c": r4(g["pnl"].mean() * 100), "win_rate": r4(g["win"].mean()),
            "mean_p_side": r4(g["p_side"].mean()), "mean_price": r4(g["price"].mean()),
            "mean_spread_c": r4(g["spread"].mean() * 100), "pnl_sum_c": r4(g["pnl"].sum() * 100)}


def part_tail(df, P):
    core = P[(P["p_market"] >= 0.2) & (P["p_market"] <= 0.8)].copy()
    meta = df.drop_duplicates("snapshot_id")[["snapshot_id", "strike_type", "bracket_lo", "bracket_hi", "running_max_f", "label_f", "b_dead"]]
    out = {}
    for pm in ["h2_stack", "h5_stack"]:
        sel, dd = trade_frame(core, pm)
        dd = dd.merge(meta, on="snapshot_id", how="left")
        bd = dd.groupby("climate_date")["pnl"].sum().sort_values()
        res = {
            "n_rows": int(len(sel)), "n_contracts_first_signal": int(len(dd)),
            "pnl_c_per_contract": boot(dd["pnl"] * 100, dd["climate_date"]),
            "overall": summarize(dd),
            "yes_fraction": r4(dd["buy_yes"].mean()),
            "by_side": {("YES" if k else "NO"): summarize(g) for k, g in dd.groupby("buy_yes")},
            "by_hour": {int(k): summarize(g) for k, g in dd.groupby("local_hour")},
            "by_group": {k: summarize(g) for k, g in dd.groupby("group")},
            "by_city": {k: summarize(g) for k, g in dd.groupby("station_id")},
            "by_spread_c": {str(k): summarize(g) for k, g in dd.groupby(pd.cut(dd["spread"] * 100, [-1, 2, 4, 7, 12, 100]), observed=True)},
            "by_price_paid": {str(k): summarize(g) for k, g in dd.groupby(pd.cut(dd["price"], [0, .2, .35, .5, .65, .8, 1]), observed=True)},
            "by_abs_edge_c": {str(k): summarize(g) for k, g in dd.groupby(pd.cut(dd["abs_edge"] * 100, [10, 12, 15, 20, 100]), observed=True)},
            "by_month": {int(k): summarize(g) for k, g in dd.groupby(pd.to_datetime(dd["climate_date"]).dt.month)},
            "by_hour_x_strike": {str(h) + "|" + str(st_): summarize(g) for (h, st_), g in dd.groupby(["local_hour", "strike_type"])},
            "quote_age_gt0": summarize(dd[dd["quote_age_min"] > 0]),
            "worst_dates_pnl_sum_c": {str(k): r4(v * 100) for k, v in bd.head(5).items()},
            "n_dates": int(dd["climate_date"].nunique()),
        }
        res["side_calibration"] = {"mean_model_p_side": r4(dd["p_side"].mean()), "mean_market_q_side": r4(dd["q_side"].mean()),
                                   "realized_win_rate": r4(dd["win"].mean()),
                                   "mean_half_spread_paid_c": r4(dd["half_spread_paid"].mean() * 100),
                                   "mean_fee_c": r4(dd["fee"].mean() * 100),
                                   "mean_gross_vs_mid_c": r4(dd["gross_mid"].mean() * 100)}
        f = {}
        f["exclude_14h_17h"] = summarize(dd[~dd["local_hour"].isin([14, 17])])
        f["exclude_17h"] = summarize(dd[dd["local_hour"] != 17])
        f["spread_le_4c"] = summarize(dd[dd["spread"] <= 0.04])
        f["exclude_KSDF"] = summarize(dd[dd["station_id"] != "KSDF"])
        f["exclude_KSDF_KHOU"] = summarize(dd[~dd["station_id"].isin(["KSDF", "KHOU"])])
        f["exclude_worst_3_dates"] = summarize(dd[~dd["climate_date"].isin(bd.head(3).index)])
        f["abs_edge_10_to_15c"] = summarize(dd[dd["abs_edge"] < 0.15])
        f["price_paid_ge_35c"] = summarize(dd[dd["price"] >= 0.35])
        for k in (0.5, 0.75):
            ps = dd["q"] + k * (dd["p"] - dd["q"])
            p_side = np.where(dd["buy_yes"], ps, 1 - ps)
            f["shrink_k" + str(k) + "_mean_p_side"] = r4(np.mean(p_side))
        res["in_sample_filters_diagnostic_only"] = f
        if pm == "h5_stack":
            res["h5_17h_trades"] = dd[dd["local_hour"] == 17][
                ["climate_date", "station_id", "market_ticker", "strike_type", "buy_yes", "q", "p", "price", "spread",
                 "running_max_f", "label_f", "win", "pnl"]].astype(str).to_dict("records")
        out[pm] = res
    ctx = {}
    for pm in ["h2_stack", "h5_stack"]:
        T = A.taker_trades(core, pm, "book", None).merge(core[["snapshot_id", "market_ticker"]], on="snapshot_id")
        for lo, hi in ((0.03, 0.05), (0.05, 0.07), (0.07, 0.10), (0.10, 1.0)):
            s = T[(T["abs_edge"] >= lo) & (T["abs_edge"] < hi) & (T["model_ev"] > 0)].sort_values(["market_ticker", "as_of_ts"])
            s = s.drop_duplicates("market_ticker", keep="first")
            key = pm + "|" + str(int(lo * 100)) + "-" + (str(int(hi * 100)) if hi < 1 else "inf") + "c"
            ctx[key] = {"n": int(len(s)), "pnl_c": boot(s["pnl"] * 100, s["climate_date"])}
    out["edge_band_context_first_signal_per_contract"] = ctx
    return out


def part_wn3_bq():
    global BQ_META_BYTES
    from google.cloud import bigquery
    c = bigquery.Client.from_service_account_json(os.path.expanduser("~/.gcp/weathernext_readonly.json"), project="weather-518407")
    T = "weather-518407.weathernext_3.weathernext_3_0_0_0p05deg"
    res = {"dry_run_presence_est_bytes": {}}
    now = dt.datetime.now(dt.timezone.utc)
    res["probe_time_utc"] = now.isoformat(timespec="seconds")
    for d in ["2025-08-25", "2026-03-10", "2026-08-25", "2026-12-19", "2026-12-21"]:
        row = {}
        for h in range(24):
            sql = "SELECT 1 FROM " + chr(96) + T + chr(96) + " WHERE init_time = TIMESTAMP('" + d + " " + str(h).zfill(2) + ":00:00+00:00')"
            j = c.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
            row[str(h).zfill(2) + "Z"] = int(j.total_bytes_processed or 0)
        res["dry_run_presence_est_bytes"][d] = row
    try:
        j = c.query("SELECT table_name, table_type FROM " + chr(96) + "weather-518407.weathernext_3.INFORMATION_SCHEMA.TABLES" + chr(96),
                    job_config=bigquery.QueryJobConfig(maximum_bytes_billed=1024 ** 3, use_query_cache=False))
        res["tables"] = [dict(r) for r in j.result()]
        BQ_META_BYTES += int(j.total_bytes_billed or 0)
    except Exception as ex:
        res["tables_error"] = str(ex)[:300]
    try:
        st = json.loads((REPO / "data" / "wn3_lag_log" / "state.json").read_text())
        res["lag_logger_state"] = st.get("seen", {})
    except Exception as ex:
        res["lag_logger_error"] = str(ex)
    row = res["dry_run_presence_est_bytes"]["2026-12-21"]
    present_today = [h for h, b in row.items() if b > 0]
    res["latest_present_init_2026_12_21"] = present_today[-1] if present_today else None
    res["published_schedule"] = {
        "source": "https://developers.google.com/weathernext/guides/dissemination",
        "inits": "every hour in 2026 (24/day); 6-hourly 00/06/12/18Z have 360h horizon, interim hourly inits 48h horizon",
        "bq_target_latency": "6-hourly inits ~8h10m (00Z->08:10Z, 06Z->14:10Z, 12Z->20:10Z, 18Z->02:10Z next day); interim hourly init + 7h25m (+/-15 min typical)",
    }
    return res


def main():
    G.register_feature_sets()
    df = G.load_unified_dataset()
    df["climate_date"] = pd.to_datetime(df["climate_date"]).dt.date
    P = pd.read_parquet(REPO / "data" / "ablation_2head_preds.parquet")
    P["climate_date"] = pd.to_datetime(P["climate_date"]).dt.date
    result = {"generated_at_et": dt.datetime.now().isoformat(timespec="seconds"), "capital_risked_usd": 0,
              "khou": part_khou(df, P), "tail_ge_10c": part_tail(df, P)}
    try:
        result["wn3_d0"] = part_wn3_bq()
    except Exception as ex:
        result["wn3_d0"] = {"error": type(ex).__name__ + ": " + str(ex)[:400]}
    result["bigquery_metadata_bytes_billed"] = BQ_META_BYTES
    result["wn3_license"] = {
        "terms_page": "https://developers.google.com/weathernext/guides/disclaimers",
        "realtime_terms_pdf": "https://storage.googleapis.com/weathernext-public/terms-of-use.pdf",
        "realtime_terms_last_modified": "3 September 2026",
        "historical": "Data relating to a time 1 hour ago or more: CC BY 4.0 (commercial use permitted with attribution).",
        "realtime": "Data relating to <1 hour ago and the future: GDM Real-Time Weather Forecasting Experimental Data Terms of Use; Section 2 permits use solely for (a) any internal purpose; (b) Value Added Services. No non-commercial / CC-BY-NC clause found.",
        "caveat": "Real-time license is revocable. Proprietary internal trading is an internal purpose, but confirm with weathernext@google.com before live use.",
    }
    OUT.write_text(json.dumps(result, indent=1, default=str))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
