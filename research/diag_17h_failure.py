#!/usr/bin/env python3
"""Offline diagnostic: root cause of the 5-head (h5_stack) 17h blowup at |edge| >= 10c
(28 first-signal trades, -29.5c/contract, 32% wins vs 72% predicted), with 14h as a control.

Read-only on inputs (preds parquet, unified dataset frames, placetime/oos17 duckdbs opened read_only).
Writes only data/diag_17h_failure.json. No BigQuery. $0 capital.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import gate2a_dev_ablation as G  # noqa: E402
import ablation_2head_and_econ as A  # noqa: E402

OUT = REPO / "data" / "diag_17h_failure.json"
DBS = {
    "dev5": "/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146/data/placetime/dev5/sports.duckdb",
    "p13": "/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146/data/placetime/p13/sports.duckdb",
    "phllax": "/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146/data/placetime/phllax/sports.duckdb",
    "oos17": "/Users/tofuinparis/.t3/worktrees/sports/spatial-oos-17-cities-8a784f356ea3f0ee/data/spatial_oos17/sports_oos17.duckdb",
}
HEADS = ["h5_p_emos_plus", "h5_p_lgbm_residual", "h5_p_catboost_residual", "h5_p_mlx_dist_net", "h5_p_hurdle_bqn"]
TZ = {
    "KNYC": -5, "KBOS": -5, "KPHL": -5, "KDCA": -5, "KEWR": -5, "KTTN": -5, "KATL": -5, "KMIA": -5, "KSDF": -5,
    "KMDW": -6, "KMSP": -6, "KMSY": -6, "KHOU": -6, "KSAT": -6, "KDFW": -6, "KAUS": -6, "KOKC": -6,
    "KDEN": -7, "KPHX": -7, "KSEA": -8, "KSFO": -8, "KLAX": -8, "KSAN": -8, "KLAS": -8,
}


def r4(x):
    try:
        if x is None or pd.isna(x):
            return None
        return round(float(x), 4)
    except Exception:
        return None


def ll(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot(vals, dates, n=2000, seed=7):
    vals = np.asarray(vals, float); dates = np.asarray(dates)
    if len(vals) == 0:
        return {"n": 0}
    ud = np.unique(dates)
    rng = np.random.default_rng(seed)
    idx = {d: np.where(dates == d)[0] for d in ud}
    bs = []
    for _ in range(n):
        pick = rng.choice(ud, len(ud))
        bs.append(np.concatenate([vals[idx[d]] for d in pick]).mean())
    return {"mean": r4(vals.mean()), "ci95": [r4(np.percentile(bs, 2.5)), r4(np.percentile(bs, 97.5))],
            "n": int(len(vals)), "n_dates": int(len(ud))}


def summ(g):
    if len(g) == 0:
        return {"n": 0}
    return {"n": int(len(g)), "pnl_c": r4(g["pnl"].mean() * 100), "win_rate": r4(g["win"].mean()),
            "mean_p_side": r4(g["p_side"].mean()), "mean_q_side": r4(g["q_side"].mean()),
            "mean_price": r4(g["price"].mean()), "pnl_sum_usd": r4(g["pnl"].sum()),
            "mean_label_minus_rm_f": r4((g["label_f"] - g["running_max_f"]).mean()),
            "pnl_ci_date_clustered": boot(g["pnl"] * 100, g["climate_date"])}


def trades(core, pm, thr):
    T = A.taker_trades(core, pm, "book", None)
    cols = ["snapshot_id", "market_ticker", "yes_bid", "yes_ask", "spread", "quote_age_min", "volume", "y", "group",
            "p_temp"] + HEADS
    T = T.merge(core[cols], on="snapshot_id", how="left")
    sel = T[(T["abs_edge"] >= thr) & (T["model_ev"] > 0)].sort_values(["market_ticker", "as_of_ts"], kind="mergesort")
    dd = sel.drop_duplicates("market_ticker", keep="first").copy()
    dd["win"] = np.where(dd["buy_yes"], dd["y"], 1 - dd["y"])
    dd["p_side"] = np.where(dd["buy_yes"], dd["p"], 1 - dd["p"])
    dd["q_side"] = np.where(dd["buy_yes"], dd["q"], 1 - dd["q"])
    return dd


def cli_history(st, d, conns):
    for k, c in conns.items():
        rows = c.execute("select issued_at_ts, available_at_ts, is_preliminary, is_corrected, maximum_f, raw_text "
                         "from cli_reports where station_id=? and summary_date=? order by issued_at_ts", [st, d]).fetchall()
        if rows:
            return k, rows
    return None, []


def main():
    G.register_feature_sets()
    df = G.load_unified_dataset()
    df["climate_date"] = pd.to_datetime(df["climate_date"]).dt.date
    P = pd.read_parquet(REPO / "data" / "ablation_2head_preds.parquet")
    P["climate_date"] = pd.to_datetime(P["climate_date"]).dt.date
    core = P[(P["p_market"] >= 0.2) & (P["p_market"] <= 0.8)].copy()
    mcols = ["snapshot_id", "strike_type", "bracket_lo", "bracket_hi", "b_lo_edge", "b_hi_edge", "running_max_f",
             "running_max_source", "running_max_tenth_c", "temp_now_f", "obs_age_min", "min_since_tmax", "peaked",
             "dsm_max_f", "label_f", "mkt_mean", "nwp_mean_f", "nbm_tmax_f", "b_dead", "lst_hour", "obs_n"]
    meta = df.drop_duplicates("snapshot_id")[mcols]
    conns = {k: duckdb.connect(v, read_only=True) for k, v in DBS.items()}

    out = {"generated_at_et": dt.datetime.now().isoformat(timespec="seconds"), "capital_risked_usd": 0,
           "bigquery_bytes": 0}

    sets = {}
    for thr, name in [(0.10, "ge10c"), (0.05, "ge5c")]:
        sets[name] = trades(core, "h5_stack", thr).merge(meta, on="snapshot_id", how="left")
    sets["ge10c_h2"] = trades(core, "h2_stack", 0.10).merge(meta, on="snapshot_id", how="left")

    repro = {}
    for name, dd in sets.items():
        repro[name] = {"all_hours": summ(dd), "by_hour": {int(h): summ(g) for h, g in dd.groupby("local_hour")},
                       "exclude_17h": summ(dd[dd.local_hour != 17]),
                       "exclude_17h_spread_le_4c": summ(dd[(dd.local_hour != 17) & (dd.spread <= 0.04)]),
                       "only_17h_spread_le_4c": summ(dd[(dd.local_hour == 17) & (dd.spread <= 0.04)])}
    out["reproduction_first_signal_per_contract"] = repro

    # all 20-80c rows by hour
    cr = core.merge(meta, on="snapshot_id", how="left")
    rows_by_hour = {}
    for h, g in cr.groupby("local_hour"):
        e = {"n_rows": int(len(g))}
        lq = ll(g["p_market"], g["y"])
        for col in ["h5_stack", "p_temp"] + HEADS:
            e["dll_vs_market_" + col] = r4((ll(g[col], g["y"]) - lq).mean())
        for col in ["h5_stack", "p_market"] + HEADS:
            side_p = np.maximum(g[col], 1 - g[col])
            side_y = np.where(g[col] >= 0.5, g["y"], 1 - g["y"])
            m = (side_p >= 0.7).to_numpy()
            e["conf_ge70_" + col] = {"n": int(m.sum()), "mean_pred": r4(side_p[m].mean()), "realized": r4(side_y[m].mean())}
        gap = g["label_f"] - g["running_max_f"]
        e["label_minus_running_max"] = {"mean": r4(gap.mean()), "share_ge_2f": r4((gap >= 2).mean()),
                                       "share_ge_3f": r4((gap >= 3).mean()), "share_le_minus_2f": r4((gap <= -2).mean())}
        rows_by_hour[int(h)] = e
    out["all_20_80c_rows_by_hour"] = rows_by_hour

    sd = meta.merge(P.drop_duplicates("snapshot_id")[["snapshot_id", "station_id", "climate_date", "local_hour"]],
                    on="snapshot_id")
    ev = {}
    for h, g in sd.groupby("local_hour"):
        gap = g["label_f"] - g["running_max_f"]
        mon = pd.to_datetime(g["climate_date"]).dt.month
        ev[int(h)] = {"n_station_days": int(len(g)), "share_label_ge_rm_plus_2": r4((gap >= 2).mean()),
                      "share_label_ge_rm_plus_3": r4((gap >= 3).mean()),
                      "share_label_le_rm_minus_2": r4((gap <= -2).mean()),
                      "by_month_share_rise_ge_2": {int(m): r4((gap[mon == m] >= 2).mean()) for m in sorted(mon.unique())},
                      "by_month_share_rm_above_label_ge_2": {int(m): r4((gap[mon == m] <= -2).mean()) for m in sorted(mon.unique())},
                      "by_month_n": {int(m): int((mon == m).sum()) for m in sorted(mon.unique())}}
    out["station_day_label_vs_running_max_by_hour"] = ev

    def detail(dd):
        recs = []
        for _, t in dd.sort_values(["local_hour", "climate_date", "station_id"]).iterrows():
            st, d = t.station_id, t.climate_date
            k, hist = cli_history(st, d, conns)
            asof = pd.Timestamp(t.as_of_ts)
            before = [h for h in hist if pd.Timestamp(h[1]) <= asof]
            cli_before = None
            if before:
                b = before[-1]
                cli_before = {"issued_utc": str(b[0]), "max_f": b[4], "prelim": bool(b[2]), "corrected": bool(b[3])}
            after = [h for h in hist if pd.Timestamp(h[1]) > asof]
            cli_next = {"issued_utc": str(after[0][0]), "max_f": after[0][4]} if after else None
            finals = [h for h in hist if not h[2]]
            tmax_time = None
            if finals:
                txt = str(finals[-1][5]); i = txt.find("MAXIMUM")
                tmax_time = " ".join(txt[i + 7:i + 40].split()[1:3]) if i >= 0 else None
            dsm = []
            if k:
                dsm = conns[k].execute("select issued_at_ts, available_at_ts, as_of_lst_hhmm, max_f, max_time_lst_hhmm "
                                       "from dsm_reports where station_id=? and summary_date=? order by issued_at_ts",
                                       [st, d]).fetchall()
            dsm_before = [x for x in dsm if pd.Timestamp(x[1]) <= asof]
            dsm_final = [x for x in dsm if x[2] is None]
            off = TZ.get(st, -5)
            dst = pd.Timestamp(d) < pd.Timestamp("2026-11-01")
            local_clock = asof + pd.Timedelta(hours=off + (1 if dst else 0))
            rec = {"climate_date": str(d), "station_id": st, "market_ticker": t.market_ticker, "local_hour": int(t.local_hour),
                   "as_of_utc": str(asof), "local_clock_check": str(local_clock), "strike_type": t.strike_type,
                   "bracket_lo": None if pd.isna(t.bracket_lo) else int(t.bracket_lo),
                   "bracket_hi": None if pd.isna(t.bracket_hi) else int(t.bracket_hi),
                   "buy_yes": bool(t.buy_yes), "q": r4(t.q), "p": r4(t.p), "price": r4(t.price), "spread": r4(t.spread),
                   "abs_edge": r4(t.abs_edge), "win": int(t.win), "pnl_c": r4(t.pnl * 100),
                   "running_max_f": r4(t.running_max_f), "running_max_source": t.running_max_source,
                   "temp_now_f": r4(t.temp_now_f), "dsm_max_f": r4(t.dsm_max_f), "label_f": r4(t.label_f),
                   "label_minus_rm": r4(t.label_f - t.running_max_f), "mkt_mean": r4(t.mkt_mean),
                   "mkt_mean_minus_label": r4(t.mkt_mean - t.label_f), "mkt_mean_minus_rm": r4(t.mkt_mean - t.running_max_f),
                   "nwp_mean_f": r4(t.nwp_mean_f), "b_dead": r4(t.b_dead), "obs_age_min": r4(t.obs_age_min),
                   "heads_p_yes": {h: r4(t[h]) for h in HEADS}, "p_temp": r4(t.p_temp),
                   "cli_latest_available_before_asof": cli_before, "cli_next_after_asof": cli_next,
                   "cli_final_max_time_lst": tmax_time,
                   "dsm_latest_before_asof": ({"issued_utc": str(dsm_before[-1][0]), "max_f": dsm_before[-1][3],
                                              "max_time_lst": dsm_before[-1][4]} if dsm_before else None),
                   "dsm_final": [{"issued_utc": str(x[0]), "max_f": x[3], "max_time_lst": x[4]} for x in dsm_final][:2],
                   "cli_versions": [{"issued_utc": str(h[0]), "max_f": h[4], "prelim": bool(h[2]), "cor": bool(h[3])} for h in hist],
                   "db": k}
            gap = t.label_f - t.running_max_f
            if gap <= -2:
                rec["obs_class"] = "rm_above_label_ge2F"
            elif gap >= 2:
                rec["obs_class"] = "label_above_rm_ge2F"
            else:
                rec["obs_class"] = "rm_within_2F_of_label"
            edges = [e for e in [t.b_lo_edge, t.b_hi_edge] if pd.notna(e)]
            rec["label_dist_to_nearest_edge_f"] = r4(min(min(abs(t.label_f - e), abs(t.label_f + 1 - e)) for e in edges)) if edges else None
            rec["rm_dist_to_nearest_edge_f"] = r4(min(abs(t.running_max_f - e) for e in edges)) if edges else None
            recs.append(rec)
        return recs

    det10 = detail(sets["ge10c"][sets["ge10c"].local_hour.isin([14, 17])])
    det5 = detail(sets["ge5c"][sets["ge5c"].local_hour.isin([14, 17])])
    out["trades_ge10c_14h_17h_detail"] = det10
    out["trades_ge5c_14h_17h_detail"] = det5

    def hyp(recs, hour):
        R = [r for r in recs if r["local_hour"] == hour]
        if not R:
            return {"n": 0}
        X = pd.DataFrame(R)
        res = {"n": int(len(X)), "pnl_c": r4(X.pnl_c.mean()), "win_rate": r4(X.win.mean()),
               "mean_p_side": r4(np.where(X.buy_yes, X.p, 1 - X.p).mean()),
               "pnl_ci_date_clustered": boot(X.pnl_c, X.climate_date)}
        res["by_obs_class"] = {kk: {"n": int(len(g)), "pnl_c": r4(g.pnl_c.mean()), "win_rate": r4(g.win.mean()),
                                    "pnl_sum_usd": r4(g.pnl_c.sum() / 100)}
                               for kk, g in X.groupby("obs_class")}
        for w, g in [("losses", X[X.win == 0]), ("wins", X[X.win == 1])]:
            res["label_minus_rm_" + w] = {"n": int(len(g)), "mean": r4(g.label_minus_rm.mean()),
                                          "median": r4(g.label_minus_rm.median()),
                                          "values": sorted(r4(v) for v in g.label_minus_rm)}
        L = X.win == 0
        res["market_vs_feature"] = {"mean_abs_mkt_mean_minus_label": r4(X.mkt_mean_minus_label.abs().mean()),
                                    "mean_abs_rm_minus_label": r4(X.label_minus_rm.abs().mean()),
                                    "losses_mean_abs_mkt_mean_minus_label": r4(X[L].mkt_mean_minus_label.abs().mean()),
                                    "losses_mean_abs_rm_minus_label": r4(X[L].label_minus_rm.abs().mean()),
                                    "losses_market_side_mean_q": r4(np.where(X[L].buy_yes, X[L].q, 1 - X[L].q).mean())}
        cb = [None if r["cli_latest_available_before_asof"] is None else r["cli_latest_available_before_asof"]["max_f"] - r["running_max_f"] for r in R]
        X["cli_before_minus_rm"] = pd.to_numeric(pd.Series(cb), errors="coerce").to_numpy()
        cl = [None if r["cli_latest_available_before_asof"] is None else r["cli_latest_available_before_asof"]["max_f"] - r["label_f"] for r in R]
        X["cli_before_minus_label"] = pd.to_numeric(pd.Series(cl), errors="coerce").to_numpy()
        res["cli_available_before_asof"] = {"n_with_cli": int(X.cli_before_minus_rm.notna().sum()),
                                            "n_cli_differs_from_rm_by_ge2": int((X.cli_before_minus_rm.abs() >= 2).sum()),
                                            "n_cli_below_rm_by_ge2": int((X.cli_before_minus_rm <= -2).sum()),
                                            "n_cli_before_equals_label": int((X.cli_before_minus_label == 0).sum()),
                                            "losses_n_cli_below_rm_by_ge2": int(((X.cli_before_minus_rm <= -2) & L).sum())}
        hs = {}
        for h in HEADS + ["p_temp"]:
            py = X["p_temp"] if h == "p_temp" else X["heads_p_yes"].apply(lambda z: z[h])
            ps = np.where(X.buy_yes, py, 1 - py)
            hs[h] = {"mean_side_prob_all": r4(np.mean(ps)), "mean_side_prob_losses": r4(np.mean(ps[L])) if L.any() else None,
                     "side_logloss": r4(ll(ps, X.win).mean()),
                     "n_losses_head_side_ge_0p9": int((ps[L] >= 0.9).sum()),
                     "n_losses_head_opposed_trade_side_lt_0p5": int((ps[L] < 0.5).sum())}
        pm = np.where(X.buy_yes, X.q, 1 - X.q)
        hs["market_q"] = {"mean_side_prob_all": r4(np.mean(pm)), "mean_side_prob_losses": r4(np.mean(pm[L])),
                          "side_logloss": r4(ll(pm, X.win).mean())}
        stk = np.where(X.buy_yes, X.p, 1 - X.p)
        hs["h5_stack"] = {"mean_side_prob_all": r4(np.mean(stk)), "mean_side_prob_losses": r4(np.mean(stk[L])),
                          "side_logloss": r4(ll(stk, X.win).mean())}
        res["heads_on_trade_side"] = hs
        # head behaviour by obs class on losses
        hc = {}
        for kk, g in X[L].groupby("obs_class"):
            hc[kk] = {h: r4(np.mean(np.where(g.buy_yes, g.heads_p_yes.apply(lambda z: z[h]), 1 - g.heads_p_yes.apply(lambda z: z[h])))) for h in HEADS}
            hc[kk]["n"] = int(len(g))
        res["loss_mean_head_side_prob_by_obs_class"] = hc
        Lx = X[L]
        cand = Lx[(Lx.label_minus_rm.abs() <= 1.0) & (Lx.label_dist_to_nearest_edge_f <= 1.0)]
        res["rounding_hypothesis_C"] = {"n_losses": int(len(Lx)),
                                        "n_losses_abs_label_minus_rm_le_1_and_label_within_1F_of_edge": int(len(cand)),
                                        "n_losses_label_within_1F_of_edge": int((Lx.label_dist_to_nearest_edge_f <= 1.0).sum()),
                                        "n_losses_abs_label_minus_rm_le_1": int((Lx.label_minus_rm.abs() <= 1.0).sum()),
                                        "candidates": cand[["station_id", "climate_date", "market_ticker", "running_max_source",
                                                            "label_minus_rm", "label_dist_to_nearest_edge_f", "pnl_c"]].to_dict("records")}
        X["tz"] = X.station_id.map(lambda s: {-5: "ET", -6: "CT", -7: "MT/AZ", -8: "PT"}[TZ.get(s, -5)])
        X["dst"] = pd.to_datetime(X.climate_date) < pd.Timestamp("2026-11-01")
        X["month"] = pd.to_datetime(X.climate_date).dt.month
        res["by_tz"] = {kk: {"n": int(len(g)), "pnl_c": r4(g.pnl_c.mean()), "win_rate": r4(g.win.mean())} for kk, g in X.groupby("tz")}
        res["by_dst"] = {("DST" if kk else "STD"): {"n": int(len(g)), "pnl_c": r4(g.pnl_c.mean()), "win_rate": r4(g.win.mean())} for kk, g in X.groupby("dst")}
        res["by_month"] = {int(kk): {"n": int(len(g)), "pnl_c": r4(g.pnl_c.mean()), "win_rate": r4(g.win.mean())} for kk, g in X.groupby("month")}
        res["by_city"] = {kk: {"n": int(len(g)), "pnl_c": r4(g.pnl_c.mean()), "wins": int(g.win.sum())} for kk, g in X.groupby("station_id")}
        res["by_side"] = {("YES" if kk else "NO"): {"n": int(len(g)), "pnl_c": r4(g.pnl_c.mean()), "win_rate": r4(g.win.mean())} for kk, g in X.groupby("buy_yes")}
        res["by_strike"] = {kk: {"n": int(len(g)), "pnl_c": r4(g.pnl_c.mean()), "win_rate": r4(g.win.mean())} for kk, g in X.groupby("strike_type")}
        res["local_clock_check_mismatch"] = int((pd.to_datetime(X.local_clock_check).dt.hour != X.local_hour).sum())
        res["by_running_max_source"] = {kk: {"n": int(len(g)), "pnl_c": r4(g.pnl_c.mean()), "win_rate": r4(g.win.mean())} for kk, g in X.groupby("running_max_source")}
        return res

    out["hypotheses_ge10c"] = {f"{h}h": hyp(det10, h) for h in (14, 17)}
    out["hypotheses_ge5c"] = {f"{h}h": hyp(det5, h) for h in (14, 17)}

    # tradable rule: latest CLI for the climate date available at as_of. If it exists, treat CLI max as the floor/anchor.
    cli_cache = {}
    def cli_before(st, d, asof):
        key = (st, str(d))
        if key not in cli_cache:
            cli_cache[key] = cli_history(st, d, conns)[1]
        b = [h for h in cli_cache[key] if pd.Timestamp(h[1]) <= pd.Timestamp(asof) and h[4] is not None]
        return b[-1][4] if b else None

    cf = {}
    for name in ["ge10c", "ge5c", "ge10c_h2"]:
        dd = sets[name].copy()
        dd["cli_before"] = [cli_before(s, d, a) for s, d, a in zip(dd.station_id, dd.climate_date, dd.as_of_ts)]
        dd["cli_conflict"] = dd.cli_before.notna() & ((dd.cli_before - dd.running_max_f).abs() >= 2)
        mon = pd.to_datetime(dd.climate_date).dt.month
        c = {"baseline": summ(dd),
             "no_trade_17h": summ(dd[dd.local_hour != 17]),
             "no_trade_14h_17h": summ(dd[~dd.local_hour.isin([14, 17])]),
             "drop_17h_if_cli_available_conflicts_rm_ge2": summ(dd[~((dd.local_hour == 17) & dd.cli_conflict)]),
             "drop_14h_17h_if_cli_available_conflicts_rm_ge2": summ(dd[~(dd.local_hour.isin([14, 17]) & dd.cli_conflict)]),
             "no_trade_17h_in_nov_dec": summ(dd[~((dd.local_hour == 17) & mon.isin([11, 12]))]),
             "n_17h_with_cli_before": int(((dd.local_hour == 17) & dd.cli_before.notna()).sum()),
             "n_17h_cli_conflict": int(((dd.local_hour == 17) & dd.cli_conflict).sum()),
             "n_17h": int((dd.local_hour == 17).sum()),
             "17h_cli_conflict_trades": summ(dd[(dd.local_hour == 17) & dd.cli_conflict]),
             "17h_no_cli_conflict_trades": summ(dd[(dd.local_hour == 17) & ~dd.cli_conflict]),
             "17h_by_month": {int(m): summ(g) for m, g in dd[dd.local_hour == 17].groupby(mon[dd.local_hour == 17])},
             "14h_by_month": {int(m): summ(g) for m, g in dd[dd.local_hour == 14].groupby(mon[dd.local_hour == 14])},
             }
        cf[name] = c
    out["counterfactual_filters_insample"] = cf

    OUT.write_text(json.dumps(out, indent=1, default=str))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
