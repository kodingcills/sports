#!/usr/bin/env python3
"""Offline stress test of d-1 WN3 real-book taker economics (slippage, 17h gating, portfolio risk,
live WS depth capacity, spread caps). $0 BigQuery, read-only on src/ and daemons.
Reads data/step2b_full_year_preds.parquet and data/ws_l2_tape/2026-12-21/*; writes
data/stress_test_wn3_econ.json only."""
from __future__ import annotations
import json, math, sys, datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import step2b_full_year_econ as E  # noqa: E402
import gate2a_dev_ablation as G  # noqa: E402

FALL = dt.date(2026, 9, 17)
OUT = REPO / "data" / "stress_test_wn3_econ.json"
MODELS = {"h5_stack": ("base_h5_stack", "wn3_h5_stack"), "h2_eqlog_mkt": ("base_h2_eqlog_mkt", "wn3_h2_eqlog_mkt")}
RULES = {
    "ev_gt_0": lambda t: t["model_ev"] > 0.0,
    "edge_ge_5c": lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.05),
    "edge_ge_8c": lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.08),
    "edge_ge_10c": lambda t: (t["model_ev"] > 0.0) & (t["abs_edge"] >= 0.10),
}
HOURSETS = {"all_hours": (6, 10, 14, 17), "06h": (6,), "06h+10h": (6, 10), "06h+10h+14h": (6, 10, 14), "ex_17h": (6, 10, 14)}
SEASONS = {"full_year": lambda t: np.ones(len(t), bool), "fall_winter": lambda t: (t["climate_date"] >= FALL).to_numpy()}


def r4(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 4)


def summ(t):
    if len(t) == 0:
        return {"n_trades": 0}
    d = t["climate_date"].to_numpy()
    pnl_c = t["pnl"].to_numpy() * 100.0
    cost = (t["price"] + t["fee"]).to_numpy()
    b1 = E.boot_mean(pnl_c, d, 1)
    b3 = E.boot_mean(pnl_c, d, 3)
    return {
        "n_trades": int(len(t)), "n_dates": int(t["climate_date"].nunique()),
        "mean_pnl_c": r4(b1["mean"]), "ci95_date": [r4(x) for x in b1["ci95"]], "ci95_blk3": [r4(x) for x in b3["ci95"]],
        "total_pnl_usd": round(float(t["pnl"].sum()), 2), "total_staked_usd": round(float(cost.sum()), 2),
        "roi_pct": round(float(100 * t["pnl"].sum() / cost.sum()), 3),
        "median_spread_c": round(float(t["spread"].median() * 100), 2),
        "date_lo_gt0": bool(b1["ci95"][0] > 0), "blk3_lo_gt0": bool(b3["ci95"][0] > 0),
    }


def apply_slip(t, s, side_rule=True):
    """Adverse slippage s (dollars) on the fill price; fee recomputed at the slipped price.
    Side chosen at decision time (unslipped) — latency/fill slippage after the signal."""
    t = t.copy()
    p2 = t["price"].to_numpy() + s
    ok = p2 < 0.995
    t = t[ok].copy()
    p2 = p2[ok]
    t["price"] = p2
    t["fee"] = E.kalshi_taker_fee(p2)
    t["pnl"] = t["win"].to_numpy() - p2 - t["fee"].to_numpy()
    t["model_ev"] = t["model_ev"].to_numpy() - s  # only used if re-filtering
    return t


def breakeven(t):
    grid = np.arange(0, 0.2001, 0.0025)
    prev_s, prev_m = 0.0, t["pnl"].mean()
    if prev_m <= 0:
        return 0.0
    for s in grid[1:]:
        m = apply_slip(t, s)["pnl"].mean()
        if m <= 0:
            return round(float((prev_s + (s - prev_s) * prev_m / (prev_m - m)) * 100), 3)
        prev_s, prev_m = s, m
    return None


def select(cand, rule, hours):
    c = cand[cand["local_hour"].isin(hours)]
    c = c[RULES[rule](c)]
    return E.dedupe_first_contract(c)


def main():
    res = {"created_local": dt.datetime.now().isoformat(timespec="seconds"),
           "notes": {
               "slippage": "added to the historical fill price (yes_ask for YES, 1-yes_bid for NO) AFTER signal selection; fee recomputed at slipped price (ceil to cent of 0.07p(1-p)); trades whose slipped price >= 99.5c dropped",
               "dedupe": "1 contract per market_ticker at first qualifying signal within the hour set (same as step2b_full_year_econ)",
               "selection_uses_unslipped_book": True}}
    M = pd.read_parquet(REPO / "data" / "step2b_full_year_preds.parquet")
    M["climate_date"] = pd.to_datetime(M["climate_date"]).dt.date

    cands = {}
    for m, (bc, wc) in MODELS.items():
        for arm, col in (("base", bc), ("wn3", wc)):
            c = E.build_book_trades(M, col)
            c["win"] = np.where(c["buy_yes"], 1.0, 0.0)  # placeholder replaced below
            cands[(m, arm)] = c
    # recover win from pnl = win - price - fee
    for k, c in cands.items():
        c["win"] = np.round(c["pnl"] + c["price"] + c["fee"])

    # gated WN3: base prediction at 17h
    Mg = M.copy()
    for m, (bc, wc) in MODELS.items():
        Mg[f"gated_{m}"] = np.where(Mg["local_hour"] == 17, Mg[bc], Mg[wc])
        c = E.build_book_trades(Mg, f"gated_{m}")
        c["win"] = np.round(c["pnl"] + c["price"] + c["fee"])
        cands[(m, "wn3_gated17_base")] = c

    # ---------- reproduction check ----------
    rep = {}
    for m in MODELS:
        t = select(cands[(m, "wn3")], "edge_ge_5c", HOURSETS["all_hours"])
        rep[m] = summ(t)
    res["reproduction_check_full_year_edge_ge_5c_wn3"] = rep

    # ---------- 1. slippage ----------
    slip = {}
    for m in MODELS:
        slip[m] = {}
        for season, sfn in SEASONS.items():
            slip[m][season] = {}
            for hs in ("all_hours", "06h", "06h+10h", "ex_17h"):
                slip[m][season][hs] = {}
                for rule in RULES:
                    t = select(cands[(m, "wn3")], rule, HOURSETS[hs])
                    t = t[sfn(t)]
                    row = {"slip_0c": summ(t), "breakeven_slip_c": breakeven(t) if len(t) else None}
                    for s in (1, 2, 3):
                        row[f"slip_{s}c"] = summ(apply_slip(t, s / 100))
                    # decision-time variant: re-require model_ev>0 after slippage (skip trades whose edge no longer clears)
                    t2 = apply_slip(t, 0.02)
                    t2 = t2[t2["model_ev"] > 0]
                    row["slip_2c_refilter_ev_gt_0"] = summ(t2)
                    slip[m][season][hs][rule] = row
    res["slippage"] = slip

    # ---------- 2. 17h gating & hour mix ----------
    gate = {}
    for m, (bc, wc) in MODELS.items():
        gate[m] = {"dll": {}, "pnl": {}}
        variants = {
            "wn3_all_hours": (wc, (6, 10, 14, 17)),
            "wn3_gated17_to_base": (f"gated_{m}", (6, 10, 14, 17)),
            "wn3_no_trade_17h": (wc, (6, 10, 14)),
            "wn3_06h_only": (wc, (6,)),
            "wn3_06h+10h": (wc, (6, 10)),
            "wn3_06h+10h+14h": (wc, (6, 10, 14)),
            "base_all_hours": (bc, (6, 10, 14, 17)),
            "base_no_17h": (bc, (6, 10, 14)),
        }
        src = Mg
        for season, lo in (("full_year", dt.date(2000, 1, 1)), ("fall_winter", FALL)):
            gate[m]["dll"][season] = {}
            gate[m]["pnl"][season] = {}
            Ms = src[src["climate_date"] >= lo]
            for v, (col, hours) in variants.items():
                sub = Ms[Ms["local_hour"].isin(hours)]
                gate[m]["dll"][season][v] = E.score_pair(sub, bc, col)
                gate[m]["pnl"][season][v] = {}
                arm = "wn3_gated17_base" if v == "wn3_gated17_to_base" else ("base" if v.startswith("base") else "wn3")
                for rule in ("ev_gt_0", "edge_ge_5c", "edge_ge_10c"):
                    t = select(cands[(m, arm)], rule, hours)
                    t = t[t["climate_date"] >= lo]
                    s0 = summ(t)
                    s1 = summ(apply_slip(t, 0.01))
                    s2 = summ(apply_slip(t, 0.02))
                    gate[m]["pnl"][season][v][rule] = {"slip_0c": s0, "slip_1c": s1, "slip_2c": s2,
                                                       "breakeven_slip_c": breakeven(t) if len(t) else None}
            # by-hour breakdown
            gate[m]["pnl"][season]["by_hour_wn3"] = {}
            for h in (6, 10, 14, 17):
                gate[m]["pnl"][season]["by_hour_wn3"][f"{h:02d}h"] = {}
                for rule in ("ev_gt_0", "edge_ge_5c", "edge_ge_10c"):
                    t = select(cands[(m, "wn3")], rule, (h,))
                    t = t[t["climate_date"] >= lo]
                    gate[m]["pnl"][season]["by_hour_wn3"][f"{h:02d}h"][rule] = summ(t)
    res["gating_17h_hour_mix"] = gate

    # ---------- 3. portfolio ----------
    def daily_stats(daily, bankroll=None):
        daily = daily.astype(float)
        cum = daily.cumsum()
        peak = np.maximum.accumulate(np.concatenate([[0.0], cum.to_numpy()]))[1:]
        dd = cum.to_numpy() - peak
        mdd = float(dd.min()) if len(dd) else 0.0
        sd = float(daily.std(ddof=1))
        # streaks
        neg = (daily < 0).to_numpy()
        longest, cur = 0, 0
        for x in neg:
            cur = cur + 1 if x else 0
            longest = max(longest, cur)
        roll5 = daily.rolling(5).sum().min() if len(daily) >= 5 else None
        wk = daily.groupby(pd.to_datetime(daily.index).to_period("W")).sum()
        out = {
            "n_days": int(len(daily)), "daily_mean_usd": round(float(daily.mean()), 3), "daily_std_usd": round(sd, 3),
            "ann_sharpe_sqrt365": round(float(daily.mean() / sd * math.sqrt(365)), 3) if sd > 0 else None,
            "total_pnl_usd": round(float(daily.sum()), 2),
            "max_drawdown_usd": round(mdd, 2),
            "worst_day": str(daily.idxmin()), "worst_day_usd": round(float(daily.min()), 2),
            "worst_5day_streak_usd": round(float(roll5), 2) if roll5 is not None else None,
            "longest_losing_streak_days": int(longest),
            "pct_profitable_days": round(float((daily > 0).mean() * 100), 2),
            "pct_profitable_weeks": round(float((wk > 0).mean() * 100), 2), "n_weeks": int(len(wk)),
        }
        if bankroll:
            eq = bankroll + cum.to_numpy()
            pk = np.maximum.accumulate(np.concatenate([[bankroll], eq]))[1:]
            out["max_drawdown_pct_of_peak_equity"] = round(float(((eq - pk) / pk).min() * 100), 3)
            out["final_equity_usd"] = round(float(eq[-1]), 2)
        return out

    def kelly_sim(t, bankroll, frac, city_cap, day_cap, event_cap=None):
        """Compounding bankroll; per-trade fractional Kelly f = frac*(p_side - cost)/(1-cost);
        stake per city-day capped at city_cap*B_start_of_day, total day stake capped at day_cap*B.
        Integer contracts; settle at end of day."""
        t = t.sort_values(["climate_date", "as_of_ts", "market_ticker"], kind="mergesort")
        B = bankroll
        daily = {}
        ncon_tot, staked_tot, skipped = 0, 0.0, 0
        peak_day_stake_frac = 0.0
        for d, g in t.groupby("climate_date", sort=True):
            B0 = B
            city_used, ev_used, day_used = {}, {}, 0.0
            pnl_day = 0.0
            for r in g.itertuples():
                cost = r.price + r.fee
                pside = r.p if r.buy_yes else 1 - r.p
                f = frac * max(0.0, (pside - cost) / max(1e-9, 1 - cost))
                stake = f * B0
                stake = min(stake, city_cap * B0 - city_used.get(r.station_id, 0.0), day_cap * B0 - day_used)
                if event_cap is not None:
                    stake = min(stake, event_cap * B0 - ev_used.get(r.event_ticker, 0.0))
                n = int(math.floor(stake / cost)) if stake > 0 else 0
                if n <= 0:
                    skipped += 1
                    continue
                s = n * cost
                city_used[r.station_id] = city_used.get(r.station_id, 0.0) + s
                ev_used[r.event_ticker] = ev_used.get(r.event_ticker, 0.0) + s
                day_used += s
                pnl_day += n * (r.win - cost)
                ncon_tot += n
                staked_tot += s
            B += pnl_day
            daily[d] = pnl_day
            peak_day_stake_frac = max(peak_day_stake_frac, day_used / B0)
        ds = pd.Series(daily)
        st = daily_stats(ds, bankroll)
        st.update({"contracts_total": ncon_tot, "staked_total_usd": round(staked_tot, 2), "signals_skipped_zero_size": skipped,
                   "max_day_stake_frac_of_bankroll": round(peak_day_stake_frac, 4),
                   "roi_on_staked_pct": round(100 * float(ds.sum()) / staked_tot, 3) if staked_tot else None})
        return st, ds

    port = {}
    curves = {}
    configs = [("h5_stack", "edge_ge_5c", "06h+10h+14h"), ("h5_stack", "edge_ge_5c", "06h"),
               ("h5_stack", "ev_gt_0", "06h+10h+14h"), ("h2_eqlog_mkt", "edge_ge_5c", "06h+10h+14h"),
               ("h5_stack", "edge_ge_10c", "06h+10h+14h")]
    all_dates = pd.Index(sorted(M["climate_date"].unique()))
    for (m, rule, hs) in configs:
        for slip_c in (0, 1, 2):
            key = f"{m}|{rule}|{hs}|slip{slip_c}c"
            t = select(cands[(m, "wn3")], rule, HOURSETS[hs])
            if slip_c:
                t = apply_slip(t, slip_c / 100)
            port[key] = {}
            # 1-lot
            for season, lo in (("full_year", dt.date(2000, 1, 1)), ("fall_winter", FALL)):
                ts = t[t["climate_date"] >= lo]
                dd = ts.groupby("climate_date")["pnl"].sum()
                idx = all_dates[all_dates >= lo] if season == "full_year" else all_dates[all_dates >= lo]
                dd = dd.reindex(idx, fill_value=0.0)
                st = daily_stats(dd)
                st["trades_per_day_mean"] = round(len(ts) / len(dd), 2)
                # cross-city correlation
                piv = ts.pivot_table(index="climate_date", columns="station_id", values="pnl", aggfunc="sum").reindex(idx, fill_value=0.0)
                cc = piv.corr()
                iu = np.triu_indices(len(cc), 1)
                vals = cc.to_numpy()[iu]
                vals = vals[np.isfinite(vals)]
                st["avg_pairwise_cross_city_daily_pnl_corr"] = round(float(vals.mean()), 4)
                st["max_pairwise_cross_city_corr"] = round(float(vals.max()), 4)
                st["n_city_pairs"] = int(len(vals))
                # event concentration: trades per event
                ev_ct = ts.groupby("event_ticker").size()
                st["mean_trades_per_event_traded"] = round(float(ev_ct.mean()), 3)
                st["share_events_with_2plus_trades"] = round(float((ev_ct >= 2).mean()), 4)
                # same-day cross-city: correlation of city daily pnl restricted to cities active that day -> also report corr of sign
                port[key][f"one_lot_{season}"] = st
            for B in (5000, 10000):
                for label, frac, cc_, dc, ec in (("quarter_kelly_cap5city_20day", 0.25, 0.05, 0.20, None),
                                                 ("quarter_kelly_cap2city_10day_ev3", 0.25, 0.02, 0.10, 0.03),
                                                 ("tenth_kelly_cap5city_20day", 0.10, 0.05, 0.20, None)):
                    s, ds = kelly_sim(t, B, frac, cc_, dc, ec)
                    port[key][f"{label}_B{B}"] = s
                    if slip_c == 0 and B == 5000 and label == "quarter_kelly_cap5city_20day":
                        curves[key] = {"dates": [str(x) for x in ds.index], "equity": [round(B + v, 2) for v in ds.cumsum()]}
    res["portfolio"] = port
    res["equity_curves_quarter_kelly_B5000_slip0"] = curves

    # ---------- 4. spread caps / cohorts (in-sample diagnostic) ----------
    sc = {}
    for m in MODELS:
        sc[m] = {}
        for season, lo in (("full_year", dt.date(2000, 1, 1)), ("fall_winter", FALL)):
            sc[m][season] = {}
            for hs in ("all_hours", "06h", "06h+10h+14h"):
                sc[m][season][hs] = {}
                for rule in ("ev_gt_0", "edge_ge_5c"):
                    t0 = select(cands[(m, "wn3")], rule, HOURSETS[hs])
                    t0 = t0[t0["climate_date"] >= lo]
                    row = {}
                    for fname, fn in (("unrestricted", lambda t: np.ones(len(t), bool)),
                                      ("spread_le_4c", lambda t: (t["spread"] <= 0.0401).to_numpy()),
                                      ("spread_le_6c", lambda t: (t["spread"] <= 0.0601).to_numpy()),
                                      ("L13", lambda t: (t["group"] == "L13").to_numpy()),
                                      ("L13_spread_le_4c", lambda t: ((t["group"] == "L13") & (t["spread"] <= 0.0401)).to_numpy()),
                                      ("new6", lambda t: (t["group"] == "new6").to_numpy())):
                        t = t0[fn(t0)]
                        row[fname] = {"slip_0c": summ(t), "slip_1c": summ(apply_slip(t, 0.01)), "slip_2c": summ(apply_slip(t, 0.02))}
                    sc[m][season][hs][rule] = row
    res["spread_caps_cohorts_IN_SAMPLE_DIAGNOSTIC"] = sc

    # historical spread distribution for comparison with live
    h = M[(M["p_market"] >= 0.2) & (M["p_market"] <= 0.8) & M["two_sided"].fillna(False).astype(bool)]
    hs_ = {}
    for season, lo in (("full_year", dt.date(2000, 1, 1)), ("fall_winter", FALL)):
        for hr in (6, 10, 14, 17):
            s = h[(h["climate_date"] >= lo) & (h["local_hour"] == hr)]["spread"] * 100
            hs_[f"{season}_{hr:02d}h"] = {"n": int(len(s)), "median_spread_c": round(float(s.median()), 2),
                                          "mean_spread_c": round(float(s.mean()), 2),
                                          "p25": round(float(s.quantile(.25)), 2), "p75": round(float(s.quantile(.75)), 2)}
    res["historical_spread_20_80c"] = hs_
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
