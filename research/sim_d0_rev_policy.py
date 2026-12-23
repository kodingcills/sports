#!/usr/bin/env python3
"""Read-only offline verification & risk-sizing audit for d0_00z_rev (h5_stack).

Reads:  data/train_wn3_d0_00z_preds.parquet, data/train_wn3_d0_00z.json, data/sim_l2_book_walk.json,
        data/wn3_lag_log/*
Writes: data/sim_d0_rev_policy.json only. No BigQuery, $0 capital, no src/ or tracked-file edits.
Locked holdout guard: climate_date <= 2026-12-18.

Trade construction reuses step2b_full_year_econ.build_book_trades (20-80c two-sided real bid/ask,
conservative 1-lot taker fee ceil(0.07*P*(1-P))) and dedupe_first_contract (1 contract per
market_ticker at its first qualifying signal). Qualifying = model_ev > 0 & abs_edge >= threshold.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import step2b_full_year_econ as E  # noqa: E402

EVAL_END = dt.date(2026, 12, 18)
FALL_START = dt.date(2026, 9, 17)
PCOL = "d0_rev_h5_stack"
OUT = REPO / "data" / "sim_d0_rev_policy.json"
N_BOOT = 2000

t0 = time.time()


def r(x, n=3):
    if x is None:
        return None
    x = float(x)
    if not np.isfinite(x):
        return None
    return round(x, n)


def stats(t: pd.DataFrame, all_dates: np.ndarray | None = None) -> dict:
    """Summary of a deduped 1-lot trade set. t must already be deduped."""
    if t.empty:
        return {"n_trades": 0}
    d = t["climate_date"].to_numpy()
    pnl_c = t["pnl"].to_numpy(dtype="float64") * 100.0
    cost = (t["price"] + t["fee"]).to_numpy(dtype="float64")
    daily = t.groupby("climate_date")["pnl"].sum()
    sd = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    dsh = float(daily.mean() / sd) if sd > 1e-12 else None
    out = {
        "n_trades": int(len(t)),
        "n_dates": int(t["climate_date"].nunique()),
        "mean_pnl_c": r(pnl_c.mean()),
        "ci95_daily": [r(v) for v in E.boot_mean(pnl_c, d, block_len=1, n_boot=N_BOOT)["ci95"]],
        "ci95_blk3": [r(v) for v in E.boot_mean(pnl_c, d, block_len=3, n_boot=N_BOOT)["ci95"]],
        "total_pnl_usd": r(t["pnl"].sum(), 2),
        "total_staked_usd": r(cost.sum(), 2),
        "roi_pct": r(100.0 * t["pnl"].sum() / cost.sum()),
        "win_rate": r(np.mean(t["pnl"] > 0), 4),
        "ann_sharpe_traded_days": r(dsh * math.sqrt(365.0), 2) if dsh is not None else None,
        "breakeven_slip_c": r(pnl_c.mean()),
        "mean_model_ev_c": r(t["model_ev"].mean() * 100.0, 2),
    }
    if all_dates is not None:
        dc = daily.reindex(all_dates, fill_value=0.0)
        sd2 = float(dc.std(ddof=1))
        out["ann_sharpe_all_days"] = r(dc.mean() / sd2 * math.sqrt(365.0), 2) if sd2 > 1e-12 else None
    return out


def sel(t, lo=None, hi=None, thr=None):
    m = t["model_ev"] > 0.0
    if lo is not None:
        m &= t["abs_edge"] >= lo - 1e-12
    if hi is not None:
        m &= t["abs_edge"] < hi - 1e-12
    if thr is not None:
        m &= t["abs_edge"] >= thr - 1e-12
    return t[m]


def main() -> None:
    M = pd.read_parquet(REPO / "data" / "train_wn3_d0_00z_preds.parquet")
    M["climate_date"] = pd.to_datetime(M["climate_date"]).dt.date
    assert M["climate_date"].max() <= EVAL_END, "holdout violation"
    M = M[M["climate_date"] <= EVAL_END].copy()
    ref = json.loads((REPO / "data" / "train_wn3_d0_00z.json").read_text())
    l2 = json.loads((REPO / "data" / "sim_l2_book_walk.json").read_text())

    T = E.build_book_trades(M, PCOL)
    slices = {"06h": [6], "10h": [10], "06h_10h": [6, 10]}
    windows = {
        "full_year": (dt.date(2026, 3, 6), EVAL_END),
        "fall_winter": (FALL_START, EVAL_END),
    }
    all_dates_w = {
        w: np.sort(M.loc[(M.climate_date >= a) & (M.climate_date <= b), "climate_date"].unique())
        for w, (a, b) in windows.items()
    }

    def base_set(w, s):
        a, b = windows[w]
        t = T[(T.climate_date >= a) & (T.climate_date <= b) & T.local_hour.isin(slices[s])]
        return t

    # ---------------- Baseline reproduction check ----------------
    repro = {}
    for w in windows:
        for s in slices:
            for thr, rn in [(0.05, "edge_ge_5c"), (0.10, "edge_ge_10c")]:
                d = E.dedupe_first_contract(sel(base_set(w, s), thr=thr))
                exp = ref["economics"]["h5_stack"][w][s][rn]["d0_00z_rev"]
                repro[f"{w}|{s}|{rn}"] = {
                    "n_trades": int(len(d)), "ref_n_trades": exp["n_trades"],
                    "mean_pnl_c": r(d.pnl.mean() * 100), "ref_mean_pnl_c": r(exp["pnl_c_d1"]["mean"]),
                    "match": bool(len(d) == exp["n_trades"] and abs(d.pnl.mean() * 100 - exp["pnl_c_d1"]["mean"]) < 1e-3),
                }
    assert all(v["match"] for v in repro.values()), "baseline reproduction failed"

    # ---------------- 1. Disjoint edge buckets ----------------
    buckets = [(0.0, 0.03), (0.03, 0.05), (0.05, 0.07), (0.07, 0.08), (0.08, 0.10), (0.10, 0.15), (0.15, 9.0)]
    cum = [0.05, 0.07, 0.08, 0.09, 0.10, 0.12]
    sec1 = {}
    for w in windows:
        sec1[w] = {}
        for s in slices:
            tb = base_set(w, s)
            ad = all_dates_w[w]
            dis = {}
            for lo, hi in buckets:
                name = f"[{int(round(lo*100))},{int(round(hi*100)) if hi < 1 else 'inf'})c"
                dis[name] = stats(E.dedupe_first_contract(sel(tb, lo=lo, hi=hi)), ad)
            # marginal contribution: bucket total $ vs cumulative >=10c
            cu = {}
            for thr in cum:
                cu[f">={int(round(thr*100))}c"] = stats(E.dedupe_first_contract(sel(tb, thr=thr)), ad)
            # incremental value: e.g. [5,8) and [8,10) vs >=10 on total $
            inc = {}
            for lo, hi, nm in [(0.05, 0.08, "5to8c"), (0.08, 0.10, "8to10c"), (0.05, 0.10, "5to10c")]:
                dd = E.dedupe_first_contract(sel(tb, lo=lo, hi=hi))
                inc[nm] = {
                    "n_trades": int(len(dd)),
                    "total_pnl_usd": r(dd.pnl.sum(), 2),
                    "mean_pnl_c": r(dd.pnl.mean() * 100) if len(dd) else None,
                    "mean_after_2c_slip_c": r(dd.pnl.mean() * 100 - 2.0) if len(dd) else None,
                    "mean_after_3c_slip_c": r(dd.pnl.mean() * 100 - 3.0) if len(dd) else None,
                }
            sec1[w][s] = {"disjoint": dis, "cumulative": cu, "incremental_bands": inc}

    # ---------------- 2. Month & city stability ----------------
    sec2 = {"monthly": {}, "city": {}}
    tt = T[T.local_hour.isin([6, 10])]
    for thr in [0.08, 0.10]:
        d = E.dedupe_first_contract(sel(tt, thr=thr)).copy()
        d["month"] = pd.to_datetime(d["climate_date"]).dt.strftime("%Y-%m")
        rows = {}
        for mth in pd.period_range("2026-03", "2026-12", freq="M").strftime("%Y-%m"):
            g = d[d.month == mth]
            if g.empty:
                rows[mth] = {"n_trades": 0}
                continue
            cost = (g.price + g.fee).sum()
            daily = g.groupby("climate_date").pnl.sum()
            rows[mth] = {
                "n_trades": int(len(g)), "n_dates": int(g.climate_date.nunique()),
                "mean_pnl_c": r(g.pnl.mean() * 100), "total_pnl_usd": r(g.pnl.sum(), 2),
                "roi_pct": r(100 * g.pnl.sum() / cost), "win_rate": r((g.pnl > 0).mean(), 4),
                "losing_days": int((daily < 0).sum()),
                "ci95_daily": [r(v) for v in E.boot_mean(g.pnl.to_numpy() * 100, g.climate_date.to_numpy(), 1, N_BOOT)["ci95"]],
            }
        pos_months = sum(1 for v in rows.values() if v.get("total_pnl_usd", 0) > 0)
        tot = float(d.pnl.sum())
        best = max(rows.items(), key=lambda kv: kv[1].get("total_pnl_usd", -1e9))
        sec2["monthly"][f"ge{int(thr*100)}c"] = {
            "by_month": rows,
            "n_months": len(rows), "n_months_positive": pos_months,
            "best_month": best[0],
            "best_month_share_of_total_pnl_pct": r(100 * best[1]["total_pnl_usd"] / tot, 1) if tot else None,
            "total_excl_best_month_usd": r(tot - best[1]["total_pnl_usd"], 2),
        }
        # city table
        sec2["city"][f"ge{int(thr*100)}c"] = {}
        for w, (a, b) in windows.items():
            dw = d[(d.climate_date >= a) & (d.climate_date <= b)]
            by = dw.groupby("station_id").agg(n=("pnl", "size"), pnl=("pnl", "sum"), mean=("pnl", "mean"),
                                              wins=("pnl", lambda x: (x > 0).mean()),
                                              cost=("price", "sum"))
            by["mean_c"] = by["mean"] * 100
            by = by.sort_values("pnl", ascending=False)
            total = float(dw.pnl.sum())
            top3 = by.head(3)
            cities = {str(k): {"n_trades": int(v.n), "total_pnl_usd": r(v.pnl, 2), "mean_pnl_c": r(v.mean_c, 2),
                               "win_rate": r(v.wins, 4)} for k, v in by.iterrows()}
            missing = sorted(set(M.station_id.unique()) - set(by.index))
            sec2["city"][f"ge{int(thr*100)}c"][w] = {
                "table": cities,
                "cities_with_no_trades": missing,
                "n_cities_active": int(len(by)),
                "n_cities_positive": int((by.pnl > 0).sum()),
                "total_pnl_usd": r(total, 2),
                "top3_cities": list(top3.index),
                "top3_pnl_usd": r(top3.pnl.sum(), 2),
                "top3_share_of_total_pct": r(100 * top3.pnl.sum() / total, 1) if total else None,
                "pnl_excl_top3_usd": r(total - top3.pnl.sum(), 2),
                "n_trades_excl_top3": int(len(dw) - top3.n.sum()),
                "mean_c_excl_top3": r(dw[~dw.station_id.isin(top3.index)].pnl.mean() * 100),
                "bottom3_cities": {str(k): r(v, 2) for k, v in by.tail(3).pnl.items()},
            }

    # ---------------- 3. Same-city correlated strikes ----------------
    sec3 = {}
    stations = sorted(M.station_id.unique())
    for thr in [0.08, 0.10]:
        d = E.dedupe_first_contract(sel(tt, thr=thr)).copy()
        sec3[f"ge{int(thr*100)}c"] = {}
        for w, (a, b) in windows.items():
            dw = d[(d.climate_date >= a) & (d.climate_date <= b)].copy()
            ad = all_dates_w[w]
            g = dw.groupby(["climate_date", "station_id"])
            cnt = g.size()
            dist = cnt.value_counts().sort_index()
            dw["rank_ev"] = g["model_ev"].rank(ascending=False, method="first")
            variants = {
                "a_all_strikes": dw,
                "b_top1_ev_per_city_day": dw[dw.rank_ev <= 1],
                "c_top2_ev_per_city_day": dw[dw.rank_ev <= 2],
            }
            # (d) hedge classification per city-day
            side = g["buy_yes"].agg(["sum", "size"])
            side["mixed"] = (side["sum"] > 0) & (side["sum"] < side["size"])
            mixed_keys = side[side.mixed].index
            key = pd.MultiIndex.from_frame(dw[["climate_date", "station_id"]])
            dw["mixed_city_day"] = key.isin(mixed_keys)
            multi = cnt[cnt >= 2]
            multi_mixed = side.loc[multi.index, "mixed"]
            variants["d_mixed_side_city_days"] = dw[dw.mixed_city_day]
            variants["d_single_side_city_days"] = dw[~dw.mixed_city_day]
            vres = {k: stats(v, ad) for k, v in variants.items()}
            # cross-city daily pnl correlation (all strikes baseline), zero-filled over window dates
            piv = dw.pivot_table(index="climate_date", columns="station_id", values="pnl", aggfunc="sum")
            piv = piv.reindex(index=ad, columns=stations, fill_value=0.0).fillna(0.0)
            corr = piv.corr()
            iu = np.triu_indices(len(stations), 1)
            pc = corr.to_numpy()[iu]
            tot_series = piv.sum(axis=1)
            vir = float(tot_series.var(ddof=1) / piv.var(ddof=1).sum())
            # same but only on traded days of the portfolio
            traded = tot_series != 0
            # average city-pair correlation of *city-day pnl per contract* conditional? keep simple
            sec3[f"ge{int(thr*100)}c"][w] = {
                "brackets_per_city_day": {
                    "n_city_days": int(len(cnt)),
                    "mean": r(cnt.mean()), "median": r(cnt.median(), 1), "max": int(cnt.max()),
                    "distribution": {str(int(k)): int(v) for k, v in dist.items()},
                    "pct_city_days_ge2": r(100 * (cnt >= 2).mean(), 1),
                    "pct_trades_in_city_days_ge2": r(100 * cnt[cnt >= 2].sum() / cnt.sum(), 1),
                },
                "variants": vres,
                "hedge_split": {
                    "n_city_days_multi_strike": int(len(multi)),
                    "n_multi_strike_city_days_mixed_yes_no": int(multi_mixed.sum()),
                    "pct_multi_strike_city_days_mixed": r(100 * multi_mixed.mean(), 1) if len(multi) else None,
                    "note": "mixed = city-day holds both buy-YES and buy-NO brackets. Mixed is NOT automatically a hedge: "
                            "buy NO on a bracket adjacent to a buy-YES bracket is usually the same temperature view.",
                },
                "cross_city": {
                    "n_days": int(len(ad)),
                    "mean_pairwise_corr": r(np.nanmean(pc), 4),
                    "median_pairwise_corr": r(np.nanmedian(pc), 4),
                    "p90_pairwise_corr": r(np.nanpercentile(pc, 90), 4),
                    "max_pairwise_corr": r(np.nanmax(pc), 4),
                    "min_pairwise_corr": r(np.nanmin(pc), 4),
                    "variance_inflation_ratio": r(vir, 3),
                    "portfolio_daily_sd_usd": r(tot_series.std(ddof=1), 3),
                    "traded_days": int(traded.sum()),
                },
            }

    # ---------------- 4. Bankroll / L2 simulation ----------------
    bw = l2["book_walk"]
    KNOTS = np.array([1, 5, 15, 30, 50, 100, 200], dtype="float64")
    GRID = np.arange(0, 201, dtype="float64")  # index = N contracts
    lut_counts: dict[str, int] = {}

    def get_curve(stn, hr, grp):
        cands = [(f"city_{stn}_{hr:02d}h", "city_hour"), (f"city_{stn}", "city")]
        if stn == "KSAN":
            cands = []
        cands += [(f"{hr:02d}h", "hour_overall"), ("overall_06_10", "overall")]
        for key, lvl in cands:
            v = bw.get(key)
            if v and v.get("n_book_sides", 0) > 0 and "sizes" in v:
                sz = v["sizes"]
                fill_k = [1.0] + [float(sz[str(int(k))]["mean_fill_frac"]) for k in KNOTS[1:]]
                slip_k = [0.0] + [float(sz[str(int(k))]["slip_c_vwap_weighted_all"]) / 100.0 for k in KNOTS[1:]]
                fill = np.interp(GRID, KNOTS, fill_k)
                slip = np.interp(GRID, KNOTS, slip_k)
                fill[0] = 1.0
                slip[0] = 0.0
                return fill, slip, lvl
        raise KeyError(stn)

    fee_fn = E.kalshi_taker_fee

    def trade_arrays(row, mult):
        fill, slip, lvl = get_curve(str(row.station_id), int(row.local_hour), str(row.group))
        filled = GRID * fill  # contracts actually filled when ordering N
        filled = np.minimum(filled, GRID)
        s = slip * mult
        vwap = np.minimum(float(row.price) + s, 0.99)
        # marginal price of the contracts added between N-1 and N (cost accounting)
        cost_cum = filled * vwap
        dcost = np.diff(cost_cum, prepend=0.0)
        dfill = np.diff(filled, prepend=0.0)
        marg = np.where(dfill > 1e-9, dcost / np.maximum(dfill, 1e-9), vwap)
        marg = np.maximum.accumulate(marg)  # enforce non-decreasing marginal price
        return filled, vwap, marg, lvl

    def simulate(trades: pd.DataFrame, bank0: float, policy: dict, mult: float, w_dates: np.ndarray,
                 city_cap=0.05, day_cap=0.25, kelly_frac=0.25, compound: bool = True) -> dict:
        bank = bank0
        eq = [bank0]
        daily_pnl = []
        daily_deploy = []
        daily_contracts = []
        peak = bank0
        maxdd = 0.0
        maxdd_pct = 0.0
        streak = 0
        longest = 0
        wk = {}
        n_orders = 0
        slip_paid_w = 0.0
        contr_tot = 0.0
        by_date = {d: g for d, g in trades.groupby("climate_date")}
        ruined = False
        for d in w_dates:
            b0 = bank if compound else bank0
            dep_day = 0.0
            dep_city: dict[str, float] = {}
            pnl_day = 0.0
            ct_day = 0.0
            g = by_date.get(d)
            if g is not None and b0 > 1.0:
                g = g.sort_values(["as_of_ts", "model_ev"], ascending=[True, False], kind="mergesort")
                for row in g.itertuples(index=False):
                    filled, vwap, marg, _ = trade_arrays(row, mult)
                    pw = float(row.p) if bool(row.buy_yes) else 1.0 - float(row.p)
                    # policy max N
                    if policy["type"] == "fixed":
                        nmax = policy["N"]
                        if policy.get("edge_min") is not None and float(row.abs_edge) < policy["edge_min"] - 1e-12:
                            nmax = 0
                    else:
                        buf = policy["buffer"]
                        nmax = 0
                        for N in range(1, 201):
                            mp = marg[N]
                            if mp + float(fee_fn(np.array([mp]))[0]) <= pw - buf:
                                nmax = N
                            else:
                                break
                        if policy.get("edge_min") is not None and float(row.abs_edge) < policy["edge_min"]:
                            nmax = 0
                    if nmax <= 0:
                        continue
                    # quarter-Kelly on per-contract cost at touch (conservative: uses 1-lot cost)
                    c1 = float(row.price) + float(row.fee)
                    f_kelly = max(0.0, (pw - c1) / max(1e-9, 1.0 - c1))
                    k_stake = kelly_frac * f_kelly * b0
                    # caps
                    city_left = city_cap * b0 - dep_city.get(row.station_id, 0.0)
                    day_left = day_cap * b0 - dep_day
                    budget = min(k_stake, city_left, day_left)
                    if budget <= 0:
                        continue
                    N = 0
                    for k in range(1, nmax + 1):
                        cst = filled[k] * (vwap[k] + float(fee_fn(np.array([vwap[k]]))[0]))
                        if cst <= budget + 1e-12:
                            N = k
                        else:
                            break
                    if N <= 0:
                        continue
                    f_ct = filled[N]
                    px = vwap[N]
                    fee = float(fee_fn(np.array([px]))[0])
                    stake = f_ct * (px + fee)
                    win = (float(row.pnl) + float(row.price) + float(row.fee))  # 1 if trade won else 0
                    pnl = f_ct * (win - px - fee)
                    pnl_day += pnl
                    dep_day += stake
                    dep_city[row.station_id] = dep_city.get(row.station_id, 0.0) + stake
                    ct_day += f_ct
                    n_orders += 1
                    slip_paid_w += f_ct * (px - float(row.price))
                    contr_tot += f_ct
            bank = bank + pnl_day
            eq.append(bank)
            daily_pnl.append(pnl_day)
            daily_deploy.append(dep_day)
            daily_contracts.append(ct_day)
            peak = max(peak, bank)
            dd = peak - bank
            if dd > maxdd:
                maxdd = dd
                maxdd_pct = 100 * dd / peak
            if pnl_day < 0:
                streak += 1
                longest = max(longest, streak)
            else:
                streak = 0
            iso = pd.Timestamp(d).isocalendar()
            wk[(iso.year, iso.week)] = wk.get((iso.year, iso.week), 0.0) + pnl_day
            if bank <= 1.0:
                ruined = True
        nd = len(w_dates)
        wkv = np.array(list(wk.values()))
        dep = np.array(daily_deploy)
        return {
            "start_bankroll_usd": bank0,
            "end_bankroll_usd": r(bank, 2),
            "profit_usd": r(bank - bank0, 2),
            "profit_usd_per_day": r((bank - bank0) / nd, 3),
            "annualized_365d_profit_usd": r((bank - bank0) / nd * 365.0, 2),
            "total_roi_pct_on_start": r(100 * (bank - bank0) / bank0, 2),
            "max_drawdown_usd": r(maxdd, 2),
            "max_drawdown_pct": r(maxdd_pct, 2),
            "longest_losing_streak_days": int(longest),
            "pct_profitable_weeks": r(100 * np.mean(wkv > 0), 1),
            "pct_negative_weeks": r(100 * np.mean(wkv < 0), 1),
            "n_weeks": int(len(wkv)),
            "avg_daily_capital_deployed_usd": r(dep.mean(), 2),
            "max_daily_capital_deployed_usd": r(dep.max(), 2),
            "avg_daily_deployed_pct_of_start": r(100 * dep.mean() / bank0, 2),
            "avg_contracts_per_day": r(np.mean(daily_contracts), 1),
            "n_orders": int(n_orders),
            "avg_walk_slip_c": r(100 * slip_paid_w / contr_tot, 3) if contr_tot > 0 else None,
            "ruined": ruined,
            "n_days": nd,
        }

    policies = {
        "fixed_ge8c_N200": {"type": "fixed", "N": 200, "edge_min": 0.08},
        "fixed_ge10c_N200": {"type": "fixed", "N": 200, "edge_min": 0.10},
        "fixed_ge8c_N50": {"type": "fixed", "N": 50, "edge_min": 0.08},
        "fixed_ge10c_N50": {"type": "fixed", "N": 50, "edge_min": 0.10},
        "tiered_buf2c": {"type": "tiered", "buffer": 0.02},
        "tiered_buf3c": {"type": "tiered", "buffer": 0.03},
        "tiered_buf4c": {"type": "tiered", "buffer": 0.04},
        "tiered_buf3c_ge8c": {"type": "tiered", "buffer": 0.03, "edge_min": 0.08},
    }
    # Dedupe within each policy's own qualifying set (matches baseline: filter first, then first-signal dedupe)
    cand_by_policy = {}
    for pn, pol in policies.items():
        q = tt[tt.model_ev > 0.0]
        if pol.get("edge_min") is not None:
            q = q[q.abs_edge >= pol["edge_min"] - 1e-12]
        cand_by_policy[pn] = E.dedupe_first_contract(q).copy()
    cand = E.dedupe_first_contract(tt[tt.model_ev > 0.0]).copy()
    # record curve lookup levels
    for row in cand.itertuples(index=False):
        _, _, _, lvl = trade_arrays(row, 1.0)
        lut_counts[lvl] = lut_counts.get(lvl, 0) + 1

    sec4 = {"curve_lookup_levels_candidates": lut_counts,
            "n_candidates_by_policy": {k: int(len(v)) for k, v in cand_by_policy.items()}, "results": {}}
    for w, (a, b) in windows.items():
        pass
        ad = all_dates_w[w]
        sec4["results"][w] = {}
        for pn, pol in policies.items():
            sec4["results"][w][pn] = {}
            for mult in [1.0, 1.5]:
                sec4["results"][w][pn][f"slip_x{mult}"] = {}
                for B in [1000, 2500, 5000, 10000]:
                    c0 = cand_by_policy[pn]
                    cw = c0[(c0.climate_date >= a) & (c0.climate_date <= b)]
                    sec4["results"][w][pn][f"slip_x{mult}"][f"B{B}"] = simulate(cw, float(B), pol, mult, ad)
        # Non-compounding: sizing always uses the starting bankroll (fixed-capital capacity view)
        sec4.setdefault("results_noncompounding", {})[w] = {}
        for pn, pol in policies.items():
            sec4["results_noncompounding"][w][pn] = {}
            for mult in [1.0, 1.5]:
                sec4["results_noncompounding"][w][pn][f"slip_x{mult}"] = {}
                for B in [1000, 2500, 5000, 10000]:
                    c0 = cand_by_policy[pn]
                    cw = c0[(c0.climate_date >= a) & (c0.climate_date <= b)]
                    sec4["results_noncompounding"][w][pn][f"slip_x{mult}"][f"B{B}"] = simulate(
                        cw, float(B), pol, mult, ad, compound=False)
        print(f"sec4 {w} done {time.time()-t0:.0f}s", flush=True)

    # 1-lot reference with L2 slip (sanity): flat 1 contract per signal, no compounding
    ref1 = {}
    for w, (a, b) in windows.items():
        ref1[w] = {}
        for thr in [0.08, 0.10]:
            d = E.dedupe_first_contract(sel(tt[(tt.climate_date >= a)], thr=thr))
            d = d[d.climate_date <= b]
            ref1[w][f"ge{int(thr*100)}c"] = {"n": int(len(d)), "pnl_usd_1lot": r(d.pnl.sum(), 2),
                                             "per_day_usd": r(d.pnl.sum() / len(all_dates_w[w]), 3)}

    # ---------------- 5. 00Z latency audit ----------------
    lag_dir = REPO / "data" / "wn3_lag_log"
    arr = [json.loads(x) for x in (lag_dir / "arrivals.jsonl").read_text().splitlines() if x.strip()]
    status = json.loads((lag_dir / "status.json").read_text())
    nonseed = [a for a in arr if not a["seed_already_present"]]
    obs = []
    for a in nonseed:
        obs.append({"init_time_utc": a["init_time_utc"], "first_seen_utc": a["first_seen_utc"],
                    "lag_minutes": a["lag_minutes"], "is_6hourly": a["is_6hourly"]})
    lags_recent = [a["lag_minutes"] for a in nonseed if a["init_time_utc"] >= "2026-12-21T15:00"]
    sec5 = {
        "logger_files": sorted(p.name for p in lag_dir.iterdir()),
        "logger_status": {k: status.get(k) for k in ["started_at_et", "updated_at_et", "polls", "new_arrivals_logged", "errors", "bytes_billed_total"]},
        "logger_stopped_note": "logger.log shows 'wn3_lag_logger stopped' at 2026-12-21 12:05 ET; launchd job com.sports.shadow.wn3lag is not loaded.",
        "n_arrivals_logged": len(arr),
        "n_seed_already_present": sum(a["seed_already_present"] for a in arr),
        "observed_nonseed_arrivals": obs,
        "observed_00z_arrivals_nonseed": [o for o in obs if o["init_time_utc"][11:13] == "00"],
        "recent_hourly_lag_minutes_15z_16z": lags_recent,
        "backfill_available_utc_assumption": "data/wn3_24stn_d0_00z.parquet sets wn3_available_utc = init + 8.5h for every row (constant, an assumption, not an observation).",
        "bigquery_metadata_query": "not run (see report)",
    }

    res = {
        "created_local": dt.datetime.now().isoformat(timespec="seconds"),
        "model": "d0_00z_rev h5_stack (d0_rev_h5_stack)",
        "eval_end_guard": str(M.climate_date.max()),
        "baseline_reproduction": repro,
        "sec1_edge_buckets": sec1,
        "sec2_stability": sec2,
        "sec3_correlated_strikes": sec3,
        "sec4_bankroll_l2": sec4,
        "sec4_1lot_reference": ref1,
        "sec5_00z_latency": sec5,
        "wall_s": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print("DONE", OUT, res["wall_s"])


if __name__ == "__main__":
    main()
