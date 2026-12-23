#!/usr/bin/env python3
"""Follow-up: fixed-bankroll (non-compounding) and depth-capped Kelly sizing, conditional cross-city
correlation, within-event bracket dependence, quote staleness. Merges into data/stress_test_wn3_econ.json."""
from __future__ import annotations
import json, math, sys, datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import step2b_full_year_econ as E  # noqa: E402
sys.path.insert(0, str(REPO / "research"))
import importlib
ST = importlib.import_module("stress_test_wn3_econ")

FALL = dt.date(2026, 9, 17)
OUT = REPO / "data" / "stress_test_wn3_econ.json"
res = json.loads(OUT.read_text())

M = pd.read_parquet(REPO / "data" / "step2b_full_year_preds.parquet")
M["climate_date"] = pd.to_datetime(M["climate_date"]).dt.date
all_dates = pd.Index(sorted(M["climate_date"].unique()))

def stats(daily, B=None):
    daily = daily.astype(float)
    cum = daily.cumsum().to_numpy()
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    sd = float(daily.std(ddof=1))
    neg = (daily < 0).to_numpy(); longest = cur = 0
    for x in neg:
        cur = cur + 1 if x else 0; longest = max(longest, cur)
    wk = daily.groupby(pd.to_datetime(daily.index).to_period("W")).sum()
    o = {"n_days": int(len(daily)), "daily_mean_usd": round(float(daily.mean()), 3), "daily_std_usd": round(sd, 3),
         "ann_sharpe_sqrt365": round(float(daily.mean() / sd * math.sqrt(365)), 3) if sd > 0 else None,
         "total_pnl_usd": round(float(daily.sum()), 2), "max_drawdown_usd": round(float((cum - peak).min()), 2),
         "worst_day": str(daily.idxmin()), "worst_day_usd": round(float(daily.min()), 2),
         "worst_5day_streak_usd": round(float(daily.rolling(5).sum().min()), 2),
         "longest_losing_streak_days": int(longest), "pct_profitable_days": round(float((daily > 0).mean() * 100), 2),
         "pct_profitable_weeks": round(float((wk > 0).mean() * 100), 2)}
    if B:
        o["max_drawdown_pct_of_bankroll"] = round(float((cum - peak).min() / B * 100), 3)
        o["total_return_pct_of_bankroll"] = round(float(daily.sum() / B * 100), 2)
    return o

def fixed_kelly(t, B, frac, city_cap, day_cap, event_cap, depth_cap=None):
    """NON-compounding: stakes sized off fixed B. Integer contracts. depth_cap = max contracts per trade."""
    t = t.sort_values(["climate_date", "as_of_ts", "market_ticker"], kind="mergesort")
    daily, cons, staked, capped = {}, [], 0.0, 0
    for d in all_dates:
        daily[d] = 0.0
    for d, g in t.groupby("climate_date", sort=True):
        cu, eu, du, pnl = {}, {}, 0.0, 0.0
        for r in g.itertuples():
            cost = r.price + r.fee
            ps = r.p if r.buy_yes else 1 - r.p
            stake = frac * max(0.0, (ps - cost) / max(1e-9, 1 - cost)) * B
            stake = min(stake, city_cap * B - cu.get(r.station_id, 0.0), day_cap * B - du, event_cap * B - eu.get(r.event_ticker, 0.0))
            n = int(math.floor(stake / cost)) if stake > 0 else 0
            if depth_cap is not None and n > depth_cap:
                n = depth_cap; capped += 1
            if n <= 0:
                continue
            s = n * cost
            cu[r.station_id] = cu.get(r.station_id, 0.0) + s
            eu[r.event_ticker] = eu.get(r.event_ticker, 0.0) + s
            du += s
            pnl += n * (r.win - cost); cons.append(n); staked += s
        daily[d] = pnl
    ds = pd.Series(daily)
    o = stats(ds, B)
    o.update({"contracts_total": int(sum(cons)), "contracts_per_trade_median": float(np.median(cons)) if cons else 0,
              "contracts_per_trade_p90": float(np.percentile(cons, 90)) if cons else 0,
              "contracts_per_trade_max": int(max(cons)) if cons else 0,
              "trades_capped_by_depth": capped, "staked_total_usd": round(staked, 2),
              "roi_on_staked_pct": round(100 * float(ds.sum()) / staked, 3) if staked else None})
    return o, ds

out = {}
curves = {}
cfgs = [("h5_stack", "wn3_h5_stack", "edge_ge_5c", (6, 10, 14)), ("h5_stack", "wn3_h5_stack", "edge_ge_5c", (6,)),
        ("h2_eqlog_mkt", "wn3_h2_eqlog_mkt", "edge_ge_5c", (6, 10, 14))]
for m, col, rule, hours in cfgs:
    c = E.build_book_trades(M, col)
    c["win"] = np.round(c["pnl"] + c["price"] + c["fee"])
    base_t = ST.select(c, rule, hours)
    for slip_c in (0, 1, 2):
        t = base_t if slip_c == 0 else ST.apply_slip(base_t, slip_c / 100)
        key = f"{m}|{rule}|{'+'.join(f'{h:02d}h' for h in hours)}|slip{slip_c}c"
        out[key] = {}
        for B in (5000, 10000):
            for depth in (None, 15, 50):
                o, ds = fixed_kelly(t, B, 0.25, 0.05, 0.20, 0.03, depth)
                out[key][f"fixed_quarter_kelly_B{B}_depthcap_{depth}"] = o
                if slip_c == 0 and depth == 15:
                    curves[f"{key}|B{B}"] = {"final_pnl": o["total_pnl_usd"]}
        # conditional correlation: only city-days where the city traded
        piv = t.pivot_table(index="climate_date", columns="station_id", values="pnl", aggfunc="sum").reindex(all_dates)
        cc = piv.corr(min_periods=20)
        iu = np.triu_indices(len(cc), 1)
        v = cc.to_numpy()[iu]; v = v[np.isfinite(v)]
        out[key]["cross_city_corr_conditional_both_traded"] = {"avg": round(float(v.mean()), 4), "median": round(float(np.median(v)), 4),
                                                               "max": round(float(v.max()), 4), "share_pairs_gt_0p2": round(float((v > 0.2).mean()), 3), "n_pairs": int(len(v))}
        # daily portfolio concentration: share of daily pnl variance from common component; effective N
        piv0 = piv.fillna(0.0)
        port_var = float(piv0.sum(axis=1).var())
        sum_var = float(piv0.var().sum())
        out[key]["diversification"] = {"portfolio_daily_var": round(port_var, 4), "sum_city_daily_var": round(sum_var, 4),
                                       "var_ratio_port_over_sum": round(port_var / sum_var, 4) if sum_var else None,
                                       "n_cities": int(piv0.shape[1]),
                                       "effective_independent_bets_if_equal": round(sum_var / port_var * 1.0, 2) if port_var else None}
        # within-event: trades in same event, outcome correlation proxy: fraction of multi-trade events where all trades lose / all win
        ev = t.groupby("event_ticker").agg(k=("pnl", "size"), wins=("pnl", lambda s: int((s > 0).sum())), pnl=("pnl", "sum"))
        multi = ev[ev.k >= 2]
        out[key]["within_event"] = {"events_traded": int(len(ev)), "multi_trade_events": int(len(multi)),
                                    "share_multi_all_lose": round(float((multi.wins == 0).mean()), 4) if len(multi) else None,
                                    "share_multi_all_win": round(float((multi.wins == multi.k).mean()), 4) if len(multi) else None,
                                    "share_multi_mixed": round(float(((multi.wins > 0) & (multi.wins < multi.k)).mean()), 4) if len(multi) else None}
        # first-signal hour distribution
        out[key]["first_signal_hour_counts"] = {str(k): int(v) for k, v in t["local_hour"].value_counts().sort_index().items()}

# quote staleness of historical book used for fills
q = M[(M.p_market >= 0.2) & (M.p_market <= 0.8)]
stale = {}
for h in (6, 10, 14, 17):
    s = q[q.local_hour == h]["quote_age_min"]
    stale[f"{h:02d}h"] = {"median_quote_age_min": float(s.median()), "share_age_gt_5min": round(float((s > 5).mean()), 4),
                          "share_age_gt_30min": round(float((s > 30).mean()), 4), "p95": float(s.quantile(.95))}
res["portfolio_fixed_bankroll_and_dependence"] = out
res["historical_quote_age"] = stale
OUT.write_text(json.dumps(res, indent=1, default=str))
print("merged")
