"""Milestone-3 Bar 2: flat 1-contract taker P&L and depth-capped multinomial Kelly, with daily series.

Exact money (integer units of $1/20,000, ``arena_score.U``) and the strict whole-cent taker fee
(``fees.taker_fee``) on every fill. Fills: YES at the snapshot's ask, NO at ``1 - bid`` (latest candle
<= as_of: 60-min for fixed-clock snapshots, 1-min or 60-min for event-driven ones); quotes older than
``max_quote_age_min`` are never traded; held to settlement.

* ``flat``: the Milestone-1/2 rule, one contract per signal, YES if ``p - ask >= theta`` else NO if
  ``bid - p >= theta``.
* ``kelly``: ``kelly.solve_event`` per event snapshot on Baker-McHale-shrunk probabilities, fresh
  quotes only, at most ``depth_cap`` contracts per bracket and side, then the cross-city synoptic cap
  per (climate date, decision anchor). Historical candles carry no depth: the cap is what keeps these
  fills plausible, and the report says so.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sports.contracts import fees
from sports.models.common import event_codes

from . import arena_score
from .arena_score import U, _FeeTable, _choose, trade_table
from .kelly import FEE_RATE, KellyConfig, shrink_baker_mchale, solve_event, worst_case_loss


def _trades_frame(t: pd.DataFrame, idx: np.ndarray, side: np.ndarray, fill_u: np.ndarray, C: np.ndarray,
                  fee: _FeeTable) -> pd.DataFrame:
    y = t["y"].to_numpy()[idx]
    win = np.where(side == 1, y == 1, y == 0)
    fee_u = np.array([fee(int(x), int(c)) for x, c in zip(fill_u, C)], dtype=np.int64)
    cost_u = C.astype(np.int64) * fill_u.astype(np.int64)
    pay_u = np.where(win, C.astype(np.int64) * U, 0)
    return pd.DataFrame({"snapshot_id": t["snapshot_id"].to_numpy()[idx], "climate_date": t["climate_date"].to_numpy()[idx],
                         "local_hour": t["local_hour"].to_numpy()[idx], "station_id": t["station_id"].to_numpy()[idx],
                         "side": side, "contracts": C, "fill_u": fill_u, "cost_u": cost_u, "fee_u": fee_u,
                         "net_u": pay_u - cost_u - fee_u, "win": win})


def flat_trades(t: pd.DataFrame, p: np.ndarray, theta: float, fee: _FeeTable) -> pd.DataFrame:
    side, fill = _choose(t, p, theta)
    idx = np.flatnonzero(side != 0)
    return _trades_frame(t, idx, side[idx], fill[idx], np.ones(len(idx), dtype=int), fee)


def kelly_trades(f: pd.DataFrame, t: pd.DataFrame, pcol: str, spread_cols: list[str], cfg: KellyConfig,
                 fee: _FeeTable) -> tuple[pd.DataFrame, dict]:
    """Depth-capped multinomial Kelly. ``f`` and ``t`` are row-aligned (same order)."""
    codes = event_codes(f)
    p_all = f[pcol].to_numpy(dtype="float64")
    var_all = f[spread_cols].to_numpy(dtype="float64").var(axis=1, ddof=0) if spread_cols else np.zeros(len(f))
    bid_all, ask_all = t["bid_u"].to_numpy() / U, t["ask_u"].to_numpy() / U
    fresh = t["fresh"].to_numpy()
    yes_ok_all = fresh & (t["ask_u"].to_numpy() > 0) & (t["ask_u"].to_numpy() < U)
    no_ok_all = fresh & (t["bid_u"].to_numpy() > 0) & (t["bid_u"].to_numpy() < U)
    mid_all = f["p_market"].to_numpy(dtype="float64")
    group = (f["climate_date"].astype(str) + "|" + f["local_hour"].astype(str)).to_numpy()
    order = np.argsort(codes, kind="mergesort")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    ev_rows = np.split(order, bounds)
    sizes_y = np.zeros(len(f))
    sizes_n = np.zeros(len(f))
    wc_loss: dict[int, float] = {}
    shrink = []
    for k, rows in enumerate(ev_rows):
        p = p_all[rows]
        if np.isnan(p).any():
            continue
        ps, s = shrink_baker_mchale(p, mid_all[rows], var_all[rows])
        shrink.append(s)
        y, n, _ = solve_event(ps, ask_all[rows], bid_all[rows], yes_ok_all[rows], no_ok_all[rows], cfg.bankroll,
                              cfg.depth_cap)
        y, n = np.floor(y + 1e-9), np.floor(n + 1e-9)
        sizes_y[rows], sizes_n[rows] = y, n
        cy = ask_all[rows] + FEE_RATE * ask_all[rows] * (1 - ask_all[rows])
        cn = (1 - bid_all[rows]) + FEE_RATE * bid_all[rows] * (1 - bid_all[rows])
        wc_loss[k] = max(worst_case_loss(y, n, cy, cn), 0.0)
    # cross-city synoptic cap per (date, anchor)
    ev_group = {k: group[rows[0]] for k, rows in enumerate(ev_rows)}
    tot: dict[str, float] = {}
    for k, l in wc_loss.items():
        tot[ev_group[k]] = tot.get(ev_group[k], 0.0) + l
    capped = 0
    for k, rows in enumerate(ev_rows):
        g = ev_group[k]
        if tot.get(g, 0.0) > cfg.synoptic_cap:
            sc = cfg.synoptic_cap / tot[g]
            sizes_y[rows] = np.floor(sizes_y[rows] * sc + 1e-9)
            sizes_n[rows] = np.floor(sizes_n[rows] * sc + 1e-9)
            capped += 1
    iy = np.flatnonzero(sizes_y >= cfg.min_size)
    ino = np.flatnonzero(sizes_n >= cfg.min_size)
    idx = np.concatenate([iy, ino])
    side = np.concatenate([np.ones(len(iy), dtype=int), -np.ones(len(ino), dtype=int)])
    fill = np.concatenate([t["ask_u"].to_numpy()[iy], U - t["bid_u"].to_numpy()[ino]])
    C = np.concatenate([sizes_y[iy], sizes_n[ino]]).astype(int)
    tr = _trades_frame(t, idx, side, fill, C, fee)
    diag = {"events_sized": len(shrink), "median_shrink": float(np.median(shrink)) if shrink else None,
            "events_synoptic_capped": capped, "groups_over_cap": int(sum(1 for v in tot.values() if v > cfg.synoptic_cap))}
    return tr, diag


def daily_series(tr: pd.DataFrame, dates: np.ndarray) -> np.ndarray:
    by = tr.groupby("climate_date")["net_u"].sum() if not tr.empty else pd.Series(dtype="int64")
    return np.array([by.get(d, 0) for d in dates], dtype="float64") / U


def summarize(tr: pd.DataFrame, dates: np.ndarray, B: int, seed: int) -> dict:
    s = arena_score._summ(tr, dates, B, seed)
    s["daily_net"] = daily_series(tr, dates).round(4).tolist()
    return s


def bar2_m3(f: pd.DataFrame, models: dict[str, str], thetas: dict[str, list[float]], spread_cols: list[str],
            kcfg: KellyConfig, *, B: int, seed: int, kelly_models: list[str] | None = None) -> dict:
    t = trade_table(f)
    dates = np.array(sorted(t["climate_date"].unique()))
    fee = _FeeTable(fees.CENT)
    out: dict = {"dates": [str(dates[0]), str(dates[-1])] if len(dates) else None, "n_dates": int(len(dates)),
                 "kelly_config": kcfg.to_dict(), "models": {}}
    for name, col in models.items():
        p = f[col].to_numpy(dtype="float64")
        r = {"flat": {f"{th:.2f}": summarize(flat_trades(t, p, th, fee), dates, B, seed) for th in thetas[name]}}
        if kelly_models is None or name in kelly_models:
            ktr, kd = kelly_trades(f, t, col, spread_cols, kcfg, fee)
            r["kelly"] = {**summarize(ktr, dates, B, seed), "diag": kd}
        out["models"][name] = r
    return out
