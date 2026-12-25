#!/usr/bin/env python3
"""Pregame sportsbook-consensus lag falsification: Kalshi KXNFLGAME vs nflverse moneylines.

Reads cached public data under data/sportsbook_lag/ (never committed). No network calls.
Strictly pregame: Kalshi quote at horizon h is the close of the last 1-minute candle whose
end_period_ts <= kickoff - h, with kickoff = nflverse scheduled gameday + gametime (US/Eastern).

Usage: python research/sportsbook_lag_falsification.py
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "sportsbook_lag"
U = dt.timezone.utc
NFL_MAP = {"JAC": "JAX", "LAR": "LA"}
MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
HORIZONS = {"T-24h": 24 * 60, "T-2h": 120, "T-30m": 30, "T-5m": 5}
THRESHOLDS = [0.02, 0.03, 0.04, 0.05]
TAKER_RATE = 0.07
MAKER_RATE = 0.0175
HALF_SPREAD = 0.005
BOOT = 5000
SEED = 20261225


def event_date(e: str) -> dt.date:
    s = e.split("-")[1]
    return dt.date(2000 + int(s[:2]), MON[s[2:5]], int(s[5:7]))


def american_to_prob(o: float) -> float:
    return 100.0 / (o + 100.0) if o > 0 else -o / (-o + 100.0)


def devig_mult(pa: float, pb: float) -> tuple[float, float]:
    s = pa + pb
    return pa / s, pb / s


def devig_power(pa: float, pb: float) -> tuple[float, float]:
    lo, hi = 0.5, 3.0
    for _ in range(100):
        k = (lo + hi) / 2
        if pa ** k + pb ** k > 1:
            lo = k
        else:
            hi = k
    return pa ** k, pb ** k


def fee(p: float, rate: float) -> float:
    return rate * p * (1 - p)


def quote_at(cs: list[dict], t: float):
    """Close of last candle with end_period_ts <= t. Returns (bid, ask, end_ts) or None."""
    best = None
    for c in cs:
        e = c["end_period_ts"]
        if e <= t and (best is None or e > best["end_period_ts"]):
            best = c
    if best is None:
        return None
    b = best["yes_bid"].get("close_dollars")
    a = best["yes_ask"].get("close_dollars")
    if b is None or a is None:
        return None
    b, a = float(b), float(a)
    if not (0 < b <= a < 1):
        return None
    return b, a, best["end_period_ts"]


def build() -> tuple[pd.DataFrame, dict]:
    live = json.loads((D / "settled_KXNFLGAME_live_p0.json").read_text())["markets"]
    with gzip.open(D / "candles_KXNFLGAME.json.gz", "rt") as f:
        candles = json.load(f)
    g = pd.read_csv(D / "games.csv")
    g = g[(g.season == 2026) & g.home_score.notna()].copy()
    games = {}
    for _, r in g.iterrows():
        k = dt.datetime.fromisoformat(f"{r.gameday} {r.gametime}").replace(tzinfo=ZoneInfo("America/New_York")).astimezone(U)
        games[(r.gameday, r.away_team, r.home_team)] = (k, r)
    ev: dict[str, list[dict]] = {}
    for m in live:
        ev.setdefault(m["event_ticker"], []).append(m)
    rows = []
    audit = {"kalshi_live_events": len(ev), "matched": 0, "unmatched": [], "no_moneyline": [], "ties": []}
    codes = {m["ticker"].split("-")[2] for m in live}
    for e, ms in sorted(ev.items()):
        d = str(event_date(e))
        s = e.split("-")[1][7:]
        found = None
        for i in range(2, len(s) - 1):
            a, h = s[:i], s[i:]
            if a in codes and h in codes and (d, NFL_MAP.get(a, a), NFL_MAP.get(h, h)) in games:
                found = (a, h, games[(d, NFL_MAP.get(a, a), NFL_MAP.get(h, h))])
                break
        if not found:
            audit["unmatched"].append(e)
            continue
        a, h, (k, r) = found
        if pd.isna(r.away_moneyline) or pd.isna(r.home_moneyline):
            audit["no_moneyline"].append(e)
            continue
        audit["matched"] += 1
        pa, ph = american_to_prob(r.away_moneyline), american_to_prob(r.home_moneyline)
        ma, mh = devig_mult(pa, ph)
        wa, wh = devig_power(pa, ph)
        res = {m["ticker"].split("-")[2]: m["result"] for m in ms}
        tie = any(v == "scalar" for v in res.values())
        if tie:
            audit["ties"].append(e)
        kt = k.timestamp()
        close_ts = dt.datetime.fromisoformat(ms[0]["close_time"].replace("Z", "+00:00")).timestamp()
        for side, code, pm, pw, ml in (("away", a, ma, wa, r.away_moneyline), ("home", h, mh, wh, r.home_moneyline)):
            y = 0.5 if tie else (1.0 if res[code] == "yes" else 0.0)
            row = {"event": e, "date": d, "side": side, "team": code, "kickoff_utc": k.isoformat(),
                   "close_minus_kick_h": (close_ts - kt) / 3600, "p_book": pm, "p_book_power": pw,
                   "moneyline": ml, "vig": pa + ph - 1, "y": y, "tie": tie,
                   "spread_line": r.spread_line, "total_line": r.total_line}
            cs = candles.get(f"{e}-{code}") or []
            for hn, mins in HORIZONS.items():
                q = quote_at(cs, kt - mins * 60)
                if q is None:
                    row[f"bid_{hn}"] = row[f"ask_{hn}"] = row[f"mid_{hn}"] = np.nan
                    row[f"age_{hn}"] = np.nan
                else:
                    b, aa, ets = q
                    row[f"bid_{hn}"], row[f"ask_{hn}"], row[f"mid_{hn}"] = b, aa, (b + aa) / 2
                    row[f"age_{hn}"] = (kt - mins * 60 - ets) / 60
                    assert ets <= kt - mins * 60 < kt
            rows.append(row)
    return pd.DataFrame(rows), audit


def boot_ci(vals_by_game: list[np.ndarray], stat, rng) -> tuple[float, float]:
    n = len(vals_by_game)
    out = []
    for _ in range(BOOT):
        idx = rng.integers(0, n, n)
        out.append(stat(np.concatenate([vals_by_game[i] for i in idx])))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def calibration(df: pd.DataFrame, hn: str, book_col: str, rng) -> dict:
    x = df.dropna(subset=[f"mid_{hn}"])
    games = [gg for _, gg in x.groupby("event")]
    def diffs(metric):
        arrs = []
        for gg in games:
            y = gg.y.values
            if metric == "ll":
                arrs.append(ll(gg[book_col].values, y) - ll(gg[f"mid_{hn}"].values, y))
            else:
                arrs.append((gg[book_col].values - y) ** 2 - (gg[f"mid_{hn}"].values - y) ** 2)
        return arrs
    res = {"n_games": len(games), "n_contracts": len(x)}
    for metric in ("ll", "brier"):
        arrs = diffs(metric)
        point = float(np.concatenate(arrs).mean())
        lo, hi = boot_ci(arrs, np.mean, rng)
        res[metric] = {"book": float((ll(x[book_col].values, x.y.values) if metric == "ll" else (x[book_col].values - x.y.values) ** 2).mean()),
                       "kalshi": float((ll(x[f"mid_{hn}"].values, x.y.values) if metric == "ll" else (x[f"mid_{hn}"].values - x.y.values) ** 2).mean()),
                       "book_minus_kalshi": point, "ci95": [lo, hi]}
    return res


def trades(df: pd.DataFrame, hn: str, thr: float, book_col: str, mode: str) -> pd.DataFrame:
    """mode: 'quote' = take the displayed ask / hit the displayed bid (taker);
    'mid_half' = mid +/- 0.5c (task spec); 'maker' = resting at bid (buy YES) / ask (buy NO), fill assumed."""
    out = []
    for _, r in df.dropna(subset=[f"mid_{hn}"]).iterrows():
        pb = r[book_col]
        bid, ask, mid = r[f"bid_{hn}"], r[f"ask_{hn}"], r[f"mid_{hn}"]
        if mode == "quote":
            yes_px, no_px, rate = ask, 1 - bid, TAKER_RATE
        elif mode == "mid_half":
            yes_px, no_px, rate = mid + HALF_SPREAD, 1 - mid + HALF_SPREAD, TAKER_RATE
        elif mode == "maker":
            yes_px, no_px, rate = bid, 1 - ask, MAKER_RATE
        else:
            raise ValueError(mode)
        # edge measured vs the price actually paid, before fee
        if pb - yes_px >= thr:
            px, payoff, side = yes_px, r.y, "YES"
        elif (1 - pb) - no_px >= thr:
            px, payoff, side = no_px, 1 - r.y, "NO"
        else:
            continue
        f = fee(px, rate)
        out.append({"event": r.event, "contract_side": r.side, "bet": side, "px": px, "fee": f,
                    "pnl": payoff - px - f, "edge": (pb if side == "YES" else 1 - pb) - px})
    return pd.DataFrame(out)


def summarize_trades(t: pd.DataFrame, all_events: list[str], rng) -> dict:
    if t.empty:
        return {"n_trades": 0, "n_games": 0}
    per_game = {e: t[t.event == e].pnl.values for e in t.event.unique()}
    arrs = list(per_game.values())
    n = len(arrs)
    boots = []
    for _ in range(BOOT):
        idx = rng.integers(0, n, n)
        boots.append(np.concatenate([arrs[i] for i in idx]).mean())
    return {"n_trades": int(len(t)), "n_games": int(n), "mean_pnl_c": 100 * float(t.pnl.mean()),
            "ci95_c": [100 * float(np.percentile(boots, 2.5)), 100 * float(np.percentile(boots, 97.5))],
            "total_pnl_1lot_usd": float(t.pnl.sum()), "hit_rate": float((t.pnl > 0).mean()),
            "mean_fee_c": 100 * float(t.fee.mean()), "mean_px": float(t.px.mean()),
            "stake_1lot_usd": float((t.px + t.fee).sum())}


def discrepancy(df: pd.DataFrame, hn: str, book_col: str) -> dict:
    x = df.dropna(subset=[f"mid_{hn}"])
    gap = (x[book_col] - x[f"mid_{hn}"]).abs() * 100
    # one observation per game (both sides mirror up to vig/rounding); report contract-level too
    return {"n_contracts": int(len(gap)), "median_c": float(gap.median()), "p75_c": float(gap.quantile(.75)),
            "p90_c": float(gap.quantile(.9)), "max_c": float(gap.max()), "mean_c": float(gap.mean()),
            "share_gt_2.1c": float((gap > 2.1).mean()), "share_gt_3c": float((gap > 3).mean()),
            "share_gt_5c": float((gap > 5).mean()),
            "median_spread_c": float(((x[f"ask_{hn}"] - x[f"bid_{hn}"]) * 100).median()),
            "mean_spread_c": float(((x[f"ask_{hn}"] - x[f"bid_{hn}"]) * 100).mean()),
            "median_quote_age_min": float(x[f"age_{hn}"].median()), "max_quote_age_min": float(x[f"age_{hn}"].max())}


def main():
    rng = np.random.default_rng(SEED)
    df, audit = build()
    res = {"audit": audit}
    res["n_games"] = int(df.event.nunique())
    res["date_range"] = [df.date.min(), df.date.max()]
    res["min_close_minus_kick_h"] = float(df.close_minus_kick_h.min())
    res["mean_vig"] = float(df.vig.mean())
    res["missing_quotes"] = {hn: int(df[f"mid_{hn}"].isna().sum()) for hn in HORIZONS}
    for book_col in ("p_book", "p_book_power"):
        R = res.setdefault(book_col, {})
        for hn in HORIZONS:
            H = R.setdefault(hn, {})
            H["discrepancy"] = discrepancy(df, hn, book_col)
            H["calibration"] = calibration(df, hn, book_col, rng)
            evs = list(df.event.unique())
            for mode in ("quote", "mid_half", "maker"):
                H[mode] = {f">={int(t*100)}c": summarize_trades(trades(df, hn, t, book_col, mode), evs, rng) for t in THRESHOLDS}
    # line-move proxy: how much does Kalshi mid move from T-24h to T-5m vs gap to book
    x = df.dropna(subset=["mid_T-24h", "mid_T-5m"])
    res["kalshi_move_T24h_to_T5m_abs_c"] = {"median": float(((x["mid_T-5m"] - x["mid_T-24h"]).abs() * 100).median()),
                                            "p90": float(((x["mid_T-5m"] - x["mid_T-24h"]).abs() * 100).quantile(.9))}
    # correlation of (book - kalshi_T-24h) with subsequent Kalshi move toward book
    gap = x.p_book - x["mid_T-24h"]
    mv = x["mid_T-5m"] - x["mid_T-24h"]
    res["corr_gap24h_vs_kalshi_move"] = float(np.corrcoef(gap, mv)[0, 1])
    df.to_csv(D / "nfl_matched_panel.csv", index=False)
    (D / "sportsbook_lag_results.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
