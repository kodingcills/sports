#!/usr/bin/env python3
"""Pregame EPL (KXEPLGAME) sportsbook-consensus lag falsification.

Kalshi KXEPLGAME home/draw/away contracts vs football-data.co.uk 2026-27 E0.csv:
Betfair Exchange opening (BFE*) and closing (BFEC*), market-average opening (Avg*)
and closing (AvgC*). Offline scoring of cached public data; no network calls.

Inputs (data/, never committed):
  data/sportsbook_lag/plan_KXEPLGAME.json          71 matched settled events, kickoff UTC
  data/sportsbook_lag/settled_KXEPLGAME_live_p0.json  settled market results
  data/sportsbook_lag/E0.csv                       football-data odds and results
  data/epl_lag/candles_raw.json.gz                 1-min candles over [kickoff-2h20m, kickoff-4m]
                                                   and 60-min candles around kickoff-24h

Causality: kickoff = E0 Date + Time interpreted as Europe/London (GMT in Nov-Dec) -> UTC.
Kalshi quote at horizon h = close of the last candle with end_period_ts <= kickoff - h < kickoff.
T-2h, T-30m, T-5m use 1-minute candles; T-24h uses 60-minute candles.

Usage: python research/epl_lag_falsification.py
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
S = ROOT / "data" / "sportsbook_lag"
D = ROOT / "data" / "epl_lag"
U = dt.timezone.utc
LON = ZoneInfo("Europe/London")
EPL_MAP = {'ARS': 'Arsenal', 'AVL': 'Aston Villa', 'BOU': 'Bournemouth', 'BRE': 'Brentford', 'BRI': 'Brighton',
           'CFC': 'Chelsea', 'COV': 'Coventry', 'CRY': 'Crystal Palace', 'EVE': 'Everton', 'FUL': 'Fulham',
           'HUL': 'Hull', 'IPS': 'Ipswich', 'LEE': 'Leeds', 'LFC': 'Liverpool', 'MCI': 'Man City',
           'MUN': 'Man United', 'NEW': 'Newcastle', 'NFO': "Nott'm Forest", 'SUN': 'Sunderland', 'TOT': 'Tottenham'}
HORIZONS = {"T-24h": 24 * 60, "T-2h": 120, "T-30m": 30, "T-5m": 5}
BOOKS = {  # name: (home, draw, away columns, timing)
    "BFE_open": ("BFEH", "BFED", "BFEA", "opening"),
    "Avg_open": ("AvgH", "AvgD", "AvgA", "opening"),
    "BFE_close": ("BFECH", "BFECD", "BFECA", "closing"),
    "Avg_close": ("AvgCH", "AvgCD", "AvgCA", "closing"),
}
THRESHOLDS = [0.02, 0.03, 0.05]
TAKER_RATE = 0.07
MAKER_RATE = 0.0175
HALF_SPREAD = 0.005
BOOT = 5000
SEED = 20261225


def devig_mult(raw):
    raw = np.asarray(raw, float)
    return raw / raw.sum()


def devig_power(raw):
    raw = np.asarray(raw, float)
    lo, hi = 0.3, 5.0
    for _ in range(200):
        k = (lo + hi) / 2
        if (raw ** k).sum() > 1:
            lo = k
        else:
            hi = k
    p = raw ** k
    return p / p.sum()


def fee(p, rate):
    return rate * p * (1 - p)


def quote_at(cs, t):
    best = None
    for c in cs or []:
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


def collection_window(k_lon: dt.datetime):
    """football-data: odds for weekend games collected Friday afternoon, midweek games Tuesday afternoon.
    Treat Fri/Sat/Sun/Mon kickoffs as weekend fixtures, Tue/Wed/Thu as midweek. Afternoon = 12:00-18:00 UK."""
    wd = k_lon.weekday()
    if wd in (4, 5, 6, 0):
        cd = k_lon.date() - dt.timedelta(days=(wd - 4) % 7)
    else:
        cd = k_lon.date() - dt.timedelta(days=wd - 1)
    early = dt.datetime.combine(cd, dt.time(12, 0), LON)
    late = dt.datetime.combine(cd, dt.time(18, 0), LON)
    return early, late


def build():
    plan = json.loads((S / "plan_KXEPLGAME.json").read_text())
    live = json.loads((S / "settled_KXEPLGAME_live_p0.json").read_text())["markets"]
    with gzip.open(D / "candles_raw.json.gz", "rt") as f:
        C = json.load(f)
    E = pd.read_csv(S / "E0.csv", encoding="utf-8-sig")
    E["d"] = pd.to_datetime(E.Date, format="%d/%m/%Y").dt.date.astype(str)
    byev = {}
    for m in live:
        byev.setdefault(m["event_ticker"], []).append(m)
    rows = []
    audit = {"plan_events": len(plan), "matched": 0, "settlement_agree": 0, "settlement_disagree": [],
             "kickoff_mismatch": [], "unmatched": []}
    for p in plan:
        d, h, a = p["key"]
        er = E[(E.d == d) & (E.HomeTeam == h) & (E.AwayTeam == a)]
        if len(er) != 1:
            audit["unmatched"].append(p["event"])
            continue
        er = er.iloc[0]
        k_lon = dt.datetime.fromisoformat(f"{d} {er.Time}").replace(tzinfo=LON)
        k = k_lon.astimezone(U)
        if k.isoformat() != p["kickoff_utc"]:
            audit["kickoff_mismatch"].append(p["event"])
        audit["matched"] += 1
        ms = {m["ticker"].split("-")[2]: m for m in byev[p["event"]]}
        codes = [c for c in ms if c != "TIE"]
        hc = [c for c in codes if EPL_MAP.get(c) == h][0]
        ac = [c for c in codes if EPL_MAP.get(c) == a][0]
        winner = {"H": hc, "D": "TIE", "A": ac}[er.FTR]
        yes = [c for c, m in ms.items() if m["result"] == "yes"]
        if yes == [winner] and all(m["result"] in ("yes", "no") for m in ms.values()):
            audit["settlement_agree"] += 1
        else:
            audit["settlement_disagree"].append(p["event"])
        kt = k.timestamp()
        close_ts = min(dt.datetime.fromisoformat(m["close_time"].replace("Z", "+00:00")).timestamp() for m in ms.values())
        exp_ts = dt.datetime.fromisoformat(ms[hc]["expected_expiration_time"].replace("Z", "+00:00")).timestamp()
        c_early, c_late = collection_window(k_lon)
        side_of = {hc: "home", "TIE": "draw", ac: "away"}
        idx = {"home": 0, "draw": 1, "away": 2}
        probs = {}
        for bname, (ch, cd_, ca, timing) in BOOKS.items():
            raw = [1 / er[ch], 1 / er[cd_], 1 / er[ca]]
            probs[bname] = (devig_mult(raw), devig_power(raw), sum(raw) - 1)
        for code, m in ms.items():
            side = side_of[code]
            row = {"event": p["event"], "ticker": m["ticker"], "date": d, "weekday": k_lon.strftime("%a"),
                   "home": h, "away": a, "side": side, "kickoff_utc": k.isoformat(),
                   "close_minus_kick_h": (close_ts - kt) / 3600, "exp_minus_kick_h": (exp_ts - kt) / 3600,
                   "open_collect_early_before_kick_h": (k_lon - c_early).total_seconds() / 3600,
                   "open_collect_late_before_kick_h": (k_lon - c_late).total_seconds() / 3600,
                   "y": 1.0 if m["result"] == "yes" else 0.0, "ftr": er.FTR}
            for bname, (pm, pw, ovr) in probs.items():
                row[f"p_{bname}"] = float(pm[idx[side]])
                row[f"p_{bname}_power"] = float(pw[idx[side]])
                row[f"ovr_{bname}"] = ovr
            for hn, mins in HORIZONS.items():
                cs = C["60m"].get(m["ticker"]) if hn == "T-24h" else C["1m"].get(m["ticker"])
                q = quote_at(cs, kt - mins * 60)
                if q is None:
                    row[f"bid_{hn}"] = row[f"ask_{hn}"] = row[f"mid_{hn}"] = row[f"age_{hn}"] = np.nan
                else:
                    b, aa, ets = q
                    assert ets <= kt - mins * 60 < kt, (m["ticker"], hn)
                    row[f"bid_{hn}"], row[f"ask_{hn}"], row[f"mid_{hn}"] = b, aa, (b + aa) / 2
                    row[f"age_{hn}"] = (kt - mins * 60 - ets) / 60
            rows.append(row)
    return pd.DataFrame(rows), audit


def boot_ci(arrs, rng):
    n = len(arrs)
    out = np.empty(BOOT)
    for i in range(BOOT):
        ix = rng.integers(0, n, n)
        out[i] = np.concatenate([arrs[j] for j in ix]).mean()
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def calibration(df, hn, col, rng):
    x = df.dropna(subset=[f"mid_{hn}"])
    groups = [g for _, g in x.groupby("event")]
    res = {"n_matches": len(groups), "n_contracts": int(len(x))}
    for metric in ("ll", "brier"):
        fb = (lambda p, y: ll(p, y)) if metric == "ll" else (lambda p, y: (p - y) ** 2)
        arrs = [fb(g[col].values, g.y.values) - fb(g[f"mid_{hn}"].values, g.y.values) for g in groups]
        res[metric] = {"book": float(fb(x[col].values, x.y.values).mean()),
                       "kalshi": float(fb(x[f"mid_{hn}"].values, x.y.values).mean()),
                       "book_minus_kalshi": float(np.concatenate(arrs).mean()),
                       "ci95": boot_ci(arrs, rng)}
    # multinomial log loss (one term per match: -log p(outcome))
    wins = x[x.y == 1]
    if len(wins) == x.event.nunique():
        mb = -np.log(np.clip(wins[col].values, 1e-6, 1))
        mk = -np.log(np.clip(wins[f"mid_{hn}"].values, 1e-6, 1))
        diff = mb - mk
        bs = [np.mean(rng.choice(diff, len(diff))) for _ in range(BOOT)]
        res["multinomial_ll"] = {"book": float(mb.mean()), "kalshi": float(mk.mean()),
                                 "book_minus_kalshi": float(diff.mean()),
                                 "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return res


def trades(df, hn, thr, col, mode):
    out = []
    for _, r in df.dropna(subset=[f"mid_{hn}"]).iterrows():
        pb = r[col]
        bid, ask, mid = r[f"bid_{hn}"], r[f"ask_{hn}"], r[f"mid_{hn}"]
        if mode == "quote":
            yes_px, no_px, rate = ask, 1 - bid, TAKER_RATE
        elif mode == "mid_half":
            yes_px, no_px, rate = mid + HALF_SPREAD, 1 - mid + HALF_SPREAD, TAKER_RATE
        else:
            yes_px, no_px, rate = bid, 1 - ask, MAKER_RATE
        if pb - yes_px >= thr:
            px, payoff, bet = yes_px, r.y, "YES"
        elif (1 - pb) - no_px >= thr:
            px, payoff, bet = no_px, 1 - r.y, "NO"
        else:
            continue
        f = fee(px, rate)
        out.append({"event": r.event, "side": r.side, "bet": bet, "px": px, "fee": f, "pnl": payoff - px - f})
    return pd.DataFrame(out)


def summarize(t, rng):
    if t.empty:
        return {"n_trades": 0, "n_matches": 0}
    arrs = [t[t.event == e].pnl.values for e in t.event.unique()]
    return {"n_trades": int(len(t)), "n_matches": len(arrs), "mean_pnl_c": 100 * float(t.pnl.mean()),
            "ci95_c": [100 * v for v in boot_ci(arrs, rng)],
            "total_pnl_1lot_usd": float(t.pnl.sum()), "stake_1lot_usd": float((t.px + t.fee).sum()),
            "hit_rate": float((t.pnl > 0).mean()), "mean_fee_c": 100 * float(t.fee.mean()),
            "yes_share": float((t.bet == "YES").mean()), "mean_px": float(t.px.mean())}


def discrepancy(df, hn, col):
    x = df.dropna(subset=[f"mid_{hn}"])
    gap = (x[col] - x[f"mid_{hn}"]).abs() * 100
    return {"n_contracts": int(len(gap)), "median_c": float(gap.median()), "p75_c": float(gap.quantile(.75)),
            "p90_c": float(gap.quantile(.9)), "max_c": float(gap.max()), "mean_c": float(gap.mean()),
            "share_gt_2.1c": float((gap > 2.1).mean()), "share_gt_3c": float((gap > 3).mean()),
            "share_gt_5c": float((gap > 5).mean()),
            "median_spread_c": float(((x[f"ask_{hn}"] - x[f"bid_{hn}"]) * 100).median()),
            "mean_spread_c": float(((x[f"ask_{hn}"] - x[f"bid_{hn}"]) * 100).mean()),
            "median_quote_age_min": float(x[f"age_{hn}"].median()), "max_quote_age_min": float(x[f"age_{hn}"].max()),
            "sum_mid_mean": float(x.groupby("event")[f"mid_{hn}"].sum().mean())}


def main():
    rng = np.random.default_rng(SEED)
    df, audit = build()
    res = {"audit": audit, "n_matches": int(df.event.nunique()), "n_contracts": int(len(df)),
           "date_range": [df.date.min(), df.date.max()],
           "close_minus_kick_h": [float(df.close_minus_kick_h.min()), float(df.close_minus_kick_h.max())],
           "exp_minus_kick_h_counts": {str(k): int(v) for k, v in df.drop_duplicates("event").exp_minus_kick_h.round(2).value_counts().items()},
           "missing_quotes": {hn: int(df[f"mid_{hn}"].isna().sum()) for hn in HORIZONS},
           "mean_overround": {b: float(df[f"ovr_{b}"].mean()) for b in BOOKS},
           "outcome_counts": df.drop_duplicates("event").ftr.value_counts().to_dict(),
           "weekday_counts": df.drop_duplicates("event").weekday.value_counts().to_dict()}
    # opening-odds timing audit
    ev = df.drop_duplicates("event")
    timing = {}
    for hn, mins in HORIZONS.items():
        h = mins / 60
        # opening collected before decision time? late edge of afternoon = conservative (latest collection)
        timing[hn] = {"collection_late_edge_before_decision": int((ev.open_collect_late_before_kick_h >= h).sum()),
                      "collection_early_edge_before_decision": int((ev.open_collect_early_before_kick_h >= h).sum()),
                      "n_matches": int(len(ev))}
    res["opening_timing_audit"] = timing
    res["opening_before_kick_h_by_weekday"] = ev.groupby("weekday").open_collect_late_before_kick_h.agg(["size", "min", "max"]).round(2).to_dict("index")

    for b in BOOKS:
        for suffix in ("", "_power"):
            col = f"p_{b}{suffix}"
            R = res.setdefault(col, {})
            for hn in HORIZONS:
                H = R.setdefault(hn, {})
                H["discrepancy"] = discrepancy(df, hn, col)
                H["calibration"] = calibration(df, hn, col, rng)
                for mode in ("quote", "mid_half", "maker"):
                    H[mode] = {f">={int(t * 100)}c": summarize(trades(df, hn, t, col, mode), rng) for t in THRESHOLDS}
    # subset: matches where opening collection (late edge 18:00 UK) is before T-2h, i.e. opening is causal at T-2h and later
    sub = df[df.open_collect_late_before_kick_h >= 2]
    res["subset_opening_causal_by_T-2h"] = {"n_matches": int(sub.event.nunique())}
    for b in ("BFE_open", "Avg_open"):
        for hn in ("T-2h", "T-30m", "T-5m"):
            res["subset_opening_causal_by_T-2h"][f"{b}|{hn}"] = {
                "calibration": calibration(sub, hn, f"p_{b}", rng),
                "quote": {f">={int(t * 100)}c": summarize(trades(sub, hn, t, f"p_{b}", "quote"), rng) for t in THRESHOLDS}}
    # movement: does Kalshi move toward the closing line after T-24h?
    x = df.dropna(subset=["mid_T-24h", "mid_T-5m"])
    for b in ("BFE_close", "Avg_close", "BFE_open", "Avg_open"):
        gap = x[f"p_{b}"] - x["mid_T-24h"]
        mv = x["mid_T-5m"] - x["mid_T-24h"]
        res[f"corr_gap_T24h_vs_kalshi_move_to_T5m|{b}"] = float(np.corrcoef(gap, mv)[0, 1])
    res["kalshi_abs_move_T24h_to_T5m_c"] = {"median": float(((x["mid_T-5m"] - x["mid_T-24h"]).abs() * 100).median()),
                                           "p90": float(((x["mid_T-5m"] - x["mid_T-24h"]).abs() * 100).quantile(.9))}
    # how far do opening and closing lines differ
    for a_, b_ in (("BFE_open", "BFE_close"), ("Avg_open", "Avg_close")):
        dd = (df[f"p_{a_}"] - df[f"p_{b_}"]).abs() * 100
        res[f"abs_diff_{a_}_vs_{b_}_c"] = {"median": float(dd.median()), "p90": float(dd.quantile(.9))}
    df.to_csv(D / "epl_matched_panel.csv", index=False)
    (D / "epl_lag_results.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in res if not k.startswith("p_")}, indent=1, default=str))


if __name__ == "__main__":
    main()

