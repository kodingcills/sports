#!/usr/bin/env python3
"""Cross-sectional US large-cap PEAD and 5-day short-term reversal falsification (SPL-105).

$0 offline study.
Data (cached under data/spl105/, gitignored):
- Yahoo Finance public chart JSON, daily OHLCV + adjusted close, for the S&P 100 constituents
  listed on Wikipedia as of 2026-09-21 (today's list => survivorship bias), SPY, sector ETFs.
- SEC EDGAR submissions JSON (data.sec.gov): 8-K Item 2.02 acceptance timestamps as earnings
  announcement times, plus predecessor CIKs for XOM, BLK, DIS, AVGO, LIN (holding-company
  reorganisations moved filings to new CIKs).
- FRED DGS3MO (reused from data/spl101/).

Protocol
- Variant selection strictly on 2016-2020 by in-sample net Sharpe (excess over T-bill) at 10 bp
  round trip + 50 bp/yr short borrow.
- Held-out OOS 2021-01-04 .. 2026-12-24.
- 10-day circular block bootstrap, 2000 resamples, 95% CIs.

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/equity_pead_reversal_falsification.py
"""
from __future__ import annotations

import glob
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == "research" else Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "spl105"
OUT_JSON = CACHE / "results.json"

START = "2015-06-01"
END = "2026-12-26"
IS_START = "2016-01-04"
IS_END = "2020-12-31"
OOS_START = "2021-01-01"
ANN = 252
N_BOOT = 2000
BLOCK = 10
SEED = 20261227
RT_BPS = 10.0
SHORT_BORROW = 0.0050

PREDECESSORS = {"XOM": ["0000034088"], "BLK": ["0001364742"], "DIS": ["0001001039"],
                "AVGO": ["0001649338"], "LIN": ["0000884905"]}
DROP = ["GOOG"]  # same issuer as GOOGL


# ------------------------------------------------------------------ data
def load_yahoo(t):
    d = json.loads((CACHE / ("yahoo_" + t + ".json")).read_text())["chart"]["result"][0]
    q = d["indicators"]["quote"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    df = pd.DataFrame({"open": q["open"], "close": q["close"],
                       "adjclose": d["indicators"]["adjclose"][0]["adjclose"]}, index=idx)
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["open", "close", "adjclose"])
    df = df[(df.index >= START) & (df.index <= END)]
    df["adjopen"] = df["open"] * df["adjclose"] / df["close"]
    return df


def load_all():
    uni = json.loads((CACHE / "universe.json").read_text())
    sector = {u["ticker"].replace(".", "-"): u["sector"] for u in uni}
    tick = [t for t in sector if t not in DROP]
    frames = {t: load_yahoo(t) for t in tick + ["SPY"]}
    cal = frames["SPY"].index
    adjc = pd.DataFrame({t: frames[t]["adjclose"].reindex(cal) for t in tick})
    adjo = pd.DataFrame({t: frames[t]["adjopen"].reindex(cal) for t in tick})
    # missing inside a listing span would be a data hole; count them
    holes = 0
    for t in tick:
        s = adjc[t]
        fv, lv = s.first_valid_index(), s.last_valid_index()
        holes += int(s.loc[fv:lv].isna().sum())
    spy = frames["SPY"]["adjclose"]
    tb = pd.read_csv(ROOT / "data" / "spl101" / "DGS3MO.csv", na_values=["."])
    tb.columns = ["date", "rate"]
    tb["date"] = pd.to_datetime(tb["date"])
    tb = tb.set_index("date")["rate"].astype(float).sort_index() / 100.0
    # T-bill known at previous close
    rf = tb.reindex(cal.union(tb.index)).ffill().reindex(cal).shift(1).bfill() / ANN
    return tick, sector, cal, adjc, adjo, spy, rf, holes


def _blocks(path):
    d = json.loads(Path(path).read_text())
    blocks = [d["filings"]["recent"]]
    for e in d["filings"].get("files", []):
        if e["filingTo"] >= "2015-06-01":
            blocks.append(json.loads((CACHE / ("secx_" + e["name"])).read_text()))
    return d, blocks


def load_earnings(tick, sector):
    uni = json.loads((CACHE / "universe.json").read_text())
    cik2t = {}
    for u in uni:
        t_ = u["ticker"].replace(".", "-")
        if t_ in DROP and int(u["cik"]) in cik2t:
            continue
        if t_ in DROP:
            cik2t[int(u["cik"])] = "GOOGL"  # GOOG and GOOGL share one issuer
            continue
        cik2t[int(u["cik"])] = t_
    rows = []

    def add(blocks, t):
        for b in blocks:
            for i, fm in enumerate(b["form"]):
                if fm in ("8-K", "8-K/A") and "2.02" in (b["items"][i] or "") and b["filingDate"][i] >= "2015-06-01":
                    rows.append((t, fm, b["acceptanceDateTime"][i]))

    for f in glob.glob(str(CACHE / "sec_[0-9]*.json")):
        d, blocks = _blocks(f)
        t = cik2t.get(int(d["cik"]))
        if t is not None:
            add(blocks, t)
    for t, preds in PREDECESSORS.items():
        for c in preds:
            _, blocks = _blocks(CACHE / ("secpred_" + c + ".json"))
            add(blocks, t)
    ev = pd.DataFrame(rows, columns=["ticker", "form", "acc"]).drop_duplicates(["ticker", "acc"])
    ev = ev[ev["ticker"].isin(tick)]
    ev["acc_et"] = pd.to_datetime(ev["acc"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    ev = ev.sort_values(["ticker", "acc_et"]).reset_index(drop=True)
    n_raw = len(ev)
    # collapse amendments / duplicate 2.02 filings of the same announcement within 5 days
    keep = []
    last = {}
    for i, r in ev.iterrows():
        lt = last.get(r["ticker"])
        if lt is not None and (r["acc_et"] - lt).days <= 5:
            continue
        keep.append(i)
        last[r["ticker"]] = r["acc_et"]
    ev = ev.loc[keep].reset_index(drop=True)
    return ev, n_raw


def reaction_days(ev, cal):
    """Reaction day t = first session whose close fully reflects the announcement."""
    out = []
    timing = []
    cal_dates = cal.normalize()
    for _, r in ev.iterrows():
        ts = r["acc_et"]
        d = ts.normalize()
        hm = ts.hour * 60 + ts.minute
        pos = cal_dates.searchsorted(d)
        is_trading = pos < len(cal_dates) and cal_dates[pos] == d
        if is_trading and hm < 9 * 60 + 30:
            t = pos
            timing.append("BMO")
        elif is_trading and hm < 16 * 60:
            t = pos
            timing.append("intraday")
        else:
            # after close, or non-trading day: next trading session
            t = pos + 1 if is_trading else pos
            timing.append("AMC" if is_trading else "nontrading_day")
        out.append(t if t < len(cal) else -1)
    ev = ev.copy()
    ev["t_idx"] = out
    ev["timing"] = timing
    return ev[ev["t_idx"] >= 0].reset_index(drop=True)


# ------------------------------------------------------------------ metrics
def perf(r, rf, spy, traded=None):
    r = r.dropna()
    rf_ = rf.reindex(r.index)
    ex = r - rf_
    n = len(r)
    yrs = n / ANN
    cagr = float((1 + r).prod() ** (1 / yrs) - 1)
    rf_cagr = float((1 + rf_).prod() ** (1 / yrs) - 1)
    vol = float(r.std(ddof=1) * math.sqrt(ANN))
    sharpe = float(ex.mean() / ex.std(ddof=1) * math.sqrt(ANN)) if ex.std() > 0 else float("nan")
    eq = (1 + r).cumprod()
    mdd = float((eq / eq.cummax() - 1).min())
    s = spy.reindex(r.index)
    sx = s - rf_
    beta, alpha = np.polyfit(sx.values, ex.values, 1)
    act = r - s
    return {
        "n_days": n, "cagr": cagr, "tbill_cagr": rf_cagr, "excess_cagr_vs_tbill": cagr - rf_cagr,
        "ann_excess_arith": float(ex.mean() * ANN), "vol": vol, "sharpe": sharpe, "max_dd": mdd,
        "alpha_vs_spy_ann": float(alpha * ANN), "beta_vs_spy": float(beta),
        "ir_active_vs_spy": float(act.mean() / act.std(ddof=1) * math.sqrt(ANN)),
        "spy_corr": float(np.corrcoef(r.values, s.values)[0, 1]),
        "ann_turnover_oneway": float(traded.reindex(r.index).sum() / yrs / 2.0) if traded is not None else None,
    }


def block_indices(n, rng):
    nb = int(math.ceil(n / BLOCK))
    starts = rng.integers(0, n, size=nb)
    ii = (starts[:, None] + np.arange(BLOCK)[None, :]) % n
    return ii.ravel()[:n]


def _sharpe(e):
    sd = e.std(ddof=1)
    return e.mean() / sd * math.sqrt(ANN) if sd > 0 else np.nan


def boot_ci(r, rf, spy, seed=SEED):
    rng = np.random.default_rng(seed)
    ex = (r - rf.reindex(r.index)).values
    sx = (spy.reindex(r.index) - rf.reindex(r.index)).values
    n = len(ex)
    sh, al = [], []
    for _ in range(N_BOOT):
        ii = block_indices(n, rng)
        e, s = ex[ii], sx[ii]
        sh.append(_sharpe(e))
        b, a = np.polyfit(s, e, 1)
        al.append(a * ANN)
    q = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    return {"sharpe_ci": q(sh), "alpha_ci": q(al)}


def boot_diff_sharpe(r1, r2, rf, seed=SEED + 1):
    rng = np.random.default_rng(seed)
    idx = r1.index
    e1 = (r1 - rf.reindex(idx)).values
    e2 = (r2.reindex(idx) - rf.reindex(idx)).values
    n = len(idx)
    d = np.array([_sharpe(e1[ii := block_indices(n, rng)]) - _sharpe(e2[ii]) for _ in range(N_BOOT)])
    return {"diff": float(_sharpe(e1) - _sharpe(e2)),
            "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def breakeven_rt_bps(gross, traded, rf, mask):
    ex0 = (gross[mask] - rf[mask]).mean() * ANN
    drag = traded[mask].mean() * ANN / 1e4 / 2.0
    if drag <= 0:
        return None
    return float(ex0 / drag)


def net_of(gross, traded, rt_bps):
    return gross - traded * (rt_bps / 2.0) / 1e4


def yearly(r):
    return {int(y): float((1 + r[r.index.year == y]).prod() - 1) for y in sorted(set(r.index.year))}


def summarize(gross, traded, rf, spy, spy_ret, mask_is, mask_oos, rt=RT_BPS):
    net = net_of(gross, traded, rt)
    out = {}
    for lab, m in (("IS", mask_is), ("OOS", mask_oos)):
        p = perf(net[m], rf, spy_ret, traded)
        p.update(boot_ci(net[m], rf, spy_ret))
        p["sharpe_diff_vs_spy"] = boot_diff_sharpe(net[m], spy_ret[m], rf)
        p["yearly"] = yearly(net[m])
        out[lab] = p
    out["OOS_5bp"] = perf(net_of(gross, traded, 5.0)[mask_oos], rf, spy_ret, traded)
    out["OOS_0bp"] = perf(gross[mask_oos], rf, spy_ret, traded)
    out["breakeven_rt_bps_oos"] = breakeven_rt_bps(gross, traded, rf, mask_oos)
    out["breakeven_rt_bps_is"] = breakeven_rt_bps(gross, traded, rf, mask_is)
    return out


def boot_vs_bench(r, bench, rf, seed=SEED + 2, n=N_BOOT):
    """Beta, alpha and Sharpe difference of r versus an arbitrary benchmark, block-bootstrap CIs."""
    rng = np.random.default_rng(seed)
    ex = (r - rf.reindex(r.index)).values
    bx = (bench.reindex(r.index) - rf.reindex(r.index)).values
    b0, a0 = np.polyfit(bx, ex, 1)
    al, ds = [], []
    for _ in range(n):
        ii = block_indices(len(ex), rng)
        al.append(np.polyfit(bx[ii], ex[ii], 1)[1] * ANN)
        ds.append(_sharpe(ex[ii]) - _sharpe(bx[ii]))
    act = ex - bx
    return {"beta": float(b0), "alpha_ann": float(a0 * ANN),
            "alpha_ci": [float(np.percentile(al, 2.5)), float(np.percentile(al, 97.5))],
            "sharpe_diff": float(_sharpe(ex) - _sharpe(bx)),
            "sharpe_diff_ci": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))],
            "active_ann_arith": float(act.mean() * ANN),
            "active_ir": float(act.mean() / act.std(ddof=1) * math.sqrt(ANN))}


def concentration(net, rf, mask):
    x = (net - rf)[mask]
    tot = x.sum()
    by_year = {int(y): float(x[x.index.year == y].sum()) for y in sorted(set(x.index.year))}
    return {"top10_days_share_of_excess": float(x.nlargest(10).sum() / tot) if tot != 0 else None,
            "top10_days": {str(d.date()): float(v) for d, v in x.nlargest(10).items()},
            "excess_sum_by_year": by_year,
            "ann_excess_ex_2025": float(x[x.index.year != 2025].mean() * ANN),
            "sharpe_ex_2025": float(_sharpe(x[x.index.year != 2025]))}


# ------------------------------------------------------------------ simulator
def simulate(cal, RET, INTRA, OVERNIGHT, rf, target_fn, entry_open_fn=None):
    """Daily portfolio simulation with drifting weights.

    target_fn(i) -> target weight vector decided at close of day i (earns from close i).
    entry_open_fn(i) -> optional target weight vector to switch to at the OPEN of day i
        (positions entering at the open). Weights held overnight from close i-1 earn the
        overnight move; weights held from the open earn the intraday move.
    Returns gross daily returns (incl. T-bill on cash, borrow on shorts, before trading cost)
    and traded notional per day (sum |dw|).
    """
    n, k = RET.shape
    w = np.zeros(k)
    gross = np.zeros(n)
    traded = np.zeros(n)
    expo_log = np.zeros((n, 3))
    for i in range(1, n):
        r_on = OVERNIGHT[i]
        r_id = INTRA[i]
        r_cc = RET[i]
        tr = 0.0
        if entry_open_fn is not None:
            wo = entry_open_fn(i)
        else:
            wo = None
        if wo is None:
            rp = np.nansum(w * r_cc)
            g = 1.0 + rp
            w_end = w * (1.0 + np.nan_to_num(r_cc)) / g if g != 0 else w
            long_days = np.clip(w, 0, None).sum()
            short_days = np.clip(-w, 0, None).sum()
            cash = 1.0 - w.sum()
        else:
            # overnight with old weights
            ron = np.nansum(w * r_on)
            g1 = 1.0 + ron
            w_open_drift = w * (1.0 + np.nan_to_num(r_on)) / g1
            tr += np.abs(wo - w_open_drift).sum()
            rid = np.nansum(wo * r_id)
            g2 = 1.0 + rid
            w_end = wo * (1.0 + np.nan_to_num(r_id)) / g2
            rp = g1 * g2 - 1.0
            long_days = 0.5 * (np.clip(w, 0, None).sum() + np.clip(wo, 0, None).sum())
            short_days = 0.5 * (np.clip(-w, 0, None).sum() + np.clip(-wo, 0, None).sum())
            cash = 1.0 - 0.5 * (w.sum() + wo.sum())
        borrow = short_days * SHORT_BORROW / ANN
        gross[i] = rp + cash * rf.iloc[i] - borrow
        # close-of-day rebalance
        wt = target_fn(i)
        if wt is not None:
            tr += np.abs(wt - w_end).sum()
            w = wt.copy()
        else:
            w = w_end
        traded[i] = tr
        expo_log[i] = (long_days, short_days, cash)
    return pd.Series(gross, index=cal), pd.Series(traded, index=cal), pd.DataFrame(expo_log, index=cal, columns=["long", "short", "cash"])


# ------------------------------------------------------------------ PEAD
def build_events(ev, cal, adjc, spy, tick):
    C = adjc[tick].values
    S = spy.values
    recs = []
    for _, r in ev.iterrows():
        t = int(r["t_idx"])
        j = tick.index(r["ticker"])
        if t < 1 or t >= len(cal):
            continue
        if not (np.isfinite(C[t, j]) and np.isfinite(C[t - 1, j])):
            continue
        react = (C[t, j] / C[t - 1, j] - 1.0) - (S[t] / S[t - 1] - 1.0)
        recs.append({"ticker": r["ticker"], "j": j, "t": t, "date": cal[t], "react": react,
                     "timing": r["timing"], "acc_et": r["acc_et"]})
    E = pd.DataFrame(recs).sort_values(["t", "ticker"]).reset_index(drop=True)
    # causal quintiles: percentile of reaction among events with reaction day in (t-365d, t]
    pct = np.full(len(E), np.nan)
    dates = E["date"].values
    rv = E["react"].values
    for k in range(len(E)):
        lo = dates[k] - np.timedelta64(365, "D")
        m = (dates > lo) & (dates <= dates[k])
        # only events up to row k are <= date k because sorted; guard anyway
        m[k + 1:] = False
        ref = rv[m]
        if len(ref) >= 50:
            pct[k] = (np.sum(ref < rv[k]) + 0.5 * np.sum(ref == rv[k])) / len(ref)
    E["pct"] = pct
    E["bucket"] = np.where(E["pct"] > 0.8, "top", np.where(E["pct"] <= 0.2, "bottom", "mid"))
    E.loc[E["pct"].isna(), "bucket"] = "na"
    return E


def pead_variant(E, cal, tick, RET, INTRA, OVERNIGHT, rf, mode, hold, entry, lag_bucket_exit=True):
    n, k = len(cal), len(tick)
    # position schedule: dict day -> list; build per-day active sets
    # entry timing: close_t (close of reaction day), open_t1, close_t1
    longs = [dict() for _ in range(n)]   # longs[d] = set of columns active for close-to-close day? handled below
    # For each event compute active interval
    evs = E[E["bucket"].isin(["top", "bottom"] if mode == "LS" else ["top"])]
    # active_cc[i, j]: weight sign for close-to-close day i (position held from close i-1)
    # active_id[i, j]: held from open i to close i (open entries)
    sched = []
    for _, e in evs.iterrows():
        t, j = int(e["t"]), int(e["j"])
        side = 1.0 if e["bucket"] == "top" else -1.0
        sched.append((t, j, side))
    sched.sort()
    # Build holdings per day by walking events; a new event for the same stock replaces the old one.
    # state[j] = (side, entry_kind_start, exit_close_day)
    # We'll compute target weights at each close and open from active lists.
    # active_at_close[i]: positions held from close i onward
    active_close = [dict() for _ in range(n)]
    active_open_entry = [dict() for _ in range(n)]  # positions entering at open of day i
    by_t = {}
    for t, j, side in sched:
        by_t.setdefault(t, []).append((j, side))
    live = {}  # j -> [side, exit_day, entered(bool)]
    pending_open = {}
    for i in range(n):
        # positions entering at open of day i (reaction day i-1, entry open_t1)
        if entry == "open_t1":
            for j, side in by_t.get(i - 1, []):
                live[j] = [side, (i - 1) + hold, True]
        # expire positions whose exit close was previous close? exit at close of exit_day, so held through day exit_day
        for j in list(live):
            if live[j][1] < i:
                del live[j]
        if entry == "close_t":
            for j, side in by_t.get(i, []):
                live[j] = [side, i + hold, True]
        elif entry == "close_t1":
            for j, side in by_t.get(i - 1, []):
                live[j] = [side, (i - 1) + 1 + hold, True]
        active_close[i] = {j: v[0] for j, v in live.items()}
        if entry == "open_t1":
            # holdings during intraday of day i = live (already includes open entries)
            active_open_entry[i] = {j: v[0] for j, v in live.items()}

    def weights_from(active):
        w = np.zeros(k)
        if not active:
            return w
        if mode == "LO":
            cols = list(active)
            for j in cols:
                w[j] = 1.0 / len(cols)
        else:
            L = [j for j, s in active.items() if s > 0]
            S_ = [j for j, s in active.items() if s < 0]
            for j in L:
                w[j] = 1.0 / len(L)
            for j in S_:
                w[j] = -1.0 / len(S_)
        return w

    # For open entry, overnight holdings of day i are positions held at close i-1.
    def target_fn(i):
        return weights_from(active_close[i])

    def open_fn(i):
        if entry != "open_t1":
            return None
        if i - 1 in by_t:
            return weights_from(active_open_entry[i])
        return None

    g, tr, ex = simulate(cal, RET, INTRA, OVERNIGHT, rf, target_fn, open_fn if entry == "open_t1" else None)
    npos = pd.Series([len(a) for a in active_close], index=cal)
    return g, tr, ex, npos


def event_study(E, cal, adjc, adjo, spy, tick, holds=(5, 20, 40, 60)):
    """Mean market-adjusted forward returns by reaction bucket and entry timing (gross, event level)."""
    C = adjc[tick].values
    O = adjo[tick].values
    S = spy.values
    n = len(cal)
    out = {}
    for entry in ("close_t", "open_t1", "close_t1"):
        for h in holds:
            rows = []
            for _, e in E.iterrows():
                t, j = int(e["t"]), int(e["j"])
                if entry == "close_t":
                    a, b = t, t + h
                    if b >= n or not np.isfinite(C[a, j]):
                        continue
                    rs = C[b, j] / C[a, j] - 1
                    rm = S[b] / S[a] - 1
                elif entry == "open_t1":
                    a, b = t + 1, t + h
                    if b >= n or not np.isfinite(O[a, j]) or b < a:
                        continue
                    rs = C[b, j] / O[a, j] - 1
                    rm = S[b] / S[a - 1] - 1  # market from close t (approx; market overnight excluded equally is imperfect)
                    rm = S[b] / S[t] - 1
                else:
                    a, b = t + 1, t + 1 + h
                    if b >= n or not np.isfinite(C[a, j]):
                        continue
                    rs = C[b, j] / C[a, j] - 1
                    rm = S[b] / S[a] - 1
                rows.append((e["bucket"], e["date"], rs - rm))
            df = pd.DataFrame(rows, columns=["bucket", "date", "x"])
            res = {}
            for per, m in (("IS", (df.date >= IS_START) & (df.date <= IS_END)), ("OOS", df.date >= OOS_START)):
                sub = df[m]
                top = sub[sub.bucket == "top"]["x"]
                bot = sub[sub.bucket == "bottom"]["x"]
                # date-clustered SE for top-bottom
                res[per] = {"n_top": int(len(top)), "n_bottom": int(len(bot)),
                            "top_mean_excess": float(top.mean()), "bottom_mean_excess": float(bot.mean()),
                            "top_minus_bottom": float(top.mean() - bot.mean()),
                            "top_minus_spy": float(top.mean())}
                dd = sub[sub.bucket.isin(["top", "bottom"])].copy()
                dd["sgn"] = np.where(dd.bucket == "top", 1, -1)
            out["%s|h%d" % (entry, h)] = res
    return out


# ------------------------------------------------------------------ reversal
def reversal_variant(cal, tick, sector, adjc, RET, INTRA, OVERNIGHT, rf, lookback, freq, neutral, mode):
    n, k = len(cal), len(tick)
    P = adjc[tick]
    past = (P / P.shift(lookback) - 1.0)
    if neutral:
        sec = pd.Series({t: sector[t] for t in tick})
        sig = past.copy()
        for s in sec.unique():
            cols = list(sec[sec == s].index)
            sig[cols] = past[cols].sub(past[cols].mean(axis=1), axis=0)
    else:
        sig = past
    S = sig.values
    if freq == "W":
        wk = cal.to_period("W-FRI")
        reb = np.r_[wk[1:] != wk[:-1], True]
    else:
        reb = np.ones(n, dtype=bool)
    targets = [None] * n
    for i in range(n):
        if not reb[i]:
            continue
        row = S[i]
        ok = np.isfinite(row)
        m = int(ok.sum())
        if m < 30:
            continue
        idx = np.where(ok)[0]
        order = idx[np.argsort(row[idx], kind="mergesort")]
        nd = max(1, int(round(m * 0.10)))
        losers = order[:nd]
        winners = order[-nd:]
        w = np.zeros(k)
        if mode == "LS":
            w[losers] = 1.0 / nd
            w[winners] = -1.0 / nd
        else:
            w[losers] = 1.0 / nd
        targets[i] = w
    # before first target, hold cash
    first = next(i for i in range(n) if targets[i] is not None)
    targets[first] = targets[first]

    def target_fn(i):
        return targets[i]

    g, tr, ex = simulate(cal, RET, INTRA, OVERNIGHT, rf, target_fn, None)
    return g, tr, ex


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    tick, sector, cal, adjc, adjo, spy, rf, holes = load_all()
    ev, n_raw = load_earnings(tick, sector)
    ev = reaction_days(ev, cal)
    C = adjc[tick]
    O = adjo[tick]
    RET = C.pct_change(fill_method=None).values
    OVERNIGHT = (O / C.shift(1) - 1.0).values
    INTRA = (C / O - 1.0).values
    spy_ret = spy.pct_change(fill_method=None)
    ew = pd.Series(np.nanmean(RET, axis=1), index=cal)  # daily-rebalanced equal weight of available names
    idx = cal
    mask_is = (idx >= IS_START) & (idx <= IS_END)
    mask_oos = idx >= OOS_START

    results = {"meta": {
        "n_tickers": len(tick), "tickers": tick, "dropped": DROP,
        "calendar_start": str(cal[0].date()), "calendar_end": str(cal[-1].date()), "n_days": len(cal),
        "price_holes_inside_listing": holes,
        "late_listings": {t: str(C[t].first_valid_index().date()) for t in tick if C[t].first_valid_index() > cal[5]},
        "earnings_filings_raw": n_raw, "earnings_events_after_dedupe": int(len(ev)),
        "is": [IS_START, IS_END], "oos": [OOS_START, str(cal[-1].date())],
        "rt_bps": RT_BPS, "short_borrow": SHORT_BORROW,
    }}
    results["benchmarks"] = {}
    for lab, m in (("IS", mask_is), ("OOS", mask_oos)):
        results["benchmarks"][lab] = {"SPY": perf(spy_ret[m], rf, spy_ret), "TBILL": perf(rf[m], rf, spy_ret)}
        results["benchmarks"][lab]["SPY"].update(boot_ci(spy_ret[m], rf, spy_ret))
        results["benchmarks"][lab]["SPY"]["yearly"] = yearly(spy_ret[m])
        results["benchmarks"][lab]["EW_universe"] = perf(ew[m], rf, spy_ret)
        results["benchmarks"][lab]["EW_universe"].update(boot_ci(ew[m], rf, spy_ret))
        results["benchmarks"][lab]["EW_universe"]["vs_spy"] = boot_vs_bench(ew[m], spy_ret, rf)
        results["benchmarks"][lab]["EW_universe"]["yearly"] = yearly(ew[m])
    results["benchmarks"]["OOS"]["TBILL"]["yearly"] = yearly(rf[mask_oos])

    # ---------------- Test A
    E = build_events(ev, cal, adjc, spy, tick)
    E.to_csv(CACHE / "events.csv", index=False)
    ein = E[(E.date >= IS_START)]
    results["A_events"] = {
        "events_with_prices": int(len(E)),
        "events_2016plus": int(len(ein)),
        "timing_counts": E["timing"].value_counts().to_dict(),
        "buckets_IS": E[(E.date >= IS_START) & (E.date <= IS_END)]["bucket"].value_counts().to_dict(),
        "buckets_OOS": E[E.date >= OOS_START]["bucket"].value_counts().to_dict(),
        "events_by_year": {int(y): int(v) for y, v in E.groupby(E.date.dt.year).size().items()},
        "tickers_with_events": int(E.ticker.nunique()),
    }
    results["A_event_study"] = event_study(E, cal, adjc, adjo, spy, tick)
    A = {}
    seriesA = {}
    for mode in ("LO", "LS"):
        for hold in (5, 20, 40, 60):
            for entry in ("close_t", "open_t1", "close_t1"):
                name = "A|%s|h%d|%s" % (mode, hold, entry)
                g, tr, ex, npos = pead_variant(E, cal, tick, RET, INTRA, OVERNIGHT, rf, mode, hold, entry)
                s = summarize(g, tr, rf, spy_ret, spy_ret, mask_is, mask_oos)
                s["avg_positions_oos"] = float(npos[mask_oos].mean())
                s["avg_long_expo_oos"] = float(ex["long"][mask_oos].mean())
                s["avg_short_expo_oos"] = float(ex["short"][mask_oos].mean())
                s["frac_days_invested_oos"] = float((npos[mask_oos] > 0).mean())
                net = net_of(g, tr, RT_BPS)
                s["OOS_vs_EW"] = boot_vs_bench(net[mask_oos], ew, rf)
                s["IS_vs_EW"] = boot_vs_bench(net[mask_is], ew, rf)
                s["OOS_concentration"] = concentration(net, rf, mask_oos)
                A[name] = s
                seriesA[name] = (g, tr)
                print(name, "IS Sh %.2f OOS Sh %.2f CAGR %.3f" % (s["IS"]["sharpe"], s["OOS"]["sharpe"], s["OOS"]["cagr"]), flush=True)
    selA = {}
    for mode in ("LO", "LS"):
        cands = {k_: v for k_, v in A.items() if k_.split("|")[1] == mode}
        selA[mode] = max(cands, key=lambda k_: cands[k_]["IS"]["sharpe"])
        # strict delayed-entry selection (exclude optimistic same-close entry)
        cands2 = {k_: v for k_, v in cands.items() if not k_.endswith("close_t")}
        selA[mode + "_delayed_only"] = max(cands2, key=lambda k_: cands2[k_]["IS"]["sharpe"])
    results["A"] = A
    results["A_selected"] = selA

    # ---------------- Test B
    B = {}
    for freq in ("W", "D"):
        for neutral in (False, True):
            for mode in ("LS", "LO"):
                name = "B|%s|%s|%s" % (freq, "secneutral" if neutral else "raw", mode)
                g, tr, ex = reversal_variant(cal, tick, sector, adjc, RET, INTRA, OVERNIGHT, rf, 5, freq, neutral, mode)
                s = summarize(g, tr, rf, spy_ret, spy_ret, mask_is, mask_oos)
                s["avg_long_expo_oos"] = float(ex["long"][mask_oos].mean())
                s["avg_short_expo_oos"] = float(ex["short"][mask_oos].mean())
                net = net_of(g, tr, RT_BPS)
                s["OOS_vs_EW"] = boot_vs_bench(net[mask_oos], ew, rf)
                s["IS_vs_EW"] = boot_vs_bench(net[mask_is], ew, rf)
                B[name] = s
                print(name, "IS Sh %.2f OOS Sh %.2f CAGR %.3f" % (s["IS"]["sharpe"], s["OOS"]["sharpe"], s["OOS"]["cagr"]), flush=True)
    selB = {}
    for mode in ("LS", "LO"):
        cands = {k_: v for k_, v in B.items() if k_.endswith(mode)}
        selB[mode] = max(cands, key=lambda k_: cands[k_]["IS"]["sharpe"])
    allB = max(B, key=lambda k_: B[k_]["IS"]["sharpe"])
    selB["overall"] = allB
    results["B"] = B
    results["B_selected"] = selB
    # ---------------- placebo: shuffle bucket labels across events (same counts), 300 draws
    placebo = {}
    rng = np.random.default_rng(123)
    idx_ok = E.index[E.bucket.isin(["top", "bottom", "mid"])]
    for mode, hold in (("LS", 5), ("LO", 5)):
        for entry in ("close_t", "open_t1", "close_t1"):
            g, tr, ex, npos = pead_variant(E, cal, tick, RET, INTRA, OVERNIGHT, rf, mode, hold, entry)
            x = (net_of(g, tr, RT_BPS) - rf)[mask_oos]
            actual = float(_sharpe(x))
            shs = []
            for _ in range(300):
                P = E.copy()
                lab = P.loc[idx_ok, "bucket"].values.copy()
                rng.shuffle(lab)
                P.loc[idx_ok, "bucket"] = lab
                g2, tr2, _, _ = pead_variant(P, cal, tick, RET, INTRA, OVERNIGHT, rf, mode, hold, entry)
                shs.append(float(_sharpe((net_of(g2, tr2, RT_BPS) - rf)[mask_oos])))
            shs = np.array(shs)
            placebo["A|%s|h%d|%s" % (mode, hold, entry)] = {
                "actual_oos_sharpe": actual, "placebo_mean": float(shs.mean()),
                "placebo_p95": float(np.percentile(shs, 95)),
                "p_value": float((1 + (shs >= actual).sum()) / (1 + len(shs))), "draws": 300}
            print("placebo", mode, hold, entry, placebo["A|%s|h%d|%s" % (mode, hold, entry)], flush=True)
    results["A_placebo"] = placebo

    results["meta"]["runtime_s"] = time.time() - t0
    OUT_JSON.write_text(json.dumps(results, indent=1, default=float))
    print(json.dumps({"A_selected": selA, "B_selected": selB, "runtime_s": results["meta"]["runtime_s"]}, indent=1))


if __name__ == "__main__":
    main()

