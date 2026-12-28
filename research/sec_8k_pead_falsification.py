#!/usr/bin/env python3
"""Post-earnings announcement drift (PEAD) and earnings-gap / volume-surge / 52-week-high continuation.

$0 offline falsification on cached data only (no downloads):
- SEC EDGAR submissions JSON with 8-K Item 2.02 acceptance timestamps (data/spl106/, data/spl105/).
- Yahoo Finance daily OHLCV + adjusted close for the current S&P 500 (data/spl106/, data/spl105/).
- FRED DGS3MO (data/spl101/).
- data/spl120/prices.lzma is inspected only to document broader price coverage.

Strictly POST-announcement: the signal (reaction-day abnormal return) is known at the close of the
reaction day t_rxn, and the primary entry is the open of t_rxn + 1. Exit at the open of t_rxn + 1 + H.

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/sec_8k_pead_falsification.py
writes data/spl137/results.json (gitignored).
"""
from __future__ import annotations

import glob
import json
import lzma
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "data" / "spl106"
OLD = ROOT / "data" / "spl105"
OUTD = ROOT / "data" / "spl137"
OUTD.mkdir(exist_ok=True)
OUT_JSON = OUTD / "results.json"

START, END = "2015-06-01", "2026-12-26"
IS_START, IS_END = "2018-01-01", "2022-12-31"
OOS_START, OOS_END = "2023-01-01", "2026-12-24"
ANN = 252
HOLDS = [5, 10, 20, 40, 60]
CAP = 0.10
COST = 10.0
STRESS = 20.0
N_BOOT = 2000
MEAN_BLOCK = 21
N_EVBOOT = 2000
SEED = 20261228

PREDECESSORS = {"XOM": ["0000034088"], "BLK": ["0001364742"], "DIS": ["0001001039"],
                "AVGO": ["0001649338"], "LIN": ["0000884905"],
                "BG": ["0001144519"], "FERG": ["0001832433"], "SW": ["0001732845"]}


def find(name):
    for d in (C, OLD):
        f = d / name
        if f.exists() and f.stat().st_size > 500:
            return f
    return None


# ------------------------------------------------------------------ data
def load_yahoo(t):
    f = find("yahoo_" + t + ".json")
    if f is None:
        return None
    res = json.loads(f.read_text())["chart"].get("result")
    if not res or "timestamp" not in res[0]:
        return None
    d = res[0]
    q = d["indicators"]["quote"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    df = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
                       "volume": q["volume"], "adjclose": d["indicators"]["adjclose"][0]["adjclose"]}, index=idx)
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["open", "close", "adjclose"])
    df = df[(df.index >= START) & (df.index <= END)]
    df = df[(df["close"] > 0) & (df["open"] > 0)]
    if t == "DHR":  # Yahoo spin-off adjustment artifact (2016-07-05), same fix as earlier studies
        d0 = pd.Timestamp("2016-07-05")
        if d0 in df.index:
            i0 = df.index.get_loc(d0)
            if i0 > 0:
                pre = df.index[i0 - 1]
                df.loc[df.index < d0, "adjclose"] *= (df.at[d0, "adjclose"] / df.at[d0, "close"]) / (df.at[pre, "adjclose"] / df.at[pre, "close"])
    fac = df["adjclose"] / df["close"]
    df["adjopen"] = df["open"] * fac
    df["adjhigh"] = df["high"] * fac
    df["adjlow"] = df["low"] * fac
    return df


def load_all():
    uni = json.loads((C / "universe.json").read_text())
    sector = {u["ticker"].replace(".", "-"): u["sector"] for u in uni}
    cik = {u["ticker"].replace(".", "-"): u["cik"] for u in uni}
    spy_df = load_yahoo("SPY")
    cal = spy_df.index
    tick, frames = [], {}
    for t in sector:
        df = load_yahoo(t)
        if df is None or len(df) < 30:
            continue
        tick.append(t)
        frames[t] = df.reindex(cal)
    P = {k: pd.DataFrame({t: frames[t][k] for t in tick}) for k in
         ["adjopen", "adjclose", "adjhigh", "adjlow", "volume", "high", "low", "close"]}
    tb = pd.read_csv(ROOT / "data" / "spl101" / "DGS3MO.csv", na_values=["."])
    tb.columns = ["date", "rate"]
    tb["date"] = pd.to_datetime(tb["date"])
    tb = tb.set_index("date")["rate"].astype(float).sort_index() / 100.0
    rf = tb.reindex(cal.union(tb.index)).ffill().reindex(cal).shift(1).bfill() / ANN
    return tick, cik, cal, P, spy_df, rf.values


def _blocks(path):
    d = json.loads(Path(path).read_text())
    blocks = [d["filings"]["recent"]]
    for e in d["filings"].get("files", []):
        if e["filingTo"] >= "2015-06-01":
            x = find("secx_" + e["name"])
            if x is not None:
                blocks.append(json.loads(x.read_text()))
    return d, blocks


def load_earnings(tick, cik):
    cik2t = {int(cik[t]): t for t in tick}
    rows = []

    def add(blocks, t):
        for b in blocks:
            for i, fm in enumerate(b["form"]):
                if fm in ("8-K", "8-K/A") and "2.02" in (b["items"][i] or "").split(",") and b["filingDate"][i] >= "2015-06-01":
                    rows.append((t, fm, b["filingDate"][i], b["acceptanceDateTime"][i]))

    seen = set()
    for d_ in (C, OLD):
        for f in glob.glob(str(d_ / "sec_[0-9]*.json")):
            if Path(f).name in seen:
                continue
            seen.add(Path(f).name)
            d, blocks = _blocks(f)
            t = cik2t.get(int(d["cik"]))
            if t is not None:
                add(blocks, t)
    for t, preds in PREDECESSORS.items():
        if t not in tick:
            continue
        for c in preds:
            f = find("secpred_" + c + ".json") or find("sec_" + c + ".json")
            if f is not None:
                add(_blocks(f)[1], t)
    ev = pd.DataFrame(rows, columns=["ticker", "form", "filingDate", "acc"]).drop_duplicates(["ticker", "acc"])
    ev["acc_et"] = pd.to_datetime(ev["acc"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    ev = ev.sort_values(["ticker", "acc_et"]).reset_index(drop=True)
    n_raw = len(ev)
    keep, last = [], {}
    for i, r in ev.iterrows():
        lt = last.get(r["ticker"])
        if lt is not None and (r["acc_et"] - lt).days <= 5:
            continue
        keep.append(i)
        last[r["ticker"]] = r["acc_et"]
    return ev.loc[keep].reset_index(drop=True), n_raw


def reaction_days(ev, cal):
    """acceptanceDateTime rule: before 09:30 ET on a trading day -> that session; accepted during the
    session (09:30-16:00) -> that session (entry is the next open, strictly after acceptance);
    at/after 16:00 ET or on a non-trading day -> next session."""
    out, timing = [], []
    cd = cal.normalize()
    for ts in ev["acc_et"]:
        d = ts.normalize()
        hm = ts.hour * 60 + ts.minute
        pos = cd.searchsorted(d)
        is_tr = pos < len(cd) and cd[pos] == d
        if is_tr and hm < 570:
            t, tm = pos, "BMO"
        elif is_tr and hm < 960:
            t, tm = pos, "intraday"
        else:
            t, tm = (pos + 1 if is_tr else pos), ("AMC" if is_tr else "nontrading_day")
        out.append(t if t < len(cal) else -1)
        timing.append(tm)
    ev = ev.copy()
    ev["t"] = out
    ev["timing"] = timing
    return ev[ev["t"] >= 1].reset_index(drop=True)


def volume_alignment(ev, vol, cal):
    """Share of events whose largest volume ratio (vs prior-20 median, offsets -2..+2 around t_rxn) is at each offset."""
    res = {}
    V = vol.values
    for tm in ["BMO", "AMC", "intraday", "ALL"]:
        sub = ev[(ev.acc_et >= "2016-01-01")] if tm == "ALL" else ev[(ev.acc_et >= "2016-01-01") & (ev.timing == tm)]
        cnt = np.zeros(5)
        n = 0
        for j, t in zip(sub["j"].values, sub["t"].values):
            if t < 26 or t + 2 >= len(cal):
                continue
            s = V[:, j]
            adv = np.nanmedian(s[t - 25:t - 3])
            if not adv > 0:
                continue
            rr = np.array([s[t + k] / adv for k in range(-2, 3)])
            if np.all(np.isnan(rr)):
                continue
            cnt[int(np.nanargmax(rr))] += 1
            n += 1
        res[tm] = {"n": n, "share_peak_at_offset": {str(k - 2): float(cnt[k] / n) for k in range(5)}}
    # 10 random filings for the record
    rng = np.random.default_rng(7)
    samp = ev[ev.acc_et >= "2018-01-01"].sample(10, random_state=7)
    ex = []
    for _, r in samp.iterrows():
        t, j = int(r.t), int(r.j)
        s = V[:, j]
        adv = np.nanmedian(s[max(0, t - 25):max(1, t - 3)])
        ex.append({"ticker": r.ticker, "accepted_et": str(r.acc_et), "timing": r.timing, "t_rxn": str(cal[t].date()),
                   "vol_ratio_offsets_-2..+2": [round(float(s[t + k] / adv), 2) for k in range(-2, 3)]})
    return res, ex


def spl120_coverage(tick):
    f = ROOT / "data" / "spl120" / "prices.lzma"
    if not f.exists():
        return None
    with lzma.open(f) as fh:
        n = int.from_bytes(fh.read(8), "little")
        meta = json.loads(fh.read(n))
    t120 = set(meta["tickers"])
    return {"tickers": len(t120), "sp500_overlap": len(t120 & set(tick)), "non_sp500": len(t120 - set(tick)),
            "fields": "open, close, adjclose, volume (no high/low)",
            "sec_8k_cache_outside_sp500": False}


# ------------------------------------------------------------------ events
def build_events(ev, tick, cal, P, spy_df):
    tix = {t: i for i, t in enumerate(tick)}
    ev = ev[ev.ticker.isin(tix)].copy()
    ev["j"] = ev.ticker.map(tix)
    AC = P["adjclose"].values
    AO = P["adjopen"].values
    AH = P["adjhigh"].values
    V = P["volume"].values
    H, L, Cl = P["high"].values, P["low"].values, P["close"].values
    spy_c = spy_df["adjclose"].values
    n = len(cal)
    ret = np.full_like(AC, np.nan)
    ret[1:] = AC[1:] / AC[:-1] - 1
    rows = []
    for r in ev.itertuples(index=False):
        t, j = int(r.t), int(r.j)
        if t < 61 or t + 2 >= n:
            continue
        if not (AC[t, j] > 0 and AC[t - 1, j] > 0):
            continue
        ear = AC[t, j] / AC[t - 1, j] - 1 - (spy_c[t] / spy_c[t - 1] - 1)
        rv = np.nanstd(ret[t - 60:t, j], ddof=1)
        adv = np.nanmean(V[t - 20:t, j])
        vr = V[t, j] / adv if adv > 0 else np.nan
        rng_ = H[t, j] - L[t, j]
        cir = (Cl[t, j] - L[t, j]) / rng_ if rng_ > 0 else 0.5
        hh = np.nanmax(AH[max(0, t - 251):t + 1, j])
        near = AC[t, j] / hh if hh > 0 else np.nan
        rows.append((r.ticker, j, t, r.timing, ear, rv, vr, cir, near))
    e = pd.DataFrame(rows, columns=["ticker", "j", "t", "timing", "ear", "rv60", "volratio", "cir", "near_high"])
    e["sue"] = e["ear"] / e["rv60"].where(e["rv60"] > 0)
    e["date"] = cal[e.t.values]
    # causal rolling percentile of EAR vs events with reaction day in the prior 365 days, including same-day events
    e = e.sort_values(["t", "ticker"]).reset_index(drop=True)
    tt = e.t.values
    ea = e.ear.values
    dts = cal.values
    pct = np.full(len(e), np.nan)
    for i in range(len(e)):
        lo_date = dts[tt[i]] - np.timedelta64(365, "D")
        hi = np.searchsorted(tt, tt[i], side="right")  # events with t <= tt[i]
        lo = np.searchsorted(dts[tt[:hi]], lo_date, side="left")
        ref = ea[lo:hi]
        if len(ref) >= 50:
            pct[i] = (np.sum(ref < ea[i]) + 0.5 * np.sum(ref == ea[i])) / len(ref)
    e["pct"] = pct
    return e


# ------------------------------------------------------------------ signals
def signal_defs():
    S = {}
    for x in (0.03, 0.05, 0.08):
        S[f"EAR_gt{int(x*100)}"] = ("long", lambda e, x=x: e.ear > x)
        S[f"EAR_lt-{int(x*100)}"] = ("short", lambda e, x=x: e.ear < -x)
        S[f"LS_EAR{int(x*100)}"] = ("ls", (lambda e, x=x: e.ear > x, lambda e, x=x: e.ear < -x))
    S["EAR_top_decile"] = ("long", lambda e: e.pct >= 0.90)
    S["EAR_top_quintile"] = ("long", lambda e: e.pct >= 0.80)
    S["EAR_bot_decile"] = ("short", lambda e: e.pct <= 0.10)
    S["EAR_bot_quintile"] = ("short", lambda e: e.pct <= 0.20)
    S["LS_EAR_decile"] = ("ls", (lambda e: e.pct >= 0.90, lambda e: e.pct <= 0.10))
    S["LS_EAR_quintile"] = ("ls", (lambda e: e.pct >= 0.80, lambda e: e.pct <= 0.20))
    for x in (1.5, 2.0, 3.0):
        lab = str(x).replace(".", "p")
        S[f"SUE_gt{lab}"] = ("long", lambda e, x=x: e.sue > x)
        S[f"SUE_lt-{lab}"] = ("short", lambda e, x=x: e.sue < -x)
        S[f"LS_SUE{lab}"] = ("ls", (lambda e, x=x: e.sue > x, lambda e, x=x: e.sue < -x))
    gl = lambda e: (e.ear > 0.05) & (e.volratio > 2.0) & (e.cir >= 0.70)
    gs = lambda e: (e.ear < -0.05) & (e.volratio > 2.0) & (e.cir <= 0.30)
    S["GAPVOL_long"] = ("long", gl)
    S["GAPVOL_short"] = ("short", gs)
    S["LS_GAPVOL"] = ("ls", (gl, gs))
    S["HIGH52_EAR3"] = ("long", lambda e: (e.ear > 0.03) & (e.near_high >= 0.90))
    S["HIGH52_EAR5"] = ("long", lambda e: (e.ear > 0.05) & (e.near_high >= 0.90))
    return S


def fade_defs():
    S = {}
    S["FADE_winners_short"] = ("short", lambda e: e.ear > 0.08)
    S["FADE_losers_long"] = ("long", lambda e: e.ear < -0.08)
    S["FADE_LS"] = ("ls", (lambda e: e.ear < -0.08, lambda e: e.ear > 0.08))
    return S


def legs(e, kind, fn):
    if kind == "ls":
        L = e[fn[0](e).fillna(False)]
        Sh = e[fn[1](e).fillna(False)]
    elif kind == "long":
        L, Sh = e[fn(e).fillna(False)], e.iloc[:0]
    else:
        L, Sh = e.iloc[:0], e[fn(e).fillna(False)]
    return L, Sh


# ------------------------------------------------------------------ event study
def trade_returns(df, AO, AC, spy_o, spy_c, H, mode):
    """mode 'open1': entry open t+1, exit open t+1+H. 'open2': entry open t+2, exit open t+2+H.
    'close0': optimistic entry close t, exit close t+H."""
    n = AO.shape[0]
    t = df.t.values
    j = df.j.values
    if mode == "open1":
        a, b = t + 1, t + 1 + H
        ok = b < n
        rs = AO[np.minimum(b, n - 1), j] / AO[np.minimum(a, n - 1), j] - 1
        rm = spy_o[np.minimum(b, n - 1)] / spy_o[np.minimum(a, n - 1)] - 1
    elif mode == "open2":
        a, b = t + 2, t + 2 + H
        ok = b < n
        rs = AO[np.minimum(b, n - 1), j] / AO[np.minimum(a, n - 1), j] - 1
        rm = spy_o[np.minimum(b, n - 1)] / spy_o[np.minimum(a, n - 1)] - 1
    else:
        a, b = t, t + H
        ok = b < n
        rs = AC[np.minimum(b, n - 1), j] / AC[a, j] - 1
        rm = spy_c[np.minimum(b, n - 1)] / spy_c[a] - 1
    ar = rs - rm
    ok = ok & np.isfinite(ar)
    return ar, ok


def cluster_boot_mean(vals, clusters, rng, B=N_EVBOOT):
    if len(vals) == 0:
        return [None, None], None
    uc, inv = np.unique(clusters, return_inverse=True)
    s = np.bincount(inv, weights=vals, minlength=len(uc))
    c = np.bincount(inv, minlength=len(uc)).astype(float)
    means = np.empty(B)
    for b in range(B):
        ii = rng.integers(0, len(uc), len(uc))
        means[b] = s[ii].sum() / c[ii].sum()
    obs = vals.mean()
    # one-sided p for mean > 0 from the centred cluster bootstrap
    p = (1 + np.sum((means - obs) >= obs)) / (B + 1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))], float(p)


def event_study(L, Sh, kind, AO, AC, spy_o, spy_c, H, mode, rng):
    parts = []
    for df, sgn in ((L, 1.0), (Sh, -1.0)):
        if len(df) == 0:
            continue
        ar, ok = trade_returns(df, AO, AC, spy_o, spy_c, H, mode)
        parts.append(pd.DataFrame({"ar": sgn * ar[ok], "t": df.t.values[ok], "ticker": df.ticker.values[ok]}))
    if not parts:
        return {"n": 0}
    d = pd.concat(parts)
    if len(d) == 0:
        return {"n": 0}
    ci, p = cluster_boot_mean(d.ar.values, d.t.values, rng)
    return {"n": int(len(d)), "n_dates": int(d.t.nunique()), "mean": float(d.ar.mean()), "median": float(d.ar.median()),
            "hit": float((d.ar > 0).mean()), "ci": ci, "p_one_sided": p}


# ------------------------------------------------------------------ calendar-time portfolio
def build_positions(L, Sh, n, mode, H):
    out = []
    for df, sgn in ((L, 1.0), (Sh, -1.0)):
        for t, j in zip(df.t.values, df.j.values):
            if mode == "open1":
                a, b, how = t + 1, t + 1 + H, "open"
            elif mode == "open2":
                a, b, how = t + 2, t + 2 + H, "open"
            else:
                a, b, how = t, t + H, "close"
            if a >= n - 1:
                continue
            out.append((int(j), int(a), int(min(b, n - 1)), sgn, how))
    return out


def simulate(positions, kind, AO, AC, rf, K, exclude=None):
    """Daily close-marked portfolio. Open-entry positions are active over sessions a..b-1 plus the
    overnight into the exit open b (exit trades at the open). Close-entry positions hold closes a..b.
    Weights are set at each trade point: equal weight within each leg, 10% max per name; L/S legs are
    scaled to the smaller leg's gross so the book is dollar neutral. Idle cash earns T-bills; short
    proceeds earn 0% (retail). Returns a daily series and traded notional per day."""
    n = AO.shape[0]
    # segment returns: overnight o_d = open_d/close_{d-1}-1 ; intraday i_d = close_d/open_d-1
    on = np.zeros((n, K))
    idr = np.zeros((n, K))
    with np.errstate(invalid="ignore", divide="ignore"):
        on[1:] = AO[1:] / AC[:-1] - 1
        idr[:] = AC / AO - 1
    on = np.nan_to_num(on, nan=0.0, posinf=0.0, neginf=0.0)
    idr = np.nan_to_num(idr, nan=0.0, posinf=0.0, neginf=0.0)
    cc = np.zeros((n, K))
    with np.errstate(invalid="ignore", divide="ignore"):
        cc[1:] = AC[1:] / AC[:-1] - 1
    cc = np.nan_to_num(cc, nan=0.0, posinf=0.0, neginf=0.0)

    # active sets at each segment: for day d, overnight segment (close d-1 -> open d) and intraday (open d -> close d)
    # open-mode position (a, b): overnight active for d in a+1..b ; intraday active for d in a..b-1
    # close-mode position (a, b): close-to-close active for d in a+1..b
    onL = np.zeros((n, K), dtype=bool); onS = np.zeros((n, K), dtype=bool)
    idL = np.zeros((n, K), dtype=bool); idS = np.zeros((n, K), dtype=bool)
    for j, a, b, sgn, how in positions:
        if exclude is not None and j in exclude:
            continue
        if how == "open":
            if sgn > 0:
                onL[a + 1:b + 1, j] = True
                idL[a:b, j] = True
            else:
                onS[a + 1:b + 1, j] = True
                idS[a:b, j] = True
        else:
            if sgn > 0:
                onL[a + 1:b + 1, j] = True
                idL[a + 1:b + 1, j] = True
            else:
                onS[a + 1:b + 1, j] = True
                idS[a + 1:b + 1, j] = True

    def target(Lm, Sm):
        both = Lm & Sm
        Lm = Lm & ~both
        Sm = Sm & ~both
        nL, nS = Lm.sum(), Sm.sum()
        w = np.zeros(K)
        if kind == "long":
            if nL:
                w[Lm] = min(1.0 / nL, CAP)
        elif kind == "short":
            if nS:
                w[Sm] = -min(1.0 / nS, CAP)
        else:
            if nL and nS:
                g = min(min(1.0, CAP * nL), min(1.0, CAP * nS))
                w[Lm] = g / nL
                w[Sm] = -g / nS
        return w

    ret = np.zeros(n)
    traded = np.zeros(n)
    gross_exp = np.zeros(n)
    npos = np.zeros(n)
    contrib = np.zeros(K)
    w = np.zeros(K)  # weights held over the overnight into day d (set at close d-1)
    for d in range(1, n):
        # overnight segment into open d
        r_on = on[d]
        pnl_on = w * r_on
        g1 = 1.0 + pnl_on.sum()
        w_open = w * (1 + r_on) / g1
        # trade at open d: target from intraday active set of day d
        wt = target(idL[d], idS[d])
        tr = np.abs(wt - w_open).sum()
        r_id = idr[d]
        pnl_id = wt * r_id
        g2 = 1.0 + pnl_id.sum()
        w_close = wt * (1 + r_id) / g2
        # trade at close d: target from overnight active set of day d+1 (positions entered at close d)
        if d + 1 < n:
            wc = target(onL[d + 1], onS[d + 1])
        else:
            wc = np.zeros(K)
        tr += np.abs(wc - w_close).sum()
        long_on = np.clip(w, 0, None).sum()
        long_id = np.clip(wt, 0, None).sum()
        cash = 1.0 - 0.5 * (long_on + long_id)
        ret[d] = g1 * g2 - 1.0 + cash * rf[d]
        traded[d] = tr
        gross_exp[d] = np.abs(wt).sum()
        npos[d] = (wt != 0).sum()
        contrib += pnl_on + pnl_id
        w = wc
    return ret, traded, gross_exp, npos, contrib


def sharpe(x):
    sd = np.std(x, ddof=1)
    return float(np.mean(x) / sd * math.sqrt(ANN)) if sd > 0 else np.nan


def stationary_indices(n, B, mean_block, rng):
    p = 1.0 / mean_block
    restart = rng.random((B, n)) < p
    restart[:, 0] = True
    starts = rng.integers(0, n, size=(B, n))
    idx = np.empty((B, n), dtype=np.int32)
    idx[:, 0] = starts[:, 0]
    for t in range(1, n):
        idx[:, t] = np.where(restart[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def boot_stats(r, rf, spy, IDX):
    ex = r - rf
    sx = spy - rf
    E = ex[IDX]
    S = sx[IDX]
    sh = E.mean(1) / E.std(1, ddof=1) * math.sqrt(ANN)
    shs = S.mean(1) / S.std(1, ddof=1) * math.sqrt(ANN)
    diff = sh - shs
    obs = sharpe(ex)
    obsd = obs - sharpe(sx)
    B = len(IDX)
    p = (1 + np.sum((sh - obs) >= obs)) / (B + 1)
    pd_ = (1 + np.sum((diff - obsd) >= obsd)) / (B + 1)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"sharpe": obs, "sharpe_ci": q(sh), "p_sharpe": float(p),
            "sharpe_diff_spy": obsd, "sharpe_diff_ci": q(diff), "p_diff_spy": float(pd_)}


def bh(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m)
    run = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        run = min(run, p[i] * m / rank)
        q[i] = run
    return q


def perf(r, rf):
    yrs = len(r) / ANN
    eq = np.cumprod(1 + r)
    return {"cagr": float(eq[-1] ** (1 / yrs) - 1), "max_dd": float((eq / np.maximum.accumulate(eq) - 1).min()),
            "ann_excess": float(np.mean(r - rf) * ANN), "vol": float(np.std(r, ddof=1) * math.sqrt(ANN))}


def main():
    rng = np.random.default_rng(SEED)
    tick, cik, cal, P, spy_df, rf = load_all()
    K = len(tick)
    ev, n_raw = load_earnings(tick, cik)
    ev = reaction_days(ev, cal)
    tix = {t: i for i, t in enumerate(tick)}
    ev["j"] = ev.ticker.map(tix)
    align, align_ex = volume_alignment(ev, P["volume"], cal)
    e = build_events(ev, tick, cal, P, spy_df)
    AO, AC = P["adjopen"].values, P["adjclose"].values
    spy_c = spy_df["adjclose"].values
    spy_o = (spy_df["open"] * spy_df["adjclose"] / spy_df["close"]).values
    n = len(cal)
    dates = cal
    is_m = (dates >= IS_START) & (dates <= IS_END)
    oos_m = (dates >= OOS_START) & (dates <= OOS_END)
    # daily close-to-close SPY for benchmark comparison
    spy_cc = np.zeros(n)
    spy_cc[1:] = spy_c[1:] / spy_c[:-1] - 1

    e_is = e[(e.date >= IS_START) & (e.date <= IS_END)]
    e_oos = e[(e.date >= OOS_START) & (e.date <= OOS_END)]
    meta = {"n_tickers": K, "filings_raw_dedup_accession": int(n_raw), "events_after_5d_dedup": int(len(ev)),
            "events_with_features": int(len(e)), "events_is": int(len(e_is)), "events_oos": int(len(e_oos)),
            "timing_counts": {k: int(v) for k, v in ev.timing.value_counts().items()},
            "form_counts": {k: int(v) for k, v in ev.form.value_counts().items()},
            "acceptance_present": bool(ev.acc.notna().all()),
            "calendar": [str(cal[0].date()), str(cal[-1].date())],
            "oos_sessions": int(oos_m.sum()), "is_sessions": int(is_m.sum())}
    print(json.dumps(meta), flush=True)

    # SPY benchmark open-to-open is not needed; use close-to-close SPY buy&hold
    bench = {"spy": perf(spy_cc[oos_m], rf[oos_m]), "spy_sharpe": sharpe(spy_cc[oos_m] - rf[oos_m]),
             "tbill_cagr": float(np.prod(1 + rf[oos_m]) ** (ANN / oos_m.sum()) - 1)}
    IDX = stationary_indices(int(oos_m.sum()), N_BOOT, MEAN_BLOCK, np.random.default_rng(SEED + 1))
    sb = boot_stats(spy_cc[oos_m], rf[oos_m], spy_cc[oos_m], IDX)
    bench["spy_sharpe_ci"] = sb["sharpe_ci"]
    bench["spy_yearly"] = {int(y): float(np.prod(1 + spy_cc[(dates.year == y) & oos_m]) - 1) for y in range(2023, 2027)}

    S = signal_defs()
    F = fade_defs()
    sleeves = []
    for name, (kind, fn) in S.items():
        for H in HOLDS:
            sleeves.append((f"{name}|h{H}", name, kind, fn, H))
    for name, (kind, fn) in F.items():
        for H in (5, 20):
            sleeves.append((f"{name}|h{H}", name, kind, fn, H))

    results = {}
    store = {}
    for sid, name, kind, fn, H in sleeves:
        L_all, S_all = legs(e, kind, fn)
        pos = build_positions(L_all, S_all, n, "open1", H)
        ret, traded, gx, npos, contrib = simulate(pos, kind, AO, AC, rf, K)
        net = ret - traded * COST / 1e4
        net20 = ret - traded * STRESS / 1e4
        o = oos_m
        bs = boot_stats(net[o], rf[o], spy_cc[o], IDX)
        rec = {"sleeve": sid, "family": name, "kind": kind, "H": H,
               "n_events_long_is": int(((L_all.date >= IS_START) & (L_all.date <= IS_END)).sum()),
               "n_events_short_is": int(((S_all.date >= IS_START) & (S_all.date <= IS_END)).sum()),
               "n_events_long_oos": int(((L_all.date >= OOS_START) & (L_all.date <= OOS_END)).sum()),
               "n_events_short_oos": int(((S_all.date >= OOS_START) & (S_all.date <= OOS_END)).sum()),
               "is_sharpe_net10": sharpe((ret - traded * COST / 1e4)[is_m] - rf[is_m]),
               "oos": {**perf(net[o], rf[o]), **bs},
               "oos_gross_sharpe": sharpe(ret[o] - rf[o]),
               "oos_net20": {**perf(net20[o], rf[o]), "sharpe": sharpe(net20[o] - rf[o])},
               "avg_gross_exposure_oos": float(gx[o].mean()), "avg_positions_oos": float(npos[o].mean()),
               "turnover_oneway_per_year": float(traded[o].sum() / 2 / (o.sum() / ANN)),
               "yearly_oos": {int(y): float(np.prod(1 + net[(dates.year == y) & o]) - 1) for y in range(2023, 2027)}}
        ex0 = np.mean(ret[o] - rf[o])
        drag = np.mean(traded[o]) / 1e4
        rec["breakeven_bps_side"] = float(ex0 / drag) if drag > 0 else None
        # event studies
        for per, ee in (("is", e_is), ("oos", e_oos)):
            L, Sh = legs(ee, kind, fn)
            rec[f"event_{per}"] = event_study(L, Sh, kind, AO, AC, spy_o, spy_c, H, "open1", rng)
        L, Sh = legs(e_oos, kind, fn)
        rec["event_oos_close0_optimistic"] = event_study(L, Sh, kind, AO, AC, spy_o, spy_c, H, "close0", rng)
        rec["event_oos_open2"] = event_study(L, Sh, kind, AO, AC, spy_o, spy_c, H, "open2", rng)
        # optimistic close entry portfolio
        posc = build_positions(L_all, S_all, n, "close0", H)
        rc, tc, *_ = simulate(posc, kind, AO, AC, rf, K)
        rec["oos_close0_optimistic_sharpe"] = sharpe((rc - tc * COST / 1e4)[o] - rf[o])
        results[sid] = rec
        store[sid] = (L_all, S_all, kind, H, contrib, pos)
        print(sid, "IS %.2f OOS %.2f CI %s diff %.2f npos %.1f" % (rec["is_sharpe_net10"], bs["sharpe"], np.round(bs["sharpe_ci"], 2), bs["sharpe_diff_spy"], rec["avg_positions_oos"]), flush=True)

    ids = list(results)
    q = bh([results[s]["oos"]["p_sharpe"] for s in ids])
    qd = bh([results[s]["oos"]["p_diff_spy"] for s in ids])
    for s, a, b in zip(ids, q, qd):
        results[s]["bh_q_sharpe"] = float(a)
        results[s]["bh_q_diff_spy"] = float(b)

    # robustness for every sleeve: 20bp (above), t+2 open delay, ex-top-5 tickers
    for sid in ids:
        L_all, S_all, kind, H, contrib, pos = store[sid]
        pos2 = build_positions(L_all, S_all, n, "open2", H)
        r2, t2, *_ = simulate(pos2, kind, AO, AC, rf, K)
        n2 = r2 - t2 * COST / 1e4
        b2 = boot_stats(n2[oos_m], rf[oos_m], spy_cc[oos_m], IDX)
        results[sid]["oos_delay_open2"] = {"sharpe": b2["sharpe"], "sharpe_ci": b2["sharpe_ci"],
                                          "sharpe_diff_spy": b2["sharpe_diff_spy"], "sharpe_diff_ci": b2["sharpe_diff_ci"],
                                          "cagr": perf(n2[oos_m], rf[oos_m])["cagr"]}
        top5 = np.argsort(-contrib)[:5]
        rx, tx, *_ = simulate(pos, kind, AO, AC, rf, K, exclude=set(int(x) for x in top5))
        nx = rx - tx * COST / 1e4
        bx = boot_stats(nx[oos_m], rf[oos_m], spy_cc[oos_m], IDX)
        results[sid]["ex_top5"] = {"tickers": [tick[int(x)] for x in top5], "sharpe": bx["sharpe"], "sharpe_ci": bx["sharpe_ci"],
                                  "sharpe_diff_spy": bx["sharpe_diff_spy"], "sharpe_diff_ci": bx["sharpe_diff_ci"],
                                  "cagr": perf(nx[oos_m], rf[oos_m])["cagr"]}
        r = results[sid]
        lo = r["kind"] == "long"
        r["passes_primary"] = bool(r["oos"]["sharpe_ci"][0] > 0 and r["bh_q_sharpe"] < 0.05 and
                                  ((not lo) or (r["oos"]["sharpe_diff_ci"][0] > 0)))

    # unconditional drift baseline: all events, long, abnormal return (is PEAD present at all in large caps?)
    base = {}
    for per, ee in (("is", e_is), ("oos", e_oos)):
        for H in HOLDS:
            base[f"{per}_h{H}"] = event_study(ee, ee.iloc[:0], "long", AO, AC, spy_o, spy_c, H, "open1", rng)
    # EAR decile monotonicity: mean signed abnormal return by causal decile
    mono = {}
    for per, ee in (("is", e_is), ("oos", e_oos)):
        ee = ee[ee.pct.notna()]
        dec = np.minimum((ee.pct.values * 10).astype(int), 9)
        for H in (5, 20, 60):
            ar, ok = trade_returns(ee, AO, AC, spy_o, spy_c, H, "open1")
            mono[f"{per}_h{H}"] = {int(dd): {"n": int(((dec == dd) & ok).sum()), "mean_ar": float(np.mean(ar[(dec == dd) & ok]))} for dd in range(10)}

    out = {"meta": meta, "bench": bench, "alignment": align, "alignment_examples": align_ex,
           "spl120": spl120_coverage(tick), "baseline_all_events_long": base, "decile_monotonicity": mono,
           "sleeves": results, "n_sleeves": len(ids),
           "n_pass": int(sum(results[s]["passes_primary"] for s in ids))}
    OUT_JSON.write_text(json.dumps(out, indent=1, default=float))
    print("passes", out["n_pass"], "of", len(ids), flush=True)


if __name__ == "__main__":
    main()
