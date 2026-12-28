#!/usr/bin/env python3
"""Macro ETF calendar / trend falsification + hard resolution of the IWM overnight premium.

$0 offline study. Data: Yahoo Finance public chart JSON (daily OHLCV, adjclose, dividends)
for 19 liquid macro ETFs + BIL/SGOV/^IRX, FRED DGS3MO for the T-bill hurdle, and the
official Federal Reserve FOMC calendars (scheduled meetings only).
Cached (gzip) under data/spl117/ (gitignored).

Protocol
- In-sample (IS) 2010-01-04 .. 2020-12-31 (2009 = lookback warmup). Held-out OOS
  2021-01-04 .. 2026-12-24.
- Every position is decided with information available at the decision close (calendar
  rules are known in advance).
- Costs charged per side on traded notional.
- Sharpe = annualized mean daily excess return over DGS3MO / annualized stdev.
- 10-day circular block bootstrap, 2000 resamples, 95% CIs; centered-bootstrap one-sided
  p-values; Benjamini-Hochberg FDR across sleeves.
"""
from __future__ import annotations

import gzip
import html
import json
import math
import os
import re
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "spl117"
OLD = ROOT / "data" / "spl101"
OUT_JSON = CACHE / "results.json"

EQUITY = ["SPY", "QQQ", "IWM", "EFA", "EEM"]
RATES = ["TLT", "IEF", "SHY", "TIP"]
CREDIT = ["HYG", "LQD"]
COMMOD = ["GLD", "SLV", "DBC", "USO"]
FXREAL = ["UUP", "FXE", "FXY", "VNQ"]
MACRO = EQUITY + RATES + CREDIT + COMMOD + FXREAL
ALL_T = MACRO + ["BIL", "SGOV", "^IRX"]

START = "2009-01-01"
END = "2026-12-24"
IS_START = "2010-01-04"
IS_END = "2020-12-31"
OOS_START = "2021-01-04"
ANN = 252
N_BOOT = 2000
BLOCK = 10
SEED = 20261228
MARGIN_SPREAD = 0.015

# Scheduled FOMC decision dates (last day of each scheduled meeting), transcribed from
# federalreserve.gov/monetarypolicy/fomchistoricalYYYY.htm (2010-2020) and
# federalreserve.gov/monetarypolicy/fomccalendars.htm (2021-2026). Excluded: conference
# calls (2010-05-09, 2010-10-15, 2011-08-01, 2011-11-28), unscheduled 2020 meetings
# (2020-03-02, 2020-03-15), the cancelled 2020-03-17/18 meeting, and the 2025-08-22
# notation vote. The script re-parses the cached Fed pages and asserts equality.
FOMC = [
    "2010-01-27", "2010-03-16", "2010-04-28", "2010-06-23", "2010-08-10", "2010-09-21", "2010-11-03", "2010-12-14",
    "2011-01-26", "2011-03-15", "2011-04-27", "2011-06-22", "2011-08-09", "2011-09-21", "2011-11-02", "2011-12-13",
    "2012-01-25", "2012-03-13", "2012-04-25", "2012-06-20", "2012-08-01", "2012-09-13", "2012-10-24", "2012-12-12",
    "2013-01-30", "2013-03-20", "2013-05-01", "2013-06-19", "2013-07-31", "2013-09-18", "2013-10-30", "2013-12-18",
    "2014-01-29", "2014-03-19", "2014-04-30", "2014-06-18", "2014-07-30", "2014-09-17", "2014-10-29", "2014-12-17",
    "2015-01-28", "2015-03-18", "2015-04-29", "2015-06-17", "2015-07-29", "2015-09-17", "2015-10-28", "2015-12-16",
    "2016-01-27", "2016-03-16", "2016-04-27", "2016-06-15", "2016-07-27", "2016-09-21", "2016-11-02", "2016-12-14",
    "2017-02-01", "2017-03-15", "2017-05-03", "2017-06-14", "2017-07-26", "2017-09-20", "2017-11-01", "2017-12-13",
    "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13", "2018-08-01", "2018-09-26", "2018-11-08", "2018-12-19",
    "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19", "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
    "2020-01-29", "2020-04-29", "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05", "2020-12-16",
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
]

MONTHS = {m: i + 1 for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"])}
MON_ABBR = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6, "Jul": 7, "Aug": 8,
            "Sep": 9, "Sept": 9, "Oct": 10, "Nov": 11, "Dec": 12}


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return r.read()


def _page_text(p: Path) -> str:
    t = p.read_text(encoding="utf-8", errors="ignore")
    t = re.sub(r"<script.*?<\/script>|<style.*?</style>", "", t, flags=re.S)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    return re.sub(r"\s+", " ", t)


def _mon(s):
    return MONTHS.get(s) or MON_ABBR.get(s)


def verify_fomc_dates():
    """Re-parse cached official Fed pages; download if missing. Returns parsed dates."""
    CACHE.mkdir(parents=True, exist_ok=True)
    parsed = []
    excluded = []
    for y in range(2010, 2021):
        p = CACHE / ("fomc_hist_%d.html" % y)
        if not p.exists():
            p.write_bytes(_get("https://www.federalreserve.gov/monetarypolicy/fomchistorical%d.htm" % y))
            time.sleep(0.3)
        t = _page_text(p)
        pat = re.compile(r"([A-Z][a-z]+(?:/[A-Z][a-z]+)?) (\d{1,2})(?:-(\d{1,2}))?( \((unscheduled|cancelled)\))? (Meeting|Conference Call) - %d" % y)
        for m in pat.finditer(t):
            mons = m.group(1).split("/")
            d1 = int(m.group(2))
            d2 = int(m.group(3)) if m.group(3) else d1
            mon = _mon(mons[-1])
            dt = "%04d-%02d-%02d" % (y, mon, d2)
            flag = m.group(5)
            if m.group(6) == "Conference Call" or flag:
                excluded.append((dt, m.group(6) if not flag else flag))
            else:
                parsed.append(dt)
    p = CACHE / "fomc_cal.html"
    if not p.exists():
        p.write_bytes(_get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"))
    t = _page_text(p)
    for y in range(2021, 2027):
        i = t.find("%d FOMC Meetings" % y)
        j = t.find("* Meeting associated", i)
        seg = t[i:j]
        pat = re.compile(r"\b([A-Z][a-z]+(?:/[A-Z][a-z]+)?) (\d{1,2})(?:-(\d{1,2}))?(\*?)( \(notation vote\))?(?!\d)(?!,)")
        for m in pat.finditer(seg):
            mons = m.group(1).split("/")
            if _mon(mons[0]) is None:
                continue
            d1 = int(m.group(2))
            d2 = int(m.group(3)) if m.group(3) else d1
            dt = "%04d-%02d-%02d" % (y, _mon(mons[-1]), d2)
            if m.group(5):
                excluded.append((dt, "notation vote"))
            else:
                parsed.append(dt)
    parsed = sorted(set(parsed))
    ok = parsed == sorted(FOMC)
    return {"match": ok, "n_parsed": len(parsed), "n_hardcoded": len(FOMC),
            "only_parsed": sorted(set(parsed) - set(FOMC)), "only_hardcoded": sorted(set(FOMC) - set(parsed)),
            "excluded": excluded}


def load_yahoo(t):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / ("yahoo_" + t.replace("^", "") + ".json.gz")
    calls = 0
    if not f.exists():
        p1 = int(pd.Timestamp("2008-06-01", tz="UTC").timestamp())
        p2 = int(pd.Timestamp("2026-12-29", tz="UTC").timestamp())
        b = _get("https://query1.finance.yahoo.com/v8/finance/chart/" + t +
                 "?period1=%d&period2=%d&interval=1d&events=div%%2Csplit" % (p1, p2))
        f.write_bytes(gzip.compress(b, 9))
        calls = 1
        time.sleep(0.4)
    d = json.loads(gzip.decompress(f.read_bytes()))["chart"]["result"][0]
    q = d["indicators"]["quote"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None)
    df = pd.DataFrame({"open": q["open"], "close": q["close"],
                       "adjclose": d["indicators"]["adjclose"][0]["adjclose"]}, index=idx)
    df = df[~df.index.duplicated(keep="last")].dropna()
    df = df[(df.index >= START) & (df.index <= END)]
    df["adjopen"] = df["open"] * df["adjclose"] / df["close"]
    divs = d.get("events", {}).get("dividends", {})
    dv = pd.Series({pd.to_datetime(v["date"], unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None):
                    float(v["amount"]) for v in divs.values()}, dtype=float).sort_index()
    dv = dv[~dv.index.duplicated(keep="last")]
    return df, dv, calls


def load_all():
    frames, divs, calls = {}, {}, 0
    for t in ALL_T:
        df, dv, c = load_yahoo(t)
        frames[t] = df
        divs[t] = dv
        calls += c
    ff = CACHE / "DGS3MO.csv.gz"
    if ff.exists():
        tb = pd.read_csv(ff, na_values=["."])
    elif (OLD / "DGS3MO.csv").exists():
        tb = pd.read_csv(OLD / "DGS3MO.csv", na_values=["."])
    else:
        ff.write_bytes(gzip.compress(_get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO"), 9))
        tb = pd.read_csv(ff, na_values=["."])
        calls += 1
    tb.columns = ["date", "rate"]
    tb["date"] = pd.to_datetime(tb["date"])
    tb = tb.set_index("date")["rate"].astype(float).dropna()
    return frames, divs, tb, calls


class Panel:
    pass


def build_panel(frames, divs, tb):
    P = Panel()
    cal = frames["SPY"].index
    P.cal = cal
    P.adjc = pd.DataFrame({t: frames[t]["adjclose"].reindex(cal) for t in ALL_T})
    P.adjo = pd.DataFrame({t: frames[t]["adjopen"].reindex(cal) for t in ALL_T})
    P.close = pd.DataFrame({t: frames[t]["close"].reindex(cal) for t in ALL_T})
    P.missing = int(P.adjc[MACRO].isna().sum().sum())
    P.adjc = P.adjc.ffill()
    P.adjo = P.adjo.fillna(P.adjc)
    P.close = P.close.ffill()
    P.ret = P.adjc.pct_change()
    P.on = P.adjo / P.adjc.shift(1) - 1.0
    P.intr = P.adjc / P.adjo - 1.0
    chk = ((1 + P.on) * (1 + P.intr) - 1 - P.ret)[MACRO].abs().max().max()
    P.decomp_check = float(chk)
    y = tb.reindex(cal.union(tb.index)).ffill().reindex(cal)
    P.tb_yield = y
    P.rf = ((y.shift(1) / 100.0) / ANN).bfill()
    # dividend yield on ex-date relative to prior close (split-adjusted basis == raw basis here)
    D = {}
    for t in ALL_T:
        s = divs[t].reindex(cal).fillna(0.0)
        D[t] = s / P.close[t].shift(1)
    P.divy = pd.DataFrame(D)
    fomc = pd.to_datetime(FOMC)
    P.fomc = [d for d in fomc if d in cal]
    P.fomc_missing = [str(d.date()) for d in fomc if d not in cal]
    return P


# ----------------------------------------------------------------- stats helpers
def sharpe(r, rf):
    ex = (r - rf.reindex(r.index)).dropna()
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * math.sqrt(ANN)) if sd > 0 else float("nan")


def perf(r, rf, spy=None):
    r = r.dropna()
    rf_ = rf.reindex(r.index)
    ex = r - rf_
    n = len(r)
    yrs = n / ANN
    eq = (1 + r).cumprod()
    out = {
        "n_days": int(n),
        "cagr": float(eq.iloc[-1] ** (1 / yrs) - 1),
        "tbill_cagr": float((1 + rf_).prod() ** (1 / yrs) - 1),
        "vol": float(r.std(ddof=1) * math.sqrt(ANN)),
        "sharpe": sharpe(r, rf),
        "max_dd": float((eq / eq.cummax() - 1).min()),
    }
    out["excess_cagr_vs_tbill"] = out["cagr"] - out["tbill_cagr"]
    if spy is not None:
        s = spy.reindex(r.index)
        sx = s - rf_
        if sx.std() > 0 and ex.std() > 0:
            beta, alpha = np.polyfit(sx.values, ex.values, 1)
            out["alpha_vs_spy_ann"] = float(alpha * ANN)
            out["beta_vs_spy"] = float(beta)
        out["spy_sharpe"] = sharpe(s, rf)
        out["sharpe_minus_spy"] = out["sharpe"] - out["spy_sharpe"]
    return out


def block_indices(n, rng, block=BLOCK):
    nb = int(math.ceil(n / block))
    starts = rng.integers(0, n, size=nb)
    ii = (starts[:, None] + np.arange(block)[None, :]) % n
    return ii.ravel()[:n]


def _sh(e):
    sd = e.std(ddof=1)
    return e.mean() / sd * math.sqrt(ANN) if sd > 0 else np.nan


def boot_stats(r, rf, spy=None, seed=SEED, n_boot=N_BOOT):
    rng = np.random.default_rng(seed)
    idx = r.dropna().index
    ex = (r.reindex(idx) - rf.reindex(idx)).values
    n = len(idx)
    sx = (spy.reindex(idx) - rf.reindex(idx)).values if spy is not None else None
    obs = _sh(ex)
    sh, dm, dsh = [], [], []
    for _ in range(n_boot):
        ii = block_indices(n, rng)
        e = ex[ii]
        sh.append(_sh(e))
        dm.append(e.mean())
        if sx is not None:
            dsh.append(_sh(e) - _sh(sx[ii]))
    sh = np.array(sh)
    dm = np.array(dm)
    # centered bootstrap one-sided p-value for H0: mean excess <= 0
    p_mean = float((1 + np.sum((dm - ex.mean()) >= ex.mean())) / (n_boot + 1))
    out = {"sharpe_ci": [float(np.nanpercentile(sh, 2.5)), float(np.nanpercentile(sh, 97.5))],
           "ann_excess_ci": [float(np.percentile(dm, 2.5) * ANN), float(np.percentile(dm, 97.5) * ANN)],
           "p_excess_le_0": p_mean}
    if sx is not None:
        dsh = np.array(dsh)
        obs_d = obs - _sh(sx)
        out["sharpe_minus_spy_ci"] = [float(np.nanpercentile(dsh, 2.5)), float(np.nanpercentile(dsh, 97.5))]
        out["p_sharpe_le_spy"] = float((1 + np.sum((dsh - obs_d) >= obs_d)) / (n_boot + 1))
    return out


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q


def yearly(r):
    r = r.dropna()
    g = (1 + r).groupby(r.index.year).prod() - 1
    return {int(k): float(v) for k, v in g.items()}


def yearly_sharpe(r, rf):
    out = {}
    for y, g in r.dropna().groupby(r.dropna().index.year):
        out[int(y)] = sharpe(g, rf)
    return out


def seg(r, a, b):
    return r[(r.index >= a) & (r.index <= b)]


def month_pos(idx):
    m = idx.to_period("M")
    df = pd.DataFrame({"m": m}, index=idx)
    pos = df.groupby("m").cumcount() + 1          # 1 = first trading day
    cnt = df.groupby("m")["m"].transform("size")
    from_end = cnt - pos + 1                       # 1 = last trading day
    return pos.values, from_end.values


# ----------------------------------------------------------------- taxes
def after_tax_active(r, rate):
    """Daily-trading strategy: all gains short-term, netted and taxed each calendar year,
    losses carried forward. Returns terminal wealth multiple and after-tax CAGR."""
    r = r.dropna()
    w = 1.0
    carry = 0.0
    years = r.index.year
    for y in sorted(set(years)):
        w0 = w
        w = w * float((1 + r[years == y]).prod())
        gain = w - w0 + carry
        if gain > 0:
            w -= rate * gain
            carry = 0.0
        else:
            carry = gain
    yrs = len(r) / ANN
    return w, w ** (1 / yrs) - 1


def after_tax_buyhold(P, t, a, b, div_rate=0.15, ltcg=0.15):
    """Buy at close before first day of [a,b] (i.e. at prior close), hold, dividends taxed
    in the year received (not reinvested tax), liquidate at end and pay LTCG."""
    idx = P.cal
    mask = (idx >= a) & (idx <= b)
    days = idx[mask]
    prev_close = P.close[t].shift(1)
    shares = 1.0 / prev_close.loc[days[0]]
    basis = 1.0
    cash_div_after_tax = 0.0
    # dividends received, taxed yearly at div_rate; kept as cash (no reinvestment) -> conservative-neutral
    dv_cash = pd.Series(0.0, index=days)
    for d in days:
        dv_cash.loc[d] = shares * P.divy[t].loc[d] * prev_close.loc[d]
    for y in sorted(set(days.year)):
        cash_div_after_tax += dv_cash[days.year == y].sum() * (1 - div_rate)
    final = shares * P.close[t].loc[days[-1]]
    gain = final - basis
    final_at = final - ltcg * max(gain, 0.0) + cash_div_after_tax
    yrs = len(days) / ANN
    return final_at, final_at ** (1 / yrs) - 1


# ----------------------------------------------------------------- 1. overnight
def overnight_returns(P, t, bps_side, cash_mode):
    on = P.on[t].fillna(0.0)
    if cash_mode == "tbill_fullday":
        cash = P.rf
    elif cash_mode == "tbill_intraday_fraction":
        cash = P.rf * 6.5 / 24.0
    elif cash_mode == "zero":
        cash = 0.0 * P.rf
    else:
        raise ValueError(cash_mode)
    gross = (1 + on) * (1 + cash) - 1
    cost = 2.0 * bps_side / 1e4
    r = gross - cost
    r.iloc[0] = 0.0
    return r


def run_overnight(P):
    rf = P.rf
    spy = P.ret["SPY"]
    iwm = P.ret["IWM"]
    res = {"baseline_reproduction": {}, "grid": {}, "breakeven": {}, "yearly": {}, "decomp": {}}
    # reproduction of f14dfd8 on its window (OOS 2021-01-04..2026-12-24) with its convention
    for rt in (0, 1, 2, 5):
        r = overnight_returns(P, "IWM", rt / 2.0, "tbill_fullday")
        ro = seg(r, OOS_START, END)
        res["baseline_reproduction"]["rt_%dbp_per_day" % rt] = {
            "cagr": perf(ro, rf)["cagr"], "sharpe": sharpe(ro, rf)}
    grid_sides = [0, 0.5, 1, 1.5, 2, 3, 5]
    periods = {"IS_2010_2020": (IS_START, IS_END), "OOS_2021_2026": (OOS_START, END), "FULL_2010_2026": (IS_START, END)}
    for pname, (a, b) in periods.items():
        res["grid"][pname] = {}
        for cm in ("tbill_fullday", "tbill_intraday_fraction", "zero"):
            res["grid"][pname][cm] = {}
            for bs in grid_sides:
                r = overnight_returns(P, "IWM", bs, cm)
                rr = seg(r, a, b)
                p = perf(rr, rf, spy)
                row = dict(p)
                if pname != "FULL_2010_2026" or bs in (0, 1, 2):
                    bs_ = boot_stats(rr, rf, spy, n_boot=1000)
                    row["sharpe_ci"] = bs_["sharpe_ci"]
                    row["sharpe_minus_spy_ci"] = bs_["sharpe_minus_spy_ci"]
                for rate in (0.24, 0.32, 0.37):
                    row["aftertax_cagr_%d" % int(rate * 100)] = after_tax_active(rr, rate)[1]
                res["grid"][pname][cm][str(bs)] = row
        bench = {}
        for t in ("SPY", "IWM", "QQQ"):
            rr = seg(P.ret[t], a, b)
            pb = perf(rr, rf, spy)
            pb["sharpe_ci"] = boot_stats(rr, rf, n_boot=1000)["sharpe_ci"]
            w, c = after_tax_buyhold(P, t, a, b)
            pb["aftertax_cagr_bh_15"] = c
            # buy & hold but taxed as if liquidated never: pre-tax
            bench[t] = pb
        for t in ("BIL", "SGOV"):
            rr = seg(P.ret[t].dropna(), a, b)
            if len(rr) > 50:
                bench[t] = perf(rr, rf)
        bench["TBILL_DGS3MO"] = {"cagr": perf(seg(spy, a, b), rf)["tbill_cagr"]}
        res["grid"][pname]["benchmarks"] = bench

    # breakevens on OOS: bps/side where IWM overnight Sharpe == SPY Sharpe, and after-tax CAGR equal
    def find_be(fn, lo=0.0, hi=10.0):
        flo, fhi = fn(lo), fn(hi)
        if flo < 0:
            return None
        if fhi > 0:
            return float("inf")
        for _ in range(60):
            mid = (lo + hi) / 2
            if fn(mid) > 0:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    for pname, (a, b) in periods.items():
        res["breakeven"][pname] = {}
        for cm in ("tbill_fullday", "tbill_intraday_fraction", "zero"):
            spy_s = sharpe(seg(spy, a, b), rf)
            iwm_s = sharpe(seg(iwm, a, b), rf)
            be = {}
            be["sharpe_eq_spy"] = find_be(lambda x: sharpe(seg(overnight_returns(P, "IWM", x, cm), a, b), rf) - spy_s)
            be["sharpe_eq_iwm_bh"] = find_be(lambda x: sharpe(seg(overnight_returns(P, "IWM", x, cm), a, b), rf) - iwm_s)
            be["sharpe_eq_tbill"] = find_be(lambda x: sharpe(seg(overnight_returns(P, "IWM", x, cm), a, b), rf), hi=20)
            for rate in (0.24, 0.32, 0.37):
                spy_at = after_tax_buyhold(P, "SPY", a, b)[1]
                iwm_at = after_tax_buyhold(P, "IWM", a, b)[1]
                be["aftertax_cagr_eq_spy_st%d" % int(rate * 100)] = find_be(
                    lambda x: after_tax_active(seg(overnight_returns(P, "IWM", x, cm), a, b), rate)[1] - spy_at)
                be["aftertax_cagr_eq_iwm_bh_st%d" % int(rate * 100)] = find_be(
                    lambda x: after_tax_active(seg(overnight_returns(P, "IWM", x, cm), a, b), rate)[1] - iwm_at)
            spy_c = perf(seg(spy, a, b), rf)["cagr"]
            be["pretax_cagr_eq_spy"] = find_be(lambda x: perf(seg(overnight_returns(P, "IWM", x, cm), a, b), rf)["cagr"] - spy_c)
            res["breakeven"][pname][cm] = be

    # yearly OOS stability and full yearly
    for cm in ("tbill_fullday", "zero"):
        res["yearly"][cm] = {}
        for bs in (0, 1, 2, 3, 5):
            r = overnight_returns(P, "IWM", bs, cm)
            res["yearly"][cm][str(bs)] = {"strategy": yearly(seg(r, IS_START, END)),
                                         "strategy_sharpe": yearly_sharpe(seg(r, IS_START, END), rf)}
    res["yearly"]["SPY"] = yearly(seg(spy, IS_START, END))
    res["yearly"]["SPY_sharpe"] = yearly_sharpe(seg(spy, IS_START, END), rf)
    res["yearly"]["IWM"] = yearly(seg(iwm, IS_START, END))
    res["yearly"]["TBILL"] = yearly(seg(rf, IS_START, END))

    # overnight vs intraday decomposition, gross, by period
    for t in ("SPY", "QQQ", "IWM"):
        res["decomp"][t] = {}
        for pname, (a, b) in periods.items():
            res["decomp"][t][pname] = {
                "overnight_cum": float((1 + seg(P.on[t], a, b).fillna(0)).prod() - 1),
                "intraday_cum": float((1 + seg(P.intr[t], a, b).fillna(0)).prod() - 1),
                "close_to_close_cum": float((1 + seg(P.ret[t], a, b).fillna(0)).prod() - 1),
                "overnight_mean_bp": float(seg(P.on[t], a, b).mean() * 1e4),
                "intraday_mean_bp": float(seg(P.intr[t], a, b).mean() * 1e4),
            }
    # SPY/QQQ overnight for comparison at same cost grid, OOS
    res["other_overnight_oos"] = {}
    for t in ("SPY", "QQQ"):
        for cm in ("tbill_fullday", "zero"):
            for bs in (0, 1, 2, 3, 5):
                rr = seg(overnight_returns(P, t, bs, cm), OOS_START, END)
                res["other_overnight_oos"]["%s|%s|%s" % (t, cm, bs)] = {
                    "cagr": perf(rr, rf)["cagr"], "sharpe": sharpe(rr, rf)}
    # dividend capture: share of IWM overnight mean from ex-dividend days
    exd = P.divy["IWM"] > 0
    o = P.on["IWM"]
    res["iwm_exdiv"] = {"n_exdiv": int(exd[IS_START:].sum()),
                        "mean_on_exdiv_bp": float(o[exd & (o.index >= IS_START)].mean() * 1e4),
                        "mean_on_other_bp": float(o[~exd & (o.index >= IS_START)].mean() * 1e4)}
    return res


# ----------------------------------------------------------------- 2. pre-FOMC
def run_fomc(P):
    rf = P.rf
    cal = P.cal
    pos = {d: i for i, d in enumerate(cal)}
    fidx = [pos[d] for d in P.fomc]
    res = {"n_fomc": len(fidx), "n_fomc_is": sum(1 for d in P.fomc if d <= pd.Timestamp(IS_END)),
           "n_fomc_oos": sum(1 for d in P.fomc if d >= pd.Timestamp(OOS_START)),
           "fomc_not_trading_days": P.fomc_missing, "events": {}, "strategies": {}}
    windows = {
        # name: (entry, exit) offsets relative to announcement day index i; prices 'c' or 'o'
        "c2c_t-1_to_t": (("c", -1), ("c", 0)),
        "c2c_t-2_to_t": (("c", -2), ("c", 0)),
        "c2o_t-1_to_open_t": (("c", -1), ("o", 0)),
        "c2o_t-2_to_open_t": (("c", -2), ("o", 0)),
        "o2c_t": (("o", 0), ("c", 0)),
        "c2c_t_to_t+1_post": (("c", 0), ("c", 1)),
    }

    def wret(t, i, w):
        (pa, oa), (pb, ob) = w
        A = P.adjc[t].iloc[i + oa] if pa == "c" else P.adjo[t].iloc[i + oa]
        B = P.adjc[t].iloc[i + ob] if pb == "c" else P.adjo[t].iloc[i + ob]
        return B / A - 1

    rng = np.random.default_rng(SEED + 7)
    for t in ("SPY", "QQQ", "IWM", "TLT", "GLD"):
        for wn, w in windows.items():
            ev = []
            for d, i in zip(P.fomc, fidx):
                if i + min(w[0][1], 0) < 1 or i + max(w[1][1], 0) >= len(cal):
                    continue
                ev.append((d, wret(t, i, w)))
            ev = pd.Series({d: x for d, x in ev})
            # non-FOMC control: same window shape anchored on every trading day j that is not
            # within 1 day of a scheduled announcement
            span = w[1][1] - w[0][1]
            ctrl = []
            fset = set(fidx)
            for j in range(3, len(cal) - 2):
                if any((j + k) in fset for k in range(w[0][1] - 1, w[1][1] + 2)):
                    continue
                ctrl.append((cal[j], wret(t, j, w)))
            ctrl = pd.Series({d: x for d, x in ctrl})
            row = {}
            for pname, (a, b) in {"IS": (IS_START, IS_END), "OOS": (OOS_START, END)}.items():
                e = seg(ev, a, b)
                c = seg(ctrl, a, b)
                diff = e.mean() - c.mean()
                # Welch t
                se = math.sqrt(e.var(ddof=1) / len(e) + c.var(ddof=1) / len(c))
                tstat = diff / se if se > 0 else float("nan")
                # bootstrap CI of difference (resample events with replacement; controls in blocks)
                bd = []
                ev_v = e.values
                c_v = c.values
                for _ in range(2000):
                    be = rng.choice(ev_v, size=len(ev_v))
                    ii = block_indices(len(c_v), rng, 10)
                    bd.append(be.mean() - c_v[ii].mean())
                bd = np.array(bd)
                p_one = float((1 + np.sum((bd - diff) >= diff)) / 2001) if diff > 0 else float((1 + np.sum((bd - diff) <= diff)) / 2001)
                row[pname] = {"n_events": int(len(e)), "mean_fomc_bp": float(e.mean() * 1e4),
                              "mean_nonfomc_bp": float(c.mean() * 1e4), "diff_bp": float(diff * 1e4),
                              "t_welch": float(tstat), "hit_rate_fomc": float((e > 0).mean()),
                              "diff_ci_bp": [float(np.percentile(bd, 2.5) * 1e4), float(np.percentile(bd, 97.5) * 1e4)],
                              "p_one_sided_diff": p_one,
                              "sum_fomc_pct": float(e.sum() * 100)}
            row["by_year_mean_bp"] = {int(y): float(g.mean() * 1e4) for y, g in ev.groupby(ev.index.year)}
            row["by_year_n"] = {int(y): int(len(g)) for y, g in ev.groupby(ev.index.year)}
            res["events"]["%s|%s" % (t, wn)] = row

    # trading strategies: hold the asset only over the window, T-bills otherwise. Costs per side.
    def strat(t, wn, bps_side):
        w = windows[wn]
        (pa, oa), (pb, ob) = w
        r = rf.copy()
        traded = pd.Series(0.0, index=cal)
        held_days = pd.Series(False, index=cal)
        for i in fidx:
            if i + oa < 1 or i + ob >= len(cal):
                continue
            # accrue daily pieces from entry to exit
            if pa == "c" and pb == "c":
                for k in range(oa + 1, ob + 1):
                    r.iloc[i + k] = P.ret[t].iloc[i + k]
                    held_days.iloc[i + k] = True
            elif pa == "c" and pb == "o":
                for k in range(oa + 1, ob + 1):
                    if k < ob:
                        r.iloc[i + k] = P.ret[t].iloc[i + k]
                    else:
                        # last piece: overnight only, cash during that session -> rf already in r? replace
                        r.iloc[i + k] = P.on[t].iloc[i + k] + rf.iloc[i + k]
                    held_days.iloc[i + k] = True
            elif pa == "o" and pb == "c":
                r.iloc[i + ob] = P.intr[t].iloc[i + ob] + rf.iloc[i + ob] * 0  # intraday only, no cash yield intraday assumed 0
                held_days.iloc[i + ob] = True
            traded.iloc[i + ob] += 2.0
        return r - traded * bps_side / 1e4, held_days

    for t in ("SPY", "QQQ", "IWM", "TLT", "GLD"):
        for wn in ("c2c_t-1_to_t", "c2c_t-2_to_t", "c2o_t-1_to_open_t", "c2o_t-2_to_open_t"):
            for bs in (1, 2):
                r, held = strat(t, wn, bs)
                key = "%s|%s|%dbps_side" % (t, wn, bs)
                out = {}
                for pname, (a, b) in {"IS": (IS_START, IS_END), "OOS": (OOS_START, END)}.items():
                    rr = seg(r, a, b)
                    p = perf(rr, rf, P.ret["SPY"])
                    p.update(boot_stats(rr, rf, P.ret["SPY"], n_boot=1000))
                    p["pct_days_invested"] = float(seg(held, a, b).mean())
                    out[pname] = p
                out["yearly_oos"] = yearly(seg(r, OOS_START, END))
                res["strategies"][key] = out
    return res


# ----------------------------------------------------------------- 3. TOM
def run_tom(P):
    rf = P.rf
    cal = P.cal
    pos, from_end = month_pos(cal)
    res = {"rules": {}}
    rules = {}
    # classic TOM: returns on last trading day of month through 3rd trading day of next month
    rules["TOM_classic_last1_first3"] = {t: ((from_end <= 1) | (pos <= 3)) for t in ("SPY", "IWM", "QQQ")}
    rules["TOM_last1_first4"] = {t: ((from_end <= 1) | (pos <= 4)) for t in ("SPY", "IWM", "QQQ")}
    rules["MonthEnd_last3"] = {t: (from_end <= 3) for t in ("SPY", "IWM", "QQQ", "TLT", "IEF")}
    rules["MonthEnd_last5"] = {t: (from_end <= 5) for t in ("SPY", "IWM", "QQQ", "TLT", "IEF")}
    rules["MonthEnd_last4_incl"] = {t: (from_end <= 4) for t in ("TLT", "IEF")}
    for rn, d in rules.items():
        for t, flag in d.items():
            flag = pd.Series(flag, index=cal)
            # position for day k decided at close k-1: flag[k]
            for bs in (1, 2):
                hold = flag.astype(float)
                prev = hold.shift(1).fillna(0.0)
                traded = (hold - prev).abs()
                r = hold * P.ret[t].fillna(0) + (1 - hold) * rf - traded * bs / 1e4
                key = "%s|%s|%dbps_side" % (rn, t, bs)
                out = {}
                for pname, (a, b) in {"IS": (IS_START, IS_END), "OOS": (OOS_START, END)}.items():
                    rr = seg(r, a, b)
                    p = perf(rr, rf, P.ret["SPY"])
                    p.update(boot_stats(rr, rf, P.ret["SPY"], n_boot=1000))
                    p["pct_days_invested"] = float(seg(hold, a, b).mean())
                    out[pname] = p
                out["yearly_oos"] = yearly(seg(r, OOS_START, END))
                # day effect: mean excess return on window days vs other days
                ex = P.ret[t] - rf
                for pname, (a, b) in {"IS": (IS_START, IS_END), "OOS": (OOS_START, END)}.items():
                    e = seg(ex, a, b)
                    f = seg(flag, a, b)
                    out["day_effect_" + pname] = {"mean_window_bp": float(e[f].mean() * 1e4),
                                                  "mean_other_bp": float(e[~f].mean() * 1e4),
                                                  "n_window": int(f.sum())}
                res["rules"][key] = out
    # pre-registered month-end rebalancing rule (from f14dfd8 diagnostic): if SPY-TLT month-to-date
    # return through the close 4 trading days before month end is negative (equities lagged bonds),
    # hold SPY over the last 3 trading days; else T-bills.
    m = cal.to_period("M")
    sig = pd.Series(False, index=cal)
    rel = np.log(P.adjc["SPY"]) - np.log(P.adjc["TLT"])
    for per in m.unique():
        ii = np.where(m == per)[0]
        if len(ii) < 6 or ii[0] == 0:
            continue
        anchor = ii[0] - 1           # close of last trading day of previous month
        decide = ii[-4]              # close of the 4th-to-last trading day (before last 3)
        if rel.iloc[decide] - rel.iloc[anchor] < 0:
            sig.iloc[ii[-3:]] = True
    for bs in (1, 2):
        hold = sig.astype(float)
        traded = (hold - hold.shift(1).fillna(0)).abs()
        r = hold * P.ret["SPY"].fillna(0) + (1 - hold) * rf - traded * bs / 1e4
        out = {}
        for pname, (a, b) in {"IS": (IS_START, IS_END), "OOS": (OOS_START, END)}.items():
            rr = seg(r, a, b)
            p = perf(rr, rf, P.ret["SPY"])
            p.update(boot_stats(rr, rf, P.ret["SPY"], n_boot=1000))
            p["pct_days_invested"] = float(seg(hold, a, b).mean())
            out[pname] = p
        out["yearly_oos"] = yearly(seg(r, OOS_START, END))
        res["rules"]["RebalRule_SPYlagBonds_last3|SPY|%dbps_side" % bs] = out
    return res


# ----------------------------------------------------------------- 4. TSMOM
def ewma_vol(ret, com=60):
    return ret.ewm(com=com, min_periods=40).std() * math.sqrt(ANN)


def month_end_flags(idx):
    m = idx.to_period("M")
    return np.r_[m[1:] != m[:-1], True]


def weights_to_returns(W, ret, rf, borrow):
    W = W.fillna(0.0)
    Wl = W.shift(1).fillna(0.0)
    risky = (Wl * ret.fillna(0.0)).sum(axis=1)
    expo = Wl.sum(axis=1)
    gross_expo = Wl.abs().sum(axis=1)
    short_notional = (-Wl.clip(upper=0)).sum(axis=1)
    cash = 1.0 - expo
    fin = np.maximum(gross_expo - 1.0, 0.0) * MARGIN_SPREAD / ANN
    bor = short_notional * borrow / ANN
    gross = risky + cash * rf - fin - bor
    traded = (W - W.shift(1).fillna(0.0)).abs().sum(axis=1)  # trades at close t
    return gross, traded


def tsmom_weights(P, assets, lookbacks, mode, port_target=0.10, asset_cap=None):
    ret = P.ret[assets]
    rf = P.rf
    vol = ewma_vol(ret)
    sigs = []
    for lb in lookbacks:
        past = P.adjc[assets] / P.adjc[assets].shift(lb) - 1.0
        ex_past = past.sub(rf.rolling(lb).sum(), axis=0)
        sigs.append(np.sign(ex_past))
    sig = sum(sigs) / len(sigs)
    if mode == "LC":
        sig = sig.clip(lower=0)
    n = len(assets)
    raw = sig * (0.40 / vol) / n
    if asset_cap is not None:
        raw = raw.clip(-asset_cap, asset_cap)
    ok = vol.notna().all(axis=1) & sig.notna().all(axis=1)
    raw = raw.where(ok, 0.0)
    # causal portfolio vol scaling: realized vol of raw portfolio over trailing 63 days, through t
    praw = (raw.shift(1) * ret.fillna(0)).sum(axis=1)
    pvol = praw.rolling(63, min_periods=40).std() * math.sqrt(ANN)
    scale = (port_target / pvol).clip(upper=5.0)
    W = raw.mul(scale, axis=0)
    flag = pd.Series(month_end_flags(P.cal), index=P.cal)
    W = W.where(flag & ok & scale.notna(), np.nan).ffill().fillna(0.0)
    return W


def rp_weights(P, assets, trend_filter=False, port_target=0.10):
    ret = P.ret[assets]
    vol = ewma_vol(ret)
    inv = 1.0 / vol
    if trend_filter:
        past = P.adjc[assets] / P.adjc[assets].shift(252) - 1.0
        ex_past = past.sub(P.rf.rolling(252).sum(), axis=0)
        inv = inv.where(ex_past > 0, 0.0)
    raw = inv.div(inv.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0) if not trend_filter else inv.div((1.0 / vol).sum(axis=1), axis=0)
    ok = vol.notna().all(axis=1)
    raw = raw.where(ok, 0.0)
    praw = (raw.shift(1) * ret.fillna(0)).sum(axis=1)
    pvol = praw.rolling(63, min_periods=40).std() * math.sqrt(ANN)
    scale = (port_target / pvol).clip(upper=3.0)
    W = raw.mul(scale, axis=0)
    flag = pd.Series(month_end_flags(P.cal), index=P.cal)
    W = W.where(flag & ok & scale.notna(), np.nan).ffill().fillna(0.0)
    return W


def fixed_weights(P, wdict):
    W = pd.DataFrame(0.0, index=P.cal, columns=MACRO)
    for k, v in wdict.items():
        W[k] = v
    flag = pd.Series(month_end_flags(P.cal), index=P.cal)
    # monthly rebalanced constant weights
    return W


def run_tsmom(P):
    rf = P.rf
    ret = P.ret[MACRO]
    res = {"sleeves": {}, "series": {}}
    sleeves = {}
    lbs = {"1m": [21], "3m": [63], "6m": [126], "12m": [252], "blend_1_3_12m": [21, 63, 252]}
    for lbn, lb in lbs.items():
        for mode in ("LS", "LC"):
            for borrow in ((0.005, 0.010) if mode == "LS" else (0.0,)):
                W = tsmom_weights(P, MACRO, lb, mode)
                g, tr = weights_to_returns(W, ret, rf, borrow)
                name = "TSMOM_%s_%s" % (lbn, mode) + ("_borrow%dbp" % int(borrow * 1e4) if mode == "LS" else "")
                sleeves[name] = (g, tr, W)
    # risk parity and trend filtered RP
    for tf in (False, True):
        W = rp_weights(P, MACRO, trend_filter=tf)
        g, tr = weights_to_returns(W, ret, rf, 0.0)
        sleeves["RiskParity_all19" + ("_trend12m" if tf else "")] = (g, tr, W)
    # 60/40 and trend-filtered 60/40
    W = pd.DataFrame(0.0, index=P.cal, columns=MACRO)
    W["SPY"] = 0.6
    W["IEF"] = 0.4
    flag = pd.Series(month_end_flags(P.cal), index=P.cal)
    Wm = W.where(flag, np.nan).ffill().fillna(0.0)
    g, tr = weights_to_returns(Wm, ret, rf, 0.0)
    sleeves["60_40_SPY_IEF"] = (g, tr, Wm)
    past_s = P.adjc[["SPY", "IEF"]] / P.adjc[["SPY", "IEF"]].shift(252) - 1.0
    ex_s = past_s.sub(rf.rolling(252).sum(), axis=0)
    Wt = W.copy()
    Wt["SPY"] = np.where(ex_s["SPY"] > 0, 0.6, 0.0)
    Wt["IEF"] = np.where(ex_s["IEF"] > 0, 0.4, 0.0)
    Wt = Wt.where(ex_s.notna().all(axis=1), 0.0)
    Wt = Wt.where(flag, np.nan).ffill().fillna(0.0)
    g, tr = weights_to_returns(Wt, ret, rf, 0.0)
    sleeves["60_40_trend12m_filtered"] = (g, tr, Wt)

    for name, (g, tr, W) in sleeves.items():
        out = {}
        for bs in (1, 2, 5):
            r = g - tr * bs / 1e4
            for pname, (a, b) in {"IS": (IS_START, IS_END), "OOS": (OOS_START, END)}.items():
                rr = seg(r, a, b)
                p = perf(rr, rf, P.ret["SPY"])
                if bs == 2:
                    p.update(boot_stats(rr, rf, P.ret["SPY"], n_boot=1000))
                    Wl = W.shift(1).fillna(0)
                    p["avg_gross_exposure"] = float(seg(Wl.abs().sum(axis=1), a, b).mean())
                    p["avg_net_exposure"] = float(seg(Wl.sum(axis=1), a, b).mean())
                    p["ann_turnover_oneway"] = float(seg(tr, a, b).sum() / (len(rr) / ANN) / 2)
                out["%s_%dbps_side" % (pname, bs)] = p
            if bs == 2:
                out["yearly_oos"] = yearly(seg(r, OOS_START, END))
                out["yearly_oos_sharpe"] = yearly_sharpe(seg(r, OOS_START, END), rf)
                out["yearly_full"] = yearly(seg(r, IS_START, END))
        res["sleeves"][name] = out
    return res


def main():
    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    ver = verify_fomc_dates()
    print("FOMC verification:", json.dumps(ver, default=str))
    frames, divs, tb, calls = load_all()
    P = build_panel(frames, divs, tb)
    print("panel", P.cal[0].date(), P.cal[-1].date(), len(P.cal), "missing", P.missing, "decomp", P.decomp_check)
    results = {"fomc_verification": ver, "download_calls": calls,
               "panel": {"start": str(P.cal[0].date()), "end": str(P.cal[-1].date()), "n": len(P.cal),
                         "missing_macro_cells": P.missing, "decomp_check": P.decomp_check,
                         "tbill_last_date": str(tb.index[-1].date())}}
    results["overnight"] = run_overnight(P)
    print("overnight done", round(time.time() - t0, 1))
    results["fomc"] = run_fomc(P)
    print("fomc done", round(time.time() - t0, 1))
    results["tom"] = run_tom(P)
    print("tom done", round(time.time() - t0, 1))
    results["tsmom"] = run_tsmom(P)
    print("tsmom done", round(time.time() - t0, 1))

    # BH FDR across macro sleeves (FOMC strategies, TOM rules, TSMOM sleeves) at 2 bp/side where
    # available, else 1 bp/side, OOS: p for excess over T-bill <= 0 and p for Sharpe <= SPY Sharpe.
    fam = []
    for k, v in results["fomc"]["strategies"].items():
        if k.endswith("2bps_side"):
            fam.append(("FOMC|" + k, v["OOS"]))
    for k, v in results["tom"]["rules"].items():
        if k.endswith("2bps_side"):
            fam.append(("TOM|" + k, v["OOS"]))
    for k, v in results["tsmom"]["sleeves"].items():
        fam.append(("TREND|" + k, v["OOS_2bps_side"]))
    p1 = [v["p_excess_le_0"] for _, v in fam]
    p2 = [v["p_sharpe_le_spy"] for _, v in fam]
    q1 = bh_fdr(p1)
    q2 = bh_fdr(p2)
    results["fdr"] = {"n_tests": len(fam), "tests": [
        {"sleeve": k, "oos_sharpe": v["sharpe"], "oos_excess_cagr": v["excess_cagr_vs_tbill"],
         "sharpe_minus_spy": v.get("sharpe_minus_spy"), "p_excess_le_0": a, "q_excess": float(qa),
         "p_sharpe_le_spy": b, "q_sharpe_vs_spy": float(qb)}
        for (k, v), a, qa, b, qb in zip(fam, p1, q1, p2, q2)]}
    OUT_JSON.write_text(json.dumps(results, indent=1, default=str))
    print("wrote", OUT_JSON, "elapsed", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
