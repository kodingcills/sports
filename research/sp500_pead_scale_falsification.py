#!/usr/bin/env python3
"""Scale 5-day long-short PEAD to the full S&P 500: falsification (2016-2026, OOS 2021-2026).

$0 offline study. Follows the earlier S&P 100 PEAD protocol (research/equity_pead_reversal_falsification.py)
and adds: full S&P 500 universe (dual-class listings deduplicated), 10% per-name position caps,
10-day holds, deciles, volume-surge confirmation, sector-neutral ranking, ex-S&P-100 slice.

Data (cached under data/spl106/, reusing data/spl105/ and data/spl101/, all gitignored):
- Wikipedia "List of S&P 500 companies" (current list => survivorship bias), 503 listings,
  500 issuers after dropping GOOG, FOX, NWS.
- Yahoo Finance public chart JSON daily OHLCV + adjusted close, 2015-06 .. 2026-12.
- SEC EDGAR submissions JSON: acceptance timestamps of 8-K Item 2.02 filings.
- FRED DGS3MO.

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/sp500_pead_scale_falsification.py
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
C = ROOT / "data" / "spl106"
OLD = ROOT / "data" / "spl105"
OUT_JSON = C / "results.json"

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
CAP = 0.10
N_PLACEBO = 300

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
    if not res:
        return None
    d = res[0]
    if "timestamp" not in d:
        return None
    q = d["indicators"]["quote"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    df = pd.DataFrame({"open": q["open"], "close": q["close"], "volume": q["volume"],
                       "adjclose": d["indicators"]["adjclose"][0]["adjclose"]}, index=idx)
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["open", "close", "adjclose"])
    df = df[(df.index >= START) & (df.index <= END)]
    df = df[(df["close"] > 0) & (df["open"] > 0)]
    # Spin-off adjustment artifact: Yahoo records the DHR/Fortive spin-off (2016-07-05) as a
    # 1319:1000 "split" in adjclose, creating a fake +61% adjusted return while the close rose 3.6%.
    # Rescale the pre-spin adjusted history so the adjusted return equals the close-to-close return.
    if t == "DHR":
        d0 = pd.Timestamp("2016-07-05")
        if d0 in df.index:
            i0 = df.index.get_loc(d0)
            if i0 > 0:
                pre, post = df.index[i0 - 1], d0
                f_pre = df.at[pre, "adjclose"] / df.at[pre, "close"]
                f_post = df.at[post, "adjclose"] / df.at[post, "close"]
                df.loc[df.index < d0, "adjclose"] *= f_post / f_pre
    df["adjopen"] = df["open"] * df["adjclose"] / df["close"]
    return df


def load_all():
    uni = json.loads((C / "universe.json").read_text())
    sector = {u["ticker"].replace(".", "-"): u["sector"] for u in uni}
    cik = {u["ticker"].replace(".", "-"): u["cik"] for u in uni}
    spy_df = load_yahoo("SPY")
    cal = spy_df.index
    tick, missing, frames = [], [], {}
    for t in sector:
        df = load_yahoo(t)
        if df is None or len(df) < 30:
            missing.append(t)
            continue
        tick.append(t)
        frames[t] = df
    adjc = pd.DataFrame({t: frames[t]["adjclose"].reindex(cal) for t in tick})
    adjo = pd.DataFrame({t: frames[t]["adjopen"].reindex(cal) for t in tick})
    vol = pd.DataFrame({t: frames[t]["volume"].reindex(cal) for t in tick})
    holes = 0
    for t in tick:
        s = adjc[t]
        holes += int(s.loc[s.first_valid_index():s.last_valid_index()].isna().sum())
    # split / bad-print screen: flag |daily adj return| > 60%
    rr = adjc.pct_change(fill_method=None)
    extreme = [(t, str(d.date()), float(v)) for t in tick for d, v in rr[t][rr[t].abs() > 0.6].items()]
    spy = spy_df["adjclose"]
    tb = pd.read_csv(ROOT / "data" / "spl101" / "DGS3MO.csv", na_values=["."])
    tb.columns = ["date", "rate"]
    tb["date"] = pd.to_datetime(tb["date"])
    tb = tb.set_index("date")["rate"].astype(float).sort_index() / 100.0
    rf = tb.reindex(cal.union(tb.index)).ffill().reindex(cal).shift(1).bfill() / ANN
    return tick, sector, cik, cal, adjc, adjo, vol, spy, rf, holes, missing, extreme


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
                if fm in ("8-K", "8-K/A") and "2.02" in (b["items"][i] or "") and b["filingDate"][i] >= "2015-06-01":
                    rows.append((t, fm, b["acceptanceDateTime"][i]))

    seen = set()
    for d_ in (C, OLD):
        for f in glob.glob(str(d_ / "sec_[0-9]*.json")):
            name = Path(f).name
            if name in seen:
                continue
            seen.add(name)
            d, blocks = _blocks(f)
            t = cik2t.get(int(d["cik"]))
            if t is not None:
                add(blocks, t)
    preds_used = {}
    for t, preds in PREDECESSORS.items():
        if t not in tick:
            continue
        for c in preds:
            f = find("secpred_" + c + ".json") or find("sec_" + c + ".json")
            if f is None:
                continue
            _, blocks = _blocks(f)
            add(blocks, t)
            preds_used[t] = c
    ev = pd.DataFrame(rows, columns=["ticker", "form", "acc"]).drop_duplicates(["ticker", "acc"])
    ev = ev[ev["ticker"].isin(tick)]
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
    ev = ev.loc[keep].reset_index(drop=True)
    return ev, n_raw, preds_used


def reaction_days(ev, cal):
    out, timing = [], []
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
            t = pos + 1 if is_trading else pos
            timing.append("AMC" if is_trading else "nontrading_day")
        out.append(t if t < len(cal) else -1)
    ev = ev.copy()
    ev["t_idx"] = out
    ev["timing"] = timing
    return ev[ev["t_idx"] >= 0].reset_index(drop=True)


# ------------------------------------------------------------------ metrics
def _sharpe(e):
    sd = e.std(ddof=1)
    return e.mean() / sd * math.sqrt(ANN) if sd > 0 else np.nan


def perf(r, rf, spy):
    r = r.dropna()
    rf_ = rf.reindex(r.index)
    ex = r - rf_
    n = len(r)
    yrs = n / ANN
    cagr = float((1 + r).prod() ** (1 / yrs) - 1)
    sharpe = float(_sharpe(ex))
    eq = (1 + r).cumprod()
    mdd = float((eq / eq.cummax() - 1).min())
    s = spy.reindex(r.index)
    sx = s - rf_
    beta, alpha = np.polyfit(sx.values, ex.values, 1)
    return {"n_days": n, "cagr": cagr, "tbill_cagr": float((1 + rf_).prod() ** (1 / yrs) - 1),
            "excess_cagr_vs_tbill": cagr - float((1 + rf_).prod() ** (1 / yrs) - 1),
            "vol": float(r.std(ddof=1) * math.sqrt(ANN)), "sharpe": sharpe, "max_dd": mdd,
            "alpha_vs_spy_ann": float(alpha * ANN), "beta_vs_spy": float(beta)}


def block_indices(n, rng):
    nb = int(math.ceil(n / BLOCK))
    starts = rng.integers(0, n, size=nb)
    ii = (starts[:, None] + np.arange(BLOCK)[None, :]) % n
    return ii.ravel()[:n]


def boot_ci(r, rf, spy, seed=SEED):
    rng = np.random.default_rng(seed)
    rv = r.values
    ex = (r - rf.reindex(r.index)).values
    sx = (spy.reindex(r.index) - rf.reindex(r.index)).values
    n = len(ex)
    sh, al, cg = [], [], []
    yrs = n / ANN
    for _ in range(N_BOOT):
        ii = block_indices(n, rng)
        e, s = ex[ii], sx[ii]
        sh.append(_sharpe(e))
        b, a = np.polyfit(s, e, 1)
        al.append(a * ANN)
        cg.append(np.prod(1 + rv[ii]) ** (1 / yrs) - 1)
    q = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    return {"sharpe_ci": q(sh), "alpha_ci": q(al), "cagr_ci": q(cg)}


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


def concentration(net, rf, mask):
    x = (net - rf)[mask]
    tot = x.sum()
    return {"top10_days_share_of_excess": float(x.nlargest(10).sum() / tot) if tot != 0 else None,
            "top10_days": {str(d.date()): float(v) for d, v in x.nlargest(10).items()},
            "sharpe_ex_2025": float(_sharpe(x[x.index.year != 2025])),
            "ann_excess_ex_2025": float(x[x.index.year != 2025].mean() * ANN)}


# ------------------------------------------------------------------ simulator (identical accounting to the earlier S&P 100 study)
def simulate(cal, RET, INTRA, OVERNIGHT, rf, WC, WO=None):
    """WC[i]: target weights set at close of day i. WO[i] (optional): weights switched to at open of day i (nan row = no switch)."""
    n, k = RET.shape
    w = np.zeros(k)
    gross = np.zeros(n)
    traded = np.zeros(n)
    for i in range(1, n):
        r_cc = RET[i]
        tr = 0.0
        wo = None
        if WO is not None and not np.isnan(WO[i, 0]):
            wo = WO[i]
        if wo is None:
            rp = np.nansum(w * r_cc)
            g = 1.0 + rp
            w_end = w * (1.0 + np.nan_to_num(r_cc)) / g if g != 0 else w
            short_days = np.clip(-w, 0, None).sum()
            cash = 1.0 - w.sum()
        else:
            ron = np.nansum(w * OVERNIGHT[i])
            g1 = 1.0 + ron
            w_open_drift = w * (1.0 + np.nan_to_num(OVERNIGHT[i])) / g1
            tr += np.abs(wo - w_open_drift).sum()
            rid = np.nansum(wo * INTRA[i])
            g2 = 1.0 + rid
            w_end = wo * (1.0 + np.nan_to_num(INTRA[i])) / g2
            rp = g1 * g2 - 1.0
            short_days = 0.5 * (np.clip(-w, 0, None).sum() + np.clip(-wo, 0, None).sum())
            cash = 1.0 - 0.5 * (w.sum() + wo.sum())
        gross[i] = rp + cash * rf.iloc[i] - short_days * SHORT_BORROW / ANN
        wt = WC[i]
        tr += np.abs(wt - w_end).sum()
        w = wt.copy()
        traded[i] = tr
    return pd.Series(gross, index=cal), pd.Series(traded, index=cal)


# ------------------------------------------------------------------ events
def build_events(ev, cal, adjc, spy, vol, tick, sector):
    C_ = adjc[tick].values
    V = vol[tick].values
    S = spy.values
    tindex = {t: j for j, t in enumerate(tick)}
    # prior 20-session average volume (excluding day t)
    Vavg = pd.DataFrame(V).shift(1).rolling(20, min_periods=15).mean().values
    recs = []
    for _, r in ev.iterrows():
        t = int(r["t_idx"])
        j = tindex[r["ticker"]]
        if t < 1 or t >= len(cal):
            continue
        if not (np.isfinite(C_[t, j]) and np.isfinite(C_[t - 1, j])):
            continue
        react = (C_[t, j] / C_[t - 1, j] - 1.0) - (S[t] / S[t - 1] - 1.0)
        vr = V[t, j] / Vavg[t, j] if np.isfinite(Vavg[t, j]) and Vavg[t, j] > 0 else np.nan
        recs.append({"ticker": r["ticker"], "j": j, "t": t, "date": cal[t], "react": react,
                     "timing": r["timing"], "volratio": vr, "sector": sector[r["ticker"]]})
    return pd.DataFrame(recs).sort_values(["t", "ticker"]).reset_index(drop=True)


def causal_pct(E, group=None, min_ref=50):
    pct = np.full(len(E), np.nan)
    dates = E["date"].values
    rv = E["react"].values
    grp = E[group].values if group else None
    for k in range(len(E)):
        lo = dates[k] - np.timedelta64(365, "D")
        m = (dates > lo) & (dates <= dates[k])
        m[k + 1:] = False
        if grp is not None:
            m &= grp == grp[k]
        ref = rv[m]
        if len(ref) >= min_ref:
            pct[k] = (np.sum(ref < rv[k]) + 0.5 * np.sum(ref == rv[k])) / len(ref)
    return pct


def buckets(pct, q):
    b = np.where(pct > 1 - q, "top", np.where(pct <= q, "bottom", "mid"))
    b = np.where(np.isnan(pct), "na", b)
    return b


# ------------------------------------------------------------------ schedule
def schedules(E, bucket, n, k, hold, entry):
    """Return side matrices: SC[i, j] side held from close i; SO[i, j] side held during intraday of i (open entries)."""
    by_t = {}
    for t, j, b in zip(E["t"].values, E["j"].values, bucket):
        if b not in ("top", "bottom"):
            continue
        by_t.setdefault(int(t), []).append((int(j), 1.0 if b == "top" else -1.0))
    SC = np.zeros((n, k))
    SO = np.zeros((n, k))
    live = {}
    for i in range(n):
        if entry == "open_t1":
            for j, side in by_t.get(i - 1, []):
                live[j] = [side, (i - 1) + hold]
        for j in list(live):
            if live[j][1] < i:
                del live[j]
        if entry == "close_t":
            for j, side in by_t.get(i, []):
                live[j] = [side, i + hold]
        elif entry == "close_t1":
            for j, side in by_t.get(i - 1, []):
                live[j] = [side, (i - 1) + 1 + hold]
        for j, v in live.items():
            SC[i, j] = v[0]
        if entry == "open_t1":
            SO[i] = SC[i]
    return SC, SO, by_t


def weights_from_sides(S, cap):
    W = np.zeros_like(S)
    L = S > 0
    Sh = S < 0
    nl = L.sum(axis=1)
    ns = Sh.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        wl = np.where(nl > 0, 1.0 / np.maximum(nl, 1), 0.0)
        ws = np.where(ns > 0, 1.0 / np.maximum(ns, 1), 0.0)
    if cap is not None:
        wl = np.minimum(wl, cap)
        ws = np.minimum(ws, cap)
    W[L] = np.repeat(wl, L.sum(axis=1))
    W[Sh] = -np.repeat(ws, Sh.sum(axis=1))
    return W


def run_variant(E, bucket, cal, k, RET, INTRA, OVERNIGHT, rf, hold, entry, cap):
    n = len(cal)
    SC, SO, by_t = schedules(E, bucket, n, k, hold, entry)
    WC = weights_from_sides(SC, cap)
    WO = None
    if entry == "open_t1":
        WO = weights_from_sides(SO, cap)
        for i in range(n):
            if (i - 1) not in by_t:
                WO[i, :] = np.nan
    g, tr = simulate(cal, RET, INTRA, OVERNIGHT, rf, WC, WO)
    npos = pd.Series((SC != 0).sum(axis=1), index=cal)
    nl = pd.Series((SC > 0).sum(axis=1), index=cal)
    ns = pd.Series((SC < 0).sum(axis=1), index=cal)
    gross_expo = pd.Series(np.abs(WC).sum(axis=1), index=cal)
    return g, tr, {"npos": npos, "nl": nl, "ns": ns, "gross_expo": gross_expo}


def summarize(g, tr, info, rf, spy_ret, mask_is, mask_oos, boot=True):
    net = net_of(g, tr, RT_BPS)
    out = {}
    for lab, m in (("IS", mask_is), ("OOS", mask_oos)):
        p = perf(net[m], rf, spy_ret)
        if boot:
            p.update(boot_ci(net[m], rf, spy_ret))
        p["yearly"] = yearly(net[m])
        out[lab] = p
    out["IS_sharpe_gross"] = float(_sharpe((g - rf)[mask_is]))
    for bp in (5.0, 15.0):
        out["OOS_%dbp" % bp] = perf(net_of(g, tr, bp)[mask_oos], rf, spy_ret)
    out["OOS_0bp"] = perf(g[mask_oos], rf, spy_ret)
    out["breakeven_rt_bps_oos"] = breakeven_rt_bps(g, tr, rf, mask_oos)
    yrs = mask_oos.sum() / ANN
    out["turnover_oneway_oos"] = float(tr[mask_oos].sum() / yrs / 2.0)
    out["OOS_concentration"] = concentration(net, rf, mask_oos)
    npos = info["npos"][mask_oos]
    out["avg_positions_oos"] = float(npos.mean())
    out["median_positions_oos"] = float(npos.median())
    out["avg_long_oos"] = float(info["nl"][mask_oos].mean())
    out["avg_short_oos"] = float(info["ns"][mask_oos].mean())
    out["frac_days_lt10_either_side_oos"] = float(((info["nl"][mask_oos] < 10) | (info["ns"][mask_oos] < 10)).mean())
    out["avg_gross_exposure_oos"] = float(info["gross_expo"][mask_oos].mean())
    out["frac_days_invested_oos"] = float((npos > 0).mean())
    return out


def main():
    t0 = time.time()
    tick, sector, cik, cal, adjc, adjo, vol, spy, rf, holes, missing, extreme = load_all()
    ev, n_raw, preds_used = load_earnings(tick, cik)
    ev = reaction_days(ev, cal)
    k = len(tick)
    C_ = adjc[tick]
    O_ = adjo[tick]
    RET = C_.pct_change(fill_method=None).values
    OVERNIGHT = (O_ / C_.shift(1) - 1.0).values
    INTRA = (C_ / O_ - 1.0).values
    spy_ret = spy.pct_change(fill_method=None)
    ew = pd.Series(np.nanmean(RET, axis=1), index=cal)
    mask_is = (cal >= IS_START) & (cal <= IS_END)
    mask_oos = cal >= OOS_START

    E = build_events(ev, cal, adjc, spy, vol, tick, sector)
    sp100 = set(u["ticker"].replace(".", "-") for u in json.loads((OLD / "universe.json").read_text()))
    E["in_sp100"] = E["ticker"].isin(sp100)
    E["pct_all"] = causal_pct(E)
    Esec = E.copy()
    E["pct_sector"] = causal_pct(Esec, group="sector", min_ref=30)
    Ex = E[~E["in_sp100"]].reset_index(drop=True)
    Ex["pct_ex"] = causal_pct(Ex)

    per_ticker = E[E.date >= "2016-01-01"].groupby("ticker").size()
    results = {"meta": {
        "n_issuers_list": len(sector), "n_tickers_with_prices": k, "missing_prices": missing,
        "price_holes_inside_listing": holes, "extreme_daily_returns": extreme,
        "late_listings": {t: str(C_[t].first_valid_index().date()) for t in tick if C_[t].first_valid_index() > cal[5]},
        "calendar_start": str(cal[0].date()), "calendar_end": str(cal[-1].date()),
        "earnings_filings_raw": n_raw, "events_with_prices": int(len(E)),
        "events_2016plus": int((E.date >= "2016-01-01").sum()),
        "events_is": int(((E.date >= IS_START) & (E.date <= IS_END)).sum()),
        "events_oos": int((E.date >= OOS_START).sum()),
        "tickers_with_events": int(E.ticker.nunique()),
        "events_per_ticker_2016plus_quantiles": {str(q): float(per_ticker.quantile(q)) for q in (0, 0.05, 0.25, 0.5, 0.75, 1)},
        "low_event_tickers": {t: int(v) for t, v in per_ticker[per_ticker < 20].items()},
        "tickers_no_events": sorted(set(tick) - set(E.ticker)),
        "predecessors_used": preds_used,
        "timing_counts": E.timing.value_counts().to_dict(),
        "n_sp100_in_universe": int(len(set(tick) & sp100)),
        "volratio_available": float(E.volratio.notna().mean()),
        "volsurge_share": float((E.volratio > 2.0).mean()),
    }}
    bm = {}
    for lab, m in (("IS", mask_is), ("OOS", mask_oos)):
        bm[lab] = {"SPY": perf(spy_ret[m], rf, spy_ret), "EW_universe": perf(ew[m], rf, spy_ret)}
        bm[lab]["SPY"].update(boot_ci(spy_ret[m], rf, spy_ret))
        bm[lab]["SPY"]["yearly"] = yearly(spy_ret[m])
        bm[lab]["EW_universe"]["yearly"] = yearly(ew[m])
        bm[lab]["Tbill_cagr"] = bm[lab]["SPY"]["tbill_cagr"]
    results["benchmarks"] = bm
    print(json.dumps(results["meta"], indent=1, default=str), flush=True)

    # ---------------- signal definitions
    sig = {}
    sig["base_q"] = (E, buckets(E["pct_all"].values, 0.2))
    sig["base_d"] = (E, buckets(E["pct_all"].values, 0.1))
    volok = (E["volratio"] > 2.0).values
    for nm, q in (("vol_q", 0.2), ("vol_d", 0.1)):
        b = buckets(E["pct_all"].values, q)
        b = np.where(np.isin(b, ["top", "bottom"]) & ~volok, "mid", b)
        sig[nm] = (E, b)
    sig["sec_q"] = (E, buckets(E["pct_sector"].values, 0.2))
    sig["sec_d"] = (E, buckets(E["pct_sector"].values, 0.1))
    sig["ex100_q"] = (Ex, buckets(Ex["pct_ex"].values, 0.2))
    sig["ex100_d"] = (Ex, buckets(Ex["pct_ex"].values, 0.1))
    results["bucket_counts"] = {}
    for nm, (EE, b) in sig.items():
        oos = (EE.date >= OOS_START).values
        iss = ((EE.date >= IS_START) & (EE.date <= IS_END)).values
        results["bucket_counts"][nm] = {
            "IS": {x: int(((b == x) & iss).sum()) for x in ("top", "bottom", "mid", "na")},
            "OOS": {x: int(((b == x) & oos).sum()) for x in ("top", "bottom", "mid", "na")}}
    print(json.dumps(results["bucket_counts"]), flush=True)

    V = {}
    series = {}
    for nm, (EE, b) in sig.items():
        for hold in (5, 10):
            for cap_name, cap in (("uncapped", None), ("cap10", CAP)):
                for entry in ("close_t", "open_t1", "close_t1"):
                    name = "%s|h%d|%s|%s" % (nm, hold, cap_name, entry)
                    g, tr, info = run_variant(EE, b, cal, k, RET, INTRA, OVERNIGHT, rf, hold, entry, cap)
                    s = summarize(g, tr, info, rf, spy_ret, mask_is, mask_oos)
                    V[name] = s
                    series[name] = (g, tr)
                    print("%s IS Sh %.2f OOS Sh %.2f CAGR %.3f pos %.1f" % (
                        name, s["IS"]["sharpe"], s["OOS"]["sharpe"], s["OOS"]["cagr"], s["avg_positions_oos"]), flush=True)
    results["variants"] = V

    # ---------------- selection on 2016-2020 only, delayed entries only (close_t is an upper bound)
    delayed = {n_: v for n_, v in V.items() if not n_.endswith("close_t")}
    core = {n_: v for n_, v in delayed.items() if n_.startswith("base_")}
    sel = {
        "core_delayed": max(core, key=lambda n_: core[n_]["IS"]["sharpe"]),
        "all_delayed": max(delayed, key=lambda n_: delayed[n_]["IS"]["sharpe"]),
    }
    for fam in ("vol", "sec", "ex100"):
        c = {n_: v for n_, v in delayed.items() if n_.startswith(fam)}
        sel[fam + "_delayed"] = max(c, key=lambda n_: c[n_]["IS"]["sharpe"])
    for cap_name in ("uncapped", "cap10"):
        c = {n_: v for n_, v in core.items() if ("|%s|" % cap_name) in n_}
        sel["core_%s_delayed" % cap_name] = max(c, key=lambda n_: c[n_]["IS"]["sharpe"])
    results["selected"] = sel
    print(json.dumps(sel, indent=1), flush=True)

    # ---------------- placebo: shuffle bucket labels across ranked events (same counts), 300 draws
    placebo = {}
    extra = []
    for n_ in list(sel.values()) + ["base_q|h5|uncapped|open_t1", "base_q|h5|cap10|open_t1"]:
        extra += [n_, n_.rsplit("|", 1)[0] + "|close_t1", n_.rsplit("|", 1)[0] + "|open_t1"]
    extra += ["base_q|h5|uncapped|close_t1", "base_q|h5|cap10|close_t1"]
    todo = sorted(set(extra))
    for name in todo:
        nm, hs, cap_name, entry = name.split("|")
        hold = int(hs[1:])
        cap = CAP if cap_name == "cap10" else None
        EE, b = sig[nm]
        rng = np.random.default_rng(123)
        actual = float(_sharpe((net_of(*series[name], RT_BPS) - rf)[mask_oos]))
        ranked = b != "na"
        shs = []
        for _ in range(N_PLACEBO):
            pb = b.copy()
            lab = pb[ranked].copy()
            rng.shuffle(lab)
            pb[ranked] = lab
            g2, tr2, _ = run_variant(EE, pb, cal, k, RET, INTRA, OVERNIGHT, rf, hold, entry, cap)
            shs.append(float(_sharpe((net_of(g2, tr2, RT_BPS) - rf)[mask_oos])))
        shs = np.array(shs)
        placebo[name] = {"actual_oos_sharpe": actual, "placebo_mean": float(shs.mean()),
                         "placebo_p95": float(np.percentile(shs, 95)),
                         "p_value": float((1 + (shs >= actual).sum()) / (1 + len(shs))), "draws": N_PLACEBO}
        print("placebo", name, placebo[name], flush=True)
    results["placebo"] = placebo

    # ---------------- event-level drift (gross, market-adjusted)
    es = {}
    S = spy.values
    for nm in ("base_q", "base_d", "vol_q", "sec_q", "ex100_q"):
        EE, b = sig[nm]
        Cm = adjc[tick].values
        Om = adjo[tick].values
        for entry in ("close_t", "open_t1", "close_t1"):
            for h in (5, 10):
                rows = []
                for t, j, dte, bb in zip(EE.t.values, EE.j.values, EE.date.values, b):
                    t, j = int(t), int(j)
                    if entry == "close_t":
                        a, e_ = t, t + h
                        if e_ >= len(cal) or not np.isfinite(Cm[a, j]):
                            continue
                        x = Cm[e_, j] / Cm[a, j] - 1 - (S[e_] / S[a] - 1)
                    elif entry == "open_t1":
                        a, e_ = t + 1, t + h
                        if e_ >= len(cal) or e_ < a or not np.isfinite(Om[a, j]):
                            continue
                        x = Cm[e_, j] / Om[a, j] - 1 - (S[e_] / S[t] - 1)
                    else:
                        a, e_ = t + 1, t + 1 + h
                        if e_ >= len(cal) or not np.isfinite(Cm[a, j]):
                            continue
                        x = Cm[e_, j] / Cm[a, j] - 1 - (S[e_] / S[a] - 1)
                    rows.append((bb, dte, x))
                df = pd.DataFrame(rows, columns=["b", "date", "x"])
                res = {}
                for per, m in (("IS", (df.date >= IS_START) & (df.date <= IS_END)), ("OOS", df.date >= OOS_START)):
                    sub = df[m]
                    top = sub[sub.b == "top"].x
                    bot = sub[sub.b == "bottom"].x
                    # date-clustered SE of top-bottom
                    dd = sub[sub.b.isin(["top", "bottom"])].copy()
                    dd["sgn"] = np.where(dd.b == "top", 1.0, -1.0)
                    res[per] = {"n_top": int(len(top)), "n_bottom": int(len(bot)),
                                "top": float(top.mean()), "bottom": float(bot.mean()),
                                "top_minus_bottom": float(top.mean() - bot.mean())}
                es["%s|%s|h%d" % (nm, entry, h)] = res
    results["event_study"] = es

    results["meta"]["runtime_s"] = time.time() - t0
    OUT_JSON.write_text(json.dumps(results, indent=1, default=float))
    print("done %.0fs" % results["meta"]["runtime_s"], flush=True)


if __name__ == "__main__":
    main()

