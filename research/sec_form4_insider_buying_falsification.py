#!/usr/bin/env python3
"""SEC EDGAR Form 4 open-market cluster insider purchases: falsification (2018-2026, OOS 2021-2026).

$0 offline study. Tests whether Form 4 open-market cluster buys, strong clusters, large C-suite
(CEO/CFO/President) buys, opportunistic (non-routine, Cohen-Malloy-Pomorski) cluster buys, and
S&P 500 / large-cap cluster & C-suite buys earn tradable excess returns over SPY and IWM after
strictly post-filing entry (open t+1, close t+1, open t+2), transaction costs, a T-bill cash
hurdle, and survivorship-bias sensitivity for tickers that Yahoo no longer serves (delisted).

Data (cached under data/spl120/, gitignored):
- SEC quarterly Form 3/4/5 bulk datasets 2015q1..2026q3 (each ZIP deleted right after extraction).
- Yahoo Finance chart JSON daily OHLCV for candidate issuer tickers (compact parquet).
- SPY / IWM / BIL from data/spl117/, FRED DGS3MO from data/spl117/.
- Current S&P 500 list from data/spl106/universe.json (survivorship-biased toward survivors).

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/sec_form4_insider_buying_falsification.py
"""
from __future__ import annotations

import glob
import gzip
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "spl120"
OUT_JSON = D / "results.json"

SIG_START = pd.Timestamp("2018-01-01")
OOS_START = pd.Timestamp("2021-01-01")
WINDOW = 14
MIN_ROW_VALUE = 1000.0
NBOOT = 2000
SEED = 120
CAP = 0.10

# ----------------------------------------------------------------------------- helpers
def load_yahoo_gz(path):
    with gzip.open(path) as f:
        d = json.loads(f.read())["chart"]["result"][0]
    q = d["indicators"]["quote"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    df = pd.DataFrame({"open": q["open"], "close": q["close"], "adjclose": d["indicators"]["adjclose"][0]["adjclose"]}, index=idx)
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["open", "close", "adjclose"])
    df = df[(df.open > 0) & (df.close > 0)]
    df["adjopen"] = df["open"] * df["adjclose"] / df["close"]
    return df


def bh(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q


def cluster_boot_mean(vals, groups, rng, nboot=NBOOT):
    """Bootstrap the mean by resampling clusters (calendar months)."""
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return dict(n=0, mean=np.nan, lo=np.nan, hi=np.nan, p_one=np.nan)
    g = pd.Series(groups)
    codes, uniq = pd.factorize(g)
    k = len(uniq)
    s = np.bincount(codes, weights=vals, minlength=k)
    c = np.bincount(codes, minlength=k).astype(float)
    mean = vals.mean()
    if k < 2:
        return dict(n=int(len(vals)), clusters=int(k), mean=float(mean), lo=np.nan, hi=np.nan, p_one=np.nan)
    idx = rng.integers(0, k, size=(nboot, k))
    bm = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    # one-sided p for mean > 0, centered bootstrap
    p_one = float((np.sum((bm - mean) >= mean) + 1) / (nboot + 1))
    return dict(n=int(len(vals)), clusters=int(k), mean=float(mean), lo=float(lo), hi=float(hi), p_one=p_one)


def perf(r, rf):
    r = pd.Series(r).dropna()
    rf = pd.Series(rf).reindex(r.index).fillna(0)
    n = len(r)
    if n < 20:
        return {}
    eq = (1 + r).cumprod()
    yrs = n / 252.0
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    ex = r - rf
    sharpe = ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()
    return dict(cagr=float(cagr), ann_vol=float(r.std() * np.sqrt(252)), sharpe_excess=float(sharpe), max_dd=float(dd),
                total_return=float(eq.iloc[-1] - 1), days=int(n))


def block_boot_sharpe_diff(a, b, rng, block=21, nboot=1000):
    a = np.asarray(a, float); b = np.asarray(b, float)
    n = len(a)
    nb = int(np.ceil(n / block))
    def sh(x):
        return x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan
    obs = sh(a) - sh(b)
    diffs = []
    for _ in range(nboot):
        starts = rng.integers(0, n - block, size=nb)
        ii = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        diffs.append(sh(a[ii]) - sh(b[ii]))
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return dict(diff=float(obs), lo=float(lo), hi=float(hi))

# ----------------------------------------------------------------------------- signals
def build_signals():
    o = pd.read_parquet(D / "owner_buys.parquet")
    stats = json.load(open(D / "clean_stats.json"))
    # insider key: collapse co-filing pure 10%-owner affiliates on one accession into one group
    n_own_acc = o.groupby("acc").owner.transform("nunique")
    # owner expansion repeats each transaction once per reporting owner: undo that before summing dollars
    o["val"] = o["val"] / n_own_acc.clip(lower=1)
    o["ikey"] = np.where(o.insider | (n_own_acc == 1), o.owner, "ACC_" + o.acc)
    # routine classification (Cohen-Malloy-Pomorski): insider bought same issuer in the same
    # calendar month in each of the 3 preceding calendar years (transaction dates).
    o["ty"] = o.td.dt.year
    o["tm"] = o.td.dt.month
    bought = set(zip(o.ikey, o.cik, o.ty, o.tm))
    def routine(k, c, y, m):
        return all((k, c, y - j, m) in bought for j in (1, 2, 3))
    keys = o[["ikey", "cik", "ty", "tm"]].drop_duplicates()
    keys["routine"] = [routine(*t) for t in keys.itertuples(index=False)]
    o = o.merge(keys, on=["ikey", "cik", "ty", "tm"], how="left")
    stats["routine_owner_rows_share"] = float(o.routine.mean())

    g = o.groupby(["cik", "fd", "ikey"]).agg(val=("val", "sum"), csuite=("csuite", "max"),
                                             routine=("routine", "max"), px=("px", "median")).reset_index()
    g["cs_val"] = np.where(g.csuite, g.val, 0.0)
    g["opp_val"] = np.where(~g.routine, g.val, 0.0)
    rows = []
    for cik, gg in g.groupby("cik"):
        gg = gg.sort_values("fd")
        fds = gg.fd.values
        for fd in np.unique(fds):
            fd = pd.Timestamp(fd)
            w = gg[(gg.fd >= fd - pd.Timedelta(days=WINDOW)) & (gg.fd <= fd)]
            opp = w[~w.routine]
            cs = w[w.csuite]
            rows.append((cik, fd, w.ikey.nunique(), w.val.sum(), cs.val.sum(),
                         opp.ikey.nunique(), opp.opp_val.sum(), gg.loc[gg.fd == fd, "px"].median()))
    s = pd.DataFrame(rows, columns=["cik", "fd", "n_ins", "val", "cs_val", "n_opp", "opp_val", "form4_px"])
    s = s[s.fd >= SIG_START].copy()
    s["cluster2"] = (s.n_ins >= 2) & (s.val >= 1e5)
    s["cluster3"] = (s.n_ins >= 3) & (s.val >= 2.5e5)
    s["csuite"] = s.cs_val >= 2.5e5
    s["opp_cluster2"] = (s.n_opp >= 2) & (s.opp_val >= 1e5)
    # episode de-duplication: keep a trigger only if the same sleeve had no trigger for this
    # issuer in the prior 14 calendar days
    out = []
    for col in ["cluster2", "cluster3", "csuite", "opp_cluster2"]:
        t = s[s[col]].sort_values(["cik", "fd"])
        keep = []
        last = {}
        for r in t.itertuples(index=False):
            lt = last.get(r.cik)
            if lt is None or (r.fd - lt).days > WINDOW:
                keep.append(True)
                last[r.cik] = r.fd
            else:
                keep.append(False)
        t = t[keep].copy()
        t["sleeve"] = col
        out.append(t[["cik", "fd", "sleeve", "n_ins", "val", "cs_val", "n_opp", "opp_val", "form4_px"]])
    ev = pd.concat(out, ignore_index=True)
    for col in ["cluster2", "cluster3", "csuite", "opp_cluster2"]:
        stats[f"episodes_{col}"] = int((ev.sleeve == col).sum())
        stats[f"issuers_{col}"] = int(ev[ev.sleeve == col].cik.nunique())
    return ev, stats, o

# ----------------------------------------------------------------------------- prices
def load_prices():
    """Decode the compact LZMA cache: per-ticker cumulative sums of 0.5bp-quantized log prices."""
    import lzma
    with lzma.open(D / "prices.lzma") as f:
        n = int.from_bytes(f.read(8), "little")
        meta = json.loads(f.read(n))
        rest = f.read()
    N = meta["n"]
    a = np.frombuffer(rest[:N * 6], dtype="<i2").reshape(N, 3).astype("float64")
    vol = np.frombuffer(rest[N * 6:N * 8], dtype="<u2").astype("float64")
    dd = np.frombuffer(rest[N * 8:N * 12], dtype="<i4").astype("int64")
    for k, v in zip(meta["over_idx"], meta["over_val"]):
        i, c = divmod(k, 3)
        a[i, c] = v
    starts = meta["starts"]
    ends = starts[1:] + [N]
    tick, dates = [], []
    for t, s0, e0 in zip(meta["tickers"], starts, ends):
        tick.extend([t] * (e0 - s0))
        dates.append(np.cumsum(dd[s0:e0]))
        for c in range(3):
            a[s0:e0, c] = np.cumsum(a[s0:e0, c])
    px = np.exp(a / meta["scale"])
    p = pd.DataFrame({"ticker": tick, "date": pd.to_datetime(np.concatenate(dates), unit="D"),
                      "open": px[:, 0], "close": px[:, 1], "adjclose": px[:, 2],
                      "volume": np.expm1(vol / 50.0)})
    st = pd.read_parquet(D / "yahoo_status.parquet")
    status = {r.ticker: {"ok": int(r.ok), "code": r.code, "name": r.name, "type": r.type} for r in st.itertuples(index=False)}
    return p, status


def main():
    rng = np.random.default_rng(SEED)
    ev, stats, owners = build_signals()
    mp = pd.read_csv(D / "issuer_ticker_map.csv", dtype=str).fillna("")
    ev = ev.merge(mp[["cik", "ticker", "src"]], on="cik", how="left")
    prices, status = load_prices()

    spy = load_yahoo_gz(ROOT / "data" / "spl117" / "yahoo_SPY.json.gz")
    iwm = load_yahoo_gz(ROOT / "data" / "spl117" / "yahoo_IWM.json.gz")
    cal = spy.index[(spy.index >= "2017-06-01")]
    cal = cal[cal <= min(spy.index.max(), iwm.index.max())]
    spy = spy.reindex(cal); iwm = iwm.reindex(cal)
    T = len(cal)
    tb = pd.read_csv(ROOT / "data" / "spl117" / "DGS3MO.csv.gz", na_values=["."])
    tb["observation_date"] = pd.to_datetime(tb["observation_date"])
    tb = tb.set_index("observation_date")["DGS3MO"].astype(float).sort_index() / 100.0
    rf = tb.reindex(cal.union(tb.index)).ffill().reindex(cal).shift(1).bfill() / 252.0

    # price matrices
    prices = prices[prices.ticker.isin(set(ev.ticker))]
    tick = sorted(prices.ticker.unique())
    tix = {t: i for i, t in enumerate(tick)}
    AO = prices.pivot(index="date", columns="ticker", values="open")
    AC = prices.pivot(index="date", columns="ticker", values="close")
    ADJ = prices.pivot(index="date", columns="ticker", values="adjclose")
    VOL = prices.pivot(index="date", columns="ticker", values="volume")
    AO = (AO * ADJ / AC).reindex(cal)[tick]
    AC = ADJ.reindex(cal)[tick]
    RAW = prices.pivot(index="date", columns="ticker", values="close").reindex(cal)[tick]
    DV = (RAW * VOL.reindex(cal)[tick])
    AOv = AO.values; ACv = AC.values; RAWv = RAW.values
    ADV20 = DV.rolling(20, min_periods=15).mean().values

    # name mismatch check (ticker reuse) for filing-symbol mappings
    names = owners.groupby("cik").name.last().to_dict()
    def norm_name(s):
        import re
        s = re.sub(r"[^A-Z0-9 ]", " ", str(s).upper())
        stop = {"INC", "CORP", "CORPORATION", "CO", "LTD", "THE", "COMPANY", "PLC", "HOLDINGS", "GROUP", "LLC", "LP", "SA", "NV", "AG", "CLASS", "NEW"}
        return {w for w in s.split() if w not in stop}
    reuse_flag = {}
    for r in mp.itertuples(index=False):
        st = status.get(r.ticker)
        if st and st.get("ok"):
            a = norm_name(names.get(r.cik, "")); b = norm_name(st.get("name", ""))
            reuse_flag[r.cik] = (len(a & b) == 0) if (a and b) else False
    ev["name_mismatch"] = ev.cik.map(reuse_flag).fillna(False).astype(bool)

    # entry indices
    calv = cal.values
    fdv = ev.fd.values
    e1 = np.searchsorted(calv, fdv, side="right")  # first trading day strictly after filing date
    ev["e1"] = e1
    ev["e2"] = e1 + 1

    # coverage / survivorship
    def has_price(t, i):
        j = tix.get(t)
        if j is None or i >= T:
            return False
        return np.isfinite(AOv[i, j]) and np.isfinite(ACv[i, j])
    ev["yahoo_ok"] = [bool(t) and t in tix for t in ev.ticker]
    ev["px_at_entry"] = [has_price(t, i) for t, i in zip(ev.ticker, ev.e1)]
    # series ends before entry (delisted before signal) -> treat as no coverage
    sp500 = json.load(open(ROOT / "data" / "spl106" / "universe.json"))
    sp_ciks = {str(u["cik"]).zfill(10) for u in sp500}
    ev["sp500"] = ev.cik.isin(sp_ciks)

    # liquidity at the close before entry (strictly pre-entry)
    def liq(t, i):
        j = tix.get(t)
        if j is None or i <= 0 or i >= T:
            return (np.nan, np.nan)
        k = i - 1
        px = RAWv[k, j]
        if not np.isfinite(px):
            # last available prior close within 5 sessions
            for kk in range(k, max(k - 5, 0) - 1, -1):
                if np.isfinite(RAWv[kk, j]):
                    px = RAWv[kk, j]; k = kk; break
        return (px, ADV20[k, j])
    lq = [liq(t, i) for t, i in zip(ev.ticker, ev.e1)]
    ev["prev_close"] = [a for a, b in lq]
    ev["adv20"] = [b for a, b in lq]

    cov = {}
    for sl in ["cluster2", "cluster3", "csuite", "opp_cluster2"]:
        x = ev[ev.sleeve == sl]
        for per, xx in [("all", x), ("oos", x[x.fd >= OOS_START])]:
            cov[f"{sl}_{per}"] = dict(events=int(len(xx)), issuers=int(xx.cik.nunique()),
                                      events_no_price=int((~xx.px_at_entry).sum()),
                                      frac_events_no_price=float((~xx.px_at_entry).mean()),
                                      issuers_no_price=int(xx[~xx.px_at_entry].cik.nunique()),
                                      frac_issuers_no_price=float(xx[~xx.px_at_entry].cik.nunique() / max(xx.cik.nunique(), 1)),
                                      frac_events_name_mismatch=float(xx.name_mismatch.mean()),
                                      sp500_events=int(xx.sp500.sum()),
                                      sp500_frac_no_price=float((~xx[xx.sp500].px_at_entry).mean()) if xx.sp500.any() else np.nan)
    stats["coverage"] = cov
    stats["yahoo_status_counts"] = dict(pd.Series([("ok" if v["ok"] else str(v.get("code"))) for v in status.values()]).value_counts())
    stats["calendar_end"] = str(cal.max().date())

    # ------------------------------------------------------------------ event returns
    spo = spy.adjopen.values; spc = spy.adjclose.values
    iwo = iwm.adjopen.values; iwc = iwm.adjclose.values
    ENTRIES = {"open_t1": ("open", 0), "close_t1": ("close", 0), "open_t2": ("open", 1)}

    def event_ret(j, e, kind, h):
        """Return (stock, spy, iwm) gross returns and exit index; None if entry price missing."""
        if e >= T:
            return None
        if kind == "open":
            p0 = AOv[e, j]; b0 = spo[e]; c0 = iwo[e]
            x = e + h - 1
        else:
            p0 = ACv[e, j]; b0 = spc[e]; c0 = iwc[e]
            x = e + h
        if not np.isfinite(p0):
            return None
        truncated = False
        if x >= T:
            x = T - 1
            truncated = True
        p1 = ACv[x, j]
        if not np.isfinite(p1):
            # delisted / halted during hold: exit at last available close
            seg = ACv[e:x + 1, j]
            ok = np.where(np.isfinite(seg))[0]
            if len(ok) == 0:
                return None
            xx = e + ok[-1]
            p1 = ACv[xx, j]
            x_b = xx
            truncated = True
        else:
            x_b = x
        return p1 / p0 - 1, spc[x_b] / b0 - 1, iwc[x_b] / c0 - 1, truncated

    LIQ = {"adv5m": 5e6, "adv20m": 20e6}
    recs = []
    for r in ev.itertuples(index=False):
        j = tix.get(r.ticker)
        base = dict(cik=r.cik, ticker=r.ticker, fd=r.fd, sleeve=r.sleeve, sp500=r.sp500, prev_close=r.prev_close, form4_px=r.form4_px,
                    adv20=r.adv20, px_at_entry=r.px_at_entry, name_mismatch=r.name_mismatch, e1=r.e1)
        for ename, (kind, off) in ENTRIES.items():
            e = r.e1 + off
            for h in (20, 60):
                d = dict(base); d.update(entry=ename, hold=h, e=e)
                res = event_ret(j, e, kind, h) if j is not None else None
                if res is None:
                    d.update(stock=np.nan, spy=np.nan, iwm=np.nan, truncated=False, missing=True)
                else:
                    d.update(stock=res[0], spy=res[1], iwm=res[2], truncated=res[3], missing=False)
                recs.append(d)
    R = pd.DataFrame(recs)
    R["month"] = pd.to_datetime(R.fd).dt.to_period("M").astype(str)
    R["year"] = pd.to_datetime(R.fd).dt.year
    R["xs_spy"] = R.stock - R.spy
    R["xs_iwm"] = R.stock - R.iwm
    R = R.sort_values(["sleeve", "cik", "fd"]).reset_index(drop=True)

    # sleeve definitions on events
    def sleeve_mask(R, sleeve, liq):
        liqok = (R.form4_px >= 5) & (R.adv20 >= LIQ[liq])
        if sleeve == "S1_cluster2":
            m = R.sleeve == "cluster2"
        elif sleeve == "S2_cluster3":
            m = R.sleeve == "cluster3"
        elif sleeve == "S3_csuite":
            m = R.sleeve == "csuite"
        elif sleeve == "S4_opp_cluster2":
            m = R.sleeve == "opp_cluster2"
        elif sleeve == "S5_largecap_cluster_csuite":
            m = R.sleeve.isin(["cluster2", "csuite"]) & (R.sp500 | (R.adv20 >= 50e6))
            m = m & ~R.duplicated(["cik", "fd", "entry", "hold"])
            liqok = (R.form4_px >= 5) & (R.sp500 | (R.adv20 >= 50e6))
        return m & liqok

    SLEEVES = ["S1_cluster2", "S2_cluster3", "S3_csuite", "S4_opp_cluster2", "S5_largecap_cluster_csuite"]
    results = {"stats": stats, "event_study": {}, "survivorship": {}, "portfolio": {}, "yearly": {}, "lag": {}}

    # Winsorize nothing; report means. Net of round-trip costs: subtract 2*cost.
    for liq in (["adv5m", "adv20m"]):
        for sl in SLEEVES:
            if sl.startswith("S5") and liq == "adv20m":
                continue
            m = sleeve_mask(R, sl, liq)
            for ename in ENTRIES:
                for h in (20, 60):
                    x = R[m & (R.entry == ename) & (R.hold == h)]
                    for per, xx in [("is", x[x.fd < OOS_START]), ("oos", x[x.fd >= OOS_START])]:
                        obs = xx[~xx.missing]
                        key = f"{sl}|{liq}|{ename}|{h}d|{per}"
                        res = dict(events=int(len(xx)), missing=int(xx.missing.sum()), n_obs=int(len(obs)),
                                   truncated=int(obs.truncated.sum()))
                        for b in ("spy", "iwm"):
                            bs = cluster_boot_mean(obs["xs_" + b].values, obs.month.values, rng)
                            res["xs_" + b] = bs
                        res["mean_stock"] = float(obs.stock.mean()) if len(obs) else np.nan
                        res["hit_xs_spy"] = float((obs.xs_spy > 0).mean()) if len(obs) else np.nan
                        res["median_xs_spy"] = float(obs.xs_spy.median()) if len(obs) else np.nan
                        # net of 15 bps/side
                        res["xs_spy_net15"] = float(obs.xs_spy.mean() - 0.003) if len(obs) else np.nan
                        res["xs_spy_net5"] = float(obs.xs_spy.mean() - 0.001) if len(obs) else np.nan
                        results["event_study"][key] = res
                        # survivorship sensitivity: missing events imputed
                        if per == "oos":
                            sens = {}
                            for imp in (0.0, -0.20, -0.50):
                                miss = xx[xx.missing]
                                xs_obs = obs.xs_spy.values
                                xs_imp = imp - miss.spy.values  # benchmark over same window unknown for missing -> use SPY avg
                                if len(miss):
                                    spy_avg = obs.spy.mean() if len(obs) else 0.0
                                    xs_imp = np.full(len(miss), imp - spy_avg)
                                allx = np.concatenate([xs_obs, xs_imp])
                                sens[f"imp_{int(imp*100)}"] = float(allx.mean()) if len(allx) else np.nan
                            sens["missing_frac"] = float(xx.missing.mean()) if len(xx) else np.nan
                            results["survivorship"][key] = sens
                        # yearly
                        if per == "oos" and ename == "open_t1":
                            results["yearly"][key] = {int(y): dict(n=int(len(g)), xs_spy=float(g.xs_spy.mean()), xs_iwm=float(g.xs_iwm.mean()))
                                                      for y, g in obs.groupby("year")}
    # lag decay table (OOS, open_t1 vs close_t1 vs open_t2)
    for liq in ["adv5m"]:
        for sl in SLEEVES:
            m = sleeve_mask(R, sl, liq)
            for h in (20, 60):
                row = {}
                for ename in ENTRIES:
                    x = R[m & (R.entry == ename) & (R.hold == h) & (R.fd >= OOS_START) & (~R.missing)]
                    row[ename] = dict(n=int(len(x)), xs_spy=float(x.xs_spy.mean()), xs_iwm=float(x.xs_iwm.mean()))
                results["lag"][f"{sl}|{h}d"] = row

    # BH across OOS open_t1 sleeves x holds (primary family) and across all OOS entry/hold combos
    fam = [(k, v) for k, v in results["event_study"].items() if k.endswith("|oos") and "|open_t1|" in k]
    qs = bh([v["xs_spy"]["p_one"] for k, v in fam])
    results["bh_primary_open_t1"] = {k: dict(p=v["xs_spy"]["p_one"], q=float(q)) for (k, v), q in zip(fam, qs)}
    fam2 = [(k, v) for k, v in results["event_study"].items() if k.endswith("|oos")]
    qs2 = bh([v["xs_spy"]["p_one"] for k, v in fam2])
    results["bh_all_entries"] = {k: dict(p=v["xs_spy"]["p_one"], q=float(q)) for (k, v), q in zip(fam2, qs2)}

    # ------------------------------------------------------------------ calendar-time portfolios
    # daily close-to-close matrices
    ACf = AC.ffill()
    cc = (ACf / ACf.shift(1) - 1).values  # close-to-close, ffilled through halts
    oc = (ACf / AO - 1).values  # open-to-close
    sp_cc = (spy.adjclose / spy.adjclose.shift(1) - 1).values
    sp_oc = (spy.adjclose / spy.adjopen - 1).values
    iw_cc = (iwm.adjclose / iwm.adjclose.shift(1) - 1).values
    iw_oc = (iwm.adjclose / iwm.adjopen - 1).values

    def portfolio(x, ename, h, cost_bps, cap=CAP):
        kind = ENTRIES[ename][0]
        N = len(tick)
        # position spans: list of (j, start_day, end_day, entry_at_open)
        spans = []
        for r in x.itertuples(index=False):
            j = tix.get(r.ticker)
            if j is None or r.missing:
                continue
            e = int(r.e)
            if e >= T:
                continue
            if kind == "open":
                s0, s1 = e, min(e + h - 1, T - 1)
            else:
                s0, s1 = e + 1, min(e + h, T - 1)
            if s0 > s1:
                continue
            spans.append((j, s0, s1))
        active_start = [[] for _ in range(T)]
        active_end = [[] for _ in range(T)]
        for j, s0, s1 in spans:
            active_start[s0].append(j)
            if s1 + 1 < T:
                active_end[s1 + 1].append(j)
        hold = {}
        rets = np.zeros(T); invested = np.zeros(T); npos = np.zeros(T); turn = np.zeros(T)
        prev_w = {}
        for t in range(T):
            for j in active_end[t]:
                hold[j] = hold.get(j, 0) - 1
                if hold[j] <= 0:
                    hold.pop(j, None)
            entered_today = set()
            for j in active_start[t]:
                hold[j] = hold.get(j, 0) + 1
                entered_today.add(j)
            n = len(hold)
            npos[t] = n
            if n == 0:
                w = {}
            else:
                wt = min(1.0 / n, cap) if cap else 1.0 / n
                w = {j: wt for j in hold}
            invested[t] = sum(w.values())
            pr = 0.0
            for j, wj in w.items():
                if kind == "open" and j in entered_today and hold[j] == 1:
                    rr = oc[t, j]
                else:
                    rr = cc[t, j]
                if not np.isfinite(rr):
                    rr = 0.0
                pr += wj * rr
            # turnover: entries/exits/reweights at target weights
            tv = 0.0
            for j in set(w) | set(prev_w):
                tv += abs(w.get(j, 0.0) - prev_w.get(j, 0.0))
            turn[t] = tv
            rets[t] = pr + (1 - invested[t]) * rf.iloc[t] - tv * cost_bps / 1e4
            prev_w = w
        return pd.DataFrame(dict(ret=rets, invested=invested, npos=npos, turn=turn), index=cal)

    port_summary = {}
    for liq in ["adv5m", "adv20m"]:
        for sl in SLEEVES:
            if sl.startswith("S5") and liq == "adv20m":
                continue
            m = sleeve_mask(R, sl, liq)
            for ename in ENTRIES:
                for h in (20, 60):
                    x = R[m & (R.entry == ename) & (R.hold == h)]
                    for cost in (5, 15):
                        pf = portfolio(x, ename, h, cost)
                        for per, (a, b) in [("is", ("2018-01-01", "2020-12-31")), ("oos", ("2021-01-01", str(cal.max().date())))]:
                            seg = pf.loc[a:b]
                            rfs = rf.loc[a:b]
                            sps = pd.Series(sp_cc, index=cal).loc[a:b]
                            iws = pd.Series(iw_cc, index=cal).loc[a:b]
                            key = f"{sl}|{liq}|{ename}|{h}d|c{cost}|{per}"
                            d = dict(portfolio=perf(seg.ret, rfs), spy=perf(sps, rfs), iwm=perf(iws, rfs),
                                     avg_invested=float(seg.invested.mean()), avg_positions=float(seg.npos.mean()),
                                     ann_turnover=float(seg.turn.sum() / (len(seg) / 252)))
                            ls_spy = seg.ret - sps
                            ls_iwm = seg.ret - iws
                            d["ls_spy"] = dict(ann_mean=float(ls_spy.mean() * 252), sharpe=float(ls_spy.mean() / ls_spy.std() * np.sqrt(252)))
                            d["ls_iwm"] = dict(ann_mean=float(ls_iwm.mean() * 252), sharpe=float(ls_iwm.mean() / ls_iwm.std() * np.sqrt(252)))
                            # beta-adjusted alpha vs SPY
                            if seg.ret.std() > 0:
                                beta = np.cov(seg.ret - rfs, sps - rfs)[0, 1] / np.var(sps - rfs)
                                alpha = ((seg.ret - rfs) - beta * (sps - rfs)).mean() * 252
                                d["beta_spy"] = float(beta); d["alpha_spy_ann"] = float(alpha)
                            if per == "oos" and cost == 15 and ename == "open_t1":
                                d["sharpe_diff_vs_spy"] = block_boot_sharpe_diff((seg.ret - rfs).values, (sps - rfs).values, rng)
                                d["yearly"] = {int(y): dict(port=float((1 + g).prod() - 1),
                                                            spy=float((1 + sps.loc[g.index]).prod() - 1),
                                                            iwm=float((1 + iws.loc[g.index]).prod() - 1))
                                               for y, g in seg.ret.groupby(seg.index.year)}
                            port_summary[key] = d
    results["portfolio"] = port_summary

    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o
    json.dump(conv(results), open(OUT_JSON, "w"), indent=1, default=str)
    ev.to_parquet(D / "events.parquet", index=False)
    survivorship_sensitivity()
    print("DONE", OUT_JSON)


def survivorship_sensitivity():
    ev = pd.read_parquet(D / 'events.parquet')
    spy = load_yahoo_gz(ROOT / 'data/spl117/yahoo_SPY.json.gz')
    iwm = load_yahoo_gz(ROOT / 'data/spl117/yahoo_IWM.json.gz')
    cal = spy.index[spy.index >= '2017-06-01']
    cal = cal[cal <= min(spy.index.max(), iwm.index.max())]
    spy = spy.reindex(cal); iwm = iwm.reindex(cal)
    T = len(cal)
    spo, spc = spy.adjopen.values, spy.adjclose.values
    iwo, iwc = iwm.adjopen.values, iwm.adjclose.values
    def bench(e, kind, h):
        if e >= T: return np.nan, np.nan
        if kind == 'open':
            b0, c0, x = spo[e], iwo[e], min(e + h - 1, T - 1)
        else:
            b0, c0, x = spc[e], iwc[e], min(e + h, T - 1)
        return spc[x] / b0 - 1, iwc[x] / c0 - 1
    prices, status = load_prices()
    tick = sorted(prices.ticker.unique()); tix = {t: i for i, t in enumerate(tick)}
    AO = prices.pivot(index='date', columns='ticker', values='open')
    AC = prices.pivot(index='date', columns='ticker', values='close')
    ADJ = prices.pivot(index='date', columns='ticker', values='adjclose')
    AOv = (AO * ADJ / AC).reindex(cal)[tick].values
    ACv = ADJ.reindex(cal)[tick].values
    def sret(t, e, kind, h):
        j = tix.get(t)
        if j is None or e >= T: return np.nan
        if kind == 'open':
            p0, x = AOv[e, j], min(e + h - 1, T - 1)
        else:
            p0, x = ACv[e, j], min(e + h, T - 1)
        if not np.isfinite(p0): return np.nan
        p1 = ACv[x, j]
        if not np.isfinite(p1):
            seg = ACv[e:x + 1, j]; ok = np.where(np.isfinite(seg))[0]
            if len(ok) == 0: return np.nan
            p1 = ACv[e + ok[-1], j]
        return p1 / p0 - 1
    rng = np.random.default_rng(7)
    out = {}
    ENT = {'open_t1': ('open', 0), 'close_t1': ('close', 0), 'open_t2': ('open', 1)}
    def mask(df, sl):
        if sl == 'S1_cluster2': return (df.sleeve == 'cluster2') & (df.form4_px >= 5) & (df.adv20 >= 5e6)
        if sl == 'S2_cluster3': return (df.sleeve == 'cluster3') & (df.form4_px >= 5) & (df.adv20 >= 5e6)
        if sl == 'S3_csuite': return (df.sleeve == 'csuite') & (df.form4_px >= 5) & (df.adv20 >= 5e6)
        if sl == 'S4_opp_cluster2': return (df.sleeve == 'opp_cluster2') & (df.form4_px >= 5) & (df.adv20 >= 5e6)
        if sl == 'S5_largecap_cluster_csuite':
            m = df.sleeve.isin(['cluster2', 'csuite']) & (df.form4_px >= 5) & (df.sp500 | (df.adv20 >= 50e6))
            return m
    for sl in ['S1_cluster2','S2_cluster3','S3_csuite','S4_opp_cluster2','S5_largecap_cluster_csuite']:
        base_sleeve = {'S1_cluster2': ['cluster2'], 'S2_cluster3': ['cluster3'], 'S3_csuite': ['csuite'], 'S4_opp_cluster2': ['opp_cluster2'], 'S5_largecap_cluster_csuite': ['cluster2', 'csuite']}[sl]
        oos = ev[(ev.fd >= '2021-01-01') & ev.sleeve.isin(base_sleeve) & (ev.form4_px >= 5)].copy()
        if sl.startswith('S5'):
            oos = oos.sort_values(['sleeve']).drop_duplicates(['cik', 'fd'])
        obs = oos[mask(oos, sl) & oos.px_at_entry]
        miss = oos[~oos.px_at_entry]
        # S5 missing: large-cap status unknown; count missing whose issuer is current S&P 500 (0) plus report all missing
        for en, (kind, off) in ENT.items():
            for h in (20, 60):
                e_obs = obs.e1.values + off
                so = np.array([sret(t, e, kind, h) for t, e in zip(obs.ticker, e_obs)])
                bo = np.array([bench(e, kind, h) for e in e_obs])
                ok = np.isfinite(so)
                xs = so[ok] - bo[ok, 0]
                xi = so[ok] - bo[ok, 1]
                e_m = miss.e1.values + off
                bm = np.array([bench(e, kind, h) for e in e_m]) if len(e_m) else np.zeros((0, 2))
                valid_m = np.isfinite(bm[:, 0]) if len(e_m) else np.zeros(0, bool)
                bm = bm[valid_m]
                row = dict(n_obs=int(ok.sum()), n_missing=int(len(bm)), missing_share=float(len(bm) / (ok.sum() + len(bm))),
                           xs_spy_obs=float(xs.mean()), xs_iwm_obs=float(xi.mean()))
                for imp in (0.0, -0.2, -0.5):
                    allx = np.concatenate([xs, imp - bm[:, 0]])
                    alli = np.concatenate([xi, imp - bm[:, 1]])
                    row[f'xs_spy_imp{int(imp*100)}'] = float(allx.mean())
                    row[f'xs_iwm_imp{int(imp*100)}'] = float(alli.mean())
                # liquidity-adjusted: missing names are disproportionately small; assume missing pass ADV>=5M at the
                # same rate as observed priced events with form4_px>=5
                priced = oos[oos.px_at_entry]
                if not sl.startswith('S5'):
                    pass_rate = float((priced.adv20 >= 5e6).mean())
                else:
                    pass_rate = float((priced.sp500 | (priced.adv20 >= 50e6)).mean())
                row['missing_pass_rate_assumed'] = pass_rate
                nm = len(bm) * pass_rate
                for imp in (0.0, -0.2, -0.5):
                    w_obs = ok.sum(); 
                    row[f'xs_spy_liqadj_imp{int(imp*100)}'] = float((xs.sum() + nm * (imp - bm[:, 0].mean() if len(bm) else 0)) / (w_obs + nm))
                out[f'{sl}|{en}|{h}d'] = row
    json.dump(out, open(D / 'survivorship.json', 'w'), indent=1)
    for k, v in out.items():
        if '|open_t1|' in k:
            print(k, {kk: round(vv, 4) for kk, vv in v.items()})

if __name__ == "__main__":
    main()

