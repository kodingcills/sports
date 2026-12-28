#!/usr/bin/env python3
"""SEC Schedule 13D initial activist filings: leak-free falsification (2018-2026).

IS 2018-2020, held-out OOS 2021-01-04 .. 2026-12-24. $0 offline study.

Entry clock uses each filing's SEC ACCEPTANCE-DATETIME (Eastern):
  * accepted on a trading day before 09:30 ET -> first tradable bar is the SAME-DAY open (t0);
  * accepted 09:30-16:00 ET, after 16:00 ET, or on a non-trading day -> first tradable bar is the
    NEXT trading day open (t+1 open). Delayed entries: t+1 close and t+2 open, where t is the
    acceptance date (t+1 = first trading day strictly after the acceptance date).

Subject company = SUBJECT COMPANY CIK from the filing's SEC header (not the index-row CIK).
CIK -> ticker: SEC company_tickers.json, then data/spl120/issuer_ticker_map.csv.
Prices: data/spl120/prices.lzma, cached Yahoo JSON in data/spl105|spl106|spl101, and the compact
extra Yahoo cache data/spl122/yahoo_extra_compact.lzma (built from yahoo_extra.jsonl).

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/sec_13d_activist_falsification.py
"""
from __future__ import annotations

import glob
import gzip
import json
import lzma
import os
import re
import struct
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "spl122"
OUT_JSON = D / "results.json"

SIG_START = pd.Timestamp("2018-01-01")
OOS_START = pd.Timestamp("2021-01-04")
END = pd.Timestamp("2026-12-24")
NBOOT = 2000
SEED = 122
CAP = 0.10
HOLDS = (5, 20, 60)
ENTRIES = ("causal_open", "close_t1", "open_t2")
COSTS = (15, 30)
SPAC_RE = re.compile(r"ACQUISITION|BLANK CHECK|\bSPAC\b|MERGER CORP", re.I)


# ------------------------------------------------------------------ loaders
def load_yahoo_json(path):
    path = Path(path)
    if str(path).endswith(".gz"):
        with gzip.open(path) as f:
            d = json.loads(f.read())
    else:
        d = json.loads(path.read_text())
    res = d.get("chart", {}).get("result")
    if not res or "timestamp" not in res[0]:
        return None
    d = res[0]
    q = d["indicators"]["quote"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    adj = d["indicators"].get("adjclose", [{}])[0].get("adjclose")
    df = pd.DataFrame({"open": q["open"], "close": q["close"], "volume": q.get("volume"),
                       "adjclose": adj if adj is not None else q["close"]}, index=idx)
    return clean_px(df)


def clean_px(df):
    df = df[~df.index.duplicated(keep="last")]
    df = df.dropna(subset=["close", "adjclose"])
    df = df[(df.close > 0) & (df.adjclose > 0)].copy()
    df["open"] = df["open"].where(df["open"] > 0, df["close"])
    df["volume"] = df["volume"].fillna(0)
    return df


def load_spl120():
    with lzma.open(ROOT / "data" / "spl120" / "prices.lzma") as f:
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
    return pd.DataFrame({"ticker": tick, "date": pd.to_datetime(np.concatenate(dates), unit="D"),
                         "open": px[:, 0], "close": px[:, 1], "adjclose": px[:, 2],
                         "volume": np.expm1(vol / 50.0)})


def build_compact_extra():
    """Compact yahoo_extra.jsonl -> yahoo_extra_compact.lzma (float32, dates uint16 days since 1970)."""
    src = D / "yahoo_extra.jsonl"
    dst = D / "yahoo_extra_compact.lzma"
    status = json.load(open(D / "yahoo_extra_status.json")) if (D / "yahoo_extra_status.json").exists() else {}
    recs, names = [], {}
    seen = set()
    for l in open(src):
        try:
            d = json.loads(l)
        except Exception:
            continue
        if d["t"] in seen:
            continue
        seen.add(d["t"])
        rr = [r for r in d["rows"] if r[2] and r[3] and r[2] > 0 and r[3] > 0]
        if not rr:
            continue
        days = pd.to_datetime([r[0] for r in rr], unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None)
        dd = (days - pd.Timestamp("1970-01-01")).days.values
        o = np.array([r[1] if r[1] and r[1] > 0 else r[2] for r in rr], dtype="<f4")
        c = np.array([r[2] for r in rr], dtype="<f4")
        a = np.array([r[3] for r in rr], dtype="<f4")
        v = np.array([r[4] or 0 for r in rr], dtype="<f4")
        recs.append((d["t"], dd.astype("<u2"), o, c, a, v))
    for t, s in status.items():
        names[t] = [s.get("name", ""), s.get("type", ""), int(s.get("ok", 0))]
    meta = json.dumps({"tickers": [r[0] for r in recs], "n": [int(len(r[1])) for r in recs], "status": names}).encode()
    blob = bytearray(struct.pack("<I", len(meta)) + meta)
    for _, dd, o, c, a, v in recs:
        blob += dd.tobytes() + o.tobytes() + c.tobytes() + a.tobytes() + v.tobytes()
    with lzma.open(dst, "wb", preset=9) as f:
        f.write(bytes(blob))
    return dst


def load_compact_extra():
    with lzma.open(D / "yahoo_extra_compact.lzma") as f:
        raw = f.read()
    ml = struct.unpack("<I", raw[:4])[0]
    meta = json.loads(raw[4:4 + ml])
    pos = 4 + ml
    frames = []
    for t, n in zip(meta["tickers"], meta["n"]):
        dd = np.frombuffer(raw, dtype="<u2", count=n, offset=pos).astype("int64"); pos += 2 * n
        cols = []
        for _ in range(4):
            cols.append(np.frombuffer(raw, dtype="<f4", count=n, offset=pos).astype("float64")); pos += 4 * n
        df = pd.DataFrame({"date": pd.to_datetime(dd, unit="D"), "open": cols[0], "close": cols[1],
                           "adjclose": cols[2], "volume": cols[3]})
        df["ticker"] = t
        frames.append(df)
    px = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["date", "open", "close", "adjclose", "volume", "ticker"])
    px = px[(px.close > 0) & (px.adjclose > 0)]
    return px, meta["status"]


# ------------------------------------------------------------------ stats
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
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return dict(n=0, mean=np.nan, lo=np.nan, hi=np.nan, p_one=np.nan)
    codes, uniq = pd.factorize(pd.Series(groups))
    k = len(uniq)
    s = np.bincount(codes, weights=vals, minlength=k)
    c = np.bincount(codes, minlength=k).astype(float)
    mean = vals.mean()
    if k < 2:
        return dict(n=int(len(vals)), clusters=int(k), mean=float(mean), lo=np.nan, hi=np.nan, p_one=np.nan)
    idx = rng.integers(0, k, size=(nboot, k))
    bm = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    # one-sided p for mean > 0 (recentred bootstrap)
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
    ex = r - rf
    sharpe = ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()
    return dict(cagr=float(eq.iloc[-1] ** (1 / yrs) - 1), ann_vol=float(r.std() * np.sqrt(252)),
                sharpe_excess=float(sharpe), max_dd=float(dd), days=int(n))


def block_boot_sharpe_diff(a, b, rng, block=21, nboot=2000):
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
    diffs = np.array(diffs)
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    # one-sided p for diff > 0 via recentred block bootstrap
    p_one = float((np.sum((diffs - np.nanmean(diffs)) >= obs) + 1) / (nboot + 1))
    return dict(diff=float(obs), lo=float(lo), hi=float(hi), p_one=p_one)


def norm_name(s):
    s = re.sub(r"[^A-Z0-9 ]", " ", str(s).upper())
    stop = {"INC", "CORP", "CORPORATION", "CO", "LTD", "THE", "COMPANY", "PLC", "HOLDINGS", "GROUP", "LLC", "LP",
            "SA", "NV", "AG", "CLASS", "NEW", "DE", "INCORPORATED", "LIMITED"}
    return {w for w in s.split() if w not in stop}


# ------------------------------------------------------------------ events
def build_events():
    h = pd.read_parquet(D / "headers_initial.parquet")
    rows = pd.read_csv(D / "idx13d_rows.txt", sep="|", header=None, names=["cik", "name", "form", "date", "file", "q"],
                       dtype=str, quoting=3)
    rows["acc"] = rows.file.str.split("/").str[3].str.replace(".txt", "", regex=False)
    rows = rows[~rows.form.str.endswith("/A")]
    h["fd"] = pd.to_datetime(h.acc.map(rows.groupby("acc").date.first()))
    h["subject_cik"] = h.subject_cik.astype(str).str.zfill(10)
    h["accepted_dt"] = pd.to_datetime(h.accepted, format="%Y%m%d%H%M%S", errors="coerce")
    stats = dict(initial_headers=int(len(h)), forms=h.hdr_form.value_counts().to_dict(),
                 bad_acceptance=int(h.accepted_dt.isna().sum()))
    h = h[h.accepted_dt.notna()].copy()
    h["acc_date"] = h.accepted_dt.dt.normalize()
    h["acc_hour"] = h.accepted_dt.dt.hour + h.accepted_dt.dt.minute / 60.0
    stats["acceptance_year"] = h.acc_date.dt.year.value_counts().sort_index().to_dict()
    stats["acceptance_minus_filedate_days"] = {int(k): int(v) for k, v in (h.acc_date - h.fd).dt.days.value_counts().items()}
    return h, stats


def map_tickers(ev):
    ct = json.load(open(D / "company_tickers.json"))
    c2t = {}
    for v in ct.values():
        c2t.setdefault(str(v["cik_str"]).zfill(10), v["ticker"].upper().replace(".", "-"))
    mp = pd.read_csv(ROOT / "data" / "spl120" / "issuer_ticker_map.csv", dtype=str).fillna("")
    m2 = {}
    for c, t, modal in zip(mp.cik, mp.ticker, mp.modal):
        t = t if t and t != "NONE" else modal
        if t and t != "NONE":
            m2.setdefault(c.zfill(10), t.upper().replace(".", "-"))
    tk, src = [], []
    for s in ev.subject_cik:
        if s in c2t:
            tk.append(c2t[s]); src.append("sec_company_tickers")
        elif s in m2:
            tk.append(m2[s]); src.append("spl120_issuer_map")
        else:
            tk.append(None); src.append("unmapped")
    ev["ticker"] = tk
    ev["map_src"] = src
    return ev


def load_prices(tickers):
    frames = []
    p120 = load_spl120()
    p120 = p120[p120.ticker.isin(tickers)].copy()
    p120["src"] = "spl120"
    frames.append(p120)
    have = set(p120.ticker)
    names = {}
    st = pd.read_parquet(ROOT / "data" / "spl120" / "yahoo_status.parquet")
    for r in st.itertuples(index=False):
        names[r.ticker] = (r.name, r.type)
    for d in ("spl106", "spl105", "spl101"):
        for t in sorted(tickers - have):
            for ext in (".json", ".json.gz"):
                f = ROOT / "data" / d / f"yahoo_{t}{ext}"
                if f.exists():
                    df = load_yahoo_json(f)
                    if df is not None and len(df):
                        df = df.reset_index().rename(columns={"index": "date"})
                        df.columns = ["date"] + list(df.columns[1:])
                        df["ticker"] = t; df["src"] = d
                        frames.append(df[["ticker", "date", "open", "close", "adjclose", "volume", "src"]])
                        have.add(t)
                    break
    if (D / "yahoo_extra_compact.lzma").exists():
        x, stt = load_compact_extra()
        x = x[x.ticker.isin(tickers - have)].copy()
        x["src"] = "extra"
        frames.append(x)
        have |= set(x.ticker)
        for t, v in stt.items():
            names.setdefault(t, (v[0], v[1]))
    px = pd.concat(frames, ignore_index=True)
    px["date"] = pd.to_datetime(px["date"])
    return px, names


def main():
    rng = np.random.default_rng(SEED)
    ev, stats = build_events()
    ev = map_tickers(ev)
    tickers = set(ev.ticker.dropna())
    prices, names = load_prices(tickers)
    stats["price_rows_by_src"] = {k: int(v) for k, v in prices.src.value_counts().items()}
    stats["price_tickers_by_src"] = {k: int(v) for k, v in prices.groupby("src").ticker.nunique().items()}

    spy = load_yahoo_json(ROOT / "data" / "spl117" / "yahoo_SPY.json.gz")
    iwm = load_yahoo_json(ROOT / "data" / "spl117" / "yahoo_IWM.json.gz")
    cal = spy.index[(spy.index >= "2017-06-01") & (spy.index <= END)]
    cal = cal.intersection(iwm.index)
    spy = spy.reindex(cal); iwm = iwm.reindex(cal)
    T = len(cal)
    tb = pd.read_csv(ROOT / "data" / "spl117" / "DGS3MO.csv.gz", na_values=["."])
    tb["observation_date"] = pd.to_datetime(tb["observation_date"])
    tb = tb.set_index("observation_date")["DGS3MO"].astype(float).sort_index() / 100.0
    rf = tb.reindex(cal.union(tb.index)).ffill().reindex(cal).shift(1).bfill() / 252.0
    stats["calendar_end"] = str(cal.max().date())

    tick = sorted(prices.ticker.unique())
    tix = {t: i for i, t in enumerate(tick)}
    piv = lambda c: prices.pivot_table(index="date", columns="ticker", values=c, aggfunc="last").reindex(cal).reindex(columns=tick)
    AO, AC, ADJ, VOL = piv("open"), piv("close"), piv("adjclose"), piv("volume")
    RAW = AC.copy()
    AO = AO * ADJ / AC
    AC = ADJ
    DV = RAW * VOL
    ADV20 = DV.rolling(20, min_periods=15).mean()
    RET1 = AC.pct_change(fill_method=None)
    VOL20 = RET1.rolling(20, min_periods=15).std()
    AOv, ACv, RAWv, ADV20v, VOL20v = AO.values, AC.values, RAW.values, ADV20.values, VOL20.values
    non_eq = {t for t, (nm, ty) in names.items() if ty and ty != "EQUITY"}
    stats["non_equity_tickers_in_universe"] = int(len(non_eq & set(tick)))

    subj_name = ev.groupby("subject_cik").subject_name.last().to_dict()
    reuse = {}
    for s, t in ev[["subject_cik", "ticker"]].drop_duplicates().itertuples(index=False):
        if t is None or t not in tix:
            continue
        a = norm_name(subj_name.get(s, "")); b = norm_name(names.get(t, ("", ""))[0])
        reuse[(s, t)] = bool(a and b and len(a & b) == 0)
    ev["name_mismatch"] = [reuse.get((s, t), False) for s, t in zip(ev.subject_cik, ev.ticker)]

    # ------------------------------------------------ entry timing from acceptance datetime
    calv = cal.values
    ad = ev.acc_date.values
    on_cal = np.isin(ad, calv)
    preopen = on_cal & (ev.acc_hour.values < 9.5)
    same_idx = np.searchsorted(calv, ad, side="left")          # first trading day >= acc_date
    next_idx = np.searchsorted(calv, ad, side="right")          # first trading day > acc_date
    ev["preopen"] = preopen
    ev["e_causal"] = np.where(preopen, same_idx, next_idx)
    ev["e_t1"] = next_idx                                       # t+1 = first trading day strictly after acceptance date
    ev["e_t2"] = np.minimum(next_idx + 1, T)
    ev["timing_bucket"] = np.where(preopen, "preopen_same_day",
                                   np.where(~on_cal, "non_trading_day",
                                            np.where(ev.acc_hour.values < 16.0, "intraday", "after_close")))
    stats["timing_bucket"] = ev.timing_bucket.value_counts().to_dict()
    # look-ahead audit
    ent_dates = calv[np.minimum(ev.e_causal.values, T - 1)]
    viol_post = int(((~preopen) & (ent_dates <= ad)).sum())
    viol_pre = int((preopen & (ent_dates != ad)).sum())
    viol_delay = int((calv[np.minimum(ev.e_t1.values, T - 1)] <= ad).sum())
    stats["lookahead_audit"] = dict(non_preopen_entry_not_after_acceptance_date=viol_post,
                                    preopen_entry_not_on_acceptance_date=viol_pre,
                                    t1_entry_not_after_acceptance_date=viol_delay)

    def at(M, i, j):
        if j is None or i < 0 or i >= T:
            return np.nan
        return M[i, j]

    # liquidity at last close strictly before the causal entry session
    pc, adv, v20 = [], [], []
    for t, e in zip(ev.ticker, ev.e_causal):
        j = tix.get(t) if isinstance(t, str) else None
        k = e - 1
        p = at(RAWv, k, j)
        if j is not None and not np.isfinite(p):
            for kk in range(k, max(k - 5, 0) - 1, -1):
                if np.isfinite(RAWv[kk, j]):
                    p = RAWv[kk, j]; k = kk; break
        pc.append(p); adv.append(at(ADV20v, k, j)); v20.append(at(VOL20v, k, j))
    ev["prev_close"] = pc
    ev["adv20"] = adv
    ev["vol20"] = v20
    ev["non_equity"] = ev.ticker.isin(non_eq)
    ev["j"] = pd.array([tix.get(t) if isinstance(t, str) else None for t in ev.ticker], dtype=object)

    def has_px(j, e):
        if j is None or e >= T:
            return False
        return bool(np.isfinite(ACv[e, j]))
    ev["px_at_entry"] = [has_px(j, e) for j, e in zip(ev.j, ev.e_causal)]
    # series ends before entry (delisted / acquired before filing could be traded) counts as missing
    ev["priced"] = ev.px_at_entry & ~ev.name_mismatch

    # ------------------------------------------------ causal filer history
    ev = ev.sort_values(["accepted_dt", "acc"]).reset_index(drop=True)
    filer_hist = {}
    prior = []
    for fils, ts in zip(ev.filer_ciks.fillna(""), ev.accepted_dt):
        fl = [f for f in str(fils).split("|") if f]
        best = 0
        for f in fl:
            arr = filer_hist.get(f)
            if arr:
                best = max(best, int(np.searchsorted(np.array(arr), ts.value, side="left")))
        prior.append(best)
        for f in fl:
            filer_hist.setdefault(f, []).append(ts.value)
    ev["filer_prior_initial"] = prior
    ev["repeat_filer"] = ev.filer_prior_initial >= 3
    # same subject, filings within 5 calendar days: keep first (duplicate group filings)
    ev = ev.sort_values(["subject_cik", "accepted_dt", "acc"])
    last = {}
    dup = []
    for s, ts in zip(ev.subject_cik, ev.accepted_dt):
        p = last.get(s)
        dup.append(p is not None and (ts - p).days <= 5)
        if p is None or (ts - p).days > 5:
            last[s] = ts
    ev["dup_subject_5d"] = dup
    stats["dup_subject_within_5d"] = int(ev.dup_subject_5d.sum())
    ev = ev.sort_values(["accepted_dt", "acc"]).reset_index(drop=True)

    # SPAC flags
    ev["spac_name"] = ev.subject_name.fillna("").str.contains(SPAC_RE)
    ev["spac_pin"] = (ev.prev_close >= 9.5) & (ev.prev_close <= 10.6) & (ev.vol20 < 0.01)
    ev["spac"] = ev.spac_name | ev.spac_pin.fillna(False)

    # window
    ev = ev[(ev.acc_date >= SIG_START) & (ev.acc_date <= END)].copy()
    ev["period"] = np.where(ev.acc_date >= OOS_START, "oos", "is")
    ev["month"] = ev.acc_date.dt.to_period("M").astype(str)
    ev["year"] = ev.acc_date.dt.year

    # ------------------------------------------------ coverage
    cov = {}
    for per in ("all", "is", "oos"):
        x = ev if per == "all" else ev[ev.period == per]
        cov[per] = dict(events=int(len(x)), subjects=int(x.subject_cik.nunique()),
                        unmapped=int((x.map_src == "unmapped").sum()),
                        mapped=int((x.map_src != "unmapped").sum()),
                        mapped_no_price_at_entry=int(((x.map_src != "unmapped") & ~x.px_at_entry).sum()),
                        name_mismatch_reuse=int(x.name_mismatch.sum()),
                        priced=int(x.priced.sum()),
                        priced_share=float(x.priced.mean()),
                        map_src={k: int(v) for k, v in x.map_src.value_counts().items()},
                        spac_name=int(x.spac_name.sum()), spac_pin=int(x.spac_pin.fillna(False).sum()),
                        repeat_filer=int(x.repeat_filer.sum()))
    stats["coverage"] = cov

    spo, spc = spy.open.values * spy.adjclose.values / spy.close.values, spy.adjclose.values
    iwo, iwc = iwm.open.values * iwm.adjclose.values / iwm.close.values, iwm.adjclose.values

    def event_ret(j, e, kind, h):
        """Return (stock, spy, iwm, truncated, exit_idx)."""
        if j is None or e >= T:
            return None
        if kind == "open":
            if not np.isfinite(AOv[e, j]):
                return None
            p0, b0, c0 = AOv[e, j], spo[e], iwo[e]
            x = e + h - 1
        else:
            if not np.isfinite(ACv[e, j]):
                return None
            p0, b0, c0 = ACv[e, j], spc[e], iwc[e]
            x = e + h
        trunc = False
        if x >= T:
            x = T - 1; trunc = True
        p1 = ACv[x, j]
        if not np.isfinite(p1):
            seg = ACv[e:x + 1, j]
            ok = np.where(np.isfinite(seg))[0]
            if len(ok) == 0:
                return None
            x = e + ok[-1]; p1 = ACv[x, j]; trunc = True
        return p1 / p0 - 1, spc[x] / b0 - 1, iwc[x] / c0 - 1, trunc, x

    recs = []
    ev["row_id"] = np.arange(len(ev))
    for r in ev.itertuples(index=False):
        spec = {"causal_open": (int(r.e_causal), "open"), "close_t1": (int(r.e_t1), "close"), "open_t2": (int(r.e_t2), "open")}
        for ename, (e, kind) in spec.items():
            for h in HOLDS:
                d = dict(idx=r.row_id, entry=ename, hold=h, e=e, kind=kind)
                res = event_ret(r.j if r.priced else None, e, kind, h) if r.priced else None
                if res is None:
                    # benchmark window still defined for imputation
                    if e < T:
                        if kind == "open":
                            x = min(e + h - 1, T - 1); b = spc[x] / spo[e] - 1; bi = iwc[x] / iwo[e] - 1
                        else:
                            x = min(e + h, T - 1); b = spc[x] / spc[e] - 1; bi = iwc[x] / iwc[e] - 1
                        d.update(stock=np.nan, spy=b, iwm=bi, truncated=False, missing=True)
                    else:
                        d.update(stock=np.nan, spy=np.nan, iwm=np.nan, truncated=False, missing=True)
                else:
                    d.update(stock=res[0], spy=res[1], iwm=res[2], truncated=res[3], missing=False)
                recs.append(d)
    R = pd.DataFrame(recs).join(ev.set_index("row_id"), on="idx")
    R["xs_spy"] = R.stock - R.spy
    R["xs_iwm"] = R.stock - R.iwm

    base = ~R.non_equity & ~R.dup_subject_5d
    liq1 = (R.prev_close >= 5) & (R.adv20 >= 1e6)
    liq5 = (R.prev_close >= 5) & (R.adv20 >= 5e6)
    SLEEVES = {
        "A_all_initial": base,
        "B_liq_adv1m": base & liq1,
        "C_liq_adv5m": base & liq5,
        "D_repeat_filer_ge3": base & R.repeat_filer,
        "E_first_time_filer": base & ~R.repeat_filer,
        "F_repeat_filer_adv1m": base & R.repeat_filer & liq1,
        "G_non_spac": base & ~R.spac,
        "H_non_spac_adv1m": base & ~R.spac & liq1,
        "I_spac_only": base & R.spac,
    }
    PRIMARY = [s for s in SLEEVES if s != "I_spac_only"]

    results = {"stats": stats, "event_study": {}, "survivorship": {}, "portfolio": {}, "announcement_gap": {}}

    for nm, m in SLEEVES.items():
        for ename in ENTRIES:
            for h in HOLDS:
                x = R[m & (R.entry == ename) & (R.hold == h)]
                for per in ("is", "oos"):
                    xx = x[x.period == per]
                    obs = xx[~xx.missing]
                    key = f"{nm}|{ename}|{h}d|{per}"
                    res = dict(events=int(len(xx)), n_obs=int(len(obs)), n_missing=int(xx.missing.sum()),
                               truncated=int(obs.truncated.sum()))
                    for b in ("spy", "iwm"):
                        res["xs_" + b] = cluster_boot_mean(obs["xs_" + b].values, obs.month.values, rng)
                    res["mean_stock"] = float(obs.stock.mean()) if len(obs) else np.nan
                    res["median_xs_spy"] = float(obs.xs_spy.median()) if len(obs) else np.nan
                    res["hit_xs_spy"] = float((obs.xs_spy > 0).mean()) if len(obs) else np.nan
                    if len(obs) >= 20:
                        lo_, hi_ = obs.xs_spy.quantile([0.01, 0.99])
                        res["winsor_1_99_xs_spy"] = float(obs.xs_spy.clip(lo_, hi_).mean())
                        res["trim_top10_xs_spy"] = float(obs.xs_spy.sort_values().iloc[:-10].mean()) if len(obs) > 30 else np.nan
                        res["prev_close_below_1_share"] = float((obs.prev_close < 1).mean())
                        res["prev_close_below_5_share"] = float((obs.prev_close < 5).mean())
                    if per == "oos":
                        res["yearly"] = {int(y): dict(n=int(len(g)), xs_spy=float(g.xs_spy.mean()))
                                         for y, g in obs.groupby("year")}
                    results["event_study"][key] = res

    # announcement gap: prior close -> causal entry open (not tradable after filing unless pre-open)
    gap = []
    for r in ev.itertuples(index=False):
        j = r.j if r.priced else None
        k = int(r.e_causal) - 1
        e = int(r.e_causal)
        if j is None or k < 0 or e >= T or not (np.isfinite(ACv[k, j]) and np.isfinite(AOv[e, j])):
            gap.append((np.nan, np.nan)); continue
        gap.append((AOv[e, j] / ACv[k, j] - 1, spo[e] / spc[k] - 1))
    ev["gap"] = [g[0] for g in gap]
    ev["gap_spy"] = [g[1] for g in gap]
    for nm, m in SLEEVES.items():
        ids = set(R[m & (R.entry == "causal_open") & (R.hold == 20) & ~R.missing].idx)
        for per in ("is", "oos"):
            x = ev[ev.index.isin(ids) & (ev.period == per) & ev.gap.notna()]
            xs = (x.gap - x.gap_spy).values
            results["announcement_gap"][f"{nm}|{per}"] = dict(cluster_boot_mean(xs, x.month.values, rng),
                                                            preopen_mean_xs=float((x.gap - x.gap_spy)[x.preopen].mean()) if x.preopen.any() else np.nan,
                                                            non_preopen_mean_xs=float((x.gap - x.gap_spy)[~x.preopen].mean()) if (~x.preopen).any() else np.nan)

    # survivorship imputation: missing events (unmapped, no price, reused ticker)
    for nm in SLEEVES:
        m = SLEEVES[nm]
        for h in HOLDS:
            x = R[base & (R.entry == "causal_open") & (R.hold == h) & (R.period == "oos")]
            # class membership for missing events: filer flags are known for missing events; liquidity is not
            if nm in ("D_repeat_filer_ge3", "F_repeat_filer_adv1m"):
                x = x[x.repeat_filer]
            if nm == "E_first_time_filer":
                x = x[~x.repeat_filer]
            if nm in ("G_non_spac", "H_non_spac_adv1m"):
                x = x[~x.spac_name]
            if nm == "I_spac_only":
                x = x[x.spac_name]
            obs = x[m.loc[x.index] & ~x.missing]
            priced_all = x[~x.missing]
            miss = x[x.missing & x.spy.notna()]
            pass_rate = float(len(obs) / len(priced_all)) if len(priced_all) else np.nan
            row = dict(n_obs=int(len(obs)), n_missing_class=int(len(miss)), pass_rate=pass_rate,
                       xs_spy_obs=float(obs.xs_spy.mean()) if len(obs) else np.nan)
            for imp in (-0.05, -0.10, -0.20):
                tag = f"imp{int(imp * 100)}"
                if nm in ("A_all_initial", "D_repeat_filer_ge3", "E_first_time_filer", "G_non_spac", "I_spac_only"):
                    vals = np.concatenate([obs.xs_spy.values, imp - miss.spy.values])
                    row[tag] = float(vals.mean()) if len(vals) else np.nan
                else:
                    # liquidity unknown for missing: assume they pass at the priced pass rate (expected share)
                    w = len(miss) * pass_rate
                    row[tag] = float((obs.xs_spy.sum() + w * (imp - miss.spy.mean())) / (len(obs) + w)) if len(obs) + w > 0 else np.nan
                    vals_all = np.concatenate([obs.xs_spy.values, imp - miss.spy.values])
                    row[tag + "_all_missing"] = float(vals_all.mean()) if len(vals_all) else np.nan
            results["survivorship"][f"{nm}|{h}d"] = row

    fam = [(k, v) for k, v in results["event_study"].items()
           if k.endswith("|oos") and "|causal_open|" in k and k.split("|")[0] in PRIMARY]
    qs = bh([v["xs_spy"]["p_one"] for k, v in fam])
    results["bh_event_primary"] = {k: dict(p=v["xs_spy"]["p_one"], q=float(q), mean=v["xs_spy"]["mean"], n=v["n_obs"])
                                   for (k, v), q in zip(fam, qs)}

    # ------------------------------------------------ calendar-time portfolios
    ACf = AC.ffill()
    cc = (ACf / ACf.shift(1) - 1).values
    oc = (ACf / AO - 1).values
    sp_cc = pd.Series(spc, index=cal).pct_change(fill_method=None)
    iw_cc = pd.Series(iwc, index=cal).pct_change(fill_method=None)

    def portfolio(x, cost_bps, cap=CAP):
        spans = []
        for r in x.itertuples(index=False):
            if r.missing or r.j is None:
                continue
            j, e = int(r.j), int(r.e)
            if e >= T:
                continue
            if r.kind == "open":
                s0, s1 = e, min(e + r.hold - 1, T - 1)
            else:
                s0, s1 = e + 1, min(e + r.hold, T - 1)
            if s0 > s1:
                continue
            spans.append((j, s0, s1, r.kind == "open"))
        starts = [[] for _ in range(T)]
        ends = [[] for _ in range(T)]
        for j, s0, s1, op in spans:
            starts[s0].append((j, op))
            if s1 + 1 < T:
                ends[s1 + 1].append(j)
        hold, open_entry = {}, {}
        rets = np.zeros(T); invested = np.zeros(T); npos = np.zeros(T); turn = np.zeros(T)
        prev_w = {}
        for t in range(T):
            for j in ends[t]:
                hold[j] = hold.get(j, 0) - 1
                if hold[j] <= 0:
                    hold.pop(j, None); open_entry.pop(j, None)
            entered = {}
            for j, op in starts[t]:
                hold[j] = hold.get(j, 0) + 1
                if hold[j] == 1:
                    entered[j] = op
            n = len(hold)
            npos[t] = n
            w = {} if n == 0 else {j: min(1.0 / n, cap) for j in hold}
            invested[t] = sum(w.values())
            pr = 0.0
            for j, wj in w.items():
                rr = oc[t, j] if entered.get(j, False) else cc[t, j]
                if not np.isfinite(rr):
                    rr = 0.0
                pr += wj * rr
            tv = sum(abs(w.get(j, 0.0) - prev_w.get(j, 0.0)) for j in set(w) | set(prev_w))
            turn[t] = tv
            rets[t] = pr + (1 - invested[t]) * rf.iloc[t] - tv * cost_bps / 1e4
            prev_w = w
        return pd.DataFrame(dict(ret=rets, invested=invested, npos=npos, turn=turn), index=cal)

    port_summary = {}
    port_p = []
    for nm, m in SLEEVES.items():
        for ename in ENTRIES:
            for h in HOLDS:
                x = R[m & (R.entry == ename) & (R.hold == h)]
                for cost in COSTS:
                    pf = portfolio(x, cost)
                    for per, (a, b) in (("is", ("2018-01-01", "2020-12-31")), ("oos", ("2021-01-04", str(cal.max().date())))):
                        seg = pf.loc[a:b]
                        rfs = rf.loc[a:b]
                        sps = sp_cc.loc[a:b].fillna(0)
                        key = f"{nm}|{ename}|{h}d|c{cost}|{per}"
                        d = dict(portfolio=perf(seg.ret, rfs), spy=perf(sps, rfs),
                                 avg_invested=float(seg.invested.mean()), avg_positions=float(seg.npos.mean()),
                                 ann_turnover=float(seg.turn.sum() / (len(seg) / 252)))
                        if seg.ret.std() > 0:
                            beta = np.cov(seg.ret - rfs, sps - rfs)[0, 1] / np.var(sps - rfs)
                            d["beta_spy"] = float(beta)
                            d["alpha_spy_ann"] = float(((seg.ret - rfs) - beta * (sps - rfs)).mean() * 252)
                        if per == "oos" and cost == 15 and ename == "causal_open":
                            d["sharpe_diff_vs_spy"] = block_boot_sharpe_diff((seg.ret - rfs).values, (sps - rfs).values, rng)
                            d["yearly"] = {int(y): dict(port=float((1 + gg).prod() - 1), spy=float((1 + sps.loc[gg.index]).prod() - 1))
                                           for y, gg in seg.ret.groupby(seg.index.year)}
                            if nm in PRIMARY:
                                port_p.append((key, d["sharpe_diff_vs_spy"]["p_one"]))
                        if per == "oos" and ename == "causal_open":
                            lr = np.log1p(seg.ret).sort_values(ascending=False)
                            for kdrop in (10, 30):
                                s2 = seg.ret.drop(lr.head(kdrop).index)
                                d[f"cagr_ex_top{kdrop}_days"] = float((1 + s2).prod() ** (252 / len(s2)) - 1)
                            d["top_days"] = {str(k.date()): float(seg.ret.loc[k]) for k in lr.head(5).index}
                        port_summary[key] = d
    results["portfolio"] = port_summary
    if port_p:
        qs = bh([p for _, p in port_p])
        results["bh_portfolio_sharpe_diff"] = {k: dict(p=p, q=float(q)) for (k, p), q in zip(port_p, qs)}

    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o
    json.dump(conv(results), open(OUT_JSON, "w"), indent=1, default=str)
    print("DONE", OUT_JSON)
    print(json.dumps(conv(stats), indent=0)[:3000])
    for k, v in results["bh_event_primary"].items():
        print(k, v["n"], round(v["mean"], 4), "p", round(v["p"], 4), "q", round(v["q"], 4))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "compact":
        print(build_compact_extra())
    else:
        main()
