#!/usr/bin/env python3
"""S&P 500 index reconstitution forced-flow falsification.

$0 offline test. Data:
- Wikipedia "Historical components of the S&P 500" changes table (effective dates, added, removed, reason),
  fetched via the MediaWiki API into data/spl138/.
- Yahoo Finance daily OHLCV + adjusted close (chart API) for every added / removed ticker 2010-2026,
  plus SPY, IWM, IJH, MDY. Raw downloads cached in data/spl138/raw (gitignored), compacted afterwards.
- FRED DGS3MO (data/spl125/DGS3MO.csv).

Timing: S&P 500 changes are effective prior to the open of the listed effective date T_eff, so index
funds trade at the close of T_eff-1. Every tradable sleeve enters at the open of T_eff+1 (primary) or,
as sensitivities, the close of T_eff / close of T_eff+1. Windows T_eff-k -> T_eff are diagnostics only.

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/sp500_reconstitution_falsification.py
writes data/spl138/results.json (gitignored).
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
from html.parser import HTMLParser
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "spl138"
RAW = D / "raw"
OUT_JSON = D / "results.json"

START, END = "2010-01-01", "2026-12-24"
IS = ("2010-01-01", "2019-12-31")
OOS = ("2020-01-01", "2026-12-24")
SUB = ("2023-01-01", "2026-12-24")
PERIODS = {"is": IS, "oos": OOS, "sub2023": SUB}
ANN = 252
H_DEL = [5, 10, 20, 40, 60, 120]
H_ADD = [5, 10, 20, 40, 60]
CAP = 0.15
COST = 10.0
STRESS = 20.0
N_BOOT = 2000
MEAN_BLOCK = 21
N_EVBOOT = 4000
SEED = 20261228
BENCH = ["SPY", "IWM", "IJH", "MDY"]


# ------------------------------------------------------------------ Wikipedia changes table
class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.intable = False
        self.depth = 0
        self.rows, self.row, self.cell = [], None, None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "table" and a.get("id") == "changes":
            self.intable = True
            self.depth = 1
            return
        if not self.intable:
            return
        if tag == "table":
            self.depth += 1
        if tag == "tr":
            self.row = []
        if tag in ("td", "th"):
            self.cell = []
        if tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_endtag(self, tag):
        if not self.intable:
            return
        if tag in ("td", "th") and self.cell is not None:
            self.row.append(re.sub(r"\s+", " ", "".join(self.cell)).strip())
            self.cell = None
        if tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None
        if tag == "table":
            self.depth -= 1
            if self.depth == 0:
                self.intable = False

    def handle_data(self, d):
        if self.intable and self.cell is not None:
            self.cell.append(d)


def _wiki_html():
    if (D / "wiki_hist.json").exists():
        return json.loads((D / "wiki_hist.json").read_text())["parse"]["text"]
    return json.loads(gzip.open(D / "wiki_hist.json.gz").read())["parse"]["text"]


_COMPACT = None


def load_compact():
    """Decode data/spl138/prices_compact.lzma (event windows +-150/+260 calendar days; full benchmarks)."""
    global _COMPACT
    if _COMPACT is not None:
        return _COMPACT
    import lzma, struct
    raw = lzma.open(D / "prices_compact.lzma").read()
    ml = struct.unpack("<I", raw[:4])[0]
    meta = json.loads(raw[4:4 + ml])
    pos = 4 + ml
    frames = {}
    for t in meta["tickers"]:
        n = meta["n"].get(t)
        if not n:
            frames[t] = (None, meta["meta"][t])
            continue
        days = np.frombuffer(raw, dtype="<u2", count=n, offset=pos).astype("int64"); pos += 2 * n
        cols = []
        for _ in range(4):
            cols.append(np.frombuffer(raw, dtype="<f4", count=n, offset=pos).astype("float64")); pos += 4 * n
        idx = pd.to_datetime(days, unit="D")
        df = pd.DataFrame({"open": cols[0], "close": cols[1], "adjclose": cols[2], "volume": cols[3]}, index=idx)
        frames[t] = (df, meta["meta"][t])
    _COMPACT = frames
    return frames


def load_changes():
    p = _TableParser()
    p.feed(_wiki_html())
    recs = []
    for r in p.rows[2:]:
        if len(r) >= 6:
            recs.append({"date": r[0], "add": r[1].strip(), "addn": r[2].strip(),
                         "rem": r[3].replace("|", "").strip(), "remn": r[4].strip(), "reason": r[5].strip()})
    df = pd.DataFrame(recs)
    df["eff"] = pd.to_datetime(df["date"], errors="coerce")
    assert df["eff"].notna().all()
    df = df[(df.eff >= START) & (df.eff <= END)].reset_index(drop=True)
    df["cls"] = df.apply(classify, axis=1)
    return df


STOP = {"inc", "corp", "corporation", "the", "company", "co", "group", "holdings", "financial", "and", "of",
        "plc", "ltd", "international", "class", "shares", "technologies", "energy", "bancorp"}


def _toks(name):
    return {w for w in re.findall(r"[a-z]+", name.lower()) if w not in STOP and len(w) > 2}


# Manual overrides where the reason text describes a different leg of the change than the removal.
OVERRIDES = {
    ("2016-02-01", "PCP"): "ma",                       # blank reason; Berkshire Hathaway acquired Precision Castparts (Jan 2016)
    ("2016-02-01", "BRCM"): "ma",                      # blank reason; Avago acquired Broadcom Corp (Feb 2016)
    ("2016-04-18", "THC"): "demotion_blank",           # blank reason; Tenet not acquired -> market-cap demotion
    ("2016-03-04", "CNX"): "demotion_blank",           # blank reason; Consol not acquired -> market-cap demotion
    ("2015-11-02", "HCBK"): "ma",                      # M&T Bank acquired Hudson City (closed Nov 2015)
    ("2021-02-12", "FTI"): "own_spin_or_split",        # TechnipFMC itself spun off Technip Energies
    ("2015-07-02", "ATI"): "own_spin_or_split",        # Allegheny Technologies itself spun off Columbia Pipeline
    ("2017-04-04", "SWN"): "demotion_displaced_by_spin",  # Southwestern unrelated to HPE/CSC merger -> displaced
    ("2012-10-01", "DV"): "demotion_displaced_by_spin",   # DeVry unrelated to Tyco spin-off/Pentair merger -> displaced
    ("2013-07-08", "S"): "demotion_float",             # Sprint float fell below 50% after Softbank purchase; kept trading
    ("2023-10-18", "ATVI"): "ma",                      # "Acquisition of Activision Blizzard by Microsoft"
}
RENAME_OK = {"HFC", "ADS", "OI", "CNX", "JDSU", "SMCI", "WAB", "FLT", "AVGO", "KORS", "DLPH", "NWSA", "SAI"}
DEMOTION = {"demotion_mktcap", "demotion_blank", "demotion_float", "demotion_after_own_spin", "demotion_displaced_by_spin"}


def classify(x):
    key = (str(x.eff.date()), x.rem)
    if key in OVERRIDES:
        return OVERRIDES[key]
    rs = x.reason.lower()
    if x.rem == "":
        return "no_removal"
    if "market capitalization" in rs:
        return "demotion_mktcap"
    if re.search(r"acquir|merg|purchase|bought|taken private", rs):
        return "ma"
    if re.search(r"bankrupt|receivership", rs):
        return "bankrupt_receivership"
    if re.search(r"ticker|renamed|changed to|no longer listed|changed its name", rs):
        return "ticker_rename_or_class"
    if "float" in rs:
        return "demotion_float"
    if "too small" in rs:
        return "demotion_after_own_spin"
    if re.search(r"spin|split|separat", rs):
        rt = _toks(x.remn)
        rsn = set(re.findall(r"[a-z]+", rs))
        if rt & rsn or x.rem.lower() in rs.split():
            return "own_spin_or_split"
        return "demotion_displaced_by_spin"
    return "other"


def addition_ok(x):
    """Additions that represent genuine new index demand. Excludes ticker-symbol changes / renames of a
    company already in the index and additional share classes of existing constituents."""
    if x["add"] == "":
        return False
    rs = x.reason.lower()
    if re.search(r"changed its ticker|renamed|changed to dd|ticker changed", rs):
        return False
    if re.search(r"share class|class c share|second class", rs):
        return False
    return True


# ------------------------------------------------------------------ prices
def _raw_path(t):
    for c in (RAW / (t + ".json.gz"), D / "compact" / (t + ".json.gz")):
        if c.exists():
            return c
    return None


def load_yahoo(t):
    if not RAW.exists() and (D / "prices_compact.lzma").exists():
        df, m = load_compact().get(t, (None, None))
        if df is None:
            return None, None
        df = df[~df.index.duplicated(keep="last")]
        return df, {"name": m.get("name", ""), "type": m.get("type", "")}
    f = _raw_path(t)
    if f is None:
        return None, None
    res = json.loads(gzip.open(f).read())["chart"].get("result")
    if not res or "timestamp" not in res[0]:
        return None, None
    d = res[0]
    q = d["indicators"]["quote"][0]
    adj = d["indicators"].get("adjclose", [{}])[0].get("adjclose")
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    df = pd.DataFrame({"open": q["open"], "close": q["close"], "volume": q["volume"],
                       "adjclose": adj if adj is not None else q["close"]}, index=idx)
    df = df[~df.index.duplicated(keep="last")]
    meta = d.get("meta", {})
    return df, {"name": meta.get("longName") or meta.get("shortName") or "", "type": meta.get("instrumentType", "")}


def build_panel(tickers, cal):
    AO = pd.DataFrame(index=cal, columns=tickers, dtype=float)
    AC = AO.copy()
    CL = AO.copy()
    VO = AO.copy()
    info = {}
    for t in tickers:
        df, m = load_yahoo(t)
        info[t] = m
        if df is None:
            continue
        df = df[(df.close > 0)]
        df = df[df.adjclose > 0]
        fac = df["adjclose"] / df["close"]
        op = df["open"].where(df["open"] > 0, df["close"])
        AO[t] = (op * fac).reindex(cal)
        AC[t] = df["adjclose"].reindex(cal)
        CL[t] = df["close"].reindex(cal)
        VO[t] = df["volume"].reindex(cal)
        info[t]["first"] = str(df.index.min().date())
        info[t]["last"] = str(df.index.max().date())
    return AO, AC, CL, VO, info


def name_match(wiki_name, yname):
    a, b = _toks(wiki_name), _toks(yname or "")
    if not a or not b:
        return None
    return len(a & b) > 0


# ------------------------------------------------------------------ event construction
def locate(cal, dt):
    """Index of the trading day equal to dt, or the first trading day after dt."""
    i = cal.searchsorted(dt)
    return int(i) if i < len(cal) else None


def coverage_status(t, name, eff, cal, AO, AC, info):
    """Return (status, detail). 'kept' if Yahoo has a genuine price history for this security around eff."""
    m = info.get(t)
    if m is None or t not in AC.columns or AC[t].notna().sum() == 0:
        return "missing_no_yahoo_history", ""
    if m.get("type") not in ("EQUITY", "", None):
        return "missing_ticker_reused", f"Yahoo instrument type {m.get('type')} ({m.get('name')})"
    s = AC[t]
    i = locate(cal, eff)
    # history must exist on/before T_eff-1 and span T_eff
    pre = s.iloc[max(0, i - 15):i]
    if pre.notna().sum() < 5:
        first = s.first_valid_index()
        if first is not None and first > eff:
            return "missing_ticker_reused", f"Yahoo history starts {first.date()} after event ({m.get('name')})"
        return "missing_no_history_at_event", f"Yahoo {m.get('name')} {m.get('first')}..{m.get('last')}"
    nm = name_match(name, m.get("name"))
    if nm is False:
        if t in RENAME_OK:
            return "kept_name_mismatch", f"wiki '{name}' vs Yahoo '{m.get('name')}' (same company, renamed)"
        return "missing_ticker_reused", f"wiki '{name}' vs Yahoo '{m.get('name')}' (ticker reused by another company)"
    return "kept", m.get("name", "")


def window_return(P_in, P_out, j, a_in, b_out, n):
    """Return from index a (entry) to index b (exit) with terminal handling if the series ends."""
    if b_out >= n:
        return np.nan, False
    p0 = P_in[a_in, j]
    if not np.isfinite(p0) or p0 <= 0:
        return np.nan, False
    p1 = P_out[b_out, j]
    if np.isfinite(p1) and p1 > 0:
        return p1 / p0 - 1, False
    seg = P_out[a_in:b_out + 1, j]
    ok = np.where(np.isfinite(seg) & (seg > 0))[0]
    if len(ok) == 0:
        return np.nan, False
    return seg[ok[-1]] / p0 - 1, True


def event_returns(ev, AO, AC, B, H, mode):
    """mode: 'open1' entry open T+1 exit open T+1+H; 'close0' entry close T exit close T+H;
    'close1' entry close T+1 exit close T+1+H. B = dict of benchmark adj open/close arrays."""
    n = AO.shape[0]
    out = []
    for _, e in ev.iterrows():
        t, j = int(e.t), int(e.j)
        if mode == "open1":
            a, b, Pin, Pout, key = t + 1, t + 1 + H, AO.values, AO.values, "o"
        elif mode == "close0":
            a, b, Pin, Pout, key = t, t + H, AC.values, AC.values, "c"
        else:
            a, b, Pin, Pout, key = t + 1, t + 1 + H, AC.values, AC.values, "c"
        r, term = window_return(Pin, Pout, j, a, b, n)
        rec = {"terminal": term, "r": r}
        for bn, bb in B.items():
            arr = bb[key]
            if b < n and np.isfinite(arr[a]) and np.isfinite(arr[b]):
                rec["b_" + bn] = arr[b] / arr[a] - 1
            else:
                rec["b_" + bn] = np.nan
        out.append(rec)
    res = pd.DataFrame(out, index=ev.index)
    return res


def cluster_boot_mean(vals, clusters, rng, B=N_EVBOOT):
    if len(vals) == 0:
        return [None, None], None, None
    uc, inv = np.unique(clusters, return_inverse=True)
    s = np.bincount(inv, weights=vals, minlength=len(uc))
    c = np.bincount(inv, minlength=len(uc)).astype(float)
    means = np.empty(B)
    for b in range(B):
        ii = rng.integers(0, len(uc), len(uc))
        means[b] = s[ii].sum() / c[ii].sum()
    obs = vals.mean()
    p_pos = (1 + np.sum((means - obs) >= obs)) / (B + 1)   # H1: mean > 0
    p_neg = (1 + np.sum((means - obs) <= obs)) / (B + 1)   # H1: mean < 0
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))], float(p_pos), float(p_neg)


def summarize_events(ar, clusters, rng, sign=1.0):
    ar = sign * np.asarray(ar, float)
    ok = np.isfinite(ar)
    ar, clusters = ar[ok], np.asarray(clusters)[ok]
    if len(ar) == 0:
        return {"n": 0}
    ci, p_pos, p_neg = cluster_boot_mean(ar, clusters, rng)
    order = np.argsort(ar)[::-1]
    ex5 = ar[order[5:]] if len(ar) > 5 else np.array([])
    ex5_worst = ar[np.argsort(ar)[5:]] if len(ar) > 5 else np.array([])
    return {"n": int(len(ar)), "n_dates": int(len(np.unique(clusters))), "mean": float(ar.mean()),
            "median": float(np.median(ar)), "hit": float((ar > 0).mean()), "ci": ci,
            "p_pos": p_pos, "p_neg": p_neg,
            "mean_ex_top5": float(ex5.mean()) if len(ex5) else None,
            "mean_ex_bottom5": float(ex5_worst.mean()) if len(ex5_worst) else None,
            "top5_share_of_sum": float(ar[order[:5]].sum() / ar.sum()) if ar.sum() != 0 else None}


# ------------------------------------------------------------------ calendar-time portfolio
def simulate(positions, kind, AO, AC, rf, K):
    """positions: list of (j, a, b, sgn) open-entry/open-exit. Daily close-marked.
    Weights reset at each trade point: equal weight within a leg, 15% max per name; long/short legs
    scaled to the smaller leg so the book is dollar neutral. Uninvested cash (1 - long exposure) earns
    T-bills; short proceeds earn 0% (small US retail)."""
    n = AO.shape[0]
    AOv, ACv = AO.values, AC.values
    on = np.zeros((n, K)); idr = np.zeros((n, K))
    with np.errstate(invalid="ignore", divide="ignore"):
        on[1:] = AOv[1:] / ACv[:-1] - 1
        idr[:] = ACv / AOv - 1
    on = np.nan_to_num(on, nan=0.0, posinf=0.0, neginf=0.0)
    idr = np.nan_to_num(idr, nan=0.0, posinf=0.0, neginf=0.0)
    onL = np.zeros((n, K), bool); onS = np.zeros((n, K), bool)
    idL = np.zeros((n, K), bool); idS = np.zeros((n, K), bool)
    forced_exit_close = []
    for j, a, b, sgn in positions:
        # if the series ends before the exit open, exit at its last valid close
        last = b
        if b < n and not (np.isfinite(AOv[b, j]) and AOv[b, j] > 0):
            seg = ACv[a:b, j]
            ok = np.where(np.isfinite(seg) & (seg > 0))[0]
            lastc = a + ok[-1] if len(ok) else a
            forced_exit_close.append((j, a, lastc, sgn))
            b = lastc  # active through close of lastc
            if sgn > 0:
                onL[a + 1:b + 1, j] = True; idL[a:b + 1, j] = True
            else:
                onS[a + 1:b + 1, j] = True; idS[a:b + 1, j] = True
            continue
        if sgn > 0:
            onL[a + 1:b + 1, j] = True; idL[a:b, j] = True
        else:
            onS[a + 1:b + 1, j] = True; idS[a:b, j] = True

    def target(Lm, Sm):
        both = Lm & Sm
        Lm = Lm & ~both; Sm = Sm & ~both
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
                w[Lm] = g / nL; w[Sm] = -g / nS
        return w

    ret = np.zeros(n); traded = np.zeros(n); gross = np.zeros(n); npos = np.zeros(n)
    longexp = np.zeros(n)
    contrib = np.zeros(K)
    w = np.zeros(K)
    for d in range(1, n):
        r_on = on[d]
        pnl_on = w * r_on
        g1 = 1.0 + pnl_on.sum()
        w_open = w * (1 + r_on) / g1
        wt = target(idL[d], idS[d])
        tr = np.abs(wt - w_open).sum()
        pnl_id = wt * idr[d]
        g2 = 1.0 + pnl_id.sum()
        w_close = wt * (1 + idr[d]) / g2
        wc = target(onL[d + 1], onS[d + 1]) if d + 1 < n else np.zeros(K)
        tr += np.abs(wc - w_close).sum()
        l_on = np.clip(w, 0, None).sum(); l_id = np.clip(wt, 0, None).sum()
        cash = 1.0 - 0.5 * (l_on + l_id)
        ret[d] = g1 * g2 - 1.0 + cash * rf[d]
        traded[d] = tr
        gross[d] = np.abs(wt).sum(); npos[d] = (wt != 0).sum(); longexp[d] = l_id
        contrib += pnl_on + pnl_id
        w = wc
    return ret, traded, gross, npos, contrib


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


def boot_stats(r, rf, benches, IDX):
    ex = r - rf
    E = ex[IDX]
    sh = E.mean(1) / E.std(1, ddof=1) * math.sqrt(ANN)
    obs = sharpe(ex)
    B = len(IDX)
    out = {"sharpe": obs, "sharpe_ci": [float(np.percentile(sh, 2.5)), float(np.percentile(sh, 97.5))],
           "p_sharpe": float((1 + np.sum((sh - obs) >= obs)) / (B + 1))}
    for bn, b in benches.items():
        xb = b - rf
        sb = xb[IDX]
        shb = sb.mean(1) / sb.std(1, ddof=1) * math.sqrt(ANN)
        diff = sh - shb
        obsd = obs - sharpe(xb)
        out[f"sharpe_diff_{bn}"] = float(obsd)
        out[f"sharpe_diff_{bn}_ci"] = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
        out[f"p_diff_{bn}"] = float((1 + np.sum((diff - obsd) >= obsd)) / (B + 1))
    return out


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


# ------------------------------------------------------------------ helpers for events
def prep_events(ch, cal, AO, AC, info):
    rows = []
    for _, x in ch.iterrows():
        t = locate(cal, x.eff)
        rows.append(t)
    ch = ch.copy()
    ch["t"] = rows
    ch["eff_is_trading_day"] = [cal[t] == e if t is not None else False for t, e in zip(ch.t, ch.eff)]
    return ch


def audit(ev, side, cal, AO, AC, info, succ):
    out = []
    for _, e in ev.iterrows():
        t = e.ticker
        st, detail = coverage_status(t, e["name"], e.eff, cal, AO, AC, info)
        if st.startswith("kept") and t in succ:
            detail = f"via successor ticker {succ[t]}: {detail}"
        # entry availability at T+1 open and T close
        j = e.j
        tt = int(e.t)
        entry_ok = tt + 1 < len(cal) and np.isfinite(AO.values[tt + 1, j])
        if st.startswith("kept") and not entry_ok:
            st = "missing_no_price_at_entry"
        out.append({"eff": str(e.eff.date()), "ticker": t, "name": e["name"], "reason": e.reason, "cls": e.cls,
                    "side": side, "status": st, "detail": detail})
    return pd.DataFrame(out)


def rf_series(cal):
    tb = pd.read_csv(ROOT / "data" / "spl125" / "DGS3MO.csv")
    tb.columns = ["date", "rate"]
    tb["date"] = pd.to_datetime(tb["date"])
    tb["rate"] = pd.to_numeric(tb["rate"], errors="coerce")
    tb = tb.dropna().set_index("date")["rate"].sort_index()
    r = tb.reindex(cal.union(tb.index)).ffill().reindex(cal)
    # annual percent -> daily return
    return ((1 + r / 100.0) ** (1 / ANN) - 1).values, r


def period_mask(cal, p):
    a, b = PERIODS[p]
    return (cal >= a) & (cal <= b)


def fmt_pct(x):
    return None if x is None else round(100 * x, 2)


# ------------------------------------------------------------------ main
def main():
    rng = np.random.default_rng(SEED)
    ch = load_changes()
    succ = json.loads((D / "successor_map.json").read_text()) if (D / "successor_map.json").exists() else {}
    succ["SAI"] = "LDOS"  # old SAIC (deleted 2013-09-20) continued as Leidos; Yahoo SAI is the 2013 spin-off

    spy_df, _ = load_yahoo("SPY")
    cal = spy_df.index[(spy_df.index >= "2009-06-01") & (spy_df.index <= END)]
    tickers = sorted((set(ch["add"]) | set(ch["rem"])) - {""})
    AO, AC, CL, VO, info = build_panel(tickers, cal)
    bench_ao, bench_ac = {}, {}
    for b in BENCH:
        df, _ = load_yahoo(b)
        fac = df["adjclose"] / df["close"]
        bench_ao[b] = (df["open"].where(df["open"] > 0, df["close"]) * fac).reindex(cal).values
        bench_ac[b] = df["adjclose"].reindex(cal).values
    B = {b: {"o": bench_ao[b], "c": bench_ac[b]} for b in BENCH}
    rf, rf_pct = rf_series(cal)
    n = len(cal)
    col = {t: i for i, t in enumerate(tickers)}

    ch = prep_events(ch, cal, AO, AC, info)
    n_nontrading = int((~ch.eff_is_trading_day).sum())

    rem = ch[ch.rem != ""].copy()
    rem["ticker"] = rem.rem
    rem["name"] = rem.remn
    rem["j"] = rem.ticker.map(col)
    adds = ch[ch.apply(addition_ok, axis=1)].copy()
    adds["ticker"] = adds["add"]
    adds["name"] = adds.addn
    adds["j"] = adds.ticker.map(col)
    dels = rem[rem.cls.isin(DEMOTION)].copy()
    strict = rem[rem.cls.isin({"demotion_mktcap", "demotion_blank"})].copy()

    aud_d = audit(dels, "deletion", cal, AO, AC, info, succ)
    aud_a = audit(adds, "addition", cal, AO, AC, info, succ)
    dels = dels.reset_index(drop=True); adds = adds.reset_index(drop=True); strict = strict.reset_index(drop=True)
    dels["status"] = aud_d.status.values
    adds["status"] = aud_a.status.values
    kept_d = dels[dels.status.str.startswith("kept")].copy()
    kept_a = adds[adds.status.str.startswith("kept")].copy()
    strict_kept = strict[strict.apply(lambda e: coverage_status(e.ticker, e["name"], e.eff, cal, AO, AC, info)[0].startswith("kept"), axis=1)].copy()

    def cov_block(a):
        tot = len(a)
        kept = int(a.status.str.startswith("kept").sum())
        by = a.status.value_counts().to_dict()
        yr = {}
        for y, g in a.groupby(pd.to_datetime(a.eff).dt.year):
            yr[int(y)] = {"total": int(len(g)), "kept": int(g.status.str.startswith("kept").sum())}
        per = {}
        for p, (s0, s1) in PERIODS.items():
            g = a[(a.eff >= s0) & (a.eff <= s1)]
            per[p] = {"total": int(len(g)), "kept": int(g.status.str.startswith("kept").sum()),
                      "rate": float(g.status.str.startswith("kept").mean()) if len(g) else None}
        return {"total": tot, "kept": kept, "rate": kept / tot if tot else None, "by_status": by, "by_year": yr, "by_period": per}

    coverage = {"deletions_broad_non_ma": cov_block(aud_d), "additions": cov_block(aud_a)}
    strict_aud = aud_d[aud_d.cls.isin(["demotion_mktcap", "demotion_blank"])]
    coverage["deletions_strict_mktcap"] = cov_block(strict_aud)
    coverage["missing_deletions"] = aud_d[~aud_d.status.str.startswith("kept")][["eff", "ticker", "name", "cls", "status", "detail"]].to_dict("records")
    coverage["name_mismatch_kept"] = pd.concat([aud_d, aud_a])[lambda d: d.status == "kept_name_mismatch"][["eff", "ticker", "side", "detail"]].to_dict("records")
    coverage["successor_map"] = succ
    coverage["removal_classes"] = rem.cls.value_counts().to_dict()
    coverage["classification_samples"] = rem.groupby("cls").head(4)[["date", "rem", "remn", "reason", "cls"]].to_dict("records")

    # ---------------- volume alignment diagnostic
    VOv = VO.values
    offs = list(range(-10, 6))
    def relvol(ev):
        rows = []
        for _, e in ev.iterrows():
            t, j = int(e.t), int(e.j)
            if t - 70 < 0 or t + 6 >= n:
                continue
            base = np.nanmedian(VOv[t - 70:t - 10, j])
            if not np.isfinite(base) or base <= 0:
                continue
            rows.append([VOv[t + o, j] / base for o in offs])
        return np.array(rows, float)
    align = {}
    for nm, ev in (("deletions_non_ma", kept_d), ("additions", kept_a)):
        rv = relvol(ev)
        med = np.nanmedian(rv, axis=0)
        peak = [offs[int(np.nanargmax(r))] for r in rv]
        align[nm] = {"n": int(len(rv)), "median_rel_volume_by_offset": {str(o): float(m) for o, m in zip(offs, med)},
                     "peak_day_counts": {str(o): int(sum(p == o for p in peak)) for o in offs},
                     "share_peak_on_T_minus_1": float(np.mean([p == -1 for p in peak])),
                     "share_peak_on_T": float(np.mean([p == 0 for p in peak])),
                     "share_vol_Tm1_gt_T": float(np.mean(rv[:, offs.index(-1)] > rv[:, offs.index(0)]))}
    # 10 random events (5 deletions, 5 additions), seed fixed
    ex = []
    rsel = np.random.default_rng(138)
    for nm, ev in (("deletion", kept_d), ("addition", kept_a)):
        idx = rsel.choice(len(ev), 5, replace=False)
        for i in idx:
            e = ev.iloc[int(i)]
            t, j = int(e.t), int(e.j)
            base = np.nanmedian(VOv[t - 70:t - 10, j])
            rel = {str(o): float(VOv[t + o, j] / base) for o in range(-3, 3)}
            pk = max(rel, key=lambda k: rel[k] if np.isfinite(rel[k]) else -1)
            ex.append({"side": nm, "ticker": e.ticker, "wiki_date": str(e.eff.date()), "T_eff": str(cal[t].date()),
                       "T_eff_minus_1": str(cal[t - 1].date()), "reason": e.reason, "rel_volume": rel, "peak_offset": int(pk)})
    align["examples"] = ex
    align["effective_dates_not_trading_days"] = n_nontrading

    # ---------------- pre-effective diagnostic (NON-TRADABLE)
    pre = {}
    for nm, ev in (("deletions_non_ma", kept_d), ("additions", kept_a)):
        pre[nm] = {}
        for p in ("is", "oos"):
            s0, s1 = PERIODS[p]
            g = ev[(ev.eff >= s0) & (ev.eff <= s1)]
            for (a_off, b_off) in ((-20, -1), (-10, -1), (-5, -1), (-1, 0), (-1, 1)):
                ars, cls_, raw = [], [], []
                for _, e in g.iterrows():
                    t, j = int(e.t), int(e.j)
                    a, b = t + a_off, t + b_off
                    p0, p1 = AC.values[a, j], AC.values[b, j]
                    if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                        r = p1 / p0 - 1
                        ars.append(r - (bench_ac["SPY"][b] / bench_ac["SPY"][a] - 1)); cls_.append(t); raw.append(r)
                s = summarize_events(ars, cls_, rng)
                s["mean_raw"] = float(np.mean(raw)) if raw else None
                pre[nm][f"{p}_closeT{a_off:+d}_to_closeT{b_off:+d}"] = s

    # pre-effective selloff filter value: close(T-1)/close(T-11) - 1 (known before T+1 open entry)
    def pre_ret(ev):
        vals = []
        for _, e in ev.iterrows():
            t, j = int(e.t), int(e.j)
            p0, p1 = AC.values[t - 11, j], AC.values[t - 1, j]
            vals.append(p1 / p0 - 1 if np.isfinite(p0) and np.isfinite(p1) and p0 > 0 else np.nan)
        return np.array(vals)
    kept_d["pre_ret"] = pre_ret(kept_d)
    strict_kept["pre_ret"] = pre_ret(strict_kept)

    # ---------------- event study
    ES = {}
    modes = ["open1", "close0", "close1"]
    def study(ev, sign, holds, label, mode_list=modes):
        res = {}
        for mode in mode_list:
            for H in holds:
                er = event_returns(ev, AO, AC, B, H, mode)
                for p in ("is", "oos", "sub2023"):
                    s0, s1 = PERIODS[p]
                    m = ((ev.eff >= s0) & (ev.eff <= s1)).values
                    for bn in ("SPY", "IWM", "IJH"):
                        ar = (er.r - er["b_" + bn]).values[m]
                        s = summarize_events(ar, ev.t.values[m], rng, sign)
                        s["n_terminal_exits"] = int(er.terminal.values[m].sum())
                        res[f"{mode}|H{H}|{p}|{bn}"] = s
        ES[label] = res
    study(kept_d, 1.0, H_DEL, "long_deletions_non_ma")
    study(strict_kept, 1.0, H_DEL, "long_deletions_strict_mktcap", ["open1"])
    study(kept_d[kept_d.pre_ret < 0], 1.0, H_DEL, "long_deletions_pre_neg", ["open1"])
    study(kept_d[kept_d.pre_ret < -0.05], 1.0, H_DEL, "long_deletions_pre_lt_m5", ["open1"])
    study(kept_a, -1.0, H_ADD, "short_additions")
    study(kept_a, 1.0, [20, 60], "long_additions_control", ["open1"])
    # paired: deletion AR minus addition AR, clustered by date; report per-leg difference of means as well
    pair = {}
    for H in H_DEL:
        ed = event_returns(kept_d, AO, AC, B, H, "open1")
        ea = event_returns(kept_a, AO, AC, B, H, "open1")
        for p in ("is", "oos", "sub2023"):
            s0, s1 = PERIODS[p]
            md = ((kept_d.eff >= s0) & (kept_d.eff <= s1)).values
            ma = ((kept_a.eff >= s0) & (kept_a.eff <= s1)).values
            for bn in ("SPY", "IWM"):
                vd = (ed.r - ed["b_" + bn]).values[md]; cd = kept_d.t.values[md]
                va = (ea.r - ea["b_" + bn]).values[ma]; ca = kept_a.t.values[ma]
                okd, oka = np.isfinite(vd), np.isfinite(va)
                vd, cd, va, ca = vd[okd], cd[okd], va[oka], ca[oka]
                # cluster bootstrap of mean(del) - mean(add), resampling event dates
                uc = np.unique(np.concatenate([cd, ca]))
                sd = pd.Series(vd).groupby(cd).sum().reindex(uc, fill_value=0).values
                nd = pd.Series(vd).groupby(cd).size().reindex(uc, fill_value=0).values
                sa = pd.Series(va).groupby(ca).sum().reindex(uc, fill_value=0).values
                na = pd.Series(va).groupby(ca).size().reindex(uc, fill_value=0).values
                diffs = []
                for b in range(N_EVBOOT):
                    ii = rng.integers(0, len(uc), len(uc))
                    if nd[ii].sum() == 0 or na[ii].sum() == 0:
                        continue
                    diffs.append(sd[ii].sum() / nd[ii].sum() - sa[ii].sum() / na[ii].sum())
                diffs = np.array(diffs)
                obs = vd.mean() - va.mean()
                pair[f"H{H}|{p}|{bn}"] = {"n_del": int(len(vd)), "n_add": int(len(va)), "mean_del_ar": float(vd.mean()),
                                          "mean_add_ar": float(va.mean()), "diff": float(obs),
                                          "ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                                          "p_pos": float((1 + np.sum((diffs - obs) >= obs)) / (len(diffs) + 1))}
    ES["paired_long_deletion_short_addition"] = pair

    # ---------------- survivorship stress (event level)
    surv = {}
    miss_d = dels[~dels.status.str.startswith("kept")]
    for H in H_DEL:
        er = event_returns(kept_d, AO, AC, B, H, "open1")
        for p in ("is", "oos", "sub2023", "full"):
            if p == "full":
                md = np.ones(len(kept_d), bool); mm = np.ones(len(miss_d), bool)
            else:
                s0, s1 = PERIODS[p]
                md = ((kept_d.eff >= s0) & (kept_d.eff <= s1)).values
                mm = ((miss_d.eff >= s0) & (miss_d.eff <= s1)).values
            for bn in ("SPY", "IWM"):
                base = (er.r - er["b_" + bn]).values[md]
                base = base[np.isfinite(base)]
                cl_base = kept_d.t.values[md][np.isfinite((er.r - er["b_" + bn]).values[md])]
                row = {"n_kept": int(len(base)), "n_missing": int(mm.sum()), "mean_kept": float(base.mean()) if len(base) else None}
                for loss in (-0.5, -1.0):
                    imp = []
                    for _, e in miss_d[mm].iterrows():
                        t = int(e.t); a, b = t + 1, t + 1 + H
                        if b < n:
                            imp.append(loss - (bench_ao[bn][b] / bench_ao[bn][a] - 1))
                    allv = np.concatenate([base, np.array(imp)])
                    row[f"mean_worst_{int(-loss * 100)}"] = float(allv.mean()) if len(allv) else None
                surv[f"H{H}|{p}|{bn}"] = row

    # ---------------- calendar-time portfolios
    K = len(tickers)
    AOv = AO.values
    def positions_for(ev, sgn, H, mode="open1"):
        pos = []
        for _, e in ev.iterrows():
            t, j = int(e.t), int(e.j)
            if mode == "open1":
                a, b = t + 1, t + 1 + H
            if a >= n - 1:
                continue
            if not (np.isfinite(AOv[a, j]) and AOv[a, j] > 0):
                continue
            pos.append((j, a, b, sgn))
        return pos

    sleeves = {}
    def add_sleeve(sid, family, kind, L, Sh, H, primary=True):
        sleeves[sid] = {"family": family, "kind": kind, "H": H, "L": L, "Sh": Sh, "primary": primary}

    for H in H_DEL:
        add_sleeve(f"LDEL_H{H}", "long_deletions", "long", kept_d, None, H)
        add_sleeve(f"LDEL_PRENEG_H{H}", "long_deletions_pre_neg", "long", kept_d[kept_d.pre_ret < 0], None, H)
        add_sleeve(f"LDEL_PREM5_H{H}", "long_deletions_pre_lt_m5", "long", kept_d[kept_d.pre_ret < -0.05], None, H)
        add_sleeve(f"PAIR_H{H}", "paired_long_del_short_add", "ls", kept_d, kept_a, H)
        add_sleeve(f"LDEL_STRICT_H{H}", "long_deletions_strict_mktcap", "long", strict_kept, None, H, primary=False)
    for H in H_ADD:
        add_sleeve(f"SADD_H{H}", "short_additions", "short", None, kept_a, H)
    for H in (20, 60):
        add_sleeve(f"LADD_H{H}", "long_additions_control", "long", kept_a, None, H)

    spy_cc = np.zeros(n); iwm_cc = np.zeros(n)
    spy_cc[1:] = bench_ac["SPY"][1:] / bench_ac["SPY"][:-1] - 1
    iwm_cc[1:] = bench_ac["IWM"][1:] / bench_ac["IWM"][:-1] - 1
    ijh_cc = np.zeros(n); ijh_cc[1:] = bench_ac["IJH"][1:] / bench_ac["IJH"][:-1] - 1
    benches = {"SPY": spy_cc, "IWM": iwm_cc, "IJH": ijh_cc}

    boot_idx = {}
    for p in PERIODS:
        m = period_mask(cal, p)
        m[0] = False
        boot_idx[p] = (m, stationary_indices(int(m.sum()), N_BOOT, MEAN_BLOCK, np.random.default_rng(SEED + 7)))

    results = {}
    series_store = {}
    for sid, s in sleeves.items():
        L = s["L"] if s["L"] is not None else kept_d.iloc[:0]
        Sh = s["Sh"] if s["Sh"] is not None else kept_a.iloc[:0]
        pos = positions_for(L, 1.0, s["H"]) + positions_for(Sh, -1.0, s["H"])
        ret, traded, gross, npos, contrib = simulate(pos, s["kind"], AO, AC, rf, K)
        series_store[sid] = (ret, traded, gross, npos, contrib, pos)
        r = {"family": s["family"], "kind": s["kind"], "H": s["H"], "primary": s["primary"],
             "n_long_events": int(len(L)), "n_short_events": int(len(Sh)), "n_positions": len(pos)}
        for c in (COST, STRESS):
            net = ret - traded * c / 1e4
            for p in PERIODS:
                m, IDX = boot_idx[p]
                bs = boot_stats(net[m], rf[m], {k: v[m] for k, v in benches.items()}, IDX)
                pf = perf(net[m], rf[m])
                yrs = m.sum() / ANN
                bs.update(pf)
                bs["avg_gross_exposure"] = float(gross[m].mean())
                bs["avg_positions"] = float(npos[m].mean())
                bs["share_days_invested"] = float((gross[m] > 0).mean())
                bs["turnover_one_way_per_year"] = float(traded[m].sum() / 2 / yrs)
                for bn in ("SPY", "IWM"):
                    bs[f"{bn}_sharpe"] = sharpe((benches[bn] - rf)[m])
                    bs[f"{bn}_cagr"] = perf(benches[bn][m], rf[m])["cagr"]
                r[f"c{int(c)}_{p}"] = bs
        # gross (0 cost)
        for p in PERIODS:
            m, _ = boot_idx[p]
            r[f"gross_{p}"] = {"sharpe": sharpe((ret - rf)[m]), "cagr": perf(ret[m], rf[m])["cagr"]}
        # break-even cost per side: cost where mean daily excess over T-bills = 0 (full sample and OOS)
        for p in ("oos", "full"):
            if p == "full":
                m = np.ones(n, bool); m[0] = False; m &= (cal >= START)
            else:
                m, _ = boot_idx[p]
            ex = np.mean((ret - rf)[m]); tr = np.mean(traded[m])
            r[f"breakeven_bps_{p}"] = float(ex / tr * 1e4) if tr > 0 else None
        # yearly OOS
        net10 = ret - traded * COST / 1e4
        yearly = {}
        for y in range(2020, 2027):
            m = (cal.year == y)
            if m.sum() < 20:
                continue
            eq = np.prod(1 + net10[m]) - 1
            yearly[y] = {"ret": float(eq), "spy": float(np.prod(1 + spy_cc[m]) - 1), "iwm": float(np.prod(1 + iwm_cc[m]) - 1),
                         "tbill": float(np.prod(1 + rf[m]) - 1), "sharpe_excess": sharpe((net10 - rf)[m]),
                         "avg_gross_exposure": float(gross[m].mean())}
        r["yearly_oos_10bps"] = yearly
        # contribution concentration: top 5 names share of gross pnl (full)
        cc = contrib.copy()
        order = np.argsort(cc)[::-1]
        tot = cc.sum()
        r["top5_contrib"] = {"tickers": [tickers[i] for i in order[:5]], "share_of_total": float(cc[order[:5]].sum() / tot) if tot != 0 else None}
        results[sid] = r

    # BH across primary pre-registered sleeves on OOS one-sided p (excess Sharpe > 0) at 10 bps
    prim = [sid for sid in sleeves if sleeves[sid]["primary"]]
    q = bh([results[s]["c10_oos"]["p_sharpe"] for s in prim])
    for s, qq in zip(prim, q):
        results[s]["bh_q_sharpe"] = float(qq)
    q2 = bh([results[s]["c10_oos"]["p_diff_SPY"] for s in prim])
    for s, qq in zip(prim, q2):
        results[s]["bh_q_diff_spy"] = float(qq)
    for sid in sleeves:
        r = results[sid]
        o = r["c10_oos"]
        lo = r["kind"] == "long"
        r["passes_primary"] = bool(r["primary"] and o["sharpe_ci"][0] > 0 and r.get("bh_q_sharpe", 1) < 0.05 and
                                  ((not lo) or o["sharpe_diff_SPY_ci"][0] > 0))

    # ---------------- portfolio survivorship stress: inject missing deletions with terminal loss
    # Each missing deletion is given a synthetic path: flat until the last day of its holding window, then a
    # one-day drop to -50% / -100% (conservative for the long sleeve), using the missing ticker's own column
    # if unused, else skipped. Implemented at event level above; portfolio-level approximation below.
    psurv = {}
    for H in H_DEL:
        sid = f"LDEL_H{H}"
        ret, traded, gross, npos, contrib, pos = series_store[sid]
        for loss in (-0.5, -1.0):
            # build synthetic columns appended
            extra = []
            for _, e in miss_d.iterrows():
                t = int(e.t); a, b = t + 1, t + 1 + H
                if a < n - 1:
                    extra.append((a, min(b, n - 1)))
            if not extra:
                continue
            K2 = K + len(extra)
            AO2 = np.full((n, K2), np.nan); AC2 = np.full((n, K2), np.nan)
            AO2[:, :K] = AOv; AC2[:, :K] = AC.values
            pos2 = list(pos)
            for k, (a, b) in enumerate(extra):
                jj = K + k
                AO2[a:b, jj] = 100.0; AC2[a:b, jj] = 100.0
                AO2[b:, jj] = max(100.0 * (1 + loss), 0.01); AC2[b:, jj] = max(100.0 * (1 + loss), 0.01)  # -100% stored as -99.99% so the exit price stays valid
                # hold from a to b, exit at open b where the loss is realized
                pos2.append((jj, a, b, 1.0))
            AO2df = pd.DataFrame(AO2, index=cal); AC2df = pd.DataFrame(AC2, index=cal)
            r2, tr2, g2, np2, _ = simulate(pos2, "long", AO2df, AC2df, rf, K2)
            net = r2 - tr2 * COST / 1e4
            out = {}
            for p in ("oos", "full"):
                if p == "full":
                    m = np.ones(n, bool); m[0] = False; m &= cal >= START
                else:
                    m, _ = boot_idx[p]
                out[p] = {"sharpe": sharpe((net - rf)[m]), "cagr": perf(net[m], rf[m])["cagr"],
                          "sharpe_diff_SPY": sharpe((net - rf)[m]) - sharpe((spy_cc - rf)[m])}
            psurv[f"H{H}|loss{int(-loss * 100)}"] = out
            psurv[f"H{H}|loss{int(-loss * 100)}"]["n_injected"] = len(extra)

    bench_summary = {}
    for p in PERIODS:
        m, _ = boot_idx[p]
        bench_summary[p] = {bn: {"sharpe": sharpe((v - rf)[m]), **perf(v[m], rf[m])} for bn, v in benches.items()}
        bench_summary[p]["TBILL"] = {"cagr": perf(rf[m], rf[m])["cagr"]}

    meta = {"changes_rows": int(len(ch)), "removals": int(len(rem)), "additions_eligible": int(len(adds)),
            "deletions_non_ma_broad": int(len(dels)), "deletions_strict_mktcap": int(len(strict)),
            "kept_deletions": int(len(kept_d)), "kept_additions": int(len(kept_a)),
            "calendar_start": str(cal[0].date()), "calendar_end": str(cal[-1].date()),
            "primary_sleeves": prim, "n_primary_sleeves": len(prim),
            "n_pass": int(sum(results[s]["passes_primary"] for s in prim))}
    out = {"meta": meta, "coverage": coverage, "alignment": align, "pre_effective_diagnostic": pre, "event_study": ES,
           "survivorship_event_stress": surv, "survivorship_portfolio_stress": psurv, "bench": bench_summary,
           "sleeves": results}
    OUT_JSON.write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("primary sleeves", len(prim), "passes", meta["n_pass"])
    print(json.dumps(coverage["deletions_broad_non_ma"]["by_status"]))
    print("deletion coverage", coverage["deletions_broad_non_ma"]["kept"], "/", coverage["deletions_broad_non_ma"]["total"])


if __name__ == "__main__":
    main()
