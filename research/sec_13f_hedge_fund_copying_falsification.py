#!/usr/bin/env python3
"""SEC Form 13F-HR hedge-fund consensus / conviction / fresh-initiation / crowding-fade copying falsification.

$0 offline test. Inputs (all local, gitignored):
- data/spl141/holdings.csv.gz: parsed 13F-HR information tables for the 20-fund roster (2017-Q3..2026-Q3),
  pulled from data.sec.gov / www.sec.gov with a declared User-Agent (see data/spl141/pull_13f.py).
- data/spl141/openfigi_cusip.json.gz, openfigi_cusip_pass2.json.gz: OpenFIGI public CUSIP -> ticker mapping.
- Prices: data/spl105 + data/spl106 (S&P 500 Yahoo daily), data/spl120/prices.lzma, data/spl122/yahoo_extra_compact.lzma,
  data/spl141/yahoo_missing_compact.lzma + yahoo_alias_compact.lzma (bounded Yahoo downloads of missing tickers),
  benchmarks SPY/QQQ (data/spl101), RSP (data/spl141/yahoo_RSP.json.gz), FRED DGS3MO (data/spl125).

Timing: every quarterly sleeve rebalances at the open of the first trading day strictly AFTER the last
roster 13F-HR filing for that quarter (max filingDate + 1 open). Event sleeves enter at filing_date + 1 open.
Weights are normalized within each filing (value / sum(value)), so the Jan-2023 SEC value unit change is irrelevant.

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/sec_13f_hedge_fund_copying_falsification.py
writes data/spl141/results.json (gitignored).
"""
from __future__ import annotations

import gzip
import json
import lzma
import math
import os
import re
import struct
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "spl141"
OUT_JSON = D / "results.json"

START, END = "2018-01-01", "2026-12-24"
IS = ("2018-01-01", "2022-12-31")
OOS = ("2023-01-01", "2026-12-24")
PERIODS = {"is": IS, "oos": OOS}
ANN = 252
COST = 10.0
STRESS = 20.0
N_BOOT = 2000
MEAN_BLOCK = 21
SEED = 20261228

ROSTER = {
    "BRK": ("Berkshire Hathaway", ["0001067983"]),
    "PS": ("Pershing Square", ["0001336528", "0002026053"]),
    "APPALOOSA": ("Appaloosa", ["0001656456"]),
    "BAUPOST": ("Baupost Group", ["0001061768"]),
    "THIRDPOINT": ("Third Point", ["0001040273"]),
    "GREENLIGHT": ("Greenlight Capital", ["0001079114"]),
    "LONEPINE": ("Lone Pine Capital", ["0001061165"]),
    "VIKING": ("Viking Global Investors", ["0001103804"]),
    "COATUE": ("Coatue Management", ["0001135730"]),
    "TIGER": ("Tiger Global Management", ["0001167483"]),
    "MAVERICK": ("Maverick Capital", ["0000934639"]),
    "VALUEACT": ("ValueAct Holdings", ["0001418814"]),
    "AKRE": ("Akre Capital Management", ["0001112520"]),
    "TCI": ("TCI Fund Management", ["0001647251"]),
    "DUQUESNE": ("Duquesne Family Office", ["0001536411"]),
    "SCION": ("Scion Asset Management", ["0001649339"]),
    "SOROS": ("Soros Fund Management", ["0001029160"]),
    "GLENVIEW": ("Glenview Capital Management", ["0001138995"]),
    "STARBOARD": ("Starboard Value", ["0001517137"]),
    "ELLIOTT": ("Elliott Management", ["0001048445", "0001791786"]),
}

# Manual CUSIP -> ticker aliases for positions OpenFIGI no longer links to a US composite
# (mostly acquired/renamed issuers) where the identity is unambiguous from issuer + class.
MANUAL = {
    "13645T100": "CP", "G5480U120": "LBTYK", "G61188127": "LBTYK", "G5480U104": "LBTYA", "G61188101": "LBTYA",
    "G7997R103": "STX", "N07059210": "ASML", "G3643J108": "FLUT", "11271J107": "BN", "112585104": "BAM",
    "90130A101": "FOXA", "90130A200": "FOX", "741503403": "BKNG", "339041105": "CPAY", "G1151C101": "ACN",
    "73935A104": "QQQ", "26078J100": "DWDP", "021346101": "AABA", "00507V109": "ATVI", "G0177J108": "AGN",
    "913017109": "UTX", "90184L102": "TWTR", "03965L100": "ARNC", "871503108": "SYMC", "42809H107": "HES",
    "156782104": "CERN", "177376100": "CTXS", "124857202": "CBS", "92556H206": "VIAC", "292505104": "ECA",
    "00817Y108": "AET", "151020104": "CELG", "723787107": "PXD", "848637104": "SPLK", "25470F104": "DISCA",
    "25470F302": "DISCK", "887317303": "TWX", "531229607": "LSXMK", "531229409": "LSXMA", "531229813": "LSXMA",
    "531229789": "LSXMK", "74915M100": "QRTEA", "20854L108": "CEIX", "N59465109": "MYL", "48248M102": "KKR",
    "90347A100": "UBNT", "436440101": "HOLX", "77543R102": "ROKU", "03662Q105": "ANSS", "30063P105": "EXAS",
    "09073M104": "TECH", "89055F103": "BLD", "88337F105": "ODP", "H42097107": "UBS", "G25839104": "CCEP",
    "N3168P101": "FER", "647581107": "EDU", "G4412G101": "HLF", "G81276100": "SIG", "931427108": "WBA",
    "649445103": "NYCB", "91911K102": "VRX", "081437105": "BMS", "74876Y101": "Q", "30219G108": "ESRX",
    "254709108": "DFS", "755111507": "RTN", "50540R409": "LH", "444097109": "HPP", "912909108": "X",
    "127097103": "COG", "017175100": "Y", "82481R106": "SHPG", "G6518L108": "NLSN", "G46188101": "HZNP",
    "N6596X109": "NXPI", "G5876H105": "MRVL", "G97822103": "PRGO", "G96629103": "WTW", "G7945M107": "STX",
    "G6683N103": "NU", "L8681T102": "SPOT", "G25508105": "CRH", "H1467J104": "CB", "G29183103": "ETN",
    "285512109": "EA", "74736K101": "QRVO", "934423104": "WBD", "530307305": "LBRDK", "512807108": "LRCX",
    "49177J102": "KVUE", "26614N102": "DD", "881624209": "TEVA", "127686103": "CZR", "01626W101": "ALIT",
    "91325V108": "UNIT", "G21810109": "CLVT", "M98068105": "WIX", "N00985106": "AER", "44267D107": "HHC",
    "037612306": "APO", "03768E105": "APO", "G8267P108": "SW", "G6095L109": "APTV", "G06242104": "TEAM",
    "Y2573F102": "FLEX", "G8807B106": "TBPH", "369604103": "GE", "670100205": "NVO", "046353108": "AZN",
}

NON_COMMON_RE = re.compile(r"\b(PREF|PFD|PREFERRED|NOTE|NOTES|BOND|DEBENTURE|WARRANT|WT|RIGHT|RIGHTS)\b|\*W|\bW EXP", re.I)


def jload(p):
    p = Path(p)
    if str(p).endswith(".gz"):
        return json.loads(gzip.open(p).read())
    return json.loads(p.read_text())


# ------------------------------------------------------------------ prices
def load_yahoo_json(path):
    d = jload(path)
    res = d.get("chart", {}).get("result")
    if not res or not res[0].get("timestamp"):
        return None
    d = res[0]
    q = d["indicators"]["quote"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    adj = d["indicators"].get("adjclose", [{}])[0].get("adjclose")
    df = pd.DataFrame({"open": q["open"], "close": q["close"], "adjclose": adj if adj is not None else q["close"]}, index=idx)
    return clean_px(df)


def clean_px(df):
    df = df[~df.index.duplicated(keep="last")]
    df = df.dropna(subset=["close", "adjclose"])
    df = df[(df.close > 0) & (df.adjclose > 0)].copy()
    df["open"] = df["open"].where(df["open"] > 0, df["close"])
    return df


def load_spl120():
    with lzma.open(ROOT / "data" / "spl120" / "prices.lzma") as f:
        n = int.from_bytes(f.read(8), "little")
        meta = json.loads(f.read(n))
        rest = f.read()
    N = meta["n"]
    a = np.frombuffer(rest[:N * 6], dtype="<i2").reshape(N, 3).astype("float64")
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
                         "open": px[:, 0], "close": px[:, 1], "adjclose": px[:, 2]})


def load_compact(path, ncols):
    raw = lzma.open(path).read()
    ml = struct.unpack("<I", raw[:4])[0]
    meta = json.loads(raw[4:4 + ml])
    pos = 4 + ml
    frames = []
    for t, n in zip(meta["tickers"], meta["n"]):
        dd = np.frombuffer(raw, dtype="<u2", count=n, offset=pos).astype("int64"); pos += 2 * n
        cols = []
        for _ in range(ncols):
            cols.append(np.frombuffer(raw, dtype="<f4", count=n, offset=pos).astype("float64")); pos += 4 * n
        df = pd.DataFrame({"date": pd.to_datetime(dd, unit="D"), "open": cols[0], "close": cols[1], "adjclose": cols[2]})
        df["ticker"] = t
        frames.append(df)
    px = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["date", "open", "close", "adjclose", "ticker"])
    px = px[(px.close > 0) & (px.adjclose > 0)]
    return px, meta.get("status", {})


class PriceBook:
    """Ticker -> DataFrame(open, close, adjclose). Priority: S&P500 files, bounded downloads, spl120, spl122."""

    def __init__(self):
        self.frames = {}
        self.src = {}
        self.names = {}
        self.rejected = {}

    def _ok(self, df):
        return df is not None and len(df) >= 30

    def add(self, t, df, src):
        if t in self.frames:
            return
        if not self._ok(df):
            if df is not None:
                self.rejected.setdefault(t, f"{src}: only {len(df)} rows ({df.index.min().date() if len(df) else '-'}..{df.index.max().date() if len(df) else '-'})")
            return
        self.frames[t] = df
        self.src[t] = src

    def build(self, wanted):
        for d in ("spl105", "spl106"):
            for t in sorted(wanted):
                for ext in (".json", ".json.gz"):
                    f = ROOT / "data" / d / f"yahoo_{t}{ext}"
                    if f.exists():
                        self.add(t, load_yahoo_json(f), d)
                        break
        for fn in ("yahoo_missing_compact.lzma", "yahoo_alias_compact.lzma"):
            px, st = load_compact(D / fn, 3)
            for t, g in px.groupby("ticker"):
                if t in wanted:
                    self.add(t, clean_px(g.set_index("date")[["open", "close", "adjclose"]].sort_index()), "spl141_dl")
            for t, s in st.items():
                if isinstance(s, dict) and s.get("name"):
                    self.names.setdefault(t, s["name"])
        p120 = load_spl120()
        for t, g in p120[p120.ticker.isin(wanted)].groupby("ticker"):
            self.add(t, clean_px(g.set_index("date")[["open", "close", "adjclose"]].sort_index()), "spl120")
        x, st = load_compact(ROOT / "data" / "spl122" / "yahoo_extra_compact.lzma", 4)
        for t, g in x[x.ticker.isin(wanted)].groupby("ticker"):
            self.add(t, clean_px(g.set_index("date")[["open", "close", "adjclose"]].sort_index()), "spl122")
        for t, v in st.items():
            if isinstance(v, dict) and v.get("name"):
                self.names.setdefault(t, v["name"])
        s = pd.read_parquet(ROOT / "data" / "spl120" / "yahoo_status.parquet")
        for r in s.itertuples(index=False):
            if isinstance(r.name, str):
                self.names.setdefault(r.ticker, r.name)
        return self

    def __contains__(self, t):
        return t in self.frames


# ------------------------------------------------------------------ holdings
def load_holdings():
    h = pd.read_csv(D / "holdings.csv.gz", dtype={"cusip": str, "cik": str}).fillna("")
    h = h[h.form == "13F-HR"].copy()
    h["value"] = pd.to_numeric(h.value, errors="coerce").fillna(0.0)
    h["shares"] = pd.to_numeric(h.shares, errors="coerce").fillna(0.0)
    n_all = len(h)
    eq = h[(h.putCall == "") & (h.shtype == "SH")].copy()
    noncommon = eq.cls.str.contains(NON_COMMON_RE)
    stats = dict(rows_13f_hr=int(n_all), rows_put_call=int((h.putCall != "").sum()),
                 rows_prn=int((h.shtype == "PRN").sum()), rows_noncommon_titles=int(noncommon.sum()))
    eq = eq[~noncommon].copy()
    # one filing per fund-quarter: Elliott old CIK filed 1-row zero-value placeholders in 2020 overlap;
    # Pershing Square Inc. filed 1-row duplicates while Pershing Square LP still filed -> keep the larger filing.
    eq["fv"] = eq.groupby("acc").value.transform("sum")
    keep = eq.groupby(["fund", "period", "acc"]).fv.first().reset_index()
    keep = keep.sort_values("fv").groupby(["fund", "period"]).tail(1)
    eq = eq[eq.acc.isin(set(keep.acc))].copy()
    g = eq.groupby(["fund", "period", "acc", "filingDate", "cusip"], as_index=False).agg(
        value=("value", "sum"), shares=("shares", "sum"), issuer=("issuer", "first"), cls=("cls", "first"))
    g["w"] = g.value / g.groupby("acc").value.transform("sum")
    return g, stats


# ------------------------------------------------------------------ mapping
def yt(t):
    return (t or "").strip().upper().replace("/", "-").replace(".", "-")


def norm_name(s):
    s = str(s).upper().replace("&", " AND ")
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    stop = {"INC", "CORP", "CORPORATION", "CO", "LTD", "PLC", "THE", "COMPANY", "HOLDINGS", "HOLDING", "GROUP", "LLC",
            "LP", "SA", "NV", "AG", "NEW", "DEL", "COM", "CL", "CLASS", "SHS", "ORD", "HLDGS", "HLDG", "N", "V", "S",
            "A", "LIMITED", "INCORPORATED", "COS", "ADR", "SPONSORED"}
    return tuple(w for w in s.split() if w not in stop)


def build_mapping(g, book_has):
    figi = jload(D / "openfigi_cusip.json.gz")
    p2 = jload(D / "openfigi_cusip_pass2.json.gz")
    names = defaultdict(set)
    s = pd.read_parquet(ROOT / "data" / "spl120" / "yahoo_status.parquet")
    for r in s.itertuples(index=False):
        if isinstance(r.name, str):
            names[norm_name(r.name)].add(r.ticker)
    st = json.load(open(ROOT / "data" / "spl122" / "yahoo_extra_status.json"))
    for t, v in st.items():
        if v.get("name"):
            names[norm_name(v["name"])].add(t)
    ct = json.load(open(ROOT / "data" / "spl105" / "company_tickers.json"))
    for v in ct.values():
        names[norm_name(v["title"])].add(yt(v["ticker"]))
    info = g.groupby("cusip").agg(issuer=("issuer", "first"), cls=("cls", "first"))
    out = {}
    for c, r in info.iterrows():
        t, src = None, None
        us = figi.get(c, {}).get("us")
        if us:
            t, src = yt(us[0]["ticker"]), "openfigi_us"
        elif c in MANUAL:
            t, src = MANUAL[c], "manual_alias"
        else:
            cands = []
            for x in p2.get(c, []):
                tt = yt(re.sub(r"(USD|EUR|GBP|CHF|RUB)$", "", x[0] or "").rstrip("*"))
                if tt and tt not in cands:
                    cands.append(tt)
            nm = sorted(names.get(norm_name(r.issuer), set()))
            inpx = [x for x in cands if book_has(x)]
            if len(set(inpx)) == 1:
                t, src = inpx[0], "openfigi_other_listing"
            elif len(nm) == 1:
                t, src = nm[0], "issuer_name_match"
            elif cands:
                t, src = cands[0], "openfigi_other_listing_noprice"
            elif len(nm) > 1:
                t, src = None, "ambiguous_name"
            else:
                t, src = None, "unmapped"
        if c in MANUAL and src == "openfigi_us":
            pass
        out[c] = (t, src)
    return out


# ------------------------------------------------------------------ panel
class Panel:
    def __init__(self, cal, tickers, book):
        self.cal = cal
        self.tickers = list(tickers)
        self.col = {t: j for j, t in enumerate(self.tickers)}
        n, K = len(cal), len(self.tickers)
        AO = np.full((n, K), np.nan)
        AC = np.full((n, K), np.nan)
        self.first = np.full(K, n)
        self.last = np.full(K, -1)
        for t, j in self.col.items():
            df = book.frames.get(t)
            if df is None:
                continue
            f = (df.adjclose / df.close).values
            ao = pd.Series(df.open.values * f, index=df.index).reindex(cal)
            ac = pd.Series(df.adjclose.values, index=df.index).reindex(cal)
            AO[:, j] = ao.values
            AC[:, j] = ac.values
            ok = np.where(np.isfinite(AC[:, j]) & (AC[:, j] > 0))[0]
            if len(ok):
                self.first[j], self.last[j] = ok[0], ok[-1]
        self.AO, self.AC = AO, AC

    def available(self, j, d):
        """Tradable at the open of day d: has an open price on d (or the series is alive and open missing -> use close)."""
        if j is None or d >= len(self.cal):
            return False
        return self.first[j] <= d <= self.last[j] and (np.isfinite(self.AO[d, j]) or np.isfinite(self.AC[d, j]))


def simulate(panel, schedule, rf, cost_bps=0.0, long_short=False, spy_long=False, spy_col=None):
    """schedule: dict day_index -> (long_weights dict{j: w}, short_weights dict{j: w}); weights are targets at that open.
    Long-only: weights sum to <= 1, remainder in T-bills. Long/short: each leg scaled to 0.5 gross (dollar neutral),
    short proceeds earn 0%. spy_long: long leg is 0.5 SPY.
    Positions whose series ends are liquidated at the last available close (proceeds to cash / cover).
    Returns daily returns, daily traded notional, contribution per column."""
    cal = panel.cal
    n = len(cal)
    AO, AC = panel.AO, panel.AC
    K = AO.shape[1]
    ret = np.zeros(n)
    traded = np.zeros(n)
    contrib = np.zeros(K)
    w = np.zeros(K)
    exposure_log = []
    # filled prices
    ACf = pd.DataFrame(AC).ffill().values
    for d in range(1, n):
        # overnight: previous close -> today's open (use close if open missing)
        prev_c = ACf[d - 1]
        op = np.where(np.isfinite(AO[d]), AO[d], ACf[d])
        with np.errstate(invalid="ignore", divide="ignore"):
            r_on = np.where((prev_c > 0) & np.isfinite(op), op / prev_c - 1.0, 0.0)
        r_on = np.nan_to_num(r_on)
        pnl_on = w * r_on
        V = 1.0 + pnl_on.sum()
        w_open = w * (1 + r_on) / V if V != 0 else w
        contrib += pnl_on / max(V, 1e-12) * 0  # placeholder, replaced below
        if d in schedule:
            lw, sw = schedule[d]
            tgt = np.zeros(K)
            if long_short:
                if spy_long:
                    tgt[spy_col] += 0.5
                elif lw:
                    s = sum(lw.values())
                    for j, x in lw.items():
                        tgt[j] += 0.5 * x / s
                if sw:
                    s = sum(sw.values())
                    for j, x in sw.items():
                        tgt[j] -= 0.5 * x / s
            else:
                if lw:
                    s = sum(lw.values())
                    for j, x in lw.items():
                        tgt[j] += x / s
            tr = np.abs(tgt - w_open).sum()
            w_open = tgt
        else:
            tr = 0.0
            # forced liquidation of dead series at last close: handled at close below
        traded[d] += tr
        cl = ACf[d]
        with np.errstate(invalid="ignore", divide="ignore"):
            r_id = np.where((op > 0) & np.isfinite(cl), cl / op - 1.0, 0.0)
        r_id = np.nan_to_num(r_id)
        pnl_id = w_open * r_id
        V2 = 1.0 + pnl_id.sum()
        w_close = w_open * (1 + r_id) / V2 if V2 != 0 else w_open
        # liquidate names whose last day is today or earlier
        # series that stop before the sample end are liquidated at their last close; no terminal liquidation at END
        dead = (w_close != 0) & (panel.last < d + 1) & (panel.last >= 0) & (panel.last < n - 1)
        if dead.any():
            traded[d] += np.abs(w_close[dead]).sum()
            w_close = w_close.copy()
            w_close[dead] = 0.0
        long_exp = np.clip(w_close, 0, None).sum()
        cash = 1.0 - long_exp
        day_ret = V * V2 - 1.0 + cash * rf[d] - traded[d] * cost_bps / 1e4
        ret[d] = day_ret
        # contribution tracking (gross, approximate additive)
        contrib += pnl_on + pnl_id
        w = w_close
        exposure_log.append((np.clip(w, 0, None).sum(), -np.clip(w, None, 0).sum()))
    return ret, traded, contrib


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


def capm(r, b, rf):
    y = r - rf
    x = b - rf
    vx = np.var(x, ddof=1)
    beta = float(np.cov(y, x, ddof=1)[0, 1] / vx) if vx > 0 else np.nan
    alpha = float((np.mean(y) - beta * np.mean(x)) * ANN)
    resid = y - beta * x
    se = float(np.std(resid, ddof=1) / math.sqrt(len(y)) * ANN)
    return {"beta": beta, "alpha_ann": alpha, "alpha_t": alpha / se if se > 0 else np.nan,
            "corr": float(np.corrcoef(r, b)[0, 1])}


def rf_series(cal):
    tb = pd.read_csv(ROOT / "data" / "spl125" / "DGS3MO.csv")
    tb.columns = ["date", "rate"]
    tb["date"] = pd.to_datetime(tb["date"])
    tb["rate"] = pd.to_numeric(tb["rate"], errors="coerce")
    tb = tb.dropna().set_index("date")["rate"].sort_index()
    r = tb.reindex(cal.union(tb.index)).ffill().reindex(cal)
    return ((1 + r / 100.0) ** (1 / ANN) - 1).values


# ------------------------------------------------------------------ main
def next_trading_after(cal, dt):
    i = int(np.searchsorted(cal.values, np.datetime64(pd.Timestamp(dt)), side="right"))
    return i if i < len(cal) else None


def main():
    rng = np.random.default_rng(SEED)
    res = {"config": dict(start=START, end=END, is_=IS, oos=OOS, cost_bps=COST, stress_bps=STRESS, n_boot=N_BOOT,
                          mean_block=MEAN_BLOCK, seed=SEED)}
    g, hstats = load_holdings()
    res["holdings_stats"] = hstats

    spy = load_yahoo_json(ROOT / "data" / "spl101" / "yahoo_SPY.json")
    qqq = load_yahoo_json(ROOT / "data" / "spl101" / "yahoo_QQQ.json")
    rsp = load_yahoo_json(D / "yahoo_RSP.json.gz")
    cal = spy.index[(spy.index >= "2017-06-01") & (spy.index <= END)]
    rf_all = rf_series(cal)

    # preliminary mapping without price availability, then load prices for all candidate tickers
    prelim = build_mapping(g, lambda t: False)
    cand = set(t for t, s in prelim.values() if t)
    cand |= set(MANUAL.values())
    figi = jload(D / "openfigi_cusip.json.gz")
    p2 = jload(D / "openfigi_cusip_pass2.json.gz")
    for c, v in figi.items():
        for x in v.get("us", []):
            cand.add(yt(x["ticker"]))
    for c, lst in p2.items():
        for x in lst:
            cand.add(yt(re.sub(r"(USD|EUR|GBP|CHF|RUB)$", "", x[0] or "").rstrip("*")))
    book = PriceBook().build(cand | {"SPY", "QQQ", "RSP"})
    mapping = build_mapping(g, lambda t: t in book)
    g["ticker"] = [mapping.get(c, (None, None))[0] for c in g.cusip]
    g["map_src"] = [mapping.get(c, (None, None))[1] for c in g.cusip]
    g["priced"] = [bool(t) and t in book for t in g.ticker]

    # roster coverage
    cov = {}
    for f, (nm, ciks) in ROSTER.items():
        qs = sorted(g[g.fund == f].period.unique())
        cov[f] = dict(name=nm, ciks=ciks, n_quarters=len(qs), first=qs[0] if qs else None, last=qs[-1] if qs else None)
    res["roster"] = cov

    periods = sorted(p for p in g.period.unique() if p >= "2017-09-30")
    # quarterly rebalance days
    reb = {}
    for p in periods:
        mx = g[g.period == p].filingDate.max()
        i = next_trading_after(cal, mx)
        reb[p] = dict(max_filing=mx, day=i, date=str(cal[i].date()) if i is not None else None,
                      n_funds=int(g[g.period == p].fund.nunique()))
    res["rebalance"] = reb

    # ---------------- mapping coverage
    gg = g[g.period >= "2017-12-31"]
    mc = {}
    mc["dollar_weighted_mapped_to_ticker"] = float(gg[gg.ticker.notna()].w.sum() / gg.w.sum())
    mc["dollar_weighted_priced"] = float(gg[gg.priced].w.sum() / gg.w.sum())
    mc["position_weighted_mapped_to_ticker"] = float(gg.ticker.notna().mean())
    mc["position_weighted_priced"] = float(gg.priced.mean())
    mc["by_source_dollar"] = {k: float(v / gg.w.sum()) for k, v in gg.groupby("map_src").w.sum().items()}
    mc["unique_cusips"] = int(gg.cusip.nunique())
    # by year
    gg2 = gg.copy()
    gg2["yr"] = gg2.period.str[:4]
    mc["priced_dollar_by_period_year"] = {k: float(v) for k, v in gg2.groupby("yr").apply(lambda x: x[x.priced].w.sum() / x.w.sum()).items()}
    unp = gg[~gg.priced].groupby(["cusip", "issuer"]).w.sum().sort_values(ascending=False)
    mc["top_unpriced"] = [dict(cusip=c, issuer=i, weight_sum=float(v), ticker=mapping.get(c, (None,))[0]) for (c, i), v in unp.head(40).items()]
    mc["rejected_short_series"] = book.rejected
    res["mapping_coverage"] = mc

    # ---------------- snapshots keyed by ticker (fallback cusip id)
    g["key"] = [t if isinstance(t, str) and t else "CUSIP:" + c for t, c in zip(g.ticker, g.cusip)]
    snap = {}
    for (f, p), x in g.groupby(["fund", "period"]):
        s = x.groupby("key").agg(w=("w", "sum"), shares=("shares", "sum"), issuer=("issuer", "first")).sort_values("w", ascending=False)
        snap[(f, p)] = s

    def prev_period(p):
        i = periods.index(p)
        return periods[i - 1] if i > 0 else None

    # ---------------- sanity sample: 10 random fund-quarters
    rs = np.random.default_rng(7)
    keys = sorted(snap.keys())
    pick = [keys[i] for i in rs.choice(len(keys), 10, replace=False)]
    sanity = []
    for f, p in pick:
        s = snap[(f, p)]
        fd = g[(g.fund == f) & (g.period == p)].filingDate.iloc[0]
        top = s.head(3)
        sanity.append(dict(fund=f, quarter=p, filingDate=fd, quarter_rebalance_open=reb[p]["date"],
                           fund_filing_plus1_open=str(cal[next_trading_after(cal, fd)].date()),
                           n_positions=int(len(s)), weight_sum=float(s.w.sum()),
                           top3=[dict(key=k, issuer=r.issuer, weight=round(float(r.w), 4), shares=float(r.shares)) for k, r in top.iterrows()]))
    res["sanity_sample"] = sanity

    # ---------------- quarterly signals
    Q = {}
    for p in periods:
        funds = sorted(set(f for (f, q) in snap if q == p))
        pp = prev_period(p)
        cnt = defaultdict(int); sw = defaultdict(float)
        init_cnt = defaultdict(int); exit_cnt = defaultdict(int)
        inc = defaultdict(float); cut = defaultdict(float)
        top10_init = defaultdict(int)
        fof5 = defaultdict(float); fof10 = defaultdict(float)
        nfof = 0
        for f in funds:
            s = snap[(f, p)]
            for k, r in s.iterrows():
                cnt[k] += 1
                sw[k] += float(r.w)
            top5 = s.head(5); top10 = s.head(10)
            nfof += 1
            for k, r in top5.iterrows():
                fof5[k] += 1.0 / len(top5)
            for k, r in top10.iterrows():
                fof10[k] += 1.0 / len(top10)
            if pp is not None and (f, pp) in snap:
                s0 = snap[(f, pp)]
                prev_sh = s0.shares.to_dict(); prev_w = s0.w.to_dict()
                for k, r in s.iterrows():
                    if prev_sh.get(k, 0) <= 0:
                        init_cnt[k] += 1
                        if k in top10.index:
                            top10_init[k] += 1
                    dw = float(r.w) - float(prev_w.get(k, 0.0))
                    if dw > 0:
                        inc[k] += dw
                    elif dw < 0:
                        cut[k] += -dw
                for k, r in s0.iterrows():
                    if k not in s.index or s.shares.get(k, 0) <= 0:
                        exit_cnt[k] += 1
                        cut[k] += float(r.w)
        Q[p] = dict(funds=funds, cnt=cnt, sw=sw, init_cnt=init_cnt, exit_cnt=exit_cnt, inc=inc, cut=cut,
                    top10_init=top10_init, fof5=fof5, fof10=fof10, nfof=nfof)

    tickers = sorted(set(k for s in snap.values() for k in s.index if not k.startswith("CUSIP:")) | {"SPY", "QQQ", "RSP"})
    panel = Panel(cal, tickers, book)
    col = panel.col

    def rank_top(score, tie, K):
        items = [(k, v) for k, v in score.items() if v > 0]
        items.sort(key=lambda kv: (-kv[1], -tie.get(kv[0], 0.0), kv[0]))
        return items[:K]

    coverage_log = defaultdict(list)

    def to_weights(items, mode, day, label):
        """items: list of (key, score). mode 'ew' or 'cw'. Untradable keys are dropped (no substitution)."""
        lw = {}
        tot_slots = len(items)
        ok = []
        for k, v in items:
            j = col.get(k)
            if j is not None and panel.available(j, day):
                ok.append((j, v))
        coverage_log[label].append((tot_slots, len(ok)))
        if not ok:
            return lw
        if mode == "ew":
            for j, v in ok:
                lw[j] = lw.get(j, 0) + 1.0
        else:
            for j, v in ok:
                lw[j] = lw.get(j, 0) + float(v)
        return lw

    sleeves = {}  # name -> dict(schedule, long_short, spy_long, family)

    def add_quarterly(name, family, fn, long_short=False, spy_long=False, delay=0):
        sched = {}
        for p in periods:
            if p < "2017-12-31":
                continue
            d = reb[p]["day"]
            if d is None:
                continue
            d = d + delay
            if d >= len(cal):
                continue
            lw, sw = fn(p, d, name)
            if not lw and not sw and not spy_long:
                continue
            sched[d] = (lw, sw)
        sleeves[name] = dict(schedule=sched, long_short=long_short, spy_long=spy_long, family=family)

    # Family 1
    for K in (10, 20, 30, 50):
        for mode in ("ew", "cw"):
            add_quarterly(f"F1_count_top{K}_{mode}", "F1_consensus",
                          lambda p, d, nm, K=K, mode=mode: (to_weights(rank_top(Q[p]["cnt"], Q[p]["sw"], K), mode, d, nm), {}))
    for K in (10, 20, 30):
        for mode in ("ew", "cw"):
            add_quarterly(f"F1_sumw_top{K}_{mode}", "F1_consensus",
                          lambda p, d, nm, K=K, mode=mode: (to_weights(rank_top(Q[p]["sw"], Q[p]["cnt"], K), mode, d, nm), {}))
    # Family 2 quarterly
    for K in (10, 20):
        add_quarterly(f"F2_newinit_top{K}_q", "F2_initiations",
                      lambda p, d, nm, K=K: (to_weights(rank_top(Q[p]["init_cnt"], Q[p]["inc"], K), "ew", d, nm), {}))
        add_quarterly(f"F2_weightinc_top{K}_q", "F2_initiations",
                      lambda p, d, nm, K=K: (to_weights(rank_top(Q[p]["inc"], Q[p]["init_cnt"], K), "ew", d, nm), {}))
    # Family 3 L/S and crowding fade
    for K in (10, 20):
        add_quarterly(f"F3_LS_newinit_vs_exits_top{K}", "F3_long_short",
                      lambda p, d, nm, K=K: (to_weights(rank_top(Q[p]["init_cnt"], Q[p]["inc"], K), "ew", d, nm),
                                             to_weights(rank_top(Q[p]["exit_cnt"], Q[p]["cut"], K), "ew", d, nm + "|short")),
                      long_short=True)
        add_quarterly(f"F3_LS_weightinc_vs_cuts_top{K}", "F3_long_short",
                      lambda p, d, nm, K=K: (to_weights(rank_top(Q[p]["inc"], Q[p]["init_cnt"], K), "ew", d, nm),
                                             to_weights(rank_top(Q[p]["cut"], Q[p]["exit_cnt"], K), "ew", d, nm + "|short")),
                      long_short=True)
    add_quarterly("F3_crowdfade_short_top20crowded_long_SPY", "F3_long_short",
                  lambda p, d, nm: ({}, to_weights(rank_top(Q[p]["cnt"], Q[p]["sw"], 20), "ew", d, nm + "|short")),
                  long_short=True, spy_long=True)

    def uncrowded(p, d, nm):
        cnt = Q[p]["cnt"]
        ones = {k: 1.0 for k, v in cnt.items() if v == 1}
        # least conviction among single-holder names: smallest summed weight
        items = sorted(ones, key=lambda k: (Q[p]["sw"].get(k, 0.0), k))[:20]
        return to_weights([(k, 1.0) for k in items], "ew", d, nm)
    add_quarterly("F3_crowdfade_long_uncrowded20_short_top20crowded", "F3_long_short",
                  lambda p, d, nm: (uncrowded(p, d, nm), to_weights(rank_top(Q[p]["cnt"], Q[p]["sw"], 20), "ew", d, nm + "|short")),
                  long_short=True)
    # Family 4
    for N in (5, 10):
        add_quarterly(f"F4_fund_of_funds_top{N}", "F4_single_fund",
                      lambda p, d, nm, N=N: (to_weights(list(Q[p][f"fof{N}"].items()), "cw", d, nm), {}))

    # Family 2 event-driven: per-filing top-10 fresh initiations, 63 trading-day hold
    events = []
    for p in periods:
        pp = prev_period(p)
        if pp is None or p < "2017-12-31":
            continue
        for f in Q[p]["funds"]:
            if (f, pp) not in snap:
                continue
            s = snap[(f, p)]; s0 = snap[(f, pp)]
            fd = g[(g.fund == f) & (g.period == p)].filingDate.iloc[0]
            for k in s.head(10).index:
                if s0.shares.get(k, 0) <= 0:
                    events.append(dict(fund=f, period=p, filingDate=fd, key=k, weight=float(s.w[k])))
    ev = pd.DataFrame(events)
    res["event_counts"] = dict(total=int(len(ev)), by_period={k: int(v) for k, v in ev.groupby("period").size().items()})

    def event_schedule(delay=0, exclude=()):
        ent = defaultdict(list); ext = defaultdict(set)
        active = defaultdict(int)
        marks = defaultdict(lambda: [set(), set()])
        n_ok = 0; n_all = 0
        for r in ev.itertuples(index=False):
            if r.key in exclude:
                continue
            d0 = next_trading_after(cal, r.filingDate)
            if d0 is None:
                continue
            d0 += delay
            j = col.get(r.key)
            n_all += 1
            if j is None or d0 >= len(cal) or not panel.available(j, d0):
                continue
            n_ok += 1
            marks[d0][0].add(j)
            marks[min(d0 + 63, len(cal) - 1)][1].add(j)
        sched = {}
        cur = defaultdict(int)
        for d in sorted(marks):
            for j in marks[d][1]:
                cur[j] -= 1
                if cur[j] <= 0:
                    cur.pop(j, None)
            for j in marks[d][0]:
                cur[j] += 1
            sched[d] = ({j: 1.0 for j in cur}, {})
        return sched, n_ok, n_all
    sched, n_ok, n_all = event_schedule()
    sleeves["F2_event_top10_fresh_init_63d"] = dict(schedule=sched, long_short=False, spy_long=False, family="F2_initiations")
    res["event_counts"]["tradable_at_entry"] = int(n_ok)
    res["event_counts"]["eligible"] = int(n_all)

    # ---------------- evaluation
    def bench_returns(df):
        f = (df.adjclose / df.close)
        ao = (df.open * f).reindex(cal)
        ac = df.adjclose.reindex(cal)
        # close-to-close total return
        return ac.pct_change().fillna(0.0).values
    B = {"SPY": bench_returns(spy), "QQQ": bench_returns(qqq), "RSP": bench_returns(rsp)}

    def window(a, b):
        return (cal >= a) & (cal <= b)

    start_day = min(d for s in sleeves.values() for d in s["schedule"]) if sleeves else 0
    results = {}
    series_store = {}
    oos_mask = window(*OOS)
    IDX = stationary_indices(int(oos_mask.sum()), N_BOOT, MEAN_BLOCK, rng)

    def evaluate(name, ret0, traded, contrib, meta):
        out = dict(meta)
        for pn, (a, b) in PERIODS.items():
            m = window(a, b)
            r = ret0[m] - traded[m] * COST / 1e4
            r20 = ret0[m] - traded[m] * STRESS / 1e4
            rf = rf_all[m]
            o = perf(r, rf)
            o["sharpe"] = sharpe(r - rf)
            yrs = m.sum() / ANN
            o["ann_turnover_oneway"] = float(traded[m].sum() / 2 / yrs)
            gross_mean = float(np.mean(ret0[m]) * ANN)
            tr_ann = float(traded[m].sum() / yrs)
            o["breakeven_bps_side"] = float(gross_mean / tr_ann * 1e4) if tr_ann > 0 else None
            o["sharpe_20bps"] = sharpe(r20 - rf)
            o["cagr_20bps"] = perf(r20, rf)["cagr"]
            for bn, bser in B.items():
                o[f"sharpe_diff_{bn}"] = float(sharpe(r - rf) - sharpe(bser[m] - rf))
            if pn == "oos":
                bs = boot_stats(r, rf, {bn: bser[m] for bn, bser in B.items()}, IDX)
                o.update({k: v for k, v in bs.items() if k != "sharpe"})
                o["capm_spy"] = capm(r, B["SPY"][m], rf)
                o["capm_qqq"] = capm(r, B["QQQ"][m], rf)
                yrs_ = {}
                for y in (2023, 2024, 2025, 2026):
                    my = m & (cal.year == y)
                    if my.sum():
                        rr = ret0[my] - traded[my] * COST / 1e4
                        yrs_[str(y)] = dict(ret=float(np.prod(1 + rr) - 1), sharpe=sharpe(rr - rf_all[my]),
                                            spy=float(np.prod(1 + B["SPY"][my]) - 1), qqq=float(np.prod(1 + B["QQQ"][my]) - 1),
                                            rsp=float(np.prod(1 + B["RSP"][my]) - 1))
                o["by_year"] = yrs_
            out[pn] = o
        return out

    runs = {}
    for name, s in sleeves.items():
        ret0, traded, contrib = simulate(panel, s["schedule"], rf_all, 0.0, s["long_short"], s["spy_long"], col["SPY"])
        runs[name] = (ret0, traded, contrib)
        results[name] = evaluate(name, ret0, traded, contrib, dict(family=s["family"], n_rebalances=len(s["schedule"])))
        cl = coverage_log.get(name)
        if cl:
            results[name]["slot_price_coverage"] = float(sum(b for a, b in cl) / max(1, sum(a for a, b in cl)))

    # benchmarks
    bench_stats = {}
    for bn, bser in B.items():
        o = {}
        for pn, (a, b) in PERIODS.items():
            m = window(a, b)
            o[pn] = perf(bser[m], rf_all[m]); o[pn]["sharpe"] = sharpe(bser[m] - rf_all[m])
        m = oos_mask
        o["oos"].update(boot_stats(bser[m], rf_all[m], {}, IDX))
        bench_stats[bn] = o
    m = window(*OOS)
    bench_stats["TBILL"] = {"oos": {"cagr": float(np.prod(1 + rf_all[m]) ** (ANN / m.sum()) - 1)}}
    res["benchmarks"] = bench_stats

    # BH across sleeves: one-sided p for OOS excess Sharpe > 0 and for Sharpe diff vs SPY > 0
    names = list(results)
    q1 = bh([results[n]["oos"]["p_sharpe"] for n in names])
    q2 = bh([results[n]["oos"]["p_diff_SPY"] for n in names])
    for n, a, b in zip(names, q1, q2):
        results[n]["oos"]["bh_q_sharpe"] = float(a)
        results[n]["oos"]["bh_q_diff_spy"] = float(b)

    # ex-top-5 tickers: drop the 5 largest contributors and rerun
    for name, s in sleeves.items():
        ret0, traded, contrib = runs[name]
        c = contrib.copy()
        if s["spy_long"]:
            c[col["SPY"]] = -np.inf
        top = [panel.tickers[j] for j in np.argsort(-c)[:5] if np.isfinite(c[j]) and c[j] > 0]
        results[name]["top5_contributors"] = top
        if name.startswith("F2_event"):
            sched2, _, _ = event_schedule(exclude=set(top))
        else:
            sched2 = {}
            for d, (lw, sw) in s["schedule"].items():
                sched2[d] = ({j: v for j, v in lw.items() if panel.tickers[j] not in top},
                             {j: v for j, v in sw.items() if panel.tickers[j] not in top})
        r2, t2, _ = simulate(panel, sched2, rf_all, 0.0, s["long_short"], s["spy_long"], col["SPY"])
        m = oos_mask
        rr = r2[m] - t2[m] * COST / 1e4
        results[name]["oos"]["ex_top5_sharpe"] = sharpe(rr - rf_all[m])
        results[name]["oos"]["ex_top5_sharpe_diff_SPY"] = float(sharpe(rr - rf_all[m]) - sharpe(B["SPY"][m] - rf_all[m]))
        results[name]["oos"]["ex_top5_cagr"] = perf(rr, rf_all[m])["cagr"]

    # pass rule
    passing = []
    for n in names:
        o = results[n]["oos"]
        if (o["sharpe_ci"][0] > 0 and o["sharpe_diff_SPY_ci"][0] > 0 and o["sharpe_diff_QQQ_ci"][0] > 0
                and o["bh_q_sharpe"] < 0.05):
            passing.append(n)
    res["passing_primary"] = passing
    res["sleeves"] = results
    res["n_sleeves"] = len(results)
    res["min_bh_q_sharpe"] = float(min(results[n]["oos"]["bh_q_sharpe"] for n in names))
    res["min_bh_q_diff_spy"] = float(min(results[n]["oos"]["bh_q_diff_spy"] for n in names))

    # consensus top-50 coverage per quarter
    covq = {}
    for p in periods:
        if p < "2017-12-31" or reb[p]["day"] is None:
            continue
        top = rank_top(Q[p]["cnt"], Q[p]["sw"], 50)
        d = reb[p]["day"]
        mapped = sum(1 for k, v in top if not k.startswith("CUSIP:"))
        priced = sum(1 for k, v in top if k in col and panel.available(col[k], d))
        covq[p] = dict(n=len(top), mapped=mapped, priced_at_entry=priced,
                       unpriced=[k for k, v in top if not (k in col and panel.available(col[k], d))])
    res["consensus_top50_coverage"] = covq
    OUT_JSON.write_text(json.dumps(res, indent=1, default=str))
    print("wrote", OUT_JSON, "sleeves", len(results), "passing", passing)


if __name__ == "__main__":
    main()
