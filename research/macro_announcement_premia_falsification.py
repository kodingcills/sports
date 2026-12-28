#!/usr/bin/env python3
"""Scheduled macro-announcement premia falsification (FOMC, CPI, NFP).

Tests Lucca & Moench (2015) pre-FOMC drift, Savor & Wilson (2013) macro-announcement-day
premia, the announcement vs non-announcement spread, Cieslak, Morse & Vissing-Jorgensen
(2019) even-week FOMC-cycle drift, and post-CPI/NFP gap continuation/reversal.

Reads cached prices (data/spl130, spl117, spl127, spl126, spl139), DGS3MO (data/spl125),
BTC hourly (data/spl133) and official calendars cached in data/spl139 (+ data/spl117 FOMC).
Writes data/spl139/results.json and data/spl139/tables.md. $0 live capital.
"""
import gzip
import json
import math
import os
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = lambda *p: os.path.join(ROOT, "data", *p)
OUT = D("spl139")
START, END = "2008-01-01", "2026-12-24"
PERIODS = {
    "FULL": ("2008-01-01", "2026-12-24"),
    "IS": ("2008-01-01", "2019-12-31"),
    "OOS": ("2020-01-01", "2026-12-24"),
    "SUB": ("2023-01-01", "2026-12-24"),
}
BTC_PERIODS = {"FULL": ("2021-01-01", "2026-12-24"), "IS": ("2021-01-01", "2022-12-31"),
               "OOS": ("2021-01-01", "2026-12-24"), "SUB": ("2023-01-01", "2026-12-24")}
ETFS = ["SPY", "QQQ", "IWM", "TLT", "IEF", "HYG", "GLD", "UUP"]
ASSETS = ETFS + ["BTC", "SPY+TLT", "SPY+GLD"]
ANN = 252
N_BOOT = 2000
N_EVBOOT = 4000
MEAN_BLOCK = 21
SEED = 139
ET = ZoneInfo("America/New_York")


# ----------------------------------------------------------------------------- data
def read_yahoo(path):
    raw = open(path, "rb").read()
    if path.endswith(".gz"):
        raw = gzip.decompress(raw)
    res = json.loads(raw)["chart"]["result"][0]
    ts = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(ET)
    q = res["indicators"]["quote"][0]
    adj = res["indicators"]["adjclose"][0]["adjclose"]
    df = pd.DataFrame({"open": q["open"], "close": q["close"], "adj": adj, "vol": q["volume"]},
                      index=pd.Index([t.date() for t in ts], name="date"))
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["open", "close", "adj"])
    f = df["adj"] / df["close"]
    df["ao"] = df["open"] * f
    df["ac"] = df["adj"]
    df.index = pd.to_datetime(df.index)
    return df


def load_prices():
    src = {
        "SPY": D("spl130", "yahoo_SPY.json.gz"),
        "QQQ": D("spl117", "yahoo_QQQ.json.gz"),
        "IWM": D("spl130", "yahoo_IWM.json.gz"),
        "TLT": D("spl130", "yahoo_TLT.json.gz"),
        "IEF": D("spl130", "yahoo_IEF.json.gz"),
        "HYG": D("spl130", "yahoo_HYG.json.gz"),
        "GLD": D("spl127", "yahoo_GLD.json.gz"),
        "UUP": D("spl126", "yahoo_UUP.json.gz"),
    }
    px = {k: read_yahoo(v) for k, v in src.items()}
    early = read_yahoo(D("spl139", "yahoo_QQQ_early.json"))
    q = pd.concat([early[early.index < px["QQQ"].index.min()], px["QQQ"]]).sort_index()
    px["QQQ"] = q
    return px


def load_rf(cal):
    tb = pd.read_csv(D("spl125", "DGS3MO.csv"), parse_dates=["observation_date"])
    s = pd.to_numeric(tb["DGS3MO"], errors="coerce")
    s.index = tb["observation_date"]
    s = s.dropna()
    s = s.reindex(s.index.union(cal)).ffill().reindex(cal)
    # daily T-bill return for the close-to-close interval ending on day d, ACT/365 on calendar days
    days = np.r_[1, np.diff(cal.values).astype("timedelta64[D]").astype(int)]
    rf = (s.values / 100.0) * days / 365.0
    return rf


def load_btc_hourly():
    d = pd.read_parquet(D("spl133", "hourly_1h_wide_delta.parquet"))
    o = d["BTCUSDT_o"].astype("float64").cumsum() / 1e8
    c = d["BTCUSDT_c"].astype("float64").cumsum() / 1e8
    t = pd.to_datetime(d["open_time"], unit="ms", utc=True)
    return pd.DataFrame({"open": o.values, "close": c.values}, index=pd.DatetimeIndex(t))


def btc_price_at(h, ts_utc):
    """Price at an exact UTC hour boundary = open of the bar starting then (fallback: prior bar close)."""
    ts_utc = pd.DatetimeIndex(ts_utc)
    o = h["open"].reindex(ts_utc)
    miss = o.isna()
    if miss.any():
        prev = h["close"].reindex(ts_utc[miss] - pd.Timedelta(hours=1))
        o[miss] = prev.values
    return o.values


def et_to_utc(dates, hh, mm=0):
    loc = pd.DatetimeIndex([pd.Timestamp(d) + pd.Timedelta(hours=hh, minutes=mm) for d in dates])
    return loc.tz_localize(ET, ambiguous="NaT", nonexistent="shift_forward").tz_convert("UTC")


# ----------------------------------------------------------------------------- calendars
MON = {m: i for i, m in enumerate("January February March April May June July August September October November December".split(), 1)}
MON.update({m[:3]: i for m, i in list(MON.items())})


def fomc_dates():
    rows = []
    for y in range(2007, 2021):
        p = D("spl139", f"fomc_hist_{y}.html.gz") if y in (2007, 2008, 2009) else D("spl117", f"fomc_hist_{y}.html")
        raw = open(p, "rb").read()
        s = (gzip.decompress(raw) if p.endswith(".gz") else raw).decode("utf-8", "ignore")
        for h in re.findall(r"<h5[^>]*>(.*?)</h5>", s, flags=re.S):
            h = " ".join(re.sub(r"<[^>]+>", "", h).split())
            if "Meeting" not in h or "unscheduled" in h or "cancelled" in h:
                continue
            m = re.match(r"^([A-Za-z]+)(?:/([A-Za-z]+))? (\d+)(?:-(?:([A-Za-z]+) )?(\d+))? Meeting - (\d{4})$", h)
            if not m:
                raise ValueError(h)
            m1, m2, d1, m3, d2, yy = m.groups()
            m2 = m2 or m3
            if d2 is None:
                mo, dd = MON[m1], int(d1)
            elif m2 is None and int(d2) > int(d1):
                mo, dd = MON[m1], int(d2)
            else:  # crosses month boundary, e.g. 'Jan/Feb 31-1' or 'July 31-August 1'
                mo = MON[m2] if m2 else MON[m1] + 1
                dd = int(d2)
            rows.append((pd.Timestamp(int(yy), mo, dd), h))
    s = open(D("spl117", "fomc_cal.html"), errors="ignore").read()
    parts = re.split(r"(\d{4}) FOMC Meetings", s)
    for i in range(1, len(parts), 2):
        y = int(parts[i])
        if y < 2021 or y > 2026:
            continue
        body = parts[i + 1]
        for blk in re.split(r'<div class="(?:fomc-meeting--shaded )?row fomc-meeting"', body)[1:]:
            mo = re.search(r"fomc-meeting__month[^>]*><strong>(.*?)</strong>", blk).group(1)
            dt = " ".join(re.search(r'fomc-meeting__date[^>]*>(.*?)</div>', blk, flags=re.S).group(1).split())
            if "notation" in dt or "unscheduled" in dt:
                continue
            dt = dt.replace("*", "")
            m = re.match(r"^(\d+)(?:-(\d+))?$", dt)
            d1 = int(m.group(1)); d2 = int(m.group(2)) if m.group(2) else d1
            if "/" in mo:
                a, b = mo.split("/")
                month = MON[b] if d2 < d1 else MON[a]
            else:
                month = MON[mo]
            rows.append((pd.Timestamp(y, month, d2), f"{mo} {dt} {y}"))
    df = pd.DataFrame(rows, columns=["date", "label"]).drop_duplicates("date").sort_values("date")
    return df.reset_index(drop=True)


def bls_dates(kind):
    raw = gzip.decompress(open(D("spl139", f"bls_{kind}_archive.html.gz"), "rb").read()).decode("utf-8", "ignore")
    ds = set()
    for mm, dd, yy in re.findall(r"/news\.release/archives/" + kind + r"_(\d{2})(\d{2})(\d{4})\.htm", raw):
        ds.add(pd.Timestamp(int(yy), int(mm), int(dd)))
    for mmddyyyy in re.findall(r"/news\.release/history/" + kind + r"_(\d{8})\.txt", raw):
        ds.add(pd.Timestamp(int(mmddyyyy[4:]), int(mmddyyyy[:2]), int(mmddyyyy[2:4])))
    return sorted(ds), raw


def alfred_dates(kind):
    raw = gzip.decompress(open(D("spl139", f"fred_{kind}_dates.txt.gz"), "rb").read()).decode()
    return sorted(pd.Timestamp(l.strip()) for l in raw.splitlines() if re.fullmatch(r"\d{4}-\d{2}-\d{2}", l.strip()))


# ----------------------------------------------------------------------------- stats
def sharpe(x):
    x = np.asarray(x, float)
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


def boot_sharpe(r, rf, benches, IDX):
    ex = r - rf
    E = ex[IDX]
    sd = E.std(1, ddof=1)
    sh = np.where(sd > 0, E.mean(1) / np.where(sd > 0, sd, 1) * math.sqrt(ANN), 0.0)
    obs = sharpe(ex)
    B = len(IDX)
    out = {"sharpe": obs, "ci": [float(np.percentile(sh, 2.5)), float(np.percentile(sh, 97.5))],
           "p": float((1 + np.sum((sh - obs) >= obs)) / (B + 1)),
           "ann_excess": float(np.mean(ex) * ANN)}
    for bn, b in benches.items():
        xb = b - rf
        sb = xb[IDX]
        sdb = sb.std(1, ddof=1)
        shb = np.where(sdb > 0, sb.mean(1) / np.where(sdb > 0, sdb, 1) * math.sqrt(ANN), 0.0)
        diff = sh - shb
        obsd = obs - sharpe(xb)
        out[f"diff_{bn}"] = float(obsd)
        out[f"diff_{bn}_ci"] = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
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


def maxdd(r):
    w = np.cumprod(1 + np.asarray(r))
    return float(np.min(w / np.maximum.accumulate(w) - 1))


# ----------------------------------------------------------------------------- engine
class Market:
    """Segment returns for one asset on the SPY trading calendar.
    Segment 2d = overnight (close d-1 -> open d), segment 2d+1 = intraday (open d -> close d)."""

    def __init__(self, name, dates, on, idr, rf):
        self.name = name
        self.dates = dates
        self.n = len(dates)
        self.seg = np.empty(2 * self.n)
        self.seg[0::2] = on
        self.seg[1::2] = idr
        self.rf_seg = np.repeat(rf / 2.0, 2)
        self.rf = rf
        self.c2c = (1 + on) * (1 + idr) - 1


def window_segments(kind, i, n):
    """Segments covered by a window for an event at trading-day index i."""
    if kind == "c2c":       # T-1 close -> T close
        s = [2 * i, 2 * i + 1]
    elif kind == "on":      # T-1 close -> T open
        s = [2 * i]
    elif kind == "id":      # T open -> T close
        s = [2 * i + 1]
    elif kind == "post":    # T close -> T+1 close
        s = [2 * (i + 1), 2 * (i + 1) + 1]
    elif kind == "post2":   # T+1 open -> T+2 close
        s = [2 * (i + 1) + 1, 2 * (i + 2), 2 * (i + 2) + 1]
    elif kind == "post_on":  # T close -> T+1 open
        s = [2 * (i + 1)]
    else:
        raise ValueError(kind)
    return [x for x in s if 0 <= x < 2 * n]


def build_positions(m, events, kind, direction=None):
    """direction: None -> long; array of +-1 per event for conditional sleeves."""
    pos = np.zeros(2 * m.n)
    for k, i in enumerate(events):
        dv = 1.0 if direction is None else float(direction[k])
        for s in window_segments(kind, i, m.n):
            pos[s] = dv
    return pos


def simulate(m, pos, cost):
    """Daily returns with idle cash in T-bills. Long: pos*(asset) + (1-pos)*rf.
    Short: -asset + rf (collateral earns T-bills, 0% rebate on proceeds, 0 borrow)."""
    p_prev = np.r_[0.0, pos[:-1]]
    turn = np.abs(pos - p_prev)
    turn[-1] += abs(pos[-1])  # close any open position at the end
    gross_seg = np.where(pos >= 0, pos * m.seg + (1 - pos) * m.rf_seg, pos * m.seg + m.rf_seg)
    net_seg = gross_seg - turn * cost
    daily = (1 + net_seg[0::2]) * (1 + net_seg[1::2]) - 1
    gross_daily = (1 + gross_seg[0::2]) * (1 + gross_seg[1::2]) - 1
    sides = turn[0::2] + turn[1::2]
    return daily, gross_daily, sides


def event_returns(m, events, kind, direction=None):
    out = []
    for k, i in enumerate(events):
        s = window_segments(kind, i, m.n)
        g = np.prod(1 + m.seg[s]) - 1
        dv = 1.0 if direction is None else float(direction[k])
        out.append(dv * g)
    return np.array(out)


def event_rf(m, events, kind):
    out = []
    for i in events:
        s = window_segments(kind, i, m.n)
        out.append(np.sum(m.rf_seg[s]))
    return np.array(out)


def boot_mean_ci(x, rng, B=N_EVBOOT):
    x = np.asarray(x, float)
    if len(x) < 3:
        return [np.nan, np.nan], np.nan
    idx = rng.integers(0, len(x), size=(B, len(x)))
    bm = x[idx].mean(1)
    obs = x.mean()
    p = float((1 + np.sum((bm - obs) >= obs)) / (B + 1))  # one-sided H1: mean > 0
    return [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))], p


def spread_test(x_day, flag, rng, B=N_EVBOOT):
    """Mean daily excess return on flagged days minus non-flagged days; bootstrap CI and permutation p."""
    a = x_day[flag]
    b = x_day[~flag]
    obs = a.mean() - b.mean()
    ba = a[rng.integers(0, len(a), size=(B, len(a)))].mean(1)
    bb = b[rng.integers(0, len(b), size=(B, len(b)))].mean(1)
    d = ba - bb
    perm = np.empty(B)
    n = len(x_day)
    k = flag.sum()
    for j in range(B):
        pm = rng.permutation(n)
        f2 = np.zeros(n, bool)
        f2[pm[:k]] = True
        perm[j] = x_day[f2].mean() - x_day[~f2].mean()
    p = float((1 + np.sum(perm >= obs)) / (B + 1))
    return {"n_event": int(k), "n_nonevent": int(n - k), "mean_event_bps": float(a.mean() * 1e4),
            "mean_nonevent_bps": float(b.mean() * 1e4), "diff_bps": float(obs * 1e4),
            "ci_bps": [float(np.percentile(d, 2.5) * 1e4), float(np.percentile(d, 97.5) * 1e4)], "p_perm": p}


def in_period(dates, per, btc=False):
    a, b = (BTC_PERIODS if btc else PERIODS)[per]
    return (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))



# ----------------------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(SEED)
    px = load_prices()
    cal = px["SPY"].index
    cal = cal[(cal >= START) & (cal <= END)]
    rf = load_rf(cal)
    n = len(cal)
    idx_of = {d: i for i, d in enumerate(cal)}

    def to_trading(ds):
        """Map event dates to the trading day on which the market first trades after the release.
        Releases on market holidays (Good Friday) move to the next trading day."""
        out, moved = [], []
        for d in ds:
            if d < cal[0] or d > cal[-1]:
                continue
            j = cal.searchsorted(d)
            if cal[j] != d:
                moved.append((d.strftime("%Y-%m-%d"), cal[j].strftime("%Y-%m-%d")))
            out.append(j)
        return sorted(set(out)), moved

    # ---- calendars
    fm = fomc_dates()
    fomc_all = fm["date"].tolist()
    cpi_raw, cpi_html = bls_dates("cpi")
    nfp_raw, _ = bls_dates("empsit")
    cpi_raw = sorted(set(cpi_raw) | {pd.Timestamp("2026-12-10")})  # Nov-2026 CPI; release page archived by Wayback 2026-12-10, FRED calendar lists 2026-12-10
    fomc_ev, fomc_moved = to_trading([d for d in fomc_all if d >= pd.Timestamp(START)])
    cpi_ev, cpi_moved = to_trading(cpi_raw)
    nfp_ev, nfp_moved = to_trading(nfp_raw)
    macro_ev = sorted(set(fomc_ev) | set(cpi_ev) | set(nfp_ev))
    fomc_prev = [d for d in fomc_all if d < pd.Timestamp(START)]

    cal_info = {"fomc_by_year": {}, "cpi_by_year": {}, "nfp_by_year": {},
                "moved_to_next_trading_day": {"FOMC": fomc_moved, "CPI": cpi_moved, "NFP": nfp_moved}}
    for nm, ev in [("fomc", fomc_ev), ("cpi", cpi_ev), ("nfp", nfp_ev)]:
        ys = pd.Series([cal[i].year for i in ev])
        cal_info[f"{nm}_by_year"] = {int(k): int(v) for k, v in ys.value_counts().sort_index().items()}
        cal_info[f"{nm}_n"] = len(ev)
    cal_info["macro_n"] = len(macro_ev)
    cal_info["fomc_dates"] = [cal[i].strftime("%Y-%m-%d") for i in fomc_ev]
    cal_info["cpi_dates"] = [cal[i].strftime("%Y-%m-%d") for i in cpi_ev]
    cal_info["nfp_dates"] = [cal[i].strftime("%Y-%m-%d") for i in nfp_ev]
    # ALFRED cross-check
    for nm, ds, kind in [("cpi", cpi_raw, "cpi"), ("nfp", nfp_raw, "empsit")]:
        al = set(alfred_dates(kind))
        ds2 = [d for d in ds if pd.Timestamp(START) <= d <= pd.Timestamp(END)]
        cal_info[f"{nm}_not_in_alfred"] = [d.strftime("%Y-%m-%d") for d in ds2 if d not in al]
        bl = set(ds2)
        cal_info[f"{nm}_alfred_extra"] = [d.strftime("%Y-%m-%d") for d in sorted(al) if pd.Timestamp(START) <= d <= pd.Timestamp(END) and d not in bl]

    # ---- markets
    mk = {}
    for a in ETFS:
        df = px[a].reindex(cal)
        assert df[["ao", "ac"]].notna().all().all(), a
        on = np.r_[np.nan, df["ao"].values[1:] / df["ac"].values[:-1] - 1]
        idr = df["ac"].values / df["ao"].values - 1
        on[0] = 0.0
        mk[a] = Market(a, cal, on, idr, rf)
        mk[a].vol = df["vol"].values
    h = load_btc_hourly()
    p_close = btc_price_at(h, et_to_utc(cal, 16))
    p_open = btc_price_at(h, et_to_utc(cal, 9))
    p_14 = btc_price_at(h, et_to_utc(cal, 14))
    p_13 = btc_price_at(h, et_to_utc(cal, 13))
    b_on = np.r_[np.nan, p_open[1:] / p_close[:-1] - 1]
    b_id = p_close / p_open - 1
    mk["BTC"] = Market("BTC", cal, np.nan_to_num(b_on), b_id, rf)
    mk["BTC"].p14 = p_14
    mk["BTC"].p13 = p_13
    mk["BTC"].pclose = p_close
    for nm, (a, b) in {"SPY+TLT": ("SPY", "TLT"), "SPY+GLD": ("SPY", "GLD")}.items():
        mk[nm] = Market(nm, cal, 0.5 * (mk[a].seg[0::2] + mk[b].seg[0::2]), 0.5 * (mk[a].seg[1::2] + mk[b].seg[1::2]), rf)

    # ---- calendar sanity: |move| and volume on event days vs other days
    sanity = {}
    for a in ["SPY", "TLT"]:
        m = mk[a]
        base_abs = np.abs(m.c2c)
        vrel = m.vol / pd.Series(m.vol).rolling(60, min_periods=20).median().shift(1).values
        for nm, ev in [("FOMC", fomc_ev), ("CPI", cpi_ev), ("NFP", nfp_ev)]:
            ev = np.array(ev)
            oth = np.setdiff1d(np.arange(1, n), ev)
            sanity[f"{a}_{nm}"] = {
                "median_abs_c2c_event_bps": float(np.median(base_abs[ev]) * 1e4),
                "median_abs_c2c_other_bps": float(np.median(base_abs[oth]) * 1e4),
                "median_rel_volume_event": float(np.nanmedian(vrel[ev])),
                "median_rel_volume_other": float(np.nanmedian(vrel[oth])),
            }
            if a == "SPY" and nm != "FOMC":
                gap = np.abs(m.seg[0::2])
                sanity[f"{a}_{nm}"]["median_abs_overnight_gap_event_bps"] = float(np.median(gap[ev]) * 1e4)
                sanity[f"{a}_{nm}"]["median_abs_overnight_gap_other_bps"] = float(np.median(gap[oth]) * 1e4)
    all_ev = [("FOMC", i) for i in fomc_ev] + [("CPI", i) for i in cpi_ev] + [("NFP", i) for i in nfp_ev]
    pick = np.random.default_rng(7).choice(len(all_ev), 10, replace=False)
    spot = []
    for k in sorted(pick):
        nm, i = all_ev[k]
        row = {"type": nm, "date": cal[i].strftime("%Y-%m-%d")}
        for a in ["SPY", "TLT"]:
            m = mk[a]
            vrel = m.vol / pd.Series(m.vol).rolling(60, min_periods=20).median().shift(1).values
            row[f"{a}_c2c_bps"] = round(float(m.c2c[i] * 1e4), 1)
            row[f"{a}_overnight_bps"] = round(float(m.seg[2 * i] * 1e4), 1)
            row[f"{a}_relvol"] = round(float(vrel[i]), 2)
        if cal[i] >= pd.Timestamp("2021-01-01"):
            b = mk["BTC"]
            if nm == "FOMC":
                row["BTC_1300_1400ET_bps"] = round(float((b.p14[i] / b.p13[i] - 1) * 1e4), 1)
            else:
                t0830 = et_to_utc([cal[i]], 8, 30)[0]
                p0 = btc_price_at(h, [t0830 - pd.Timedelta(minutes=30)])[0]
                p1 = btc_price_at(h, [t0830 + pd.Timedelta(minutes=30)])[0]
                row["BTC_0800_0900ET_bps"] = round(float((p1 / p0 - 1) * 1e4), 1)
        spot.append(row)
    sanity["random_10"] = spot

    # ---- BTC pure pre-FOMC window: T-1 14:00 ET -> T 14:00 ET (price at 14:00 ET, strictly before the statement)
    b = mk["BTC"]
    pre_ret = np.full(n, np.nan)
    pre_ret[1:] = b.p14[1:] / b.p14[:-1] - 1
    # fixed-UTC variant from the brief: T-1 19:00 UTC -> T 18:00 UTC
    u_start = pd.DatetimeIndex([pd.Timestamp(d) + pd.Timedelta(hours=19) for d in cal]).tz_localize("UTC")
    u_end = pd.DatetimeIndex([pd.Timestamp(d) + pd.Timedelta(hours=18) for d in cal]).tz_localize("UTC")
    pu_s = btc_price_at(h, u_start)
    pu_e = btc_price_at(h, u_end)
    pre_utc = np.full(n, np.nan)
    pre_utc[1:] = pu_e[1:] / pu_s[:-1] - 1

    # ---- FOMC cycle weeks (CMVJ): day 0 = announcement day; week k = days 5k-1 .. 5k+3 (trading days)
    ann_idx = sorted(set([idx_of[d] for d in fomc_prev if d in idx_of] + fomc_ev))
    # previous scheduled meeting before START
    prev_dates = [d for d in fomc_prev]
    if prev_dates and prev_dates[-1] not in idx_of:
        pass
    week = np.full(n, -99)
    cyc = np.full(n, 999)
    ann_sorted = sorted(ann_idx)
    for i in range(n):
        prior = [a for a in ann_sorted if a <= i]
        if not prior:
            continue
        cd = i - prior[-1]
        # if next announcement's day -1 is today or earlier, the new cycle has started
        nxt = [a for a in ann_sorted if a > i]
        if nxt and i >= nxt[0] - 1:
            cd = i - nxt[0]
        cyc[i] = cd
        week[i] = math.floor((cd + 1) / 5)
    even = np.isin(week, [0, 2, 4, 6]) | ((week >= 8) & (week % 2 == 0))
    odd = ~even & (week > -99)
    cycle_info = {"week_counts": {int(k): int(v) for k, v in zip(*np.unique(week[week > -99], return_counts=True))},
                  "even_share": float(even.mean())}

    # ---- sleeve definitions
    sleeves = []  # dict(name, family, asset, builder)

    def add(name, family, asset, fn, primary_cost=None):
        sleeves.append({"name": name, "family": family, "asset": asset, "fn": fn,
                        "cost": primary_cost if primary_cost is not None else (0.0010 if asset == "BTC" else 0.0005)})

    W = {"c2c": "T-1c->Tc", "on": "T-1c->To", "id": "To->Tc", "post": "Tc->T+1c", "post2": "T+1o->T+2c"}
    for a in ASSETS:
        for w in ["c2c", "on", "id", "post", "post2"]:
            add(f"F1_FOMC_{W[w]}_{a}", "F1_preFOMC", a, (lambda m, w=w: build_positions(m, fomc_ev, w)))
    # BTC pure pre-FOMC 14:00 ET -> 14:00 ET: position from segment start? Use custom daily returns later via segments aligned to 14:00.
    for ev_nm, ev in [("ALLMACRO", macro_ev), ("CPI", cpi_ev), ("NFP", nfp_ev)]:
        for a in ASSETS:
            for w in ["c2c", "on", "id", "post"]:
                add(f"F2_{ev_nm}_{W[w]}_{a}", "F2_macroday", a, (lambda m, w=w, ev=ev: build_positions(m, ev, w)))
    for a in ASSETS:
        add(f"F3_NONMACRO_ONLY_{a}", "F3_avoid", a, (lambda m, a=a: nonmacro_positions(m, macro_ev)))
    for a in ["SPY", "QQQ", "IWM"]:
        add(f"F4_EVENWEEK_{a}", "F4_cycle", a, (lambda m: np.repeat(even.astype(float), 2)))
        add(f"F4_ODDWEEK_{a}", "F4_cycle", a, (lambda m: np.repeat(odd.astype(float), 2)))

    # family 5: continuation / reversal of the 08:30 gap
    gap_dir = {}
    for ev_nm, ev in [("CPI", cpi_ev), ("NFP", nfp_ev)]:
        for a in ["SPY", "TLT"]:
            m = mk[a]
            g = np.array([m.seg[2 * i] for i in ev])
            gap_dir[(ev_nm, a)] = np.sign(g)
    for ev_nm, ev in [("CPI", cpi_ev), ("NFP", nfp_ev)]:
        for a in ["SPY", "TLT"]:
            for w in ["id", "post"]:
                for mode in ["CONT", "REV"]:
                    def fn(m, ev=ev, w=w, mode=mode, ev_nm=ev_nm, a=a):
                        d = gap_dir[(ev_nm, a)].copy()
                        if mode == "REV":
                            d = -d
                        return build_positions(m, ev, w, d)
                    add(f"F5_{ev_nm}_{mode}_{W[w]}_{a}", "F5_gap", a, fn)

    results = {"calendar": cal_info, "sanity": sanity, "cycle": cycle_info, "sleeves": {}}

    # bootstrap index sets per period (ETF calendar) and BTC
    IDX = {}
    masks = {}
    for per in PERIODS:
        for btc in [False, True]:
            msk = in_period(cal, per, btc)
            masks[(per, btc)] = msk
            IDX[(per, btc)] = stationary_indices(int(msk.sum()), N_BOOT, MEAN_BLOCK, np.random.default_rng(SEED + len(per) + int(btc)))

    bh_assets = {}
    for a in ASSETS:
        m = mk[a]
        bh_assets[a] = m.c2c.copy()

    def eval_sleeve(sl, cost, keep_periods=("FULL", "IS", "OOS", "SUB")):
        a = sl["asset"]
        m = mk[a]
        pos = sl["fn"](m)
        daily, gross, sides = simulate(m, pos, cost)
        out = {}
        for per in keep_periods:
            msk = masks[(per, a == "BTC")]
            r = daily[msk]
            g = gross[msk]
            f = rf[msk]
            bench = {a: bh_assets[a][msk]}
            if a != "SPY":
                bench["SPY"] = bh_assets["SPY"][msk]
            bs = boot_sharpe(r, f, bench, IDX[(per, a == "BTC")])
            bs["ann_ret"] = float(np.mean(r) * ANN)
            bs["exposure"] = float(np.mean(np.abs(pos[0::2][msk]) + np.abs(pos[1::2][msk])) / 2)
            bs["sides_per_year"] = float(sides[msk].sum() / (msk.sum() / ANN))
            # break-even cost per side: gross excess mean / sides
            gsides = sides[msk].sum()
            bs["breakeven_bps"] = float((g - f).sum() / gsides * 1e4) if gsides > 0 else np.nan
            bs["maxdd"] = maxdd(r)
            out[per] = bs
        return out, daily, pos

    def nonmacro_positions(m, ev):
        pos = np.ones(2 * m.n)
        for i in ev:
            pos[2 * i] = 0
            pos[2 * i + 1] = 0
        return pos

    # evaluate all sleeves at primary and stress cost
    daily_store = {}
    for sl in sleeves:
        a = sl["asset"]
        pc = sl["cost"]
        stress = 0.0010 if a != "BTC" else 0.0020
        res_p, daily_p, pos = eval_sleeve(sl, pc)
        res_s, daily_s, _ = eval_sleeve(sl, stress, keep_periods=("OOS", "SUB"))
        rec = {"family": sl["family"], "asset": a, "primary_cost_bps": pc * 1e4, "primary": res_p, "stress": res_s}
        # event-level stats for event sleeves
        daily_store[sl["name"]] = (daily_p, daily_s, pos)
        results["sleeves"][sl["name"]] = rec

    # ---- BTC pure pre-FOMC sleeve (14:00 ET clock) and fixed UTC variant
    def btc_clock_sleeve(pret, cost):
        # position held from 14:00 ET on T-1 to 14:00 ET on T for each FOMC day T; daily marks at 16:00 ET
        # approximate with daily returns between 14:00 marks: compute window return directly and place it on day T,
        # crediting T-bill on other days. Costs charged on day T.
        m = mk["BTC"]
        daily = rf.copy()
        gross = rf.copy()
        sides = np.zeros(n)
        ev_r = {}
        for i in fomc_ev:
            if np.isnan(pret[i]):
                continue
            g = pret[i]
            daily[i] = g - 2 * cost
            gross[i] = g
            sides[i] = 2
            ev_r[i] = g
        return daily, gross, sides, ev_r

    for nm, pret in [("F1_FOMC_BTC_pure_pre_1400ET", pre_ret), ("F1_FOMC_BTC_pure_pre_fixedUTC", pre_utc)]:
        rec = {"family": "F1_preFOMC", "asset": "BTC", "primary_cost_bps": 10.0, "primary": {}, "stress": {}}
        for lab, cost in [("primary", 0.0010), ("stress", 0.0020)]:
            daily, gross, sides, ev_r = btc_clock_sleeve(pret, cost)
            for per in (PERIODS if lab == "primary" else ("OOS", "SUB")):
                msk = masks[(per, True)]
                bs = boot_sharpe(daily[msk], rf[msk], {"BTC": bh_assets["BTC"][msk], "SPY": bh_assets["SPY"][msk]}, IDX[(per, True)])
                bs["ann_ret"] = float(np.mean(daily[msk]) * ANN)
                gs = sides[msk].sum()
                bs["breakeven_bps"] = float((gross[msk] - rf[msk]).sum() / gs * 1e4) if gs > 0 else np.nan
                bs["maxdd"] = maxdd(daily[msk])
                rec[lab][per] = bs
        results["sleeves"][nm] = rec
        daily_store[nm] = (btc_clock_sleeve(pret, 0.0010)[0], btc_clock_sleeve(pret, 0.0020)[0], None)
        sleeves.append({"name": nm, "family": "F1_preFOMC", "asset": "BTC", "cost": 0.0010})

    # ---- event-level statistics
    def ev_stats(m, ev, kind, direction=None, cost=0.0005, per="OOS", btc=False):
        ev = [i for i in ev]
        r = event_returns(m, ev, kind, direction)
        f = event_rf(m, ev, kind)
        ex = r - f - 2 * cost
        msk = masks[(per, btc)]
        keep = np.array([msk[i] for i in ev]) & ~np.isnan(ex)
        if direction is not None:
            keep &= np.array([d != 0 for d in direction])
        x = ex[keep]
        if len(x) == 0:
            return None
        ci, p = boot_mean_ci(x, np.random.default_rng(SEED + 3))
        srt = np.sort(x)[::-1]
        ex3 = srt[3:] if len(srt) > 3 else srt
        return {"n": int(len(x)), "mean_excess_bps": float(x.mean() * 1e4), "median_excess_bps": float(np.median(x) * 1e4),
                "hit_rate": float(np.mean(x > 0)), "ci_bps": [float(ci[0] * 1e4), float(ci[1] * 1e4)], "p": p,
                "mean_ex_top3_bps": float(ex3.mean() * 1e4), "top3_share": float(srt[:3].sum() / x.sum()) if x.sum() != 0 else np.nan}

    ev_map = {}
    for a in ASSETS:
        for w in ["c2c", "on", "id", "post", "post2"]:
            ev_map[f"F1_FOMC_{W[w]}_{a}"] = (fomc_ev, w, None)
    for ev_nm, ev in [("ALLMACRO", macro_ev), ("CPI", cpi_ev), ("NFP", nfp_ev)]:
        for a in ASSETS:
            for w in ["c2c", "on", "id", "post"]:
                ev_map[f"F2_{ev_nm}_{W[w]}_{a}"] = (ev, w, None)
    for ev_nm, ev in [("CPI", cpi_ev), ("NFP", nfp_ev)]:
        for a in ["SPY", "TLT"]:
            for w in ["id", "post"]:
                for mode in ["CONT", "REV"]:
                    d = gap_dir[(ev_nm, a)] * (1 if mode == "CONT" else -1)
                    ev_map[f"F5_{ev_nm}_{mode}_{W[w]}_{a}"] = (ev, w, d)
    for nm, (ev, w, d) in ev_map.items():
        a = results["sleeves"][nm]["asset"]
        m = mk[a]
        pc = 0.0010 if a == "BTC" else 0.0005
        results["sleeves"][nm]["event"] = {per: ev_stats(m, ev, w, d, pc, per, a == "BTC") for per in ["IS", "OOS", "SUB"]}
    # BTC pure pre event stats
    for nm, pret in [("F1_FOMC_BTC_pure_pre_1400ET", pre_ret), ("F1_FOMC_BTC_pure_pre_fixedUTC", pre_utc)]:
        results["sleeves"][nm]["event"] = {}
        for per in ["IS", "OOS", "SUB"]:
            msk = masks[(per, True)]
            x = np.array([pret[i] - rf[i] - 0.0020 for i in fomc_ev if msk[i] and not np.isnan(pret[i])])
            ci, p = boot_mean_ci(x, np.random.default_rng(SEED + 4))
            srt = np.sort(x)[::-1]
            results["sleeves"][nm]["event"][per] = {"n": int(len(x)), "mean_excess_bps": float(x.mean() * 1e4),
                                                   "median_excess_bps": float(np.median(x) * 1e4), "hit_rate": float(np.mean(x > 0)),
                                                   "ci_bps": [float(ci[0] * 1e4), float(ci[1] * 1e4)], "p": p,
                                                   "mean_ex_top3_bps": float(srt[3:].mean() * 1e4)}

    # ---- announcement vs non-announcement spread (gross close-to-close excess returns)
    spreads = {}
    for a in ASSETS:
        m = mk[a]
        exd = m.c2c - rf
        for ev_nm, ev in [("FOMC", fomc_ev), ("ALLMACRO", macro_ev), ("CPI", cpi_ev), ("NFP", nfp_ev)]:
            flag_all = np.zeros(n, bool)
            flag_all[ev] = True
            for per in ["IS", "OOS", "SUB"]:
                msk = masks[(per, a == "BTC")].copy()
                msk[0] = False
                spreads[f"{a}|{ev_nm}|{per}"] = spread_test(exd[msk], flag_all[msk], np.random.default_rng(SEED + 5))
    # even vs odd week spread
    for a in ["SPY", "QQQ", "IWM"]:
        exd = mk[a].c2c - rf
        for per in ["IS", "OOS", "SUB"]:
            msk = masks[(per, False)].copy()
            msk[0] = False
            sel = msk & (even | odd)
            spreads[f"{a}|EVEN_vs_ODD|{per}"] = spread_test(exd[sel], even[sel], np.random.default_rng(SEED + 6))
    results["spreads"] = spreads

    # ---- BH across all pre-registered OOS sleeves at primary cost
    names = [s["name"] for s in sleeves]
    pvals = [results["sleeves"][nm]["primary"]["OOS"]["p"] for nm in names]
    q = bh(pvals)
    for nm, qq in zip(names, q):
        results["sleeves"][nm]["bh_q_oos"] = float(qq)
    results["n_sleeves"] = len(names)

    # ---- gates
    gate = []
    for nm in names:
        rec = results["sleeves"][nm]
        o = rec["primary"]["OOS"]
        a = rec["asset"]
        beats_bh = o.get(f"diff_{a}", -1) > 0 and o.get(f"diff_{a}_ci", [-1])[0] > 0
        gate_pass = o["ci"][0] > 0 and rec["bh_q_oos"] < 0.05
        rec["gate_ci_bh"] = bool(gate_pass)
        rec["beats_bh_ci"] = bool(beats_bh)
        if gate_pass:
            gate.append(nm)
    results["gate_passers"] = gate

    # ---- year by year OOS and ex-top-3 for every sleeve (primary cost)
    for sl in sleeves:
        nm = sl["name"]
        a = sl["asset"]
        daily_p, daily_s, pos = daily_store[nm]
        yb = {}
        for y in range(2020, 2027):
            msk = (cal.year == y) & masks[("OOS", a == "BTC")]
            if msk.sum() == 0:
                continue
            yb[y] = {"ann_excess": float(np.mean(daily_p[msk] - rf[msk]) * ANN), "sharpe": sharpe(daily_p[msk] - rf[msk])}
        results["sleeves"][nm]["yearly_oos"] = yb
        # ex-top-3 event days: remove the 3 best days of the sleeve within OOS (set to T-bill)
        msk = masks[("OOS", a == "BTC")]
        ex = daily_p - rf
        top = np.argsort(np.where(msk, ex, -np.inf))[::-1][:3]
        ex2 = ex.copy()
        ex2[top] = 0.0
        results["sleeves"][nm]["oos_sharpe_ex_top3"] = sharpe(ex2[msk])
        results["sleeves"][nm]["oos_top3_days"] = [cal[i].strftime("%Y-%m-%d") for i in top]

    # benchmarks
    bench = {}
    for a in ASSETS:
        for per in PERIODS:
            msk = masks[(per, a == "BTC")]
            bench[f"{a}|{per}"] = {"sharpe": sharpe(bh_assets[a][msk] - rf[msk]), "ann_ret": float(np.mean(bh_assets[a][msk]) * ANN)}
    for per in PERIODS:
        msk = masks[(per, False)]
        bench[f"TBILL|{per}"] = {"ann_ret": float(np.mean(rf[msk]) * ANN)}
    results["benchmarks"] = bench

    os.makedirs(OUT, exist_ok=True)
    with gzip.open(os.path.join(OUT, "results.json.gz"), "wt") as fh:
        json.dump(results, fh, indent=1, default=float)
    print("sleeves", len(names), "gate passers", gate)
    print(json.dumps(cal_info["fomc_by_year"]), json.dumps(cal_info["cpi_by_year"]), json.dumps(cal_info["nfp_by_year"]))


if __name__ == "__main__":
    main()

