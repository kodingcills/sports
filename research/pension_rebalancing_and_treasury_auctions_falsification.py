#!/usr/bin/env python3
"""Pension / target-date month-end rebalancing flow and US Treasury 10Y/30Y auction cycle falsification.

Family 1: month-end / quarter-end stock-bond rebalancing (SPY, QQQ vs TLT, IEF, AGG), signal at the
          close K trading days before month-end, entry at the next open, exit at the month-end close.
Family 2: Lou, Yan & Zhang (2013) Treasury auction cycle on TLT / IEF using official Fiscal Data
          auction_date values (nominal 10-Year notes and 30-Year bonds, reopenings included, TIPS excluded).

Reads cached ETF daily OHLCV (data/spl130, data/spl117, data/spl139), DGS3MO (data/spl125) and the
compact official auction list data/spl144/auctions_10y_30y.json. Writes data/spl144/results.json and
data/spl144/tables.md. $0 live capital, $0 paid APIs.
"""
import gzip
import json
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = lambda *p: os.path.join(ROOT, "data", *p)
OUT = D("spl144")
START, END = "2003-01-01", "2026-12-24"
PERIODS = {
    "FULL": ("2003-01-01", "2026-12-24"),
    "IS": ("2003-01-01", "2019-12-31"),
    "OOS": ("2020-01-01", "2026-12-24"),
    "SUB": ("2023-01-01", "2026-12-24"),
}
ANN = 252
N_BOOT = 2000
N_EVBOOT = 4000
MEAN_BLOCK = 10
SEED = 144
PRIMARY = 0.0005
STRESS = 0.0010


# ----------------------------------------------------------------------------- data
def read_yahoo(path):
    raw = open(path, "rb").read()
    if path.endswith(".gz"):
        raw = gzip.decompress(raw)
    res = json.loads(raw)["chart"]["result"][0]
    ts = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
    q = res["indicators"]["quote"][0]
    adj = res["indicators"]["adjclose"][0]["adjclose"]
    df = pd.DataFrame({"open": q["open"], "close": q["close"], "adj": adj, "high": q["high"],
                       "low": q["low"], "vol": q["volume"]},
                      index=pd.Index([t.date() for t in ts], name="date"))
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["open", "close", "adj"])
    f = df["adj"] / df["close"]
    df["ao"] = df["open"] * f
    df["ac"] = df["adj"]
    df.index = pd.to_datetime(df.index)
    return df


def load_prices():
    px = {
        "SPY": read_yahoo(D("spl130", "yahoo_SPY.json.gz")),
        "TLT": read_yahoo(D("spl130", "yahoo_TLT.json.gz")),
        "IEF": read_yahoo(D("spl130", "yahoo_IEF.json.gz")),
        "AGG": read_yahoo(D("spl130", "yahoo_AGG.json.gz")),
    }
    q = read_yahoo(D("spl117", "yahoo_QQQ.json.gz"))
    qe = read_yahoo(D("spl139", "yahoo_QQQ_early.json"))
    px["QQQ"] = pd.concat([qe[qe.index < q.index.min()], q]).sort_index()
    return px


def load_rf(cal):
    tb = pd.read_csv(D("spl125", "DGS3MO.csv"), parse_dates=["observation_date"])
    s = pd.to_numeric(tb["DGS3MO"], errors="coerce")
    s.index = tb["observation_date"]
    s = s.dropna()
    s = s.reindex(s.index.union(cal)).ffill().reindex(cal)
    days = np.r_[1, np.diff(cal.values).astype("timedelta64[D]").astype(int)]
    return (s.values / 100.0) * days / 365.0


def load_auctions():
    rows = json.load(open(D("spl144", "auctions_10y_30y.json")))
    df = pd.DataFrame(rows)
    df = df[df["inflation_index_security"] == "No"].copy()
    for c in ["auction_date", "issue_date", "record_date", "announcemt_date"]:
        df[c] = pd.to_datetime(df[c])
    df["term"] = df["original_security_term"]
    return df.sort_values("auction_date").reset_index(drop=True)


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
        out[f"diff_{bn}"] = float(obs - sharpe(xb))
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


def boot_mean_ci(x, rng, B=N_EVBOOT):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return [np.nan, np.nan], np.nan
    idx = rng.integers(0, len(x), size=(B, len(x)))
    bm = x[idx].mean(1)
    obs = x.mean()
    p = float((1 + np.sum((bm - obs) >= obs)) / (B + 1))
    return [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))], p


# ----------------------------------------------------------------------------- engine
class Panel:
    """Segment returns on the SPY trading calendar. Segment 2d = close d-1 -> open d, 2d+1 = open d -> close d."""

    def __init__(self, px, cal, rf):
        self.cal = cal
        self.n = len(cal)
        self.rf = rf
        self.rf_seg = np.repeat(rf / 2.0, 2)
        self.seg = {}
        self.c2c = {}
        for k, df in px.items():
            d = df.reindex(cal)
            on = (d["ao"] / d["ac"].shift(1) - 1).values
            idr = (d["ac"] / d["ao"] - 1).values
            s = np.empty(2 * self.n)
            s[0::2] = on
            s[1::2] = idr
            self.seg[k] = s
            self.c2c[k] = (d["ac"] / d["ac"].shift(1) - 1).values
        self.ac = {k: df.reindex(cal)["ac"].values for k, df in px.items()}
        self.avail = {k: np.isfinite(self.seg[k]) for k in px}


def seg_of(day, when):
    """First segment index at/after a boundary: when='open' -> intraday of day; when='close' -> overnight into day+1."""
    return 2 * day + 1 if when == "open" else 2 * day + 2


def simulate(P, legs, windows, cost):
    """legs: dict asset -> weight (+1/-1). windows: list of (start_seg, end_seg_exclusive, scale) non-overlapping.
    Idle cash earns T-bills. Short legs: collateral earns T-bills, 0% rebate on short proceeds.
    L/S: long leg financed by short proceeds (0% rebate) -> r_long - r_short, no T-bill credit while on."""
    N = 2 * P.n
    pos = {a: np.zeros(N) for a in legs}
    on = np.zeros(N, bool)
    for s0, s1, sc in windows:
        s0 = max(s0, 0)
        s1 = min(s1, N)
        if s1 <= s0:
            continue
        on[s0:s1] = True
        for a, w in legs.items():
            pos[a][s0:s1] = w * sc
    gross = np.where(on, 0.0, P.rf_seg)
    turn = np.zeros(N)
    for a, w in legs.items():
        pa = pos[a]
        seg = np.nan_to_num(P.seg[a], nan=0.0)
        gross += pa * seg
        prev = np.r_[0.0, pa[:-1]]
        turn += np.abs(pa - prev)
    turn[-1] += sum(abs(pos[a][-1]) for a in legs)
    net = gross - turn * cost
    daily = (1 + net[0::2]) * (1 + net[1::2]) - 1
    gdaily = (1 + gross[0::2]) * (1 + gross[1::2]) - 1
    sides = turn[0::2] + turn[1::2]
    invested = on[0::2] | on[1::2]
    return daily, gdaily, sides, invested


def window_leg_return(P, legs, s0, s1):
    s0 = max(s0, 0)
    s1 = min(s1, 2 * P.n)
    if s1 <= s0:
        return np.nan
    tot = 1.0
    for a, w in legs.items():
        seg = P.seg[a][s0:s1]
        if not np.all(np.isfinite(seg)):
            return np.nan
        tot *= 1 + w * (np.prod(1 + seg) - 1)
    return tot - 1


def in_period(dates, per):
    a, b = PERIODS[per]
    return (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))


# ----------------------------------------------------------------------------- sleeves
def month_ends(cal):
    s = pd.Series(np.arange(len(cal)), index=cal)
    me = s.groupby([cal.year, cal.month]).max().values
    # drop a trailing incomplete month (data ends 2026-12-24, before the December month-end)
    last = cal[-1]
    if len(me) and me[-1] == len(cal) - 1 and (last + pd.offsets.BDay(1)).month == last.month:
        me = me[:-1]
    return me


def build_family1(P):
    cal = P.cal
    me = month_ends(cal)
    me = me[me < len(cal)]
    sleeves = []
    pairs = [("SPY", "TLT"), ("SPY", "IEF"), ("SPY", "AGG"), ("QQQ", "TLT")]
    thrs = [0.0, 0.02, 0.04, 0.06]

    def spread(stock, bond, a, b):
        A, B = P.ac[stock], P.ac[bond]
        if a < 0 or not (np.isfinite(A[a]) and np.isfinite(B[a]) and np.isfinite(A[b]) and np.isfinite(B[b])):
            return np.nan
        return (A[b] / A[a] - 1) - (B[b] / B[a] - 1)

    for stock, bond in pairs:
        for scope in ["M", "Q"]:
            for K in [5, 4, 3]:
                for thr in thrs:
                    ev = []
                    for j, e in enumerate(me):
                        if j == 0:
                            continue
                        qend = cal[e].month in (3, 6, 9, 12)
                        if scope == "Q" and not qend:
                            continue
                        t = e - K
                        if t + 1 > e:
                            continue
                        if scope == "Q":
                            # previous quarter-end close
                            prevq = [me[k] for k in range(j) if cal[me[k]].month in (3, 6, 9, 12)]
                            if not prevq:
                                continue
                            base = prevq[-1]
                        else:
                            base = me[j - 1]
                        sp = spread(stock, bond, base, t)
                        if not np.isfinite(sp):
                            continue
                        if sp > thr:
                            d = 1  # stocks beat bonds -> sell stocks, buy bonds: long bond / short stock
                        elif sp < -thr:
                            d = -1  # bonds beat stocks -> long stock / short bond
                        else:
                            d = 0
                        ev.append({"e": int(e), "t": int(t), "d": d, "spread": float(sp),
                                   "date": cal[e]})
                    for style in ["LS", "LO", "MOM"]:
                        for entry in ["open", "close"]:
                            for exit_ in ["me_close", "me1_open"]:
                                primary = entry == "open" and exit_ == "me_close"
                                sleeves.append({"family": "F1", "kind": style, "stock": stock, "bond": bond,
                                                "scope": scope, "K": K, "thr": thr, "entry": entry,
                                                "exit": exit_, "events": ev, "primary": primary,
                                                "name": f"F1_{style}_{stock}-{bond}_{'Qend' if scope == 'Q' else 'Mend'}_K{K}_thr{int(thr*100)}"
                                                        + ("" if primary else f"_{entry}entry_{exit_}")})
        # new-month reversal: signal = completed month stock-minus-bond return at month-end close
        for scope in ["M", "Q"]:
            for thr in thrs:
                ev = []
                for j, e in enumerate(me):
                    if j == 0 or e + 3 >= len(cal):
                        continue
                    if scope == "Q" and cal[e].month not in (3, 6, 9, 12):
                        continue
                    sp = spread(stock, bond, me[j - 1], e)
                    if not np.isfinite(sp):
                        continue
                    # forced flow pushed bonds up / stocks down when sp>0; reversal = long stock / short bond
                    d = -1 if sp > thr else (1 if sp < -thr else 0)
                    ev.append({"e": int(e), "t": int(e), "d": d, "spread": float(sp), "date": cal[e]})
                for style in ["REV_LS", "REV_LO"]:
                    for entry in ["open", "close"]:
                        primary = entry == "open"
                        sleeves.append({"family": "F1", "kind": style, "stock": stock, "bond": bond,
                                        "scope": scope, "K": 0, "thr": thr, "entry": entry, "exit": "d3_close",
                                        "events": ev, "primary": primary,
                                        "name": f"F1_{style}_{stock}-{bond}_{'Qend' if scope == 'Q' else 'Mend'}_thr{int(thr*100)}"
                                                + ("" if primary else "_closeentry")})
    return sleeves


def f1_windows(P, sl):
    legs_by_event = []
    windows = []
    stock, bond = sl["stock"], sl["bond"]
    for ev in sl["events"]:
        d = ev["d"]
        if d == 0:
            continue
        e, t = ev["e"], ev["t"]
        kind = sl["kind"]
        if kind.startswith("REV"):
            s0 = seg_of(e + 1, "open") if sl["entry"] == "open" else seg_of(e, "close")
            s1 = seg_of(e + 3, "close")
        else:
            s0 = seg_of(t + 1, "open") if sl["entry"] == "open" else seg_of(t, "close")
            s1 = seg_of(e, "close") if sl["exit"] == "me_close" else seg_of(e + 1, "open")
        if s1 > 2 * P.n or s0 >= 2 * P.n:
            continue
        dd = -d if kind == "MOM" else d
        if kind in ("LS", "MOM", "REV_LS"):
            # dd=+1: long bond / short stock ; dd=-1: long stock / short bond
            legs = {bond: float(dd), stock: float(-dd)}
        else:
            legs = {bond: 1.0} if dd == 1 else {stock: 1.0}
        windows.append((s0, s1, 1.0))
        legs_by_event.append((legs, s0, s1, ev))
    return legs_by_event


def simulate_events(P, evlegs, cost):
    """Simulate a list of (legs, s0, s1, ev). Overlapping windows are netted segment by segment
    (two overlapping longs stay one long; a long overlapping a short nets to flat), so combined
    10Y+30Y auction sets keep every auction instead of dropping overlaps."""
    N = 2 * P.n
    assets = sorted({a for legs, _, _, _ in evlegs for a in legs})
    pos = {a: np.zeros(N) for a in assets}
    kept = []
    for legs, s0, s1, ev in evlegs:
        s0c, s1c = max(s0, 0), min(s1, N)
        if s1c <= s0c:
            continue
        for a, w in legs.items():
            pos[a][s0c:s1c] += w
        kept.append((legs, s0, s1, ev))
    for a in assets:
        pos[a] = np.clip(pos[a], -1.0, 1.0)
    on = np.zeros(N, bool)
    for a in assets:
        on |= pos[a] != 0
    gross = np.where(on, 0.0, P.rf_seg)
    turn = np.zeros(N)
    for a in assets:
        pa = pos[a]
        gross += pa * np.nan_to_num(P.seg[a], nan=0.0)
        prev = np.r_[0.0, pa[:-1]]
        turn += np.abs(pa - prev)
    turn[-1] += sum(abs(pos[a][-1]) for a in assets)
    net = gross - turn * cost
    daily = (1 + net[0::2]) * (1 + net[1::2]) - 1
    gdaily = (1 + gross[0::2]) * (1 + gross[1::2]) - 1
    sides = turn[0::2] + turn[1::2]
    invested = on[0::2] | on[1::2]
    return daily, gdaily, sides, invested, kept, 0


def event_table(P, sl, evlegs, kept, cost):
    """Per-event net returns. Cycle sleeves combine the pre-auction short and post-auction long legs
    of the same auction into one event."""
    rows = []
    if sl["kind"] == "CYCLE":
        by = {}
        for legs, s0, s1, ev in kept:
            by.setdefault(ev["i"], []).append((legs, s0, s1, ev))
        for i, grp in by.items():
            tot = 1.0
            ok = True
            ns = 0
            for legs, s0, s1, ev in grp:
                g = window_leg_return(P, legs, s0, s1)
                if not np.isfinite(g):
                    ok = False
                    break
                tot *= 1 + g
                ns += 2 * sum(abs(w) for w in legs.values())
            if ok:
                rows.append((pd.Timestamp(ev["date"]), tot - 1 - ns * cost, min(g_[1] for g_ in grp), max(g_[2] for g_ in grp)))
    else:
        for legs, s0, s1, ev in kept:
            g = window_leg_return(P, legs, s0, s1)
            if not np.isfinite(g):
                continue
            ns = 2 * sum(abs(w) for w in legs.values())
            rows.append((pd.Timestamp(ev["date"]), g - ns * cost, s0, s1))
    return pd.DataFrame(rows, columns=["date", "ret", "s0", "s1"])


def build_family2(P, auc):
    cal = P.cal
    idx = {}
    for _, r in auc.iterrows():
        d = r["auction_date"]
        i = cal.searchsorted(d)
        if i < len(cal) and cal[i] == d:
            idx.setdefault(r["term"], []).append(int(i))
    sets = {
        "10Y": idx.get("10-Year", []),
        "30Y": idx.get("30-Year", []),
        "10Y30Y": sorted(idx.get("10-Year", []) + idx.get("30-Year", [])),
    }
    sets["Refunding"] = [i for i in sets["10Y30Y"] if cal[i].month in (2, 5, 8, 11)]
    sleeves = []
    for asset in ["TLT", "IEF"]:
        for sname, ev in sets.items():
            for entry in ["T_close", "T1_open"]:
                for H in [1, 3, 5, 10]:
                    sleeves.append({"family": "F2", "kind": "POST", "asset": asset, "set": sname, "entry": entry,
                                    "H": H, "events": ev, "primary": entry == "T1_open",
                                    "name": f"F2_POST_{asset}_{sname}_{entry}_H{H}"})
            for entry in ["Tm5_open", "Tm3_open"]:
                for exit_ in ["T_open", "T_close"]:
                    sleeves.append({"family": "F2", "kind": "PRE_SHORT", "asset": asset, "set": sname,
                                    "entry": entry, "exit": exit_, "events": ev, "primary": True,
                                    "name": f"F2_PRESHORT_{asset}_{sname}_{entry}_{exit_}"})
            for post in ["T_close", "T1_open"]:
                sleeves.append({"family": "F2", "kind": "CYCLE", "asset": asset, "set": sname, "post": post,
                                "events": ev, "primary": post == "T1_open",
                                "name": f"F2_CYCLE_{asset}_{sname}_shortTm5open-Tclose_long{post}-T5close"})
    return sleeves, sets


def f2_windows(P, sl):
    out = []
    a = sl["asset"]
    for i in sl["events"]:
        if sl["kind"] == "POST":
            s0 = seg_of(i, "close") if sl["entry"] == "T_close" else seg_of(i + 1, "open")
            s1 = seg_of(i + sl["H"], "close")
            if sl["entry"] == "T1_open" and sl["H"] < 1:
                continue
            out.append([({a: 1.0}, s0, s1, {"i": i, "date": P.cal[i]})])
        elif sl["kind"] == "PRE_SHORT":
            k = 5 if sl["entry"] == "Tm5_open" else 3
            s0 = seg_of(i - k, "open")
            s1 = seg_of(i, "open") if sl["exit"] == "T_open" else seg_of(i, "close")
            out.append([({a: -1.0}, s0, s1, {"i": i, "date": P.cal[i]})])
        else:
            s0 = seg_of(i - 5, "open")
            s1 = seg_of(i, "close")
            p0 = seg_of(i, "close") if sl["post"] == "T_close" else seg_of(i + 1, "open")
            p1 = seg_of(i + 5, "close")
            out.append([({a: -1.0}, s0, s1, {"i": i, "date": P.cal[i]}),
                        ({a: 1.0}, p0, p1, {"i": i, "date": P.cal[i]})])
    flat = [w for grp in out for w in grp if w[1] >= 0 and w[2] <= 2 * P.n]
    return flat


# ----------------------------------------------------------------------------- evaluation
def perf_block(daily, rf, mask, benches, IDX=None):
    r = daily[mask]
    f = rf[mask]
    out = {"n_days": int(mask.sum()), "ann_ret": float(np.mean(r) * ANN), "sharpe_excess": sharpe(r - f),
           "maxdd": maxdd(r), "ann_vol": float(np.std(r, ddof=1) * math.sqrt(ANN))}
    if IDX is not None:
        b = boot_sharpe(r, f, {k: v[mask] for k, v in benches.items()}, IDX)
        out.update({"ci": b["ci"], "p": b["p"]})
        for k in benches:
            out[f"diff_{k}"] = b[f"diff_{k}"]
            out[f"diff_{k}_ci"] = b[f"diff_{k}_ci"]
    return out


def breakeven(P, evlegs, rf, mask):
    """Cost per side (bps) at which mean daily excess over T-bills in the period is zero."""
    d0, g0, sides, *_ = simulate_events(P, evlegs, 0.0)
    d1, *_ = simulate_events(P, evlegs, 0.0001)
    ex0 = np.mean((d0 - rf)[mask])
    ex1 = np.mean((d1 - rf)[mask])
    slope = (ex0 - ex1) / 1.0  # per bp
    if slope <= 0:
        return np.nan
    return float(ex0 / slope)


def evaluate(P, sl, evlegs, benches, IDXS, rng, costs=(PRIMARY, STRESS)):
    cal = P.cal
    res = {"name": sl["name"], "family": sl["family"], "kind": sl["kind"], "primary": sl["primary"]}
    for c in costs:
        daily, gdaily, sides, invested, kept, skipped = simulate_events(P, evlegs, c)
        tag = f"{int(round(c*1e4))}bp"
        rr = {"skipped_overlap": skipped, "n_windows": len(kept)}
        for per in ["FULL", "IS", "OOS", "SUB"]:
            mask = in_period(cal, per)
            blk = perf_block(daily, P.rf, mask, benches, IDXS[per] if per in IDXS else None)
            yrs = mask.sum() / ANN
            blk["sides_per_year"] = float(sides[mask].sum() / yrs)
            blk["time_invested"] = float(invested[mask].mean())
            rr[per] = blk
        evd = event_table(P, sl, evlegs, kept, c)
        for per in ["IS", "OOS", "SUB"]:
            m = in_period(pd.DatetimeIndex(evd["date"]), per) if len(evd) else np.array([], bool)
            x = evd.loc[m, "ret"].values if len(evd) else np.array([])
            ci, p = boot_mean_ci(x, rng)
            rr[f"event_{per}"] = {"n": int(len(x)), "mean_bps": float(np.mean(x) * 1e4) if len(x) else np.nan,
                                 "median_bps": float(np.median(x) * 1e4) if len(x) else np.nan,
                                 "hit": float(np.mean(x > 0)) if len(x) else np.nan, "ci_bps": [v * 1e4 for v in ci],
                                 "p": p}
        # ex-top-3 events (OOS): drop the 3 best OOS events, replace those days by T-bills
        m = in_period(pd.DatetimeIndex(evd["date"]), "OOS") if len(evd) else np.array([], bool)
        oos_ev = evd.loc[m].sort_values("ret", ascending=False) if len(evd) else evd
        d2 = daily.copy()
        for _, row in oos_ev.head(3).iterrows():
            a0, a1 = int(row["s0"]), int(row["s1"])
            for s in range(max(a0, 0), min(a1, 2 * P.n)):
                day = s // 2
                # replace the day's return by rf (approximation at day level)
                d2[day] = P.rf[day]
        mask = in_period(cal, "OOS")
        rr["OOS_ex_top3_sharpe"] = sharpe((d2 - P.rf)[mask])
        if len(oos_ev) > 3:
            rr["OOS_ex_top3_event_mean_bps"] = float(oos_ev["ret"].values[3:].mean() * 1e4)
        # year by year OOS
        yb = {}
        for y in range(2020, 2027):
            ym = (cal.year == y) & in_period(cal, "OOS")
            yb[str(y)] = {"ret": float(np.prod(1 + daily[ym]) - 1), "sharpe_excess": sharpe((daily - P.rf)[ym])}
        rr["yearly_oos"] = yb
        rr["breakeven_bps_OOS"] = breakeven(P, evlegs, P.rf, mask)
        rr["breakeven_bps_IS"] = breakeven(P, evlegs, P.rf, in_period(cal, "IS"))
        res[tag] = rr
    return res


def auction_day_check(P, sets, auc, rng):
    cal = P.cal
    out = {}
    allev = sets["10Y30Y"]
    for asset in ["TLT", "IEF"]:
        r = P.c2c[asset]
        lab = np.full(P.n, "non", dtype=object)
        for i in allev:
            for k in range(-5, 0):
                if 0 <= i + k < P.n and lab[i + k] == "non":
                    lab[i + k] = "pre"
            lab[i] = "auction"
        for i in allev:
            for k in range(1, 6):
                if 0 <= i + k < P.n and lab[i + k] == "non":
                    lab[i + k] = "post"
        for per in ["FULL", "IS", "OOS", "SUB"]:
            mask = in_period(cal, per) & np.isfinite(r)
            row = {}
            for L in ["pre", "auction", "post", "non"]:
                x = r[mask & (lab == L)]
                ci, _ = boot_mean_ci(x, rng)
                row[L] = {"n": int(len(x)), "mean_bps": float(np.mean(x) * 1e4), "ci_bps": [c * 1e4 for c in ci]}
            # event-clustered: per-auction cumulative pre (T-5 close -> T-1 close) and post (T close -> T+5 close)
            pre_ev, post_ev, auc_ev = [], [], []
            for i in allev:
                if not mask[i]:
                    continue
                if i - 5 >= 0:
                    pre_ev.append(np.prod(1 + r[i - 4:i]) - 1)  # closes T-5 -> T-1 : days T-4..T-1
                if i + 5 < P.n:
                    post_ev.append(np.prod(1 + r[i + 1:i + 6]) - 1)
                auc_ev.append(r[i])
            for nm, x in [("pre_T-5close_to_T-1close", pre_ev), ("post_Tclose_to_T+5close", post_ev),
                          ("auction_day_c2c", auc_ev)]:
                ci, p = boot_mean_ci(np.array(x), rng)
                row[nm] = {"n": len(x), "mean_bps": float(np.mean(x) * 1e4) if x else np.nan,
                           "ci_bps": [c * 1e4 for c in ci], "p": p}
            out[f"{asset}_{per}"] = row
    # date-field verification: TLT volume / range relative to trailing 60d median by offset from each candidate field
    ver = {}
    t = P
    df = read_yahoo(D("spl130", "yahoo_TLT.json.gz")).reindex(cal)
    v = df["vol"].values.astype(float)
    rg = ((df["high"] - df["low"]) / df["close"]).values
    rv = v / pd.Series(v).rolling(60, min_periods=20).median().shift(1).values
    rr = rg / pd.Series(rg).rolling(60, min_periods=20).median().shift(1).values
    for field in ["auction_date", "issue_date", "announcemt_date"]:
        ds = sorted(set(auc[field].dropna()))
        ids = [cal.searchsorted(d) for d in ds if d >= cal[0] and d <= cal[-1]]
        ids = [i for i in ids if i < P.n and cal[i] == ds[0] or True]
        row = {}
        for sh in range(-5, 6):
            ii = [i + sh for i in ids if 0 <= i + sh < P.n]
            row[str(sh)] = {"vol_ratio_median": float(np.nanmedian(rv[ii])), "range_ratio_median": float(np.nanmedian(rr[ii]))}
        ver[field] = row
    out["field_verification_TLT"] = ver
    # 10 random auctions: TLT relative volume from -2..+2 around auction_date
    rs = np.random.default_rng(SEED)
    ids = [cal.searchsorted(d) for d in sorted(set(auc["auction_date"])) if cal[0] <= d <= cal[-1]]
    pick = sorted(rs.choice(len(ids), 10, replace=False))
    out["random10"] = [{"auction_date": str(cal[ids[k]].date()),
                        "tlt_rel_vol_-2..+2": [round(float(rv[ids[k] + s]), 2) for s in range(-2, 3)]}
                       for k in pick]
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    px = load_prices()
    cal = px["SPY"].index
    cal = cal[(cal >= "2002-11-01") & (cal <= END)]
    rf = load_rf(cal)
    P = Panel(px, cal, rf)
    auc = load_auctions()
    rng = np.random.default_rng(SEED)
    benches = {"SPY": np.nan_to_num(P.c2c["SPY"]), "TLT": np.nan_to_num(P.c2c["TLT"])}
    IDXS = {}
    for per in ["OOS", "SUB", "IS"]:
        n = int(in_period(cal, per).sum())
        IDXS[per] = stationary_indices(n, N_BOOT, MEAN_BLOCK, np.random.default_rng(SEED + len(per)))
    f1 = build_family1(P)
    f2, sets = build_family2(P, auc)
    print("sleeves", len(f1), len(f2), {k: len(v) for k, v in sets.items()}, flush=True)
    results = []
    for sl in f1:
        ev = f1_windows(P, sl)
        results.append(evaluate(P, sl, ev, benches, IDXS, rng))
    print("family1 done", flush=True)
    for sl in f2:
        ev = f2_windows(P, sl)
        results.append(evaluate(P, sl, ev, benches, IDXS, rng))
    print("family2 done", flush=True)
    prim = [r for r in results if r["primary"]]
    for tag in ["5bp", "10bp"]:
        q = bh([r[tag]["OOS"]["p"] for r in prim])
        for r, qq in zip(prim, q):
            r[tag]["OOS"]["q_bh"] = float(qq)
    check = auction_day_check(P, sets, auc, rng)
    lo_diag = {}
    for sl in f1:
        if sl["kind"] != "LO" or not sl["primary"]:
            continue
        rows = []
        for e in sl["events"]:
            t = e["t"]
            s0 = seg_of(t + 1, "open")
            s1 = seg_of(e["e"], "close")
            rows.append((pd.Timestamp(e["date"]), e["d"],
                         window_leg_return(P, {sl["stock"]: 1.0}, s0, s1),
                         window_leg_return(P, {sl["bond"]: 1.0}, s0, s1)))
        df = pd.DataFrame(rows, columns=["date", "d", "stock", "bond"])
        dd = {}
        for per in ["IS", "OOS", "SUB"]:
            x = df[in_period(pd.DatetimeIndex(df["date"]), per)]
            tr = x[x["d"] != 0]
            g = np.where(tr["d"] == 1, tr["bond"], tr["stock"])
            hs = tr[tr["d"] == -1]
            hb = tr[tr["d"] == 1]
            dd[per] = {"n_windows": int(len(x)), "uncond_stock_bps": float(x["stock"].mean() * 1e4),
                       "uncond_bond_bps": float(x["bond"].mean() * 1e4), "n_traded": int(len(tr)),
                       "strategy_gross_bps": float(np.mean(g) * 1e4) if len(tr) else np.nan,
                       "n_held_stock": int(len(hs)), "n_held_bond": int(len(hb)),
                       "stock_bps_when_held": float(hs["stock"].mean() * 1e4) if len(hs) else np.nan,
                       "bond_bps_when_held": float(hb["bond"].mean() * 1e4) if len(hb) else np.nan}
        lo_diag[sl["name"]] = dd
    bench_stats = {}
    for per in ["IS", "OOS", "SUB"]:
        mask = in_period(cal, per)
        for b, x in benches.items():
            bench_stats[f"{b}_{per}"] = {"ann_ret": float(np.mean(x[mask]) * ANN), "sharpe_excess": sharpe((x - rf)[mask]),
                                        "maxdd": maxdd(x[mask])}
        bench_stats[f"TBILL_{per}"] = float(np.mean(rf[mask]) * ANN)
    meta = {"n_primary": len(prim), "n_all": len(results),
            "auction_counts": {k: len(v) for k, v in sets.items()},
            "auction_counts_by_period": {per: {k: int(sum(in_period(cal[[v]], per)[0] for v in vs)) for k, vs in sets.items()}
                                         for per in ["IS", "OOS", "SUB"]},
            "nominal_auctions": int(len(auc)), "qqq_start": str(px["QQQ"].index.min().date()),
            "agg_start": str(px["AGG"].index.min().date())}
    json.dump({"meta": meta, "benchmarks": bench_stats, "auction_check": check, "lo_window_diagnostic": lo_diag, "results": results},
              open(os.path.join(OUT, "results.json"), "w"), separators=(",", ":"), default=str)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
