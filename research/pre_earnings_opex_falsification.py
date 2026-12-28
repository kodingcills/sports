#!/usr/bin/env python3
"""Causal S&P 500 pre-earnings announcement premium + monthly OpEx / quad-witching calendar falsification.

$0 offline study. Zero downloads: reuses cached data only.
- S&P 500 universe + Yahoo daily OHLCV/adjclose + SEC 8-K Item 2.02 acceptance timestamps
  (data/spl106/, data/spl105/) via the loader in research/sp500_pead_scale_falsification.py.
- SPY / QQQ / IWM daily bars 2008-06 .. 2026-12-24 (data/spl117/yahoo_*.json.gz).
- FRED DGS3MO (data/spl117/DGS3MO.csv.gz).

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/pre_earnings_opex_falsification.py
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "spl124"
OUT.mkdir(parents=True, exist_ok=True)
ANN = 252
SEED = 20261228
N_BOOT = 4000
CAP = 0.10
OOS_START = pd.Timestamp("2021-01-04")
OOS_END = pd.Timestamp("2026-12-24")
EARN_IS_START = pd.Timestamp("2016-01-04")
OPEX_IS_START = pd.Timestamp("2010-01-04")

spec = importlib.util.spec_from_file_location("pead", ROOT / "research" / "sp500_pead_scale_falsification.py")
pead = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pead)


# ------------------------------------------------------------------ helpers
def load_etf(t):
    d = json.loads(gzip.open(ROOT / "data" / "spl117" / f"yahoo_{t}.json.gz").read())["chart"]["result"][0]
    q = d["indicators"]["quote"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    df = pd.DataFrame({"open": q["open"], "close": q["close"], "adjclose": d["indicators"]["adjclose"][0]["adjclose"]}, index=idx)
    df = df[~df.index.duplicated(keep="last")].dropna()
    df = df[(df["open"] > 0) & (df["close"] > 0)]
    df["adjopen"] = df["open"] * df["adjclose"] / df["close"]
    return df


def tbill_daily(cal):
    tb = pd.read_csv(ROOT / "data" / "spl117" / "DGS3MO.csv.gz", na_values=["."])
    tb.columns = ["date", "rate"]
    tb["date"] = pd.to_datetime(tb["date"])
    tb = tb.set_index("date")["rate"].astype(float).sort_index() / 100.0
    # rate known at prior close; daily accrual
    return tb.reindex(cal.union(tb.index)).ffill().reindex(cal).shift(1).bfill() / ANN


def sharpe(r, rf):
    e = (r - rf.reindex(r.index)).dropna()
    sd = e.std(ddof=1)
    return float(e.mean() / sd * math.sqrt(ANN)) if sd > 0 else np.nan


def cagr(r):
    r = r.dropna()
    return float((1 + r).prod() ** (ANN / len(r)) - 1)


def maxdd(r):
    eq = (1 + r.dropna()).cumprod()
    return float((eq / eq.cummax() - 1).min())


def block_idx(n, rng, block):
    nb = int(math.ceil(n / block))
    st = rng.integers(0, n, size=nb)
    return ((st[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]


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


def two_sided_p_from_boot(b):
    b = np.asarray(b)
    return float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))


def cluster_boot_mean(vals, clusters, rng, n_boot=N_BOOT):
    df = pd.DataFrame({"v": vals, "c": clusters}).dropna()
    groups = [g["v"].values for _, g in df.groupby("c")]
    k = len(groups)
    sums = np.array([g.sum() for g in groups])
    cnts = np.array([len(g) for g in groups])
    out = np.empty(n_boot)
    for b in range(n_boot):
        ii = rng.integers(0, k, size=k)
        out[b] = sums[ii].sum() / cnts[ii].sum()
    return float(df["v"].mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), two_sided_p_from_boot(out), k


def f(x, pct=True, d=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{100 * x:+.{d}f}%" if pct else f"{x:+.{d}f}"


# ------------------------------------------------------------------ earnings
def build_events():
    tick, sector, cik, cal, adjc, adjo, vol, spy, rf, holes, missing, extreme = pead.load_all()
    ev, n_raw, preds_used = pead.load_earnings(tick, cik)
    ev = pead.reaction_days(ev, cal)
    ev["react_date"] = cal[ev["t_idx"].values]
    ev = ev.sort_values(["ticker", "t_idx"]).reset_index(drop=True)
    # strictly causal predicted date: prior-year same-quarter 8-K reaction date + 364 days
    pred = np.full(len(ev), -1)
    prior = np.full(len(ev), -1)
    for t, g in ev.groupby("ticker"):
        idx = g.index.values
        rd = g["react_date"].values
        ti = g["t_idx"].values
        for k in range(len(g)):
            gap = (rd[k] - rd[:k]).astype("timedelta64[D]").astype(int)
            cand = np.where((gap >= 330) & (gap <= 400))[0]
            if len(cand) == 0:
                continue
            j = cand[np.argmin(np.abs(gap[cand] - 364))]
            pdt = pd.Timestamp(rd[j]) + pd.Timedelta(days=364)
            pos = cal.searchsorted(pdt)  # align to next trading day (same day if trading)
            if pos >= len(cal):
                continue
            pred[idx[k]] = pos
            prior[idx[k]] = ti[j]
    ev["pred_idx"] = pred
    ev["prior_idx"] = prior
    return tick, cal, adjc, adjo, spy, ev, n_raw


def window_returns(ev, cal, adjc, adjo, spy_o, spy_c, anchor, a, b, exit_open=False):
    """Return from open of anchor+a to close of anchor+b (or open of anchor+b)."""
    n = len(cal)
    rows = []
    for r in ev.itertuples():
        anc = getattr(r, anchor)
        if anc < 0:
            continue
        i0, i1 = anc + a, anc + b
        if i0 < 1 or i1 >= n or i1 < i0:
            continue
        t = r.ticker
        p0 = adjo.at[cal[i0], t]
        p1 = adjo.at[cal[i1], t] if exit_open else adjc.at[cal[i1], t]
        if not (np.isfinite(p0) and np.isfinite(p1)) or p0 <= 0:
            continue
        m0 = spy_o.iloc[i0]
        m1 = spy_o.iloc[i1] if exit_open else spy_c.iloc[i1]
        rows.append((t, r.t_idx, anc, i0, i1, p1 / p0 - 1, m1 / m0 - 1, r.timing))
    return pd.DataFrame(rows, columns=["ticker", "actual_idx", "anchor_idx", "i0", "i1", "ret", "mkt", "timing"])


def calendar_portfolio(tr, cal, adjc, adjo, rf, cost_side, start, end):
    """Equal-weight calendar-time portfolio, 10% single-name cap, idle cash in T-bills.
    Position held from open of i0 through close of i1. Costs charged on entry/exit weight."""
    n = len(cal)
    # daily contribution per (day, ticker): average across duplicate holdings of same ticker
    contrib = {}
    entries = {}
    exits = {}
    cc = adjc.pct_change(fill_method=None)
    oc = adjc / adjo - 1
    for r in tr.itertuples():
        for d in range(r.i0, r.i1 + 1):
            x = oc.iat[d, oc.columns.get_loc(r.ticker)] if d == r.i0 else cc.iat[d, cc.columns.get_loc(r.ticker)]
            if not np.isfinite(x):
                x = 0.0
            contrib.setdefault(d, {}).setdefault(r.ticker, []).append(x)
        entries.setdefault(r.i0, []).append(r.ticker)
        exits.setdefault(r.i1, []).append(r.ticker)
    s = cal.searchsorted(start)
    e = cal.searchsorted(end, side="right") - 1
    rets, invested, nheld, turn = [], [], [], []
    prev_w = {}
    cost_total = 0.0
    for d in range(s, e + 1):
        hold = contrib.get(d, {})
        k = len(hold)
        w = min(1.0 / k, CAP) if k > 0 else 0.0
        pr = sum(w * float(np.mean(v)) for v in hold.values())
        inv = w * k
        # turnover: names entering at open d and names exiting at close d (weight w), plus weight drift ignored
        to = 0.0
        for t in entries.get(d, []):
            to += w if t in hold else 0.0
        for t in exits.get(d, []):
            to += w if t in hold else 0.0
        c = to * cost_side
        cost_total += c
        rets.append(pr + (1 - inv) * rf.iloc[d] - c)
        invested.append(inv)
        nheld.append(k)
        turn.append(to)
    idx = cal[s:e + 1]
    return pd.Series(rets, index=idx), pd.Series(invested, index=idx), pd.Series(nheld, index=idx), cost_total


def port_stats(rp, inv, rf, spy_r, rng):
    ex = rp - rf.reindex(rp.index)
    sx = spy_r.reindex(rp.index) - rf.reindex(rp.index)
    diff = rp - spy_r.reindex(rp.index)
    n = len(rp)
    beta = float(np.polyfit(sx.values, ex.values, 1)[0])
    # hedged: portfolio minus beta*SPY (beta from full-period regression), rf on the uninvested part ignored
    hedged = rp - beta * spy_r.reindex(rp.index)
    out = {"cagr": cagr(rp), "sharpe": sharpe(rp, rf), "max_dd": maxdd(rp),
           "spy_cagr": cagr(spy_r.reindex(rp.index)), "spy_sharpe": sharpe(spy_r.reindex(rp.index), rf),
           "tbill_cagr": cagr(rf.reindex(rp.index)),
           "avg_invested": float(inv.mean()), "avg_names": None,
           "beta_vs_spy": beta,
           "diff_vs_spy_ann": float(diff.mean() * ANN),
           "diff_sharpe": float(diff.mean() / diff.std(ddof=1) * math.sqrt(ANN)),
           "hedged_sharpe": float((hedged - rf.reindex(rp.index) * (1 - beta)).mean() / hedged.std(ddof=1) * math.sqrt(ANN))}
    ds, dd = [], []
    for _ in range(N_BOOT // 2):
        ii = block_idx(n, rng, 21)
        a = ex.values[ii]
        b = sx.values[ii]
        ds.append(a.mean() / a.std(ddof=1) * math.sqrt(ANN) - b.mean() / b.std(ddof=1) * math.sqrt(ANN))
        d_ = diff.values[ii]
        dd.append(d_.mean() / d_.std(ddof=1) * math.sqrt(ANN))
    out["sharpe_minus_spy"] = out["sharpe"] - out["spy_sharpe"]
    out["sharpe_minus_spy_ci"] = [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]
    out["diff_sharpe_ci"] = [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
    out["p_sharpe_minus_spy_le0"] = two_sided_p_from_boot(ds)
    return out


EARN_SLEEVES = [
    # name, anchor, a, b, causal?, label
    ("C1_runup_pred_m10_to_m2", "pred_idx", -10, -2, True),
    ("C2_runup_pred_m10_to_m1", "pred_idx", -10, -1, True),
    ("C3_runup_pred_m5_to_m2", "pred_idx", -5, -2, True),
    ("C4_runup_pred_m5_to_m1", "pred_idx", -5, -1, True),
    ("C5_full_pred_m5_to_p2", "pred_idx", -5, 2, True),
    ("O1_oracle_m5_to_m1", "t_idx", -5, -1, False),
    ("O2_oracle_m5_to_p1", "t_idx", -5, 1, False),
]


def run_earnings(rng):
    tick, cal, adjc, adjo, spy, ev, n_raw = build_events()
    spy_df = pead.load_yahoo("SPY")
    spy_o = spy_df["adjopen"].reindex(cal)
    spy_c = spy_df["adjclose"].reindex(cal)
    spy_r = spy_c.pct_change(fill_method=None)
    rf = tbill_daily(cal)
    res = {"n_raw_filings": int(n_raw), "n_events": int(len(ev)), "n_tickers": int(ev.ticker.nunique())}

    # prediction accuracy (events with a prediction, actual reaction date in 2016-06 .. OOS end)
    pe = ev[(ev.pred_idx >= 0)].copy()
    pe["err"] = pe["t_idx"] - pe["pred_idx"]
    pe = pe[(pe.react_date >= pd.Timestamp("2016-06-01")) & (pe.react_date <= OOS_END)]
    acc = {}
    for lab, m in [("all", pe.react_date >= pd.Timestamp("2016-06-01")),
                   ("IS_2016_2020", pe.react_date < OOS_START),
                   ("OOS_2021_2026", pe.react_date >= OOS_START)]:
        s = pe[m]
        acc[lab] = {"n": int(len(s)), "median_abs_err_td": float(s.err.abs().median()),
                    "mean_err_td": float(s.err.mean()),
                    "within_0": float((s.err == 0).mean()),
                    "within_1": float((s.err.abs() <= 1).mean()),
                    "within_2": float((s.err.abs() <= 2).mean()),
                    "within_5": float((s.err.abs() <= 5).mean()),
                    "pred_late_gt2": float((s.err < -2).mean()), "pred_early_gt2": float((s.err > 2).mean())}
    n_nopred = int(((ev.pred_idx < 0) & (ev.react_date >= pd.Timestamp("2016-06-01")) & (ev.react_date <= OOS_END)).sum())
    acc["events_without_prior_year_match"] = n_nopred
    res["prediction_accuracy"] = acc

    sleeves = {}
    for name, anchor, a, b, causal in EARN_SLEEVES:
        base = ev if anchor == "t_idx" else ev[ev.pred_idx >= 0]
        tr = window_returns(base, cal, adjc, adjo, spy_o, spy_c, anchor, a, b)
        tr["entry_date"] = cal[tr.i0.values]
        tr["exit_date"] = cal[tr.i1.values]
        # keep trades whose entry is within evaluation span
        tr = tr[(tr.entry_date >= EARN_IS_START) & (tr.exit_date <= OOS_END)].copy()
        tr["excess"] = tr.ret - tr.mkt
        # contamination: does the holding window touch the actual reaction session?
        # BMO/intraday: reaction session = actual day; AMC: reaction session = actual day (next morning) -> actual day open gap.
        tr["touches_reaction"] = tr.i1 >= tr.actual_idx
        tr["month"] = tr.entry_date.dt.to_period("M").astype(str)
        s = {"causal": causal, "window": f"open {anchor.replace('_idx','')}{a:+d} -> close {anchor.replace('_idx','')}{b:+d}",
             "n_trades": int(len(tr))}
        for per, m in [("IS", tr.entry_date < OOS_START), ("OOS", tr.entry_date >= OOS_START)]:
            x = tr[m]
            mu, lo, hi, p, k = cluster_boot_mean(x.excess.values, x.month.values, rng)
            s[per] = {"n": int(len(x)), "mean_excess": mu, "ci": [lo, hi], "p_boot": p,
                      "mean_raw": float(x.ret.mean()), "mean_spy": float(x.mkt.mean()),
                      "median_excess": float(x.excess.median()),
                      "hit_rate_excess_pos": float((x.excess > 0).mean()),
                      "share_touching_actual_reaction": float(x.touches_reaction.mean()),
                      "mean_excess_net_10bps_side": mu - 0.0020}
            yr = x.groupby(x.entry_date.dt.year).excess.agg(["mean", "count"])
            s[per]["by_year"] = {int(y): [float(v["mean"]), int(v["count"])] for y, v in yr.iterrows()}
            if per == "OOS":
                clean = x[~x.touches_reaction]
                if len(clean) > 30:
                    mu2, lo2, hi2, p2, _ = cluster_boot_mean(clean.excess.values, clean.month.values, rng)
                    s[per]["clean_not_touching_reaction"] = {"n": int(len(clean)), "mean_excess": mu2, "ci": [lo2, hi2]}
        # calendar-time portfolios
        s["portfolio"] = {}
        for per, (st, en) in [("IS", (EARN_IS_START, OOS_START - pd.Timedelta(days=1))), ("OOS", (OOS_START, OOS_END))]:
            sub = tr[(tr.entry_date >= st) & (tr.entry_date <= en)]
            s["portfolio"][per] = {}
            for bps in (5, 10):
                rp, inv, nh, ct = calendar_portfolio(sub, cal, adjc, adjo, rf, bps / 1e4, st, en)
                ps = port_stats(rp, inv, rf, spy_r, rng)
                ps["avg_names"] = float(nh.mean())
                ps["share_days_in_cash_fully"] = float((nh == 0).mean())
                s["portfolio"][per][f"{bps}bps"] = ps
        sleeves[name] = s
    res["sleeves"] = sleeves
    return res


# ------------------------------------------------------------------ OpEx
def easter(y):
    a = y % 19
    b, c = divmod(y, 100)
    d, e = divmod(b, 4)
    f_ = (b + 8) // 25
    g = (b - f_ + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return pd.Timestamp(y, month, day + 1)


def opex_dates(cal):
    rows = []
    good_fridays = {easter(y) - pd.Timedelta(days=2) for y in range(2009, 2028)}
    for y in range(2010, 2027):
        for mth in range(1, 13):
            d = pd.Timestamp(y, mth, 1)
            fridays = pd.date_range(d, d + pd.offsets.MonthEnd(0), freq="W-FRI")
            tf = fridays[2]
            shifted = tf in good_fridays
            exp = tf - pd.Timedelta(days=1) if shifted else tf
            # exchange holiday on the scheduled expiration (e.g. Juneteenth Fri 2026-06-19): previous trading day
            while exp not in cal and exp > tf - pd.Timedelta(days=4):
                exp -= pd.Timedelta(days=1)
                shifted = True
            pos = cal.searchsorted(exp)
            assert pos < len(cal) and cal[pos] == exp, (exp, "expiration not a trading day")
            rows.append({"year": y, "month": mth, "third_friday": tf, "good_friday_shift": shifted, "exp_idx": pos, "exp_date": exp,
                         "quad": mth in (3, 6, 9, 12)})
    return pd.DataFrame(rows), sorted(str(g.date()) for g in good_fridays if 2010 <= g.year <= 2026)


def run_opex(rng):
    etf = {t: load_etf(t) for t in ("SPY", "QQQ", "IWM")}
    cal = etf["SPY"].index
    for t in etf:
        assert etf[t].index.equals(cal), t
    rf = tbill_daily(cal)
    ox, gf = opex_dates(cal)
    res = {"good_fridays_2010_2026": gf,
           "shifted_expirations": [str(d.date()) + f" (3rd Fri {str(tf.date())})" for d, tf in zip(ox[ox.good_friday_shift].exp_date, ox[ox.good_friday_shift].third_friday)],
           "n_expirations": int(len(ox))}
    n = len(cal)
    dow = cal.day_of_week.values

    # weekly windows keyed by the Friday of the week (or last trading day of week)
    # week id: index of the week's last trading day
    week_last = np.zeros(n, int)
    for i in range(n):
        j = i
        while j + 1 < n and dow[j + 1] > dow[j]:
            j += 1
        week_last[i] = j
    week_first = {}
    for i in range(n):
        week_first.setdefault(week_last[i], i)

    exp_set = dict(zip(ox.exp_idx, ox.quad))
    # OpEx weeks: week containing expiration
    opex_weeks = {}
    for ei, q in exp_set.items():
        opex_weeks[week_last[ei]] = (ei, q)

    sleeves = {}
    for t in etf:
        ao = etf[t]["adjopen"].values
        ac = etf[t]["adjclose"].values
        # ---- window A: OpEx-week drift, Monday open (first trading day open) -> expiration close
        rowsA, rowsA2 = [], []
        for wl, wf in week_first.items():
            if wl >= n or wf == wl and dow[wf] >= 4:
                pass
            is_op = wl in opex_weeks
            end = opex_weeks[wl][0] if is_op else wl
            if end >= n or wf > end:
                continue
            r_open = ac[end] / ao[wf] - 1
            r_prevclose = ac[end] / ac[wf - 1] - 1 if wf >= 1 else np.nan
            q = opex_weeks[wl][1] if is_op else False
            rowsA.append((cal[wf], is_op, q, r_open, wf, end))
            rowsA2.append((cal[wf], is_op, q, r_prevclose, wf, end))
        A = pd.DataFrame(rowsA, columns=["start", "opex", "quad", "ret", "i_start", "i_end"])
        A2 = pd.DataFrame(rowsA2, columns=["start", "opex", "quad", "ret", "i_start", "i_end"])
        # ---- window B: post-OpEx week: expiration close -> close of last trading day of following week
        rowsB = []
        wls = sorted(week_first)
        for wl, (ei, q) in opex_weeks.items():
            nxt = [w for w in wls if w > wl]
            if not nxt:
                continue
            nw = nxt[0]
            if nw >= n:
                continue
            rowsB.append((cal[ei], True, q, ac[nw] / ac[ei] - 1, ei, nw))
        # control: non-OpEx week-end close -> close of last trading day of following week (same weekday span)
        for wl in wls:
            if wl in opex_weeks or wl >= n:
                continue
            nxt = [w for w in wls if w > wl]
            if not nxt or nxt[0] >= n:
                continue
            rowsB.append((cal[wl], False, False, ac[nxt[0]] / ac[wl] - 1, wl, nxt[0]))
        B = pd.DataFrame(rowsB, columns=["start", "opex", "quad", "ret", "i_start", "i_end"])
        # post-OpEx Monday: expiration close -> next trading day close; control: other Friday close -> Monday close
        rowsM = []
        for i in range(n - 1):
            if dow[i] >= 3 and (i + 1 >= n or dow[i + 1] < dow[i] or True) and week_last[i] == i:
                is_op = i in opex_weeks or (week_last[i] in opex_weeks and opex_weeks[week_last[i]][0] == i)
                # expiration day is last trading day of its week (Friday, or Thursday before Good Friday)
                rowsM.append((cal[i], bool(is_op), ac[i + 1] / ac[i] - 1))
        Mo = pd.DataFrame(rowsM, columns=["start", "opex", "ret"])

        def cmp(df, mask_a, mask_b, per):
            if per == "IS":
                m = (df.start >= OPEX_IS_START) & (df.start < OOS_START)
            elif per == "OOS":
                m = (df.start >= OOS_START) & (df.start <= OOS_END)
            else:
                m = (df.start >= OPEX_IS_START) & (df.start <= OOS_END)
            a = df[m & mask_a].ret.dropna().values
            b = df[m & mask_b].ret.dropna().values
            diff = a.mean() - b.mean()
            tt = stats.ttest_ind(a, b, equal_var=False)
            bs = np.array([rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(N_BOOT // 2)])
            return {"n_treat": int(len(a)), "n_ctrl": int(len(b)), "mean_treat": float(a.mean()), "mean_ctrl": float(b.mean()),
                    "diff": float(diff), "t": float(tt.statistic), "p_t": float(tt.pvalue),
                    "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p_boot": two_sided_p_from_boot(bs),
                    "hit_treat": float((a > 0).mean()), "hit_ctrl": float((b > 0).mean())}

        defs = {
            "A_opex_week_drift_mon_open": (A, A.opex, ~A.opex),
            "A2_opex_week_drift_prev_close": (A2, A2.opex, ~A2.opex),
            "B_post_opex_week": (B, B.opex, ~B.opex),
            "M_post_opex_next_day": (Mo, Mo.opex, ~Mo.opex),
            "Q_quad_vs_regular_opex_week": (A, A.opex & A.quad, A.opex & ~A.quad),
            "QB_post_quad_vs_post_regular": (B, B.opex & B.quad, B.opex & ~B.quad),
        }
        for sname, (df, ma, mb) in defs.items():
            key = f"{t}_{sname}"
            sleeves[key] = {per: cmp(df, ma, mb, per) for per in ("IS", "OOS", "FULL")}
            if sname in ("A_opex_week_drift_mon_open", "B_post_opex_week"):
                d = df[df.opex & (df.start >= OOS_START)]
                sleeves[key]["OOS_treat_by_year"] = {int(y): [float(g.ret.mean()), int(len(g))] for y, g in d.groupby(d.start.dt.year)}
                sleeves[key]["OOS_quad_treat"] = float(d[d.quad].ret.mean())
                sleeves[key]["OOS_regular_treat"] = float(d[~d.quad].ret.mean())

        # ---- calendar-time strategies
        cc = pd.Series(ac, index=cal).pct_change(fill_method=None)
        spy_cc = etf["SPY"]["adjclose"].pct_change(fill_method=None)
        oc = pd.Series(ac / ao - 1, index=cal)
        def strat(kind, entry):
            """daily returns; positions from open on first day if entry=='open'."""
            hold = np.zeros(n, bool)  # holds close-to-close day i (from close i-1)
            hold_open = np.zeros(n, bool)  # holds open-to-close on day i (entered at open)
            trades = []
            for wl, (ei, q) in opex_weeks.items():
                wf = week_first[wl]
                if kind == "opex_week":
                    if q is None:
                        continue
                    if entry == "open":
                        hold_open[wf] = True
                        hold[wf + 1:ei + 1] = True
                        trades.append((wf, ei))
                    else:
                        hold[wf:ei + 1] = True
                        trades.append((wf - 1, ei))
                elif kind == "post_opex_short" or kind == "post_opex_long":
                    nxt = [w for w in wls if w > wl]
                    if not nxt:
                        continue
                    hold[ei + 1:nxt[0] + 1] = True
                    trades.append((ei, nxt[0]))
                elif kind == "opex_week_quad":
                    if not q:
                        continue
                    hold_open[wf] = True
                    hold[wf + 1:ei + 1] = True
                    trades.append((wf, ei))
            r = np.where(hold, cc.values, rf.values)
            r = np.where(hold_open, oc.values + 0.0, r)
            # day that is both? never: hold_open only on entry day, hold starts next day
            pos = hold | hold_open
            return pd.Series(r, index=cal), pd.Series(pos, index=cal), trades

        for kind, entry in [("opex_week", "open"), ("opex_week", "prev_close"), ("post_opex_short", "close"), ("opex_week_quad", "open")]:
            r, pos, trades = strat(kind, entry)
            if kind == "post_opex_short":
                # short ETF during post-OpEx week; cash collateral earns rf, short pays nothing else (no borrow assumed beyond)
                etf_r = cc.fillna(0)
                r = pd.Series(np.where(pos.values, rf.values - etf_r.values, rf.values), index=cal)
            for per, (st, en) in [("IS", (OPEX_IS_START, OOS_START - pd.Timedelta(days=1))), ("OOS", (OOS_START, OOS_END))]:
                for bps in (1, 2):
                    rr = r.copy()
                    for (a_, b_) in trades:
                        for dd_ in (a_, b_):
                            if 0 <= dd_ < n and st <= cal[dd_] <= en:
                                rr.iloc[dd_] -= bps / 1e4
                    rr = rr[(rr.index >= st) & (rr.index <= en)]
                    sr = spy_cc[(spy_cc.index >= st) & (spy_cc.index <= en)]  # benchmark is always SPY
                    ex = rr - rf.reindex(rr.index)
                    ds = []
                    for _ in range(N_BOOT // 4):
                        ii = block_idx(len(rr), rng, 21)
                        x = ex.values[ii]
                        y = (sr - rf.reindex(sr.index)).values[ii]
                        ds.append(x.mean() / x.std(ddof=1) * math.sqrt(ANN) - y.mean() / y.std(ddof=1) * math.sqrt(ANN))
                    key = f"{t}_{kind}_{entry}"
                    sleeves.setdefault(key, {}).setdefault("portfolio", {}).setdefault(per, {})[f"{bps}bps"] = {
                        "cagr": cagr(rr), "sharpe": sharpe(rr, rf), "max_dd": maxdd(rr),
                        "spy_like_cagr": cagr(sr) if t == "SPY" else cagr(pd.Series(etf[t]["adjclose"], index=cal).pct_change().reindex(sr.index)),
                        "bh_etf_sharpe": sharpe(pd.Series(etf[t]["adjclose"], index=cal).pct_change(fill_method=None).reindex(sr.index), rf),
                        "spy_sharpe": sharpe(sr, rf), "spy_cagr": cagr(sr),
                        "tbill_cagr": cagr(rf.reindex(rr.index)),
                        "time_in_market": float(pos.reindex(rr.index).mean()),
                        "sharpe_minus_spy": sharpe(rr, rf) - sharpe(sr, rf),
                        "sharpe_minus_spy_ci": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))],
                        "excess_over_tbill_ann": float(ex.mean() * ANN),
                    }
                    if per == "OOS" and bps == 2:
                        yr = {}
                        for y, g in rr.groupby(rr.index.year):
                            yr[int(y)] = [float((1 + g).prod() - 1), float((1 + sr.reindex(g.index)).prod() - 1)]
                        sleeves[key]["OOS_by_year_2bps"] = yr
    res["sleeves"] = sleeves
    return res


def main():
    rng = np.random.default_rng(SEED)
    earn = run_earnings(rng)
    opex = run_opex(rng)
    # BH across pre-registered causal sleeves
    fam = []
    for name, s in earn["sleeves"].items():
        if s["causal"]:
            fam.append(("earn_event_" + name, s["OOS"]["p_boot"]))
    primary_opex = ["A_opex_week_drift_mon_open", "B_post_opex_week", "Q_quad_vs_regular_opex_week", "QB_post_quad_vs_post_regular"]
    for key, s in opex["sleeves"].items():
        for p in primary_opex:
            if key.endswith("_" + p) and "portfolio" not in s:
                fam.append(("opex_" + key, s["OOS"]["p_boot"]))
    q = bh([p for _, p in fam])
    fdr = [{"test": k, "p_oos": p, "q_bh": float(qq)} for (k, p), qq in zip(fam, q)]
    out = {"earnings": earn, "opex": opex, "fdr": fdr}
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"acc": earn["prediction_accuracy"], "shifted": opex["shifted_expirations"], "fdr": fdr}, indent=1, default=str))


if __name__ == "__main__":
    main()
