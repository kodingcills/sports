#!/usr/bin/env python3
"""Falsify cross-market lead-lag, overnight/weekend catch-up and beta-neutral spread mean reversion
between 24/7 BTC and US-hours crypto-proxy equities (MSTR, COIN, MARA, RIOT, CLSK, HUT, HOOD, BITO, IBIT).

Family 1: overnight/weekend BTC move (prev close 16:00 ET -> 09:00 ET, known 30 min before the open)
  -> proxy open-to-close (09:30 -> 16:00 ET); continuation / fade, long-short and long-only,
  thresholds 0/2/4%, all days and Mondays only; plus opening-gap residual sleeves entered at the
  close (close t -> close t+1), never at the open that defines the residual.
Family 2: US-hours proxy excess move vs BTC (09:00 -> 16:00 ET) -> BTC overnight, executed at the
  17:00 ET open (1h lag) and exited at the next session's 09:00 ET close.
Family 3: multi-day beta-neutral spreads (MSTR, COIN, EW miners vs BTC; vs IBIT in the ETF era),
  causal 60-day OLS hedge ratio through t-1, z-scores of 20-day cumulative residual and of L-day
  excess returns, entry at t+1 open, mean reversion and momentum, z-cross or fixed-hold exits,
  plus the MSTR premium-blowout fade (short MSTR / long hedge when MSTR excess > 2 sigma).

Reads data/spl133/hourly_1h_wide_delta.parquet (BTC 1h), data/spl142/yahoo_<T>.json.gz (Yahoo daily
OHLCV) and data/spl125/DGS3MO.csv. Writes data/spl142/results.json.gz. No network access.
"""
import gzip, json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H1 = os.path.join(ROOT, "data/spl133/hourly_1h_wide_delta.parquet")
TB = os.path.join(ROOT, "data/spl125/DGS3MO.csv")
D142 = os.path.join(ROOT, "data/spl142")
OUTJ = os.path.join(D142, "results.json.gz")

PROXIES = "MSTR COIN MARA RIOT CLSK HUT HOOD BITO IBIT".split()
MINERS = "MARA RIOT CLSK HUT".split()
TICK = PROXIES + ["SPY"]
START = pd.Timestamp("2021-01-01")
END = pd.Timestamp("2026-12-24")
IS_END = pd.Timestamp("2023-12-31")
OOS_START = pd.Timestamp("2024-01-11")
FEE = 10e-4
FEE_STRESS = 20e-4
NBOOT = 2000
MEAN_BLOCK = 10
SEED = 142
HALF_DAYS = pd.to_datetime(["2021-11-26", "2022-11-25", "2023-07-03", "2023-11-24", "2024-07-03",
                            "2024-11-29", "2024-12-24", "2025-07-03", "2025-11-28", "2025-12-24",
                            "2026-11-27", "2026-12-24"])


def decode(v):
    v = v.astype("Float64").to_numpy(dtype=float, na_value=np.nan)
    out = np.full(len(v), np.nan)
    prev = np.nan
    for i in range(len(v)):
        if np.isnan(v[i]):
            prev = np.nan
            continue
        out[i] = v[i] if np.isnan(prev) else prev + v[i]
        prev = out[i]
    return out / 1e8


def load_yahoo(t):
    d = json.load(gzip.open(os.path.join(D142, f"yahoo_{t}.json.gz")))["chart"]["result"][0]
    q = d["indicators"]["quote"][0]
    ix = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    df = pd.DataFrame({"open": q["open"], "close": q["close"]}, index=ix)
    df["adj"] = d["indicators"]["adjclose"][0]["adjclose"]
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["close", "open"])
    f = df.adj / df.close  # split + distribution adjustment applied to the open as well
    return pd.DataFrame({"ao": df.open * f, "ac": df.adj}, index=df.index)


def build_panel():
    r = pd.read_parquet(H1)
    idx = pd.to_datetime(r.open_time.values, unit="ms").tz_localize("UTC").tz_convert("America/New_York")
    B = pd.DataFrame({"o": decode(r.BTCUSDT_o), "c": decode(r.BTCUSDT_c)}, index=idx)
    eq = {t: load_yahoo(t) for t in TICK}
    days = eq["SPY"].index
    days = days[(days >= START) & (days <= END)]
    half = days.isin(HALF_DAYS)

    def at(dates, hours, col):
        ts = pd.DatetimeIndex(dates) + pd.to_timedelta(np.asarray(hours), unit="h")
        ts = ts.tz_localize("America/New_York")
        return B[col].reindex(ts).to_numpy()

    P = pd.DataFrame(index=days)
    close_h = np.where(half, 12, 15)  # bar opening 15:00 (12:00 half day) closes at 16:00 (13:00)
    P["btc_close"] = at(days, close_h, "c")
    P["btc_0900"] = at(days, 8, "c")
    P["btc_17o"] = at(days, 17, "o")
    P["btc_09o"] = at(days, 9, "o")
    P["half"] = half
    for t in TICK:
        e = eq[t].reindex(days)
        P[t + "_o"] = e.ao.to_numpy()
        P[t + "_c"] = e.ac.to_numpy()
    tb = pd.read_csv(TB, parse_dates=["observation_date"]).set_index("observation_date").DGS3MO
    tb = pd.to_numeric(tb, errors="coerce").ffill()
    listing = {t: str(eq[t].index[0].date()) for t in TICK}
    return P, B, tb, listing


P, B, TB_S, LISTING = build_panel()
DAYS = P.index
N = len(DAYS)
CAL = np.r_[1, np.diff(DAYS.values).astype("timedelta64[D]").astype(int)].astype(float)
rf_rate = (TB_S.reindex(pd.date_range(TB_S.index[0], DAYS[-1])).ffill().reindex(DAYS).to_numpy() / 100.0)
RF = rf_rate * CAL / 365.0
RF_ON = RF * (17.5 / 24.0)
IS_MASK = np.asarray(DAYS <= IS_END)
OOS_MASK = np.asarray(DAYS >= OOS_START)


def shift(a, k=1):
    a = np.asarray(a, dtype=float)
    out = np.full_like(a, np.nan)
    if k > 0:
        out[k:] = a[:-k]
    elif k < 0:
        out[:k] = a[-k:]
    else:
        out[:] = a
    return out


def shift_cols(A):
    out = np.full_like(A, np.nan, dtype=float)
    out[1:] = A[:-1]
    return out


def nanmean_rows(A):
    cnt = np.isfinite(A).sum(1)
    s = np.nansum(A, 1)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def asset_arrays(names):
    O = np.column_stack([P[t + "_o"].to_numpy() for t in names])
    C = np.column_stack([P[t + "_c"].to_numpy() for t in names])
    with np.errstate(invalid="ignore", divide="ignore"):
        oc = C / O - 1.0
        gap = O / shift_cols(C) - 1.0
        cc = C / shift_cols(C) - 1.0
        oo = O / shift_cols(O) - 1.0
    avail = np.isfinite(O) & np.isfinite(C)
    return dict(oc=nanmean_rows(oc), gap=nanmean_rows(gap), cc=nanmean_rows(cc), oo=nanmean_rows(oo),
                avail=avail.any(1))


ASSETS = {"MSTR": ["MSTR"], "COIN": ["COIN"], "MINERS": MINERS, "ALLPROXY": PROXIES, "IBIT": ["IBIT"],
          "SPY": ["SPY"]}
A = {k: asset_arrays(v) for k, v in ASSETS.items()}

btc_close = P.btc_close.to_numpy()
btc_0900 = P.btc_0900.to_numpy()
btc_17o = P.btc_17o.to_numpy()
BTC_OVN = btc_0900 / shift(btc_close) - 1.0
BTC_DAY = btc_close / btc_0900 - 1.0
BTC_CC = btc_close / shift(btc_close) - 1.0
BTC_ON_TRADE = shift(btc_0900, -1) / btc_17o - 1.0
b09o = P.btc_09o.to_numpy()
BTC_OO = b09o / shift(b09o) - 1.0
A["BTC"] = dict(cc=BTC_CC, oo=BTC_OO, avail=np.ones(N, bool))


def rolling_beta(y, x, win=60):
    """beta[t] = OLS slope of y on x over the win days ending at t-1 (strictly causal)."""
    out = np.full(N, np.nan)
    for t in range(win + 1, N + 1):
        yy = y[t - win:t]
        xx = x[t - win:t]
        m = np.isfinite(yy) & np.isfinite(xx)
        if m.sum() < win - 5:
            continue
        yy = yy[m] - yy[m].mean()
        xx = xx[m] - xx[m].mean()
        vx = xx @ xx
        if vx > 0:
            out[t - 1] = (xx @ yy) / vx
    return out


def sharpe(d, rf):
    x = np.asarray(d) - np.asarray(rf)
    if len(x) < 5 or np.nanstd(x, ddof=1) == 0:
        return np.nan
    return float(np.nanmean(x) / np.nanstd(x, ddof=1) * np.sqrt(252))


def cagr(d):
    d = np.asarray(d)
    eq = np.prod(1.0 + d)
    if eq <= 0:
        return -1.0
    return float(eq ** (252.0 / len(d)) - 1.0)


def maxdd(d):
    eq = np.cumprod(1.0 + np.asarray(d))
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1.0).min())


def stationary_indices(n, rng, nboot=NBOOT, mean_block=MEAN_BLOCK):
    p = 1.0 / mean_block
    ii = np.empty((nboot, n), dtype=np.int64)
    ii[:, 0] = rng.integers(0, n, size=nboot)
    newblk = rng.random((nboot, n)) < p
    starts = rng.integers(0, n, size=(nboot, n))
    for t in range(1, n):
        ii[:, t] = np.where(newblk[:, t], starts[:, t], (ii[:, t - 1] + 1) % n)
    return ii


def boot(d, rf, benches, ii):
    x = np.asarray(d) - np.asarray(rf)
    X = x[ii]
    with np.errstate(invalid="ignore", divide="ignore"):
        sh = X.mean(1) / X.std(1, ddof=1) * np.sqrt(252)
    obs = sharpe(d, rf)
    lo, hi = np.nanpercentile(sh, [2.5, 97.5])
    if np.isfinite(obs) and obs > 0:
        p = (1.0 + np.sum((sh - obs) >= obs)) / (len(sh) + 1.0)
    else:
        p = 1.0
    res = dict(sh=obs, lo=float(lo), hi=float(hi), p=float(p))
    for k, b in benches.items():
        bb = np.asarray(b) - np.asarray(rf)
        Bb = bb[ii]
        with np.errstate(invalid="ignore", divide="ignore"):
            shb = Bb.mean(1) / Bb.std(1, ddof=1) * np.sqrt(252)
        diff = sh - shb
        res["d_" + k] = float(obs - sharpe(b, rf))
        res["dlo_" + k], res["dhi_" + k] = [float(v) for v in np.nanpercentile(diff, [2.5, 97.5])]
    return res


def bh_fdr(pvals):
    p = np.asarray(pvals)
    m = len(p)
    order = np.argsort(p)
    q = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out



# =====================================================================================
# Sleeves. Each sleeve is a function (fee, borrow) -> dict(ret, turn, short_eq, trades, active)
# ret[t] is the close(t-1) -> close(t) net return of the strategy.
# =====================================================================================
SLEEVES = []  # list of dict(name, family, fn, short_eq_possible, meta)


def add(name, family, fn, **meta):
    SLEEVES.append(dict(name=name, family=family, fn=fn, **meta))


def positions_from_signal(sig, thr, mode, side, valid):
    """mode: 'cont' or 'fade'; side: 'ls' or 'lo'. Returns position in {-1,0,1}."""
    pos = np.zeros(N)
    up = (sig > thr) & valid
    dn = (sig < -thr) & valid
    if thr == 0:
        up = (sig > 0) & valid
        dn = (sig < 0) & valid
    if mode == "cont":
        pos[up] = 1.0
        pos[dn] = -1.0 if side == "ls" else 0.0
    else:
        pos[up] = -1.0 if side == "ls" else 0.0
        pos[dn] = 1.0
    return pos


F1_ASSETS = ["MSTR", "COIN", "MINERS", "ALLPROXY"]
MONDAY = np.asarray(DAYS.day_of_week == 0)

# ---------------- Family 1a: BTC overnight -> proxy open-to-close ----------------
for an in F1_ASSETS:
    a = A[an]
    for days_lbl, dmask in [("all", np.ones(N, bool)), ("mon", MONDAY)]:
        for mode in ["cont", "fade"]:
            for side in ["ls", "lo"]:
                for thr in [0.0, 0.02, 0.04]:
                    valid = np.isfinite(BTC_OVN) & np.isfinite(a["oc"]) & dmask
                    pos = positions_from_signal(BTC_OVN, thr, mode, side, valid)

                    def fn(fee, borrow, pos=pos, a=a):
                        oc = np.nan_to_num(a["oc"])
                        traded = pos != 0
                        short = np.maximum(-pos, 0.0)
                        gross = pos * oc - fee * 2.0 * np.abs(pos) - short * borrow * CAL / 365.0
                        ret = np.where(traded, (1 + RF_ON) * (1 + gross) - 1, RF)
                        turn = 2.0 * np.abs(pos)
                        return dict(ret=ret, turn=turn, trades=int(traded.sum()), active=traded)
                    add(f"F1|{an}|{days_lbl}|{mode}|{side}|thr{int(thr*100)}", "F1_ovn", fn,
                        short=(side == "ls"), asset=an)

# ---------------- Family 1b: opening-gap residual -> close t to close t+1 ----------------
BETA_CC = {an: rolling_beta(A[an]["cc"], BTC_CC) for an in F1_ASSETS}
for an in F1_ASSETS:
    a = A[an]
    beta = BETA_CC[an]
    resid = a["gap"] - beta * BTC_OVN
    for days_lbl, dmask in [("all", np.ones(N, bool)), ("mon", MONDAY)]:
        for mode in ["cont", "fade"]:
            for side in ["ls", "lo"]:
                for thr in [0.0, 0.02, 0.04]:
                    valid = np.isfinite(resid) & dmask
                    sigpos = positions_from_signal(resid, thr, mode, side, valid)
                    # position decided at the open of day s, entered at close of day s, held to close s+1
                    hold = np.nan_to_num(shift(sigpos))  # hold[t] = position held over close(t-1) -> close(t)

                    def fn(fee, borrow, hold=hold, a=a):
                        cc = np.nan_to_num(a["cc"])
                        prev = shift(hold)
                        prev = np.nan_to_num(prev)
                        turn = np.abs(hold - prev)
                        short = np.maximum(-hold, 0.0)
                        gross = hold * cc - fee * turn - short * borrow * CAL / 365.0
                        ret = np.where((hold != 0) | (prev != 0), gross + (hold == 0) * RF, RF)
                        # when flat after exiting, the exit cost is charged; idle cash earns T-bills
                        ret = np.where((hold == 0) & (prev != 0), RF - fee * turn, ret)
                        return dict(ret=ret, turn=turn, trades=int(((hold != 0) & (hold != prev)).sum()),
                                    active=hold != 0)
                    add(f"F1R|{an}|{days_lbl}|{mode}|{side}|thr{int(thr*100)}", "F1_resid", fn,
                        short=(side == "ls"), asset=an)

# ---------------- Family 2: proxy US-hours excess -> BTC overnight ----------------
BETA_DAY = {an: rolling_beta(A[an]["oc"], BTC_DAY) for an in ["MSTR", "ALLPROXY"]}
for an in ["MSTR", "ALLPROXY"]:
    a = A[an]
    excess = a["oc"] - BETA_DAY[an] * BTC_DAY
    for mode in ["cont", "fade"]:
        for thr in [0.0, 0.02, 0.04]:
            valid = np.isfinite(excess)
            sigpos = positions_from_signal(excess, thr, mode, "ls", valid)
            # signal at close s, BTC entered 17:00 ET open of s, exit next session 09:00 ET close
            hold = np.nan_to_num(shift(sigpos))  # hold[t]: trade that exits on morning of day t
            pnl = shift(BTC_ON_TRADE)     # trade return realised by morning of day t

            def fn(fee, borrow, hold=hold, pnl=pnl):
                pnl = np.nan_to_num(pnl)
                traded = hold != 0
                gross = hold * pnl - fee * 2.0 * np.abs(hold)
                ret = np.where(traded, gross + RF, RF)  # idle cash earns T-bills; BTC margin earns 0
                return dict(ret=ret, turn=2.0 * np.abs(hold), trades=int(traded.sum()), active=traded)
            add(f"F2|{an}|{mode}|thr{int(thr*100)}", "F2_btc_on", fn, short=False, asset=an)


# ---------------- Family 3: beta-neutral spreads, decisions at close t -> trades at open t+1 ------
def zscore_rolling(s, win=60):
    ser = pd.Series(s)
    mu = ser.rolling(win, min_periods=win - 5).mean()
    sd = ser.rolling(win, min_periods=win - 5).std(ddof=1)
    return ((ser - mu) / sd).to_numpy()


def spread_signal(stock, hedge, kind):
    y = np.log1p(A[stock]["cc"])
    x = np.log1p(A[hedge]["cc"])
    beta = rolling_beta(y, x)
    resid = y - beta * x
    L = 20 if kind == "cum20" else int(kind[1:])
    s = pd.Series(resid).rolling(L, min_periods=L).sum().to_numpy()
    return zscore_rolling(s, 60), beta


def basket_prices(names):
    O = np.column_stack([P[t + "_o"].to_numpy() for t in names])
    C = np.column_stack([P[t + "_c"].to_numpy() for t in names])
    return O, C


def seg_ret(Pnow, Pprev):
    with np.errstate(invalid="ignore", divide="ignore"):
        rr = Pnow / Pprev - 1.0
    rr = np.where(np.isfinite(rr), rr, np.nan)
    if rr.ndim == 1:
        return rr
    return nanmean_rows(rr)


def leg_segments(key):
    if key == "BTC":
        O = b09o
        C = btc_close
    else:
        O, C = basket_prices(ASSETS[key])
    on = seg_ret(O, shift(C) if O.ndim == 1 else shift_cols(C))   # close(t-1) -> open(t)
    intr = seg_ret(C, O)                                          # open(t) -> close(t)
    return np.nan_to_num(on), np.nan_to_num(intr)


def simulate_spread(stock, hedge, z, beta, thr, style, exit_rule, fee, borrow, blowout=False):
    s_on, s_in = leg_segments(stock)
    h_on, h_in = leg_segments(hedge)
    avail = A[stock]["avail"] & (A[hedge]["avail"] if hedge != "BTC" else np.ones(N, bool))
    ws = wh = 0.0
    state = 0          # +1 long stock/short hedge, -1 short stock/long hedge
    ssign = 0          # sign of z at entry
    entry = -1
    ret = RF.copy()
    turn = np.zeros(N)
    active = np.zeros(N, bool)
    trades = 0
    hedge_is_equity = hedge != "BTC"
    for t in range(1, N):
        # weights carried into day t (after drift over previous open->open)
        ws0, wh0 = ws, wh
        # ---- decision from close t-1, executed at open t
        zt = z[t - 1]
        bt = beta[t - 1]
        new_state = state
        if state != 0:
            held = t - entry
            if exit_rule == "zcross":
                if np.isfinite(zt) and ((ssign > 0 and zt <= 0) or (ssign < 0 and zt >= 0)):
                    new_state = 0
                elif held >= 60:
                    new_state = 0
            elif held >= exit_rule:
                new_state = 0
        if new_state == 0 and np.isfinite(zt) and np.isfinite(bt) and avail[t]:
            if blowout:
                if zt > thr:
                    new_state = -1
                    ssign = 1
            else:
                sg = 1 if zt > thr else (-1 if zt < -thr else 0)
                if sg != 0:
                    new_state = -sg if style == "mr" else sg
                    ssign = sg
        tu = 0.0
        if new_state != state:
            if new_state == 0:
                tw_s, tw_h = 0.0, 0.0
            else:
                b = bt
                tw_s = new_state / (1.0 + abs(b))
                tw_h = -b * tw_s
                if state == 0:
                    trades += 1
                entry = t
            tu = abs(tw_s - ws0) + abs(tw_h - wh0)
            ws, wh = tw_s, tw_h
            state = new_state
        else:
            ws, wh = ws0, wh0
        # ---- overnight segment close(t-1)->open(t) with old weights
        g_old = abs(ws0) + abs(wh0)
        r_on = ws0 * s_on[t] + wh0 * h_on[t] + max(0.0, 1.0 - g_old) * RF_ON[t]
        short_old = max(-ws0, 0.0) + (max(-wh0, 0.0) if hedge_is_equity else 0.0)
        # ---- intraday segment open(t)->close(t) with new weights
        g_new = abs(ws) + abs(wh)
        r_in = ws * s_in[t] + wh * h_in[t] + max(0.0, 1.0 - g_new) * (RF[t] - RF_ON[t]) - fee * tu
        short_new = max(-ws, 0.0) + (max(-wh, 0.0) if hedge_is_equity else 0.0)
        on_days = max(CAL[t] - 6.5 / 24.0, 0.0)
        r_in -= borrow * (short_old * on_days + short_new * 6.5 / 24.0) / 365.0
        ret[t] = (1 + r_on) * (1 + r_in) - 1
        turn[t] = tu
        active[t] = (g_new > 0) or (g_old > 0)
        # ---- drift new weights from open t to open t+1
        if g_new > 0 and t + 1 < N:
            fs = (1 + s_in[t]) * (1 + s_on[t + 1])
            fh = (1 + h_in[t]) * (1 + h_on[t + 1])
            gp = ws * (fs - 1) + wh * (fh - 1)
            ws = ws * fs / (1 + gp)
            wh = wh * fh / (1 + gp)
    return dict(ret=ret, turn=turn, trades=trades, active=active)


F3_SIGS = ["cum20", "L1", "L3", "L5", "L10", "L20"]
for stock in ["MSTR", "COIN", "MINERS"]:
    for hedge in ["BTC", "IBIT"]:
        for kind in F3_SIGS:
            z, beta = spread_signal(stock, hedge, kind)
            for thr in [1.5, 2.0]:
                for style in ["mr", "mom"]:
                    for ex in ["zcross", 3, 5, 10, 20]:
                        def fn(fee, borrow, stock=stock, hedge=hedge, z=z, beta=beta, thr=thr, style=style, ex=ex):
                            return simulate_spread(stock, hedge, z, beta, thr, style, ex, fee, borrow)
                        exl = ex if isinstance(ex, str) else f"h{ex}"
                        add(f"F3|{stock}|{hedge}|{kind}|{style}|z{thr}|{exl}", "F3_spread", fn,
                            short=True, asset=stock, hedge=hedge, oos_only=(hedge == "IBIT"))

# MSTR premium-blowout fade: short MSTR / long hedge when MSTR excess > 2 sigma
for hedge in ["BTC", "IBIT"]:
    for kind in F3_SIGS:
        z, beta = spread_signal("MSTR", hedge, kind)
        for ex in ["zcross", 3, 5, 10, 20]:
            def fn(fee, borrow, hedge=hedge, z=z, beta=beta, ex=ex):
                return simulate_spread("MSTR", hedge, z, beta, 2.0, "mr", ex, fee, borrow, blowout=True)
            exl = ex if isinstance(ex, str) else f"h{ex}"
            add(f"F3B|MSTR|{hedge}|{kind}|blowout|z2.0|{exl}", "F3_blowout", fn, short=True, asset="MSTR",
                hedge=hedge, oos_only=(hedge == "IBIT"))



# =====================================================================================
# Evaluation
# =====================================================================================
def breakeven_bps(fn, borrow=0.0):
    m0 = fn(0.0, borrow)["ret"][OOS_MASK].mean()
    m1 = fn(10e-4, borrow)["ret"][OOS_MASK].mean()
    slope = (m1 - m0) / 10e-4
    if slope >= -1e-15:
        return np.nan
    return float(m0 / -slope * 1e4)


def bench_series():
    btc = np.nan_to_num(BTC_CC)
    spy = np.nan_to_num(A["SPY"]["cc"])
    return btc, spy


def alignment_checks():
    out = {}
    for t in ["MSTR", "COIN", "IBIT", "BITO", "MARA", "SPY"]:
        gap = P[t + "_o"].to_numpy() / shift(P[t + "_c"].to_numpy()) - 1.0
        m = np.isfinite(gap) & np.isfinite(BTC_OVN)
        mo = m & OOS_MASK
        out[t] = dict(corr_full=float(np.corrcoef(gap[m], BTC_OVN[m])[0, 1]), n_full=int(m.sum()),
                      corr_oos=float(np.corrcoef(gap[mo], BTC_OVN[mo])[0, 1]), n_oos=int(mo.sum()))
    gap = P["MSTR_o"].to_numpy() / shift(P["MSTR_c"].to_numpy()) - 1.0
    prev = shift(BTC_OVN)
    m = np.isfinite(gap) & np.isfinite(prev)
    out["MSTR_vs_prev_day_btc_ovn"] = float(np.corrcoef(gap[m], prev[m])[0, 1])
    rng = np.random.default_rng(SEED)
    cand = np.where(np.isfinite(gap) & np.isfinite(BTC_OVN))[0][1:]
    rows = []
    for i in sorted(rng.choice(cand, 10, replace=False)):
        r = dict(date=str(DAYS[i].date()), dow=DAYS[i].day_name()[:3], btc_ovn=float(BTC_OVN[i]))
        for t in ["MSTR", "COIN", "IBIT"]:
            gp = P[t + "_o"].iloc[i] / P[t + "_c"].iloc[i - 1] - 1.0
            r[t + "_gap"] = None if not np.isfinite(gp) else float(gp)
        rows.append(r)
    out["sample_days"] = rows
    return out


def evaluate():
    rng = np.random.default_rng(SEED)
    btc, spy = bench_series()
    ii = stationary_indices(int(OOS_MASK.sum()), rng)
    benches = dict(btc=btc[OOS_MASK], spy=spy[OOS_MASK])
    rows = []
    for k, s in enumerate(SLEEVES):
        fn = s["fn"]
        o = fn(FEE, 0.0)
        ret = o["ret"]
        ro, rfo = ret[OOS_MASK], RF[OOS_MASK]
        b = boot(ro, rfo, benches, ii)
        o20 = fn(FEE_STRESS, 0.0)["ret"]
        row = dict(name=s["name"], family=s["family"], short=bool(s.get("short", False)),
                   oos_only=bool(s.get("oos_only", False)),
                   is_sharpe=(sharpe(ret[IS_MASK], RF[IS_MASK]) if o["active"][IS_MASK].any() else np.nan),
                   is_cagr=(cagr(ret[IS_MASK]) if o["active"][IS_MASK].any() else np.nan),
                   oos_sharpe=b["sh"], lo=b["lo"], hi=b["hi"], p=b["p"],
                   oos_cagr=cagr(ro), oos_maxdd=maxdd(ro),
                   d_btc=b["d_btc"], dlo_btc=b["dlo_btc"], dhi_btc=b["dhi_btc"],
                   d_spy=b["d_spy"], dlo_spy=b["dlo_spy"], dhi_spy=b["dhi_spy"],
                   sharpe20=sharpe(o20[OOS_MASK], rfo), cagr20=cagr(o20[OOS_MASK]),
                   trades=o["trades"], active_oos=float(o["active"][OOS_MASK].mean()),
                   turn_yr=float(o["turn"][OOS_MASK].sum() / (OOS_MASK.sum() / 252.0)),
                   breakeven_bps=breakeven_bps(fn))
        for y in [2024, 2025, 2026]:
            ym = OOS_MASK & np.asarray(DAYS.year == y)
            row[f"sharpe_{y}"] = sharpe(ret[ym], RF[ym])
            row[f"ret_{y}"] = float(np.prod(1 + ret[ym]) - 1)
        if row["short"]:
            for bw in [0.05, 0.10]:
                rb = fn(FEE, bw)["ret"]
                bb = boot(rb[OOS_MASK], rfo, benches, ii)
                row[f"sharpe_b{int(bw*100)}"] = bb["sh"]
                row[f"lo_b{int(bw*100)}"] = bb["lo"]
                row[f"hi_b{int(bw*100)}"] = bb["hi"]
                row[f"p_b{int(bw*100)}"] = bb["p"]
        rows.append(row)
        if k % 100 == 0:
            print("scored", k, flush=True)
    q = bh_fdr([r["p"] for r in rows])
    for r, qq in zip(rows, q):
        r["q"] = float(qq)
    return rows, btc, spy


def fnum(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def main():
    rows, btc, spy = evaluate()
    align = alignment_checks()
    bench = {}
    for nm, b in [("BTC", btc), ("SPY", spy), ("MSTR", np.nan_to_num(A["MSTR"]["cc"])),
                  ("IBIT", np.nan_to_num(A["IBIT"]["cc"]))]:
        bench[nm] = {}
        for lbl, m in [("IS", IS_MASK), ("OOS", OOS_MASK)]:
            if nm == "IBIT" and lbl == "IS":
                bench[nm][lbl] = None
                continue
            mm = m
            bench[nm][lbl] = dict(cagr=cagr(b[mm]), sharpe=sharpe(b[mm], RF[mm]), maxdd=maxdd(b[mm]))
        for y in [2024, 2025, 2026]:
            ym = OOS_MASK & np.asarray(DAYS.year == y)
            bench[nm][str(y)] = float(np.prod(1 + b[ym]) - 1)
    bench["TBILL"] = dict(IS=float(np.prod(1 + RF[IS_MASK]) ** (252 / IS_MASK.sum()) - 1),
                          OOS=float(np.prod(1 + RF[OOS_MASK]) ** (252 / OOS_MASK.sum()) - 1))
    passes = [r for r in rows if r["lo"] > 0 and r["q"] < 0.05 and
              (not r["short"] or r.get("lo_b5", -1) > 0)]
    ci_pos = [r for r in rows if r["lo"] > 0]
    res = dict(n_sleeves=len(rows), n_pass=len(passes), n_ci_pos=len(ci_pos),
               min_q=float(min(r["q"] for r in rows)), align=align, bench=bench, listing=LISTING,
               rows=rows, n_days=dict(total=N, IS=int(IS_MASK.sum()), OOS=int(OOS_MASK.sum())))
    with gzip.open(OUTJ, "wt") as f:
        json.dump(res, f, indent=1, default=float)
    print("sleeves", len(rows), "pass", len(passes), "ci>0", len(ci_pos), "min q", res["min_q"])
    print(json.dumps(bench, indent=1, default=float))
    print(json.dumps(align, indent=1, default=float))
    for fam in ["F1_ovn", "F1_resid", "F2_btc_on", "F3_spread", "F3_blowout"]:
        rr = sorted([r for r in rows if r["family"] == fam], key=lambda r: -r["oos_sharpe"])
        print("==", fam, len(rr), "best by OOS Sharpe")
        for r in rr[:8]:
            print(f"{r['name']:48s} IS {fnum(r['is_sharpe'])} OOS {fnum(r['oos_sharpe'])} [{fnum(r['lo'])},{fnum(r['hi'])}] "
                  f"q {fnum(r['q'],3)} cagr {fnum(r['oos_cagr'],3)} dBTC {fnum(r['d_btc'])} [{fnum(r['dlo_btc'])},{fnum(r['dhi_btc'])}] "
                  f"dSPY {fnum(r['d_spy'])} be {fnum(r['breakeven_bps'],1)} act {fnum(r['active_oos'])} "
                  f"b5 {fnum(r.get('sharpe_b5'))} s20 {fnum(r['sharpe20'])} yrs {fnum(r['sharpe_2024'])}/{fnum(r['sharpe_2025'])}/{fnum(r['sharpe_2026'])}")


if __name__ == "__main__":
    main()

