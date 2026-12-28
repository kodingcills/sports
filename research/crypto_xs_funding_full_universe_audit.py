#!/usr/bin/env python3
"""Full-universe audit of cross-sectional crypto perp funding carry (SPL-116 follow-up to 874f380).

Universe: every Binance USDT-M perpetual in the data.binance.vision archive (daily klines listing, 947 USDT
symbols incl. every delisted / rebranded / crashed contract), daily + 1h klines through 2026-12-26 and settled
funding through 2026-11-30 (the archive has no December 2026 funding; the Binance API is geo-restricted here).
Compact parquet lives in data/spl116/ (built by data/spl116/download.py, raw zips never stored).

Covers: reproduction of 874f380 on its 86 coins, full-universe baselines (Top-30, >=$50M/day, all-active weekly),
delisting-exit verification, flat costs 4/10/16 bps and ADV-scaled square-root impact at $50k/$250k/$1M,
+1h/+4h/+8h lags, drawdown and top-10-day anatomy, 2x/3x leverage stress, inverse-vol legs (5% cap),
BTC-beta-neutral (trailing 60d) variant, funding vs price attribution by year, block-bootstrap CIs, placebo.

Rerun: OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_xs_funding_full_universe_audit.py
"""
import os, sys, json, glob
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import crypto_momentum_trend_falsification as base  # noqa: E402
import crypto_xs_funding_carry_audit as old  # noqa: E402

D116 = os.path.join(ROOT, "data", "spl116")
START, END = "2020-01-01", "2026-12-27"
IS = ("2021-01-01", "2022-12-31")
OOS = ("2023-01-01", "2026-11-30")
FWD = ("2023-01-01", "2026-12-25")
DEC = ("2026-12-01", "2026-12-25")
MIN_HIST, MIN_COINS, ANN = 60, 10, 365.0
LAGS = [0, 1, 4, 8]
FLAT = [4, 10, 16]
CAPS = [50e3, 250e3, 1e6]
Y_IMPACT = 1.0
NPLACEBO = 200
WEIGHT_CAP = 0.05


def load_parts(kind):
    fs = sorted(glob.glob(os.path.join(D116, "parts", f"*.{kind}.parquet")))
    if not fs:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def build_compact():
    """Combine per-symbol parts into three compact parquet files (idempotent)."""
    out = {}
    for kind, fn in (("daily", "daily.parquet"), ("hourly", "hourly_snap.parquet"), ("funding", "funding.parquet"), ("last", "last_trade.parquet")):
        p = os.path.join(D116, fn)
        if not os.path.exists(p):
            df = load_parts(kind)
            if len(df):
                df.to_parquet(p, index=False, compression="zstd")
        out[kind] = p
    return out


# Contract redenominations / stock splits found by scanning every >2.2x or <0.45x move between stored hourly
# snapshots and checking the underlying 1h bars: the price steps between two consecutive traded hours with no
# trading in between, and stays at the new scale. Holders are made whole by the contract multiplier, so the raw
# price ratio is not a return. Prices BEFORE the step are multiplied by (new / old).
CORP_ACTIONS = [
    ("KORUUSDT", "2026-07-15 09:00", 22.68 / 481.11),
    ("CRWDUSDT", "2026-07-02 13:00", 192.95 / 773.10),
    ("SNDKUSDT", "2026-11-20 02:00", 91.74 / 736.99),
    ("SNXXUSDT", "2026-12-08 02:00", 17.17 / 2.063),
    ("CYPHUSDT", "2026-12-11 02:00", 11.732 / 1.173),
]
RELIST_GAP_DAYS = 14  # a symbol silent for >= 14 days and then trading again is treated as a new listing episode


def adjust_corp_actions(D, H):
    D = D.copy(); H = H.copy()
    for s, t, ratio in CORP_ACTIONS:
        t = pd.Timestamp(t)
        md = (D.symbol == s)
        dd = pd.to_datetime(D.open_time, unit="ms")
        # daily open is at 00:00 of the day; daily close is at the end of the day
        D.loc[md & (dd < t), "open"] *= ratio
        D.loc[md & (dd + pd.Timedelta(days=1) <= t), "close"] *= ratio
        mh = (H.symbol == s) & (pd.to_datetime(H.open_time, unit="ms") < t)
        H.loc[mh, "open"] *= ratio
        H.loc[mh, "close"] *= ratio
    return D, H


class Universe:
    def __init__(self, syms, daily, hourly, funding, last):
        self.syms = list(syms)
        dates = pd.date_range(START, END, freq="D")
        self.dates = dates
        idx1 = pd.date_range(START, pd.Timestamp(END) + pd.Timedelta(days=1), freq="D")
        self.idx1 = idx1
        D = daily[daily.symbol.isin(syms)].copy()
        D["d"] = pd.to_datetime(D.open_time, unit="ms").dt.normalize()
        D = D[D.volume > 0]
        H0 = hourly[hourly.symbol.isin(syms)].copy()
        D, H0 = adjust_corp_actions(D, H0)
        piv = lambda c, src, ix: src.pivot_table(index="d", columns="symbol", values=c, aggfunc="last").reindex(index=ix, columns=self.syms)
        P = {k: piv(c, D, dates) for k, c in zip(("O", "C", "V", "QV"), ("open", "close", "volume", "qv"))}
        self.P = P
        H = H0
        H["t"] = pd.to_datetime(H.open_time, unit="ms")
        H = H[H.volume > 0]
        H["d"] = H.t.dt.normalize()
        H["h"] = H.t.dt.hour
        self.marks = {}
        for hr in (0, 1, 4, 8):
            x = H[H.h == hr]
            self.marks[hr] = x.pivot_table(index="d", columns="symbol", values="open", aggfunc="last").reindex(index=idx1, columns=self.syms)
        F = funding[funding.symbol.isin(syms)].copy()
        F["eff"] = pd.to_datetime(F.calc_time, unit="ms") - pd.Timedelta(milliseconds=1)
        self.fe = {s: g.set_index("eff").rate.sort_index() for s, g in F.groupby("symbol")}
        for s in self.syms:
            if s not in self.fe:
                self.fe[s] = pd.Series(dtype=float)
        lab = F.eff.dt.normalize()
        Fd = F.assign(d=lab).pivot_table(index="d", columns="symbol", values="rate", aggfunc="sum").reindex(index=dates, columns=self.syms)
        P["F"] = Fd
        tb = pd.read_csv(os.path.join(ROOT, "data", "spl101", "DGS3MO.csv"), parse_dates=["observation_date"]).set_index("observation_date").DGS3MO
        tb = pd.to_numeric(tb, errors="coerce").reindex(pd.date_range("2019-12-01", "2026-12-31")).ffill()
        self.rf = ((1 + tb / 100.0) ** (1 / ANN) - 1).reindex(dates).ffill().bfill()
        self.traded = (P["V"].notna() & (P["V"] > 0))
        # listing episodes: split a symbol where it was silent >= RELIST_GAP_DAYS and then resumed (relist / ticker reuse)
        self.relists = []
        ep_start = {}
        self.gap_dead = pd.DataFrame(False, index=dates, columns=self.syms)
        for s_ in self.syms:
            td = self.traded.index[self.traded[s_].values]
            for a_, b_ in zip(td[:-1], td[1:]):
                gap = (b_ - a_).days - 1
                if gap >= RELIST_GAP_DAYS:
                    self.relists.append((s_, str(a_.date()), str(b_.date()), int(gap)))
                    self.gap_dead.loc[(self.gap_dead.index > a_) & (self.gap_dead.index < b_), s_] = True
                    ep_start.setdefault(s_, []).append(b_)
        first = self.traded.apply(lambda s: s.idxmax() if s.any() else pd.NaT)
        age = pd.DataFrame({s: (dates - first[s]).days for s in self.syms}, index=dates)
        for s_, starts_ in ep_start.items():
            for b_ in starts_:
                m_ = age.index >= b_
                age.loc[m_, s_] = (age.index[m_] - b_).days
        self.first_day = first
        self.active = (self.traded & (age >= MIN_HIST)).values
        self.last_day = {s: (self.traded.index[self.traded[s].values][-1] if self.traded[s].any() else pd.NaT) for s in self.syms}
        self.last_trade_end = {s: self.last_day[s] + pd.Timedelta(days=1) for s in self.syms}
        L = last[last.symbol.isin(syms)].set_index("symbol")
        self.last_hour = {s: pd.to_datetime(L.open_time.get(s), unit="ms") if s in L.index else pd.NaT for s in self.syms}
        self.last_hour_close = {s: float(L.close.get(s)) if s in L.index else np.nan for s in self.syms}
        self.btc = self.syms.index("BTCUSDT")
        # returns across a relist gap are not returns: blank the relist-day close for beta / vol estimation
        Pc = dict(P)
        Cc = P["C"].copy()
        for s_, a_, b_, g_ in self.relists:
            Cc.loc[pd.Timestamp(b_), s_] = np.nan
        Pc["C"] = Cc
        self.Pc = Pc
        _, self.beta30 = base.btc_residual(Pc, self.syms, 30)
        _, self.beta60 = base.btc_residual(Pc, self.syms, 60)
        self.btc_ret = base.period_returns(P, "close")[0][:, self.btc]
        self.liq30 = P["QV"].rolling(30, min_periods=20).median()
        r = Cc.ffill().pct_change(fill_method=None)
        for s_, a_, b_, g_ in self.relists:
            nxt = Cc.index[Cc.index > pd.Timestamp(b_)]
            r.loc[pd.Timestamp(b_), s_] = np.nan
            if len(nxt):
                r.loc[nxt[0], s_] = np.nan
        self.vol30 = r.rolling(30, min_periods=20).std()
        self.fsum7 = P["F"].rolling(7, min_periods=6).sum().values
        self.periods = {h: self._period(h) for h in LAGS}
        chk = (self.marks[0].reindex(dates) - P["O"]).abs() / P["O"]
        self.open_mismatch = float(np.nanmax(chk.values))

    # ---- liquidity masks (causal, trailing 30d median quote volume through close t)
    def liq_mask(self, kind):
        act = self.active
        if kind == "all":
            return act
        Lq = self.liq30.values
        out = np.zeros_like(act)
        for t in range(act.shape[0]):
            ok = act[t] & np.isfinite(Lq[t])
            if kind == "50m":
                out[t] = ok & (Lq[t] >= 50e6)
            else:
                k = 30
                idx = np.where(ok)[0]
                if len(idx) <= k:
                    out[t, idx] = True
                else:
                    top = idx[np.argsort(-Lq[t, idx], kind="mergesort")[:k]]
                    out[t, top] = True
        return out

    def _period(self, h):
        hr = h
        lag = 1
        M = self.marks[hr]
        dates = self.dates
        sp = M.reindex(dates).ffill()
        ep = M.reindex(dates + pd.Timedelta(days=1))
        ep.index = dates
        ep = ep.ffill()
        ret = (ep / sp - 1).replace([np.inf, -np.inf], np.nan).fillna(0.0).values
        starts = pd.Series(dates + pd.Timedelta(hours=hr), index=dates)
        ends = starts + pd.Timedelta(days=1)
        fund = old.funding_between(self.fe, self.syms, starts, ends, self.last_trade_end)
        alive = self.traded[::-1].cummax()[::-1].values
        alive = alive & ~self.gap_dead.values
        return dict(ret=ret, fund=fund, alive=alive, lag=lag, sp=sp.values, ep=ep.values)

    # ---- weights
    def leg_weights(self, members, t, weighting):
        n = len(members)
        if weighting == "ew":
            return np.full(n, 0.5 / n)
        v = self.vol30.values[t, members]
        v = np.where(np.isfinite(v) & (v > 0), v, np.nan)
        if np.isnan(v).all():
            v = np.ones(n)
        v = np.where(np.isnan(v), np.nanmedian(v), v)
        iv = 1.0 / v
        w = 0.5 * iv / iv.sum()
        # cap at WEIGHT_CAP, redistribute excess pro rata to uncapped names; if impossible, leave residual in cash
        for _ in range(50):
            over = w > WEIGHT_CAP + 1e-12
            if not over.any():
                break
            excess = (w[over] - WEIGHT_CAP).sum()
            w[over] = WEIGHT_CAP
            under = ~over
            if not under.any() or w[under].sum() <= 0:
                break
            w[under] += excess * w[under] / w[under].sum()
        return np.minimum(w, WEIGHT_CAP)

    def targets(self, liq, rebal, weighting="ew", hedge="b30", seed=None):
        dates = self.dates
        mask = self.liq_mask(liq)
        fs = self.fsum7
        T, N = mask.shape
        W = np.zeros((T, N))
        cur = np.zeros(N)
        rng = np.random.default_rng(seed) if seed is not None else None
        beta = self.beta30 if hedge == "b30" else self.beta60
        for t in range(T):
            if rebal == "daily" or dates[t].dayofweek == 6:
                idx = np.where(mask[t] & np.isfinite(fs[t]))[0]
                n = len(idx)
                if n >= MIN_COINS:
                    q = max(1, n // 5)
                    sc = fs[t, idx] if rng is None else rng.random(n)
                    order = idx[np.argsort(sc, kind="mergesort")]
                    w = np.zeros(N)
                    lo, hi = order[:q], order[-q:]
                    w[lo] = self.leg_weights(lo, t, weighting)
                    w[hi] = -self.leg_weights(hi, t, weighting)
                    if hedge != "none":
                        bt = np.where(np.isfinite(beta[t]), beta[t], 1.0)
                        w[self.btc] -= float(np.sum(w * bt))
                    cur = w
            W[t] = cur
        return W

    def flags(self, rebal):
        if rebal == "daily":
            return np.ones(len(self.dates), bool)
        return np.array([d.dayofweek == 6 for d in self.dates])


def run_book(W_sig, lag, ret, fund, alive, flags):
    """Same accounting as 874f380, plus per-coin trade sizes and a record of forced delisting exits."""
    T, N = W_sig.shape
    held = np.zeros(N)
    gross = np.zeros(T); fpnl = np.zeros(T); turn = np.zeros(T); gexp = np.zeros(T)
    pc = np.zeros((T, N)); fc = np.zeros((T, N)); hw = np.zeros((T, N)); tr = np.zeros((T, N))
    exits = []
    for p in range(T):
        t = p - lag
        if t >= 0 and flags[t]:
            trade_to = W_sig[t]
            tr[p] += np.abs(trade_to - held)
            held = trade_to.copy()
        dead = ~alive[p] & (held != 0)
        if dead.any():
            for j in np.where(dead)[0]:
                exits.append((p, int(j), float(held[j])))
            tr[p, dead] += np.abs(held[dead])
            held[dead] = 0.0
        hw[p] = held
        gexp[p] = np.abs(held).sum()
        pc[p] = held * ret[p]
        fc[p] = -(held * fund[p])
        pr = float(pc[p].sum()); fp = float(fc[p].sum())
        gross[p] = pr; fpnl[p] = fp
        den = 1.0 + pr + fp
        if den > 0:
            held = held * (1.0 + ret[p]) / den
    turn = tr.sum(axis=1)
    return dict(gross=gross, funding=fpnl, turnover=turn, gexp=gexp, pc=pc, fc=fc, hw=hw, tr=tr, exits=exits)


def net_flat(bk, rt):
    return bk["gross"] + bk["funding"] - bk["turnover"] * rt / 2 / 1e4


def net_impact(U, bk, lag_h, capital, fee_rt=10.0, Y=Y_IMPACT):
    """Flat fee (fee_rt round trip) plus square-root impact per trade:
    one-way impact fraction = Y * sigma_30d * sqrt(trade_notional / ADV_30d), ADV = trailing 30d median quote volume.
    sigma and ADV are taken from the signal day (causal). Missing ADV -> treated as the 5th percentile ADV that day."""
    pr = U.periods[lag_h]
    lag = pr["lag"]
    tr = bk["tr"]
    T, N = tr.shape
    sig = U.vol30.values
    adv = U.liq30.values
    cost = np.zeros(T)
    imp_only = np.zeros(T)
    for p in range(T):
        t = p - lag
        if t < 0:
            t = 0
        traded = tr[p] > 0
        if not traded.any():
            continue
        a = adv[t].copy()
        s = sig[t].copy()
        fin = a[np.isfinite(a) & (a > 0)]
        floor = np.percentile(fin, 5) if len(fin) else 1e6
        a = np.where(np.isfinite(a) & (a > 0), a, floor)
        smed = np.nanmedian(s) if np.isfinite(s).any() else 0.05
        s = np.where(np.isfinite(s) & (s > 0), s, smed)
        notional = tr[p] * capital
        imp = Y * s * np.sqrt(notional / a)
        imp_only[p] = float((tr[p] * imp)[traded].sum())
        cost[p] = imp_only[p] + tr[p].sum() * fee_rt / 2 / 1e4
    return bk["gross"] + bk["funding"] - cost, imp_only


def sl(dates, a, b):
    return (dates >= a) & (dates <= b)


def sharpe(net, rf):
    ex = net - rf
    return float(ex.mean() / ex.std() * np.sqrt(ANN)) if ex.std() > 0 else np.nan


def cagr(net):
    eq = np.prod(1 + net)
    return float(eq ** (ANN / len(net)) - 1) if eq > 0 else -1.0


def maxdd(net):
    eq = np.cumprod(1 + net)
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def boot_ci(net, rf, nboot=2000, block=10, seed=116):
    rng = np.random.default_rng(seed)
    n = len(net)
    k = int(np.ceil(n / block))
    sh = np.empty(nboot)
    for i in range(nboot):
        st = rng.integers(0, n - block + 1, size=k)
        ix = (st[:, None] + np.arange(block)[None, :]).ravel()[:n]
        ex = net[ix] - rf[ix]
        sh[i] = ex.mean() / ex.std() * np.sqrt(ANN)
    return [round(float(np.percentile(sh, 2.5)), 3), round(float(np.percentile(sh, 97.5)), 3)]


def summarize(U, net, window=OOS, boot=True):
    dates = U.dates
    rf = U.rf.values
    m = sl(dates, *window)
    x = net[m]
    btc = U.btc_ret[m]
    ex = x - rf[m]
    bex = btc - rf[m]
    beta = float(np.cov(ex, bex)[0, 1] / np.var(bex)) if np.var(bex) > 0 else np.nan
    out = dict(cagr=cagr(x), sharpe=sharpe(x, rf[m]), maxdd=maxdd(x), beta_btc=beta, n=int(m.sum()))
    if boot:
        out["sharpe_ci"] = boot_ci(x, rf[m])
    lg = np.log1p(x)
    o = np.argsort(-lg)
    out["top10_share"] = float(lg[o[:10]].sum() / lg.sum()) if lg.sum() != 0 else None
    keep = np.ones(len(lg), bool); keep[o[:10]] = False
    out["ex_top10_cagr"] = float(np.exp(lg[keep].sum() * ANN / len(lg)) - 1)
    out["yearly"] = {}
    dd = dates[m]
    for y in sorted(set(dd.year)):
        my = dd.year == y
        out["yearly"][int(y)] = round(float(np.prod(1 + x[my]) - 1), 4)
    return out


def book_of(U, liq, rebal, lag_h, weighting="ew", hedge="b30", seed=None, W=None):
    if W is None:
        W = U.targets(liq, rebal, weighting, hedge, seed)
    pr = U.periods[lag_h]
    return run_book(W, pr["lag"], pr["ret"], pr["fund"], pr["alive"], U.flags(rebal)), W


def attribution_year(U, bk, window=OOS):
    dates = U.dates
    out = {}
    for y in (2021, 2022, 2023, 2024, 2025, 2026):
        my = (dates.year == y) & sl(dates, "2021-01-01", window[1])
        if my.sum() == 0:
            continue
        hw = bk["hw"][my]; pc = bk["pc"][my]; fc = bk["fc"][my]
        yrs = my.sum() / ANN
        out[y] = dict(funding=round(float(fc.sum() / yrs), 4), price=round(float(pc.sum() / yrs), 4),
                      cost10=round(float(bk["turnover"][my].sum() * 10 / 2 / 1e4 / yrs), 4),
                      price_long=round(float(np.where(hw > 0, pc, 0).sum() / yrs), 4),
                      price_short=round(float(np.where(hw < 0, pc, 0).sum() / yrs), 4),
                      funding_long=round(float(np.where(hw > 0, fc, 0).sum() / yrs), 4),
                      funding_short=round(float(np.where(hw < 0, fc, 0).sum() / yrs), 4))
    return out


def delisting_audit(U, books, delisted):
    """For every coin whose last trade is before the end of the archive: check the final-day move, and whether
    each book held it into the last traded period and realised that move (vs silently dropping it)."""
    dates = U.dates
    end = dates[-1]
    rows = []
    C = U.P["C"]
    for s in delisted:
        j = U.syms.index(s)
        ld = U.last_day[s]
        if pd.isna(ld):
            continue
        cs = C[s].dropna()
        last_close = float(cs.iloc[-1])
        prev_close = float(cs.iloc[-2]) if len(cs) > 1 else np.nan
        rows.append(dict(symbol=s, last_day=str(ld.date()), last_hour=str(U.last_hour[s]),
                         last_close=last_close, prev_close=prev_close,
                         final_day_ret=round(last_close / prev_close - 1, 4) if prev_close > 0 else None,
                         last_hour_close=U.last_hour_close[s],
                         hour_vs_daily_close_rel=round(U.last_hour_close[s] / last_close - 1, 6) if last_close > 0 else None,
                         peak_to_last=round(last_close / float(cs.max()) - 1, 4)))
    df = pd.DataFrame(rows)
    summ = dict(n_delisted=len(df),
                final_day_drop_ge_50pct=int((df.final_day_ret <= -0.5).sum()),
                final_day_drop_ge_20pct=int((df.final_day_ret <= -0.2).sum()),
                worst_final_days=[(r.symbol, r.last_day, r.final_day_ret) for r in df.nsmallest(12, "final_day_ret").itertuples()],
                last_hour_close_differs_from_daily_close=int((df.hour_vs_daily_close_rel.abs() > 1e-6).sum()))
    # holding checks per book
    checks = {}
    for name, (bk, lag_h) in books.items():
        pr = U.periods[lag_h]
        held_into_last = 0; realised = 0; missed = []
        pnl_last = 0.0
        forced = {}
        for (p, j, w) in bk["exits"]:
            forced.setdefault(j, []).append(p)
        for s in df.symbol:
            j = U.syms.index(s)
            ld = U.last_day[s]
            # periods whose window overlaps the last trading day: period p covers [day p + h, day p+1 + h)
            cand = [p for p in range(len(dates)) if dates[p] >= ld - pd.Timedelta(days=1) and dates[p] <= ld]
            held_ps = [p for p in cand if bk["hw"][p, j] != 0]
            if held_ps:
                held_into_last += 1
                pnl_last += float(sum(bk["pc"][p, j] + bk["fc"][p, j] for p in held_ps))
            if j in forced:
                realised += 1
        checks[name] = dict(coins_held_on_their_last_day=held_into_last, coins_force_exited_after_delisting=realised,
                            pnl_on_held_last_days=round(pnl_last, 4), forced_exit_events=len(bk["exits"]))
    return df, summ, checks


def dd_anatomy(U, bk, net, window=OOS, lag_h=1):
    dates = U.dates
    m = np.where(sl(dates, *window))[0]
    x = net[m]
    eq = np.cumprod(1 + x)
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1
    tr = int(np.argmin(dd))
    pk = int(np.argmax(eq[: tr + 1]))
    seg = m[pk + 1: tr + 1]
    syms = U.syms
    pc = bk["pc"][seg]; fc = bk["fc"][seg]; hw = bk["hw"][seg]
    per = (pc + fc).sum(axis=0)
    o = np.argsort(per)
    liq = U.liq30.values
    def liqat(p, j):
        v = liq[max(p - 1, 0), j]
        return None if not np.isfinite(v) else float(v)
    worst_coins = []
    for i in o[:8]:
        held_short = bool((hw[:, i] < 0).any()); held_long = bool((hw[:, i] > 0).any())
        worst_coins.append(dict(symbol=syms[i], pnl=round(float(per[i]), 4), price=round(float(pc[:, i].sum()), 4),
                                funding=round(float(fc[:, i].sum()), 4),
                                side="short" if held_short and not held_long else ("long" if held_long and not held_short else "both"),
                                median_adv_musd=round(float(np.nanmedian(liq[seg, i])) / 1e6, 2) if np.isfinite(liq[seg, i]).any() else None))
    # day-level: worst days in segment, and top-10 best days overall
    day_rows = []
    order = seg[np.argsort(net[seg])][:8]
    for p in order:
        contrib = bk["pc"][p] + bk["fc"][p]
        oo = np.argsort(contrib)[:3]
        day_rows.append(dict(period_day=str(dates[p].date()), net=round(float(net[p]), 4), btc=round(float(U.btc_ret[p]), 4),
                             price=round(float(bk["gross"][p]), 4), funding=round(float(bk["funding"][p]), 4),
                             worst_coins=[(syms[j], round(float(contrib[j]), 4), "short" if bk["hw"][p, j] < 0 else "long",
                                           None if liqat(p, j) is None else round(liqat(p, j) / 1e6, 1)) for j in oo if bk["hw"][p, j] != 0]))
    lg = np.log1p(net[m])
    best = m[np.argsort(-lg)[:10]]
    best_rows = []
    for p in best:
        contrib = bk["pc"][p] + bk["fc"][p]
        oo = np.argsort(-contrib)[:3]
        best_rows.append(dict(period_day=str(dates[p].date()), net=round(float(net[p]), 4), btc=round(float(U.btc_ret[p]), 4),
                              price=round(float(bk["gross"][p]), 4), funding=round(float(bk["funding"][p]), 4),
                              best_coins=[(syms[j], round(float(contrib[j]), 4), "short" if bk["hw"][p, j] < 0 else "long",
                                           None if liqat(p, j) is None else round(liqat(p, j) / 1e6, 1)) for j in oo if bk["hw"][p, j] != 0]))
    # breadth: share of segment loss from coins with ADV < $10M
    adv_seg = liq[np.maximum(seg - 1, 0)]
    small = ~(adv_seg >= 10e6)
    loss_small = float(np.where(small, pc + fc, 0).sum())
    # short squeeze measure: short-leg price losses vs long-leg
    short_price = float(np.where(hw < 0, pc, 0).sum()); long_price = float(np.where(hw > 0, pc, 0).sum())
    btc_leg = float(pc[:, U.btc].sum())
    return dict(peak=str(dates[m[pk]].date()), trough=str(dates[m[tr]].date()), depth=round(float(dd[tr]), 4),
                days=int(tr - pk), segment_price=round(float(pc.sum()), 4), segment_funding=round(float(fc.sum()), 4),
                segment_short_leg_price=round(short_price, 4), segment_long_leg_price=round(long_price, 4),
                segment_btc_hedge_price=round(btc_leg, 4), segment_pnl_coins_adv_below_10m=round(loss_small, 4),
                btc_move_peak_to_trough=round(float(np.prod(1 + U.btc_ret[seg]) - 1), 4),
                worst_coins=worst_coins, worst_days=day_rows, best_days=best_rows)


def leverage_stress(U, bk, net, window=OOS, mmr=0.025):
    dates = U.dates
    m = sl(dates, *window)
    x = net[m]
    g = bk["gexp"][m]
    out = {}
    for L in (1, 2, 3):
        lr = L * x
        eq = np.cumprod(1 + lr)
        ddv = eq / np.maximum.accumulate(eq) - 1
        # liquidation proxy: margin ratio = equity / (L * gross notional). Daily re-lever to constant L.
        # breach if the day's loss consumes equity down to maintenance: 1 + L*r <= mmr * L * gexp
        breach = (1 + lr) <= mmr * L * g
        # intraday-blind: also count days where loss exceeds half the margin buffer
        out[f"{L}x"] = dict(cagr=cagr(lr) if np.all(1 + lr > 0) else -1.0, maxdd=float(ddv.min()),
                            days_below_minus30_dd=int((ddv <= -0.30).sum()),
                            first_30dd=str(dates[m][np.argmax(ddv <= -0.30)].date()) if (ddv <= -0.30).any() else None,
                            worst_day=float(lr.min()), liquidation_days=int(breach.sum()),
                            wiped_out=bool(np.any(1 + lr <= 0)))
    out["avg_gross_exposure"] = float(g.mean())
    out["max_gross_exposure"] = float(g.max())
    return out


def placebo(U, liq, rebal, lag_h, real_sharpe, weighting="ew", hedge="b30"):
    rf = U.rf.values
    m = sl(U.dates, *OOS)
    shs = []
    for s in range(NPLACEBO):
        bk, _ = book_of(U, liq, rebal, lag_h, weighting, hedge, seed=20_000 + s)
        shs.append(sharpe(net_flat(bk, 10)[m], rf[m]))
    shs = np.array(shs)
    return dict(p=float((1 + (shs >= real_sharpe).sum()) / (1 + NPLACEBO)), placebo_mean=float(shs.mean()),
                placebo_p95=float(np.percentile(shs, 95)))


def r4(x):
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 4)
    return x


BASE = [("top30", "daily"), ("50m", "daily"), ("all", "weekly")]
VARIANTS = [("ew", "b30"), ("iv", "b30"), ("ew", "b60"), ("iv", "b60")]
VNAME = {("ew", "b30"): "EW+beta30hedge(baseline)", ("iv", "b30"): "InvVol5cap+beta30hedge",
         ("ew", "b60"): "EW+beta60neutral", ("iv", "b60"): "InvVol5cap+beta60neutral"}


def main():
    build_compact()
    daily = pd.read_parquet(os.path.join(D116, "daily.parquet"))
    hourly = pd.read_parquet(os.path.join(D116, "hourly_snap.parquet"))
    funding = pd.read_parquet(os.path.join(D116, "funding.parquet"))
    last = pd.read_parquet(os.path.join(D116, "last_trade.parquet"))
    res = {}

    listed = sorted(set(daily.symbol))
    fsyms = set(funding.symbol)
    no_funding = sorted(s for s in listed if s not in fsyms)
    syms = sorted(s for s in listed if s in fsyms)
    U = Universe(syms, daily, hourly, funding, last)
    dates = U.dates
    end = dates[-1]
    # delisted = last traded daily bar before the final archive day, or last traded hour before final day 00:00
    delisted = [s for s in syms if pd.notna(U.last_day[s]) and U.last_day[s] < pd.Timestamp("2026-12-26")]
    old86 = sorted(set(old.cached_syms()) | set(old.extra_syms()))
    res["universe"] = dict(n_listed_daily=len(listed), n_with_funding=len(syms), no_funding_excluded=no_funding,
                           funding_only_no_klines=sorted(fsyms - set(listed)),
                           n_delisted=len(delisted), n_live=len(syms) - len(delisted),
                           archive_last_daily=str(pd.to_datetime(daily.open_time.max(), unit="ms").date()),
                           archive_last_funding=str(pd.to_datetime(funding.calc_time.max(), unit="ms")),
                           hourly_open0_vs_daily_open_max_rel_diff=U.open_mismatch,
                           old86_missing_in_full=[s for s in old86 if s not in syms],
                           delisted_by_year={int(y): int(sum(1 for s in delisted if U.last_day[s].year == y)) for y in range(2020, 2027)},
                           active_mean_oos=float(U.active[sl(dates, *OOS)].sum(axis=1).mean()),
                           active_mean_is=float(U.active[sl(dates, *IS)].sum(axis=1).mean()))
    for k in ("top30", "50m", "all"):
        mk = U.liq_mask(k)
        res["universe"][f"eligible_mean_oos_{k}"] = float(mk[sl(dates, *OOS)].sum(axis=1).mean())
    print("universe", json.dumps(r4(res["universe"]))[:1500], flush=True)

    # ---------------- 1. reproduction of 874f380 on its 86 coins, using the freshly downloaded full-universe files
    U86 = Universe([s for s in old86 if s in syms], daily, hourly, funding, last)
    repro = {}
    for liq, rebal in BASE + [("all", "daily")]:
        for lag in (1,):
            bk, _ = book_of(U86, liq, rebal, lag)
            net = net_flat(bk, 10)
            repro[f"86|{liq}|{rebal}|+{lag}h"] = summarize(U86, net)
    res["reproduction_86"] = repro
    print("repro", json.dumps(r4(repro)), flush=True)

    # ---------------- 2. full-universe baselines and variants
    books = {}
    table = {}
    for liq, rebal in BASE:
        for var in VARIANTS:
            W = None
            for lag in LAGS:
                bk, W = book_of(U, liq, rebal, lag, var[0], var[1], W=W)
                key = f"{liq}|{rebal}|{var[0]}|{var[1]}|+{lag}h"
                books[key] = bk
                row = {}
                for rt in FLAT:
                    row[f"rt{rt}"] = summarize(U, net_flat(bk, rt), boot=(rt == 10))
                row["is_sharpe10"] = sharpe(net_flat(bk, 10)[sl(dates, *IS)], U.rf.values[sl(dates, *IS)])
                row["dec2026_price_only"] = summarize(U, (bk["gross"] - bk["turnover"] * 10 / 2 / 1e4), window=DEC, boot=False)
                row["attribution_by_year"] = attribution_year(U, bk)
                row["avg_gross_exposure"] = float(bk["gexp"][sl(dates, *OOS)].mean())
                row["max_abs_coin_weight"] = float(np.abs(bk["hw"][sl(dates, *OOS)]).max())
                table[key] = row
            print("done", liq, rebal, var, flush=True)
    # impact costs for +1h and +4h
    for key, bk in books.items():
        lag = int(key.split("+")[-1][:-1])
        if lag not in (1, 4):
            continue
        for cap in CAPS:
            for Y in (0.5, 1.0):
                net, imp = net_impact(U, bk, lag, cap, 10.0, Y)
                s = summarize(U, net, boot=(Y == 1.0 and lag == 1))
                m = sl(dates, *OOS)
                s["impact_cost_ann"] = float(imp[m].sum() / (m.sum() / ANN))
                table[key][f"impact_cap{int(cap/1e3)}k_Y{Y}_fee10"] = s
        print("impact", key, flush=True)
    res["books"] = table

    # ---------------- 3. delisting exit verification
    dbooks = {f"{liq}|{rebal}|+1h": (books[f"{liq}|{rebal}|ew|b30|+1h"], 1) for liq, rebal in BASE}
    ddf, dsum, dchk = delisting_audit(U, dbooks, delisted)
    ddf.to_csv(os.path.join(D116, "delisted_coins.csv"), index=False)
    res["delisting"] = dict(summary=dsum, book_checks=dchk)
    # contribution of delisted coins to OOS P&L
    dl_idx = np.array([s in set(delisted) for s in syms])
    contrib = {}
    for name, (bk, _) in dbooks.items():
        m = sl(dates, *OOS)
        pc = bk["pc"][m]; fc = bk["fc"][m]; hw = bk["hw"][m]
        per = (pc + fc).sum(axis=0)
        o = np.argsort(per)
        contrib[name] = dict(delisted_price=float(pc[:, dl_idx].sum()), delisted_funding=float(fc[:, dl_idx].sum()),
                             delisted_days_held=int((np.abs(hw[:, dl_idx]) > 0).any(axis=1).sum()),
                             worst_coins=[(syms[i], round(float(per[i]), 4)) for i in o[:8]],
                             best_coins=[(syms[i], round(float(per[i]), 4)) for i in o[::-1][:8]])
    res["delisting"]["pnl_contribution"] = contrib
    print("delisting", json.dumps(r4(res["delisting"]))[:2500], flush=True)

    # ---------------- 4. drawdown anatomy and leverage
    an = {}
    for liq, rebal in BASE:
        for var in VARIANTS:
            key = f"{liq}|{rebal}|{var[0]}|{var[1]}|+1h"
            bk = books[key]
            net = net_flat(bk, 10)
            an[key] = dict(dd=dd_anatomy(U, bk, net), leverage=leverage_stress(U, bk, net))
    res["anatomy"] = an
    print("anatomy done", flush=True)

    # ---------------- 5. placebo
    pl = {}
    for liq, rebal in BASE:
        for var in (("ew", "b30"), ("iv", "b30")):
            key = f"{liq}|{rebal}|{var[0]}|{var[1]}|+1h"
            pl[key] = placebo(U, liq, rebal, 1, table[key]["rt10"]["sharpe"], var[0], var[1])
            print("placebo", key, pl[key], flush=True)
    res["placebo"] = pl

    with open(os.path.join(D116, "results.json"), "w") as f:
        json.dump(r4(res), f, indent=1, default=str)
    print("saved", flush=True)


if __name__ == "__main__":
    main()

