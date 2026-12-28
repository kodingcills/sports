#!/usr/bin/env python3
"""Pre-registered audit of cross-sectional crypto perp funding carry (long lowest trailing funding,
short highest, BTC beta-hedged). Stress tests: delisted/crashed perps added to the 51-coin universe,
hourly execution lags (+0h..+8h, +24h), causal liquidity filters, funding vs price P&L, concentration,
year-by-year, funding-spread compression, random-rank placebo.

Data: data/spl108/ (51 coins, daily klines + settled funding), data/spl112/daily/ (35 archived
delisted/crashed USDT perps), data/spl112/hourly/ (1h opens at 00,01,02,04,08 UTC), data/spl101/DGS3MO.csv.
Metrics/bootstrap imported from research/crypto_momentum_trend_falsification.py.
Rerun: OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_xs_funding_carry_audit.py
"""
import os, sys, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import crypto_momentum_trend_falsification as base  # noqa: E402

D108 = os.path.join(ROOT, "data", "spl108")
D112 = os.path.join(ROOT, "data", "spl112")
OUT = D112
START, END = "2020-01-01", "2026-12-01"
IS, OOS = ("2021-01-01", "2022-12-31"), ("2023-01-01", "2026-11-30")
MIN_HIST, MIN_COINS, ANN = 60, 10, 365.0
LAGS = [0, 1, 2, 4, 8, 24]
PRIMARY = dict(win=7, rebal="daily", liq="top30", lag=1)
NPLACEBO = 200


def cached_syms():
    return sorted(f[:-11] for f in os.listdir(D108) if f.endswith("_klines.csv"))


def extra_syms():
    return sorted(f[:-11] for f in os.listdir(os.path.join(D112, "daily")) if f.endswith("_klines.csv"))


def load_daily(syms):
    dates = pd.date_range(START, END, freq="D")
    cols = {k: {} for k in ("O", "C", "V", "QV", "F")}
    fund_events = {}
    for s in syms:
        d = D108 if os.path.exists(os.path.join(D108, f"{s}_klines.csv")) else os.path.join(D112, "daily")
        k = pd.read_csv(os.path.join(d, f"{s}_klines.csv"))
        k["d"] = pd.to_datetime(k.open_time, unit="ms").dt.normalize()
        k = k.drop_duplicates("d").set_index("d").sort_index()
        k = k[k.volume > 0].reindex(dates)
        for key, c in zip(("O", "C", "V", "QV"), ("open", "close", "volume", "qv")):
            cols[key][s] = k[c]
        f = pd.read_csv(os.path.join(d, f"{s}_funding.csv"))
        ts = pd.to_datetime(f.calc_time, unit="ms")
        eff = ts - pd.Timedelta(milliseconds=1)  # settlement stamped a few ms after the hour
        lab = eff.dt.normalize()
        cols["F"][s] = pd.Series(f.rate.values, index=lab).groupby(level=0).sum().reindex(dates)
        fund_events[s] = pd.Series(f.rate.values, index=eff).sort_index()
    P = {k: pd.DataFrame(v, index=dates) for k, v in cols.items()}
    tb = pd.read_csv(os.path.join(ROOT, "data", "spl101", "DGS3MO.csv"), parse_dates=["observation_date"]).set_index("observation_date").DGS3MO
    tb = pd.to_numeric(tb, errors="coerce").reindex(pd.date_range("2019-12-01", "2026-12-31")).ffill()
    rf = ((1 + tb / 100.0) ** (1 / ANN) - 1).reindex(dates).ffill().bfill()
    return dates, P, fund_events, rf


def load_hourly_marks(syms, dates, P):
    """marks[h]: price at h:00 UTC on each calendar day (open of the 1h bar starting then).
    Zero-volume filler bars (post-halt) are dropped, so the mark carries the last traded price."""
    marks = {}
    hours_needed = sorted(set([0, 1, 2, 4, 8]))
    raw = {}
    for s in syms:
        h = pd.read_csv(os.path.join(D112, "hourly", f"{s}_1h_snap.csv"))
        h["t"] = pd.to_datetime(h.open_time, unit="ms")
        h = h[h.volume > 0]
        raw[s] = h
    idx = pd.date_range(START, pd.Timestamp(END) + pd.Timedelta(days=1), freq="D")
    for hr in hours_needed:
        m = {}
        for s in syms:
            h = raw[s]
            x = h[h.t.dt.hour == hr].set_index(h[h.t.dt.hour == hr].t.dt.normalize()).open
            m[s] = x[~x.index.duplicated()].reindex(idx)
        marks[hr] = pd.DataFrame(m, index=idx)
    # sanity: hour-0 open equals daily open
    chk = (marks[0].reindex(dates) - P["O"]).abs() / P["O"]
    return marks, float(np.nanmax(chk.values))


def funding_between(fund_events, syms, starts, ends, last_trade_end):
    """Sum of settled funding rates with start < effective settlement time <= end, per coin.
    Settlements after the coin's last trade are ignored."""
    N = len(syms)
    T = len(starts)
    out = np.zeros((T, N))
    for j, s in enumerate(syms):
        ev = fund_events[s]
        ev = ev[ev.index <= last_trade_end[s]]
        if len(ev) == 0:
            continue
        cs = np.concatenate([[0.0], np.cumsum(ev.values)])
        t = ev.index.values
        a = np.searchsorted(t, starts.values, side="right")
        b = np.searchsorted(t, ends.values, side="right")
        out[:, j] = cs[b] - cs[a]
    return out


def xs_z(x, act):
    out = np.full_like(x, np.nan, dtype=float)
    ok = act & np.isfinite(x)
    if ok.sum() < MIN_COINS:
        return out
    v = x[ok]
    sd = v.std()
    if sd <= 0:
        return out
    out[ok] = (v - v.mean()) / sd
    return out


def carry_weights(score, act, rng=None):
    idx = np.where(act & np.isfinite(score))[0]
    n = len(idx)
    if n < MIN_COINS:
        return None
    q = max(1, n // 5)
    sc = score[idx] if rng is None else rng.random(n)
    order = idx[np.argsort(sc, kind="mergesort")]
    w = np.zeros(len(score))
    w[order[:q]] = 0.5 / q
    w[order[-q:]] = -0.5 / q
    return w


def run_book(W_sig, lag, ret, fund, alive, rebal_flags_sig):
    """Same accounting as the prior studies. Also returns price and funding P&L per coin for attribution."""
    T, N = W_sig.shape
    held = np.zeros(N)
    gross = np.zeros(T); fpnl = np.zeros(T); turn = np.zeros(T); gexp = np.zeros(T)
    pc = np.zeros((T, N)); fc = np.zeros((T, N)); hw = np.zeros((T, N))
    for p in range(T):
        t = p - lag
        if t >= 0 and rebal_flags_sig[t]:
            trade_to = W_sig[t]
            turn[p] += np.abs(trade_to - held).sum()
            held = trade_to.copy()
        dead = ~alive[p] & (held != 0)
        if dead.any():
            turn[p] += np.abs(held[dead]).sum()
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
    return dict(gross=gross, funding=fpnl, turnover=turn, gexp=gexp, pc=pc, fc=fc, hw=hw)


def maxdd(net):
    eq = np.cumprod(1 + net)
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def sharpe(net, rf):
    ex = net - rf
    return float(ex.mean() / ex.std() * np.sqrt(ANN)) if ex.std() > 0 else np.nan


def cagr(net):
    eq = np.prod(1 + net)
    return float(eq ** (ANN / len(net)) - 1) if eq > 0 else -1.0


class Universe:
    def __init__(self, syms):
        self.syms = syms
        self.dates, self.P, self.fe, self.rf = load_daily(syms)
        self.marks, self.open_mismatch = load_hourly_marks(syms, self.dates, self.P)
        P = self.P
        self.traded = (P["V"].notna() & (P["V"] > 0))
        first = self.traded.apply(lambda s: s.idxmax() if s.any() else pd.NaT)
        age = pd.DataFrame({s: (self.dates - first[s]).days for s in syms}, index=self.dates)
        self.active = (self.traded & (age >= MIN_HIST)).values
        self.last_day = {s: self.traded.index[self.traded[s].values][-1] for s in syms}
        self.last_trade_end = {s: self.last_day[s] + pd.Timedelta(days=1) for s in syms}
        self.btc = syms.index("BTCUSDT")
        _, self.beta30 = base.btc_residual(P, syms, 30)
        self.btc_ret = base.period_returns(P, "close")[0][:, self.btc]
        # liquidity: trailing 30d median daily quote volume (causal, through close t)
        self.liq30 = P["QV"].rolling(30, min_periods=20).median()
        self.fsum = {w: P["F"].rolling(w, min_periods=max(2, w - 1)).sum().values for w in (3, 7, 14)}
        self.periods = {h: self._period(h) for h in LAGS}

    def liq_mask(self, kind):
        act = self.active
        if kind == "all":
            return act
        L = self.liq30.values
        out = np.zeros_like(act)
        for t in range(act.shape[0]):
            ok = act[t] & np.isfinite(L[t])
            if kind == "50m":
                out[t] = ok & (L[t] >= 50e6)
            else:
                k = 20 if kind == "top20" else 30
                idx = np.where(ok)[0]
                if len(idx) <= k:
                    out[t, idx] = True
                else:
                    top = idx[np.argsort(-L[t, idx], kind="mergesort")[:k]]
                    out[t, top] = True
        return out

    def _period(self, h):
        """Period labelled by calendar day u: from execution time on day u to the same time on day u+1.
        h<24: exec at h:00 UTC of day u; signal day t = u-1 (lag 1).
        h=24: exec at 00:00 UTC of day u (= next close after signal day u-2) (lag 2)."""
        hr = 0 if h == 24 else h
        lag = 2 if h == 24 else 1
        M = self.marks[hr]
        dates = self.dates
        start_px = M.reindex(dates)
        end_px = M.reindex(dates + pd.Timedelta(days=1)); end_px.index = dates
        # carry last traded mark through halts; coins never trade after -> flat
        sp = start_px.ffill()
        ep = end_px.ffill()
        # a coin whose last trade is before the period start is dead
        ret = (ep / sp - 1).replace([np.inf, -np.inf], np.nan).fillna(0.0).values
        starts = pd.Series(dates + pd.Timedelta(hours=hr), index=dates)
        ends = starts + pd.Timedelta(days=1)
        fund = funding_between(self.fe, self.syms, starts, ends, self.last_trade_end)
        # alive[u]: coin has a traded daily bar on or after day u (period start day)
        alive_day = self.traded[::-1].cummax()[::-1].values
        if h == 24:
            alive = alive_day
        else:
            alive = alive_day
        return dict(ret=ret, fund=fund, alive=alive, lag=lag, start_px=sp.values)

    def targets(self, win, rebal, liq, seed=None):
        dates = self.dates
        mask = self.liq_mask(liq)
        fs = self.fsum[win]
        T, N = mask.shape
        W = np.zeros((T, N))
        cur = np.zeros(N)
        rng = np.random.default_rng(seed) if seed is not None else None
        for t in range(T):
            if rebal == "daily" or dates[t].dayofweek == 6:
                sc = np.array([xs_z(fs[t], mask[t])])[0]
                w = carry_weights(sc, mask[t], rng)
                if w is not None:
                    bt = np.where(np.isfinite(self.beta30[t]), self.beta30[t], 1.0)
                    w = w.copy()
                    w[self.btc] -= float(np.sum(w * bt))
                    cur = w
            W[t] = cur
        return W

    def flags(self, rebal):
        if rebal == "daily":
            return np.ones(len(self.dates), bool)
        return np.array([d.dayofweek == 6 for d in self.dates])

    def book(self, win, rebal, liq, lag_h, seed=None, W=None):
        if W is None:
            W = self.targets(win, rebal, liq, seed)
        pr = self.periods[lag_h]
        return run_book(W, pr["lag"], pr["ret"], pr["fund"], pr["alive"], self.flags(rebal))


def sl(dates, a, b):
    return (dates >= a) & (dates <= b)


def evaluate(U, bk, rt=10, boot=True):
    dates = U.dates
    rf = U.rf.values
    m = sl(dates, *OOS)
    net = base.net_returns(bk, rt, rf)
    p = base.perf(net[m], rf[m], U.btc_ret[m])
    if boot:
        p.update(base.boot(net[m], rf[m], U.btc_ret[m]))
    yrs = m.sum() / ANN
    p["turnover_ann"] = float(bk["turnover"][m].sum() / yrs)
    p["funding_ann"] = float(bk["funding"][m].sum() / yrs)
    p["price_ann"] = float(bk["gross"][m].sum() / yrs)
    p["cost_ann"] = float(bk["turnover"][m].sum() * rt / 2 / 1e4 / yrs)
    g = (bk["gross"] + bk["funding"])[m].mean(); tt = bk["turnover"][m].mean()
    p["breakeven_rt_bps"] = float(2 * g / tt * 1e4) if tt > 0 else None
    net20 = base.net_returns(bk, 20, rf)
    p["cagr20"] = cagr(net20[m]); p["sharpe20"] = sharpe(net20[m], rf[m])
    net0 = base.net_returns(bk, 0, rf)
    p["cagr0"] = cagr(net0[m])
    # IS
    mi = sl(dates, *IS)
    p["is_sharpe"] = sharpe(net[mi], rf[mi]); p["is_cagr"] = cagr(net[mi])
    # yearly
    p["yearly"] = {}
    for y in (2021, 2022, 2023, 2024, 2025, 2026):
        my = m & (dates.year == y) if y >= 2023 else mi & (dates.year == y)
        if my.sum() == 0:
            continue
        p["yearly"][y] = dict(ret=float(np.prod(1 + net[my]) - 1), sharpe=sharpe(net[my], rf[my]),
                              funding=float(bk["funding"][my].sum()), price=float(bk["gross"][my].sum()),
                              btc=float(np.prod(1 + U.btc_ret[my]) - 1))
    # concentration
    lg = np.log1p(net[m])
    order = np.argsort(-lg)
    tot = lg.sum()
    p["top10_share"] = float(lg[order[:10]].sum() / tot) if tot != 0 else None
    keep = np.ones(len(lg), bool); keep[order[:10]] = False
    p["ex_top10_cagr"] = float(np.exp(lg[keep].sum() * ANN / len(lg)) - 1)
    ex = net[m][keep] - rf[m][keep]
    p["ex_top10_sharpe"] = float(ex.mean() / ex.std() * np.sqrt(ANN))
    lgw = np.log1p(net[m]); ow = np.argsort(lgw)
    p["worst10_sum"] = float(lgw[ow[:10]].sum())
    p["maxdd"] = p["maxdd"]
    return p, net


def attribution(U, bk, extra_set):
    dates = U.dates
    m = sl(dates, *OOS)
    pc = bk["pc"][m]; fc = bk["fc"][m]; hw = bk["hw"][m]
    syms = U.syms
    is_extra = np.array([s in extra_set for s in syms])
    out = dict(price_total=float(pc.sum()), funding_total=float(fc.sum()),
               price_long=float(np.where(hw > 0, pc, 0).sum()), price_short=float(np.where(hw < 0, pc, 0).sum()),
               funding_long=float(np.where(hw > 0, fc, 0).sum()), funding_short=float(np.where(hw < 0, fc, 0).sum()),
               delisted_price=float(pc[:, is_extra].sum()), delisted_funding=float(fc[:, is_extra].sum()),
               delisted_days_held=int((np.abs(hw[:, is_extra]) > 0).any(axis=1).sum()))
    per = (pc + fc).sum(axis=0)
    o = np.argsort(per)
    out["worst_coins"] = [(syms[i], round(float(per[i]), 4)) for i in o[:6]]
    out["best_coins"] = [(syms[i], round(float(per[i]), 4)) for i in o[::-1][:6]]
    held_extra = {syms[j]: int((np.abs(hw[:, j]) > 0).sum()) for j in np.where(is_extra)[0] if (np.abs(hw[:, j]) > 0).any()}
    out["delisted_held_days_by_coin"] = held_extra
    return out


def funding_spread(U, liq, win=7):
    mask = U.liq_mask(liq)
    fs = U.fsum[win]
    rows = []
    for t, d in enumerate(U.dates):
        idx = np.where(mask[t] & np.isfinite(fs[t]))[0]
        if len(idx) < MIN_COINS:
            continue
        q = max(1, len(idx) // 5)
        o = idx[np.argsort(fs[t, idx], kind="mergesort")]
        rows.append((d, fs[t, o[-q:]].mean() - fs[t, o[:q]].mean(), len(idx)))
    df = pd.DataFrame(rows, columns=["d", "spread", "n"]).set_index("d")
    # scale to annualised: trailing win-day sum -> per year
    ann = df.spread * (365.0 / win)
    return {int(y): dict(spread_bps_per_window=round(float(df.spread[df.index.year == y].mean() * 1e4), 1),
                         ann_pct=round(float(ann[ann.index.year == y].mean() * 100), 1),
                         avg_universe=round(float(df.n[df.index.year == y].mean()), 1))
            for y in range(2021, 2027)}


def placebo(U, win, rebal, liq, lag_h, real_sharpe):
    rf = U.rf.values
    m = sl(U.dates, *OOS)
    shs = []
    for s in range(NPLACEBO):
        bk = U.book(win, rebal, liq, lag_h, seed=10_000 + s)
        net = base.net_returns(bk, 10, rf)
        shs.append(sharpe(net[m], rf[m]))
    shs = np.array(shs)
    return dict(p=float((1 + (shs >= real_sharpe).sum()) / (1 + NPLACEBO)), placebo_mean=float(shs.mean()),
                placebo_p95=float(np.percentile(shs, 95)))


def reproduction_check():
    """Run the SPL-110 code path unchanged on the 51 cached coins and report the carry rows."""
    import crypto_reversal_funding_composite_falsification as s110
    syms, dates, P, rf_s = base.load_panel()
    rf = rf_s.values
    active = base.active_at_close(P)
    btc_idx = syms.index("BTCUSDT")
    _, beta30 = base.btc_residual(P, syms, 30)
    fz, _ = s110.funding_z(P, active, 7)
    R = {mm: base.period_returns(P, mm) for mm in ("open", "close")}
    lag = {"open": 1, "close": 2}
    out = {}
    m = sl(dates, *OOS)
    for rebal in ("daily", "weekly"):
        for ex in ("open", "close"):
            W = s110.build_targets("rev", dates, active, rebal, beta30, btc_idx, True, sig=fz)
            ret, fund, _, alive = R[ex]
            bk = base.run_book(W, lag[ex], ret, fund, alive, s110.flags_for(rebal, dates))
            net = base.net_returns(bk, 10, rf)
            out[f"{rebal}|{ex}"] = dict(cagr=round(cagr(net[m]), 4), sharpe=round(sharpe(net[m], rf[m]), 3))
    return out


def main():
    res = {"reproduction_spl110": reproduction_check()}
    print("reproduction", res["reproduction_spl110"], flush=True)
    c51 = cached_syms()
    extra = extra_syms()
    U51 = Universe(c51)
    UX = Universe(c51 + extra)
    res["universe"] = dict(n51=len(c51), n_extra=len(extra), extra=extra, n_total=len(c51) + len(extra),
                           hourly_open_vs_daily_open_max_rel_diff=max(U51.open_mismatch, UX.open_mismatch),
                           last_trade_extra={s: str(UX.last_day[s].date()) for s in extra})
    for nm, U in (("u51", U51), ("ux", UX)):
        res["universe"][f"{nm}_active_mean_is"] = float(U.active[sl(U.dates, *IS)].sum(axis=1).mean())
        res["universe"][f"{nm}_active_mean_oos"] = float(U.active[sl(U.dates, *OOS)].sum(axis=1).mean())
    print("universe", json.dumps(res["universe"])[:600], flush=True)

    grid = {}
    books = {}
    for uname, U in (("u51", U51), ("ux", UX)):
        for liq in ("all", "top30", "top20", "50m"):
            for win in (3, 7, 14):
                for rebal in ("daily", "weekly"):
                    W = U.targets(win, rebal, liq)
                    for lag in LAGS:
                        key = f"{uname}|{liq}|f{win}|{rebal}|+{lag}h"
                        bk = U.book(win, rebal, liq, lag, W=W)
                        p, _ = evaluate(U, bk, boot=False)
                        grid[key] = dict(is_sharpe=p["is_sharpe"], is_cagr=p["is_cagr"], cagr=p["cagr"], sharpe=p["sharpe"],
                                         cagr20=p["cagr20"], sharpe20=p["sharpe20"], maxdd=p["maxdd"],
                                         funding_ann=p["funding_ann"], price_ann=p["price_ann"], turnover_ann=p["turnover_ann"],
                                         alpha=p["alpha"], yearly={y: v["ret"] for y, v in p["yearly"].items()})
                        books[key] = bk
        print("grid done", uname, flush=True)
    res["grid"] = grid

    # IS selection (2021-2022 Sharpe, 10 bps) on the expanded universe, lag +1h (first realistically tradable hour)
    for lag in (0, 1):
        pool = {k: v for k, v in grid.items() if k.startswith("ux|") and k.endswith(f"+{lag}h")}
        best = max(pool, key=lambda k: pool[k]["is_sharpe"])
        res[f"is_pick_ux_+{lag}h"] = dict(key=best, **pool[best])
    pool = {k: v for k, v in grid.items() if k.startswith("ux|top30|") and k.endswith("+1h")}
    best = max(pool, key=lambda k: pool[k]["is_sharpe"])
    res["is_pick_ux_top30_+1h"] = dict(key=best, **pool[best])

    # detailed diagnostics for key books
    detail = {}
    keys = set()
    for uname in ("u51", "ux"):
        for liq in ("all", "top30", "top20", "50m"):
            for lag in LAGS:
                keys.add(f"{uname}|{liq}|f7|daily|+{lag}h")
        for rebal in ("weekly",):
            for lag in (0, 1, 4, 24):
                keys.add(f"{uname}|top30|f7|{rebal}|+{lag}h")
                keys.add(f"{uname}|all|f7|{rebal}|+{lag}h")
    keys.add(res["is_pick_ux_+1h"]["key"])
    for key in sorted(keys):
        uname = key.split("|")[0]
        U = U51 if uname == "u51" else UX
        bk = books[key]
        p, net = evaluate(U, bk, boot=True)
        p["attribution"] = attribution(U, bk, set(extra))
        detail[key] = p
    res["detail"] = detail
    print("detail done", len(detail), flush=True)

    plac = {}
    for key in ["ux|top30|f7|daily|+0h", "ux|top30|f7|daily|+1h", "ux|top30|f7|daily|+4h", "ux|top30|f7|daily|+24h",
                "ux|all|f7|daily|+0h", "ux|all|f7|daily|+1h", "ux|top20|f7|daily|+1h", "ux|50m|f7|daily|+1h",
                "u51|all|f7|daily|+0h", "ux|top30|f7|weekly|+1h", res["is_pick_ux_+1h"]["key"]]:
        uname, liq, fw, rebal, lg = key.split("|")
        U = U51 if uname == "u51" else UX
        plac[key] = placebo(U, int(fw[1:]), rebal, liq, int(lg[1:-1]), detail.get(key, grid[key])["sharpe"])
        print("placebo", key, plac[key], flush=True)
    res["placebo"] = plac

    res["funding_spread"] = {f"{u}|{lq}": funding_spread(U, lq) for u, U in (("u51", U51), ("ux", UX)) for lq in ("all", "top30", "top20", "50m")}

    # realised beta of primary book
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("saved", flush=True)


if __name__ == "__main__":
    main()

