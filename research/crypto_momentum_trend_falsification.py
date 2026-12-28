#!/usr/bin/env python3
"""Falsify crypto cross-sectional momentum, BTC-residual momentum and multi-coin trend following.

Universe: 51 Binance USDT perpetuals (incl. delisted/decliners EOS, NEO, WAVES, OMG, FTM, MKR, ICP, APE).
Data: Binance public archive daily klines + settled funding (data/spl108/), FRED DGS3MO (data/spl101/).
Rerun: OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_momentum_trend_falsification.py
"""
import os, json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "spl108")
TBILL = os.path.join(ROOT, "data", "spl101", "DGS3MO.csv")

START, END = "2020-01-01", "2026-11-30"
IS = ("2021-01-01", "2022-12-31")
OOS = ("2023-01-01", "2026-11-30")
MIN_HIST, MIN_COINS = 60, 10
ANN, NBOOT, BLOCK, SEED = 365.0, 2000, 10, 108

# ------------------------------------------------------------------ data
def load_panel():
    syms = sorted(f[: -len("_klines.csv")] for f in os.listdir(DATA) if f.endswith("_klines.csv"))
    dates = pd.date_range(START, END, freq="D")
    cols = {k: {} for k in ("O", "H", "L", "C", "V", "F")}
    fund_cov = {}
    for s in syms:
        k = pd.read_csv(os.path.join(DATA, f"{s}_klines.csv"))
        k["d"] = pd.to_datetime(k.open_time, unit="ms").dt.normalize()
        k = k.drop_duplicates("d").set_index("d").sort_index()
        k = k[k.volume > 0].reindex(dates)  # zero-volume rows = post-delisting / halt filler
        for key, c in zip(("O", "H", "L", "C", "V"), ("open", "high", "low", "close", "volume")):
            cols[key][s] = k[c]
        f = pd.read_csv(os.path.join(DATA, f"{s}_funding.csv"))
        ts = pd.to_datetime(f.calc_time, unit="ms")
        # settlement at tau is paid by the position held just before tau; bucket (00:00 d, 00:00 d+1] -> d
        lab = (ts - pd.Timedelta(milliseconds=1)).dt.normalize()
        cols["F"][s] = pd.Series(f.rate.values, index=lab).groupby(level=0).sum().reindex(dates)
        fund_cov[s] = pd.Series(1.0, index=lab).groupby(level=0).sum().reindex(dates)
    P = {k: pd.DataFrame(v, index=dates) for k, v in cols.items()}
    P["FC"] = pd.DataFrame(fund_cov, index=dates)
    tb = pd.read_csv(TBILL, parse_dates=["observation_date"]).set_index("observation_date").DGS3MO
    tb = pd.to_numeric(tb, errors="coerce").reindex(pd.date_range("2019-12-01", "2026-12-31")).ffill()
    rf = ((1 + tb / 100.0) ** (1 / ANN) - 1).reindex(dates).ffill().bfill()
    return syms, dates, P, rf


def period_returns(P, mode):
    """Return earned over the holding period labelled d, and funding paid over that period.
    close mode: period d = close(d-1) -> close(d).  open mode: period d = open(d) -> open(d+1).
    Marks are carried forward through halts, so a halt gap is realised on the next print.
    After a coin's last ever print (delisting) the mark is flat and the position is closed."""
    traded = P["V"].notna() & (P["V"] > 0)
    if mode == "close":
        mark = P["C"].ffill()
        ret = mark / mark.shift(1) - 1
    else:
        mark = P["O"].ffill()
        ret = mark.shift(-1) / mark - 1
    ret = ret.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    fund = P["F"].fillna(0.0)
    # alive[d]: coin still has a print on or after the period start
    alive = traded[::-1].cummax()[::-1]
    return ret.values, fund.values, traded.values, alive.values


def active_at_close(P):
    traded = (P["V"].notna() & (P["V"] > 0))
    first = traded.apply(lambda s: s.idxmax() if s.any() else pd.NaT)
    age = pd.DataFrame({s: (traded.index - first[s]).days for s in traded.columns}, index=traded.index)
    return (traded & (age >= MIN_HIST)).values


# ------------------------------------------------------------------ signals computed at close t
def cs_signals(P):
    C = P["C"].ffill()
    lr = np.log(C / C.shift(1))
    vol = lr.rolling(30, min_periods=20).std()
    sig = {}
    for lb in (7, 14, 30):
        sig[f"ret{lb}"] = C / C.shift(lb) - 1
        sig[f"ret{lb}_skip1"] = C.shift(1) / C.shift(lb + 1) - 1
        sig[f"ret{lb}_voladj"] = (C / C.shift(lb) - 1) / (vol * np.sqrt(lb))
    return {k: v.values for k, v in sig.items()}, vol.values


def btc_residual(P, syms, lb=30):
    r = P["C"].ffill().pct_change(fill_method=None).values
    b = r[:, syms.index("BTCUSDT")]
    T, N = r.shape
    alpha = np.full((T, N), np.nan)
    beta = np.full((T, N), np.nan)
    for t in range(lb, T):
        bw = b[t - lb + 1: t + 1]
        if np.isnan(bw).any():
            continue
        bc = bw - bw.mean()
        vb = (bc ** 2).sum()
        yw = r[t - lb + 1: t + 1]
        ok = ~np.isnan(yw).any(axis=0)
        yc = yw - np.nanmean(yw, axis=0)
        be = (bc[:, None] * yc).sum(axis=0) / vb
        al = np.nanmean(yw, axis=0) - be * bw.mean()
        beta[t, ok] = be[ok]
        alpha[t, ok] = al[ok]
    return alpha, beta


def tsmom_signals(P):
    C = P["C"].ffill()
    out = {}
    for n in (20, 50):
        ma = C.rolling(n, min_periods=n).mean()
        s = np.where(C > ma, 1.0, -1.0)
        s[ma.isna().values] = np.nan
        out[f"ma{n}"] = s
        hi = P["H"].ffill().shift(1).rolling(n, min_periods=n).max().values
        lo = P["L"].ffill().shift(1).rolling(n, min_periods=n).min().values
        cv = C.values
        st = np.zeros_like(cv)
        for t in range(1, len(cv)):
            prev = st[t - 1]
            cur = np.where(cv[t] > hi[t], 1.0, np.where(cv[t] < lo[t], -1.0, prev))
            st[t] = np.where(np.isnan(hi[t]), 0.0, cur)
        d = st.copy()
        d[np.isnan(hi)] = np.nan
        out[f"don{n}"] = d
    return out


# ------------------------------------------------------------------ books
def quintile_weights(score, act, vol, weighting, rng=None):
    idx = np.where(act & np.isfinite(score))[0]
    n = len(idx)
    if n < MIN_COINS:
        return None
    q = max(1, n // 5)
    sc = score[idx]
    if rng is not None:
        sc = rng.random(n)
    order = idx[np.argsort(sc, kind="mergesort")]
    shorts, longs = order[:q], order[-q:]
    w = np.zeros(len(score))
    if weighting == "ew":
        w[longs] = 0.5 / q
        w[shorts] = -0.5 / q
    else:
        iv = np.where(np.isfinite(vol) & (vol > 0), 1.0 / np.where(vol > 0, vol, 1), np.nan)
        med = np.nanmedian(iv[idx])
        if not np.isfinite(med):
            med = 1.0
        il = np.where(np.isfinite(iv[longs]), iv[longs], med)
        isr = np.where(np.isfinite(iv[shorts]), iv[shorts], med)
        w[longs] = 0.5 * il / il.sum()
        w[shorts] = -0.5 * isr / isr.sum()
    return w


def targets_cs(sig, active, vol, dates, rebal, weighting, beta=None, btc_idx=None, seed=None):
    T, N = sig.shape
    W = np.zeros((T, N))
    cur = np.zeros(N)
    rng = np.random.default_rng(seed) if seed is not None else None
    for t in range(T):
        if rebal == "daily" or dates[t].dayofweek == 6:
            sc = sig[t]
            act = active[t]
            if rng is not None:
                w = quintile_weights(np.where(np.isfinite(sc), sc, np.nan), act, vol[t], weighting, rng)
            else:
                w = quintile_weights(sc, act, vol[t], weighting)
            if w is not None:
                if beta is not None:
                    bt = np.where(np.isfinite(beta[t]), beta[t], 1.0)
                    w = w.copy()
                    w[btc_idx] -= float(np.sum(w * bt))
                cur = w
        W[t] = cur
    return W


def targets_tsmom(sig, active, vol, mode):
    T, N = sig.shape
    S = np.where(sig < 0, 0.0, sig) if mode == "cash" else sig
    W = np.zeros((T, N))
    for t in range(T):
        act = active[t] & np.isfinite(S[t])
        if act.sum() < MIN_COINS:
            continue
        iv = np.where(act & np.isfinite(vol[t]) & (vol[t] > 0), 1.0 / np.where(vol[t] > 0, vol[t], 1), 0.0)
        if iv.sum() <= 0:
            continue
        W[t] = np.where(act, S[t], 0.0) * iv / iv.sum()
    return W


def run_book(W_sig, lag, ret, fund, alive, rebal_flags_sig):
    """W_sig[t] target decided at close t. It becomes the holding for period t+lag.
    rebal_flags_sig[t] True if the target decided at t is a (re)trade decision; otherwise hold/drift.
    Between rebalances weights drift with returns. A held coin that never trades again is closed."""
    T, N = W_sig.shape
    held = np.zeros(N)
    gross = np.zeros(T); fpnl = np.zeros(T); turn = np.zeros(T); gexp = np.zeros(T)
    for p in range(T):
        t = p - lag
        trade_to = None
        if t >= 0 and rebal_flags_sig[t]:
            trade_to = W_sig[t]
        if trade_to is not None:
            turn[p] += np.abs(trade_to - held).sum()
            held = trade_to.copy()
        # close positions in coins that are dead (no print now or ever after)
        dead = ~alive[p] & (held != 0)
        if dead.any():
            turn[p] += np.abs(held[dead]).sum()
            held[dead] = 0.0
        gexp[p] = np.abs(held).sum()
        pr = float(held @ ret[p])
        fp = float(-(held @ fund[p]))
        gross[p] = pr
        fpnl[p] = fp
        den = 1.0 + pr + fp
        if den > 0:
            held = held * (1.0 + ret[p]) / den
    return dict(gross=gross, funding=fpnl, turnover=turn, gexp=gexp)


def vol_scale(book, target=0.20, cap=3.0):
    r = pd.Series(book["gross"] + book["funding"])
    rv = r.rolling(60, min_periods=40).std().shift(1) * np.sqrt(ANN)
    lev = (target / rv).clip(upper=cap).fillna(0.0).values
    return lev


def net_returns(book, rt_bps, rf, tbill_on_idle=False):
    fee = rt_bps / 2 / 1e4
    net = book["gross"] + book["funding"] - book["turnover"] * fee
    if tbill_on_idle:
        idle = np.clip(1.0 - book["gexp"], 0.0, None)
        net = net + idle * rf
    return net


# ------------------------------------------------------------------ metrics
def perf(net, rf, btc):
    n = len(net)
    eq = np.cumprod(1 + net)
    yrs = n / ANN
    cagr = eq[-1] ** (1 / yrs) - 1 if eq[-1] > 0 else -1.0
    ex = net - rf
    sh = ex.mean() / ex.std() * np.sqrt(ANN) if ex.std() > 0 else np.nan
    dd = float((eq / np.maximum.accumulate(eq) - 1).min())
    bex = btc - rf
    bsh = bex.mean() / bex.std() * np.sqrt(ANN)
    X = np.column_stack([np.ones(n), bex])
    coef = np.linalg.lstsq(X, ex, rcond=None)[0]
    tb = np.prod(1 + rf) ** (1 / yrs) - 1
    btc_cagr = np.prod(1 + btc) ** (1 / yrs) - 1
    return dict(cagr=float(cagr), excess_tbill=float(cagr - tb), sharpe=float(sh), alpha=float(coef[0] * ANN),
                beta=float(coef[1]), sharpe_diff=float(sh - bsh), maxdd=dd,
                calmar=float(cagr / abs(dd)) if dd < 0 else None, btc_sharpe=float(bsh),
                btc_cagr=float(btc_cagr), tbill_cagr=float(tb), n=int(n))


def boot(net, rf, btc, nboot=NBOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(net)
    k = int(np.ceil(n / BLOCK))
    sh, sd, al = np.empty(nboot), np.empty(nboot), np.empty(nboot)
    for i in range(nboot):
        st = rng.integers(0, n - BLOCK + 1, size=k)
        ix = (st[:, None] + np.arange(BLOCK)[None, :]).ravel()[:n]
        ex = net[ix] - rf[ix]
        bex = btc[ix] - rf[ix]
        s = ex.mean() / ex.std() * np.sqrt(ANN)
        bs = bex.mean() / bex.std() * np.sqrt(ANN)
        X = np.column_stack([np.ones(n), bex])
        c = np.linalg.lstsq(X, ex, rcond=None)[0]
        sh[i], sd[i], al[i] = s, s - bs, c[0] * ANN
    q = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
    return dict(sharpe_ci=q(sh), sharpe_diff_ci=q(sd), alpha_ci=q(al))


def yearly(net, dates, btc):
    out = {}
    for y in sorted(set(dates.year)):
        m = dates.year == y
        out[int(y)] = dict(ret=round(float(np.prod(1 + net[m]) - 1), 4),
                           btc=round(float(np.prod(1 + btc[m]) - 1), 4))
    return out


# ------------------------------------------------------------------ driver
def sl(dates, a, b):
    return (dates >= a) & (dates <= b)


def summarize(book, dates, rf, btc, rt, tbill_idle, with_boot=True):
    net = net_returns(book, rt, rf, tbill_idle)
    m = sl(dates, *OOS)
    p = perf(net[m], rf[m], btc[m])
    if with_boot:
        p.update(boot(net[m], rf[m], btc[m]))
    b = {k: v[m] for k, v in book.items()}
    yrs = m.sum() / ANN
    p["turnover_ann"] = float(b["turnover"].sum() / yrs)
    p["funding_ann"] = float(b["funding"].sum() / yrs)
    p["gross_price_ann"] = float(b["gross"].sum() / yrs)
    p["cost_ann"] = float(b["turnover"].sum() * (rt / 2 / 1e4) / yrs)
    p["avg_gross_exposure"] = float(b["gexp"].mean())
    g = (b["gross"] + b["funding"]).mean()
    tt = b["turnover"].mean()
    p["breakeven_rt_bps"] = float(2 * g / tt * 1e4) if tt > 0 else None
    p["yearly"] = yearly(net[m], dates[m], btc[m])
    p["net_20"] = None
    return p, net


def main():
    syms, dates, P, rf_s = load_panel()
    rf = rf_s.values
    active = active_at_close(P)
    cs, vol = cs_signals(P)
    alpha, beta = btc_residual(P, syms)
    ts = tsmom_signals(P)
    btc_idx = syms.index("BTCUSDT")
    R = {m: period_returns(P, m) for m in ("open", "close")}
    lag = {"open": 1, "close": 2}
    # BTC buy and hold benchmark: close-to-close BTC perp price return (no funding)
    btc_ret = R["close"][0][:, btc_idx]
    is_m = sl(dates, *IS)

    n_active = active.sum(axis=1)
    uni = dict(n_syms=len(syms), syms=syms,
               active_is_mean=float(n_active[is_m].mean()),
               active_oos_mean=float(n_active[sl(dates, *OOS)].mean()),
               oos_days=int(sl(dates, *OOS).sum()))
    # funding coverage gaps while traded
    traded = (P["V"].notna() & (P["V"] > 0))
    miss = (traded & P["FC"].isna())
    uni["funding_missing_traded_days"] = {s: int(miss[s].sum()) for s in syms if miss[s].sum() > 0}

    results = {"universe": uni, "A": {}, "B": {}, "C": {}}
    books = {}

    def flags_for(rebal):
        if rebal == "daily":
            return np.ones(len(dates), bool)
        return np.array([d.dayofweek == 6 for d in dates])

    # ---------------- Test A
    for signame, sig in cs.items():
        for rebal in ("weekly", "daily"):
            for weighting in ("ew", "iv"):
                W = targets_cs(sig, active, vol, dates, rebal, weighting)
                for ex in ("open", "close"):
                    ret, fund, _, alive = R[ex]
                    bk = run_book(W, lag[ex], ret, fund, alive, flags_for(rebal))
                    key = f"{signame}|{rebal}|{weighting}|{ex}"
                    books[("A", key)] = bk
                    net10 = net_returns(bk, 10, rf)
                    pis = perf(net10[is_m], rf[is_m], btc_ret[is_m])
                    results["A"][key] = dict(is_sharpe=pis["sharpe"], is_cagr=pis["cagr"])
    # ---------------- Test B
    for rebal in ("weekly", "daily"):
        for weighting in ("ew", "iv"):
            for hedge in (True, False):
                W = targets_cs(alpha, active, vol, dates, rebal, weighting,
                               beta=beta if hedge else None, btc_idx=btc_idx)
                for ex in ("open", "close"):
                    ret, fund, _, alive = R[ex]
                    bk = run_book(W, lag[ex], ret, fund, alive, flags_for(rebal))
                    key = f"resid30|{'betaN' if hedge else 'dollarN'}|{rebal}|{weighting}|{ex}"
                    books[("B", key)] = bk
                    net10 = net_returns(bk, 10, rf)
                    pis = perf(net10[is_m], rf[is_m], btc_ret[is_m])
                    results["B"][key] = dict(is_sharpe=pis["sharpe"], is_cagr=pis["cagr"])
    # ---------------- Test C
    for signame, sig in ts.items():
        for mode in ("short", "cash"):
            W0 = targets_tsmom(sig, active, vol, mode)
            for ex in ("open", "close"):
                ret, fund, _, alive = R[ex]
                base = run_book(W0, lag[ex], ret, fund, alive, np.ones(len(dates), bool))
                lev = vol_scale(base)
                bk = run_book(W0 * lev[:, None], lag[ex], ret, fund, alive, np.ones(len(dates), bool))
                bk["lev"] = lev
                key = f"{signame}|{mode}|{ex}"
                books[("C", key)] = bk
                idle = mode == "cash"
                net10 = net_returns(bk, 10, rf, idle)
                pis = perf(net10[is_m], rf[is_m], btc_ret[is_m])
                results["C"][key] = dict(is_sharpe=pis["sharpe"], is_cagr=pis["cagr"])
                # unscaled version too
                buku = base
                netu = net_returns(buku, 10, rf, idle)
                results["C"][key]["is_sharpe_unscaled"] = perf(netu[is_m], rf[is_m], btc_ret[is_m])["sharpe"]

    # ---------------- selection + OOS detail
    detail = {}
    for test in ("A", "B", "C"):
        pool = results[test]
        if test == "B":
            cand = {k: v for k, v in pool.items() if "betaN" in k}
        else:
            cand = pool
        best = max(cand, key=lambda k: cand[k]["is_sharpe"])
        detail[test] = {"selected": best}
        for key in pool:
            bk = books[(test, key)]
            idle = test == "C" and "|cash|" in key
            for rt in (10, 20):
                p, net = summarize(bk, dates, rf, btc_ret, rt, idle, with_boot=(rt == 10))
                pool[key][f"oos_{rt}"] = p
            pool[key]["oos_0"] = summarize(bk, dates, rf, btc_ret, 0, idle, with_boot=False)[0]
    results["selected"] = {t: detail[t]["selected"] for t in detail}

    # benchmarks
    m = sl(dates, *OOS)
    results["bench"] = dict(btc=perf(btc_ret[m], rf[m], btc_ret[m]),
                            btc_is=perf(btc_ret[is_m], rf[is_m], btc_ret[is_m]),
                            btc_yearly=yearly(btc_ret[m], dates[m], btc_ret[m]))
    # BTC perp buy-and-hold net of funding (long pays funding)
    fb = R["close"][1][:, btc_idx]
    results["bench"]["btc_net_funding"] = perf((btc_ret - fb)[m], rf[m], btc_ret[m])

    # ---------------- placebo for CS variants positive OOS at 10bps (and selected)
    plac = {}
    pos = [("A", k) for k, v in results["A"].items() if v["oos_10"]["cagr"] > 0]
    pos += [("B", k) for k, v in results["B"].items() if v["oos_10"]["cagr"] > 0 and "betaN" in k]
    selA = ("A", results["selected"]["A"]); selB = ("B", results["selected"]["B"])
    for s_ in (selA, selB):
        if s_ not in pos:
            pos.append(s_)
    for test, key in pos:
        parts = key.split("|")
        if test == "A":
            signame, rebal, weighting, ex = parts
            sig = cs[signame]
            hedge = False
        else:
            _, _, rebal, weighting, ex = parts
            sig = alpha
            hedge = True
        ret, fund, _, alive = R[ex]
        actual = results[test][key]["oos_10"]["sharpe"]
        sims = []
        for i in range(200):
            W = targets_cs(sig, active, vol, dates, rebal, weighting,
                           beta=beta if hedge else None, btc_idx=btc_idx, seed=10_000 + i)
            bk = run_book(W, lag[ex], ret, fund, alive, flags_for(rebal))
            net = net_returns(bk, 10, rf)
            sims.append(perf(net[m], rf[m], btc_ret[m])["sharpe"])
        sims = np.array(sims)
        plac[f"{test}:{key}"] = dict(actual_sharpe=actual, placebo_mean=float(sims.mean()),
                                     placebo_p95=float(np.percentile(sims, 95)),
                                     p=float((1 + (sims >= actual).sum()) / (1 + len(sims))))
        print("placebo", test, key, plac[f"{test}:{key}"], flush=True)
    results["placebo"] = plac

    with open(os.path.join(DATA, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    # save daily net series for selected
    ser = {}
    for t in ("A", "B", "C"):
        key = results["selected"][t]
        bk = books[(t, key)]
        idle = t == "C" and "|cash|" in key
        ser[f"{t}:{key}"] = net_returns(bk, 10, rf, idle)
    pd.DataFrame(ser, index=dates).assign(btc=btc_ret, rf=rf).to_csv(os.path.join(DATA, "selected_daily.csv"))
    print(json.dumps(results["selected"], indent=1))
    print(json.dumps(uni, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
