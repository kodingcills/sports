#!/usr/bin/env python3
"""Falsify crypto 1-3d cross-sectional reversal, funding-conditioned BTC-residual momentum,
and 60-90d BTC-residual momentum + equal-vol composite.

Universe/data: the 51 Binance USDT perpetuals cached by the momentum/trend study in data/spl108/
(daily klines + settled funding), FRED DGS3MO in data/spl101/. Accounting (period returns, funding,
drift, costs, metrics, bootstrap) is imported unchanged from research/crypto_momentum_trend_falsification.py.
Scratch output: data/spl110/.
Rerun: OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_reversal_funding_composite_falsification.py
"""
import os, sys, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import crypto_momentum_trend_falsification as base  # noqa: E402

OUT = os.path.join(ROOT, "data", "spl110")
os.makedirs(OUT, exist_ok=True)
ANN, MIN_COINS = base.ANN, base.MIN_COINS
IS, OOS = base.IS, base.OOS
NPLACEBO = 200


def xs_z(x, act):
    """Cross-sectional z-score among active coins with finite x."""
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


def resid_cum(P, beta30, btc_idx, lb):
    """Cumulative beta-adjusted residual simple return over the trailing lb days, beta from trailing 30d."""
    r = P["C"].ffill().pct_change(fill_method=None).values
    b = r[:, btc_idx]
    T, N = r.shape
    out = np.full((T, N), np.nan)
    for t in range(max(lb, 30), T):
        bb = b[t - lb + 1: t + 1]
        rr = r[t - lb + 1: t + 1]
        if np.isnan(bb).any():
            continue
        res = rr - bb[:, None] * beta30[t][None, :]
        ok = np.isfinite(res).all(axis=0) & np.isfinite(beta30[t])
        out[t, ok] = res[:, ok].sum(axis=0)
    return out


def funding_z(P, active, win=7):
    F = P["F"]
    f7 = F.rolling(win, min_periods=max(3, win - 2)).sum().values
    T = f7.shape[0]
    return np.array([xs_z(f7[t], active[t]) for t in range(T)]), f7


# ------------------------------------------------------------------ targets
def quintile_reversal(score_long_low, act, rng=None):
    """Long bottom quintile of score, short top quintile (reversal). Gross 1.0, EW."""
    idx = np.where(act & np.isfinite(score_long_low))[0]
    n = len(idx)
    if n < MIN_COINS:
        return None
    q = max(1, n // 5)
    sc = score_long_low[idx] if rng is None else rng.random(n)
    order = idx[np.argsort(sc, kind="mergesort")]
    longs, shorts = order[:q], order[-q:]
    w = np.zeros(len(score_long_low))
    w[longs] = 0.5 / q
    w[shorts] = -0.5 / q
    return w


def filtered_momentum(mom, fz, act, rng=None):
    """Long top momentum quintile excluding coins with funding z in the top quintile (crowded longs);
    short bottom momentum quintile excluding coins with funding z in the bottom quintile (crowded shorts)."""
    idx = np.where(act & np.isfinite(mom) & np.isfinite(fz))[0]
    n = len(idx)
    if n < MIN_COINS:
        return None
    q = max(1, n // 5)
    m = mom[idx] if rng is None else rng.random(n)
    f = fz[idx] if rng is None else rng.random(n)
    om = idx[np.argsort(m, kind="mergesort")]
    of = idx[np.argsort(f, kind="mergesort")]
    crowd_short = set(of[:q]); crowd_long = set(of[-q:])
    longs = [i for i in om[::-1] if i not in crowd_long][:q]
    shorts = [i for i in om if i not in crowd_short][:q]
    if len(longs) == 0 or len(shorts) == 0:
        return None
    w = np.zeros(len(mom))
    w[longs] = 0.5 / len(longs)
    w[shorts] = -0.5 / len(shorts)
    return w


def build_targets(kind, dates, active, rebal, beta30, btc_idx, hedge, sig=None, fz=None, seed=None):
    T, N = active.shape
    W = np.zeros((T, N))
    cur = np.zeros(N)
    rng = np.random.default_rng(seed) if seed is not None else None
    for t in range(T):
        if rebal == "daily" or dates[t].dayofweek == 6:
            w = None
            if kind == "rev":
                w = quintile_reversal(sig[t], active[t], rng)
            elif kind == "mom":
                if rng is None:
                    w = base.quintile_weights(sig[t], active[t], None, "ew")
                else:
                    w = base.quintile_weights(np.where(np.isfinite(sig[t]), sig[t], np.nan), active[t], None, "ew", rng)
            elif kind == "filt":
                w = filtered_momentum(sig[t], fz[t], active[t], rng)
            if w is not None:
                if hedge:
                    bt = np.where(np.isfinite(beta30[t]), beta30[t], 1.0)
                    w = w.copy()
                    w[btc_idx] -= float(np.sum(w * bt))
                cur = w
        W[t] = cur
    return W


def flags_for(rebal, dates):
    if rebal == "daily":
        return np.ones(len(dates), bool)
    return np.array([d.dayofweek == 6 for d in dates])


def combine_books(b1, b2, lev1, lev2):
    out = {}
    for k in ("gross", "funding", "turnover", "gexp"):
        out[k] = 0.5 * lev1 * b1[k] + 0.5 * lev2 * b2[k]
    return out


def sleeve_lev(bk, target):
    r = pd.Series(bk["gross"] + bk["funding"])
    rv = r.rolling(60, min_periods=40).std().shift(1) * np.sqrt(ANN)
    return (target / rv).clip(upper=3.0).fillna(0.0).values


def main():
    syms, dates, P, rf_s = base.load_panel()
    rf = rf_s.values
    active = base.active_at_close(P)
    btc_idx = syms.index("BTCUSDT")
    R = {m: base.period_returns(P, m) for m in ("open", "close")}
    lag = {"open": 1, "close": 2}
    btc_ret = R["close"][0][:, btc_idx]
    is_m = base.sl(dates, *IS)
    oos_m = base.sl(dates, *OOS)
    C = P["C"].ffill()

    alpha30, beta30 = base.btc_residual(P, syms, 30)
    resid = {lb: resid_cum(P, beta30, btc_idx, lb) for lb in (1, 2, 3, 30, 60, 90)}
    # 60/90d residual momentum: beta estimated on the same trailing window length (min 45 obs)
    alphaL = {}
    for lb in (60, 90):
        a, b = base.btc_residual(P, syms, lb)
        alphaL[lb] = a
    fz, f7 = funding_z(P, active, 7)

    books, specs = {}, {}

    def run(test, key, kind, sig, rebal, hedge, ex, fz_=None):
        W = build_targets(kind, dates, active, rebal, beta30, btc_idx, hedge, sig=sig, fz=fz_)
        ret, fund, _, alive = R[ex]
        bk = base.run_book(W, lag[ex], ret, fund, alive, flags_for(rebal, dates))
        books[(test, key)] = bk
        specs[(test, key)] = dict(kind=kind, rebal=rebal, hedge=hedge, ex=ex)

    # ---------------- Test A: 1-3d reversal, daily rebalance
    plain = {lb: (C / C.shift(lb) - 1).values for lb in (1, 2, 3)}
    for lb in (1, 2, 3):
        for stype, sig in (("plain", plain[lb]), ("resid", resid[lb])):
            for neut in ("dollarN", "betaN"):
                for ex in ("open", "close"):
                    run("A", f"rev{lb}|{stype}|{neut}|daily|{ex}", "rev", sig, "daily", neut == "betaN", ex)

    # ---------------- Test B: funding-conditioned residual momentum
    mom = {30: alpha30, 60: alphaL[60], 90: alphaL[90]}
    combo = {}
    for lb in (30, 60, 90):
        T = len(dates)
        combo[(lb, 0.5)] = np.array([xs_z(mom[lb][t], active[t]) - 0.5 * np.nan_to_num(fz[t], nan=0.0) * np.isfinite(mom[lb][t]) for t in range(T)])
        combo[(lb, 1.0)] = np.array([xs_z(mom[lb][t], active[t]) - 1.0 * np.nan_to_num(fz[t], nan=0.0) * np.isfinite(mom[lb][t]) for t in range(T)])
        for c in (combo[(lb, 0.5)], combo[(lb, 1.0)]):
            c[~np.isfinite(mom[lb])] = np.nan
    for lb in (30, 60, 90):
        for rebal in ("daily", "weekly"):
            for ex in ("open", "close"):
                run("B", f"mom{lb}|plain|betaN|{rebal}|{ex}", "mom", mom[lb], rebal, True, ex)
                run("B", f"mom{lb}|fz0.5|betaN|{rebal}|{ex}", "mom", combo[(lb, 0.5)], rebal, True, ex)
                run("B", f"mom{lb}|fz1.0|betaN|{rebal}|{ex}", "mom", combo[(lb, 1.0)], rebal, True, ex)
                run("B", f"mom{lb}|filtCrowd|betaN|{rebal}|{ex}", "filt", mom[lb], rebal, True, ex, fz_=fz)
    # funding carry alone (diagnostic): long low funding, short high funding = reversal-style on fz
    for rebal in ("daily", "weekly"):
        for ex in ("open", "close"):
            run("F", f"carry7|betaN|{rebal}|{ex}", "rev", fz, rebal, True, ex)

    # ---------------- Test C: 60/90d residual momentum (same grid as B plain, already run) + composite later
    for lb in (60, 90):
        for neut in ("betaN", "dollarN"):
            for rebal in ("daily", "weekly"):
                for ex in ("open", "close"):
                    if neut == "betaN":
                        books[("C", f"mom{lb}|plain|betaN|{rebal}|{ex}")] = books[("B", f"mom{lb}|plain|betaN|{rebal}|{ex}")]
                        specs[("C", f"mom{lb}|plain|betaN|{rebal}|{ex}")] = specs[("B", f"mom{lb}|plain|betaN|{rebal}|{ex}")]
                    else:
                        run("C", f"mom{lb}|plain|dollarN|{rebal}|{ex}", "mom", mom[lb], rebal, False, ex)
    # 30d reference from the prior study
    for rebal in ("daily", "weekly"):
        for ex in ("open", "close"):
            books[("C", f"mom30|plain|betaN|{rebal}|{ex}")] = books[("B", f"mom30|plain|betaN|{rebal}|{ex}")]
            specs[("C", f"mom30|plain|betaN|{rebal}|{ex}")] = specs[("B", f"mom30|plain|betaN|{rebal}|{ex}")]

    results = {"A": {}, "B": {}, "C": {}, "F": {}}
    for (test, key), bk in books.items():
        net10 = base.net_returns(bk, 10, rf)
        pis = base.perf(net10[is_m], rf[is_m], btc_ret[is_m])
        results[test][key] = dict(is_sharpe=pis["sharpe"], is_cagr=pis["cagr"])

    selected = {}
    for test in ("A", "B", "C", "F"):
        pool = results[test]
        if test == "B":
            cand = {k: v for k, v in pool.items() if "|plain|" not in k}
        elif test == "C":
            cand = {k: v for k, v in pool.items() if not k.startswith("mom30")}
        else:
            cand = pool
        selected[test] = max(cand, key=lambda k: cand[k]["is_sharpe"])

    for test in results:
        for key, bk in [(k, books[(test, k)]) for k in results[test]]:
            for rt in (0, 10, 20):
                p, _ = base.summarize(bk, dates, rf, btc_ret, rt, False, with_boot=(rt == 10))
                results[test][key][f"oos_{rt}"] = p
    results["selected"] = selected

    # ---------------- composite of IS-selected A and B sleeves
    kA, kB = selected["A"], selected["B"]
    bA, bB = books[("A", kA)], books[("B", kB)]
    is_vol = lambda bk: float(np.std((bk["gross"] + bk["funding"])[is_m]) * np.sqrt(ANN))
    tgt = 0.5 * (is_vol(bA) + is_vol(bB))
    levA, levB = sleeve_lev(bA, tgt), sleeve_lev(bB, tgt)
    comp = combine_books(bA, bB, levA, levB)
    comp_info = dict(sleeveA=kA, sleeveB=kB, target_vol=tgt, is_vol_A=is_vol(bA), is_vol_B=is_vol(bB))
    for rt in (0, 10, 20):
        p, _ = base.summarize(comp, dates, rf, btc_ret, rt, False, with_boot=(rt == 10))
        comp_info[f"oos_{rt}"] = p
    netA = base.net_returns(bA, 10, rf); netB = base.net_returns(bB, 10, rf)
    comp_info["corr_A_B_oos"] = float(np.corrcoef(netA[oos_m], netB[oos_m])[0, 1])
    comp_info["corr_A_B_is"] = float(np.corrcoef(netA[is_m], netB[is_m])[0, 1])
    # unscaled 50/50 of net returns (no vol targeting) as a check
    half = {k: 0.5 * bA[k] + 0.5 * bB[k] for k in ("gross", "funding", "turnover", "gexp")}
    comp_info["oos_10_unscaled"] = base.summarize(half, dates, rf, btc_ret, 10, False, with_boot=True)[0]
    results["composite"] = comp_info

    # benchmarks
    results["bench"] = dict(btc=base.perf(btc_ret[oos_m], rf[oos_m], btc_ret[oos_m]),
                            btc_yearly=base.yearly(btc_ret[oos_m], dates[oos_m], btc_ret[oos_m]))

    # ---------------- placebo: 200 random ranks, same construction
    def placebo_for(test, key):
        sp = specs[(test, key)]
        parts = key.split("|")
        if sp["kind"] == "rev" and test == "A":
            lb = int(parts[0][3:]); sig = plain[lb] if parts[1] == "plain" else resid[lb]; fz_ = None
        elif sp["kind"] == "rev":
            sig = fz; fz_ = None
        elif sp["kind"] == "filt":
            lb = int(parts[0][3:]); sig = mom[lb]; fz_ = fz
        else:
            lb = int(parts[0][3:]); sig = mom[lb] if parts[1] == "plain" else combo[(lb, float(parts[1][2:]))]; fz_ = None
        ret, fund, _, alive = R[sp["ex"]]
        sims = []
        for i in range(NPLACEBO):
            W = build_targets(sp["kind"], dates, active, sp["rebal"], beta30, btc_idx, sp["hedge"], sig=sig, fz=fz_, seed=20_000 + i)
            bk = base.run_book(W, lag[sp["ex"]], ret, fund, alive, flags_for(sp["rebal"], dates))
            sims.append(bk)
        return sims

    plac = {}
    todo = [("A", selected["A"]), ("B", selected["B"])]
    for test in ("A", "B", "C"):
        for k, v in results[test].items():
            if v["oos_10"]["cagr"] > 0 and (test, k) not in todo and not (test == "C" and k.startswith("mom30")):
                todo.append((test, k))
    cache = {}
    for test, key in todo:
        sims = placebo_for(test, key)
        cache[(test, key)] = sims
        actual = results[test][key]["oos_10"]["sharpe"]
        sh = np.array([base.perf(base.net_returns(bk, 10, rf)[oos_m], rf[oos_m], btc_ret[oos_m])["sharpe"] for bk in sims])
        plac[f"{test}:{key}"] = dict(actual_sharpe=actual, placebo_mean=float(sh.mean()),
                                     placebo_p95=float(np.percentile(sh, 95)),
                                     p=float((1 + (sh >= actual).sum()) / (1 + len(sh))))
        print("placebo", test, key, plac[f"{test}:{key}"], flush=True)

    # composite placebo: random-rank versions of the same two sleeves, same vol targeting
    sA = cache.get(("A", kA)) or placebo_for("A", kA)
    sB = cache.get(("B", kB)) or placebo_for("B", kB)
    sh = []
    for i in range(NPLACEBO):
        cb = combine_books(sA[i], sB[i], sleeve_lev(sA[i], tgt), sleeve_lev(sB[i], tgt))
        sh.append(base.perf(base.net_returns(cb, 10, rf)[oos_m], rf[oos_m], btc_ret[oos_m])["sharpe"])
    sh = np.array(sh)
    actual = comp_info["oos_10"]["sharpe"]
    plac["composite"] = dict(actual_sharpe=actual, placebo_mean=float(sh.mean()), placebo_p95=float(np.percentile(sh, 95)),
                             p=float((1 + (sh >= actual).sum()) / (1 + len(sh))))
    print("placebo composite", plac["composite"], flush=True)
    results["placebo"] = plac

    # rank IC diagnostic: Spearman corr of trailing signal with next-period return (close mode), OOS
    ic = {}
    rc = R["close"][0]
    sigs = {"rev1_plain": plain[1], "rev3_plain": plain[3], "mom30": alpha30, "mom60": alphaL[60], "mom90": alphaL[90], "fund7z": fz}
    for name, S in sigs.items():
        vals = []
        for t in range(len(dates) - 2):
            if not oos_m[t + 1]:
                continue
            ok = active[t] & np.isfinite(S[t])
            if ok.sum() < MIN_COINS:
                continue
            a = pd.Series(S[t][ok]).rank().values
            b = pd.Series(rc[t + 1][ok]).rank().values
            if a.std() > 0 and b.std() > 0:
                vals.append(np.corrcoef(a, b)[0, 1])
        vals = np.array(vals)
        ic[name] = dict(mean_ic=float(vals.mean()), t=float(vals.mean() / vals.std() * np.sqrt(len(vals))), n=len(vals))
    results["rank_ic_oos_next_close_period"] = ic

    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    ser = {"A": base.net_returns(bA, 10, rf), "B": base.net_returns(bB, 10, rf),
           "composite": base.net_returns(comp, 10, rf), "btc": btc_ret, "rf": rf}
    pd.DataFrame(ser, index=dates).to_csv(os.path.join(OUT, "selected_daily.csv"))
    print(json.dumps(selected, indent=1))
    print(json.dumps(ic, indent=1))


if __name__ == "__main__":
    main()
