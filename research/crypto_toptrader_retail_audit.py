#!/usr/bin/env python3
"""Ruthless deep audit of the top-trader-minus-retail positioning sleeve (S3b from d176738).

Zero new downloads: reuses data/spl116 (survivorship-free Binance USDT-M panel) and data/spl119
(daily metrics). Tries to break S3b: exact reproduction, untouched Dec 2026 forward window, formula
forensics, concentration / survivorship / non-crypto exclusions, mega-cap and US-venue liquidity,
high costs and turnover-reduction rules, timing / look-ahead checks.

Rerun: OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_toptrader_retail_audit.py
"""
import os, sys, json, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import crypto_oi_positioning_basis_falsification as S  # noqa: E402

D123 = os.path.join(ROOT, "data", "spl123")
OOS = ("2023-01-01", "2026-11-30")
ANN = 365.0

TRADFI = ["AAOIUSDT", "AAPLUSDT", "AMDUSDT", "BZUSDT", "CBRSUSDT", "CLUSDT", "COINUSDT", "CRCLUSDT", "CRWVUSDT",
          "DRAMUSDT", "EWYUSDT", "GOOGLUSDT", "HOODUSDT", "INTCUSDT", "INTWUSDT", "KORUUSDT", "LITEUSDT", "METAUSDT",
          "MINIMAXUSDT", "MRVLUSDT", "MSTRUSDT", "MUUSDT", "MUUUSDT", "MVLLUSDT", "NATGASUSDT", "NBISUSDT", "NVDAUSDT",
          "PAXGUSDT", "QQQUSDT", "SAMSUNGUSDT", "SKHYNIXUSDT", "SKHYUSDT", "SNDKUSDT", "SNXXUSDT", "SOXLUSDT", "SOXSUSDT",
          "SPCXUSDT", "SPYUSDT", "SQQQUSDT", "TSLAUSDT", "TQQQUSDT", "XAGUSDT", "XAUUSDT", "ZHIPUUSDT"]
CHINESE = ["币安人生USDT", "龙虾USDT"]
MAJORS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT",
          "DOTUSDT", "UNIUSDT", "AAVEUSDT", "SUIUSDT", "NEARUSDT", "ARBUSDT", "OPUSDT", "APTUSDT", "ATOMUSDT", "FILUSDT",
          "BNBUSDT", "TRXUSDT", "XLMUSDT", "ETCUSDT", "HBARUSDT", "ICPUSDT", "INJUSDT", "ALGOUSDT", "TONUSDT", "SHIBUSDT",
          "1000SHIBUSDT", "POLUSDT", "MATICUSDT", "TIAUSDT", "SEIUSDT", "RENDERUSDT", "STXUSDT", "IMXUSDT", "LDOUSDT",
          "CRVUSDT", "MKRUSDT", "ENAUSDT", "WLDUSDT", "JUPUSDT", "ONDOUSDT", "TAOUSDT", "HYPEUSDT", "FETUSDT"]


def liquid_mask(U, univ):
    dates, syms = U.dates, U.syms
    inu = np.array([s in set(univ) for s in syms])
    act, Lq = U.active, U.liq30.values
    liq = np.zeros_like(act)
    for t in range(len(dates)):
        ok = act[t] & np.isfinite(Lq[t]) & inu
        idx = np.where(ok)[0]
        liq[t, idx[np.argsort(-Lq[t, idx], kind="mergesort")][:40]] = True
        liq[t, idx[Lq[t, idx] >= 50e6]] = True
    return pd.DataFrame(liq, index=dates, columns=syms), inu


def topk_mask(U, base, inu, k):
    act, Lq = U.active, U.liq30.values
    out = np.zeros_like(base)
    for t in range(base.shape[0]):
        ok = act[t] & np.isfinite(Lq[t]) & inu
        idx = np.where(ok)[0]
        out[t, idx[np.argsort(-Lq[t, idx], kind="mergesort")][:k]] = True
    return out & base


def hysteresis_weights(score, mask, enter=0.15, exit_=0.30):
    """Enter long when in top `enter` of the cross-section, keep while in top `exit_`; mirror for shorts.
    Equal weight within each side, 0.5 gross per side (side gross scaled down only if a side is empty)."""
    Sv = score.where(mask).values
    T, N = Sv.shape
    W = np.zeros((T, N))
    pos = np.zeros(N, int)
    for t in range(T):
        s = Sv[t]
        ok = np.isfinite(s)
        n = ok.sum()
        if n < 10:
            pos[:] = 0
            continue
        pct = np.full(N, np.nan)
        r = pd.Series(s[ok]).rank(method="average").values  # 1 = lowest
        pct[ok] = (r - 0.5) / n
        new = np.zeros(N, int)
        for j in range(N):
            if not ok[j]:
                continue
            if pos[j] == 1 and pct[j] >= 1 - exit_:
                new[j] = 1
            elif pos[j] == -1 and pct[j] <= exit_:
                new[j] = -1
        for j in range(N):
            if ok[j] and new[j] == 0:
                if pct[j] >= 1 - enter:
                    new[j] = 1
                elif pct[j] <= enter:
                    new[j] = -1
        pos = new
        nl, ns = (pos == 1).sum(), (pos == -1).sum()
        if nl:
            W[t, pos == 1] = 0.5 / nl
        if ns:
            W[t, pos == -1] = -0.5 / ns
    return W


def win(dates, a, b):
    return (dates >= a) & (dates <= b)


def perf(U, net, a, b, boot=True):
    dates = U.dates
    m = win(dates, a, b)
    x = net[m]
    rf = U.rf.values[m]
    import crypto_xs_funding_full_universe_audit as A
    out = dict(days=int(m.sum()), total=float(np.prod(1 + x) - 1), cagr=A.cagr(x),
               vol=float(np.std(x) * np.sqrt(ANN)), sharpe=A.sharpe(x, rf), maxdd=A.maxdd(x),
               win_rate=float((x > 0).mean()) if len(x) else np.nan)
    if boot and len(x) > 60:
        out["sharpe_ci"] = A.boot_ci(x, rf)
    p, t = S.nw_p(x - rf)
    out["nw_t"] = t
    yrs = {}
    dd = dates[m]
    for y in sorted(set(dd.year)):
        yrs[int(y)] = float(np.prod(1 + x[dd.year == y]) - 1)
    out["yearly"] = yrs
    return out


def r(x, k=4):
    if isinstance(x, dict):
        return {kk: r(v, k) for kk, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r(v, k) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), k)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def main():
    t0 = time.time()
    os.makedirs(D123, exist_ok=True)
    A, U = S.load_panel()
    dates, syms = U.dates, U.syms
    si = {s: i for i, s in enumerate(syms)}
    univ = open(os.path.join(ROOT, "data", "spl119", "universe.txt")).read().split()
    M, inu = liquid_mask(U, univ)
    liq = M.values
    Mt = pd.read_parquet(os.path.join(ROOT, "data", "spl119", "metrics_daily.parquet"))
    Mt["day"] = pd.to_datetime(Mt.day)
    tt = S.wide(Mt, "e_sum_toptrader_long_short_ratio", dates, syms, "day")
    tc = S.wide(Mt, "e_count_toptrader_long_short_ratio", dates, syms, "day")
    rt = S.wide(Mt, "e_count_long_short_ratio", dates, syms, "day")
    lt, lc, lr = np.log(tt.where(tt > 0)), np.log(tc.where(tc > 0)), np.log(rt.where(rt > 0))
    base_sig = S.xs_z(lt - lr, M)
    flags = np.ones(len(dates), bool)
    pr1, pr4 = U.periods[1], U.periods[4]
    res = {}

    def book(W, lag=1):
        pr = U.periods[lag]
        return A.run_book(W, pr["lag"], pr["ret"], pr["fund"], pr["alive"], flags)

    def quint(sig, mask=M, wt="ew"):
        return S.build_weights(U, sig, mask, 1, wt)

    # ------------------------------------------------------------------ 1. reproduction
    W0 = quint(base_sig)
    bk0 = book(W0)
    net10 = A.net_flat(bk0, 10)
    repro = perf(U, net10, *OOS)
    repro["sharpe_4bps"] = perf(U, A.net_flat(bk0, 4), *OOS, boot=False)["sharpe"]
    repro["sharpe_16bps"] = perf(U, A.net_flat(bk0, 16), *OOS, boot=False)["sharpe"]
    repro["sharpe_4h"] = perf(U, A.net_flat(book(W0, 4), 10), *OOS, boot=False)["sharpe"]
    m = win(dates, *OOS)
    mmd0 = win(dates, "2026-12-01", "2026-12-25")
    yrs = m.sum() / ANN
    repro["attrib"] = dict(price=float(bk0["gross"][m].sum() / yrs), funding=float(bk0["funding"][m].sum() / yrs),
                           turnover_per_day=float(bk0["turnover"][m].mean()), gexp=float(bk0["gexp"][m].mean()))
    res["reproduction"] = repro
    print("repro", r(repro), flush=True)

    # ------------------------------------------------------------------ forward December 2026
    # period p covers [01:00 UTC day p, 01:00 UTC day p+1). Last complete +1h period is 2026-12-26
    # (the 01:00 UTC 2026-12-27 mark exists for only ~370 symbols and nothing exists for 2026-12-28).
    fwd = {}
    for a, b, lab in (("2026-12-01", "2026-12-26", "dec01_26_complete_1h_periods"),
                      ("2026-12-01", "2026-12-25", "dec01_25"),
                      ("2026-11-01", "2026-11-30", "nov2026_reference")):
        mm = win(dates, a, b)
        price = bk0["gross"]
        cost = bk0["turnover"] * 10 / 2 / 1e4
        fund = bk0["funding"]
        netp = price - cost
        row = dict(days=int(mm.sum()), price_only_net10_total=float(np.prod(1 + netp[mm]) - 1),
                   price_gross_total=float(np.prod(1 + price[mm]) - 1),
                   with_funding_net10_total=float(np.prod(1 + (price + fund - cost)[mm]) - 1),
                   win_rate=float((netp[mm] > 0).mean()), maxdd=A.maxdd(netp[mm]),
                   sharpe_ann=A.sharpe(netp[mm], U.rf.values[mm]),
                   avg_gexp=float(bk0["gexp"][mm].mean()), turnover_per_day=float(bk0["turnover"][mm].mean()),
                   cost_total=float(cost[mm].sum()), funding_total=float(fund[mm].sum()))
        for fb in (-10, -5, 5, 10):
            adj = netp + fb / 1e4 * bk0["gexp"]
            row[f"funding_{fb:+d}bps_per_day_total"] = float(np.prod(1 + adj[mm]) - 1)
        row["daily_net10"] = {str(d.date()): float(v) for d, v in zip(dates[mm], netp[mm])}
        fwd[lab] = row
    # partial Dec 27: 01:00 -> 08:00 UTC, only symbols with marks
    mk1, mk8 = U.marks[1], U.marks[8]
    d27, d27b = pd.Timestamp("2026-12-27"), pd.Timestamp("2026-12-27")
    p1 = mk1.loc[d27].values
    p8 = mk8.loc[d27b].values
    part = p8 / p1 - 1
    held = bk0["hw"][list(dates).index(pd.Timestamp("2026-12-26"))]  # position held over period Dec 26
    # position for period starting Dec 27 01:00 is decided by signal of Dec 26
    Wsig = W0[list(dates).index(pd.Timestamp("2026-12-26"))]
    okp = np.isfinite(part)
    fwd["dec27_partial_01_to_08utc"] = dict(
        symbols_with_marks=int(okp.sum()), held_names=int((Wsig != 0).sum()),
        held_names_with_marks=int(((Wsig != 0) & okp).sum()),
        gross_price_7h=float(np.nansum(np.where(okp, Wsig * part, 0.0))),
        note="hourly archive for 2026-12-27 stops at 08:00 UTC and covers ~370 symbols; not a full day")
    # coverage of the 01:00 Dec 27 exit mark for held names
    p26 = list(dates).index(pd.Timestamp("2026-12-26"))
    h26 = bk0["hw"][p26]
    endmark = mk1.loc[pd.Timestamp("2026-12-27")].values
    fwd["dec26_period_exit_mark_coverage"] = dict(held=int((h26 != 0).sum()), held_missing_exit_mark=int(((h26 != 0) & ~np.isfinite(endmark)).sum()))
    res["forward_december"] = fwd
    print("fwd", r({k: {kk: vv for kk, vv in v.items() if kk != "daily_net10"} for k, v in fwd.items()}), flush=True)

    # ------------------------------------------------------------------ 2. formula forensics
    oosm = win(dates, *OOS)
    dist = {}
    for nm, X in (("sum_toptrader_long_short_ratio", tt), ("count_toptrader_long_short_ratio", tc),
                  ("count_long_short_ratio_retail", rt), ("log_sum_top_minus_log_retail", lt - lr),
                  ("log_count_top_minus_log_retail", lc - lr)):
        v = X[oosm].where(M[oosm]).values.ravel()
        v = v[np.isfinite(v)]
        s = pd.Series(v)
        dist[nm] = dict(n=int(len(v)), mean=float(s.mean()), std=float(s.std()), skew=float(s.skew()),
                        kurt=float(s.kurt()), min=float(s.min()), p01=float(s.quantile(.01)), p50=float(s.median()),
                        p99=float(s.quantile(.99)), max=float(s.max()), share_gt_5=float((s > 5).mean()),
                        share_gt_10=float((s > 10).mean()))
    # per-coin time-series persistence and cross-sectional dispersion
    res["distributions_oos_liquid"] = dist
    xs_disp = {}
    for nm, X in (("log_sum_top", lt), ("log_count_top", lc), ("log_retail", lr)):
        xs_disp[nm] = float(X[oosm].where(M[oosm]).std(axis=1).mean())
    res["mean_cross_sectional_std_oos"] = xs_disp
    # correlation between components
    def xs_corr(Xa, Xb):
        cs = []
        for t in np.where(oosm)[0]:
            a, b = Xa.iloc[t].where(M.iloc[t]), Xb.iloc[t].where(M.iloc[t])
            ok = a.notna() & b.notna()
            if ok.sum() >= 10:
                cs.append(a[ok].rank().corr(b[ok].rank()))
        return float(np.nanmean(cs))
    res["xs_rank_corr_components"] = dict(sum_top_vs_retail=xs_corr(lt, lr), count_top_vs_retail=xs_corr(lc, lr),
                                         sum_top_vs_count_top=xs_corr(lt, lc),
                                         diff_sumtop_retail_vs_neg_retail=xs_corr(lt - lr, -lr),
                                         diff_counttop_retail_vs_neg_retail=xs_corr(lc - lr, -lr))

    def rank_xs(X):
        return X.where(M).rank(axis=1, pct=True)

    alts = {
        "orig_z_logdiff": base_sig,
        "logdiff_raw": (lt - lr),
        "rank_diff": rank_xs(tt) - rank_xs(rt),
        "zdiff_separate": S.xs_z(lt, M) - S.xs_z(lr, M),
        "ratio_sumtop_over_retail": tt / rt.where(rt > 0),
        "raw_level_diff": tt - rt,
        "follow_sum_top_alone": S.xs_z(lt, M),
        "follow_count_top_alone": S.xs_z(lc, M),
        "follow_count_top_minus_retail": S.xs_z(lc - lr, M),
        "zdiff_count_top_minus_retail": S.xs_z(lc, M) - S.xs_z(lr, M),
        "fade_retail": -S.xs_z(lr, M),
    }
    alt_res = {}
    alt_books = {}
    for nm, Sg in alts.items():
        W = quint(Sg)
        bk = book(W)
        alt_books[nm] = bk
        net = A.net_flat(bk, 10)
        st = perf(U, net, *OOS)
        mm = win(dates, "2026-12-01", "2026-12-26")
        netp = bk["gross"] - bk["turnover"] * 10 / 2 / 1e4
        st["dec_price_only_net10"] = float(np.prod(1 + netp[mm]) - 1)
        st["rank_corr_with_orig"] = xs_corr(Sg, base_sig)
        alt_res[nm] = st
        print("alt", nm, r({k: st[k] for k in ("cagr", "sharpe", "sharpe_ci", "dec_price_only_net10", "rank_corr_with_orig")}), flush=True)
    res["alternatives"] = alt_res

    # legs vs market
    RET = pd.DataFrame(pr1["ret"], index=dates, columns=syms).values
    FUND = pd.DataFrame(pr1["fund"], index=dates, columns=syms).values
    btc = si["BTCUSDT"]
    ew_mkt = np.array([np.nanmean(np.where(liq[p - 1] if p > 0 else False, RET[p], np.nan)) if p > 0 else 0.0 for p in range(len(dates))])
    btc_r = RET[:, btc]
    hw = bk0["hw"]
    legs = {}
    for side, sgn in (("long", 1), ("short", -1)):
        wl = np.where(np.sign(hw) == sgn, hw, 0.0)
        pnl = (wl * RET).sum(axis=1) - (wl * FUND).sum(axis=1)
        expo = wl.sum(axis=1)  # +0.5 long, -0.5 short
        turn_leg = np.abs(np.diff(np.vstack([np.zeros_like(wl[0]), wl]), axis=0)).sum(axis=1)
        row = {}
        for mn, mk in (("btc", btc_r), ("ew_liquid", ew_mkt)):
            ex = pnl - expo * mk
            exn = ex - turn_leg * 10 / 2 / 1e4
            x = exn[m]
            row[mn] = dict(excess_ann=float(x.mean() * ANN), sharpe=A.sharpe(x, 0 * x), total=float(np.prod(1 + x) - 1),
                           yearly={int(y): float(exn[m & (dates.year == y)].sum()) for y in range(2023, 2027)})
            md = win(dates, "2026-12-01", "2026-12-26")
            row[mn]["dec_excess_total"] = float(np.prod(1 + exn[md]) - 1)
        row["raw_leg_ann_incl_funding"] = float(pnl[m].sum() / yrs)
        row["avg_exposure"] = float(expo[m].mean())
        legs[side] = row
    legs["btc_ann_oos"] = float(btc_r[m].mean() * ANN)
    legs["ew_liquid_ann_oos"] = float(np.nanmean(ew_mkt[m]) * ANN)
    res["legs_vs_market"] = legs
    print("legs", r(legs), flush=True)

    # ------------------------------------------------------------------ 3. concentration / survivorship
    conc = {}
    x = net10[m]
    dm = dates[m]
    order = np.argsort(-x)
    logs = np.log1p(x)
    for k in (5, 10, 20):
        keep = np.ones(len(x), bool)
        keep[order[:k]] = False
        conc[f"drop_top{k}_days"] = dict(total_full=float(np.prod(1 + x) - 1), total_ex=float(np.prod(1 + x[keep]) - 1),
                                        sharpe_ex=A.sharpe(x[keep], U.rf.values[m][keep]),
                                        share_of_log_return=float(logs[order[:k]].sum() / logs.sum()),
                                        days=[str(dm[i].date()) for i in order[:k]],
                                        day_returns=[float(x[i]) for i in order[:k]])
    orderb = np.argsort(x)
    conc["worst10_days"] = dict(days=[str(dm[i].date()) for i in orderb[:10]], day_returns=[float(x[i]) for i in orderb[:10]])
    # monthly returns
    sret = pd.Series(x, index=dm)
    conc["monthly"] = {f"{a}-{b:02d}": float(v) for (a, b), v in ((1 + sret).groupby([sret.index.year, sret.index.month]).prod() - 1).items()}
    conc["share_positive_months"] = float(np.mean([v > 0 for v in conc["monthly"].values()]))
    # coin contributions (price + funding, gross of costs)
    contrib = (bk0["pc"][m] + bk0["fc"][m]).sum(axis=0)
    tot = contrib.sum()
    co = np.argsort(-contrib)
    conc["top_coin_contrib"] = [(syms[i], float(contrib[i]), float(contrib[i] / tot)) for i in co[:15]]
    conc["bottom_coin_contrib"] = [(syms[i], float(contrib[i])) for i in np.argsort(contrib)[:10]]
    conc["n_coins_traded_oos"] = int(((bk0["hw"][m] != 0).any(axis=0)).sum())
    conc["n_coins_positive"] = int((contrib > 0).sum())
    for k in (5, 10):
        drop = [syms[i] for i in co[:k]]
        Mk = M.copy()
        Mk[drop] = False
        bk = book(quint(base_sig, Mk))
        st = perf(U, A.net_flat(bk, 10), *OOS)
        mm = win(dates, "2026-12-01", "2026-12-26")
        st["dec_price_only_net10"] = float(np.prod(1 + (bk["gross"] - bk["turnover"] * 5 / 1e4)[mm]) - 1)
        st["dropped"] = drop
        conc[f"exclude_top{k}_coins_rerun"] = st
    # delisted
    dl = pd.read_csv(os.path.join(ROOT, "data", "spl116", "delisted_coins.csv"))
    dset = set(dl["symbol"])
    last_day = pd.Series({s: U.last_day[s] for s in syms})
    dead_end = set(last_day[last_day < pd.Timestamp("2026-12-20")].index)
    for lab, ds in (("exclude_delisted_csv", dset), ("exclude_any_not_trading_at_end", dead_end)):
        Mk = M.copy()
        Mk[[s for s in ds if s in Mk.columns]] = False
        bk = book(quint(base_sig, Mk))
        st = perf(U, A.net_flat(bk, 10), *OOS)
        mm = win(dates, "2026-12-01", "2026-12-26")
        st["dec_price_only_net10"] = float(np.prod(1 + (bk["gross"] - bk["turnover"] * 5 / 1e4)[mm]) - 1)
        st["excluded_in_universe"] = int(len([s for s in ds if s in set(univ)]))
        conc[lab] = st
    noncrypto = set(TRADFI) | set(CHINESE)
    Mk = M.copy()
    Mk[[s for s in noncrypto if s in Mk.columns]] = False
    bk = book(quint(base_sig, Mk))
    st = perf(U, A.net_flat(bk, 10), *OOS)
    mm = win(dates, "2026-12-01", "2026-12-26")
    st["dec_price_only_net10"] = float(np.prod(1 + (bk["gross"] - bk["turnover"] * 5 / 1e4)[mm]) - 1)
    conc["pure_crypto_only"] = st
    held_nc = np.abs(bk0["hw"])[:, [si[s] for s in noncrypto if s in si]].sum(axis=1)
    conc["noncrypto_share_of_gross_oos"] = float(held_nc[m].mean() / bk0["gexp"][m].mean())
    conc["noncrypto_pnl_share_oos"] = float(sum(contrib[si[s]] for s in noncrypto if s in si) / tot)
    conc["noncrypto_in_universe"] = sorted(s for s in noncrypto if s in set(univ))
    # autocorrelation and holding period
    Sg = base_sig.where(M)
    ac = []
    for k in (1, 2, 3, 5, 10):
        cs = []
        for t in np.where(oosm)[0]:
            if t - k < 0:
                continue
            a, b = Sg.iloc[t], Sg.iloc[t - k]
            ok = a.notna() & b.notna()
            if ok.sum() >= 10:
                cs.append(a[ok].rank().corr(b[ok].rank()))
        ac.append((k, float(np.nanmean(cs))))
    conc["signal_rank_autocorr"] = dict(ac)
    # holding spells: consecutive periods a coin is held on the same side
    H = np.sign(bk0["hw"])
    spells = []
    for j in range(H.shape[1]):
        cur, ln = 0, 0
        for p in np.where(m)[0]:
            v = H[p, j]
            if v == cur and v != 0:
                ln += 1
            else:
                if cur != 0:
                    spells.append(ln)
                cur, ln = v, (1 if v != 0 else 0)
        if cur != 0:
            spells.append(ln)
    spells = np.array(spells)
    conc["holding_spell_days"] = dict(n=int(len(spells)), mean=float(spells.mean()), median=float(np.median(spells)),
                                     p90=float(np.percentile(spells, 90)), share_1day=float((spells == 1).mean()))
    # non-crypto split: tokenised equity / commodity perps vs Chinese-ticker meme perps
    for lab, ds in (("exclude_tokenised_equity_commodity_only", set(TRADFI)), ("exclude_chinese_ticker_only", set(CHINESE))):
        Mk = M.copy()
        Mk[[s_ for s_ in ds if s_ in Mk.columns]] = False
        bk = book(quint(base_sig, Mk))
        st = perf(U, A.net_flat(bk, 10), *OOS)
        st["dec_price_only_net10"] = float(np.prod(1 + (bk["gross"] - bk["turnover"] * 5 / 1e4)[mmd0]) - 1)
        conc[lab] = st
    ncidx = [si[s_] for s_ in noncrypto if s_ in si]
    side = {}
    for sd, sgn in (("long", 1), ("short", -1)):
        side[sd] = {}
        for y in (2023, 2024, 2025, 2026, "dec"):
            mm = win(dates, "2026-12-01", "2026-12-25") if y == "dec" else (m & (dates.year == y))
            wl = np.where(np.sign(hw) == sgn, hw, 0.0)
            nc = np.where(np.sign(hw[:, ncidx]) == sgn, hw[:, ncidx], 0.0)
            side[sd][str(y)] = dict(leg_price_pnl=float((wl * RET).sum(axis=1)[mm].sum()),
                                    noncrypto_price_pnl=float((nc * RET[:, ncidx]).sum(axis=1)[mm].sum()),
                                    noncrypto_share_of_side_gross=float(np.abs(nc[mm]).sum() / max(np.abs(wl[mm]).sum(), 1e-9)))
    conc["leg_price_pnl_and_noncrypto_share"] = side
    ncy = {}
    pcf0 = bk0["pc"] + bk0["fc"]
    for y in range(2023, 2027):
        mm = m & (dates.year == y)
        ncy[str(y)] = dict(noncrypto_pnl=float(pcf0[mm][:, ncidx].sum()), total_pnl=float(pcf0[mm].sum()),
                           noncrypto_gross_share=float(np.abs(bk0["hw"][mm][:, ncidx]).sum() / np.abs(bk0["hw"][mm]).sum()))
    conc["noncrypto_by_year"] = ncy
    # pure-crypto drawdown window vs base
    Mk = M.copy()
    Mk[[s_ for s_ in noncrypto if s_ in Mk.columns]] = False
    bk = book(quint(base_sig, Mk))
    xp = pd.Series(A.net_flat(bk, 10), index=dates)[m]
    eq = (1 + xp).cumprod()
    ddp = eq / eq.cummax() - 1
    trh = ddp.idxmin()
    pkh = eq[:trh].idxmax()
    conc["pure_crypto_maxdd_window"] = dict(peak=str(pkh.date()), trough=str(trh.date()), pure_crypto=float(ddp.min()),
                                           base_same_window=float((1 + pd.Series(net10, index=dates)[pkh:trh]).prod() - 1))
    co5 = np.argsort(-contrib)[:5]
    cy = {}
    for y in range(2023, 2027):
        mm = m & (dates.year == y)
        c = (bk0["pc"][mm] + bk0["fc"][mm]).sum(axis=0)
        cy[str(y)] = dict(top5_pnl=float(c[co5].sum()), total_pnl=float(c.sum()))
    conc["top5_coins_by_year"] = cy
    conc["top5_coin_liquidity"] = {}
    for i in co5:
        held = (bk0["hw"][:, i] != 0) & m
        conc["top5_coin_liquidity"][syms[i]] = dict(days_held=int(held.sum()),
                                                   median_adv_musd=float(np.nanmedian(U.liq30[syms[i]].values[held]) / 1e6),
                                                   first_held=str(dates[held][0].date()), last_held=str(dates[held][-1].date()))
    res["concentration"] = conc
    print("conc done", round(time.time() - t0), flush=True)

    # timing / look-ahead
    tim = {}
    nd = Mt.groupby("n").size().sort_values(ascending=False).head(6)
    tim["metrics_rows_per_day_file_counts"] = {int(k): int(v) for k, v in nd.items()}
    tim["metrics_n_by_year_share_288"] = {int(y): float((g.n == 288).mean()) for y, g in Mt.groupby(Mt.day.dt.year)}
    # IC of signal formed at end of day t (metrics row t, last snapshot <= 00:00 t+1) against returns
    fwd_ret = pd.DataFrame(RET, index=dates, columns=syms)
    C = U.Pc["C"]
    day_ret = (C / C.shift(1) - 1)  # close-to-close day t (00:00 t -> 00:00 t+1), realized before execution
    ics = {}
    for lab, R, shift in (("signal_t vs same-day close-to-close return of day t", day_ret, 0),
                          ("signal_t vs traded period p=t+1 (01:00 t+1 -> 01:00 t+2)", fwd_ret, -1),
                          ("signal_t vs period p=t (01:00 t -> 01:00 t+1), partly before signal", fwd_ret, 0),
                          ("signal_t vs period p=t+2", fwd_ret, -2)):
        vals, qs = [], []
        for t in np.where(oosm)[0]:
            tp = t - shift
            if tp < 0 or tp >= len(dates):
                continue
            a, b = Sg.iloc[t], R.iloc[tp]
            ok = a.notna() & b.notna() & M.iloc[t]
            if ok.sum() < 10:
                continue
            vals.append(a[ok].rank().corr(b[ok].rank()))
            q = max(1, ok.sum() // 5)
            o = a[ok].sort_values()
            qs.append(b[ok][o.index[-q:]].mean() - b[ok][o.index[:q]].mean())
        vals = np.array(vals)
        ics[lab] = dict(mean_ic=float(vals.mean()), t=float(vals.mean() / vals.std() * np.sqrt(len(vals))),
                        quintile_spread_bp=float(np.mean(qs) * 1e4))
    tim["ic"] = ics
    # manual reconstruction
    Wm = pd.DataFrame(W0, index=dates, columns=syms)
    tim["manual_shift1_price_ann"] = float((Wm.shift(1) * fwd_ret).sum(axis=1)[m].mean() * ANN)
    tim["manual_shift0_price_ann"] = float((Wm * fwd_ret).sum(axis=1)[m].mean() * ANN)
    tim["book_price_ann"] = float(bk0["gross"][m].mean() * ANN)
    # extra delay already known; add execution at +0h (00:00, i.e. at the signal snapshot) for contrast
    res["timing"] = tim
    print("timing", r(tim), flush=True)

    # ------------------------------------------------------------------ 4. liquidity
    liqr = {}
    base_arr = liq
    subsets = {
        "top30_adv": topk_mask(U, base_arr, inu, 30),
        "top20_adv": topk_mask(U, base_arr, inu, 20),
        "adv_ge_100m": base_arr & (U.liq30.values >= 100e6),
        "adv_ge_250m": base_arr & (U.liq30.values >= 250e6),
    }
    maj = np.array([s in set(MAJORS) for s in syms])
    subsets["majors_us_venue_list"] = base_arr & maj[None, :]
    for nm, mk in subsets.items():
        Mk = pd.DataFrame(mk, index=dates, columns=syms)
        # signal z-scored within the restricted cross-section as well as using full-universe z (rank identical up to winsor)
        Sg2 = S.xs_z(lt - lr, Mk)
        W = quint(Sg2, Mk)
        bk = book(W)
        net = A.net_flat(bk, 10)
        st = perf(U, net, *OOS)
        st["sharpe_20bps"] = perf(U, A.net_flat(bk, 20), *OOS, boot=False)["sharpe"]
        st["avg_names"] = float(Mk[oosm].sum(axis=1).mean())
        st["turnover_per_day"] = float(bk["turnover"][m].mean())
        mmd = win(dates, "2026-12-01", "2026-12-26")
        st["dec_price_only_net10"] = float(np.prod(1 + (bk["gross"] - bk["turnover"] * 5 / 1e4)[mmd]) - 1)
        st["avg_names_dec"] = float(Mk[mmd].sum(axis=1).mean())
        liqr[nm] = st
        print("liq", nm, r({k: st[k] for k in ("cagr", "sharpe", "sharpe_ci", "avg_names", "yearly", "dec_price_only_net10")}), flush=True)
    # where does the P&L come from by liquidity tier: contribution of names by trailing ADV rank
    Lq = U.liq30.values
    tier_pnl = {"rank<=10": 0.0, "rank11-20": 0.0, "rank21-30": 0.0, "rank31-40": 0.0, "rank>40": 0.0}
    tier_gross = {k: 0.0 for k in tier_pnl}
    pcf = bk0["pc"] + bk0["fc"]
    for p in np.where(m)[0]:
        t = p - 1
        ok = np.where(U.active[t] & np.isfinite(Lq[t]))[0]
        rk = np.full(len(syms), 10**6)
        o = ok[np.argsort(-Lq[t, ok], kind="mergesort")]
        rk[o] = np.arange(1, len(o) + 1)
        for j in np.where(hw[p] != 0)[0]:
            k = "rank<=10" if rk[j] <= 10 else "rank11-20" if rk[j] <= 20 else "rank21-30" if rk[j] <= 30 else "rank31-40" if rk[j] <= 40 else "rank>40"
            tier_pnl[k] += pcf[p, j]
            tier_gross[k] += abs(hw[p, j])
    T20 = pd.DataFrame(subsets["top20_adv"], index=dates, columns=syms)
    ncset = set(TRADFI) | set(CHINESE)
    liqr["top20_noncrypto_share_of_names_by_year"] = {str(y): float(T20[oos_y][[s_ for s_ in ncset if s_ in T20.columns]].values.sum() / T20[oos_y].values.sum())
                                                     for y in range(2023, 2027) for oos_y in [m & (dates.year == y)]}
    b20 = book(quint(S.xs_z(lt - lr, T20), T20))
    con20 = (b20["pc"][m] + b20["fc"][m]).sum(axis=0)
    o20 = np.argsort(-con20)
    liqr["top20_top_coin_contrib"] = [(syms[i], float(con20[i] / con20.sum()), syms[i] in ncset) for i in o20[:10]]
    for k in (3, 5):
        Mk = T20.copy()
        Mk[[syms[i] for i in o20[:k]]] = False
        st = perf(U, A.net_flat(book(quint(S.xs_z(lt - lr, Mk), Mk)), 10), *OOS)
        st["dropped"] = [syms[i] for i in o20[:k]]
        liqr[f"top20_exclude_top{k}_coins_rerun"] = st
    Mk = T20.copy()
    Mk[[s_ for s_ in ncset if s_ in Mk.columns]] = False
    liqr["top20_exclude_noncrypto"] = perf(U, A.net_flat(book(quint(S.xs_z(lt - lr, Mk), Mk)), 10), *OOS)
    for sd, sgn in (("long", 1), ("short", -1)):
        wl = np.where(np.sign(b20["hw"]) == sgn, b20["hw"], 0.0)
        liqr[f"top20_{sd}_leg_ann"] = float((wl * RET - wl * FUND).sum(axis=1)[m].sum() / yrs)
    liqr["pnl_by_adv_rank_tier_oos"] = {k: dict(pnl_ann=float(v / yrs), share_of_gross=float(tier_gross[k] / sum(tier_gross.values()))) for k, v in tier_pnl.items()}
    res["liquidity"] = liqr
    print("liq tiers", r(liqr["pnl_by_adv_rank_tier_oos"]), flush=True)

    # ------------------------------------------------------------------ 5. costs and turnover reduction
    cost = {}
    variants = {"baseline_quintile_ew": W0,
                "hysteresis_15_30_ew": hysteresis_weights(base_sig, M, 0.15, 0.30),
                "hysteresis_20_40_ew": hysteresis_weights(base_sig, M, 0.20, 0.40),
                "quintile_invvol_5pct_cap": quint(base_sig, M, "iv"),
                "hold3_quintile_ew": S.build_weights(U, base_sig, M, 3, "ew")}
    variants["hysteresis_15_30_invvol"] = None
    for nm, W in variants.items():
        if W is None:
            continue
        bk = book(W)
        row = dict(turnover_per_day=float(bk["turnover"][m].mean()), gexp=float(bk["gexp"][m].mean()))
        for c in (10, 20, 30, 40):
            st = perf(U, A.net_flat(bk, c), *OOS, boot=(c in (10, 30)))
            row[f"rt{c}"] = {k: st[k] for k in ("cagr", "sharpe", "maxdd") + (("sharpe_ci",) if "sharpe_ci" in st else ())}
        mmd = win(dates, "2026-12-01", "2026-12-26")
        row["dec_price_only"] = {f"rt{c}": float(np.prod(1 + (bk["gross"] - bk["turnover"] * c / 2 / 1e4)[mmd]) - 1) for c in (10, 20, 30, 40)}
        row["yearly_10bps"] = perf(U, A.net_flat(bk, 10), *OOS, boot=False)["yearly"]
        cost[nm] = row
        print("cost", nm, r(row), flush=True)
    res["costs_turnover"] = cost

    # forward window for alternatives already stored; add funding sensitivity already.
    res["runtime_s"] = round(time.time() - t0)
    json.dump(r(res, 5), open(os.path.join(D123, "results.json"), "w"), indent=1, default=float)
    print("saved", res["runtime_s"], flush=True)


if __name__ == "__main__":
    main()
