#!/usr/bin/env python3
"""Falsify US-listed commodity ETF roll-yield / contango spreads, cross-commodity TSMOM,
cross-sectional commodity momentum and a curve+trend composite on REAL Yahoo daily adjclose
total returns (zero synthetic futures-roll assumptions).

Sample 2007-2026 (inception-dependent), in-sample inception-2020, held-out OOS 2021-01-04..2026-12-24.
Costs: 5 bps per unit turnover; short legs pay 50 / 100 / 200 bps/yr borrow (primary 100);
idle cash and short-sale proceeds earn DGS3MO; long notional above equity is financed at DGS3MO.
Sharpe = excess over DGS3MO.

$0 offline study. Yahoo chart JSONs cached in data/spl127 (gitignored); DGS3MO from data/spl117.

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/commodity_carry_momentum_falsification.py
"""
from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "spl127"
OUT = D / "results.json"
ANN = 252
SEED = 20261228
N_BOOT = 2000
BLOCK = 20
IS_END = pd.Timestamp("2020-12-31")
OOS_START = pd.Timestamp("2021-01-04")
OOS_END = pd.Timestamp("2026-12-24")
USO_RULE_CHANGE = pd.Timestamp("2020-04-21")  # USO began spreading holdings across contract months

ALL = "USO USL BNO UNG UGA GLD SLV PPLT PALL CPER DBB DBA CORN WEAT SOYB CANE DBC PDBC GSG".split()
SINGLE = "USO BNO UNG UGA GLD SLV PPLT PALL CPER CORN WEAT SOYB CANE DBB DBA".split()  # 15 single / sub-sector
H = {"1m": 21, "3m": 63, "6m": 126, "12m": 252}
BORROWS = [50, 100, 200]
PRIMARY_BORROW = 100
COST_BPS = 5.0


# ------------------------------------------------------------------ data
def yahoo(t):
    d = json.loads(gzip.open(D / f"yahoo_{t}.json.gz").read())["chart"]["result"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    a = pd.Series(d["indicators"]["adjclose"][0]["adjclose"], index=idx, dtype=float)
    c = pd.Series(d["indicators"]["quote"][0]["close"], index=idx, dtype=float)
    ev = d.get("events", {})
    meta = {
        "first": str(idx[0].date()), "last": str(idx[-1].date()), "rows": int(len(idx)),
        "splits": [(str(pd.to_datetime(v["date"], unit="s").date()), f"{v['numerator']:g}:{v['denominator']:g}")
                   for v in ev.get("splits", {}).values()],
        "n_dividends": len(ev.get("dividends", {})),
        "adjclose_over_close_first": float((a / c).dropna().iloc[0]),
    }
    return a[~a.index.duplicated(keep="last")], meta


def load_prices():
    px, meta = {}, {}
    for t in ALL + ["SPY"]:
        px[t], meta[t] = yahoo(t)
    P = pd.DataFrame(px)
    cal = P["SPY"].dropna().index
    P = P.reindex(cal)
    audit = {"meta": meta, "repairs": [], "missing_after_inception": {}}
    for t in ALL:
        s = P[t].dropna()
        miss = cal[cal >= s.index[0]].difference(s.index)
        audit["missing_after_inception"][t] = int(len(miss))
    # Isolated bad prints: one-day move < -25% fully reversed the next day (price returns to prior level).
    for t in ALL:
        s = P[t]
        r = s.pct_change(fill_method=None)
        nxt = r.shift(-1)
        bad = (r < -0.25) & (nxt > 0.25) & ((s.shift(-1) / s.shift(1) - 1).abs() < 0.10)
        for dt in s.index[bad.fillna(False)]:
            i = s.index.get_loc(dt)
            audit["repairs"].append({"ticker": t, "date": str(dt.date()), "bad_close": float(s.iloc[i]),
                                     "prev_close": float(s.iloc[i - 1]), "next_close": float(s.iloc[i + 1])})
            P.loc[dt, t] = s.iloc[i - 1]  # stale print: bad-day return 0, next day accrues prev->next move
    # big moves left (sanity)
    R = P[ALL + ["SPY"]].pct_change(fill_method=None)
    audit["moves_gt_25pct_after_repair"] = {t: [(str(k.date()), round(float(v), 3)) for k, v in R[t][R[t].abs() > 0.25].items()]
                                            for t in ALL if (R[t].abs() > 0.25).any()}
    return P, audit


def load_rf(cal):
    x = pd.read_csv(ROOT / "data" / "spl117" / "DGS3MO.csv.gz", na_values=["."], index_col=0, parse_dates=True).iloc[:, 0]
    x = x.astype(float).sort_index()
    y = x.reindex(x.index.union(cal)).ffill().reindex(cal) / 100.0
    # daily accrual using ACT/365 calendar days between trading days; rate known at prior close
    dt = pd.Series(cal, index=cal).diff().dt.days.fillna(1.0)
    rf = y.shift(1).fillna(y.iloc[0]) * dt / 365.0
    return rf, y


# ------------------------------------------------------------------ stats
def sharpe(r):
    r = pd.Series(r).dropna()
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(ANN)) if sd > 0 else np.nan


def cagr(r):
    r = pd.Series(r).dropna()
    if len(r) == 0:
        return np.nan
    tot = float((1 + r).prod())
    return tot ** (ANN / len(r)) - 1 if tot > 0 else -1.0


def ann_vol(r):
    return float(pd.Series(r).std(ddof=1) * math.sqrt(ANN))


def maxdd(r):
    eq = (1 + pd.Series(r).dropna()).cumprod()
    return float((eq / eq.cummax() - 1).min())


def block_boot(x, rng, n_boot=N_BOOT, block=BLOCK):
    x = np.asarray(x, float)
    n = len(x)
    nb = int(math.ceil(n / block))
    sh = np.empty(n_boot)
    mu = np.empty(n_boot)
    for b in range(n_boot):
        st = rng.integers(0, n, size=nb)
        ii = ((st[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        s = x[ii]
        sd = s.std(ddof=1)
        sh[b] = s.mean() / sd * math.sqrt(ANN) if sd > 0 else np.nan
        mu[b] = s.mean()
    return sh, mu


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


def period_end_mask(index, freq):
    s = pd.Series(np.arange(len(index)), index=index)
    key = index.to_period("M") if freq == "M" else index.to_period("W-FRI")
    last = s.groupby(key).transform("max")
    return (s == last).values


# ------------------------------------------------------------------ simulation
def simulate(T, reb, R, rf, cost_bps=COST_BPS, borrow_bp=PRIMARY_BORROW):
    """T: target weights (fraction of equity) on decision dates, NaN elsewhere; decided at close t,
    earns returns t->t+1. Between rebalances holdings drift. Repaired bad prints are set to the prior close. rf credited on 1 - net exposure (idle cash + short proceeds),
    borrow fee on short notional, cost on turnover."""
    cols = list(R.columns)
    Tv = T.reindex(columns=cols).values
    Rv = R[cols].values
    n, k = Rv.shape
    rb = np.asarray(reb, bool)
    rfv = rf.values
    h = np.zeros(k)
    base = np.zeros(k)
    out = np.zeros(n)
    short_pnl = np.zeros(n)
    turn = 0.0
    gross_sum = 0.0
    short_sum = 0.0
    live = np.zeros(n, bool)
    started = False
    for t in range(n - 1):
        cost = 0.0
        if rb[t] and not np.all(np.isnan(Tv[t])):
            base = np.nan_to_num(Tv[t])
            started = True
        if started and rb[t] and not np.all(np.isnan(Tv[t])):
            traded = np.abs(base - h).sum()
            cost = traded * cost_bps / 1e4
            turn += traded
            h = base.copy()
        live[t + 1] = started
        rr = Rv[t + 1]
        contrib = np.where(np.isnan(rr), 0.0, h * rr)
        pnl = float(contrib.sum())
        short_pnl[t + 1] = float(contrib[h < 0].sum())
        net = float(h.sum())
        short_notional = float(-h[h < 0].sum())
        gross_sum += np.abs(h).sum()
        short_sum += short_notional
        fin = rfv[t + 1] * (1.0 - net) - short_notional * borrow_bp / 1e4 / ANN
        out[t + 1] = pnl + fin - cost
        grown = h * np.where(np.isnan(rr), 1.0, 1.0 + rr)
        denom = 1.0 + pnl
        h = grown / denom if denom > 0 else grown
    s = pd.Series(out, index=R.index)[live]
    info = {"turnover_per_yr": turn / (len(s) / ANN) if len(s) else np.nan,
            "avg_gross": gross_sum / n, "avg_short": short_sum / n}
    return s, info, pd.Series(short_pnl, index=R.index)[live]


# ------------------------------------------------------------------ weights
def pair_weights(P, R, a, b, reb, mode="dollar", cond=False, daily=False):
    """Long a / short b. dollar: +1/-1. beta: +1 / -beta (trailing 252d beta of a on b, causal).
    cond: hold only if trailing 60d cumulative (a - b) return > 0 at decision close."""
    idx = P.index
    W = pd.DataFrame(np.nan, index=idx, columns=ALL)
    spread60 = (P[a] / P[a].shift(60)) - (P[b] / P[b].shift(60))
    if mode == "beta":
        cov = R[a].rolling(252, min_periods=120).cov(R[b])
        var = R[b].rolling(252, min_periods=120).var()
        beta = (cov / var).clip(0.0, 3.0)
    mask = np.ones(len(idx), bool) if daily else reb
    for i in np.where(mask)[0]:
        if np.isnan(P[a].iloc[i]) or np.isnan(P[b].iloc[i]):
            continue
        hb = 1.0
        if mode == "beta":
            if np.isnan(beta.iloc[i]):
                continue
            hb = float(beta.iloc[i])
        on = True
        if cond:
            if np.isnan(spread60.iloc[i]):
                continue
            on = spread60.iloc[i] > 0
        w = pd.Series(0.0, index=ALL)
        if on:
            w[a] = 1.0
            w[b] = -hb
        W.iloc[i] = w
    return W


def eligible(P, i, cols, need):
    ok = []
    for c in cols:
        s = P[c].iloc[: i + 1]
        if not np.isnan(s.iloc[-1]) and s.notna().sum() > need:
            ok.append(c)
    return ok


def tsmom_weights(P, cols, reb, horizons, vol, long_only=False, exclude=()):
    cols = [c for c in cols if c not in exclude]
    sig = None
    for hz in horizons:
        past = P[cols] / P[cols].shift(hz) - 1.0
        sg = np.sign(past).where(past.notna())
        sig = sg if sig is None else sig + sg
    sig = sig / len(horizons)
    need = max(horizons) + 1
    W = pd.DataFrame(np.nan, index=P.index, columns=ALL)
    for i in np.where(reb)[0]:
        ok = [c for c in eligible(P, i, cols, need) if not np.isnan(sig[c].iloc[i]) and not np.isnan(vol[c].iloc[i])
              and vol[c].iloc[i] > 0]
        if len(ok) < 3:
            continue
        w = pd.Series(0.0, index=ALL)
        iv = 1.0 / vol.iloc[i][ok]
        s = sig.iloc[i][ok]
        if long_only:
            pos = [c for c in ok if s[c] > 0]
            if pos:
                w[pos] = iv[pos] / iv[pos].sum()
        else:
            raw = s * iv
            if raw.abs().sum() > 0:
                w[ok] = raw / raw.abs().sum() * 2.0  # gross 2 like the dollar-neutral pairs
        W.iloc[i] = w
    return W


def xs_weights(P, cols, reb, hz, weighting, vol, skip=0, exclude=(), k=3):
    cols = [c for c in cols if c not in exclude]
    score = P[cols].shift(skip) / P[cols].shift(hz) - 1.0
    W = pd.DataFrame(np.nan, index=P.index, columns=ALL)
    for i in np.where(reb)[0]:
        ok = [c for c in eligible(P, i, cols, hz + 1) if not np.isnan(score[c].iloc[i])]
        if weighting == "IV":
            ok = [c for c in ok if not np.isnan(vol[c].iloc[i]) and vol[c].iloc[i] > 0]
        if len(ok) < 2 * k + 2:
            continue
        s = score.iloc[i][ok].sort_values()
        shorts, longs = list(s.index[:k]), list(s.index[-k:])
        w = pd.Series(0.0, index=ALL)
        if weighting == "EW":
            w[longs] = 1.0 / k
            w[shorts] = -1.0 / k
        else:
            iv = 1.0 / vol.iloc[i]
            w[longs] = iv[longs] / iv[longs].sum()
            w[shorts] = -iv[shorts] / iv[shorts].sum()
        W.iloc[i] = w
    return W


def combo_weights(Wa, Wb, reb):
    """50/50 of two sleeves, re-set on rebalance dates where both are defined."""
    W = pd.DataFrame(np.nan, index=Wa.index, columns=ALL)
    for i in np.where(reb)[0]:
        a, b = Wa.iloc[i], Wb.iloc[i]
        if a.isna().all() and b.isna().all():
            continue
        W.iloc[i] = 0.5 * a.fillna(0.0) + 0.5 * b.fillna(0.0)
    return W


# ------------------------------------------------------------------ evaluation
def excess(r, rf):
    return r - rf.reindex(r.index)


def summarize(r, rf, spy, rng, boot=True):
    r = r[(r.index <= OOS_END)]
    out = {}
    for per, a, b in (("IS", r.index.min(), IS_END), ("OOS", OOS_START, OOS_END), ("FULL", r.index.min(), OOS_END)):
        x = r[(r.index >= a) & (r.index <= b)]
        if len(x) < 60:
            out[per] = None
            continue
        ex = excess(x, rf)
        d = {"start": str(x.index[0].date()), "end": str(x.index[-1].date()), "n_days": int(len(x)),
             "cagr": cagr(x), "vol": ann_vol(x), "sharpe_excess": sharpe(ex), "maxdd": maxdd(x),
             "tbill_cagr": cagr(rf.reindex(x.index))}
        j = pd.concat([x, spy], axis=1, keys=["s", "spy"], sort=True).dropna()
        d["corr_spy"] = float(j["s"].corr(j["spy"]))
        if boot:
            sh, mu = block_boot(ex.values, rng)
            d["sharpe_ci"] = [float(np.nanpercentile(sh, 2.5)), float(np.nanpercentile(sh, 97.5))]
            d["p_one_sided"] = float((mu <= 0).mean())
        out[per] = d
    o = r[r.index >= OOS_START]
    out["yearly_oos"] = {str(y): float((1 + g).prod() - 1) for y, g in o.groupby(o.index.year)}
    return out


def main():
    rng = np.random.default_rng(SEED)
    P, audit = load_prices()
    cal = P.index
    rf, yld = load_rf(cal)
    R = P[ALL + ["SPY"]].pct_change(fill_method=None)
    spy = P["SPY"].pct_change(fill_method=None)
    vol60 = R.rolling(60, min_periods=40).std() * math.sqrt(ANN)
    rebM = period_end_mask(cal, "M")
    rebW = period_end_mask(cal, "W")
    rebD = np.ones(len(cal), bool)

    sleeves = {}  # name -> (W, reb, family)

    # 1. roll-yield / contango pairs
    for a, b in (("USL", "USO"), ("DBC", "GSG"), ("PDBC", "GSG")):
        tag = f"{a}_{b}"
        sleeves[f"pair_{tag}_dollar_M"] = (pair_weights(P, R, a, b, rebM, "dollar"), rebM, "pair")
        sleeves[f"pair_{tag}_beta_M"] = (pair_weights(P, R, a, b, rebM, "beta"), rebM, "pair")
        sleeves[f"pair_{tag}_beta_daily"] = (pair_weights(P, R, a, b, rebD, "beta", daily=True), rebD, "pair")
        sleeves[f"pair_{tag}_dollar_cond60_M"] = (pair_weights(P, R, a, b, rebM, "dollar", cond=True), rebM, "pair")

    # 2. TSMOM
    for freq, reb in (("M", rebM), ("W", rebW)):
        for hz in ("1m", "3m", "6m", "12m", "multi"):
            hs = [H["1m"], H["3m"], H["12m"]] if hz == "multi" else [H[hz]]
            sleeves[f"tsmom_ls_{hz}_{freq}"] = (tsmom_weights(P, SINGLE, reb, hs, vol60), reb, "tsmom_ls")
        for hz in ("3m", "6m", "12m", "multi"):
            hs = [H["1m"], H["3m"], H["12m"]] if hz == "multi" else [H[hz]]
            sleeves[f"tsmom_lo_{hz}_{freq}"] = (tsmom_weights(P, SINGLE, reb, hs, vol60, long_only=True), reb, "tsmom_lo")

    # 3. cross-sectional momentum
    for wt in ("EW", "IV"):
        for hz in ("1m", "3m", "6m", "12m"):
            sleeves[f"xsmom_{hz}_{wt}_M"] = (xs_weights(P, SINGLE, rebM, H[hz], wt, vol60), rebM, "xsmom")
        sleeves[f"xsmom_12-1m_{wt}_M"] = (xs_weights(P, SINGLE, rebM, H["12m"], wt, vol60, skip=21), rebM, "xsmom")

    # run all at cost grid
    store, infos, shorts = {}, {}, {}
    for name, (W, reb, fam) in sleeves.items():
        for bp in BORROWS:
            r, info, sp = simulate(W, reb, R, rf, COST_BPS, bp)
            store[(name, bp)] = r
            if bp == PRIMARY_BORROW:
                infos[name] = info
                shorts[name] = sp

    # 4. composite: 50/50 IS-best roll pair (selected on IS excess Sharpe only) + monthly multi-horizon L/S TSMOM
    pair_names = [n for n, v in sleeves.items() if v[2] == "pair"]
    is_sh = {}
    for n in pair_names:
        x = store[(n, PRIMARY_BORROW)]
        x = x[x.index <= IS_END]
        is_sh[n] = sharpe(excess(x, rf))
    best_pair = max(is_sh, key=is_sh.get)
    Wp, rebp, _ = sleeves[best_pair]
    Wt = sleeves["tsmom_ls_multi_M"][0]
    reb_c = rebD if rebp is rebD else rebM
    Wc = combo_weights(Wp, Wt, reb_c)
    cname = f"combo50_{best_pair}+tsmom_ls_multi_M"
    sleeves[cname] = (Wc, reb_c, "combo")
    for bp in BORROWS:
        r, info, sp = simulate(Wc, reb_c, R, rf, COST_BPS, bp)
        store[(cname, bp)] = r
        if bp == PRIMARY_BORROW:
            infos[cname] = info
            shorts[cname] = sp
    # diagnostic composite with the classic USL/USO pair (not in BH family)
    Wd = combo_weights(sleeves["pair_USL_USO_dollar_M"][0], Wt, rebM)
    diag_combo, _, _ = simulate(Wd, rebM, R, rf, COST_BPS, PRIMARY_BORROW)

    names = list(sleeves)
    results = {}
    for n in names:
        results[n] = {"family": sleeves[n][2], **infos[n]}
        results[n]["primary_5bps_100bp"] = summarize(store[(n, PRIMARY_BORROW)], rf, spy, rng)
        for bp in (50, 200):
            results[n][f"cost_5bps_{bp}bp"] = summarize(store[(n, bp)], rf, spy, rng, boot=False)
    q = bh([results[n]["primary_5bps_100bp"]["OOS"]["p_one_sided"] for n in names])
    qi = bh([results[n]["primary_5bps_100bp"]["IS"]["p_one_sided"] if results[n]["primary_5bps_100bp"]["IS"] else 1.0
             for n in names])
    for n, a, b in zip(names, q, qi):
        results[n]["bh_q_oos"] = float(a)
        results[n]["bh_q_is"] = float(b)

    # USL/USO regime split around the April 2020 USO mandate change (gross, and primary net)
    regime = {}
    for n in [x for x in pair_names if "USL_USO" in x]:
        r = store[(n, PRIMARY_BORROW)]
        regime[n] = {}
        for lab, a, b in (("pre_Apr2020", r.index.min(), USO_RULE_CHANGE - pd.Timedelta(days=1)),
                          ("post_Apr2020", USO_RULE_CHANGE, OOS_END),
                          ("IS_to_2019", r.index.min(), pd.Timestamp("2019-12-31")),
                          ("2020", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-31")),
                          ("OOS_2021_2026", OOS_START, OOS_END)):
            x = r[(r.index >= a) & (r.index <= b)]
            if len(x) > 20:
                regime[n][lab] = {"cagr": cagr(x), "sharpe_excess": sharpe(excess(x, rf)), "vol": ann_vol(x),
                                  "maxdd": maxdd(x), "n": int(len(x))}
    # raw spread diagnostics: USL-USO, DBC-GSG, PDBC-GSG annual excess-free cumulative
    spread_years = {}
    for a, b in (("USL", "USO"), ("DBC", "GSG"), ("PDBC", "GSG")):
        s = (R[a] - R[b]).dropna()
        spread_years[f"{a}-{b}"] = {str(y): float((1 + g).prod() - 1) for y, g in s.groupby(s.index.year)}
    # contango filter on-fraction
    filt = {}
    for n in [x for x in pair_names if "cond60" in x]:
        W = sleeves[n][0]
        w = W.dropna(how="all")
        filt[n] = float((w.abs().sum(axis=1) > 0).mean())

    # buy-and-hold benchmarks
    bh_bench = {}
    for t in ALL + ["SPY"]:
        x = R[t].dropna()
        x = x[x.index <= OOS_END]
        o = x[x.index >= OOS_START]
        i_ = x[x.index <= IS_END]
        bh_bench[t] = {"start": str(x.index[0].date()), "full_cagr": cagr(x),
                       "is_cagr": cagr(i_), "oos_cagr": cagr(o), "oos_sharpe_excess": sharpe(excess(o, rf)),
                       "oos_maxdd": maxdd(o)}

    # survivors -> adversarial checks (always run the checks on the top-3 OOS sleeves too, for the report)
    survivors = [n for n in names if results[n]["primary_5bps_100bp"]["OOS"]["sharpe_ci"][0] > 0 and results[n]["bh_q_oos"] < 0.05]
    ranked = sorted(names, key=lambda n: -results[n]["primary_5bps_100bp"]["OOS"]["sharpe_excess"])
    check_list = list(dict.fromkeys(survivors + ranked[:3]))

    def rebuild(n, exclude):
        W, reb, fam = sleeves[n]
        if fam == "tsmom_ls" or fam == "tsmom_lo":
            parts = n.split("_")
            hz, freq = parts[2], parts[3]
            hs = [H["1m"], H["3m"], H["12m"]] if hz == "multi" else [H[hz]]
            return tsmom_weights(P, SINGLE, reb, hs, vol60, long_only=(fam == "tsmom_lo"), exclude=exclude), reb
        if fam == "xsmom":
            _, hz, wt, _ = n.split("_")
            skip = 21 if hz == "12-1m" else 0
            h = H["12m"] if hz == "12-1m" else H[hz]
            return xs_weights(P, SINGLE, reb, h, wt, vol60, skip=skip, exclude=exclude), reb
        return None, None

    checks = {}
    for n in check_list:
        c = {"family": sleeves[n][2]}
        # borrow break-even: Sharpe and CI
        be = {}
        for bp in (0, 50, 100, 200, 300, 400):
            W, reb, fam = sleeves[n]
            r, _, _ = simulate(W, reb, R, rf, COST_BPS, bp)
            o = excess(r[(r.index >= OOS_START) & (r.index <= OOS_END)], rf)
            sh, mu = block_boot(o.values, rng)
            be[str(bp)] = {"oos_sharpe": sharpe(o), "ci": [float(np.nanpercentile(sh, 2.5)), float(np.nanpercentile(sh, 97.5))]}
        c["borrow_sweep_oos"] = be
        # short-leg contribution OOS
        sp = shorts[n]
        sp = sp[(sp.index >= OOS_START) & (sp.index <= OOS_END)]
        c["short_leg_gross_pnl_oos_ann"] = float(sp.mean() * ANN)
        if sleeves[n][2] in ("tsmom_ls", "tsmom_lo", "xsmom"):
            drops = {"drop_UNG": ("UNG",), "drop_GLD_SLV": ("GLD", "SLV"), "drop_UNG_GLD_SLV": ("UNG", "GLD", "SLV"),
                     "drop_USO": ("USO",)}
            c["concentration"] = {}
            for lab, ex in drops.items():
                W, reb = rebuild(n, ex)
                r, _, _ = simulate(W, reb, R, rf, COST_BPS, PRIMARY_BORROW)
                o = r[(r.index >= OOS_START) & (r.index <= OOS_END)]
                oe = excess(o, rf)
                sh, mu = block_boot(oe.values, rng)
                i_ = excess(r[r.index <= IS_END], rf)
                c["concentration"][lab] = {"oos_sharpe": sharpe(oe),
                                           "ci": [float(np.nanpercentile(sh, 2.5)), float(np.nanpercentile(sh, 97.5))],
                                           "oos_cagr": cagr(o), "is_sharpe": sharpe(i_)}
            # per-ETF contribution: rerun and attribute? approximate via leave-one-out
            loo = {}
            for t in SINGLE:
                W, reb = rebuild(n, (t,))
                r, _, _ = simulate(W, reb, R, rf, COST_BPS, PRIMARY_BORROW)
                loo[t] = sharpe(excess(r[(r.index >= OOS_START) & (r.index <= OOS_END)], rf))
            c["leave_one_out_oos_sharpe"] = loo
        checks[n] = c

    out = {"audit": audit, "n_sleeves": len(names), "best_pair_by_IS": best_pair, "pair_is_sharpe": is_sh,
           "results": results, "uso_regime": regime, "spread_by_year": spread_years, "filter_on_fraction": filt,
           "buy_hold": bh_bench, "survivors": survivors, "checks": checks,
           "diag_combo_USL_USO": summarize(diag_combo, rf, spy, rng)}
    OUT.write_text(json.dumps(out, indent=1, default=float))

    print("repairs", audit["repairs"])
    print("best pair IS", best_pair, {k: round(v, 2) for k, v in is_sh.items()})
    print(f"{'sleeve':40s} {'ISsh':>6s} {'OOSsh':>6s} {'CI':>15s} {'p':>6s} {'q':>6s} {'OOScagr':>8s} {'MDD':>7s} {'corr':>5s} {'50bp':>5s} {'200bp':>5s}")
    for n in names:
        p = results[n]["primary_5bps_100bp"]
        o = p["OOS"]
        i_ = p["IS"]
        ci = o["sharpe_ci"]
        print(f"{n:40s} {i_['sharpe_excess'] if i_ else float('nan'):6.2f} {o['sharpe_excess']:6.2f} "
              f"[{ci[0]:6.2f},{ci[1]:6.2f}] {o['p_one_sided']:6.3f} {results[n]['bh_q_oos']:6.3f} "
              f"{o['cagr']*100:7.2f}% {o['maxdd']*100:6.1f}% {o['corr_spy']:5.2f} "
              f"{results[n]['cost_5bps_50bp']['OOS']['sharpe_excess']:5.2f} {results[n]['cost_5bps_200bp']['OOS']['sharpe_excess']:5.2f}"
              f"  {p['yearly_oos']}")
    print("survivors", survivors)
    print(json.dumps(regime, indent=0, default=float)[:3000])
    print("filter on", filt)
    print(json.dumps(checks, indent=0, default=float))


if __name__ == "__main__":
    main()

