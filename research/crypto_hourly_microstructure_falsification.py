#!/usr/bin/env python3
"""Falsify intraday/hourly crypto microstructure on Binance USDT-M perpetual 1h klines.

Families (pre-registered; scored gross, 5 bps/side and 10 bps/side; primary = 10 bps/side):
  1. BTC -> altcoin hourly lead-lag (continuation / reversal, directional / BTC-hedged, residual laggards)
  2. UTC session and weekend seasonality on BTC, ETH and the alt basket
  3. Intraday cross-sectional hourly momentum / reversal (long top-5 / short bottom-5, dollar neutral)

Signal at hour t close -> executed at hour t+1 open. Price-only returns (funding not charged).
Reads data/spl133/hourly_1h_wide_delta.parquet and data/spl116/daily.parquet; writes data/spl133/results.json.
"""
import json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H1 = os.path.join(ROOT, "data/spl133/hourly_1h_wide_delta.parquet")
DAILY = os.path.join(ROOT, "data/spl116/daily.parquet")
OUTJ = os.path.join(ROOT, "data/spl133/results.json")

MAJORS = "BTC ETH SOL BNB XRP ADA DOGE AVAX LINK LTC BCH DOT UNI AAVE ATOM NEAR ARB OP SUI APT".split()
SYMS = [s + "USDT" for s in MAJORS]
START = pd.Timestamp("2021-01-01")
IS_END = pd.Timestamp("2023-01-01")
OOS_END = pd.Timestamp("2026-12-26")  # exclusive
ETF = pd.Timestamp("2024-01-11")
FEES = [0.0, 5e-4, 10e-4]
NBOOT = 2000
BLOCK = 20
SEED = 133


def load_hourly():
    r = pd.read_parquet(H1)
    idx = pd.to_datetime(r.open_time.values, unit="ms")
    O = pd.DataFrame(index=idx); C = pd.DataFrame(index=idx)
    for s in SYMS:
        for suf, dst in (("_o", O), ("_c", C)):
            v = r[s + suf].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
            out = np.full(len(v), np.nan); prev = np.nan
            for i in range(len(v)):
                if np.isnan(v[i]):
                    prev = np.nan; continue
                out[i] = v[i] if np.isnan(prev) else prev + v[i]
                prev = out[i]
            dst[s] = out / 1e8
    return O, C


def load_adv(index):
    d = pd.read_parquet(DAILY)
    d = d[d.symbol.isin(SYMS)]
    qv = d.pivot(index="open_time", columns="symbol", values="qv")
    qv.index = pd.to_datetime(qv.index, unit="ms")
    qv = qv.reindex(columns=SYMS).sort_index()
    adv = qv.rolling(30, min_periods=20).mean().shift(1)  # only daily bars strictly before day D
    A = adv.reindex(index.normalize())
    A.index = index
    return A


class Engine:
    def __init__(self, O, C, A):
        self.idx = O.index
        self.T = len(O)
        self.syms = list(O.columns)
        self.N = len(self.syms)
        self.bi = self.syms.index("BTCUSDT")
        self.Oraw = O.to_numpy(); self.Craw = C.to_numpy()
        self.O = O.ffill().to_numpy(); self.C = C.ffill().to_numpy()
        nxt = np.vstack([self.O[1:], self.O[-1:]])
        with np.errstate(invalid="ignore", divide="ignore"):
            R = nxt / self.O - 1.0
        R[~np.isfinite(R)] = 0.0
        self.R = R
        self.A = A.to_numpy()
        self.listed = np.isfinite(self.Oraw) & np.isfinite(self.Craw)
        self.hours = self.idx.hour.values
        self.dow = self.idx.dayofweek.values
        self.elig = self.listed & np.isfinite(self.A)

    def universe(self, t, k, exclude_btc=False):
        e = self.elig[t].copy()
        if exclude_btc:
            e[self.bi] = False
        ids = np.where(e)[0]
        if len(ids) == 0:
            return ids
        order = np.argsort(-self.A[t, ids], kind="stable")
        return ids[order[:k]]

    def pnl(self, W, fee, delay=0):
        if delay:
            W = np.vstack([np.zeros((delay, self.N)), W[:-delay]])
        gross = (W * self.R).sum(1)
        denom = 1.0 + gross
        Wend = W * (1.0 + self.R) / np.where(np.abs(denom) < 1e-9, 1.0, denom)[:, None]
        prev = np.vstack([np.zeros((1, self.N)), Wend[:-1]])
        turn = np.abs(W - prev).sum(1)
        turn[-1] += np.abs(Wend[-1]).sum()
        return gross - fee * turn, turn, gross


def daily_agg(idx, x, mask):
    s = pd.Series(x[mask], index=idx[mask])
    return (1.0 + s).groupby(s.index.normalize()).prod() - 1.0


def sharpe(d):
    d = np.asarray(d)
    if len(d) < 5 or d.std(ddof=1) == 0:
        return np.nan
    return float(d.mean() / d.std(ddof=1) * np.sqrt(365))


def maxdd(d):
    eq = np.cumprod(1.0 + np.asarray(d))
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1.0).min())


def cagr(d):
    d = np.asarray(d)
    eq = np.prod(1.0 + d)
    if eq <= 0:
        return -1.0
    return float(eq ** (365.0 / len(d)) - 1.0)


def block_boot(d, rng, nboot=NBOOT, block=BLOCK):
    d = np.asarray(d); n = len(d)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(nboot, nb))
    ii = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(nboot, -1)[:, :n]
    X = d[ii]
    means = X.mean(1)
    sd = X.std(1, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sharpes = np.where(sd > 0, means / sd * np.sqrt(365), np.nan)
    obs = d.mean()
    p = (1.0 + np.sum((means - obs) >= obs)) / (nboot + 1.0) if obs > 0 else 1.0
    lo, hi = np.nanpercentile(sharpes, [2.5, 97.5])
    return float(lo), float(hi), float(p)


def bh_fdr(pvals):
    p = np.asarray(pvals); m = len(p)
    order = np.argsort(p)
    q = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m); out[order] = np.minimum(q, 1.0)
    return out


def leadlag_weights(E, look, thr, hold, mode, hedge):
    """Signal at close of bar t -> position held from open t+1 for hold bars. Latest signal refreshes the position."""
    T, N = E.T, E.N
    W = np.zeros((T, N))
    btc_c = E.C[:, E.bi]
    sig = np.full(T, np.nan)
    sig[look:] = btc_c[look:] / btc_c[:-look] - 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        lr = np.vstack([np.full((1, N), np.nan), np.log(E.C[1:] / E.C[:-1])])
    L = 24 * 30
    beta = None
    if mode == "resid":
        beta = np.full((T, N), np.nan)
        b = pd.Series(lr[:, E.bi])
        for a in range(N):
            x = pd.Series(lr[:, a])
            cov = x.rolling(L, min_periods=int(L * 0.8)).cov(b)
            var = b.rolling(L, min_periods=int(L * 0.8)).var()
            beta[:, a] = (cov / var).to_numpy()
    cur = None; active_until = -1; events = 0
    for t in range(max(look + 1, 2), T - 1):
        s = sig[t]
        new = None
        if np.isfinite(s) and abs(s) > thr and E.listed[t, E.bi]:
            alts = E.universe(t, 20, exclude_btc=True)
            alts = alts[np.isfinite(E.Craw[t, alts])]
            if len(alts) >= 5:
                up = s > 0
                w = np.zeros(N)
                if mode in ("cont", "rev"):
                    side = 1.0 if up else -1.0
                    if mode == "rev":
                        side = -side
                    if hedge:
                        w[alts] = side * 0.5 / len(alts); w[E.bi] = -side * 0.5
                    else:
                        w[alts] = side / len(alts)
                    new = w
                else:
                    ok = np.isfinite(E.Craw[t - look, alts]) & np.isfinite(beta[t, alts])
                    ids = alts[ok]
                    if len(ids) >= 5:
                        res = (E.C[t, ids] / E.C[t - look, ids] - 1.0) - beta[t, ids] * s
                        order = np.argsort(res, kind="stable")
                        if up:
                            pick = ids[order[:5]]; side = 1.0
                        else:
                            pick = ids[order[::-1][:5]]; side = -1.0
                        if hedge:
                            w[pick] = side * 0.5 / len(pick); w[E.bi] = -side * 0.5
                        else:
                            w[pick] = side / len(pick)
                        new = w
        if new is not None:
            cur = new; active_until = t + hold; events += 1
        if cur is not None and (t + 1) <= active_until:
            W[t + 1] = cur
        elif cur is not None:
            cur = None
    return W, events


def in_session(E, kind):
    h = E.hours; dw = E.dow
    if kind.startswith("US"):
        return (h >= 13) & (h < 20) & (dw <= 4)
    if kind.startswith("ASIA"):
        return (h >= 0) & (h < 8)
    if kind.startswith("EU"):
        return (h >= 8) & (h < 13)
    wk = ((dw == 4) & (h >= 21)) | (dw == 5) | ((dw == 6) & (h < 21))
    return wk if kind.startswith("WKND") else ~wk


def basket_weights(E):
    """Equal-weight eligible non-BTC majors; membership for bar j decided at close j-1."""
    T, N = E.T, E.N
    B = np.zeros((T, N))
    for j in range(1, T):
        alts = E.universe(j - 1, 20, exclude_btc=True)
        alts = alts[E.listed[j, alts]]
        if len(alts):
            B[j, alts] = 1.0 / len(alts)
    return B


def session_weights(E, asset, kind, B):
    ins = in_session(E, kind)
    pos = np.where(ins, 1.0, 0.0) if kind.endswith("LO") else np.where(ins, 1.0, -1.0)
    if asset in ("BTC", "ETH"):
        W = np.zeros((E.T, E.N))
        j = E.syms.index(asset + "USDT")
        W[:, j] = np.where(E.listed[:, j], pos, 0.0)
        return W
    return B * pos[:, None]


def bh_weights(E, asset, B):
    if asset in ("BTC", "ETH"):
        W = np.zeros((E.T, E.N))
        j = E.syms.index(asset + "USDT")
        W[:, j] = E.listed[:, j].astype(float)
        return W
    return B.copy()


def xs_weights(E, reb, look, mom, topn=30, k=5):
    T, N = E.T, E.N
    W = np.zeros((T, N))
    cur = np.zeros(N)
    for j in range(1, T):
        if (E.hours[j] % reb) == 0:
            t = j - 1
            if t - look >= 0:
                u = E.universe(t, topn)
                u = u[np.isfinite(E.Craw[t, u]) & np.isfinite(E.Craw[t - look, u])]
                if len(u) >= 2 * k:
                    r = E.C[t, u] / E.C[t - look, u] - 1.0
                    order = np.argsort(r, kind="stable")
                    lo = u[order[-k:]]; sh = u[order[:k]]
                    if not mom:
                        lo, sh = sh, lo
                    cur = np.zeros(N)
                    cur[lo] = 0.5 / k; cur[sh] = -0.5 / k
                else:
                    cur = np.zeros(N)
        W[j] = cur
    return W


def build_sleeves(E, B):
    sleeves = []
    for look in (1, 2):
        for thr in (0.01, 0.02):
            for hold in (1, 2, 4):
                for mode in ("cont", "rev"):
                    for hedge in (False, True):
                        nm = "LL_btc%dh_thr%d_hold%dh_%s_%s" % (look, int(thr * 100), hold, "CONT" if mode == "cont" else "REV", "MNvsBTC" if hedge else "DIR")
                        W, ev = leadlag_weights(E, look, thr, hold, mode, hedge)
                        sleeves.append((nm, "leadlag", W, ev))
                for hedge in (False, True):
                    nm = "LL_btc%dh_thr%d_hold%dh_RESIDLAG_%s" % (look, int(thr * 100), hold, "MNvsBTC" if hedge else "DIR")
                    W, ev = leadlag_weights(E, look, thr, hold, "resid", hedge)
                    sleeves.append((nm, "leadlag", W, ev))
    print("leadlag built", len(sleeves), flush=True)
    for asset in ("BTC", "ETH", "ALT"):
        for kind in ("US_LO", "US_LS", "ASIA_LO", "ASIA_LS", "EU_LO", "EU_LS", "WKND_LO", "WKDY_LO", "WKND_LS"):
            sleeves.append(("SESS_%s_%s" % (asset, kind), "session", session_weights(E, asset, kind, B), None))
    for reb in (1, 4, 8, 12):
        for look in (1, 4, 8, 12, 24):
            for mom in (True, False):
                sleeves.append(("XS_reb%dh_look%dh_%s" % (reb, look, "MOM" if mom else "REV"), "xs", xs_weights(E, reb, look, mom), None))
    return sleeves


def main():
    O, C = load_hourly()
    A = load_adv(O.index)
    E = Engine(O, C, A)
    idx = E.idx
    print("panel", O.shape, idx[0], idx[-1], flush=True)
    B = basket_weights(E)
    uni = [(idx[t], len(E.universe(t, 30))) for t in range(E.T) if idx[t] >= START and E.hours[t] == 0]
    us = pd.Series([u for _, u in uni], index=[d for d, _ in uni])
    uni_year = us.groupby(us.index.year).mean().round(2).to_dict()
    print("eligible universe size by year", uni_year, flush=True)
    sleeves = build_sleeves(E, B)
    print("total sleeves", len(sleeves), flush=True)

    masks = {"IS": (idx >= START) & (idx < IS_END), "OOS": (idx >= IS_END) & (idx < OOS_END), "ETF": (idx >= ETF) & (idx < OOS_END)}
    rng = np.random.default_rng(SEED)
    bench_stats = {}
    for a in ("BTC", "ETH", "ALT"):
        net, _, _ = E.pnl(bh_weights(E, a, B), 0.0)
        bench_stats[a] = {}
        for p, m in masks.items():
            d = daily_agg(idx, net, m)
            bench_stats[a][p] = {"sharpe": sharpe(d), "cagr": cagr(d), "maxdd": maxdd(d),
                                "years": {int(y): float(np.prod(1 + g.values) - 1) for y, g in d.groupby(d.index.year)}}
    print("bench", json.dumps(bench_stats), flush=True)

    results = []
    Wmap = {}
    for nm, fam, W, ev in sleeves:
        Wmap[nm] = W
        row = {"name": nm, "family": fam, "events": ev, "fees": {}}
        for fee in FEES:
            key = "%dbp" % int(round(fee * 1e4))
            net, turn, gross = E.pnl(W, fee)
            row["fees"][key] = {}
            for p, m in masks.items():
                d = daily_agg(idx, net, m)
                st = {"sharpe": sharpe(d), "cagr": cagr(d), "maxdd": maxdd(d)}
                if p == "OOS":
                    st["turnover_per_day"] = float(turn[m].sum() / len(d))
                    st["years"] = {int(y): float(np.prod(1 + g.values) - 1) for y, g in d.groupby(d.index.year)}
                if p in ("OOS", "ETF") and fee == 10e-4:
                    lo, hi, pv = block_boot(d.values, rng)
                    st.update({"ci_lo": lo, "ci_hi": hi, "p": pv})
                if fee == 0.0:
                    st["gross_sum"] = float(gross[m].sum()); st["turn_sum"] = float(turn[m].sum())
                    st["breakeven_bps_side"] = float(gross[m].sum() / turn[m].sum() * 1e4) if turn[m].sum() > 0 else None
                row["fees"][key][p] = st
        row["avg_gross_exposure_oos"] = float(np.abs(W[masks["OOS"]]).sum(1).mean())
        if fam == "session":
            b = nm.split("_")[1]
            row["vs_bh"] = {k: {p: row["fees"][k][p]["sharpe"] - bench_stats[b][p]["sharpe"] for p in masks} for k in row["fees"]}
        results.append(row)
        o = row["fees"]["10bp"]["OOS"]
        print("%-44s OOS g %6.2f 5bp %6.2f 10bp %6.2f [%6.2f,%6.2f] p %.3f turn/d %6.2f be %s" % (
            nm, row["fees"]["0bp"]["OOS"]["sharpe"], row["fees"]["5bp"]["OOS"]["sharpe"], o["sharpe"], o["ci_lo"], o["ci_hi"], o["p"],
            o["turnover_per_day"], None if row["fees"]["0bp"]["OOS"]["breakeven_bps_side"] is None else round(row["fees"]["0bp"]["OOS"]["breakeven_bps_side"], 2)), flush=True)

    for p in ("OOS", "ETF"):
        q = bh_fdr([r["fees"]["10bp"][p]["p"] for r in results])
        for r, a in zip(results, q):
            r["fees"]["10bp"][p]["q"] = float(a)
    passers = [r["name"] for r in results if r["fees"]["10bp"]["OOS"]["ci_lo"] > 0 and r["fees"]["10bp"]["OOS"]["q"] < 0.05]
    print("PASSERS at 10bp:", passers, flush=True)

    robust = {}
    for nm in passers:
        W = Wmap[nm]
        rr = {}
        net, _, _ = E.pnl(W, 10e-4, delay=1)
        d = daily_agg(idx, net, masks["OOS"])
        lo, hi, pv = block_boot(d.values, rng)
        rr["delay_1h"] = {"sharpe": sharpe(d), "ci_lo": lo, "ci_hi": hi, "cagr": cagr(d)}
        contrib = (W * E.R)[masks["OOS"]].sum(0)
        top = np.argsort(-contrib)[:5]
        rr["top5_contributors"] = {E.syms[i]: float(contrib[i]) for i in top}
        Wd = W.copy(); Wd[:, top] = 0.0
        net, _, _ = E.pnl(Wd, 10e-4)
        d = daily_agg(idx, net, masks["OOS"])
        lo, hi, pv = block_boot(d.values, rng)
        rr["drop_top5"] = {"sharpe": sharpe(d), "ci_lo": lo, "ci_hi": hi, "cagr": cagr(d)}
        net, _, _ = E.pnl(W, 10e-4)
        d = daily_agg(idx, net, masks["IS"])
        rr["IS"] = {"sharpe": sharpe(d), "cagr": cagr(d)}
        robust[nm] = rr
    print("robust", json.dumps(robust), flush=True)

    pattern = {}
    series = {"BTC": E.R[:, E.bi], "ETH": E.R[:, E.syms.index("ETHUSDT")], "ALT": (B * E.R).sum(1)}
    wkfun = lambda dw, h: ((dw == 4) & (h >= 21)) | (dw == 5) | ((dw == 6) & (h < 21))
    for a, x in series.items():
        pattern[a] = {}
        for p in ("IS", "OOS", "ETF"):
            m = masks[p]
            dfp = pd.DataFrame({"x": x[m], "h": E.hours[m], "dw": E.dow[m]})
            wk = wkfun(dfp.dw.values, dfp.h.values)
            pattern[a][p] = {"by_hour_bps": {int(k): round(float(v) * 1e4, 3) for k, v in dfp.groupby("h").x.mean().items()},
                             "weekend_mean_bps": float(dfp.x[wk].mean() * 1e4), "weekday_mean_bps": float(dfp.x[~wk].mean() * 1e4)}
    out = {"n_sleeves": len(results), "bench": bench_stats, "results": results, "passers_10bp": passers, "robust": robust,
           "pattern": pattern, "universe_size_by_year": {int(k): v for k, v in uni_year.items()}}
    with open(OUTJ, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("wrote", OUTJ, flush=True)


if __name__ == "__main__":
    main()
