#!/usr/bin/env python3
"""Crypto perpetual funding-rate falsification (SPL-99). $0 offline research.

Data: Binance public archive https://data.binance.vision (no auth), cached in data/spl99/.
  - futures/um monthly fundingRate (actual settled funding, 2022-10 .. 2026-11)
  - futures/um + spot 1h klines, futures/um premiumIndexKlines (through 2026-12-26)
  - Dec 2026 funding is not yet published in the archive; it is reconstructed from the
    premium index with Binance's funding formula and validated against actual funding.

Strategies (strictly causal, decisions at funding settlement t, execution at open of hour t+1):
  S1 delta-neutral cash-and-carry (long spot / short perp) with entry/exit hysteresis on trailing funding
  S2 directional extreme-funding contrarian (fade high/low trailing funding percentiles)

Usage: .venv/bin/python research/crypto_funding_falsification.py [--download]
"""
import io, os, sys, json, zipfile, subprocess, time
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "spl99")
COINS = "BTC ETH SOL XRP DOGE BNB AVAX LINK ADA SUI ARB OP LTC UNI AAVE DOT NEAR APT ATOM FIL".split()
START = pd.Timestamp("2023-01-01")
END = pd.Timestamp("2026-12-27")  # exclusive; last bar 2026-12-26 23:00
H = 3600_000
NBOOT = 2000
RNG = np.random.default_rng(99)

# ---------------------------------------------------------------- download
def download():
    import urllib.request, concurrent.futures as cf
    base = "https://data.binance.vision/data"
    months = [f"{y}-{m:02d}" for y in range(2022, 2027) for m in range(1, 13)
              if (y, m) >= (2022, 10) and (y, m) <= (2026, 11)]
    days = pd.date_range("2026-12-01", "2026-12-26").strftime("%Y-%m-%d").tolist()

    def get(url):
        for _ in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
            except Exception:
                time.sleep(1)
        return None

    def readzip(b):
        z = zipfile.ZipFile(io.BytesIO(b))
        raw = z.read(z.namelist()[0]).decode()
        hdr = 0 if not raw[0].isdigit() else None
        return pd.read_csv(io.StringIO(raw), header=hdr)

    def job(a):
        sym, kind, period, key = a
        if kind == "funding":
            url = f"{base}/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{key}.zip"
        else:
            mkt = "spot" if kind == "spot" else "futures/um"
            sub = {"spot": "klines", "perp": "klines", "prem": "premiumIndexKlines"}[kind]
            url = f"{base}/{mkt}/{period}/{sub}/{sym}/1h/{sym}-1h-{key}.zip"
        b = get(url)
        if b is None:
            return sym, kind, None
        df = readzip(b)
        if kind == "funding":
            df.columns = ["calc_time", "interval_h", "rate"][: len(df.columns)]
            df = df[["calc_time", "interval_h", "rate"]]
        else:
            df.columns = ["open_time", "open", "high", "low", "close", "volume", "close_time", "qv", "n", "tb", "tbq", "ig"][: len(df.columns)]
            df = df[["open_time", "open", "close"]]
            ot = df["open_time"].astype("int64")
            df["open_time"] = ot.where(ot < 10**14, ot // 1000)  # spot archives switch to microseconds in 2025
        return sym, kind, df

    jobs = []
    for c in COINS:
        s = c + "USDT"
        for m in months:
            jobs.append((s, "funding", "monthly", m))
            for k in ("spot", "perp", "prem"):
                jobs.append((s, k, "monthly", m))
        for d in days:
            for k in ("spot", "perp", "prem"):
                jobs.append((s, k, "daily", d))
    res = {}
    with cf.ThreadPoolExecutor(6) as ex:
        for sym, kind, df in ex.map(job, jobs):
            if df is not None:
                res.setdefault((sym, kind), []).append(df)
    for (sym, kind), dfs in res.items():
        df = pd.concat(dfs, ignore_index=True)
        tcol = "calc_time" if kind == "funding" else "open_time"
        df.drop_duplicates(tcol).sort_values(tcol).to_csv(os.path.join(DATA, f"{sym}_{kind}.csv"), index=False)

# ---------------------------------------------------------------- loading
def load_coin(c):
    s = c + "USDT"
    fu = pd.read_csv(os.path.join(DATA, f"{s}_funding.csv"))
    fu["t"] = (fu.calc_time / 1000).round().astype("int64") * 1000
    fu = fu[["t", "interval_h", "rate"]].drop_duplicates("t").sort_values("t")
    px = {}
    for k in ("spot", "perp", "prem"):
        d = pd.read_csv(os.path.join(DATA, f"{s}_{k}.csv")).drop_duplicates("open_time").set_index("open_time").sort_index()
        px[k] = d
    return fu, px

def reconstruct_dec_funding(fu, prem, coin):
    """Binance funding = P + clamp(I - P, -0.05%, +0.05%), P = avg premium index over the interval."""
    I = 0.0 if coin == "BNB" else 0.0001
    pavg = ((prem["open"] + prem["close"]) / 2)
    def pred_at(t):
        hrs = [t - 8 * H + k * H for k in range(8)]
        v = pavg.reindex(hrs).mean()
        return v + np.clip(I - v, -0.0005, 0.0005)
    # validation on actual 2023-2026-11 funding
    val = fu[fu.t >= START.value // 10**6]
    pr = np.array([pred_at(t) for t in val.t])
    ok = ~np.isnan(pr)
    stats = dict(n=int(ok.sum()), mae_bps=float(np.mean(np.abs(pr[ok] - val.rate.values[ok])) * 1e4),
                 corr=float(np.corrcoef(pr[ok], val.rate.values[ok])[0, 1]),
                 actual_mean_bps=float(val.rate.values[ok].mean() * 1e4), recon_mean_bps=float(pr[ok].mean() * 1e4))
    last = fu.t.max()
    dec = pd.date_range(pd.to_datetime(last, unit="ms") + pd.Timedelta(hours=8), "2026-12-27 00:00", freq="8h")
    rows = []
    for ts in dec:
        t = int(ts.value // 10**6)
        p = pred_at(t)
        if not np.isnan(p):
            rows.append((t, 8, p))
    add = pd.DataFrame(rows, columns=["t", "interval_h", "rate"])
    out = pd.concat([fu, add], ignore_index=True).sort_values("t").reset_index(drop=True)
    stats["dec_n"] = len(add)
    stats["dec_mean_bps"] = float(add.rate.mean() * 1e4) if len(add) else None
    return out, stats

# ---------------------------------------------------------------- helpers
def price_at(series_open, t_ms):
    """open price of the 1h bar starting at t_ms (price at time t)."""
    return series_open.reindex(t_ms).values

def daily_from_events(times_ms, equity):
    s = pd.Series(equity, index=pd.to_datetime(times_ms, unit="ms"))
    d = s.resample("1D").last().ffill()
    r = d.pct_change().dropna()
    return r

def perf(daily, label=""):
    daily = daily.dropna()
    if len(daily) < 10:
        return {}
    eq = (1 + daily).cumprod()
    yrs = len(daily) / 365.0
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    sharpe = daily.mean() / daily.std() * np.sqrt(365) if daily.std() > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()
    out = dict(days=int(len(daily)), ann_ret=float(cagr), sharpe=float(sharpe), max_dd=float(dd), total_ret=float(eq.iloc[-1] - 1))
    for y in (2023, 2024, 2025, 2026):
        dy = daily[daily.index.year == y]
        if len(dy) > 10:
            eqy = (1 + dy).cumprod()
            out[f"ret_{y}"] = float(eqy.iloc[-1] ** (1 / (len(dy) / 365.0)) - 1)
            out[f"sharpe_{y}"] = float(dy.mean() / dy.std() * np.sqrt(365)) if dy.std() > 0 else np.nan
            out[f"maxdd_{y}"] = float((eqy / eqy.cummax() - 1).min())
    return out

def boot_daily(daily, nboot=NBOOT, block=None):
    """Day-clustered bootstrap of annualized mean return and Sharpe. block=None -> iid days."""
    x = daily.dropna().values
    n = len(x)
    means, sharpes = [], []
    if block is None:
        for _ in range(nboot):
            idx = RNG.integers(0, n, n)
            s = x[idx]
            means.append(s.mean() * 365)
            sharpes.append(s.mean() / s.std() * np.sqrt(365) if s.std() > 0 else np.nan)
    else:
        nb = int(np.ceil(n / block))
        for _ in range(nboot):
            starts = RNG.integers(0, n - block + 1, nb)
            s = np.concatenate([x[st:st + block] for st in starts])[:n]
            means.append(s.mean() * 365)
            sharpes.append(s.mean() / s.std() * np.sqrt(365) if s.std() > 0 else np.nan)
    return dict(ann_mean_ci=[float(np.nanpercentile(means, 2.5)), float(np.nanpercentile(means, 97.5))],
                sharpe_ci=[float(np.nanpercentile(sharpes, 2.5)), float(np.nanpercentile(sharpes, 97.5))])

def boot_trades_by_day(days, vals, nboot=NBOOT):
    df = pd.DataFrame({"d": days, "v": vals})
    g = df.groupby("d").v.agg(["sum", "count"])
    S, C = g["sum"].values, g["count"].values
    n = len(S)
    out = []
    for _ in range(nboot):
        idx = RNG.integers(0, n, n)
        out.append(S[idx].sum() / C[idx].sum())
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]

# ---------------------------------------------------------------- strategy 1
FEE_TIERS_S1 = {  # round-trip cost as fraction of ONE-leg notional, both legs, entry+exit
    "maker_maker_4bps": 0.0004,
    "mixed_10bps": 0.0010,
    "taker_taker_18bps": 0.0018,
    "binance_vip0_maker_24bps": 0.0024,   # spot 0.10% + perp 0.02% per side, x2 sides
    "binance_vip0_taker_30bps": 0.0030,   # spot 0.10% + perp 0.05% per side, x2 sides
}
LEV = {"1x_unlevered": 2.0, "2x_perp_margin": 1.5, "3x_perp_margin": 1.0 + 1.0 / 3.0}  # capital per 1 unit leg notional

def s1_coin(fu, px, lookback_h, entry_apr, exit_apr, rt_cost, cap_mult, tbill, start=START, end=END):
    """Simulate one coin sleeve. Returns hourly sleeve equity (capital units), trades, decomposition."""
    f = fu[(fu.t >= (start - pd.Timedelta(days=10)).value // 10**6)].reset_index(drop=True)
    # trailing mean funding per 8h, annualized
    k = max(1, lookback_h // 8)
    f["trail"] = f.rate.rolling(k, min_periods=k).mean() * 3 * 365
    spot = px["spot"]["open"]
    perp = px["perp"]["open"]
    t0 = int(start.value // 10**6)
    t1 = int(end.value // 10**6)
    hours = np.arange(t0, t1 + H, H)
    so = spot.reindex(hours).ffill().values
    po = perp.reindex(hours).ffill().values
    hidx = {t: i for i, t in enumerate(hours)}
    # decisions at settlement t -> execute at t+1h
    dec = {}
    for t, tr in zip(f.t.values, f.trail.values):
        if np.isnan(tr):
            continue
        dec[t + H] = tr
    fmap = dict(zip(f.t.values, f.rate.values))
    # Time-weighted accounting on CURRENT capital employed. Coin quantity is fixed between
    # entry and exit, so as price rises the notional (and the margin/spot capital it ties up)
    # rises too; each hour's PnL is divided by the capital employed at the start of that hour
    # (cap_mult x current leg notional). Summing dollar PnL on initial capital would inflate
    # returns in bull markets (e.g. SOL 2024).
    eq = np.ones(len(hours))
    cash_h = tbill / (365 * 24)
    pos = False
    q = 0.0
    E = 1.0
    trades = []
    cur = None
    fees_paid = 0.0
    funding_recv = 0.0
    basis_pnl = 0.0
    inmkt_hours = 0
    prev_s, prev_p = so[0], po[0]
    for i in range(1, len(hours)):
        t = hours[i]
        if pos:
            base = cap_mult * q * prev_s
            dpnl = q * (so[i] - prev_s) - q * (po[i] - prev_p)
            ret = dpnl / base
            basis_pnl += ret
            if t in fmap and cur is not None and t > cur["entry_t"]:
                fr = q * po[i] * fmap[t]
                ret += fr / base
                funding_recv += fr / base
                cur["funding"] += fr / base
            E *= (1 + ret)
            inmkt_hours += 1
        else:
            E *= (1 + cash_h)
        if t in dec:
            tr = dec[t]
            if not pos and tr >= entry_apr:
                q = (E / cap_mult) / so[i]
                fee_frac = (rt_cost / 2 * (q * so[i] + q * po[i])) / (cap_mult * q * so[i])
                E *= (1 - fee_frac)
                fees_paid += fee_frac
                pos = True
                cur = dict(entry_t=t, entry_basis=po[i] / so[i] - 1, funding=0.0, fees=fee_frac)
            elif pos and tr <= exit_apr:
                fee_frac = (rt_cost / 2 * (q * so[i] + q * po[i])) / (cap_mult * q * so[i])
                E *= (1 - fee_frac)
                fees_paid += fee_frac
                cur.update(exit_t=t, exit_basis=po[i] / so[i] - 1, fees=cur["fees"] + fee_frac)
                trades.append(cur)
                pos = False
                cur = None
        prev_s, prev_p = so[i], po[i]
        eq[i] = E
    if pos:
        fee_frac = (rt_cost / 2 * (q * so[-1] + q * po[-1])) / (cap_mult * q * so[-1])
        E *= (1 - fee_frac)
        fees_paid += fee_frac
        eq[-1] = E
        cur.update(exit_t=hours[-1], exit_basis=po[-1] / so[-1] - 1, fees=cur["fees"] + fee_frac, forced=True)
        trades.append(cur)
    return dict(hours=hours, eq=eq, trades=trades, fees=fees_paid, funding=funding_recv, basis=basis_pnl,
                inmkt_frac=inmkt_hours / (len(hours) - 1))

def s1_portfolio(coins_data, **kw):
    eqs = []
    allt = []
    agg = dict(fees=0.0, funding=0.0, basis=0.0, inmkt=[])
    for c, (fu, px) in coins_data.items():
        r = s1_coin(fu, px, **kw)
        eqs.append(pd.Series(r["eq"], index=r["hours"]))
        for t in r["trades"]:
            t["coin"] = c
            allt.append(t)
        agg["fees"] += r["fees"] / len(coins_data)
        agg["funding"] += r["funding"] / len(coins_data)
        agg["basis"] += r["basis"] / len(coins_data)
        agg["inmkt"].append(r["inmkt_frac"])
    E = pd.concat(eqs, axis=1)
    port = E.mean(axis=1)
    s = pd.Series(port.values, index=pd.to_datetime(port.index, unit="ms"))
    daily_eq = s.resample("1D").last()
    daily = daily_eq.pct_change().dropna()
    agg["inmkt"] = float(np.mean(agg["inmkt"]))
    agg["n_trades"] = len(allt)
    return daily, allt, agg

# ---------------------------------------------------------------- strategy 2
def s2_signals(fu, window_days=90, pct=95):
    f = fu.reset_index(drop=True).copy()
    w = window_days * 3
    # strictly causal: thresholds from the prior w settlements, current settlement compared to them
    prior = f.rate.shift(1)
    f["hi"] = prior.rolling(w, min_periods=w // 2).quantile(pct / 100)
    f["lo"] = prior.rolling(w, min_periods=w // 2).quantile(1 - pct / 100)
    f["mu"] = prior.rolling(w, min_periods=w // 2).mean()
    f["sd"] = prior.rolling(w, min_periods=w // 2).std()
    f["z"] = (f.rate - f.mu) / f.sd
    return f

def s2_coin(fu, px, pct, hold_h, cost_rt, mode="pct", zthr=2.0):
    f = s2_signals(fu, pct=pct)
    f = f[f.t >= START.value // 10**6]
    perp = px["perp"]["open"]
    fmap = dict(zip(fu.t.values, fu.rate.values))
    ftimes = np.sort(fu.t.values)
    trades = []
    busy_until = -1
    end_ms = int(END.value // 10**6)
    for t, r, hi, lo, z in zip(f.t.values, f.rate.values, f.hi.values, f.lo.values, f.z.values):
        if t < busy_until or np.isnan(hi):
            continue
        if mode == "pct":
            # strict inequality: funding has a point mass at the +0.01%/8h baseline, so the
            # 95th pct often equals 0.01% and ">=" would flag ordinary baseline prints as "extreme"
            side = -1 if r > hi else (1 if r < lo else 0)
        else:
            side = -1 if z >= zthr else (1 if z <= -zthr else 0)
        if side == 0:
            continue
        te = t + H
        tx = te + hold_h * H
        if tx > end_ms:
            continue
        pe = perp.get(te, np.nan)
        pxx = perp.get(tx, np.nan)
        if np.isnan(pe) or np.isnan(pxx):
            continue
        pret = side * (pxx / pe - 1)
        # funding settlements strictly after entry and up to and including exit
        fset = ftimes[(ftimes > te) & (ftimes <= tx)]
        fund = -side * sum(fmap[x] for x in fset)  # long pays positive funding
        net = pret + fund - cost_rt
        trades.append(dict(t=t, side=side, price=pret, funding=fund, net=net, gross=pret + fund))
        busy_until = tx
    return trades

def s2_portfolio_daily(trades_by_coin, ncoins):
    """Each coin gets 1/ncoins of capital, 1x notional on its sleeve while in a trade; PnL booked at exit day."""
    rows = []
    for c, tr in trades_by_coin.items():
        for x in tr:
            rows.append((pd.to_datetime(x["exit_t"], unit="ms").normalize(), x["net"] / ncoins))
    idx = pd.date_range(START, END - pd.Timedelta(days=1), freq="1D")
    s = pd.Series(0.0, index=idx)
    for d, v in rows:
        if d in s.index:
            s[d] += v
    return s



def load_all(reconstruct=True):
    data, val = {}, {}
    for c in COINS:
        fu, px = load_coin(c)
        if reconstruct:
            fu, st = reconstruct_dec_funding(fu, px["prem"], c)
            val[c] = st
        data[c] = (fu, px)
    return data, val

def fmt_pct(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}%"

def main():
    if "--download" in sys.argv:
        download()
    t_start = time.time()
    TBILL = 0.045
    results = {"tbill_hurdle": TBILL}
    data, val = load_all(reconstruct=True)
    results["dec_funding_reconstruction"] = val
    print("loaded", len(data), "coins; reconstruction validation:")
    for c, st in val.items():
        print(f"  {c}: corr={st['corr']:.3f} mae={st['mae_bps']:.2f}bps actual_mean={st['actual_mean_bps']:.2f} recon_mean={st['recon_mean_bps']:.2f} dec_n={st['dec_n']} dec_mean={st['dec_mean_bps']:.2f}")

    # ---------------- funding descriptives
    desc = {}
    for c, (fu, px) in data.items():
        f = fu[fu.t >= START.value // 10**6]
        yrs = pd.to_datetime(f.t, unit="ms").dt.year
        desc[c] = {"n": int(len(f)), "first": str(pd.to_datetime(f.t.min(), unit="ms")),
                   "mean_apr": float(f.rate.mean() * 3 * 365)}
        for y in (2023, 2024, 2025, 2026):
            desc[c][f"apr_{y}"] = float(f.rate[yrs == y].mean() * 3 * 365) if (yrs == y).any() else None
        # basis stats
        m = px["perp"]["open"].to_frame("p").join(px["spot"]["open"].to_frame("s"), how="inner")
        m = m[m.index >= START.value // 10**6]
        desc[c]["basis_median_bps"] = float(((m.p / m.s - 1).median()) * 1e4)
    results["funding_descriptives"] = desc
    for c, d in desc.items():
        print(c, d["n"], "meanAPR", fmt_pct(d["mean_apr"]), [fmt_pct(d[f"apr_{y}"], 1) for y in (2023, 2024, 2025, 2026)], "basis_med_bps %.1f" % d["basis_median_bps"])

    # ---------------- Strategy 1 grid on 2023 (selection), mixed fees, 1x
    grid = []
    for lb in (24, 72):
        for ent in (0.05, 0.10, 0.15, 0.20, 0.30):
            for ex in (0.00, 0.02, 0.05, ent):
                if ex <= ent:
                    grid.append((lb, ent, ex))
    grid = sorted(set(grid))
    sel = []
    for (lb, ent, ex) in grid:
        daily, trades, agg = s1_portfolio(data, lookback_h=lb, entry_apr=ent, exit_apr=ex,
                                          rt_cost=FEE_TIERS_S1["mixed_10bps"], cap_mult=LEV["1x_unlevered"],
                                          tbill=TBILL, start=START, end=pd.Timestamp("2024-01-01"))
        p = perf(daily)
        sel.append(dict(lb=lb, entry=ent, exit=ex, ann_ret=p["ann_ret"], sharpe=p["sharpe"], n_trades=agg["n_trades"]))
    sel_df = pd.DataFrame(sel).sort_values("ann_ret", ascending=False)
    print("S1 2023 selection grid (mixed 10bps, 1x):")
    print(sel_df.to_string(index=False))
    best = sel_df.iloc[0]
    BEST = dict(lookback_h=int(best.lb), entry_apr=float(best.entry), exit_apr=float(best.exit))
    results["s1_selection_grid_2023"] = sel_df.to_dict("records")
    results["s1_selected"] = BEST
    print("selected", BEST)

    # ---------------- Strategy 1 evaluation: full period + OOS 2024-2026, all fee tiers, leverage variants
    s1 = {}
    configs = {"selected_hysteresis": BEST, "always_on": dict(lookback_h=24, entry_apr=-9.0, exit_apr=-99.0)}
    for cname, cfg in configs.items():
        for tier, rt in FEE_TIERS_S1.items():
            for lev, cm in LEV.items():
                if cname == "always_on" and lev != "1x_unlevered" and tier != "mixed_10bps":
                    continue
                for period, (a, b) in {"full_2023_2026": (START, END), "oos_2024_2026": (pd.Timestamp("2024-01-01"), END),
                                       "through_2026_11_actual_funding": (START, pd.Timestamp("2026-12-01"))}.items():
                    if period != "full_2023_2026" and not (tier == "mixed_10bps" and lev == "1x_unlevered"):
                        continue
                    daily, trades, agg = s1_portfolio(data, rt_cost=rt, cap_mult=cm, tbill=TBILL, start=a, end=b, **cfg)
                    p = perf(daily)
                    yrs = p["days"] / 365
                    key = f"{cname}|{tier}|{lev}|{period}"
                    rec = dict(p)
                    rec.update(n_trades=agg["n_trades"], inmkt_frac=agg["inmkt"],
                               fees_drag_ann=agg["fees"] / yrs, funding_ann=agg["funding"] / yrs, basis_ann=agg["basis"] / yrs,
                               trades_per_year=agg["n_trades"] / yrs)
                    if period == "full_2023_2026" and lev == "1x_unlevered":
                        rec["boot_iid_day"] = boot_daily(daily)
                        rec["boot_block7"] = boot_daily(daily, block=7)
                        # excess over T-bill
                        ex = daily - TBILL / 365
                        rec["excess_over_tbill_ann"] = float(ex.mean() * 365)
                        be = boot_daily(ex)
                        rec["excess_over_tbill_ci"] = be["ann_mean_ci"]
                    if trades:
                        hold = [(t["exit_t"] - t["entry_t"]) / H / 24 for t in trades]
                        rec["median_hold_days"] = float(np.median(hold))
                        rec["mean_entry_basis_bps"] = float(np.mean([t["entry_basis"] for t in trades]) * 1e4)
                        rec["mean_exit_basis_bps"] = float(np.mean([t["exit_basis"] for t in trades]) * 1e4)
                        rec["mean_basis_change_bps"] = float(np.mean([t["exit_basis"] - t["entry_basis"] for t in trades]) * 1e4)
                    s1[key] = rec
                    print(key, "ann", fmt_pct(p["ann_ret"]), "Sh %.2f" % p["sharpe"], "DD", fmt_pct(p["max_dd"]),
                          "trades", agg["n_trades"], "inmkt", fmt_pct(agg["inmkt"], 0),
                          "yrs", [fmt_pct(p.get(f"ret_{y}"), 1) for y in (2023, 2024, 2025, 2026)])
    results["s1"] = s1

    # full grid evaluated on OOS 2024-2026 (mixed fees, 1x) to show sensitivity / snooping
    oos_grid = []
    for (lb, ent, ex) in grid:
        daily, trades, agg = s1_portfolio(data, lookback_h=lb, entry_apr=ent, exit_apr=ex,
                                          rt_cost=FEE_TIERS_S1["mixed_10bps"], cap_mult=LEV["1x_unlevered"],
                                          tbill=TBILL, start=pd.Timestamp("2024-01-01"), end=END)
        p = perf(daily)
        oos_grid.append(dict(lb=lb, entry=ent, exit=ex, ann_ret=p["ann_ret"], sharpe=p["sharpe"], max_dd=p["max_dd"], n_trades=agg["n_trades"]))
    results["s1_oos_grid_mixed_1x"] = oos_grid
    print("S1 OOS grid:")
    print(pd.DataFrame(oos_grid).sort_values("ann_ret", ascending=False).to_string(index=False))

    # per-coin always-on carry, mixed fees 1x (full period)
    percoin = {}
    for c, (fu, px) in data.items():
        r = s1_coin(fu, px, lookback_h=24, entry_apr=-9.0, exit_apr=-99.0, rt_cost=FEE_TIERS_S1["mixed_10bps"],
                    cap_mult=LEV["1x_unlevered"], tbill=TBILL)
        d = daily_from_events(r["hours"], r["eq"])
        p = perf(d)
        yrs = p["days"] / 365
        percoin[c] = dict(ann_ret=p["ann_ret"], sharpe=p["sharpe"], max_dd=p["max_dd"], funding_ann=r["funding"] / yrs,
                          basis_ann=r["basis"] / yrs, fees=r["fees"],
                          **{f"ret_{y}": p.get(f"ret_{y}") for y in (2023, 2024, 2025, 2026)})
    results["s1_percoin_always_on_mixed_1x"] = percoin
    print("S1 per coin always-on:")
    for c, d in percoin.items():
        print(c, fmt_pct(d["ann_ret"]), "Sh %.2f" % d["sharpe"], "fund", fmt_pct(d["funding_ann"]), "basis", fmt_pct(d["basis_ann"]),
              [fmt_pct(d[f"ret_{y}"], 1) for y in (2023, 2024, 2025, 2026)])

    # ---------------- Strategy 2
    s2 = {}
    COST2 = {"taker_10bps": 0.0010, "taker_slip_14bps": 0.0014, "taker_slip_16bps": 0.0016}
    ncoins = len(data)
    grid2 = []
    for mode, params in (("pct", (95, 98, 99)), ("z", (2.0, 2.5, 3.0))):
        for prm in params:
            for hold in (8, 24, 72, 168):
                allt = []
                tbc = {}
                for c, (fu, px) in data.items():
                    if mode == "pct":
                        tr = s2_coin(fu, px, pct=prm, hold_h=hold, cost_rt=COST2["taker_slip_14bps"], mode="pct")
                    else:
                        tr = s2_coin(fu, px, pct=95, hold_h=hold, cost_rt=COST2["taker_slip_14bps"], mode="z", zthr=prm)
                    for x in tr:
                        x["coin"] = c
                        x["exit_t"] = x["t"] + H + hold * H
                    tbc[c] = tr
                    allt += tr
                df = pd.DataFrame(allt)
                df["year"] = pd.to_datetime(df.t, unit="ms").dt.year
                df["day"] = pd.to_datetime(df.t, unit="ms").dt.normalize()
                rec = dict(mode=mode, param=prm, hold_h=hold, n=int(len(df)),
                           n_short=int((df.side < 0).sum()), n_long=int((df.side > 0).sum()),
                           gross_mean=float(df.gross.mean()), net_mean=float(df.net.mean()),
                           price_mean=float(df.price.mean()), funding_mean=float(df.funding.mean()),
                           net_ci=boot_trades_by_day(df.day, df.net.values),
                           hit_rate=float((df.net > 0).mean()))
                for cst, cv in COST2.items():
                    rec[f"net_mean_{cst}"] = float((df.gross - cv).mean())
                for sd, nm in ((-1, "short_fade_high"), (1, "long_fade_low")):
                    sub = df[df.side == sd]
                    rec[f"{nm}_n"] = int(len(sub))
                    rec[f"{nm}_net"] = float(sub.net.mean()) if len(sub) else None
                    rec[f"{nm}_ci"] = boot_trades_by_day(sub.day, sub.net.values) if len(sub) > 5 else None
                for y in (2023, 2024, 2025, 2026):
                    sub = df[df.year == y]
                    rec[f"net_{y}"] = float(sub.net.mean()) if len(sub) else None
                    rec[f"n_{y}"] = int(len(sub))
                # 2023 selection stat
                sub = df[df.year == 2023]
                rec["net_2023_only"] = float(sub.net.mean()) if len(sub) else None
                daily = s2_portfolio_daily(tbc, ncoins)
                p = perf(daily)
                rec.update({f"port_{k}": v for k, v in p.items()})
                rec["port_boot"] = boot_daily(daily, block=7)
                oos = daily[daily.index >= pd.Timestamp("2024-01-01")]
                po = perf(oos)
                rec["oos_port_ann_ret"] = po.get("ann_ret")
                rec["oos_port_sharpe"] = po.get("sharpe")
                oosd = df[df.year >= 2024]
                rec["oos_net_mean"] = float(oosd.net.mean())
                rec["oos_net_ci"] = boot_trades_by_day(oosd.day, oosd.net.values)
                rec["oos_n"] = int(len(oosd))
                grid2.append(rec)
                print(f"S2 {mode} {prm} hold {hold}h n={rec['n']} gross={rec['gross_mean']*1e4:.1f}bps net14={rec['net_mean']*1e4:.1f}bps "
                      f"CI=[{rec['net_ci'][0]*1e4:.1f},{rec['net_ci'][1]*1e4:.1f}] portSh={p['sharpe']:.2f} portAnn={fmt_pct(p['ann_ret'])} "
                      f"OOS net={rec['oos_net_mean']*1e4:.1f} [{rec['oos_net_ci'][0]*1e4:.1f},{rec['oos_net_ci'][1]*1e4:.1f}] "
                      f"yrs={[None if rec[f'net_{y}'] is None else round(rec[f'net_{y}']*1e4,1) for y in (2023,2024,2025,2026)]}")
    results["s2_grid"] = grid2
    g2 = pd.DataFrame(grid2)
    pick = g2.sort_values("net_2023_only", ascending=False).iloc[0]
    results["s2_selected_on_2023"] = dict(mode=pick["mode"], param=float(pick["param"]), hold_h=int(pick["hold_h"]),
                                          net_2023=float(pick["net_2023_only"]), oos_net=float(pick["oos_net_mean"]),
                                          oos_ci=list(pick["oos_net_ci"]), oos_n=int(pick["oos_n"]),
                                          oos_port_ann=pick["oos_port_ann_ret"], oos_port_sharpe=pick["oos_port_sharpe"])
    print("S2 selected on 2023:", results["s2_selected_on_2023"])

    with open(os.path.join(DATA, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    print("done in %.0fs" % (time.time() - t_start))

if __name__ == "__main__":
    main()

