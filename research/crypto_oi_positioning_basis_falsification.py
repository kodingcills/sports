#!/usr/bin/env python3
"""Crypto derivatives positioning / OI crowding / taker flow / premium-index falsification (SPL-119).

Reuses the survivorship-free Binance USDT-M panel in data/spl116 (split/redenomination fixes and
relisting-gap handling from research/crypto_xs_funding_full_universe_audit.py) and adds Binance
data.binance.vision daily metrics (open interest, top-trader and global long/short ratios, taker
buy/sell ratio) and hourly premium-index klines for the survivorship-free liquid universe.

Pre-registered sleeves (cross-sectional, dollar neutral, daily):
  S1 basis fade: premium index averaged over 1d / 3d / 7d, short high premium, long low premium.
  S2 OI crowding fade: 3d / 7d change in log open interest (contracts) plus same-window price return.
  S3 positioning: fade extreme global (retail) long/short account ratio; follow top-trader minus retail.
  S4 taker buy/sell volume ratio: momentum and exhaustion (fade).
  S5 inverse-vol composite of the crowding signals (equal-weight z-scores).

Rerun:
  .venv/bin/python research/crypto_oi_positioning_basis_falsification.py download   # metrics + premium
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_oi_positioning_basis_falsification.py evaluate
"""
import io, json, os, re, sys, time, zipfile, urllib.request, urllib.error, urllib.parse, concurrent.futures as cf
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
D119 = os.path.join(ROOT, "data", "spl119")
D116 = os.path.join(ROOT, "data", "spl116")
WEB = "https://data.binance.vision"
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
OOS = ("2023-01-01", "2026-11-30")
IS = ("2021-01-01", "2022-12-31")
ANN = 365.0
KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "qv", "n", "tb", "tbq", "ig"]
MCOLS = ["sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio",
         "sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio"]


# ----------------------------------------------------------------------------- download helpers
def get(url, tries=6):
    for i in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except Exception:
            pass
        time.sleep(1 + i)
    return "ERR"


def list_keys(prefix):
    keys, marker = [], ""
    while True:
        u = S3 + "?prefix=" + urllib.parse.quote(prefix) + ("&marker=" + urllib.parse.quote(marker) if marker else "")
        b = get(u)
        if not isinstance(b, bytes):
            return None
        x = b.decode()
        ks = [k for k in re.findall(r"<Key>([^<]+)</Key>", x) if k.endswith(".zip")]
        keys += ks
        if "<IsTruncated>true</IsTruncated>" not in x:
            return keys
        m = re.search(r"<NextMarker>([^<]+)</NextMarker>", x)
        marker = m.group(1) if m else (ks[-1] if ks else "")


def readzip(b):
    z = zipfile.ZipFile(io.BytesIO(b))
    raw = z.read(z.namelist()[0]).decode()
    first = raw.split("\n", 1)[0].split(",")[0].strip()
    hdr = None if re.fullmatch(r"-?\d+(\.\d+)?", first) else 0
    df = pd.read_csv(io.StringIO(raw), header=hdr)
    df.columns = KCOLS[: df.shape[1]]
    return df


def liquid_universe():
    """Every USDT-M perp that, on any day 2021-01-01..2026-12-27, was active (>=60 days since listing or
    relisting) and either in the top 40 by trailing 30d median quote volume or >= $50M/day."""
    D = pd.read_parquet(os.path.join(D116, "daily.parquet"))
    F = pd.read_parquet(os.path.join(D116, "funding.parquet"), columns=["symbol"])
    D = D[D.symbol.isin(set(F.symbol)) & (D.volume > 0)].copy()
    D["d"] = pd.to_datetime(D.open_time, unit="ms").dt.normalize()
    QV = D.pivot_table(index="d", columns="symbol", values="qv", aggfunc="last")
    dates = pd.date_range("2020-01-01", "2026-12-27")
    QV = QV.reindex(dates)
    traded = QV.notna()
    act = pd.DataFrame(False, index=dates, columns=QV.columns)
    for s in QV.columns:
        td = dates[traded[s].values]
        if len(td) == 0:
            continue
        starts = [td[0]] + [td[i] for i in range(1, len(td)) if (td[i] - td[i - 1]).days - 1 >= 14]
        a = pd.Series((dates - td[0]).days, index=dates)
        for b in starts[1:]:
            a[a.index >= b] = (a.index[a.index >= b] - b).days
        act[s] = traded[s] & (a >= 60)
    L = QV.rolling(30, min_periods=20).median().where(act)
    rank = L.rank(axis=1, ascending=False, method="first")
    liq = ((rank <= 40) | (L >= 50e6))
    liq = liq[(liq.index >= "2021-01-01")]
    sel = liq.any(axis=0)
    return sorted(sel.index[sel.values]), liq


def summarize_metrics_day(df, day):
    df = df.copy()
    df["t"] = pd.to_datetime(df["create_time"], errors="coerce")
    df = df.dropna(subset=["t"]).sort_values("t")
    for c in MCOLS:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
        if c != "sum_open_interest_value":
            df.loc[df[c] <= 0, c] = np.nan
    d0 = pd.Timestamp(day)
    out = {"day": d0, "n": len(df)}

    def at(ts):
        x = df[df.t <= ts]
        if len(x) == 0 or ts - x.t.iloc[-1] > pd.Timedelta(minutes=30):
            return None
        return x.iloc[-1]
    e = at(d0 + pd.Timedelta(days=1))
    for c in MCOLS:
        out["e_" + c] = float(e[c]) if e is not None else np.nan
    tk = np.log(df["sum_taker_long_short_vol_ratio"].dropna())
    out["tk_log_mean"] = float(tk.mean()) if len(tk) else np.nan
    rl = np.log(df["count_long_short_ratio"].dropna())
    out["retail_log_mean"] = float(rl.mean()) if len(rl) else np.nan
    return out


def metrics_job(sym, keys):
    fn = os.path.join(D119, "parts_metrics", sym + ".parquet")
    if os.path.exists(fn):
        return sym, 0, 0
    q = urllib.parse.quote(sym)
    rows, errs = [], 0
    urls = [f"{WEB}/data/futures/um/daily/metrics/{q}/{q}-metrics-{d}.zip" for d in keys]
    with cf.ThreadPoolExecutor(8) as ex:
        for d, b in zip(keys, ex.map(get, urls)):
            if isinstance(b, str):
                errs += 1
                continue
            if b is None:
                continue
            try:
                z = zipfile.ZipFile(io.BytesIO(b))
                df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
                rows.append(summarize_metrics_day(df, d))
            except Exception:
                errs += 1
    if rows:
        pd.DataFrame(rows).assign(symbol=sym).to_parquet(fn, index=False, compression="zstd")
    return sym, len(rows), errs


def prem_job(sym):
    fn = os.path.join(D119, "parts_prem", sym + ".parquet")
    if os.path.exists(fn):
        return sym, 0, 0
    q = urllib.parse.quote(sym)
    mk = list_keys(f"data/futures/um/monthly/premiumIndexKlines/{q}/1h/")
    if mk is None:
        return sym, 0, 1
    months = [m.group(1) for m in (re.search(r"-(\d{4}-\d{2})\.zip$", k) for k in mk) if m]
    last = max(months) if months else "0000-00"
    dk = list_keys(f"data/futures/um/daily/premiumIndexKlines/{q}/1h/") or []
    dk = [k for k in dk if (re.search(r"-(\d{4}-\d{2})-\d{2}\.zip$", k) and re.search(r"-(\d{4}-\d{2})-\d{2}\.zip$", k).group(1) > last)]
    dfs, errs = [], 0
    for k in mk + dk:
        b = get(WEB + "/" + k)
        if isinstance(b, str):
            errs += 1
        elif b is not None:
            try:
                dfs.append(readzip(b))
            except Exception:
                errs += 1
    if not dfs:
        return sym, 0, errs
    df = pd.concat(dfs, ignore_index=True)
    df["open_time"] = pd.to_numeric(df.open_time).astype("int64")
    df.loc[df.open_time > 10**14, "open_time"] //= 1000
    df = df.drop_duplicates("open_time").sort_values("open_time")
    t = pd.to_datetime(df.open_time, unit="ms")
    df["d"] = t.dt.normalize()
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    g = df.groupby("d")
    out = pd.DataFrame({"prem_mean": g.close.mean(), "prem_n": g.close.size(), "prem_last": g.close.last(),
                        "prem_max": g.high.max(), "prem_min": g.low.min(), "last_hour": t.groupby(df.d).max().dt.hour})
    hh = pd.Series(df.close.values, index=t.values)
    hh = hh[~hh.index.duplicated()]
    # premium at 01:00 / 04:00 of the NEXT day = close of the 00:00 / 03:00 bar of the next day
    out["prem_at_next_01"] = hh.reindex(out.index + pd.Timedelta(hours=0)).values
    out["prem_at_next_04"] = hh.reindex(out.index + pd.Timedelta(hours=3)).values
    out.reset_index().assign(symbol=sym).to_parquet(fn, index=False, compression="zstd")
    return sym, len(out), errs


def download():
    os.makedirs(os.path.join(D119, "parts_metrics"), exist_ok=True)
    os.makedirs(os.path.join(D119, "parts_prem"), exist_ok=True)
    univ, _ = liquid_universe()
    open(os.path.join(D119, "universe.txt"), "w").write("\n".join(univ) + "\n")
    print("universe", len(univ), flush=True)
    kf = os.path.join(D119, "metrics_keys.json")
    if os.path.exists(kf):
        keys = json.load(open(kf))
    else:
        def lk(s):
            ks = list_keys(f"data/futures/um/daily/metrics/{urllib.parse.quote(s)}/") or []
            return s, sorted(m.group(1) for m in (re.search(r"metrics-(\d{4}-\d{2}-\d{2})\.zip$", k) for k in ks) if m)
        with cf.ThreadPoolExecutor(12) as ex:
            keys = dict(ex.map(lk, univ))
        json.dump(keys, open(kf, "w"))
    with cf.ThreadPoolExecutor(3) as ex:
        for i, (s, n, e) in enumerate(ex.map(prem_job, univ)):
            if i % 40 == 0 or e:
                print("prem", i, s, n, e, flush=True)
    with cf.ThreadPoolExecutor(4) as ex:
        for i, (s, n, e) in enumerate(ex.map(lambda s: metrics_job(s, keys.get(s, [])), univ)):
            if i % 20 == 0 or e:
                print("metrics", i, s, n, e, flush=True)
    print("download done", flush=True)


# ----------------------------------------------------------------------------- evaluation
def load_panel():
    import crypto_xs_funding_full_universe_audit as A
    D = pd.read_parquet(os.path.join(D116, "daily.parquet"))
    H = pd.read_parquet(os.path.join(D116, "hourly_snap.parquet"))
    F = pd.read_parquet(os.path.join(D116, "funding.parquet"))
    L = pd.read_parquet(os.path.join(D116, "last_trade.parquet"))
    fset = set(F.symbol.unique().tolist())
    syms = sorted(s for s in D.symbol.unique().tolist() if s in fset)
    U = A.Universe(syms, D, H, F, L)
    return A, U


def wide(df, col, dates, syms, daycol):
    return df.pivot_table(index=daycol, columns="symbol", values=col, aggfunc="last").reindex(index=dates, columns=syms)


def xs_z(X, mask):
    X = X.where(mask)
    lo, hi = X.quantile(0.02, axis=1), X.quantile(0.98, axis=1)
    X = X.clip(lower=lo, upper=hi, axis=0)
    mu, sd = X.mean(axis=1), X.std(axis=1)
    return X.sub(mu, axis=0).div(sd.replace(0, np.nan), axis=0)


def build_weights(U, score, mask, rebal_days, weighting):
    """score: higher = more attractive long. Quintile long/short, 0.5 gross per side."""
    dates = U.dates
    S = score.where(mask).values
    T, N = S.shape
    W = np.zeros((T, N))
    cur = np.zeros(N)
    for t in range(T):
        if (t % rebal_days) == 0 or rebal_days == 1:
            ok = np.isfinite(S[t])
            idx = np.where(ok)[0]
            if len(idx) >= 10:
                q = max(1, len(idx) // 5)
                order = idx[np.argsort(S[t, idx], kind="mergesort")]
                lo, hi = order[:q], order[-q:]
                w = np.zeros(N)
                w[hi] = U.leg_weights(hi, t, weighting)
                w[lo] = -U.leg_weights(lo, t, weighting)
                cur = w
            else:
                cur = np.zeros(N)
        W[t] = cur
    return W


def nw_p(x, lags=10):
    """One-sided p-value for mean > 0 with Newey-West standard error."""
    from math import erf, sqrt
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 30:
        return np.nan
    e = x - x.mean()
    v = e @ e / n
    for L in range(1, lags + 1):
        v += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    se = np.sqrt(max(v, 1e-18) / n)
    t = x.mean() / se
    return float(0.5 * (1 - erf(t / sqrt(2)))), float(t)


def bh(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for r in range(n - 1, -1, -1):
        i = order[r]
        prev = min(prev, p[i] * n / (r + 1))
        q[i] = prev
    return q


def stats(U, net, a, b, boot=True):
    import crypto_xs_funding_full_universe_audit as A
    dates = U.dates
    m = (dates >= a) & (dates <= b)
    x = net[m]
    rf = U.rf.values[m]
    out = dict(cagr=A.cagr(x), vol=float(np.std(x) * np.sqrt(ANN)), sharpe=A.sharpe(x, rf), maxdd=A.maxdd(x), days=int(m.sum()))
    if boot:
        out["sharpe_ci"] = A.boot_ci(x, rf) if hasattr(A, "boot_ci") else A.boot_ci
    p, t = nw_p(x - rf)
    out["nw_t"] = t
    out["p_one_sided"] = p
    yrs = {}
    dd = dates[m]
    for y in sorted(set(dd.year)):
        yrs[int(y)] = float(np.prod(1 + x[dd.year == y]) - 1)
    out["yearly"] = yrs
    return out


def evaluate():
    t0 = time.time()
    A, U = load_panel()
    dates, syms = U.dates, U.syms
    univ = open(os.path.join(D119, "universe.txt")).read().split()
    inu = np.array([s in set(univ) for s in syms])
    # point-in-time liquid mask: active and (top 40 by 30d median quote volume or >= $50M)
    act = U.active
    Lq = U.liq30.values
    liq = np.zeros_like(act)
    for t in range(len(dates)):
        ok = act[t] & np.isfinite(Lq[t]) & inu
        idx = np.where(ok)[0]
        top = idx[np.argsort(-Lq[t, idx], kind="mergesort")][:40]
        liq[t, top] = True
        liq[t, idx[Lq[t, idx] >= 50e6]] = True
    liqdf = pd.DataFrame(liq, index=dates, columns=syms)

    import glob
    def load_micro(kind):
        comb = os.path.join(D119, f"{kind}_daily.parquet")
        if os.path.exists(comb):
            return pd.read_parquet(comb)
        fs = sorted(glob.glob(os.path.join(D119, f"parts_{'metrics' if kind == 'metrics' else 'prem'}", "*.parquet")))
        return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    Mt = load_micro("metrics")
    Pr = load_micro("premium")
    Mt["day"] = pd.to_datetime(Mt.day)
    Pr["d"] = pd.to_datetime(Pr.d)
    cov = dict(metrics_symbols=int(Mt.symbol.nunique()), prem_symbols=int(Pr.symbol.nunique()),
               metrics_first=str(Mt.day.min().date()), metrics_last=str(Mt.day.max().date()),
               prem_first=str(Pr.d.min().date()), prem_last=str(Pr.d.max().date()),
               metrics_rows=int(len(Mt)), prem_rows=int(len(Pr)))
    by_year = Mt.groupby(Mt.day.dt.year).agg(rows=("symbol", "size"), symbols=("symbol", "nunique"))
    cov["metrics_by_year"] = {int(k): dict(rows=int(v.rows), symbols=int(v.symbols)) for k, v in by_year.iterrows()}
    firsts = Mt.groupby("symbol").day.min()
    cov["metrics_first_date_counts"] = {str(k.date()): int(v) for k, v in firsts.value_counts().sort_index().items()}

    oi = wide(Mt, "e_sum_open_interest", dates, syms, "day")
    oiv = wide(Mt, "e_sum_open_interest_value", dates, syms, "day")
    tt_sum = wide(Mt, "e_sum_toptrader_long_short_ratio", dates, syms, "day")
    retail = wide(Mt, "e_count_long_short_ratio", dates, syms, "day")
    taker = wide(Mt, "tk_mean_log", dates, syms, "day")
    prem1 = wide(Pr, "prem_last", dates, syms, "d")
    prem_mean = wide(Pr, "prem_mean", dates, syms, "d")
    # premium exactly zero on the last bar can be a real print; keep it.

    C = U.P["C"] if "C" in U.P else U.Pc["C"]
    C = U.Pc["C"]
    logoi = np.log(oi.where(oi > 0))
    # blank OI changes across contract redenominations (contract size changes)
    corp = [(s, pd.Timestamp(t)) for s, t, _ in A.CORP_ACTIONS]
    ret = np.log(C / C.shift(1))

    def doi(k):
        x = logoi - logoi.shift(k)
        for s, t in corp:
            if s in x.columns:
                for j in range(k):
                    dd = t.normalize() + pd.Timedelta(days=j)
                    if dd in x.index:
                        x.loc[dd, s] = np.nan
        return x

    def pret(k):
        return np.log(C / C.shift(k))

    M = liqdf
    sig = {}
    for k in (1, 3, 7):
        b = prem_mean if k == 1 else prem_mean.rolling(k, min_periods=max(1, k - 1)).mean()
        sig[f"S1_basis_fade_{k}d"] = -xs_z(b, M)
    for k in (3, 7):
        sig[f"S2_oi_crowd_fade_{k}d"] = -(xs_z(doi(k), M) + xs_z(pret(k), M))
    lr = np.log(retail.where(retail > 0))
    lt = np.log(tt_sum.where(tt_sum > 0))
    sig["S3_retail_ls_fade"] = -xs_z(lr, M)
    sig["S3_top_minus_retail_follow"] = xs_z(lt - lr, M)
    sig["S4_taker_momentum"] = xs_z(taker, M)
    sig["S4_taker_exhaustion_fade"] = -xs_z(taker, M)
    comp = (xs_z(prem_mean.rolling(3, min_periods=2).mean(), M) + 0.5 * (xs_z(doi(3), M) + xs_z(pret(3), M)) + xs_z(lr, M)) / 3.0
    sig["S5_composite_invvol"] = -comp
    # OI / positioning changes across a relisting gap are not changes: blank them
    for s_, a_, b_, g_ in U.relists:
        if s_ in logoi.columns:
            for k in (3, 7):
                for j in range(k + 1):
                    dd = pd.Timestamp(b_) + pd.Timedelta(days=j)
                    if dd in logoi.index:
                        sig[f"S2_oi_crowd_fade_{k}d"].loc[dd, s_] = np.nan
            sig["S5_composite_invvol"].loc[pd.Timestamp(b_):pd.Timestamp(b_) + pd.Timedelta(days=3), s_] = np.nan

    res = dict(coverage=cov, universe_download=len(univ), panel_symbols=len(syms),
               relist_gaps=len(U.relists), corp_actions=len(A.CORP_ACTIONS))
    res["avg_liquid_per_day"] = {str(y): float(liqdf[(dates.year == y)].sum(axis=1).mean()) for y in range(2021, 2027)}
    # signal coverage inside liquid mask
    sc = {}
    for name, S in sig.items():
        row = {}
        for y in range(2021, 2027):
            mm = dates.year == y
            den = liqdf[mm].values.sum()
            row[str(y)] = float((S[mm].notna() & liqdf[mm]).values.sum() / den) if den else None
        sc[name] = row
    res["signal_coverage_share_of_liquid"] = sc

    flags_daily = np.ones(len(dates), bool)
    books = {}
    table = {}
    for name, S in sig.items():
        wt = "iv" if name.startswith("S5") else "ew"
        for rb in (1, 3):
            W = build_weights(U, S, liqdf, rb, wt)
            for lag in (1, 4):
                pr = U.periods[lag]
                bk = A.run_book(W, pr["lag"], pr["ret"], pr["fund"], pr["alive"], flags_daily)
                books[(name, rb, lag)] = bk
        print("book", name, round(time.time() - t0), flush=True)

    def window_for(name):
        return OOS

    for (name, rb, lag), bk in books.items():
        key = f"{name}|hold{rb}|lag{lag}h"
        row = {}
        for rt in (4, 10, 16):
            net = A.net_flat(bk, rt)
            st = stats(U, net, *OOS, boot=(rt == 10))
            row[f"rt{rt}"] = st
        for cap in (50e3, 250e3, 1e6):
            net, _ = A.net_impact(U, bk, lag, cap)
            row[f"impact_{int(cap/1e3)}k"] = stats(U, net, *OOS, boot=False)
        net10 = A.net_flat(bk, 10)
        row["is_2021_2022"] = stats(U, net10, *IS, boot=False)
        m = (dates >= OOS[0]) & (dates <= OOS[1])
        yrs = (m.sum()) / ANN
        row["attrib_oos_annual"] = dict(price=float(bk["gross"][m].sum() / yrs), funding=float(bk["funding"][m].sum() / yrs),
                                        cost10=float(bk["turnover"][m].sum() * 10 / 2 / 1e4 / yrs),
                                        turnover_per_day=float(bk["turnover"][m].mean()),
                                        gross_exposure=float(bk["gexp"][m].mean()))
        row["attrib_by_year"] = {}
        for y in range(2022, 2027):
            my = m & (dates.year == y)
            yy = my.sum() / ANN
            if my.sum():
                row["attrib_by_year"][str(y)] = dict(price=float(bk["gross"][my].sum() / yy), funding=float(bk["funding"][my].sum() / yy))
        table[key] = row
    res["table"] = table

    # permutation placebo on primary configs (hold1, lag1h, 10bps): shuffle scores across coins within each day
    plac = {}
    rng = np.random.default_rng(119)
    NP = 200
    for name, S in sig.items():
        wt = "iv" if name.startswith("S5") else "ew"
        obs = table[f"{name}|hold1|lag1h"]["rt10"]["sharpe"]
        Sv = S.where(liqdf).values
        sims = []
        for i in range(NP):
            P = Sv.copy()
            for t in range(P.shape[0]):
                ok = np.where(np.isfinite(P[t]))[0]
                if len(ok) > 1:
                    P[t, ok] = P[t, rng.permutation(ok)]
            W = build_weights(U, pd.DataFrame(P, index=dates, columns=syms), liqdf, 1, wt)
            pr = U.periods[1]
            bk = A.run_book(W, pr["lag"], pr["ret"], pr["fund"], pr["alive"], flags_daily)
            sims.append(stats(U, A.net_flat(bk, 10), *OOS, boot=False)["sharpe"])
        sims = np.array(sims)
        plac[name] = dict(observed=obs, placebo_mean=float(sims.mean()), placebo_p95=float(np.percentile(sims, 95)),
                          p_perm=float((1 + (sims >= obs).sum()) / (NP + 1)))
        print("placebo", name, plac[name], round(time.time() - t0), flush=True)
    res["placebo"] = plac

    prim = list(sig.keys())
    pv = [table[f"{n}|hold1|lag1h"]["rt10"]["p_one_sided"] for n in prim]
    q = bh(pv)
    res["bh_primary"] = {n: dict(p=float(p), q=float(qq)) for n, p, qq in zip(prim, pv, q)}
    allk = [k for k in table]
    qa = bh([table[k]["rt10"]["p_one_sided"] for k in allk])
    res["bh_all_configs"] = {k: float(v) for k, v in zip(allk, qa)}
    res["runtime_s"] = round(time.time() - t0)
    json.dump(res, open(os.path.join(D119, "results.json"), "w"), indent=1, default=float)
    print("saved", res["runtime_s"], flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "evaluate"
    if cmd == "download":
        download()
    else:
        evaluate()
