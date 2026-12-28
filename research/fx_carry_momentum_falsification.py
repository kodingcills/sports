#!/usr/bin/env python3
"""G10 + major FX interest-rate carry, FX momentum (CS & TSMOM), vol-filtered carry and carry+trend falsification.

$0 offline study. Public FRED CSV endpoints only (data/spl125/*.csv) plus cached SPY bars (data/spl117/yahoo_SPY.json.gz).

Reproduce:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/fx_carry_momentum_falsification.py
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
DATA = ROOT / "data" / "spl125"
OUT = DATA / "results.json"
ANN = 252
SEED = 20261228
N_BOOT = 2000
BLOCK = 20
START = pd.Timestamp("2000-01-03")
IS_END = pd.Timestamp("2020-12-31")
OOS_START = pd.Timestamp("2021-01-04")
RATE_LAG_DAYS = 45  # monthly observation for month M usable from (end of month M) + 45 days

# series id -> (currency, quote direction)
SPOT = {
    "DEXUSEU": ("EUR", "usd_per_fc"),
    "DEXUSUK": ("GBP", "usd_per_fc"),
    "DEXUSAL": ("AUD", "usd_per_fc"),
    "DEXUSNZ": ("NZD", "usd_per_fc"),
    "DEXJPUS": ("JPY", "fc_per_usd"),
    "DEXCAUS": ("CAD", "fc_per_usd"),
    "DEXSZUS": ("CHF", "fc_per_usd"),
    "DEXNOUS": ("NOK", "fc_per_usd"),
    "DEXSDUS": ("SEK", "fc_per_usd"),
    "DEXMXUS": ("MXN", "fc_per_usd"),
    "DEXBZUS": ("BRL", "fc_per_usd"),
    "DEXSFUS": ("ZAR", "fc_per_usd"),
    "DEXKOUS": ("KRW", "fc_per_usd"),
}
G10 = ["EUR", "JPY", "GBP", "CAD", "AUD", "CHF", "NZD", "NOK", "SEK"]
EM = ["MXN", "BRL", "ZAR", "KRW"]
ALL_CCY = G10 + EM
UNIVERSES = {"G10": G10, "G10EM": G10 + EM}

RATE_OECD = {
    "USD": "IR3TIB01USM156N", "EUR": "IR3TIB01EZM156N", "JPY": "IR3TIB01JPM156N", "GBP": "IR3TIB01GBM156N",
    "CAD": "IR3TIB01CAM156N", "AUD": "IR3TIB01AUM156N", "CHF": "IR3TIB01CHM156N", "NZD": "IR3TIB01NZM156N",
    "NOK": "IR3TIB01NOM156N", "SEK": "IR3TIB01SEM156N", "MXN": "IR3TIB01MXM156N", "ZAR": "IR3TIB01ZAM156N",
    "KRW": "IR3TIB01KRM156N",
}

COSTS = {
    "inst_2bps_0bp": (2.0, 0.0),
    "inst_2bps_25bp": (2.0, 25.0),
    "retail_5bps_50bp": (5.0, 50.0),
    "retail_5bps_100bp": (5.0, 100.0),
}
PRIMARY = "retail_5bps_50bp"


def fred(series_id):
    d = pd.read_csv(DATA / f"{series_id}.csv", na_values=["."], index_col=0, parse_dates=True).iloc[:, 0]
    return d.astype(float).sort_index()


# ------------------------------------------------------------------ data
def load_spots():
    cols, meta = {}, {}
    for sid, (ccy, direction) in SPOT.items():
        s = fred(sid)
        raw_last = s.dropna().index[-1]
        usd_per_fc = s if direction == "usd_per_fc" else 1.0 / s
        cols[ccy] = usd_per_fc
        meta[ccy] = {"series": sid, "direction": direction, "last_obs": str(raw_last.date())}
    df = pd.DataFrame(cols)
    df = df[df.index >= "1998-06-01"]
    # FRED H.10 holidays are all-NaN rows; drop them. No partial gaps expected.
    df = df.dropna(how="all")
    partial = int(df.isna().any(axis=1).sum())
    df = df.ffill()
    return df, meta, partial


def monthly_available(series_id):
    """Monthly series -> daily step series indexed by availability date (month end + 45 days)."""
    s = fred(series_id).dropna()
    month_end = s.index + pd.offsets.MonthEnd(0)
    avail = month_end + pd.Timedelta(days=RATE_LAG_DAYS)
    out = pd.Series(s.values, index=avail)
    return out[~out.index.duplicated(keep="last")].sort_index()


def daily_available(series_id):
    """Daily rate known with a 1-business-day lag."""
    s = fred(series_id).dropna()
    return pd.Series(s.values, index=s.index + pd.Timedelta(days=1)).sort_index()


def asof(series, cal):
    idx = series.index.union(cal)
    return series.reindex(idx).ffill().reindex(cal)


def build_rates(cal):
    notes = {}
    rates = {}
    for ccy, sid in RATE_OECD.items():
        rates[ccy] = asof(monthly_available(sid), cal)
        notes[ccy] = sid
    # Japan: OECD 3m interbank starts 2002-04 -> backfill with OECD JP immediate (call) rate + trailing spread
    jp_call = asof(monthly_available("IRSTCI01JPM156N"), cal)
    jp3 = rates["JPY"]
    first_jp3 = jp3.first_valid_index()
    spread = (jp3 - jp_call)[first_jp3:first_jp3 + pd.Timedelta(days=365)].mean()
    pre = cal < first_jp3
    rates["JPY"] = jp3.where(~pre, jp_call + spread)
    notes["JPY"] = f"IR3TIB01JPM156N from {first_jp3.date()}; before: IRSTCI01JPM156N + {spread:.3f}pp"
    # Brazil: no OECD 3m interbank on FRED -> OECD immediate rate
    rates["BRL"] = asof(monthly_available("IRSTCI01BRM156N"), cal)
    notes["BRL"] = "IRSTCI01BRM156N (OECD immediate rate)"
    # Euro area & UK: OECD 3m stops 2026-01 -> splice daily ESTR / SONIA after the last OECD value goes stale
    for ccy, sid in (("EUR", "ECBESTRVOLWGTTRMDMNRT"), ("GBP", "IUDSOIA")):
        oecd = rates[ccy]
        last_oecd_month = fred(RATE_OECD[ccy]).dropna().index[-1]
        stale_from = (last_oecd_month + pd.offsets.MonthEnd(1)) + pd.Timedelta(days=RATE_LAG_DAYS + 1)
        proxy = asof(daily_available(sid), cal)
        # spread estimated on the 12 months before the splice date (known at splice time)
        win = (cal >= stale_from - pd.Timedelta(days=365)) & (cal < stale_from)
        spr = float((oecd[win] - proxy[win]).mean())
        after = cal >= stale_from
        rates[ccy] = oecd.where(~after, proxy + spr)
        notes[ccy] = f"{RATE_OECD[ccy]} until {pd.Timestamp(stale_from).date()}; then {sid} (1d lag) + {spr:.3f}pp"
    R = pd.DataFrame(rates) / 100.0
    return R, notes


def load_spy():
    d = json.loads(gzip.open(ROOT / "data" / "spl117" / "yahoo_SPY.json.gz").read())["chart"]["result"][0]
    idx = pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    s = pd.Series(d["indicators"]["adjclose"][0]["adjclose"], index=idx).dropna()
    s = s[~s.index.duplicated(keep="last")]
    return s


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


def ann_ret(r):
    return float(pd.Series(r).mean() * ANN)


def ann_vol(r):
    return float(pd.Series(r).std(ddof=1) * math.sqrt(ANN))


def maxdd(r):
    eq = (1 + pd.Series(r).dropna()).cumprod()
    return float((eq / eq.cummax() - 1).min())


def block_boot(r, rng, n_boot=N_BOOT, block=BLOCK):
    x = np.asarray(pd.Series(r).dropna(), float)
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


# ------------------------------------------------------------------ simulation
def simulate(target, reb_mask, ret, dt, cost_bps, haircut_bp, scale=None, drift=True):
    """target: DataFrame of desired weights on rebalance dates (NaN elsewhere).
    Positions set at close of rebalance day t earn returns from t to t+1.
    scale: optional daily exposure multiplier (value at close t applies to holding over t->t+1)."""
    cols = ret.columns
    T = target.reindex(columns=cols).values
    R = ret[cols].fillna(0.0).values
    n, k = R.shape
    rb = np.asarray(reb_mask, bool)
    sc = np.ones(n) if scale is None else np.asarray(scale, float)
    dts = np.asarray(dt, float)
    h = np.zeros(k)
    base = np.zeros(k)
    out = np.zeros(n)
    turn_tot = 0.0
    gross_sum = 0.0
    for t in range(n - 1):
        cost = 0.0
        if rb[t] and not np.all(np.isnan(T[t])):
            base = np.nan_to_num(T[t])
        new = base * sc[t]
        traded = np.abs(new - h).sum()
        if traded > 0:
            cost = traded * cost_bps / 1e4
            turn_tot += traded
        h = new
        pnl = float(np.dot(h, R[t + 1]))
        gross = np.abs(h).sum()
        gross_sum += gross
        fin = gross * haircut_bp / 1e4 * dts[t + 1] / 365.0
        out[t + 1] = pnl - cost - fin
        if drift:
            denom = 1.0 + pnl
            h = h * (1.0 + R[t + 1]) / denom if denom > 0 else h
            # base drifts proportionally so that a scale change resizes the drifted book
            if sc[t] != 0:
                base = h / sc[t]
    yrs = n / ANN
    return pd.Series(out, index=ret.index), {"turnover_per_yr": turn_tot / yrs, "avg_gross": gross_sum / n}


def period_end_mask(index, freq):
    s = pd.Series(np.arange(len(index)), index=index)
    if freq == "M":
        key = index.to_period("M")
    elif freq == "W":
        key = index.to_period("W-FRI")
    else:
        raise ValueError(freq)
    last = s.groupby(key).transform("max")
    return (s == last).values


def ls_weights(score, universe, reb, weighting, vol, k=3, exclude=()):
    """Long top-k / short bottom-k by score (higher = long)."""
    cols = [c for c in universe if c not in exclude]
    W = pd.DataFrame(np.nan, index=score.index, columns=ALL_CCY)
    kk = min(k, len(cols) // 2)
    for i in np.where(reb)[0]:
        s = score.iloc[i][cols].dropna()
        if len(s) < 2 * kk:
            continue
        s = s.sort_values()
        shorts = list(s.index[:kk])
        longs = list(s.index[-kk:])
        w = pd.Series(0.0, index=ALL_CCY)
        if weighting == "EW":
            w[longs] = 1.0 / kk
            w[shorts] = -1.0 / kk
        else:
            v = vol.iloc[i]
            il = 1.0 / v[longs]
            isr = 1.0 / v[shorts]
            if il.isna().any() or isr.isna().any():
                continue
            w[longs] = il / il.sum()
            w[shorts] = -isr / isr.sum()
        W.iloc[i] = w
    return W


def tsmom_weights(tri, ret, universe, reb, horizons, vol, target_vol=0.10, cap=3.0, exclude=()):
    cols = [c for c in universe if c not in exclude]
    sig = None
    for hz in horizons:
        past = tri / tri.shift(hz) - 1.0
        sg = np.sign(past)
        sig = sg if sig is None else sig + sg
    sig = sig / len(horizons)
    W = pd.DataFrame(np.nan, index=tri.index, columns=ALL_CCY)
    for i in np.where(reb)[0]:
        s = sig.iloc[i][cols]
        v = vol.iloc[i][cols]
        if s.isna().any() or v.isna().any():
            continue
        pos = (s * target_vol / v).clip(-cap, cap) / len(cols)
        w = pd.Series(0.0, index=ALL_CCY)
        w[cols] = pos
        W.iloc[i] = w
    return W


def expanding_pct(x, min_obs=252):
    v = x.values.astype(float)
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        if i + 1 < min_obs or not np.isfinite(v[i]):
            continue
        hist = v[: i + 1]
        hist = hist[np.isfinite(hist)]
        out[i] = (hist <= v[i]).mean()
    return pd.Series(out, index=x.index)


def combine(Wa, Wb, reb):
    W = pd.DataFrame(np.nan, index=Wa.index, columns=Wa.columns)
    for i in np.where(reb)[0]:
        a, b = Wa.iloc[i], Wb.iloc[i]
        if a.isna().all() or b.isna().all():
            continue
        W.iloc[i] = 0.5 * a.fillna(0) + 0.5 * b.fillna(0)
    return W


# ------------------------------------------------------------------ main
def main():
    rng = np.random.default_rng(SEED)
    spots, meta, partial = load_spots()
    cal = spots.index
    rates, rate_notes = build_rates(cal)
    end = cal[-1]

    dt = pd.Series(cal, index=cal).diff().dt.days.fillna(0)
    spot_ret = spots.pct_change(fill_method=None)
    # carry accrual over (t-1, t] uses rates known at t-1
    carry_acc = rates.shift(1).sub(rates["USD"].shift(1), axis=0).mul(dt / 365.0, axis=0)
    total_ret = spot_ret + carry_acc[spots.columns]
    tri = (1 + total_ret.fillna(0)).cumprod()
    vol60 = total_ret.rolling(60, min_periods=40).std() * math.sqrt(ANN)

    res = {"data": {"spot_meta": meta, "partial_missing_rows": partial, "last_fx_date": str(end.date()),
                    "rate_notes": rate_notes, "rate_lag_days_after_month_end": RATE_LAG_DAYS}}

    # ---- sanity: spot levels (USD per 1 foreign unit)
    sanity = {}
    for label, a, b in (("2024-01", "2024-01-01", "2024-01-31"), ("2026-12", "2026-12-01", "2026-12-31")):
        sanity[label] = spots[a:b].mean().round(6).to_dict()
    res["spot_sanity_usd_per_fc"] = sanity

    # ---- sanity: manual carry checks
    checks = {}
    def cum(c, a, b):
        x = total_ret[c][a:b]
        return {"total": float((1 + x).prod() - 1), "spot": float((1 + spot_ret[c][a:b]).prod() - 1),
                "carry_sum": float(carry_acc[c][a:b].sum()),
                "avg_rate_diff_pp": float((rates[c] - rates["USD"])[a:b].mean() * 100)}
    m = cum("MXN", "2023-01-01", "2023-12-31")
    j = cum("JPY", "2023-01-01", "2023-12-31")
    checks["long_MXN_short_JPY_2023"] = {"MXN": m, "JPY": j, "pair_total_approx": m["total"] - j["total"]}
    checks["long_JPY_2022_2023"] = cum("JPY", "2022-01-01", "2023-12-31")
    checks["long_MXN_2022_2023"] = cum("MXN", "2022-01-01", "2023-12-31")
    res["carry_checks"] = checks

    # rate snapshot
    snap = {}
    for d in ("2000-06-30", "2010-06-30", "2021-06-30", "2024-06-28", str(end.date())):
        snap[d] = (rates.loc[:d].iloc[-1] * 100).round(3).to_dict()
    res["rate_snapshot_pct"] = snap

    # ---- filters (known at close t)
    vix = fred("VIXCLS").reindex(cal.union(fred("VIXCLS").index)).ffill().reindex(cal)
    basket = spot_ret[G10].mean(axis=1)
    bvol20 = basket.rolling(20, min_periods=15).std() * math.sqrt(ANN)
    pct_vix = expanding_pct(vix)
    pct_bv = expanding_pct(bvol20)
    filters = {
        "vixQ75": (pct_vix >= 0.75),
        "vixQ90": (pct_vix >= 0.90),
        "bvolQ75": (pct_bv >= 0.75),
        "bvolQ90": (pct_bv >= 0.90),
    }
    scales = {k: pd.Series(np.where(v.values, 0.0, 1.0), index=cal) for k, v in filters.items()}
    res["filter_share_flat"] = {k: float(v[v.index >= START].mean()) for k, v in filters.items()}

    rebM = period_end_mask(cal, "M")
    rebW = period_end_mask(cal, "W")
    H = {"1m": 21, "3m": 63, "6m": 126, "12m": 252}

    # ---- pre-registered sleeves
    sleeves = {}  # name -> (weights, reb, scale or None, universe)
    for uni, cols in UNIVERSES.items():
        for freq, reb in (("M", rebM), ("W", rebW)):
            for wt in ("EW", "IV"):
                sleeves[f"carry_{uni}_{freq}_{wt}"] = (ls_weights(rates[cols], cols, reb, wt, vol60), reb, None, uni)
        base = ls_weights(rates[cols], cols, rebM, "EW", vol60)
        for fname, sc in scales.items():
            sleeves[f"carryfilt_{uni}_{fname}"] = (base, rebM, sc, uni)
        for hz in ("1m", "3m", "6m", "12m"):
            sleeves[f"tsmom_{uni}_{hz}"] = (tsmom_weights(tri, total_ret, cols, rebM, [H[hz]], vol60), rebM, None, uni)
        tsm = tsmom_weights(tri, total_ret, cols, rebM, [H["1m"], H["3m"], H["12m"]], vol60)
        sleeves[f"tsmom_{uni}_multi"] = (tsm, rebM, None, uni)
        for hz in ("1m", "3m", "12m"):
            score = tri / tri.shift(H[hz]) - 1.0
            sleeves[f"csmom_{uni}_{hz}"] = (ls_weights(score, cols, rebM, "EW", vol60), rebM, None, uni)
        sleeves[f"combo_{uni}_carry_tsmom"] = (combine(base, tsm, rebM), rebM, None, uni)
    res["n_sleeves"] = len(sleeves)

    spy = load_spy()
    spy_ret = spy.pct_change(fill_method=None)

    eval_mask = (cal >= START) & (cal <= end)
    results = {}
    series_store = {}
    for name, (W, reb, sc, uni) in sleeves.items():
        results[name] = {"universe": uni}
        for cname, (cb, hc) in COSTS.items():
            r, info = simulate(W, reb, total_ret, dt, cb, hc, None if sc is None else sc.values)
            r = r[eval_mask]
            series_store[(name, cname)] = r
            entry = {"turnover_per_yr": info["turnover_per_yr"], "avg_gross": info["avg_gross"]}
            for per, a, b in (("IS", START, IS_END), ("OOS", OOS_START, end), ("FULL", START, end)):
                x = r[(r.index >= a) & (r.index <= b)]
                entry[per] = {"cagr": cagr(x), "ann_ret": ann_ret(x), "ann_vol": ann_vol(x), "sharpe": sharpe(x),
                              "maxdd": maxdd(x), "n_days": int(len(x))}
            results[name][cname] = entry

    # bootstrap on primary cost, OOS and IS; BH across sleeves on OOS one-sided p (mean > 0)
    names = list(sleeves)
    for name in names:
        for per, a, b in (("IS", START, IS_END), ("OOS", OOS_START, end)):
            x = series_store[(name, PRIMARY)]
            x = x[(x.index >= a) & (x.index <= b)]
            sh, mu = block_boot(x, rng)
            results[name][f"boot_{per}"] = {
                "sharpe_ci": [float(np.nanpercentile(sh, 2.5)), float(np.nanpercentile(sh, 97.5))],
                "p_one_sided_mean_gt0": float((mu <= 0).mean()),
            }
        # also institutional 2bps/25bp OOS bootstrap for context
        x = series_store[(name, "inst_2bps_25bp")]
        x = x[(x.index >= OOS_START) & (x.index <= end)]
        sh, mu = block_boot(x, rng)
        results[name]["boot_OOS_inst25"] = {"sharpe_ci": [float(np.nanpercentile(sh, 2.5)), float(np.nanpercentile(sh, 97.5))],
                                            "p_one_sided_mean_gt0": float((mu <= 0).mean())}
        r = series_store[(name, PRIMARY)]
        o = r[r.index >= OOS_START]
        # yearly
        results[name]["yearly"] = {str(y): float((1 + g).prod() - 1) for y, g in r.groupby(r.index.year)}
        # SPY correlation
        j = pd.concat([r, spy_ret], axis=1, keys=["s", "spy"], sort=True).dropna()
        jo = j[j.index >= OOS_START]
        results[name]["corr_spy_full_since2008"] = float(j["s"].corr(j["spy"]))
        results[name]["corr_spy_oos"] = float(jo["s"].corr(jo["spy"]))
        # stress windows
        for lab, a, b in (("aug2024_unwind", "2024-07-15", "2024-08-15"), ("y2022", "2022-01-01", "2022-12-31"),
                          ("gfc_2008", "2008-08-01", "2009-03-31"), ("covid_2020", "2020-02-15", "2020-04-30")):
            w = r[(r.index >= a) & (r.index <= b)]
            results[name][f"window_{lab}"] = {"ret": float((1 + w).prod() - 1), "maxdd": maxdd(w)}
    q_oos = bh([results[n]["boot_OOS"]["p_one_sided_mean_gt0"] for n in names])
    q_is = bh([results[n]["boot_IS"]["p_one_sided_mean_gt0"] for n in names])
    q_inst = bh([results[n]["boot_OOS_inst25"]["p_one_sided_mean_gt0"] for n in names])
    for n, a, b, c in zip(names, q_oos, q_is, q_inst):
        results[n]["bh_q_oos_primary"] = float(a)
        results[n]["bh_q_is_primary"] = float(b)
        results[n]["bh_q_oos_inst25"] = float(c)

    # ---- concentration: drop JPY, drop MXN (all sleeves, primary cost)
    conc = {}
    for name, (W0, reb, sc, uni) in sleeves.items():
        conc[name] = {}
        cols = UNIVERSES[uni]
        for drop in ("JPY", "MXN"):
            if drop not in cols:
                continue
            ex = (drop,)
            if name.startswith("carryfilt_"):
                W = ls_weights(rates[cols], cols, rebM, "EW", vol60, exclude=ex)
            elif name.startswith("carry_"):
                _, _, freq, wt = name.split("_")
                W = ls_weights(rates[cols], cols, reb, wt, vol60, exclude=ex)
            elif name.startswith("tsmom_"):
                hz = name.split("_")[-1]
                hs = [H["1m"], H["3m"], H["12m"]] if hz == "multi" else [H[hz]]
                W = tsmom_weights(tri, total_ret, cols, rebM, hs, vol60, exclude=ex)
            elif name.startswith("csmom_"):
                hz = name.split("_")[-1]
                score = tri / tri.shift(H[hz]) - 1.0
                W = ls_weights(score, cols, rebM, "EW", vol60, exclude=ex)
            else:
                base = ls_weights(rates[cols], cols, rebM, "EW", vol60, exclude=ex)
                tsm = tsmom_weights(tri, total_ret, cols, rebM, [H["1m"], H["3m"], H["12m"]], vol60, exclude=ex)
                W = combine(base, tsm, rebM)
            cb, hc = COSTS[PRIMARY]
            r, _ = simulate(W, reb, total_ret, dt, cb, hc, None if sc is None else sc.values)
            o = r[(r.index >= OOS_START) & (r.index <= end)]
            i_ = r[(r.index >= START) & (r.index <= IS_END)]
            conc[name][f"ex_{drop}"] = {"oos_sharpe": sharpe(o), "oos_cagr": cagr(o), "is_sharpe": sharpe(i_)}
    res["concentration"] = conc
    res["sleeves"] = results

    # currency standalone OOS total returns (context)
    res["currency_total_return"] = {}
    for c in spots.columns:
        x = total_ret[c]
        res["currency_total_return"][c] = {
            "IS": float((1 + x[(x.index >= START) & (x.index <= IS_END)]).prod() - 1),
            "OOS": float((1 + x[(x.index >= OOS_START) & (x.index <= end)]).prod() - 1),
        }

    # ---- diagnostics for the G10+EM carry candidate (post-hoc, not pre-registered)
    diag = {}
    cb, hc = COSTS[PRIMARY]
    baseW = ls_weights(rates[G10 + EM], G10 + EM, rebM, "EW", vol60)
    rr, _ = simulate(baseW, rebM, total_ret, dt, cb, hc)
    held = baseW.ffill().shift(1).fillna(0.0)
    contrib = held * total_ret.fillna(0.0)
    oos_c = contrib[(contrib.index >= OOS_START)]
    is_c = contrib[(contrib.index >= START) & (contrib.index <= IS_END)]
    diag["arith_contribution_oos"] = (oos_c.sum()).round(4).to_dict()
    diag["arith_contribution_is"] = (is_c.sum()).round(4).to_dict()
    diag["share_months_long_oos"] = (held[held.index >= OOS_START] > 0).mean().round(3).to_dict()
    diag["share_months_short_oos"] = (held[held.index >= OOS_START] < 0).mean().round(3).to_dict()
    diag["share_months_long_is"] = (held[(held.index >= START) & (held.index <= IS_END)] > 0).mean().round(3).to_dict()
    diag["share_months_short_is"] = (held[(held.index >= START) & (held.index <= IS_END)] < 0).mean().round(3).to_dict()
    # spot vs carry split of OOS pnl
    diag["oos_spot_component"] = float((held * spot_ret.fillna(0.0))[OOS_START:].sum().sum())
    diag["oos_carry_component"] = float((held * carry_acc[spots.columns].fillna(0.0))[OOS_START:].sum().sum())
    # drop each EM currency / both BRL and MXN
    drops = {}
    for ex in [("BRL",), ("ZAR",), ("KRW",), ("BRL", "MXN"), ("MXN", "JPY"), ("BRL", "ZAR", "KRW", "MXN")]:
        W = ls_weights(rates[G10 + EM], G10 + EM, rebM, "EW", vol60, exclude=ex)
        r2, _ = simulate(W, rebM, total_ret, dt, cb, hc)
        o = r2[(r2.index >= OOS_START)]
        i_ = r2[(r2.index >= START) & (r2.index <= IS_END)]
        sh, mu = block_boot(o, rng)
        drops["ex_" + "_".join(ex)] = {"oos_sharpe": sharpe(o), "oos_cagr": cagr(o), "is_sharpe": sharpe(i_),
                                       "oos_ci": [float(np.nanpercentile(sh, 2.5)), float(np.nanpercentile(sh, 97.5))],
                                       "p": float((mu <= 0).mean()),
                                       "oos_years": {str(y): float((1 + g).prod() - 1) for y, g in o.groupby(o.index.year)}}
    diag["drops"] = drops
    # sub-periods of the base sleeve
    subs = {}
    for a, b in (("2000", "2005"), ("2006", "2010"), ("2011", "2015"), ("2016", "2020"), ("2021", "2026")):
        x = rr[(rr.index >= a + "-01-01") & (rr.index <= b + "-12-31")]
        subs[a + "-" + b] = {"sharpe": sharpe(x), "cagr": cagr(x), "maxdd": maxdd(x)}
    diag["subperiods"] = subs
    # vol-matched comparison: OOS vol and return
    o = rr[rr.index >= OOS_START]
    diag["oos_vol"] = ann_vol(o)
    diag["oos_maxdd"] = maxdd(o)
    res["diag_carry_G10EM_M_EW"] = diag

    OUT.write_text(json.dumps(res, indent=1, default=str))

    # ---- console summary
    print("last FX date", end.date(), "partial rows", partial)
    print("spot sanity", json.dumps(sanity, indent=0))
    print("checks", json.dumps(checks, indent=0))
    print("rates", json.dumps(rate_notes, indent=0))
    print("snap", json.dumps(snap, indent=0))
    print(f"{'sleeve':32s} {'IS_sr':>6s} {'OOS_sr':>6s} {'OOSci':>15s} {'p':>6s} {'q':>6s} {'OOScagr':>8s} {'mdd':>7s} {'inst25':>6s} {'r100':>6s} {'turn':>6s} {'gross':>5s}")
    for n in names:
        e = results[n]
        p = e[PRIMARY]
        ci = e["boot_OOS"]["sharpe_ci"]
        print(f"{n:32s} {p['IS']['sharpe']:6.2f} {p['OOS']['sharpe']:6.2f} [{ci[0]:6.2f},{ci[1]:6.2f}] {e['boot_OOS']['p_one_sided_mean_gt0']:6.3f} {e['bh_q_oos_primary']:6.3f} {p['OOS']['cagr']*100:7.2f}% {p['OOS']['maxdd']*100:6.1f}% {e['inst_2bps_25bp']['OOS']['sharpe']:6.2f} {e['retail_5bps_100bp']['OOS']['sharpe']:6.2f} {p['turnover_per_yr']:6.1f} {p['avg_gross']:5.2f}")


if __name__ == "__main__":
    main()

