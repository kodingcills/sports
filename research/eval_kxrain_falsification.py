#!/usr/bin/env python3
"""Leak-free out-of-sample falsification of WeatherNext 3 precipitation edge on Kalshi KXRAIN.

Dev window only: climate_date <= 2026-12-18. Expanding-window temporal blocks with a 2-day purge gap.
Compares the Kalshi market mid against (a) a pure WN3 precip model and (b) a stacked market+WN3 model,
then prices taker trades net of the Kalshi taker fee, half-spread and slippage stress, with a
quarter-Kelly $5k bankroll simulation. Offline; no network; no src/ edits.
Writes data/kxrain/kxrain_falsification_results.json and data/kxrain/kxrain_oos_preds.parquet.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

REPO = Path("/Users/tofuinparis/Projects/sports")
D = REPO / "data" / "kxrain"
DATA = D / "kxrain_dataset.parquet"
OUT = D / "kxrain_falsification_results.json"
PREDS = D / "kxrain_oos_preds.parquet"
DEPTH = REPO / "data" / "audit_kalshi_weather_capacity_kxrain_depth.json"
END = dt.date(2026, 12, 18)
EPS = 1e-4
SEED = 7
N_BOOT = 2000

LGB_PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=40,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                  num_threads=2, verbose=-1, seed=SEED, deterministic=True)


def fee(p):
    """Kalshi taker fee per contract, ceil to cent of 0.07*p*(1-p) (1-lot conservative)."""
    p = np.asarray(p, dtype="float64")
    return np.ceil(np.round(0.07 * p * (1 - p) * 100.0, 9)) / 100.0


def logit(p):
    p = np.clip(np.asarray(p, dtype="float64"), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def logloss(y, p):
    p = np.clip(np.asarray(p, dtype="float64"), EPS, 1 - EPS)
    y = np.asarray(y, dtype="float64")
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def calib_table(y, p, bins=(0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001)):
    y = np.asarray(y)
    p = np.asarray(p)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            out.append({"bin": f"[{lo:.2f},{hi:.2f})", "n": int(m.sum()), "mean_p": round(float(p[m].mean()), 4),
                        "obs": round(float(y[m].mean()), 4)})
    return out


def block_boot_delta(df, col_a, col_b, n_boot=N_BOOT, block_len=3, seed=SEED):
    """Date-block bootstrap of mean per-row (logloss_a - logloss_b); positive => b better than a."""
    y = df["y"].to_numpy(float)
    def ll(p):
        p = np.clip(p, EPS, 1 - EPS)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    d = ll(df[col_a].to_numpy(float)) - ll(df[col_b].to_numpy(float))
    dates = df["climate_date"].to_numpy()
    ud = np.unique(dates)
    idx = {u: np.where(dates == u)[0] for u in ud}
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(len(ud) / block_len))
    stats = []
    for _ in range(n_boot):
        starts = rng.integers(0, len(ud), nb)
        pick = np.concatenate([np.arange(s, s + block_len) % len(ud) for s in starts])[: len(ud)]
        ii = np.concatenate([idx[ud[k]] for k in pick])
        stats.append(d[ii].mean())
    stats = np.array(stats)
    return {"delta_ll_a_minus_b": round(float(d.mean()), 5), "ci95": [round(float(np.percentile(stats, 2.5)), 5),
            round(float(np.percentile(stats, 97.5)), 5)], "p_b_better": round(float((stats > 0).mean()), 4)}


def boot_daily(daily, n_boot=N_BOOT, block_len=3, seed=SEED):
    v = np.asarray(daily, float)
    if len(v) == 0:
        return None
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(len(v) / block_len))
    ms = []
    for _ in range(n_boot):
        starts = rng.integers(0, len(v), nb)
        pick = np.concatenate([np.arange(s, s + block_len) % len(v) for s in starts])[: len(v)]
        ms.append(v[pick].mean())
    return [round(float(np.percentile(ms, 2.5)), 2), round(float(np.percentile(ms, 97.5)), 2)]


# ---------------- features ----------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in [c for c in df.columns if c.endswith("_in")]:
        df["l_" + c] = np.log1p(df[c].clip(lower=0) * 100)  # log1p of hundredths of an inch
    df["doy"] = pd.to_datetime(df["climate_date"]).dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * df["doy"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["doy"] / 365.25)
    df["stn_code"] = df["station_id"].astype("category").cat.codes
    df["hour10"] = (df["local_hour"] == 10).astype(int)
    df["logit_mid"] = logit(df["mid"])
    df["spread_c"] = df["spread"] * 100
    df["l_cumvol"] = np.log1p(df["cum_volume_to_anchor"].fillna(0))
    # spread of WN3 hourly stats as a proxy for ensemble uncertainty
    df["d0_spread_p90_p10_in"] = df["d0_day_p90_in"] - df["d0_day_p10_in"]
    df["d0_wet_hours_mean"] = df["d0_nhr_mean_ge_trace"]
    return df


WN_FEATS = (
    [f"l_d0_day_{s}_in" for s in ("mean", "p10", "p25", "p50", "p75", "p90")]
    + [f"l_d0_maxhr_{s}_in" for s in ("mean", "p50", "p90")]
    + [f"d0_nhr_{s}_ge_trace" for s in ("mean", "p50", "p90")]
    + ["l_d0_first6h_mean_in", "l_d0_after6h_mean_in", "d0_spread_p90_p10_in"]
    + [f"l_p17_day_{s}_in" for s in ("mean", "p50", "p90")]
    + ["l_p17_maxhr_mean_in", "rev_day_mean_in", "rev_day_p50_in", "rev_day_p90_in", "rev_maxhr_mean_in"]
    + ["doy_sin", "doy_cos", "stn_code"]
)
MKT_FEATS = ["logit_mid", "spread_c", "l_cumvol"]


def fit_predict(train, test, feats, init_score_train=None, init_score_test=None, rounds=400):
    # internal temporal validation for early stopping: last 20% of training dates
    tdates = np.sort(train["climate_date"].unique())
    cut = tdates[int(len(tdates) * 0.8)]
    tr = train[train["climate_date"] < cut - dt.timedelta(days=1)]
    va = train[train["climate_date"] >= cut]
    if len(va) < 50 or tr["y"].nunique() < 2:
        tr, va = train, None
    cats = ["stn_code"] if "stn_code" in feats else "auto"
    dtr = lgb.Dataset(tr[feats], tr["y"], categorical_feature=cats,
                      init_score=None if init_score_train is None else init_score_train[tr.index])
    cbs = []
    if va is not None:
        dva = lgb.Dataset(va[feats], va["y"], reference=dtr, categorical_feature=cats,
                          init_score=None if init_score_train is None else init_score_train[va.index])
        cbs = [lgb.early_stopping(50, verbose=False)]
        booster = lgb.train(LGB_PARAMS, dtr, num_boost_round=rounds, valid_sets=[dva], callbacks=cbs)
    else:
        booster = lgb.train({**LGB_PARAMS}, dtr, num_boost_round=150)
    raw = booster.predict(test[feats], raw_score=True)
    if init_score_test is not None:
        raw = raw + init_score_test
    return 1 / (1 + np.exp(-raw)), booster.current_iteration()


def make_blocks(dates, n_blocks=6, min_train_frac=0.35):
    ud = np.sort(np.unique(dates))
    start = int(len(ud) * min_train_frac)
    edges = np.linspace(start, len(ud), n_blocks + 1).astype(int)
    return [(ud[edges[i]], ud[edges[i + 1] - 1]) for i in range(n_blocks)]


def walk_forward(df: pd.DataFrame, blocks) -> pd.DataFrame:
    preds = []
    df = df.reset_index(drop=True)
    init = pd.Series(logit(df["mid"]), index=df.index)
    for b, (lo, hi) in enumerate(blocks):
        train = df[df["climate_date"] <= lo - dt.timedelta(days=3)]  # 2-day purge gap
        test = df[(df["climate_date"] >= lo) & (df["climate_date"] <= hi)]
        if len(test) == 0 or len(train) < 200:
            continue
        p_pure, it1 = fit_predict(train, test, WN_FEATS)
        p_stack, it2 = fit_predict(train, test, MKT_FEATS + WN_FEATS, init, init.loc[test.index].to_numpy())
        # market recalibration baseline (logistic on logit_mid + hour), same folds
        p_mcal, _ = fit_predict(train, test, ["logit_mid", "spread_c", "hour10"])
        t = test.copy()
        t["p_pure"] = p_pure
        t["p_stack"] = p_stack
        t["p_mcal"] = p_mcal
        t["block"] = b
        t["train_rows"] = len(train)
        preds.append(t)
        print(f"  block {b} test {lo}..{hi}: train {len(train)} test {len(test)} iters pure={it1} stack={it2}", flush=True)
    return pd.concat(preds, ignore_index=True)


# ---------------- economics ----------------
def trades_for(oos, thr, slip, band=(0.20, 0.80), pcol="p_stack", slip_mult=None, force_side=None):
    """slip: additive cents beyond the touch. slip_mult: if set, pay touch + (slip_mult-1) * full spread
    (1.0x = touch, 1.5x = touch + half spread, 2.0x = touch + full spread). force_side 'no'/'yes' ignores the model."""
    g = oos[(oos["mid"] >= band[0]) & (oos["mid"] <= band[1])].copy()
    rows = []
    for r in g.itertuples(index=False):
        p = getattr(r, pcol)
        if slip_mult is None:
            yes_px = min(0.99, r.yes_ask + slip)
            no_px = min(0.99, (1 - r.yes_bid) + slip)
        else:
            extra = (slip_mult - 1.0) * max(0.0, r.yes_ask - r.yes_bid)
            yes_px = min(0.99, r.yes_ask + extra)
            no_px = min(0.99, (1 - r.yes_bid) + extra)
        ev_yes = p - yes_px - float(fee(yes_px))
        ev_no = (1 - p) - no_px - float(fee(no_px))
        if force_side == "no":
            ev_yes = -1.0
        elif force_side == "yes":
            ev_no = -1.0
        thr_eff = -9.0 if force_side else thr
        if ev_yes >= thr_eff and ev_yes >= ev_no:
            win = r.y == 1
            px, f = yes_px, float(fee(yes_px))
            side = "yes"
        elif ev_no >= thr_eff:
            win = r.y == 0
            px, f = no_px, float(fee(no_px))
            side = "no"
        else:
            continue
        rows.append({"ticker": r.ticker, "climate_date": r.climate_date, "station_id": r.station_id,
                     "local_hour": r.local_hour, "side": side, "p": p, "price": px, "fee": f,
                     "win": int(win), "pnl_ct": (1.0 if win else 0.0) - px - f, "cost_ct": px + f,
                     "mid": r.mid})
    return pd.DataFrame(rows)


def kelly_sim(tr: pd.DataFrame, all_dates, bank0=5000.0, frac=0.25, max_stake_frac=0.05):
    bank = bank0
    peak = bank0
    mdd = 0.0
    daily = {d: 0.0 for d in all_dates}
    stake_tot = 0.0
    n_ct = 0
    if len(tr):
        for d, g in tr.groupby("climate_date"):
            b0 = bank
            day_stake = 0.0
            for r in g.itertuples(index=False):
                c = r.cost_ct
                pw = r.p if r.side == "yes" else 1 - r.p
                b = (1 - c) / c
                k = max(0.0, (pw * (b + 1) - 1) / b) if b > 0 else 0.0
                stake = min(frac * k * b0, max_stake_frac * b0, max(0.0, b0 - day_stake))
                ct = int(stake // c)
                if ct <= 0:
                    continue
                pnl = ct * r.pnl_ct
                bank += pnl
                day_stake += ct * c
                stake_tot += ct * c
                n_ct += ct
                daily[d] = daily.get(d, 0.0) + pnl
            peak = max(peak, bank)
            mdd = max(mdd, (peak - bank) / peak)
    dv = np.array([daily[d] for d in all_dates])
    sd = float(dv.std(ddof=1)) if len(dv) > 1 else 0.0
    sharpe = float(dv.mean() / sd * math.sqrt(365)) if sd > 0 else None
    return {"final_bank": round(bank, 2), "total_pnl": round(bank - bank0, 2),
            "usd_per_day": round(float(dv.mean()), 2), "ci95_usd_per_day": boot_daily(dv),
            "sharpe_annualized": round(sharpe, 2) if sharpe is not None else None,
            "pct_days_traded": round(float((dv != 0).mean()), 3),
            "max_drawdown_pct": round(mdd * 100, 2), "stake_total": round(stake_tot, 2), "contracts": int(n_ct),
            "n_days": int(len(all_dates))}


def flat_stake_sim(tr, all_dates, bank0=5000.0, stake_frac=0.01):
    """Fixed stake of stake_frac * start-of-day bank per trade, integer contracts. For model-free baselines."""
    bank, peak, mdd = bank0, bank0, 0.0
    daily = {d: 0.0 for d in all_dates}
    if len(tr):
        for d, g in tr.groupby("climate_date"):
            b0 = bank
            for r in g.itertuples(index=False):
                ct = int((stake_frac * b0) // r.cost_ct)
                if ct <= 0:
                    continue
                pnl = ct * r.pnl_ct
                bank += pnl
                daily[d] = daily.get(d, 0.0) + pnl
            peak = max(peak, bank)
            mdd = max(mdd, (peak - bank) / peak)
    dv = np.array([daily[d] for d in all_dates])
    sd = float(dv.std(ddof=1)) if len(dv) > 1 else 0.0
    return {"stake_frac": stake_frac, "total_pnl": round(bank - bank0, 2), "usd_per_day": round(float(dv.mean()), 2),
            "ci95_usd_per_day": boot_daily(dv), "sharpe_annualized": round(float(dv.mean() / sd * math.sqrt(365)), 2) if sd > 0 else None,
            "max_drawdown_pct": round(mdd * 100, 2)}


def trade_stats(tr, all_dates):
    if len(tr) == 0:
        return {"trades": 0}
    by_city = tr.groupby("station_id")["pnl_ct"].sum()
    pos_city = float((by_city > 0).mean())
    top_share = float(by_city.max() / by_city.sum()) if by_city.sum() > 0 else None
    ks = kelly_sim(tr, all_dates)
    # flat 1-contract daily PnL, Sharpe over all OOS dates (no-trade days = 0)
    dser = tr.groupby("climate_date")["pnl_ct"].sum().reindex(list(all_dates), fill_value=0.0).to_numpy()
    sd = float(dser.std(ddof=1)) if len(dser) > 1 else 0.0
    out = {
        "trades": int(len(tr)), "yes_side": int((tr.side == "yes").sum()),
        "no_side": int((tr.side == "no").sum()),
        "win_rate": round(float(tr.win.mean()), 4),
        "avg_price": round(float(tr.price.mean()), 4),
        "net_ev_c_per_contract": round(float(tr.pnl_ct.mean() * 100), 3),
        "roi_on_cost_pct": round(float(tr.pnl_ct.sum() / tr.cost_ct.sum() * 100), 2),
        "flat_1ct_total_usd": round(float(tr.pnl_ct.sum()), 2),
        "flat_1ct_sharpe_annualized": round(float(dser.mean() / sd * math.sqrt(365)), 2) if sd > 0 else None,
        "cities_traded": int(tr.station_id.nunique()),
        "share_cities_positive": round(pos_city, 3),
        "top_city_share_of_pnl": round(top_share, 3) if top_share is not None else None,
        "top_city": str(by_city.idxmax()),
        "kelly_5k_quarter": ks,
        "flat_1pct_stake_5k": flat_stake_sim(tr, all_dates),
    }
    # moving date-block bootstrap (3 consecutive trade-dates) of EV per contract
    dd = tr.groupby("climate_date")["pnl_ct"].agg(["sum", "count"]).sort_index()
    sums, cnts = dd["sum"].to_numpy(), dd["count"].to_numpy()
    nd = len(dd)
    rng = np.random.default_rng(SEED)
    bl = 3
    nb = int(math.ceil(nd / bl))
    bs = []
    for _ in range(N_BOOT):
        starts = rng.integers(0, nd, nb)
        pick = np.concatenate([np.arange(s_, s_ + bl) % nd for s_ in starts])[:nd]
        bs.append(sums[pick].sum() / cnts[pick].sum() * 100)
    out["net_ev_ci95_c"] = [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
    return out


def econ_summary(oos, all_dates):
    res = {}
    for pcol in ("p_stack", "p_pure"):
        for band_name, band in (("contested_20_80", (0.20, 0.80)), ("band_05_95", (0.05, 0.95))):
            for thr in (0.05, 0.08, 0.10, 0.12):
                for slip in (0.0, 0.01, 0.02, 0.03):
                    tr = trades_for(oos, thr, slip, band, pcol)
                    res[f"{pcol}|{band_name}|edge>={int(thr*100)}c|slip={int(slip*100)}c"] = trade_stats(tr, all_dates)
                for mult in (1.0, 1.5, 2.0):
                    tr = trades_for(oos, thr, 0.0, band, pcol, slip_mult=mult)
                    res[f"{pcol}|{band_name}|edge>={int(thr*100)}c|slipmult={mult}x"] = trade_stats(tr, all_dates)
    # model-free baselines: buy NO (or YES) on every row in the band, to separate a market-wide side bias
    # from any WeatherNext selection skill
    base = {}
    for band_name, band in (("contested_20_80", (0.20, 0.80)), ("band_05_95", (0.05, 0.95))):
        for side in ("no", "yes"):
            for slip in (0.0, 0.01, 0.02):
                tr = trades_for(oos, 0.0, slip, band, "mid", force_side=side)
                base[f"always_{side}|{band_name}|slip={int(slip*100)}c"] = trade_stats(tr, all_dates)
            for mult in (1.0, 1.5, 2.0):
                tr = trades_for(oos, 0.0, 0.0, band, "mid", slip_mult=mult, force_side=side)
                base[f"always_{side}|{band_name}|slipmult={mult}x"] = trade_stats(tr, all_dates)
    res["_baseline_no_model"] = base
    return res


def station_breakdown(oos):
    out = {}
    for st, g in oos.groupby("station_id"):
        if len(g) < 5:
            continue
        out[st] = {"n": int(len(g)), "yes_rate": round(float(g.y.mean()), 3),
                   "ll_mid": round(logloss(g.y, g.mid), 4), "ll_stack": round(logloss(g.y, g.p_stack), 4),
                   "ll_pure": round(logloss(g.y, g.p_pure), 4),
                   "dll_mid_minus_stack": round(logloss(g.y, g.mid) - logloss(g.y, g.p_stack), 4)}
    return out


def revision_diag(oos):
    """Does the d0 00Z minus d-1 17Z revision carry information beyond the market mid?"""
    g = oos.dropna(subset=["rev_day_mean_in"]).copy()
    if len(g) < 30:
        return None
    g["resid"] = g.y - g.mid
    out = {"n": int(len(g)),
           "corr_rev_resid": round(float(g.rev_day_mean_in.corr(g.resid)), 4),
           "spearman_rev_resid": round(float(g.rev_day_mean_in.corr(g.resid, method="spearman")), 4),
           "corr_d0mean_resid": round(float(g.d0_day_mean_in.corr(g.resid)), 4)}
    try:
        g["rq"] = pd.qcut(g.rev_day_mean_in, 4, duplicates="drop")
        out["rev_quartiles"] = [{"bin": str(k), "n": int(len(x)), "yes_rate": round(float(x.y.mean()), 3),
                                 "mean_mid": round(float(x.mid.mean()), 3),
                                 "resid": round(float(x.resid.mean()), 3)} for k, x in g.groupby("rq", observed=True)]
    except ValueError:
        pass
    return out


def wet_dry_diag(oos):
    """Calibration split by forecast regime: WN3 d0 day-mean >= 0.05 in (wet forecast) vs dry forecast."""
    out = {}
    for name, m in (("wet_fcst_ge_0.05in", oos.d0_day_mean_in >= 0.05), ("dry_fcst_lt_0.05in", oos.d0_day_mean_in < 0.05)):
        g = oos[m]
        if len(g) < 10:
            continue
        out[name] = {"n": int(len(g)), "yes_rate": round(float(g.y.mean()), 4),
                     "mean_mid": round(float(g.mid.mean()), 4), "mean_stack": round(float(g.p_stack.mean()), 4),
                     "mean_pure": round(float(g.p_pure.mean()), 4),
                     "ll_mid": round(logloss(g.y, g.mid), 4), "ll_stack": round(logloss(g.y, g.p_stack), 4),
                     "ll_pure": round(logloss(g.y, g.p_pure), 4)}
    return out


def score_block(oos, label):
    out = {"label": label, "n": int(len(oos)), "dates": [str(oos.climate_date.min()), str(oos.climate_date.max())],
           "yes_rate": round(float(oos.y.mean()), 4)}
    for col in ("mid", "p_mcal", "p_pure", "p_stack"):
        out[col] = {"logloss": round(logloss(oos.y, oos[col]), 5), "brier": round(brier(oos.y, oos[col]), 5)}
    out["delta_stack_vs_mid"] = block_boot_delta(oos, "mid", "p_stack")
    out["delta_stack_vs_mcal"] = block_boot_delta(oos, "p_mcal", "p_stack")
    out["delta_pure_vs_mid"] = block_boot_delta(oos, "mid", "p_pure")
    return out


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    df = pd.read_parquet(DATA)
    df["climate_date"] = pd.to_datetime(df["climate_date"]).dt.date
    assert df["climate_date"].max() <= END
    n0 = len(df)
    # station mismatch: HOU settled on CLIIAH (Bush) through 2026-08-13, WN3 pulled at KHOU (Hobby)
    mismatch = (df["city_code"] == "HOU") & (df["rule_station"] == "CLIIAH")
    hou_tradable = int((mismatch & df["tradable"]).sum())
    hou_contested = int((mismatch & df["contested_20_80"]).sum())
    df = df[~mismatch].copy()
    df = add_features(df)
    results = {"rows_total": int(n0), "hou_iah_rows_excluded": int(mismatch.sum()),
               "hou_iah_excluded_tradable": hou_tradable,
               "hou_iah_excluded_contested": hou_contested}
    universes = {
        "tradable_all": df["tradable"] & df["d0_day_mean_in"].notna(),
        "contested_20_80": df["contested_20_80"] & df["d0_day_mean_in"].notna(),
    }
    coverage = {}
    for hr in (6, 10):
        g = df[df.local_hour == hr]
        coverage[f"h{hr:02d}"] = {"rows": int(len(g)), "closed_before_anchor": int(g.closed_before_anchor.sum()),
                                  "tradable": int(g.tradable.sum()),
                                  "pinned_ge95_or_le05": int((g.tradable & (g.pinned_hi | g.pinned_lo)).sum()),
                                  "contested_20_80": int(g.contested_20_80.sum()),
                                  "band_10_90": int(g.band_10_90.sum()), "band_05_95": int(g.band_05_95.sum()),
                                  "yes_rate_tradable": round(float(g[g.tradable].y.mean()), 4),
                                  "median_spread_c_contested": round(float(g[g.contested_20_80].spread.median() * 100), 2)}
    results["coverage"] = coverage

    all_preds = []
    for uname, mask in universes.items():
        base = df[mask].copy()
        for scope, hrs in (("06h", [6]), ("10h", [10]), ("06h+10h", [6, 10])):
            sub = base[base.local_hour.isin(hrs)].copy()
            blocks = make_blocks(sub["climate_date"].unique())
            print(f"== universe {uname} scope {scope}: rows {len(sub)}", flush=True)
            oos = walk_forward(sub, blocks)
            if oos.empty:
                continue
            oos["universe"] = uname
            oos["scope"] = scope
            all_preds.append(oos)
            key = f"{uname}|{scope}"
            r = {"all_oos": score_block(oos, "all_oos")}
            for b in sorted(oos.block.unique()):
                r[f"block{b}"] = score_block(oos[oos.block == b], f"block{b}")
            # calibration
            r["calibration_mid"] = calib_table(oos.y, oos.mid)
            r["calibration_stack"] = calib_table(oos.y, oos.p_stack)
            r["calibration_pure"] = calib_table(oos.y, oos.p_pure)
            r["station_breakdown"] = station_breakdown(oos)
            r["revision_signal"] = revision_diag(oos)
            r["wet_dry_forecast_split"] = wet_dry_diag(oos)
            oos_dates = np.sort(oos.climate_date.unique())
            if scope == "06h+10h":
                # pooled trades would double count the same market at 06h and 10h; evaluate each hour separately
                pass
            r["econ"] = econ_summary(oos, oos_dates) if scope != "06h+10h" else {
                h: econ_summary(oos[oos.local_hour == h], oos_dates) for h in (6, 10)}
            results[key] = r
    preds = pd.concat(all_preds, ignore_index=True)
    keep = ["universe", "scope", "block", "ticker", "climate_date", "station_id", "city_code", "local_hour", "y",
            "yes_bid", "yes_ask", "mid", "spread", "p_mcal", "p_pure", "p_stack", "d0_day_mean_in", "rev_day_mean_in"]
    preds[keep].to_parquet(PREDS, index=False)
    if DEPTH.exists():
        dd = json.loads(DEPTH.read_text())
        results["live_kxrain_depth_snapshot"] = {k: dd.get(k) for k in ("n_near_money", "median_spread_c_two_sided",
                                                                        "orderbook_depth_near_money")}
    OUT.write_text(json.dumps(results, indent=1, default=str))
    print("wrote", OUT)


if __name__ == "__main__":
    main()

