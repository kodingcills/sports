#!/usr/bin/env python3
"""Dec 1-18 anatomy + strictly causal recency-weighted stacking / market-shrinkage test on d0_00z_rev.

Read-only offline research. $0 BigQuery, $0 live capital. Reads local parquet/json/duckdb (read-only) only.
Writes ONLY data/eval_dec_anatomy_and_recency.json. Locked holdout guard: climate_date <= 2026-12-18.

Conventions follow eval_oct_dec_edge_levers.py / sim_d0_rev_policy.py:
trade construction = build_book_trades + dedupe_first_contract (filter first, then 1 contract per
market_ticker at first qualifying signal). L2 engine = sim_d0_rev_policy.py fixed-capital (non-compounding)
tiered sweep with 3c marginal buffer.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import step2b_full_year_econ as E  # noqa: E402
import gate2a_dev_ablation as G  # noqa: E402
from sports.models.stack import HybridStack, StackConfig  # noqa: E402
from sports.models.common import P_FLOOR, event_codes  # noqa: E402

EVAL_END = dt.date(2026, 12, 18)
OUT = REPO / "data" / "eval_dec_anatomy_and_recency.json"
N_BOOT = 2000
RNG = np.random.default_rng(20261221)
t0 = time.time()


def r(x, n=4):
    if x is None:
        return None
    try:
        x = float(x)
    except Exception:
        return x
    return round(x, n) if np.isfinite(x) else None


def ll_bin(p, y):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot_ci(vals, dates, block_len=1, n_boot=N_BOOT):
    vals = np.asarray(vals, float)
    dates = np.asarray(dates)
    if len(vals) == 0:
        return [None, None]
    ud, inv = np.unique(dates, return_inverse=True)
    s = np.bincount(inv, weights=vals, minlength=len(ud))
    c = np.bincount(inv, minlength=len(ud)).astype(float)
    nd = len(ud)
    if nd < 2:
        return [None, None]
    nb = int(math.ceil(nd / block_len))
    out = np.empty(n_boot)
    for b in range(n_boot):
        if block_len == 1:
            idx = RNG.integers(0, nd, nd)
        else:
            starts = RNG.integers(0, nd, nb)
            idx = ((starts[:, None] + np.arange(block_len)[None, :]) % nd).ravel()[:nd]
        cc = c[idx].sum()
        out[b] = s[idx].sum() / cc if cc > 0 else np.nan
    return [r(np.nanpercentile(out, 2.5)), r(np.nanpercentile(out, 97.5))]


# ---------------------------------------------------------------- weighted stack (same objective as HybridStack + row/event weights)
class WStack(HybridStack):
    def __init__(self, base_cols, cfg=StackConfig(), market_col="p_market"):
        self.base_cols = list(base_cols)
        self.cfg = cfg
        self.market_col = market_col

    def fit(self, tr, w_event_date_weight):
        tr = tr[tr[self.base_cols].notna().all(axis=1) & tr["y"].notna()].copy()
        ok = tr.groupby(["event_ticker", "as_of_ts"])["y"].transform("sum") == 1
        tr = tr[ok]
        X = np.log(np.clip(tr[self.base_cols].to_numpy(dtype="float64"), P_FLOOR, 1.0))
        codes = event_codes(tr)
        hours = tr["local_hour"].astype(int).to_numpy()
        self.hours_ = np.array(sorted(set(hours.tolist())))
        g = np.searchsorted(self.hours_, hours)
        Gn, Mn = len(self.hours_), X.shape[1]
        y = tr["y"].to_numpy(dtype="float64")
        n_ev = int(codes.max()) + 1 if len(codes) else 0
        # event weight = weight of its climate date, normalised to mean 1 across events
        ev_date = tr.groupby(["event_ticker", "as_of_ts"], sort=False)["climate_date"].first()
        # event_codes ordering: verify alignment by building codes->date map
        tmp = pd.DataFrame({"code": codes, "d": tr["climate_date"].to_numpy()}).drop_duplicates("code").sort_values("code")
        assert (tmp.code.to_numpy() == np.arange(n_ev)).all()
        we = np.array([w_event_date_weight(d) for d in tmp.d.to_numpy()], dtype="float64")
        we = we * (n_ev / we.sum()) if we.sum() > 0 else np.ones(n_ev)
        self.n_events = n_ev
        self.eff_events = float(we.sum() ** 2 / np.sum(we ** 2))
        w0 = np.zeros((Gn, Mn))
        w0[:, self.base_cols.index(self.market_col)] = 1.0
        if n_ev < self.cfg.min_events:
            self.W = w0
            self.fitted = False
            return self
        lam = self.cfg.ridge * n_ev
        wy = y * we[codes]

        def obj(flat):
            W = flat.reshape(Gn, Mn)
            z = np.einsum("nm,nm->n", X, W[g])
            zmax = np.full(n_ev, -np.inf)
            np.maximum.at(zmax, codes, z)
            e = np.exp(z - zmax[codes])
            s = np.bincount(codes, weights=e, minlength=n_ev)
            logp = z - zmax[codes] - np.log(s[codes])
            nll = -np.sum(wy * logp)
            p = np.exp(logp)
            rr = (we[codes] * (p - y))[:, None] * X
            grad = np.zeros((Gn, Mn))
            np.add.at(grad, g, rr)
            d = W - w0
            return (nll + lam * np.sum(d * d)) / n_ev, (grad + 2 * lam * d).ravel() / n_ev

        res = minimize(obj, w0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.W = res.x.reshape(Gn, Mn)
        self.fitted = bool(res.success)
        return self

    def predict(self, te):
        return HybridStack.predict(self, te)

    def weights(self):
        return {str(int(h)): dict(zip(self.base_cols, map(float, w))) for h, w in zip(self.hours_, self.W)}


# ---------------------------------------------------------------- load
M = pd.read_parquet(REPO / "data" / "train_wn3_d0_00z_preds.parquet")
M["climate_date"] = pd.to_datetime(M["climate_date"]).dt.date
assert M["climate_date"].max() <= EVAL_END, "holdout violation"
M = M[M["climate_date"] <= EVAL_END].copy()
ref_pol = json.loads((REPO / "data" / "sim_d0_rev_policy.json").read_text())
l2 = json.loads((REPO / "data" / "sim_l2_book_walk.json").read_text())

WINDOWS = {
    "full_year": (dt.date(2026, 3, 6), EVAL_END),
    "mar_sep": (dt.date(2026, 3, 6), dt.date(2026, 9, 30)),
    "oct_nov": (dt.date(2026, 10, 1), dt.date(2026, 11, 30)),
    "oct_dec": (dt.date(2026, 10, 1), EVAL_END),
    "dec1_18": (dt.date(2026, 12, 1), EVAL_END),
}


def inwin(df, w):
    a, b = WINDOWS[w]
    return (df.climate_date >= a) & (df.climate_date <= b)


S = M[["snapshot_id", "climate_date", "station_id", "event_ticker", "as_of_ts", "local_hour", "p_market", "y"]].copy()
S["p_emos_plus"] = M["d0_00z_p_emos_plus"].to_numpy()
for h in ("lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn"):
    S[f"p_{h}"] = M[f"d0_rev_p_{h}"].to_numpy()
cols5 = ["p_market", "p_emos_plus", "p_lgbm_residual", "p_catboost_residual", "p_mlx_dist_net", "p_hurdle_bqn"]

pre_blocks = G.make_blocks(G.OOF_START, dt.date(2026, 8, 20), G.BLOCK_DAYS)
eval_blocks = G.make_blocks(G.EVAL_START, G.EVAL_END, G.BLOCK_DAYS)
all_blocks = pre_blocks + eval_blocks
assert len(all_blocks) == 21

VARIANTS_STACK = {
    "stack_eq_inf": ("exp", None),
    "stack_exp_hl30": ("exp", 30),
    "stack_exp_hl60": ("exp", 60),
    "stack_exp_hl90": ("exp", 90),
    "stack_exp_hl120": ("exp", 120),
    "stack_slide60": ("slide", 60),
    "stack_slide90": ("slide", 90),
}
for v in VARIANTS_STACK:
    S[v] = np.nan
weights_log = {v: {} for v in VARIANTS_STACK}
for idx, (W, W_end) in enumerate(all_blocks, 1):
    cutoff = W - dt.timedelta(days=G.EMBARGO_DAYS)
    base_tr = S[S["climate_date"] <= cutoff]
    m_te = (S["climate_date"] >= W) & (S["climate_date"] <= W_end)
    if not (len(base_tr) > 0 and base_tr[G.KEY].drop_duplicates().shape[0] >= 100):
        continue
    for v, (kind, par) in VARIANTS_STACK.items():
        if kind == "exp" and par is None:
            tr_s = base_tr
            wf = lambda d: 1.0
        elif kind == "exp":
            tr_s = base_tr
            wf = lambda d, par=par: 0.5 ** ((cutoff - d).days / par)
        else:
            lo = cutoff - dt.timedelta(days=par - 1)
            tr_s = base_tr[base_tr["climate_date"] >= lo]
            wf = lambda d: 1.0
        st = WStack(cols5).fit(tr_s, wf)
        S.loc[m_te, v] = st.predict(S[m_te])
        ww = st.weights()
        weights_log[v][f"block{idx:02d}_{W}"] = {
            "block_start": str(W), "block_end": str(W_end), "train_max_date": str(tr_s.climate_date.max()),
            "train_min_date": str(tr_s.climate_date.min()), "n_events": st.n_events, "eff_events": r(st.eff_events, 1),
            "h06": ww.get("6"), "h10": ww.get("10"),
        }
    print(f"block {idx} fitted {time.time()-t0:.0f}s", flush=True)

both = S["stack_eq_inf"].notna() & M["d0_rev_h5_stack"].notna()
refit_diff = float(np.max(np.abs(S.loc[both, "stack_eq_inf"] - M.loc[both, "d0_rev_h5_stack"])))
nan_mismatch = int((S["stack_eq_inf"].isna() != M["d0_rev_h5_stack"].isna()).sum())
print(f"equal-weight refit vs saved: max|diff|={refit_diff:.2e} nan_mismatch={nan_mismatch}", flush=True)

M["h5_stack"] = M["d0_rev_h5_stack"]
for v in VARIANTS_STACK:
    if v != "stack_eq_inf":
        M[v] = S[v].to_numpy()

# ---------------------------------------------------------------- market shrinkage (log-linear pool within event snapshot)
codes_all = event_codes(M)
n_ev_all = int(codes_all.max()) + 1


def shrink(p_model, p_mkt, alpha):
    a = np.asarray(alpha, float)
    z = (1 - a) * np.log(np.clip(p_model, P_FLOOR, 1.0)) + a * np.log(np.clip(p_mkt, P_FLOOR, 1.0))
    zmax = np.full(n_ev_all, -np.inf)
    np.maximum.at(zmax, codes_all, np.nan_to_num(z, nan=-np.inf))
    e = np.exp(z - zmax[codes_all])
    s = np.bincount(codes_all, weights=np.nan_to_num(e), minlength=n_ev_all)
    out = e / s[codes_all]
    out[~np.isfinite(p_model)] = np.nan
    return out


pm = M["p_market"].to_numpy(float)
ph5 = M["h5_stack"].to_numpy(float)
ALPHAS_FIX = [0.10, 0.20, 0.30]
for a in ALPHAS_FIX:
    M[f"shrunk_a{int(a*100):02d}"] = shrink(ph5, pm, a)
chk0 = shrink(ph5, pm, 0.0)
ok0 = np.isfinite(ph5)
evsum = pd.Series(ph5).groupby(codes_all).transform("sum").to_numpy()
M["event_sum_h5"] = evsum

# per-row binary log-loss for alpha grid (20-80c rows), used for causal trailing alpha choice
GRID_A = np.round(np.arange(0.0, 0.61, 0.05), 2)
LLG = {}
for a in GRID_A:
    pa = shrink(ph5, pm, float(a))
    LLG[float(a)] = ll_bin(pa, M["y"].to_numpy(float))
in2080 = ((M.p_market >= 0.20) & (M.p_market <= 0.80)).to_numpy()

dates_arr = M["climate_date"].to_numpy()
alpha_choice = {30: np.full(len(M), np.nan), 60: np.full(len(M), np.nan)}
alpha_log = {30: {}, 60: {}}
for idx, (W, W_end) in enumerate(all_blocks, 1):
    cutoff = W - dt.timedelta(days=G.EMBARGO_DAYS)
    m_te = (dates_arr >= W) & (dates_arr <= W_end)
    for win in (30, 60):
        lo = cutoff - dt.timedelta(days=win - 1)
        m_tr = (dates_arr >= lo) & (dates_arr <= cutoff) & in2080 & np.isfinite(ph5)
        if m_tr.sum() < 200:
            a_star = 0.0
            curve = None
        else:
            curve = {float(a): float(LLG[float(a)][m_tr].mean()) for a in GRID_A}
            a_star = min(curve, key=curve.get)
        alpha_choice[win][m_te] = a_star
        alpha_log[win][f"block{idx:02d}_{W}"] = {"alpha": a_star, "train_rows": int(m_tr.sum()),
                                                 "train_lo": str(lo), "train_hi": str(cutoff),
                                                 "ll_curve": {str(k): r(v, 5) for k, v in curve.items()} if curve else None}
for win in (30, 60):
    col = f"shrunk_causal_tr{win}"
    out = np.full(len(M), np.nan)
    for a in GRID_A:
        m = alpha_choice[win] == float(a)
        if m.any():
            pa = shrink(ph5, pm, float(a))
            out[m] = pa[m]
    M[col] = out

MODELS = ["h5_stack"] + [v for v in VARIANTS_STACK if v != "stack_eq_inf"] + \
         [f"shrunk_a{int(a*100):02d}" for a in ALPHAS_FIX] + ["shrunk_causal_tr30", "shrunk_causal_tr60"]

common = M["h5_stack"].notna()
for m in MODELS:
    common &= M[m].notna()
MC = M[common].copy()

res: dict = {
    "created_local": dt.datetime.now().isoformat(timespec="seconds"),
    "eval_end_guard": str(M.climate_date.max()),
    "cost": {"bigquery_usd": 0, "live_capital_usd": 0},
    "checks": {
        "stack_eq_inf_refit_max_abs_diff_vs_saved": refit_diff,
        "stack_eq_inf_refit_nan_mismatch_rows": nan_mismatch,
        "shrink_a0_max_abs_diff_vs_h5": float(np.nanmax(np.abs(chk0[ok0] - ph5[ok0]))),
        "h5_event_prob_sum_minmax": [r(np.nanmin(evsum[ok0]), 6), r(np.nanmax(evsum[ok0]), 6)],
        "common_rows": int(len(MC)), "total_rows": int(len(M)), "common_first_date": str(MC.climate_date.min()),
    },
}

# ---------------------------------------------------------------- trades
RAW = {m: E.build_book_trades(M, m) for m in MODELS}


def trades(m, hours, thr):
    T = RAW[m]
    T = T[T.local_hour.isin(hours)]
    T = T[(T.model_ev > 0) & (T.abs_edge >= thr - 1e-12)]
    return E.dedupe_first_contract(T).copy()


HS = {"06h_10h": (6, 10), "06h": (6,)}
TRD = {(m, hs, thr): trades(m, hs, thr) for m in MODELS for hs in HS.values() for thr in (0.08, 0.10)}

repro = {}
for thr in (0.08, 0.10):
    d = TRD[("h5_stack", (6, 10), thr)]
    for mth in [f"2026-{m:02d}" for m in range(3, 13)]:
        g = d[[f"{x.year}-{x.month:02d}" == mth for x in d.climate_date]]
        exp = ref_pol["sec2_stability"]["monthly"][f"ge{int(thr*100)}c"]["by_month"][mth]
        repro[f"ge{int(thr*100)}c|{mth}"] = bool(len(g) == exp["n_trades"] and abs(g.pnl.mean() * 100 - exp["mean_pnl_c"]) < 2e-3)
assert all(repro.values()), json.dumps(repro)
win_repro = {}
for w, e8, e10 in (("oct_dec", 5.568, 6.291), ("dec1_18", 1.281, 4.134)):
    for thr, ex in ((0.08, e8), (0.10, e10)):
        d = TRD[("h5_stack", (6, 10), thr)]
        g = d[inwin(d, w)]
        win_repro[f"{w}|ge{int(thr*100)}c"] = {"n": int(len(g)), "mean_pnl_c": r(g.pnl.mean() * 100, 3), "expected": ex,
                                               "match": bool(abs(g.pnl.mean() * 100 - ex) < 1.5e-3)}
assert all(v["match"] for v in win_repro.values()), json.dumps(win_repro)
res["checks"]["baseline_reproduction_monthly_h5"] = {"all_match": True, "n_checks": len(repro)}
res["checks"]["baseline_reproduction_windows"] = win_repro
print("baseline reproduced", flush=True)


def tstats(g):
    if len(g) == 0:
        return {"n_trades": 0}
    cost = (g.price + g.fee).sum()
    pnl_c = g.pnl.to_numpy() * 100
    return {"n_trades": int(len(g)), "n_dates": int(g.climate_date.nunique()),
            "mean_pnl_c": r(pnl_c.mean(), 3), "total_pnl_usd": r(g.pnl.sum(), 2),
            "roi_pct": r(100 * g.pnl.sum() / cost, 2), "win_rate": r((g.pnl > 0).mean(), 4),
            "ci95_blk3": boot_ci(pnl_c, g.climate_date.to_numpy(), 3)}


# ================================================================ Part A: anatomy of Dec 1-18
con = duckdb.connect(str(REPO / "data" / "sports_m1.duckdb"), read_only=True)
km = con.sql("select ticker as market_ticker, strike_type, floor_strike, cap_strike from kalshi_markets").df()
lab = con.sql("select event_ticker, kalshi_settled_high, label_f, climate_date from settlement_labels").df()
con.close()
lab["climate_date"] = pd.to_datetime(lab["climate_date"]).dt.date
lab = lab[lab.climate_date <= EVAL_END]
km = km.drop_duplicates("market_ticker")
# kalshi_markets holds only recent tickers; derive strikes from ticker suffix for the rest
tk = M[["market_ticker"]].drop_duplicates().copy()
sfx = tk.market_ticker.str.extract(r"-([BT])([0-9.]+)$")
tk["tv"] = sfx[1].astype(float)
tk["kind"] = sfx[0]
bm = tk[tk.kind == "B"].groupby(tk.market_ticker.str.rsplit("-", n=1).str[0]).tv.agg(["min", "max"])
tk["event_ticker"] = tk.market_ticker.str.rsplit("-", n=1).str[0]
tk = tk.join(bm, on="event_ticker")
low_tail = (tk.kind == "T") & (tk.tv < tk["min"])
tk["strike_type_t"] = np.where(tk.kind == "B", "between", np.where(low_tail, "less", "greater"))
tk["floor_t"] = np.where(tk.kind == "B", tk.tv - 0.5, np.where(low_tail, np.nan, tk.tv))
tk["cap_t"] = np.where(tk.kind == "B", tk.tv + 0.5, np.where(low_tail, tk.tv, np.nan))
kchk = tk.merge(km, on="market_ticker", how="inner")
print("ticker-strike check vs kalshi_markets:", len(kchk),
      int((kchk.strike_type_t != kchk.strike_type).sum()),
      int(((kchk.floor_t - kchk.floor_strike).abs() > 1e-6).sum()),
      int(((kchk.cap_t - kchk.cap_strike).abs() > 1e-6).sum()), flush=True)
km = tk[["market_ticker", "strike_type_t", "floor_t", "cap_t"]].rename(
    columns={"strike_type_t": "strike_type", "floor_t": "floor_strike", "cap_t": "cap_strike"})

MX = M.merge(km, on="market_ticker", how="left")
assert MX.strike_type.notna().all()
# bracket representative temperature
rep = np.where(MX.strike_type == "between", (MX.floor_strike + MX.cap_strike) / 2.0,
               np.where(MX.strike_type == "less", MX.cap_strike - 1.0, MX.floor_strike + 1.0))
MX["rep_f"] = rep
MX["ev_code"] = event_codes(MX)
# implied means per event snapshot, using market-normalised probabilities
for src, col in (("p_market", "mkt_mean_f"), ("h5_stack", "h5_mean_f")):
    p = MX[src].to_numpy(float)
    s = pd.Series(np.nan_to_num(p)).groupby(MX.ev_code).transform("sum").to_numpy()
    pn = np.nan_to_num(p) / s
    MX[col] = pd.Series(pn * MX.rep_f.to_numpy()).groupby(MX.ev_code).transform("sum").to_numpy()
    MX[col + "_ok"] = pd.Series(np.isfinite(p)).groupby(MX.ev_code).transform("all").to_numpy()
# model implied mean from d0 heads directly? use wn3 mean + heads via h5; h5 mean is the traded model
settled = lab.drop_duplicates("event_ticker").set_index("event_ticker")["kalshi_settled_high"]
# settlement_labels covers only 2026-09-20+; realized high = representative temp of the winning bracket
# (between: midpoint, exact +/-0.5F; tail brackets: boundary -/+1F, approximate)
win_rep = MX[MX.y == 1.0].groupby("event_ticker").rep_f.first()
MX["settled_high"] = MX.event_ticker.map(win_rep)
_chk = MX.drop_duplicates("event_ticker")
_chk = _chk[_chk.event_ticker.isin(settled.index)]
SETTLED_CHK = {"n_events_checked": int(len(_chk)),
               "mean_abs_diff_F": float((_chk.settled_high - _chk.event_ticker.map(settled)).abs().mean()),
               "max_abs_diff_F": float((_chk.settled_high - _chk.event_ticker.map(settled)).abs().max()),
               "events_without_winner": int(MX.drop_duplicates("event_ticker").settled_high.isna().sum())}
print("settled check", SETTLED_CHK, flush=True)
wn = pd.read_parquet(REPO / "data" / "wn3_24stn_d0_00z.parquet", columns=["station_id", "climate_date", "wn3_tmax_mean_f"])
wn["climate_date"] = pd.to_datetime(wn["climate_date"]).dt.date
MX = MX.merge(wn, on=["station_id", "climate_date"], how="left")

meta = MX[["snapshot_id", "strike_type", "floor_strike", "cap_strike", "rep_f", "mkt_mean_f", "h5_mean_f",
           "settled_high", "wn3_tmax_mean_f"]]
res["checks"]["settled_high_missing_rows"] = int(MX.settled_high.isna().sum())
res["checks"]["settled_high_from_winning_bracket_check"] = SETTLED_CHK

# forecast bias by period at station-day level (06h snapshot per station-day)
ev06 = MX[(MX.local_hour == 6)].drop_duplicates(["station_id", "climate_date"])
bias = {}
for w in ("mar_sep", "oct_nov", "dec1_18"):
    g = ev06[inwin(ev06, w) & ev06.settled_high.notna()]
    bias[w] = {
        "n_station_days": int(len(g)),
        "market_implied_mean_minus_settled_F": r((g.mkt_mean_f - g.settled_high).mean(), 3),
        "h5_implied_mean_minus_settled_F": r((g.h5_mean_f - g.settled_high).mean(), 3),
        "wn3_d0_00z_mean_minus_settled_F": r((g.wn3_tmax_mean_f - g.settled_high).mean(), 3),
        "market_rmse_F": r(np.sqrt(((g.mkt_mean_f - g.settled_high) ** 2).mean()), 3),
        "h5_rmse_F": r(np.sqrt(((g.h5_mean_f - g.settled_high) ** 2).mean()), 3),
        "wn3_rmse_F": r(np.sqrt(((g.wn3_tmax_mean_f - g.settled_high) ** 2).mean()), 3),
        "h5_minus_market_mean_F": r((g.h5_mean_f - g.mkt_mean_f).mean(), 3),
    }
res["partA_forecast_bias_06h"] = bias


def grp(g):
    if len(g) == 0:
        return {"n": 0}
    return {"n": int(len(g)), "mean_pnl_c": r(g.pnl.mean() * 100, 3), "total_usd": r(g.pnl.sum(), 2),
            "win_rate": r((g.pnl > 0).mean(), 3),
            "mean_price_paid": r(g.price.mean(), 3),
            "realized_minus_implied_winprob": r(((g.pnl + g.price + g.fee) - np.where(g.buy_yes, g.q, 1 - g.q)).mean(), 3),
            "ci95_blk3": boot_ci(g.pnl.to_numpy() * 100, g.climate_date.to_numpy(), 3)}


partA = {}
for thr in (0.08, 0.10):
    k = f"ge{int(thr*100)}c"
    d = TRD[("h5_stack", (6, 10), thr)].merge(meta, on="snapshot_id", how="left")
    partA[k] = {}
    for w in ("mar_sep", "oct_nov", "oct_dec", "dec1_18"):
        g = d[inwin(d, w)].copy()
        o = {"all": grp(g)}
        o["side"] = {"BUY_YES": grp(g[g.buy_yes]), "BUY_NO": grp(g[~g.buy_yes])}
        # YES-equivalent calibration: for BUY YES, did bracket hit more/less than market said; for BUY NO too
        pb = pd.cut(g.price, [0.0, 0.35, 0.50, 0.65, 1.0], right=False, labels=["lt35", "35_50", "50_65", "ge65"])
        o["price_paid_bucket"] = {str(b): grp(g[pb == b]) for b in ["lt35", "35_50", "50_65", "ge65"]}
        qb = pd.cut(g.q, [0.0, 0.35, 0.50, 0.65, 1.0], right=False, labels=["20_35", "35_50", "50_65", "65_80"])
        o["yes_mid_bucket"] = {str(b): grp(g[qb == b]) for b in ["20_35", "35_50", "50_65", "65_80"]}
        dist = g.rep_f - g.mkt_mean_f
        pos = np.where(dist < -1.5, "below_mean(tail_cold)", np.where(dist > 1.5, "above_mean(tail_warm)", "near_mean"))
        o["strike_vs_market_mean"] = {p_: grp(g[pos == p_]) for p_ in ["below_mean(tail_cold)", "near_mean", "above_mean(tail_warm)"]}
        # model-vs-market direction on temperature: did model push warmer or colder than market
        dm = g.h5_mean_f - g.mkt_mean_f
        o["model_mean_shift"] = {"model_warmer_than_mkt": grp(g[dm > 0.25]), "model_colder_than_mkt": grp(g[dm < -0.25]),
                                 "within_0.25F": grp(g[dm.abs() <= 0.25])}
        o["hour"] = {"06h": grp(g[g.local_hour == 6]), "10h": grp(g[g.local_hour == 10])}
        # forecast error on traded station-days
        sd = g.drop_duplicates(["station_id", "climate_date"])
        o["traded_station_days_bias"] = {
            "n": int(len(sd)),
            "market_mean_minus_settled_F": r((sd.mkt_mean_f - sd.settled_high).mean(), 3),
            "h5_mean_minus_settled_F": r((sd.h5_mean_f - sd.settled_high).mean(), 3),
            "wn3_mean_minus_settled_F": r((sd.wn3_tmax_mean_f - sd.settled_high).mean(), 3),
        }
        # daily
        a, b = WINDOWS[w]
        alld = np.sort(M.loc[(M.climate_date >= a) & (M.climate_date <= b), "climate_date"].unique())
        daily = g.groupby("climate_date").pnl.sum().reindex(alld, fill_value=0.0)
        dn = g.groupby("climate_date").size().reindex(alld, fill_value=0)
        o["daily"] = {
            "n_days": int(len(alld)), "days_positive": int((daily > 0).sum()), "days_negative": int((daily < 0).sum()),
            "days_zero_no_trades": int((dn == 0).sum()),
            "daily_total_usd_mean": r(daily.mean(), 3), "daily_total_usd_sd": r(daily.std(ddof=1), 3),
            "series": {str(dd_): {"n": int(dn[dd_]), "usd": r(daily[dd_], 2)} for dd_ in alld},
            "worst3_days": {str(i): r(v, 2) for i, v in daily.sort_values().head(3).items()},
            "best3_days": {str(i): r(v, 2) for i, v in daily.sort_values().tail(3).items()},
        }
        city = g.groupby("station_id").agg(n=("pnl", "size"), usd=("pnl", "sum"), mean_c=("pnl", lambda x: 100 * x.mean()))
        o["city"] = {
            "n_cities": int(len(city)), "cities_positive": int((city.usd > 0).sum()), "cities_negative": int((city.usd < 0).sum()),
            "worst3": {i: {"n": int(rw.n), "usd": r(rw.usd, 2), "mean_c": r(rw.mean_c, 2)} for i, rw in city.sort_values("usd").head(3).iterrows()},
            "best3": {i: {"n": int(rw.n), "usd": r(rw.usd, 2), "mean_c": r(rw.mean_c, 2)} for i, rw in city.sort_values("usd").tail(3).iterrows()},
        }
        # leave-worst-k-out robustness
        ds = daily.sort_values()
        o["robust_excl_worst"] = {
            "excl_worst1_day_total_usd": r(daily.sum() - ds.iloc[0], 2),
            "excl_worst2_days_total_usd": r(daily.sum() - ds.iloc[:2].sum(), 2),
            "excl_worst3_days_total_usd": r(daily.sum() - ds.iloc[:3].sum(), 2),
            "excl_worst1_city_total_usd": r(g.pnl.sum() - city.usd.min(), 2) if len(city) else None,
        }
        # per-trade PnL excluding worst 3 days
        worst3 = set(ds.index[:3])
        gx = g[~g.climate_date.isin(worst3)]
        o["robust_excl_worst"]["excl_worst3_days_mean_pnl_c"] = r(gx.pnl.mean() * 100, 3) if len(gx) else None
        o["robust_excl_worst"]["excl_worst3_days_n"] = int(len(gx))
        partA[k][w] = o

    # variance / chance check: Dec vs Oct-Nov
    chance = {}
    for refw in ("oct_nov", "mar_sep"):
        dref = d[inwin(d, refw)]
        ddec = d[inwin(d, "dec1_18")]
        a, b = WINDOWS[refw]
        refd = np.sort(M.loc[(M.climate_date >= a) & (M.climate_date <= b), "climate_date"].unique())
        a2, b2 = WINDOWS["dec1_18"]
        decd = np.sort(M.loc[(M.climate_date >= a2) & (M.climate_date <= b2), "climate_date"].unique())
        ref_daily_usd = dref.groupby("climate_date").pnl.sum().reindex(refd, fill_value=0.0).to_numpy()
        dec_daily_usd = ddec.groupby("climate_date").pnl.sum().reindex(decd, fill_value=0.0).to_numpy()
        obs_mean_c = ddec.pnl.mean() * 100
        obs_usd_day = dec_daily_usd.mean()
        # (i) resample 18 days from ref daily totals; per-contract mean computed from day sums / day counts
        ref_cnt = dref.groupby("climate_date").size().reindex(refd, fill_value=0).to_numpy()
        nb_ = 20000
        sims_c, sims_usd = [], []
        for _ in range(nb_):
            ii = RNG.integers(0, len(refd), len(decd))
            c_ = ref_cnt[ii].sum()
            sims_usd.append(ref_daily_usd[ii].mean())
            sims_c.append(100 * ref_daily_usd[ii].sum() / c_ if c_ > 0 else np.nan)
        sims_c = np.array(sims_c); sims_usd = np.array(sims_usd)
        # (ii) contiguous 18-day windows within ref
        cont = []
        for s0 in range(0, len(refd) - len(decd) + 1):
            c_ = ref_cnt[s0:s0 + len(decd)].sum()
            cont.append(100 * ref_daily_usd[s0:s0 + len(decd)].sum() / c_ if c_ > 0 else np.nan)
        cont = np.array(cont)
        # (iii) Welch test on per-trade pnl, date-clustered SE
        def cl_se(gg):
            dd_ = gg.groupby("climate_date").pnl.agg(["sum", "size"])
            n = dd_["size"].sum(); mu = gg.pnl.mean()
            resid = dd_["sum"] - mu * dd_["size"]
            G_ = len(dd_)
            return math.sqrt((resid ** 2).sum() * G_ / (G_ - 1)) / n
        se = math.sqrt(cl_se(dref) ** 2 + cl_se(ddec) ** 2)
        z = (ddec.pnl.mean() - dref.pnl.mean()) / se
        from math import erf
        p_one = 0.5 * (1 + erf(z / math.sqrt(2)))
        chance[f"vs_{refw}"] = {
            "ref_mean_pnl_c": r(dref.pnl.mean() * 100, 3), "dec_mean_pnl_c": r(obs_mean_c, 3),
            "ref_daily_total_usd_sd": r(ref_daily_usd.std(ddof=1), 3), "dec_daily_total_usd_sd": r(dec_daily_usd.std(ddof=1), 3),
            "ref_usd_per_day": r(ref_daily_usd.mean(), 3), "dec_usd_per_day": r(obs_usd_day, 3),
            "boot_p_18d_per_contract_le_dec": r(np.nanmean(sims_c <= obs_mean_c), 4),
            "boot_p_18d_usd_per_day_le_dec": r(np.mean(sims_usd <= obs_usd_day), 4),
            "boot_18d_per_contract_p05_p50": [r(np.nanpercentile(sims_c, 5), 3), r(np.nanpercentile(sims_c, 50), 3)],
            "contiguous18_windows_in_ref": int(len(cont)),
            "contiguous18_min_per_contract_c": r(np.nanmin(cont), 3),
            "contiguous18_frac_le_dec": r(np.nanmean(cont <= obs_mean_c), 4),
            "cluster_welch_z_dec_minus_ref": r(z, 3), "cluster_welch_one_sided_p": r(p_one, 4),
        }
    partA[k]["chance_check"] = chance
res["partA_anatomy"] = partA
print(f"part A done {time.time()-t0:.0f}s", flush=True)

# ================================================================ Part B: stacker weights
wl = weights_log["stack_eq_inf"]
wt = {}
for v in VARIANTS_STACK:
    wt[v] = {}
    for b, e in weights_log[v].items():
        row = {"n_events": e["n_events"], "eff_events": e["eff_events"], "train_min_date": e["train_min_date"], "train_max_date": e["train_max_date"]}
        for hh in ("h06", "h10"):
            if e[hh] is None:
                continue
            wts = e[hh]
            others = sum(val for kk, val in wts.items() if kk != "p_market")
            row[hh] = {kk: r(val, 4) for kk, val in wts.items()}
            row[hh]["market_share_of_sum"] = r(wts["p_market"] / (wts["p_market"] + others), 4) if (wts["p_market"] + others) != 0 else None
            row[hh]["sum_nonmarket"] = r(others, 4)
        wt[v][b] = row
res["partB_stack_weights"] = wt

# market quality trajectory (for reference): market implied-mean RMSE by month at 06h
mq = {}
for mth in [f"2026-{m:02d}" for m in range(3, 13)]:
    g = ev06[np.array([f"{x.year}-{x.month:02d}" == mth for x in ev06.climate_date]) & ev06.settled_high.notna().to_numpy()]
    s20 = MC[inwin(MC, "full_year")]
    s20 = s20[[f"{x.year}-{x.month:02d}" == mth for x in s20.climate_date]]
    s20 = s20[(s20.p_market >= 0.2) & (s20.p_market <= 0.8)]
    mq[mth] = {"market_rmse_F_06h": r(np.sqrt(((g.mkt_mean_f - g.settled_high) ** 2).mean()), 3),
               "h5_rmse_F_06h": r(np.sqrt(((g.h5_mean_f - g.settled_high) ** 2).mean()), 3),
               "wn3_rmse_F_06h": r(np.sqrt(((g.wn3_tmax_mean_f - g.settled_high) ** 2).mean()), 3),
               "market_ll_20_80": r(ll_bin(s20.p_market, s20.y).mean(), 4),
               "h5_dll_vs_market_20_80": r((ll_bin(s20.h5_stack, s20.y) - ll_bin(s20.p_market, s20.y)).mean(), 5)}
res["partB_monthly_quality"] = mq
res["partB_causal_alpha_choices"] = {f"tr{w}": alpha_log[w] for w in (30, 60)}

# ================================================================ Part B: variant scoring
sec = {"logloss": {}, "pnl": {}, "l2_B5000": {}}
for w in ("full_year", "mar_sep", "oct_nov", "oct_dec", "dec1_18"):
    sub = MC[inwin(MC, w)]
    s20 = sub[(sub.p_market >= 0.20) & (sub.p_market <= 0.80)]
    blk = {"n_rows_20_80": int(len(s20)), "market_ll_20_80": r(ll_bin(s20.p_market, s20.y).mean(), 5)}
    for m in MODELS:
        d20 = ll_bin(s20[m], s20.y) - ll_bin(s20.p_market, s20.y)
        dh5 = ll_bin(s20[m], s20.y) - ll_bin(s20.h5_stack, s20.y)
        e = {"ll_20_80": r(ll_bin(s20[m], s20.y).mean(), 5), "dll_vs_market_20_80": r(d20.mean(), 5),
             "dll_vs_market_ci95_blk3": boot_ci(d20, s20.climate_date.to_numpy(), 3)}
        if m != "h5_stack":
            e["dll_minus_h5_20_80"] = r(dh5.mean(), 5)
            e["dll_minus_h5_ci95_blk3"] = boot_ci(dh5, s20.climate_date.to_numpy(), 3)
        blk[m] = e
    sec["logloss"][w] = blk

for w in ("full_year", "mar_sep", "oct_nov", "oct_dec", "dec1_18"):
    sec["pnl"][w] = {}
    for hn, hs in HS.items():
        sec["pnl"][w][hn] = {}
        for thr in (0.08, 0.10):
            k = f"ge{int(thr*100)}c"
            sec["pnl"][w][hn][k] = {}
            for m in MODELS:
                g = TRD[(m, hs, thr)]
                g = g[inwin(g, w)]
                st = tstats(g)
                if len(g):
                    st["after_2c_slip_c"] = r(g.pnl.mean() * 100 - 2.0, 3)
                    st["after_3c_slip_c"] = r(g.pnl.mean() * 100 - 3.0, 3)
                    st["after_2c_ci95_blk3"] = boot_ci(g.pnl.to_numpy() * 100 - 2.0, g.climate_date.to_numpy(), 3)
                    st["after_3c_ci95_blk3"] = boot_ci(g.pnl.to_numpy() * 100 - 3.0, g.climate_date.to_numpy(), 3)
                sec["pnl"][w][hn][k][m] = st
print(f"pnl done {time.time()-t0:.0f}s", flush=True)

# ---- L2 fixed-capital engine (copied from sim_d0_rev_policy.py non-compounding path) ----
bw = l2["book_walk"]
KNOTS = np.array([1, 5, 15, 30, 50, 100, 200], dtype="float64")
GRID = np.arange(0, 201, dtype="float64")


def get_curve(stn, hr, grp_):
    cands = [(f"city_{stn}_{hr:02d}h", "city_hour"), (f"city_{stn}", "city")]
    if stn == "KSAN":
        cands = []
    cands += [(f"{hr:02d}h", "hour_overall"), ("overall_06_10", "overall")]
    for key, lvl in cands:
        v = bw.get(key)
        if v and v.get("n_book_sides", 0) > 0 and "sizes" in v:
            sz = v["sizes"]
            fill_k = [1.0] + [float(sz[str(int(k))]["mean_fill_frac"]) for k in KNOTS[1:]]
            slip_k = [0.0] + [float(sz[str(int(k))]["slip_c_vwap_weighted_all"]) / 100.0 for k in KNOTS[1:]]
            fill = np.interp(GRID, KNOTS, fill_k)
            slip = np.interp(GRID, KNOTS, slip_k)
            fill[0] = 1.0
            slip[0] = 0.0
            return fill, slip, lvl
    raise KeyError(stn)


fee_fn = E.kalshi_taker_fee


def trade_arrays(row, mult):
    fill, slip, lvl = get_curve(str(row.station_id), int(row.local_hour), str(row.group))
    filled = np.minimum(GRID * fill, GRID)
    s = slip * mult
    vwap = np.minimum(float(row.price) + s, 0.99)
    cost_cum = filled * vwap
    dcost = np.diff(cost_cum, prepend=0.0)
    dfill = np.diff(filled, prepend=0.0)
    marg = np.where(dfill > 1e-9, dcost / np.maximum(dfill, 1e-9), vwap)
    marg = np.maximum.accumulate(marg)
    return filled, vwap, marg, lvl


def simulate(trades_, bank0, policy, mult, w_dates, city_cap=0.05, day_cap=0.25, kelly_frac=0.25):
    bank = bank0
    daily_pnl, daily_deploy = [], []
    peak, maxdd, maxdd_pct = bank0, 0.0, 0.0
    n_orders = 0; slip_paid_w = 0.0; contr_tot = 0.0
    by_date = {d: g for d, g in trades_.groupby("climate_date")}
    for d in w_dates:
        b0 = bank0
        dep_day = 0.0; dep_city = {}; pnl_day = 0.0
        g = by_date.get(d)
        if g is not None and b0 > 1.0:
            g = g.sort_values(["as_of_ts", "model_ev"], ascending=[True, False], kind="mergesort")
            for row in g.itertuples(index=False):
                filled, vwap, marg, _ = trade_arrays(row, mult)
                pw = float(row.p) if bool(row.buy_yes) else 1.0 - float(row.p)
                buf = policy["buffer"]
                nmax = 0
                for N in range(1, 201):
                    mp = marg[N]
                    if mp + float(fee_fn(np.array([mp]))[0]) <= pw - buf:
                        nmax = N
                    else:
                        break
                if policy.get("edge_min") is not None and float(row.abs_edge) < policy["edge_min"]:
                    nmax = 0
                if nmax <= 0:
                    continue
                c1 = float(row.price) + float(row.fee)
                f_kelly = max(0.0, (pw - c1) / max(1e-9, 1.0 - c1))
                k_stake = kelly_frac * f_kelly * b0
                city_left = city_cap * b0 - dep_city.get(row.station_id, 0.0)
                day_left = day_cap * b0 - dep_day
                budget = min(k_stake, city_left, day_left)
                if budget <= 0:
                    continue
                N = 0
                for kk in range(1, nmax + 1):
                    cst = filled[kk] * (vwap[kk] + float(fee_fn(np.array([vwap[kk]]))[0]))
                    if cst <= budget + 1e-12:
                        N = kk
                    else:
                        break
                if N <= 0:
                    continue
                f_ct = filled[N]; px = vwap[N]
                fee = float(fee_fn(np.array([px]))[0])
                stake = f_ct * (px + fee)
                win = (float(row.pnl) + float(row.price) + float(row.fee))
                pnl_day += f_ct * (win - px - fee)
                dep_day += stake
                dep_city[row.station_id] = dep_city.get(row.station_id, 0.0) + stake
                n_orders += 1
                slip_paid_w += f_ct * (px - float(row.price)); contr_tot += f_ct
        bank += pnl_day
        daily_pnl.append(pnl_day); daily_deploy.append(dep_day)
        peak = max(peak, bank)
        dd = peak - bank
        if dd > maxdd:
            maxdd, maxdd_pct = dd, 100 * dd / peak
    nd = len(w_dates)
    dp = np.array(daily_pnl)
    return {"profit_usd": r(bank - bank0, 2), "profit_usd_per_day": r((bank - bank0) / nd, 3),
            "max_drawdown_usd": r(maxdd, 2), "max_drawdown_pct": r(maxdd_pct, 2),
            "avg_daily_capital_deployed_usd": r(np.mean(daily_deploy), 2),
            "losing_days": int((dp < 0).sum()), "worst_day_usd": r(dp.min(), 2),
            "n_orders": n_orders, "avg_walk_slip_c": r(100 * slip_paid_w / contr_tot, 3) if contr_tot > 0 else None,
            "n_days": nd}


for w in ("full_year", "oct_dec", "dec1_18"):
    a, b = WINDOWS[w]
    ad = np.sort(M.loc[(M.climate_date >= a) & (M.climate_date <= b), "climate_date"].unique())
    sec["l2_B5000"][w] = {}
    for thr in (0.08, 0.10):
        k = f"ge{int(thr*100)}c"
        pol = {"type": "tiered", "buffer": 0.03, "edge_min": thr}
        sec["l2_B5000"][w][k] = {}
        for m in MODELS:
            T = RAW[m]
            q = T[T.local_hour.isin((6, 10)) & (T.model_ev > 0) & (T.abs_edge >= thr - 1e-12)]
            c0 = E.dedupe_first_contract(q).copy()
            cw = c0[(c0.climate_date >= a) & (c0.climate_date <= b)]
            sec["l2_B5000"][w][k][m] = {f"slip_x{mult}": simulate(cw, 5000.0, pol, mult, ad) for mult in (1.0, 1.5)}
    print(f"l2 {w} done {time.time()-t0:.0f}s", flush=True)

fw_ref = ref_pol["sec4_bankroll_l2"]["results_noncompounding"]["full_year"]["tiered_buf3c_ge8c"]
a, b = WINDOWS["full_year"]
ad = np.sort(M.loc[(M.climate_date >= a) & (M.climate_date <= b), "climate_date"].unique())
T = RAW["h5_stack"]
q = T[T.local_hour.isin((6, 10)) & (T.model_ev > 0) & (T.abs_edge >= 0.08 - 1e-12)]
cw = E.dedupe_first_contract(q).copy()
rep_l2 = simulate(cw, 5000.0, {"type": "tiered", "buffer": 0.03, "edge_min": 0.08}, 1.0, ad)
res["checks"]["l2_reproduction_full_year_ge8c_B5000_slip1.0"] = {
    "new_profit_per_day": rep_l2["profit_usd_per_day"], "ref_profit_per_day": fw_ref["slip_x1.0"]["B5000"]["profit_usd_per_day"],
    "new_mdd_pct": rep_l2["max_drawdown_pct"], "ref_mdd_pct": fw_ref["slip_x1.0"]["B5000"]["max_drawdown_pct"]}

res["partB_variants"] = sec
res["models"] = MODELS
res["max_climate_date"] = str(M.climate_date.max())
res["wall_s"] = round(time.time() - t0, 1)
OUT.write_text(json.dumps(res, indent=1, default=str))
print("wrote", OUT, res["wall_s"], "s")
