#!/usr/bin/env python3
"""Track 3: KXHIGH cross-bracket joint structure and spatial cluster structure (offline, dev <= 2026-12-18).

$0 BigQuery, zero network, read-only against src/ and the live daemons.
Reads only rows with climate_date <= 2026-12-18 (predicate pushdown + assert).
Writes compact outputs to gitignored data/track3_structure/.

Usage: OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/track3_bracket_spatial_structure.py
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import step2b_full_year_econ as E  # noqa: E402
import eval_holdout_d0_rev as H  # noqa: E402

OUT = REPO / "data/track3_structure"
OUT.mkdir(parents=True, exist_ok=True)
DEV_END = pd.Timestamp("2026-12-18")
PCOL = "d0_rev_h5_stack"
L2_3DAY = REPO / "data/sim_l2_book_walk_3day.json"
FRAMES = [
    Path("/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146/data/placetime/dev5/frame.parquet"),
    Path("/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146/data/placetime/p13/frame.parquet"),
    Path("/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146/data/placetime/phllax/frame.parquet"),
    Path("/Users/tofuinparis/.t3/worktrees/sports/spatial-oos-17-cities-8a784f356ea3f0ee/data/spatial_oos17/frame_oos17.parquet"),
]
WINDOWS = {"full_oos": (dt.date(2026, 4, 17), dt.date(2026, 12, 18)),
           "oct_dec": (dt.date(2026, 10, 1), dt.date(2026, 12, 18)),
           "dec1_18": (dt.date(2026, 12, 1), dt.date(2026, 12, 18))}
META_START = dt.date(2026, 4, 17)   # first meta block: >= 4 weeks of d0_rev OOF (starts 2026-03-20) for training
EMBARGO = 3
BANK = 5000.0

COORDS = {  # station lat/lon (airport / observing site), consistent with frame stn_lat
    "KATL": (33.6407, -84.4277), "KAUS": (30.1830, -97.6799), "KBOS": (42.3606, -71.0096),
    "KDCA": (38.8483, -77.0345), "KDEN": (39.8466, -104.6562), "KDFW": (32.8974, -97.0403),
    "KEWR": (40.6825, -74.1694), "KHOU": (29.6454, -95.2789), "KLAS": (36.0840, -115.1537),
    "KLAX": (33.9382, -118.3866), "KMDW": (41.7860, -87.7524), "KMIA": (25.7906, -80.3164),
    "KMSP": (44.8831, -93.2289), "KMSY": (29.9934, -90.2580), "KNYC": (40.7789, -73.9692),
    "KOKC": (35.3931, -97.6007), "KPHL": (39.8683, -75.2311), "KPHX": (33.4278, -112.0037),
    "KSAN": (32.7336, -117.1831), "KSAT": (29.5337, -98.4698), "KSDF": (38.1744, -85.7360),
    "KSEA": (47.4447, -122.3136), "KSFO": (37.6196, -122.3656), "KTTN": (40.2767, -74.8135),
}
CLUSTERS = {
    "Northeast": ["KNYC", "KEWR", "KPHL", "KBOS", "KDCA", "KTTN"],
    "Texas_SouthCentral": ["KDFW", "KAUS", "KSAT", "KHOU", "KOKC"],
    "WestCoast": ["KLAX", "KSAN", "KSFO", "KSEA"],
    "Midwest": ["KMDW", "KMSP", "KSDF"],
    "Southeast": ["KATL", "KMIA", "KMSY"],
    "InlandWest": ["KDEN", "KLAS", "KPHX"],
}
STN2CLU = {s: c for c, ss in CLUSTERS.items() for s in ss}

t_start = time.time()


def log(*a):
    print(f"[{time.time() - t_start:6.1f}s]", *a, flush=True)


def r(x, n=4):
    try:
        return None if x is None or not np.isfinite(float(x)) else round(float(x), n)
    except Exception:
        return None


def fee(p):
    return E.kalshi_taker_fee(np.asarray(p, dtype="float64"))


# ------------------------------------------------------------------ data
def load() -> pd.DataFrame:
    cols = ["snapshot_id", "strike_type", "floor_strike", "cap_strike", "mkt_mean", "mkt_std",
            "cons_mean_f", "nbm_tmax_f", "overround_ask", "overround_mid"]
    f = pd.concat([pq.read_table(p, columns=cols).to_pandas() for p in FRAMES])
    M = pd.read_parquet(REPO / "data/train_wn3_d0_00z_preds.parquet",
                        filters=[("climate_date", "<=", DEV_END)])
    M["climate_date"] = pd.to_datetime(M["climate_date"])
    assert M["climate_date"].max() <= DEV_END
    J = M.merge(f, on="snapshot_id", how="left")
    assert J["strike_type"].notna().all()
    for p, tag in [(REPO / "data/wn3_24stn_d0_00z.parquet", "wn3_00z"), (REPO / "data/wn3_24stn_d1.parquet", "wn3_d1")]:
        w = pd.read_parquet(p)
        w["climate_date"] = pd.to_datetime(w["climate_date"])
        w = w[w["climate_date"] <= DEV_END]
        J = J.merge(w[["station_id", "climate_date", "wn3_tmax_mean_f"]].rename(columns={"wn3_tmax_mean_f": tag + "_mean"}),
                    on=["station_id", "climate_date"], how="left")
    J["sortkey"] = np.where(J.strike_type == "less", -1e9, np.where(J.strike_type == "greater", 1e9, J.floor_strike))
    J["bracket_rank"] = J.groupby(["event_ticker", "local_hour"]).sortkey.rank(method="first").astype(int)
    J["cd"] = J["climate_date"].dt.date
    J["ek"] = J["event_ticker"] + "|" + J["local_hour"].astype(str)
    return J.sort_values(["climate_date", "event_ticker", "local_hour", "bracket_rank"]).reset_index(drop=True)


def blocks(start: dt.date, end: dt.date, step: int = 14):
    out, cur = [], start
    while cur <= end:
        out.append((cur, min(cur + dt.timedelta(days=step - 1), end)))
        cur = cur + dt.timedelta(days=step)
    return out


# ------------------------------------------------------------------ economics harness (identical logic to locked harness)
L2 = json.loads(L2_3DAY.read_text())
CURVES = H.Curves(L2)


def simulate(trades_, w_dates, mult, sizing="baseline", ctx=None, kelly_frac=0.25, city_cap=0.05, day_cap=0.25,
             cluster_cap=None, keep_daily=True):
    """Fixed $5k, tiered buffer 3c, edge>=8c, L2 walk.
    sizing in {baseline, joint_event, cov_cluster, cluster_share, cluster_prop}.
    cluster_share: city cap stays 5%, but same-cluster cities after the first get a 2.5% city cap.
    cluster_prop: order budget scaled by 1/sqrt(1 + n_other_same_cluster_cities traded earlier that day).
    """
    fee_fn = E.kalshi_taker_fee
    bank = BANK
    daily_pnl, daily_deploy = [], []
    peak, maxdd_pct = BANK, 0.0
    maxdd_usd, dd_pct_at_max_usd = 0.0, 0.0
    n_orders = 0
    city_pnl: dict[str, float] = {}
    by_date = {d: g for d, g in trades_.groupby("climate_date")}
    for d in w_dates:
        b0 = BANK
        dep_day, dep_city, dep_clu, pnl_day = 0.0, {}, {}, 0.0
        traded_cities: list = []
        cluster_first_city: dict = {}
        g = by_date.get(d)
        if g is not None:
            g = g.sort_values(["as_of_ts", "model_ev"], ascending=[True, False], kind="mergesort")
            joint_budget = {}
            if sizing == "joint_event":
                joint_budget = joint_event_budgets(g, b0, kelly_frac)
            for row in g.itertuples(index=False):
                filled, vwap, marg = H.trade_arrays(CURVES, row, mult, fee_fn)
                pw = float(row.p) if bool(row.buy_yes) else 1.0 - float(row.p)
                nmax = 0
                for N in range(1, 201):
                    mp = marg[N]
                    if mp + float(fee_fn(np.array([mp]))[0]) <= pw - 0.03:
                        nmax = N
                    else:
                        break
                if float(row.abs_edge) < 0.08 - 1e-12:
                    nmax = 0
                if nmax <= 0:
                    continue
                c1 = float(row.price) + float(row.fee)
                k_stake = kelly_frac * max(0.0, (pw - c1) / max(1e-9, 1.0 - c1)) * b0
                if sizing == "joint_event":
                    k_stake = joint_budget.get(row.snapshot_id, 0.0)
                elif sizing == "cov_cluster":
                    k_stake = k_stake * ctx["scale"].get((d, row.station_id), 1.0)
                clu = STN2CLU[row.station_id]
                prior_same = [c_ for c_ in traded_cities if c_ != row.station_id and STN2CLU[c_] == clu]
                this_city_cap = city_cap
                if sizing == "cluster_share" and clu in cluster_first_city and cluster_first_city[clu] != row.station_id:
                    this_city_cap = 0.025
                if sizing == "cluster_prop":
                    n_other = len([c_ for c_ in traded_cities if c_ != row.station_id and STN2CLU[c_] == clu])
                    k_stake = k_stake / math.sqrt(1.0 + n_other)
                caps = [k_stake, this_city_cap * b0 - dep_city.get(row.station_id, 0.0), day_cap * b0 - dep_day]
                if cluster_cap is not None:
                    caps.append(cluster_cap * b0 - dep_clu.get(clu, 0.0))
                budget = min(caps)
                if budget <= 0:
                    continue
                N = 0
                for k in range(1, nmax + 1):
                    if filled[k] * (vwap[k] + float(fee_fn(np.array([vwap[k]]))[0])) <= budget + 1e-12:
                        N = k
                    else:
                        break
                if N <= 0:
                    continue
                f_ct, px = filled[N], vwap[N]
                fe = float(fee_fn(np.array([px]))[0])
                stake = f_ct * (px + fe)
                win = float(row.pnl) + float(row.price) + float(row.fee)
                pnl = f_ct * (win - px - fe)
                pnl_day += pnl
                dep_day += stake
                dep_city[row.station_id] = dep_city.get(row.station_id, 0.0) + stake
                dep_clu[clu] = dep_clu.get(clu, 0.0) + stake
                city_pnl[row.station_id] = city_pnl.get(row.station_id, 0.0) + pnl
                n_orders += 1
                if row.station_id not in traded_cities:
                    traded_cities.append(row.station_id)
                cluster_first_city.setdefault(clu, row.station_id)
        bank += pnl_day
        daily_pnl.append(pnl_day)
        daily_deploy.append(dep_day)
        peak = max(peak, bank)
        maxdd_pct = max(maxdd_pct, 100 * (peak - bank) / peak)
        dd_usd = peak - bank
        if dd_usd > maxdd_usd:
            maxdd_usd, dd_pct_at_max_usd = dd_usd, 100 * dd_usd / peak
    dp = np.array(daily_pnl)
    nd = len(w_dates)
    ci = E.boot_mean(dp, np.asarray(w_dates), block_len=3, n_boot=2000)["ci95"] if nd > 1 else [None, None]
    sd = dp.std(ddof=1) if nd > 1 else np.nan
    tot = bank - BANK
    cp = {k: v for k, v in city_pnl.items()}
    out = {"usd_per_day": r(tot / nd, 2), "ci95": [r(v, 2) for v in ci], "total_usd": r(tot, 2),
           "max_dd_pct": r(maxdd_pct, 2),
           "dd_pct_at_max_usd_dd_locked_def": r(dd_pct_at_max_usd, 2), "sharpe_ann": r(dp.mean() / sd * math.sqrt(365), 2) if sd and sd > 0 else None,
           "worst_day_usd": r(dp.min(), 2), "losing_days": int((dp < 0).sum()),
           "avg_deploy_usd": r(np.mean(daily_deploy), 1), "n_orders": n_orders, "n_days": nd,
           "top_city_share": r(max(cp.values()) / tot, 3) if cp and tot > 0 else None}
    if keep_daily:
        out["_daily"] = dp
    return out


def joint_event_budgets(g: pd.DataFrame, b0: float, kelly_frac: float) -> dict:
    """Exact joint Kelly over the mutually exclusive outcomes of each city-day event.

    Candidates = the event's selected trades (both hours pooled; a repeated market keeps its first signal).
    Decision variables: dollars staked s_j in trade j. Outcome k (bracket k wins) payoff:
      wealth = b0 - sum_j s_j + sum_j s_j * payoff_mult_j(k)
    maximise sum_k P_k log(wealth_k); P_k = model prob of bracket k (from the 06h vector if present else 10h).
    Budget = kelly_frac * optimal total... here: solve full Kelly, then scale stakes by kelly_frac.
    """
    res = {}
    for ev, gg in g.groupby("event_ticker"):
        gg = gg.drop_duplicates("market_ticker", keep="first")
        rows = list(gg.itertuples(index=False))
        m = len(rows)
        if m == 1:
            row = rows[0]
            pw = float(row.p) if bool(row.buy_yes) else 1.0 - float(row.p)
            c1 = float(row.price) + float(row.fee)
            res[row.snapshot_id] = kelly_frac * max(0.0, (pw - c1) / max(1e-9, 1.0 - c1)) * b0
            continue
        P = EVENT_PROBS[ev]  # length-6 model distribution
        ranks = np.array([RANK[row.snapshot_id] for row in rows]) - 1
        c = np.array([float(row.price) + float(row.fee) for row in rows])
        yes = np.array([bool(row.buy_yes) for row in rows])
        # payoff per $ staked if bracket k wins: win -> 1/c, lose -> 0
        A = np.zeros((6, m))
        for j in range(m):
            win_k = np.zeros(6, dtype=bool)
            if yes[j]:
                win_k[ranks[j]] = True
            else:
                win_k[:] = True
                win_k[ranks[j]] = False
            A[:, j] = np.where(win_k, 1.0 / c[j], 0.0)

        def negobj(s):
            w = b0 + (A @ s - s.sum())
            if np.any(w <= 1e-9):
                return 1e12
            return -float(np.sum(P * np.log(w)))

        s0 = np.zeros(m)
        cons = [{"type": "ineq", "fun": lambda s: 0.25 * b0 - s.sum()}]
        opt = minimize(negobj, s0, method="SLSQP", bounds=[(0.0, 0.25 * b0)] * m, constraints=cons,
                       options={"maxiter": 200, "ftol": 1e-10})
        s = np.clip(opt.x, 0.0, None) * kelly_frac
        for j, row in enumerate(rows):
            res[row.snapshot_id] = float(s[j])
        # markets dropped by dedupe inside event (second hour) get the same budget as their first signal
        for row in gg.itertuples(index=False):
            pass
        for row in g[g.event_ticker == ev].itertuples(index=False):
            if row.snapshot_id not in res:
                first = gg[gg.market_ticker == row.market_ticker]
                if len(first):
                    res[row.snapshot_id] = res.get(first.snapshot_id.iloc[0], 0.0)
    return res


EVENT_PROBS: dict = {}
RANK: dict = {}


def econ_trades(Mx: pd.DataFrame, pcol: str, hours=(6, 10), thr=0.08) -> pd.DataFrame:
    T = E.build_book_trades(Mx, pcol)
    Th = T[T.local_hour.isin(hours)]
    q = Th[(Th.model_ev > 0) & (Th.abs_edge >= thr - 1e-12)]
    return E.dedupe_first_contract(q).copy()


def econ_eval(cw: pd.DataFrame, windows=WINDOWS, **kw) -> dict:
    out = {}
    for wn, (a, b) in windows.items():
        wd = ALL_DATES[(ALL_DATES >= a) & (ALL_DATES <= b)]
        c = cw[(cw.climate_date >= a) & (cw.climate_date <= b)]
        cell = {"n_signals_1lot": int(len(c))}
        if len(c):
            pc = c.pnl.to_numpy(float) * 100
            cell["ev_c_1lot"] = r(pc.mean(), 3)
            cell["ev_ci95"] = [r(v, 3) for v in E.boot_mean(pc, c.climate_date.to_numpy(), block_len=3, n_boot=2000)["ci95"]]
            cell["no_share"] = r((~c.buy_yes.astype(bool)).mean(), 3)
        for m in (1.0, 1.5):
            s = simulate(c, wd, m, **kw)
            s.pop("_daily", None)
            cell[f"x{m}"] = s
        out[wn] = cell
    return out


def score_probs(Mx: pd.DataFrame, pcol: str, a: dt.date, b: dt.date) -> dict:
    L = Mx[(Mx.cd >= a) & (Mx.cd <= b) & Mx.local_hour.isin((6, 10)) & Mx[pcol].notna() & Mx[PCOL].notna()]
    L20 = L[(L.p_market >= 0.20) & (L.p_market <= 0.80)]
    def brier(p, y):
        return (np.asarray(p) - np.asarray(y)) ** 2
    d_ll = H.ll_bin(L[pcol], L.y) - H.ll_bin(L[PCOL], L.y)
    d_ll20 = H.ll_bin(L20[pcol], L20.y) - H.ll_bin(L20[PCOL], L20.y)
    d_br = brier(L[pcol], L.y) - brier(L[PCOL], L.y)
    # event multiclass log loss (winning bracket)
    W = L[L.y == 1]
    mc = -np.log(np.clip(W[pcol], 1e-6, 1))
    mc0 = -np.log(np.clip(W[PCOL], 1e-6, 1))
    dmc = mc - mc0
    return {"n_rows": int(len(L)), "ll_all": r(H.ll_bin(L[pcol], L.y).mean(), 5),
            "ll_base_all": r(H.ll_bin(L[PCOL], L.y).mean(), 5),
            "dll_vs_base_all": r(d_ll.mean(), 5),
            "dll_vs_base_all_ci95": [r(v, 5) for v in E.boot_mean(d_ll, L.cd.to_numpy(), block_len=3, n_boot=2000)["ci95"]],
            "ll_20_80": r(H.ll_bin(L20[pcol], L20.y).mean(), 5),
            "ll_base_20_80": r(H.ll_bin(L20[PCOL], L20.y).mean(), 5),
            "ll_market_20_80": r(H.ll_bin(L20.p_market, L20.y).mean(), 5),
            "dll_vs_base_20_80": r(d_ll20.mean(), 5),
            "dll_vs_base_20_80_ci95": [r(v, 5) for v in E.boot_mean(d_ll20, L20.cd.to_numpy(), block_len=3, n_boot=2000)["ci95"]],
            "brier_all": r(brier(L[pcol], L.y).mean(), 5), "dbrier_vs_base_all": r(d_br.mean(), 5),
            "multiclass_ll": r(mc.mean(), 5), "multiclass_ll_base": r(mc0.mean(), 5),
            "dmulticlass_vs_base": r(dmc.mean(), 5),
            "dmulticlass_ci95": [r(v, 5) for v in E.boot_mean(np.asarray(dmc), W.cd.to_numpy(), block_len=3, n_boot=2000)["ci95"]]}


# ------------------------------------------------------------------ main
J = load()
log("loaded", J.shape, J.climate_date.min().date(), J.climate_date.max().date())
ALL_DATES = np.sort(J.cd.unique())
RES: dict = {"guardrails": {"bigquery_usd": 0, "network_calls": 0, "live_capital_usd": 0,
                            "max_climate_date_read": str(J.climate_date.max().date()), "holdout_rows_read": 0}}
for sid, rk in zip(J.snapshot_id, J.bracket_rank):
    RANK[sid] = int(rk)

# event model distributions for joint Kelly: prefer 06h vector, fallback 10h
for hr in (10, 6):
    s = J[(J.local_hour == hr) & J[PCOL].notna()]
    for ev, gg in s.groupby("event_ticker"):
        v = np.zeros(6)
        v[gg.bracket_rank.to_numpy() - 1] = gg[PCOL].to_numpy()
        EVENT_PROBS[ev] = v / v.sum()

# =============== sanity: reproduce locked anchor on Oct 1 - Dec 18 with full dev dates
Jd = J.copy()
Jd["climate_date"] = Jd["cd"]
base_anchor = econ_trades(Jd, PCOL)
rep = {}
for wn, (a, b) in {"oct_dec": WINDOWS["oct_dec"], "dec1_18": WINDOWS["dec1_18"],
                   "full_year": (dt.date(2026, 3, 6), dt.date(2026, 12, 18))}.items():
    wd = ALL_DATES[(ALL_DATES >= a) & (ALL_DATES <= b)]
    c = base_anchor[(base_anchor.climate_date >= a) & (base_anchor.climate_date <= b)]
    rep[wn] = {f"x{m}": simulate(c, wd, m)["usd_per_day"] for m in (1.0, 1.5)}
RES["anchor_reproduction_locked_harness"] = rep
log("anchor reproduction", rep)

# ===================================================================== PART A
A: dict = {}
# ---- A1 coherence audit
J["fee_yes"] = fee(J.yes_ask.to_numpy())
J["no_ask"] = 1.0 - J.yes_bid
J["fee_no"] = fee(J.no_ask.to_numpy())
g = J.groupby(["event_ticker", "local_hour"])
EV = pd.DataFrame({"sum_ask": g.yes_ask.sum(), "sum_bid": g.yes_bid.sum(), "sum_mid": g.raw_mid.sum(),
                   "cost_yes_basket": g.yes_ask.sum() + g.fee_yes.sum(),
                   "cost_no_basket": g.no_ask.sum() + g.fee_no.sum(),
                   "n2s": g.two_sided.sum(), "maxage": g.quote_age_min.max(), "cd": g.cd.first()})
EV["hr"] = [i[1] for i in EV.index]
EV["pnl_yes_basket"] = 1.0 - EV.cost_yes_basket
EV["pnl_no_basket"] = 5.0 - EV.cost_no_basket
coh = {}
for hr in (6, 10, 14, 17):
    e = EV[EV.hr == hr]
    coh[f"{hr:02d}h"] = {
        "n_city_day": int(len(e)),
        "sum_raw_mid_mean": r(e.sum_mid.mean(), 4), "sum_raw_mid_median": r(e.sum_mid.median(), 4),
        "share_sum_mid_gt_1": r((e.sum_mid > 1 + 1e-9).mean(), 4),
        "sum_ask_median": r(e.sum_ask.median(), 4), "sum_bid_median": r(e.sum_bid.median(), 4),
        "n_sum_ask_lt_1": int((e.sum_ask < 1 - 1e-9).sum()), "n_sum_bid_gt_1": int((e.sum_bid > 1 + 1e-9).sum()),
        "n_buy_all_yes_profitable_after_fees": int((e.pnl_yes_basket > 1e-9).sum()),
        "n_buy_all_no_profitable_after_fees": int((e.pnl_no_basket > 1e-9).sum()),
        "sum_profit_usd_per_basket_unit_after_fees": r(e.pnl_yes_basket.clip(lower=0).sum() + e.pnl_no_basket.clip(lower=0).sum(), 3),
        "share_all6_two_sided": r((e.n2s == 6).mean(), 4),
    }
A["coherence_audit"] = coh

# monotonicity / dutch-book across nested strikes within an event: skipped (all events are 6-way partitions)
# unimodality + wing/center bias at 06h/10h
def n_peaks(v):
    n = 0
    for i in range(len(v)):
        lft = v[i - 1] if i > 0 else -1.0
        rgt = v[i + 1] if i < len(v) - 1 else -1.0
        if v[i] > lft and v[i] >= rgt:
            n += 1
    return n


Jm = J[J[PCOL].notna()].sort_values(["event_ticker", "local_hour", "bracket_rank"])
gg = Jm.groupby(["event_ticker", "local_hour"])
pk_m = gg.raw_mid.apply(lambda v: n_peaks(v.to_numpy()))
pk_p = gg[PCOL].apply(lambda v: n_peaks(v.to_numpy()))
hrs = pd.Series([i[1] for i in pk_m.index], index=pk_m.index)
uni = {}
for hr in (6, 10):
    uni[f"{hr:02d}h"] = {"market_mid_multimodal_share": r((pk_m[hrs == hr] > 1).mean(), 4),
                         "model_multimodal_share": r((pk_p[hrs == hr] > 1).mean(), 4),
                         "n_events": int((hrs == hr).sum())}
A["unimodality"] = uni
wc = {}
for hr in (6, 10):
    s = Jm[Jm.local_hour == hr]
    t = s.groupby("bracket_rank").agg(n=("y", "size"), realized=("y", "mean"), raw_mid=("raw_mid", "mean"),
                                      p_market_norm=("p_market", "mean"), model=(PCOL, "mean"))
    rows = {}
    for rk_, row in t.iterrows():
        ss = s[s.bracket_rank == rk_]
        dm = (ss.raw_mid - ss.y).to_numpy()
        rows[int(rk_)] = {"n": int(row.n), "realized": r(row.realized), "raw_mid": r(row.raw_mid),
                          "mid_minus_realized": r(row.raw_mid - row.realized),
                          "mid_minus_realized_ci95": [r(v) for v in E.boot_mean(dm, ss.cd.to_numpy(), 3, 2000)["ci95"]],
                          "model": r(row.model), "model_minus_realized": r(row.model - row.realized)}
    wc[f"{hr:02d}h"] = rows
A["wing_center_bias_by_rank"] = wc
# favorite-longshot by price bucket, taker both sides, morning
Mb = J[J.local_hour.isin((6, 10)) & J.two_sided.astype(bool) & (J.yes_ask > J.yes_bid)].copy()
Mb["pb"] = pd.cut(Mb.raw_mid, [0, .05, .10, .20, .35, .50, .65, .80, 1.0])
Mb["yes_pnl"] = Mb.y - Mb.yes_ask - fee(Mb.yes_ask.to_numpy())
Mb["no_pnl"] = (1 - Mb.y) - Mb.no_ask - fee(Mb.no_ask.to_numpy())
fl = {}
for k, s in Mb.groupby("pb", observed=True):
    fl[str(k)] = {"n": int(len(s)), "realized": r(s.y.mean()), "raw_mid": r(s.raw_mid.mean()),
                  "buy_yes_at_ask_pnl_c": r(100 * s.yes_pnl.mean(), 2), "buy_no_pnl_c": r(100 * s.no_pnl.mean(), 2)}
A["price_bucket_calibration_morning_two_sided"] = fl
log("A1 done")

# ---- A2 joint calibration (expanding window, 14-day blocks, 3-day embargo)
EPS = 1e-6
Jm = Jm.copy()
keys = Jm.groupby(["event_ticker", "local_hour"]).ngroup()
Jm["gid"] = keys
# build event matrices
piv_m = Jm.pivot_table(index="gid", columns="bracket_rank", values=PCOL)
piv_q = Jm.pivot_table(index="gid", columns="bracket_rank", values="p_market")
piv_y = Jm.pivot_table(index="gid", columns="bracket_rank", values="y")
meta = Jm.groupby("gid").agg(cd=("cd", "first"), hr=("local_hour", "first"), ev=("event_ticker", "first"))
PM = np.clip(piv_m.to_numpy(), EPS, 1); PM /= PM.sum(1, keepdims=True)
PQ = np.clip(piv_q.to_numpy(), EPS, 1); PQ /= PQ.sum(1, keepdims=True)
YY = piv_y.to_numpy()
LM, LQ = np.log(PM), np.log(PQ)
ranks = np.arange(1, 7)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(P, Y):
    return -float(np.mean(np.log(np.clip((P * Y).sum(1), 1e-12, 1))))


def fit_variant(kind, idx):
    lm, lq, y = LM[idx], LQ[idx], YY[idx]
    if kind == "temp_model":
        f = lambda th: nll(softmax(lm / np.exp(th[0])), y)
        o = minimize(f, [0.0], method="Nelder-Mead")
        return {"T": float(np.exp(o.x[0]))}
    if kind == "logpool":
        f = lambda th: nll(softmax(th[0] * lm + th[1] * lq), y)
        o = minimize(f, [1.0, 0.0], method="Nelder-Mead", options={"maxiter": 400})
        return {"a": float(o.x[0]), "b": float(o.x[1])}
    if kind == "rank_cal":
        def f(th):
            T = np.exp(th[0]); c = np.concatenate([[0.0], th[1:]])
            return nll(softmax(lm / T + c[None, :]), y)
        o = minimize(f, np.zeros(6), method="Nelder-Mead", options={"maxiter": 1200})
        return {"T": float(np.exp(o.x[0])), "c": [0.0] + [float(v) for v in o.x[1:]]}
    if kind == "logpool_rank":
        def f(th):
            c = np.concatenate([[0.0], th[2:]])
            return nll(softmax(th[0] * lm + th[1] * lq + c[None, :]), y)
        o = minimize(f, np.array([1.0, 0.0, 0, 0, 0, 0, 0]), method="Nelder-Mead", options={"maxiter": 2000})
        return {"a": float(o.x[0]), "b": float(o.x[1]), "c": [0.0] + [float(v) for v in o.x[2:]]}
    raise ValueError(kind)


def apply_variant(kind, prm, idx):
    lm, lq = LM[idx], LQ[idx]
    if kind == "temp_model":
        return softmax(lm / prm["T"])
    if kind == "logpool":
        return softmax(prm["a"] * lm + prm["b"] * lq)
    if kind == "rank_cal":
        return softmax(lm / prm["T"] + np.array(prm["c"])[None, :])
    if kind == "logpool_rank":
        return softmax(prm["a"] * lm + prm["b"] * lq + np.array(prm["c"])[None, :])


VARIANTS = ["temp_model", "logpool", "rank_cal", "logpool_rank"]
cal_pred = {v: np.full(PM.shape, np.nan) for v in VARIANTS}
cal_params = {v: [] for v in VARIANTS}
gid_cd = meta.cd.to_numpy()
for W, W_end in blocks(META_START, dt.date(2026, 12, 18)):
    cut = W - dt.timedelta(days=EMBARGO)
    tr = np.where(gid_cd <= cut)[0]
    te = np.where((gid_cd >= W) & (gid_cd <= W_end))[0]
    assert gid_cd[tr].max() <= cut
    for v in VARIANTS:
        prm = fit_variant(v, tr)
        cal_pred[v][te] = apply_variant(v, prm, te)
        cal_params[v].append({"block_start": str(W), "train_events": int(len(tr)), **prm})
# map back to rows
gid_index = {gid: i for i, gid in enumerate(piv_m.index)}
J["meta_ok"] = False
row_g = J.ek.map(Jm.drop_duplicates("ek").set_index("ek").gid)
for v in VARIANTS:
    col = np.full(len(J), np.nan)
    ok = row_g.notna().to_numpy()
    gi = row_g[ok].astype(int).map(gid_index).to_numpy()
    rk = J.loc[ok, "bracket_rank"].to_numpy() - 1
    col[np.where(ok)[0]] = cal_pred[v][gi, rk]
    J["cal_" + v] = col
A["joint_calibration_params_by_block"] = cal_params
A["joint_calibration_scores"] = {}
for v in ["base"] + VARIANTS:
    pc = PCOL if v == "base" else "cal_" + v
    A["joint_calibration_scores"][v] = {wn: score_probs(J[J[pc].notna()], pc, a, b) for wn, (a, b) in WINDOWS.items()}
A["joint_calibration_econ"] = {}
for v in ["base"] + VARIANTS:
    pc = PCOL if v == "base" else "cal_" + v
    Mx = Jd.copy()
    Mx[pc] = J[pc].to_numpy()
    cw = econ_trades(Mx[Mx[pc].notna()], pc)
    cw = cw[cw.climate_date >= META_START]
    A["joint_calibration_econ"][v] = econ_eval(cw)
    log("calib econ", v, {w: (A["joint_calibration_econ"][v][w]["x1.0"]["usd_per_day"], A["joint_calibration_econ"][v][w]["x1.5"]["usd_per_day"]) for w in WINDOWS})

# ---- A3 relative-value / basket selection rules on baseline probabilities
rk_map = J.set_index("snapshot_id").bracket_rank
ovr_map = J.set_index("snapshot_id").overround_mid
T_all = E.build_book_trades(Jd, PCOL)
T_all["bracket_rank"] = T_all.snapshot_id.map(rk_map)
T_all["overround_mid"] = T_all.snapshot_id.map(ovr_map)
Tm = T_all[T_all.local_hour.isin((6, 10))].copy()
Tm["gap"] = Tm.p - Tm.q  # model minus normalized market
base_q = Tm[(Tm.model_ev > 0) & (Tm.abs_edge >= 0.08 - 1e-12)]
base_sel = E.dedupe_first_contract(base_q).copy()

# RV1: per event-hour keep only the most underpriced (max gap) and most overpriced (min gap) qualifying bracket
def rv_extreme(df):
    keep = []
    for _, gg2 in df.groupby(["event_ticker", "local_hour"]):
        keep.append(gg2.gap.idxmax())
        if gg2.gap.min() < 0:
            keep.append(gg2.gap.idxmin())
    return df.loc[sorted(set(keep))]


rv1 = E.dedupe_first_contract(rv_extreme(base_q)).copy()
# RV2: pair trades only: event-hours where there is both a qualifying YES (underpriced) and a qualifying NO (overpriced)
pair_keys = []
for k, gg2 in base_q.groupby(["event_ticker", "local_hour"]):
    if gg2.buy_yes.astype(bool).any() and (~gg2.buy_yes.astype(bool)).any():
        pair_keys.append(k)
pk = pd.MultiIndex.from_tuples(pair_keys, names=["event_ticker", "local_hour"]) if pair_keys else None
if pk is not None:
    bq_idx = base_q.set_index(["event_ticker", "local_hour"])
    rv2 = bq_idx[bq_idx.index.isin(pk)].reset_index()
    rv2 = E.dedupe_first_contract(rv2).copy()
else:
    rv2 = base_q.iloc[0:0].copy()
# RV3: complement trade -- for every qualifying YES trade on bracket k, also buy NO on the most overpriced other bracket
extra = []
yes_tr = base_sel[base_sel.buy_yes.astype(bool)]
Tm_valid = Tm[Tm.valid.astype(bool)] if "valid" in Tm.columns else Tm
for row in yes_tr.itertuples(index=False):
    cand = Tm[(Tm.event_ticker == row.event_ticker) & (Tm.local_hour == row.local_hour) & (Tm.market_ticker != row.market_ticker)]
    if not len(cand):
        continue
    j = cand.gap.idxmin()
    c = cand.loc[j]
    if c.gap < 0 and not bool(c.buy_yes) and c.model_ev > 0:
        extra.append(j)
rv3 = pd.concat([base_sel, Tm.loc[sorted(set(extra))]]).drop_duplicates("market_ticker", keep="first").copy()

# RV4: overround-conditioned side filter, threshold = expanding median of event overround_mid (prior blocks only)
ev_or = J[J.local_hour.isin((6, 10))].groupby("ek").agg(ovr=("overround_mid", "first"), cd=("cd", "first"))
thr_by_ek = {}
for W, W_end in blocks(META_START, dt.date(2026, 12, 18)):
    cut = W - dt.timedelta(days=EMBARGO)
    med = ev_or[ev_or.cd <= cut].ovr.median()
    for k in ev_or[(ev_or.cd >= W) & (ev_or.cd <= W_end)].index:
        thr_by_ek[k] = med
bs = base_sel.copy()
bs["ek"] = bs.event_ticker + "|" + bs.local_hour.astype(str)
bs["ovr_thr"] = bs.ek.map(thr_by_ek)
hi = bs.overround_mid >= bs.ovr_thr
rv4 = bs[(hi & ~bs.buy_yes.astype(bool)) | (~hi & bs.buy_yes.astype(bool))].copy()   # high overround -> NO only, low -> YES only
rv5 = bs[~(hi & bs.buy_yes.astype(bool))].copy()  # drop YES trades in high-overround events only
# RV6: rank filter -- drop trades on modal rank-3 YES? (descriptive; skip to avoid data snooping) -> instead: wings only vs center
A["relative_value_econ"] = {}
for nm, cw in {"baseline": base_sel, "rv1_extreme_brackets_only": rv1, "rv2_pair_events_only": rv2,
               "rv3_yes_plus_complement_no": rv3, "rv4_overround_side_switch": rv4,
               "rv5_drop_yes_in_high_overround": rv5}.items():
    cw = cw[cw.climate_date >= META_START]
    A["relative_value_econ"][nm] = econ_eval(cw)
    log("RV", nm, {w: (A["relative_value_econ"][nm][w]["x1.0"]["usd_per_day"], A["relative_value_econ"][nm][w]["x1.5"]["usd_per_day"]) for w in WINDOWS})
RES["partA"] = A

# ===================================================================== PART B
B: dict = {}
# station-day realized high proxy from settlement
wr = J[(J.y == 1)].drop_duplicates(["station_id", "climate_date"]).copy()
wr["realized_f"] = np.where(wr.strike_type == "between", (wr.floor_strike + wr.cap_strike) / 2.0,
                            np.where(wr.strike_type == "less", wr.cap_strike - 1.5, wr.floor_strike + 1.5))
real_map = wr.set_index(["station_id", "climate_date"]).realized_f

# station snapshots (one row per station/date/hour)
SN = J.drop_duplicates(["station_id", "climate_date", "local_hour"])[
    ["station_id", "climate_date", "cd", "local_hour", "as_of_ts", "mkt_mean", "wn3_00z_mean", "wn3_d1_mean", "cons_mean_f"]].copy()
SN["rev"] = SN.wn3_00z_mean - SN.wn3_d1_mean
SN["disc"] = SN.mkt_mean - SN.wn3_00z_mean
SN["realized_f"] = [real_map.get((s, d), np.nan) for s, d in zip(SN.station_id, SN.climate_date)]

# causal neighbor features for each target station snapshot at 06h/10h
stns = sorted(COORDS)
def hav(a, b):
    la1, lo1 = map(math.radians, COORDS[a]); la2, lo2 = map(math.radians, COORDS[b])
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


DIST = {a: {b: hav(a, b) for b in stns if b != a} for a in stns}
KNN = {a: sorted(DIST[a], key=DIST[a].get)[:4] for a in stns}
feat_rows = []
leak_naive_count = 0
for d, gd in SN.groupby("climate_date"):
    day_rev = gd.drop_duplicates("station_id").set_index("station_id").rev
    for t in gd[gd.local_hour.isin((6, 10))].itertuples(index=False):
        s = t.station_id
        # latest same-day snapshot of each other station with as_of_ts <= t.as_of_ts (causal)
        o = gd[(gd.station_id != s) & (gd.as_of_ts <= t.as_of_ts)]
        o = o.sort_values("as_of_ts").groupby("station_id").tail(1).set_index("station_id")
        clu = [x for x in CLUSTERS[STN2CLU[s]] if x != s]
        knn = KNN[s]
        def wmean(vals, keys, weights=None):
            v = [(vals[k], (weights[k] if weights else 1.0)) for k in keys if k in vals and np.isfinite(vals[k])]
            if not v:
                return np.nan
            return float(sum(a * w for a, w in v) / sum(w for _, w in v))
        revd = day_rev.to_dict()
        discd = o.disc.to_dict()
        mktd = o.mkt_mean.to_dict()
        inv = {k: 1.0 / max(DIST[s][k], 1.0) for k in DIST[s]}
        row = {"station_id": s, "climate_date": d, "local_hour": t.local_hour,
               "own_rev": t.rev, "own_disc": t.disc,
               "clu_rev": wmean(revd, clu), "knn_rev": wmean(revd, knn),
               "clu_disc_causal": wmean(discd, clu), "knn_disc_causal": wmean(discd, knn),
               "dist_disc_causal": wmean(discd, list(discd), inv),
               "n_nbr_mkt_causal": int(len(o)),
               "clu_mkt_minus_own_mkt": (wmean(mktd, clu) - t.mkt_mean) if np.isfinite(wmean(mktd, clu)) else np.nan,
               }
        row["clu_rev_minus_own"] = row["clu_rev"] - t.rev if np.isfinite(row["clu_rev"]) and np.isfinite(t.rev) else np.nan
        row["synoptic_shock"] = float(np.nanmean(np.abs(day_rev.to_numpy()))) if day_rev.notna().any() else np.nan
        row["synoptic_signed"] = float(np.nanmean(day_rev.to_numpy())) if day_rev.notna().any() else np.nan
        feat_rows.append(row)
SF = pd.DataFrame(feat_rows)
SF["climate_date"] = pd.to_datetime(SF.climate_date)
B["neighbor_feature_coverage"] = {c: r(SF[c].notna().mean(), 4) for c in SF.columns if c not in ("station_id", "climate_date", "local_hour")}
B["causal_neighbor_market_availability_mean_n"] = {f"{h:02d}h": r(SF[SF.local_hour == h].n_nbr_mkt_causal.mean(), 2) for h in (6, 10)}
log("spatial features", SF.shape)

# realized error correlations
SD = SN[SN.local_hour == 6].drop_duplicates(["station_id", "climate_date"]).copy()
SD["err_wn3"] = SD.realized_f - SD.wn3_00z_mean
SD["err_mkt"] = SD.realized_f - SD.mkt_mean
corr_out = {}
for col in ("err_wn3", "err_mkt", "rev"):
    P = SD.pivot_table(index="climate_date", columns="station_id", values=col)
    C = P.corr(min_periods=30)
    within, between = [], []
    for i, a in enumerate(C.columns):
        for b in C.columns[i + 1:]:
            v = C.loc[a, b]
            if not np.isfinite(v):
                continue
            (within if STN2CLU[a] == STN2CLU[b] else between).append(v)
    per_clu = {}
    for c, ss in CLUSTERS.items():
        vals = [C.loc[a, b] for i, a in enumerate(ss) for b in ss[i + 1:] if a in C and b in C and np.isfinite(C.loc[a, b])]
        per_clu[c] = r(np.mean(vals), 3) if vals else None
    corr_out[col] = {"mean_within_cluster_corr": r(np.mean(within), 3), "mean_cross_cluster_corr": r(np.mean(between), 3),
                     "per_cluster_mean_corr": per_clu, "n_dates": int(P.shape[0]),
                     "matrix": {a: {b: r(C.loc[a, b], 2) for b in C.columns} for a in C.columns}}
B["same_day_error_correlation"] = corr_out
log("correlations done")

# spatial meta-model: expanding-window LightGBM residual on logit scale, 06h+10h rows
import lightgbm as lgb  # noqa: E402

Jm2 = J[J[PCOL].notna() & J.local_hour.isin((6, 10))].copy()
Jm2 = Jm2.merge(SF, on=["station_id", "climate_date", "local_hour"], how="left")
def lg(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))
Jm2["l_model"] = lg(Jm2[PCOL].to_numpy())
Jm2["l_mkt"] = lg(Jm2.p_market.to_numpy())
Jm2["l_model_minus_mkt"] = Jm2.l_model - Jm2.l_mkt
CTRL = ["l_model", "l_mkt", "l_model_minus_mkt", "bracket_rank", "local_hour", "own_rev", "own_disc", "p_market"]
SPAT = CTRL + ["clu_rev", "knn_rev", "clu_rev_minus_own", "clu_disc_causal", "knn_disc_causal", "dist_disc_causal",
               "clu_mkt_minus_own_mkt", "synoptic_shock", "synoptic_signed", "n_nbr_mkt_causal"]
SPAT_FCST_ONLY = CTRL + ["clu_rev", "knn_rev", "clu_rev_minus_own", "synoptic_shock", "synoptic_signed"]
params = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 200,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0,
          "num_threads": 1, "verbose": -1, "seed": 7}
for nm, feats in {"meta_ctrl": CTRL, "meta_spatial": SPAT, "meta_spatial_fcst_only": SPAT_FCST_ONLY}.items():
    Jm2[nm] = np.nan
    for W, W_end in blocks(META_START, dt.date(2026, 12, 18)):
        cut = pd.Timestamp(W - dt.timedelta(days=EMBARGO))
        tr = Jm2[Jm2.climate_date <= cut]
        # internal validation: last 21 days of training for early stopping
        vcut = tr.climate_date.max() - pd.Timedelta(days=21)
        trn, val = tr[tr.climate_date <= vcut], tr[tr.climate_date > vcut]
        te_mask = (Jm2.climate_date >= pd.Timestamp(W)) & (Jm2.climate_date <= pd.Timestamp(W_end))
        dtr = lgb.Dataset(trn[feats], trn.y)
        dval = lgb.Dataset(val[feats], val.y, reference=dtr)
        bst = lgb.train(params, dtr, num_boost_round=600, valid_sets=[dval],
                        callbacks=[lgb.early_stopping(50, verbose=False)])
        Jm2.loc[te_mask, nm] = bst.predict(Jm2.loc[te_mask, feats], num_iteration=bst.best_iteration)
    # renormalize within event-hour
    ssum = Jm2.groupby("ek")[nm].transform("sum")
    Jm2[nm + "_n"] = Jm2[nm] / ssum
    log("meta", nm, "done")
B["spatial_feature_scores"] = {}
for nm in ["base", "meta_ctrl_n", "meta_spatial_n", "meta_spatial_fcst_only_n"]:
    pc = PCOL if nm == "base" else nm
    B["spatial_feature_scores"][nm] = {wn: score_probs(Jm2[Jm2[pc].notna()], pc, a, b) for wn, (a, b) in WINDOWS.items()}
B["spatial_feature_econ"] = {}
for nm in ["base", "meta_ctrl_n", "meta_spatial_n", "meta_spatial_fcst_only_n"]:
    pc = PCOL if nm == "base" else nm
    Mx = Jm2[Jm2[pc].notna()].copy()
    Mx["climate_date"] = Mx["cd"]
    cw = econ_trades(Mx, pc)
    cw = cw[cw.climate_date >= META_START]
    B["spatial_feature_econ"][nm] = econ_eval(cw)
    log("spatial econ", nm, {w: (B["spatial_feature_econ"][nm][w]["x1.0"]["usd_per_day"], B["spatial_feature_econ"][nm][w]["x1.5"]["usd_per_day"]) for w in WINDOWS})
# spatial increment vs control (paired)
inc = {}
for a_nm, b_nm in [("meta_spatial_n", "meta_ctrl_n"), ("meta_spatial_fcst_only_n", "meta_ctrl_n")]:
    inc[f"{a_nm}_minus_{b_nm}"] = {}
    for wn, (a, b) in WINDOWS.items():
        L = Jm2[(Jm2.cd >= a) & (Jm2.cd <= b) & Jm2[a_nm].notna()]
        d = H.ll_bin(L[a_nm], L.y) - H.ll_bin(L[b_nm], L.y)
        inc[f"{a_nm}_minus_{b_nm}"][wn] = {"dll": r(d.mean(), 5), "ci95": [r(v, 5) for v in E.boot_mean(d, L.cd.to_numpy(), 3, 2000)["ci95"]]}
B["spatial_increment_vs_control"] = inc

# ---- B3 portfolio sizing
bsz = base_sel[base_sel.climate_date >= META_START].copy()
# expanding cluster correlation of station daily baseline 1-lot pnl and of wn3 errors
SD["err_mkt_dm"] = SD.err_mkt - SD.groupby("climate_date").err_mkt.transform("mean")
size_out = {}
variants = {
    "baseline_quarter_kelly": dict(sizing="baseline"),
    "joint_event_kelly": dict(sizing="joint_event"),
    "cluster_cap_10pct": dict(sizing="baseline", cluster_cap=0.10),
    "cluster_cap_075pct": dict(sizing="baseline", cluster_cap=0.075),
}
# covariance-aware scaling: scale each station's Kelly by 1/(1 + sum_{other traded stations same day} max(rho,0)*w)
errP = SD.pivot_table(index="climate_date", columns="station_id", values="err_mkt")
def cov_scales(cw, shrink=0.5):
    scale = {}
    dates = np.sort(cw.climate_date.unique())
    for d in dates:
        cut = d - dt.timedelta(days=EMBARGO)
        hist = errP[errP.index < pd.Timestamp(cut)]
        C = hist.corr(min_periods=30).fillna(0.0)
        traded = cw[cw.climate_date == d].station_id.unique()
        for s in traded:
            others = [o for o in traded if o != s]
            rho_sum = sum(max(float(C.loc[s, o]) if (s in C.index and o in C.columns) else 0.0, 0.0) for o in others)
            scale[(d, s)] = 1.0 / (1.0 + shrink * rho_sum)
    return scale
cov_ctx = {"scale": cov_scales(bsz)}
variants["cov_scaled_kelly_errmkt"] = dict(sizing="cov_cluster", ctx=cov_ctx)
variants["cluster_share_cap_2.5pct_extra_city"] = dict(sizing="cluster_share")
variants["cluster_prop_inv_sqrt"] = dict(sizing="cluster_prop")
for nm, kw in variants.items():
    size_out[nm] = {}
    for wn, (a, b) in WINDOWS.items():
        wd = ALL_DATES[(ALL_DATES >= a) & (ALL_DATES <= b)]
        c = bsz[(bsz.climate_date >= a) & (bsz.climate_date <= b)]
        size_out[nm][wn] = {}
        for m in (1.0, 1.5):
            s = simulate(c, wd, m, **kw)
            s.pop("_daily", None)
            size_out[nm][wn][f"x{m}"] = s
    log("sizing", nm, {w: (size_out[nm][w]["x1.0"]["usd_per_day"], size_out[nm][w]["x1.0"]["sharpe_ann"], size_out[nm][w]["x1.0"]["max_dd_pct"]) for w in WINDOWS})
# higher-Kelly sweep on baseline vs covariance/cluster variants: does correlation-aware sizing unlock more PnL at equal DD?
sweep = {}
for nm in ("baseline_quarter_kelly", "joint_event_kelly", "cov_scaled_kelly_errmkt", "cluster_cap_10pct",
           "cluster_share_cap_2.5pct_extra_city", "cluster_prop_inv_sqrt"):
    kw = dict(variants[nm])
    sweep[nm] = {}
    for kf in (0.25, 0.375, 0.5, 0.75):
        kw2 = dict(kw); kw2["kelly_frac"] = kf
        a, b = WINDOWS["oct_dec"]
        wd = ALL_DATES[(ALL_DATES >= a) & (ALL_DATES <= b)]
        c = bsz[(bsz.climate_date >= a) & (bsz.climate_date <= b)]
        row = {}
        for m in (1.0, 1.5):
            s = simulate(c, wd, m, **kw2)
            s.pop("_daily", None)
            row[f"x{m}"] = {k: s[k] for k in ("usd_per_day", "ci95", "max_dd_pct", "sharpe_ann", "worst_day_usd", "avg_deploy_usd", "dd_pct_at_max_usd_dd_locked_def")}
        sweep[nm][f"kelly_{kf}"] = row
B["portfolio_sizing"] = size_out
B["portfolio_kelly_sweep_oct_dec"] = sweep
# baseline daily pnl correlation across stations (Oct-Dec) for context
RES["partB"] = B
RES["wall_s"] = r(time.time() - t_start, 1)
(OUT / "track3_results.json").write_text(json.dumps(RES, indent=1, default=str))
SF.to_parquet(OUT / "spatial_features.parquet")
log("wrote", OUT / "track3_results.json")
