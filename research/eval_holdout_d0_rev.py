#!/usr/bin/env python3
"""Pre-registered one-shot holdout evaluation harness for frozen d0_00z_rev (h5_stack).

Spec: research/HOLDOUT_PREREG.md. $0 BigQuery, $0 live capital. Never edits src/.

Safety lock:
  * default / --dry-run : validates inputs and artifact paths, runs the frozen scoring code on the
    <= 2026-12-18 dev predictions only (reproduction check against the locked dev numbers), inspects any
    holdout input by parquet metadata / existence only, and NEVER reads a holdout row.
  * scoring requires BOTH --unlock-holdout and --confirm-gate1-cleared, plus --holdout-end.
    It is one-shot: it refuses if the scored output already exists unless --allow-rerun-disclosed.

Usage:
  OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python research/eval_holdout_d0_rev.py --dry-run [--l2-curves PATH]
  ... research/eval_holdout_d0_rev.py --unlock-holdout --confirm-gate1-cleared --holdout-end YYYY-MM-DD \
        --holdout-preds PATH --l2-curves PATH
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))

DEV_END = dt.date(2026, 12, 18)
HOLDOUT_START = dt.date(2026, 12, 19)
TRAIN_CUTOFF = dt.date(2026, 12, 16)  # block-22 start 2026-12-19 minus 3-day embargo
MIN_HOLDOUT_DAYS = 7
PCOL = "d0_rev_h5_stack"
BANKROLL = 5000.0

DEV_PREDS = REPO / "data/train_wn3_d0_00z_preds.parquet"
DEV_TRAIN_JSON = REPO / "data/train_wn3_d0_00z.json"
DEV_LEVERS_JSON = REPO / "data/eval_oct_dec_edge_levers.json"
DEV_L2 = REPO / "data/sim_l2_book_walk.json"
PREREG = REPO / "research/HOLDOUT_PREREG.md"
TAPE_ROOT = REPO / "data/ws_l2_tape"
WN3_00Z = REPO / "data/wn3_24stn_d0_00z.parquet"
WN3_D1 = REPO / "data/wn3_24stn_d1.parquet"
FRAME_STORES = [
    Path("/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146/data/placetime/dev5/frame.parquet"),
    Path("/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146/data/placetime/p13/frame.parquet"),
    Path("/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146/data/placetime/phllax/frame.parquet"),
    Path("/Users/tofuinparis/.t3/worktrees/sports/spatial-oos-17-cities-8a784f356ea3f0ee/data/spatial_oos17/frame_oos17.parquet"),
]
DRY_OUT = REPO / "data/eval_holdout_d0_rev_dryrun.json"
SCORED_OUT = REPO / "data/eval_holdout_d0_rev.json"

HOURS = {"06h_10h": (6, 10), "06h": (6,)}
TIERS = {"ge8c": 0.08, "ge10c": 0.10}
MULTS = (1.0, 1.5)
BUFFER = 0.03
REQUIRED_COLS = ["snapshot_id", "climate_date", "station_id", "group", "event_ticker", "market_ticker", "as_of_ts",
                 "local_hour", "p_market", "y", "yes_bid", "yes_ask", "two_sided", PCOL]


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parquet_date_range(path: Path, col: str = "climate_date"):
    """Min/max of a date column from parquet row-group statistics only (reads no row data)."""
    if not path.exists():
        return None
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    if col not in names:
        return {"rows": pf.metadata.num_rows, "note": f"no {col} column"}
    idx = names.index(col)
    mn = mx = None
    for rg in range(pf.metadata.num_row_groups):
        st = pf.metadata.row_group(rg).column(idx).statistics
        if st is not None and st.has_min_max:
            mn = st.min if mn is None else min(mn, st.min)
            mx = st.max if mx is None else max(mx, st.max)
    return {"rows": pf.metadata.num_rows, "min": str(mn)[:10] if mn is not None else None,
            "max": str(mx)[:10] if mx is not None else None}


def tape_inventory() -> dict:
    out = {}
    if not TAPE_ROOT.exists():
        return out
    today = dt.datetime.now().astimezone().date()
    for d in sorted(p for p in TAPE_ROOT.iterdir() if p.is_dir()):
        files = {f.name: f.stat().st_size for f in sorted(d.iterdir()) if f.is_file()}
        closed = (d / "raw_events.jsonl.gz").exists() and not (d / "raw_events.jsonl").exists()
        out[d.name] = {"files": files, "closed_compressed": closed}
    return out


# ---------------------------------------------------------------- scoring core (shared by dry-run and scored run)
def r(x, n=3):
    try:
        return None if x is None or not np.isfinite(float(x)) else round(float(x), n)
    except Exception:
        return None


class Curves:
    def __init__(self, l2: dict):
        self.bw = l2["book_walk"]
        self.knots = np.array([1, 5, 15, 30, 50, 100, 200], dtype="float64")
        self.grid = np.arange(0, 201, dtype="float64")
        self.levels: dict[str, int] = {}

    def get(self, stn, hr):
        cands = [(f"city_{stn}_{hr:02d}h", "city_hour"), (f"city_{stn}", "city")]
        if stn == "KSAN":
            cands = []
        cands += [(f"{hr:02d}h", "hour_overall"), ("overall_06_10", "overall")]
        for key, lvl in cands:
            v = self.bw.get(key)
            if v and v.get("n_book_sides", 0) > 0 and "sizes" in v:
                sz = v["sizes"]
                fill_k = [1.0] + [float(sz[str(int(k))]["mean_fill_frac"]) for k in self.knots[1:]]
                slip_k = [0.0] + [float(sz[str(int(k))]["slip_c_vwap_weighted_all"]) / 100.0 for k in self.knots[1:]]
                fill = np.interp(self.grid, self.knots, fill_k)
                slip = np.interp(self.grid, self.knots, slip_k)
                fill[0], slip[0] = 1.0, 0.0
                self.levels[lvl] = self.levels.get(lvl, 0) + 1
                return fill, slip
        raise KeyError(stn)


def trade_arrays(curves: Curves, row, mult, fee_fn):
    fill, slip = curves.get(str(row.station_id), int(row.local_hour))
    filled = np.minimum(curves.grid * fill, curves.grid)
    vwap = np.minimum(float(row.price) + slip * mult, 0.99)
    cost_cum = filled * vwap
    dcost = np.diff(cost_cum, prepend=0.0)
    dfill = np.diff(filled, prepend=0.0)
    marg = np.where(dfill > 1e-9, dcost / np.maximum(dfill, 1e-9), vwap)
    marg = np.maximum.accumulate(marg)
    return filled, vwap, marg


def simulate(curves, E, trades_, policy, mult, w_dates, bank0=BANKROLL):
    """Fixed-capital ($5k) edge-tiered L2 sweep; identical logic to eval_oct_dec_edge_levers.simulate."""
    fee_fn = E.kalshi_taker_fee
    bank = bank0
    daily_pnl, daily_deploy = [], []
    peak, maxdd, maxdd_pct = bank0, 0.0, 0.0
    n_orders = 0
    slip_w = ct_tot = 0.0
    city_pnl: dict[str, float] = {}
    by_date = {d: g for d, g in trades_.groupby("climate_date")}
    for d in w_dates:
        b0 = bank0
        dep_day, dep_city, pnl_day = 0.0, {}, 0.0
        g = by_date.get(d)
        if g is not None and b0 > 1.0:
            g = g.sort_values(["as_of_ts", "model_ev"], ascending=[True, False], kind="mergesort")
            for row in g.itertuples(index=False):
                filled, vwap, marg = trade_arrays(curves, row, mult, fee_fn)
                pw = float(row.p) if bool(row.buy_yes) else 1.0 - float(row.p)
                nmax = 0
                for N in range(1, 201):
                    mp = marg[N]
                    if mp + float(fee_fn(np.array([mp]))[0]) <= pw - policy["buffer"]:
                        nmax = N
                    else:
                        break
                if policy.get("edge_min") is not None and float(row.abs_edge) < policy["edge_min"]:
                    nmax = 0
                if nmax <= 0:
                    continue
                c1 = float(row.price) + float(row.fee)
                k_stake = 0.25 * max(0.0, (pw - c1) / max(1e-9, 1.0 - c1)) * b0
                budget = min(k_stake, 0.05 * b0 - dep_city.get(row.station_id, 0.0), 0.25 * b0 - dep_day)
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
                fee = float(fee_fn(np.array([px]))[0])
                stake = f_ct * (px + fee)
                win = float(row.pnl) + float(row.price) + float(row.fee)
                pnl = f_ct * (win - px - fee)
                pnl_day += pnl
                dep_day += stake
                dep_city[row.station_id] = dep_city.get(row.station_id, 0.0) + stake
                city_pnl[row.station_id] = city_pnl.get(row.station_id, 0.0) + pnl
                n_orders += 1
                slip_w += f_ct * (px - float(row.price))
                ct_tot += f_ct
        bank += pnl_day
        daily_pnl.append(pnl_day)
        daily_deploy.append(dep_day)
        peak = max(peak, bank)
        dd = peak - bank
        if dd > maxdd:
            maxdd, maxdd_pct = dd, 100 * dd / peak
    nd = len(w_dates)
    dp = np.array(daily_pnl)
    ci = E.boot_mean(dp, np.asarray(w_dates), block_len=3, n_boot=2000)["ci95"] if nd > 1 else [None, None]
    return {"profit_usd": r(bank - bank0, 2), "profit_usd_per_day": r((bank - bank0) / nd, 3),
            "profit_usd_per_day_ci95_blk3": [r(v) for v in ci],
            "max_drawdown_pct": r(maxdd_pct, 2), "losing_days": int((dp < 0).sum()),
            "worst_day_usd": r(dp.min(), 2) if nd else None,
            "avg_daily_capital_deployed_usd": r(np.mean(daily_deploy), 2) if nd else None,
            "n_orders": n_orders, "avg_walk_slip_c": r(100 * slip_w / ct_tot, 3) if ct_tot > 0 else None,
            "n_days": nd, "city_pnl_usd": {k: r(v, 2) for k, v in sorted(city_pnl.items())}}


def ll_bin(p, y):
    p = np.clip(np.asarray(p, dtype="float64"), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype="float64")
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def score_window(M: pd.DataFrame, l2: dict, a: dt.date, b: dt.date) -> dict:
    import step2b_full_year_econ as E
    curves = Curves(l2)
    w_dates = np.sort(M.loc[(M.climate_date >= a) & (M.climate_date <= b), "climate_date"].unique())
    T = E.build_book_trades(M, PCOL)
    out: dict = {"window": [str(a), str(b)], "n_dates": int(len(w_dates)), "policies": {}}
    for hn, hs in HOURS.items():
        for tn, thr in TIERS.items():
            Th = T[T.local_hour.isin(hs)]
            q = Th[(Th.model_ev > 0) & (Th.abs_edge >= thr - 1e-12)]
            c0 = E.dedupe_first_contract(q)
            cw = c0[(c0.climate_date >= a) & (c0.climate_date <= b)].copy()
            pol = {"type": "tiered", "buffer": BUFFER, "edge_min": thr}
            cell: dict = {"n_signals_1lot": int(len(cw))}
            if len(cw):
                pnl_c = cw.pnl.to_numpy(float) * 100
                cell["per_contract_ev_c_1lot"] = r(pnl_c.mean())
                cell["per_contract_ev_ci95_blk3"] = [r(v) for v in E.boot_mean(pnl_c, cw.climate_date.to_numpy(),
                                                                              block_len=3, n_boot=2000)["ci95"]]
                bycity = cw.groupby("station_id")["pnl"].sum()
                cell["city_breadth_1lot"] = {"positive": int((bycity > 0).sum()), "traded": int(len(bycity)),
                                             "share_positive": r((bycity > 0).mean(), 3)}
            for m in MULTS:
                cell[f"l2_B5000_slip_x{m}"] = simulate(curves, E, cw, pol, m, w_dates)
            out["policies"][f"{hn}|{tn}"] = cell
    # log-loss vs market, 20-80c, 06h+10h
    L = M[(M.climate_date >= a) & (M.climate_date <= b) & M.local_hour.isin((6, 10))
          & (M.p_market >= 0.20) & (M.p_market <= 0.80) & M[PCOL].notna() & M.y.notna()]
    if len(L):
        d = ll_bin(L[PCOL], L.y) - ll_bin(L.p_market, L.y)
        ci = E.boot_mean(d, L.climate_date.to_numpy(), block_len=3, n_boot=2000)["ci95"]
        out["logloss_20_80_06h10h"] = {"n_rows": int(len(L)), "model_ll": r(ll_bin(L[PCOL], L.y).mean(), 5),
                                      "market_ll": r(ll_bin(L.p_market, L.y).mean(), 5),
                                      "dll_model_minus_market": r(d.mean(), 5), "dll_ci95_blk3": [r(v, 5) for v in ci]}
    out["curve_lookup_levels"] = dict(curves.levels)
    return out


def verdict(sc: dict) -> dict:
    cell = sc["policies"]["06h_10h|ge8c"]
    c10 = sc["policies"]["06h_10h|ge10c"]
    s1 = cell["l2_B5000_slip_x1.0"]
    s15 = cell["l2_B5000_slip_x1.5"]
    pd1, pd15 = s1["profit_usd_per_day"], s15["profit_usd_per_day"]
    ci_lo = s1["profit_usd_per_day_ci95_blk3"][0]
    ev8 = cell.get("per_contract_ev_c_1lot")
    ev10 = c10.get("per_contract_ev_c_1lot")
    br = cell.get("city_breadth_1lot", {}).get("share_positive")
    cp = s1.get("city_pnl_usd", {})
    tot = s1.get("profit_usd") or 0.0
    conc = (max(cp.values()) / tot) if (cp and tot > 0) else None
    ll = sc.get("logloss_20_80_06h10h", {})
    dll, dll_lo = ll.get("dll_model_minus_market"), (ll.get("dll_ci95_blk3") or [None])[0]
    checks = {
        "usd_per_day_1.0x_gt_0": pd1 is not None and pd1 > 0,
        "usd_per_day_1.5x_gt_0": pd15 is not None and pd15 > 0,
        "ci_lower_1.0x_gt_-10": ci_lo is not None and ci_lo > -10,
        "ev_ge8c_gt_0": ev8 is not None and ev8 > 0,
        "city_breadth_ge_50pct": br is not None and br >= 0.5,
        "single_city_concentration_le_50pct": conc is not None and conc <= 0.5,
        "dll_vs_market_le_0.005": dll is not None and dll <= 0.005,
        "min_7_settled_days": sc["n_dates"] >= MIN_HOLDOUT_DAYS,
    }
    nogo = ((pd1 is not None and pd1 <= 0)
            or ((ev8 is None or ev8 <= 0) and (ev10 is None or ev10 <= 0))
            or (dll is not None and dll > 0.010 and dll_lo is not None and dll_lo > 0))
    if sc["n_dates"] < MIN_HOLDOUT_DAYS:
        v = "INCONCLUSIVE"
    elif nogo:
        v = "NO-GO"
    elif all(checks.values()):
        v = "GO"
    else:
        v = "CONDITIONAL"
    return {"verdict": v, "checks": checks,
            "values": {"usd_per_day_1.0x": pd1, "usd_per_day_1.5x": pd15, "ci_lower_1.0x": ci_lo,
                       "ev_ge8c_c": ev8, "ev_ge10c_c": ev10, "city_breadth": br,
                       "single_city_concentration": r(conc, 3), "dll_vs_market": dll}}


# ---------------------------------------------------------------- modes
def dry_run(args) -> int:
    t0 = time.time()
    rep: dict = {"mode": "dry-run", "created_local": dt.datetime.now().isoformat(timespec="seconds"),
                 "holdout_rows_read": 0, "bigquery_usd": 0, "live_capital_usd": 0}
    inputs = {"dev_preds": DEV_PREDS, "dev_train_json": DEV_TRAIN_JSON, "dev_levers_json": DEV_LEVERS_JSON,
              "dev_l2_dec21": DEV_L2, "prereg": PREREG, "wn3_d0_00z": WN3_00Z, "wn3_d1_17z": WN3_D1}
    rep["inputs"] = {k: {"path": str(p), "exists": p.exists(), "bytes": p.stat().st_size if p.exists() else None}
                     for k, p in inputs.items()}
    missing = [k for k, p in inputs.items() if not p.exists()]
    rep["feature_frame_stores_metadata_only"] = {str(p): parquet_date_range(p) for p in FRAME_STORES}
    rep["wn3_metadata_only"] = {str(p): parquet_date_range(p) for p in (WN3_00Z, WN3_D1)}
    rep["dev_preds_metadata_only"] = parquet_date_range(DEV_PREDS)
    rep["tape_inventory"] = tape_inventory()
    l2_path = Path(args.l2_curves) if args.l2_curves else DEV_L2
    rep["l2_curves_used"] = str(l2_path)

    # Dev predictions: read ONLY rows with climate_date <= DEV_END (predicate pushdown), then assert.
    M = pd.read_parquet(DEV_PREDS, filters=[("climate_date", "<=", pd.Timestamp(DEV_END))])
    M["climate_date"] = pd.to_datetime(M["climate_date"]).dt.date
    assert M["climate_date"].max() <= DEV_END, "holdout guard tripped"
    miss_cols = [c for c in REQUIRED_COLS if c not in M.columns]
    rep["dev_preds_rows_le_dev_end"] = int(len(M))
    rep["dev_preds_max_climate_date"] = str(M["climate_date"].max())
    rep["required_columns_missing"] = miss_cols
    if miss_cols or missing:
        rep["status"] = "FAIL: missing inputs/columns"
        DRY_OUT.write_text(json.dumps(rep, indent=1, default=str))
        print(json.dumps(rep, indent=1, default=str))
        return 2

    l2 = json.loads(l2_path.read_text())
    repro = {}
    windows = {"oct_dec": (dt.date(2026, 10, 1), DEV_END), "full_year": (dt.date(2026, 3, 6), DEV_END),
               "dec1_18": (dt.date(2026, 12, 1), DEV_END)}
    for w, (a, b) in windows.items():
        repro[w] = score_window(M, l2, a, b)
    rep["dev_reproduction"] = repro

    checks = {}
    if l2_path == DEV_L2 and DEV_LEVERS_JSON.exists():
        ref = json.loads(DEV_LEVERS_JSON.read_text())["sec2_06h_vs_10h"]["l2_capacity_B5000_fixed_tiered_buf3c_ge8c"]["h5_stack"]
        for w in ("oct_dec", "full_year"):
            for hn in ("06h_10h", "06h"):
                for m in MULTS:
                    got = repro[w]["policies"][f"{hn}|ge8c"][f"l2_B5000_slip_x{m}"]["profit_usd_per_day"]
                    exp = ref[w][hn][f"slip_x{m}"]["profit_usd_per_day"]
                    checks[f"{w}|{hn}|ge8c|slip_x{m}"] = {"got": got, "ref": exp, "match": abs(got - exp) < 0.01}
    rep["reproduction_checks_vs_eval_oct_dec_edge_levers"] = checks
    rep["reproduction_all_match"] = bool(checks) and all(c["match"] for c in checks.values())
    rep["dev_verdict_if_rules_applied_to_dev_windows"] = {w: verdict(repro[w]) for w in repro}

    # Holdout readiness: metadata / existence only.
    hp = Path(args.holdout_preds) if args.holdout_preds else REPO / "data/holdout_d0_rev_preds.parquet"
    rep["holdout_readiness"] = {
        "holdout_preds_path": str(hp), "holdout_preds_exists": hp.exists(),
        "holdout_preds_metadata_only": parquet_date_range(hp) if hp.exists() else None,
        "multiday_l2_curves_provided": bool(args.l2_curves),
        "closed_tape_days": [d for d, v in rep["tape_inventory"].items() if v["closed_compressed"]],
        "lock": "scoring requires --unlock-holdout AND --confirm-gate1-cleared AND --holdout-end AND --holdout-preds",
    }
    rep["prereg_sha256"] = sha256(PREREG)
    rep["status"] = "OK" if rep["reproduction_all_match"] or l2_path != DEV_L2 else "REPRODUCTION MISMATCH"
    rep["wall_s"] = round(time.time() - t0, 1)
    out = Path(args.out) if args.out else DRY_OUT
    out.write_text(json.dumps(rep, indent=1, default=str))
    summary = {"status": rep["status"], "reproduction_checks": checks,
               "holdout_readiness": rep["holdout_readiness"], "wall_s": rep["wall_s"], "wrote": str(out)}
    print(json.dumps(summary, indent=1, default=str))
    return 0 if rep["status"] == "OK" else 1


def scored_run(args) -> int:
    if SCORED_OUT.exists() and not args.allow_rerun_disclosed:
        print(f"REFUSED: {SCORED_OUT} already exists; the holdout is one-shot. Use --allow-rerun-disclosed only "
              "if a rerun will be disclosed as a protocol deviation.")
        return 3
    if not args.holdout_end or not args.holdout_preds or not args.l2_curves:
        print("REFUSED: scored run needs --holdout-end, --holdout-preds and --l2-curves (multi-day WS L2 curves).")
        return 3
    end = dt.date.fromisoformat(args.holdout_end)
    if end < HOLDOUT_START:
        print("REFUSED: --holdout-end is before the holdout start.")
        return 3
    hp = Path(args.holdout_preds)
    if not hp.exists():
        print(f"REFUSED: holdout predictions not found: {hp}")
        return 3
    H = pd.read_parquet(hp)
    H["climate_date"] = pd.to_datetime(H["climate_date"]).dt.date
    miss = [c for c in REQUIRED_COLS if c not in H.columns]
    if miss:
        print(f"REFUSED: holdout predictions missing columns {miss}")
        return 3
    H = H[(H.climate_date >= HOLDOUT_START) & (H.climate_date <= end)].copy()
    l2 = json.loads(Path(args.l2_curves).read_text())
    sc = score_window(H, l2, HOLDOUT_START, end)
    res = {"mode": "scored-holdout", "created_local": dt.datetime.now().isoformat(timespec="seconds"),
           "prereg_sha256": sha256(PREREG), "holdout_preds": str(hp), "holdout_preds_sha256": sha256(hp),
           "l2_curves": args.l2_curves, "train_cutoff": str(TRAIN_CUTOFF), "scores": sc, "decision": verdict(sc),
           "rerun_disclosed": bool(args.allow_rerun_disclosed)}
    SCORED_OUT.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res["decision"], indent=1, default=str))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-registered holdout harness for d0_00z_rev (h5_stack)")
    ap.add_argument("--dry-run", action="store_true", help="validate inputs; score dev <= 2026-12-18 only")
    ap.add_argument("--unlock-holdout", action="store_true")
    ap.add_argument("--confirm-gate1-cleared", action="store_true")
    ap.add_argument("--holdout-end", default=None)
    ap.add_argument("--holdout-preds", default=None, help="frozen-model holdout predictions parquet")
    ap.add_argument("--l2-curves", default=None, help="multi-day sim_l2_book_walk-format JSON")
    ap.add_argument("--allow-rerun-disclosed", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    unlocked = args.unlock_holdout and args.confirm_gate1_cleared
    if args.dry_run or not (args.unlock_holdout or args.confirm_gate1_cleared):
        if not args.dry_run:
            print("No unlock flags: running --dry-run (no holdout rows read).")
        return dry_run(args)
    if not unlocked:
        print("REFUSED: scoring the holdout requires BOTH --unlock-holdout and --confirm-gate1-cleared.")
        return 3
    return scored_run(args)


if __name__ == "__main__":
    sys.exit(main())
