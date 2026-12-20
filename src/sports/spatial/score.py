"""Score the one-shot spatial out-of-sample test exactly once and append the ledger entry.

    python -m sports.spatial.score --out reports/spatial-oos-phl-lax.json

Primary (``configs/spatial_oos_phl_lax_frozen.json``): ``s4_agn`` hybrid-stack probabilities executed by Component A
(unit size, M3 pull set, 17:00 excluded, $3.00 / 3-contract / $12.00 caps), KXHIGHPHIL + KXHIGHLAX pooled, every bar
on the circular moving-block bootstrap over the ordered OOS climate dates (block 7, B = 2,000, seed 20261220; one
index matrix for every row, slice and paired statistic). B1 event delta log-loss vs the market (CI upper < 0),
B2 net P&L (CI lower > 0), B3 PSR(0) >= 0.95, B4 net P&L per filled contract >= +1.0c, B5 worst-case event loss
<= $3.00, B6 G1 leakage proof (``logs/g1.json`` of ``python -m sports.spatial.run g1``).

Everything else is a secondary diagnostic and selects nothing: the market microprice and the city-agnostic M3
(``d1_m3_agn``) baselines, the s4 flat taker and simple maker, d1 maker / d1 + A, per city, per anchor, middle-zone
gross edge, adverse selection, fills, worst event, LAMP / IFS missingness.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sports.analysis import dev_stats as S
from sports.backtest import dsr
from sports.candidate.frames import PROB_COLS, _same, sha256
from sports.candidate.run import event_table
from sports.v11 import score as v11score
from sports.v12 import guard as g12
from sports.v2 import backtest as bt
from sports.v2.config import V2Config

from . import config as C
from . import unlock
from .run import assert_unscored, ledger_record

PRIMARY = "s4_A"
ROWS = (  # name, probability step, v2 components, role
    ("s4_A", C.S4_NAME, "A", "PRIMARY (pre-registered): s4 + Component A"),
    ("s4_maker", C.S4_NAME, "", "secondary: s4 simple maker (M3 join-the-touch rule)"),
    ("d1_maker", C.D1_NAME, "", "secondary: city-agnostic M3 (d1_m3_agn) simple maker"),
    ("d1_A", C.D1_NAME, "A", "secondary: city-agnostic M3 (d1_m3_agn) + Component A"),
)
PAIRS = (("s4_A", "s4_maker"), ("s4_A", "d1_maker"), ("s4_A", "d1_A"), ("s4_maker", "d1_maker"))
CITIES = C.CITY_NAMES
ANCHORS = (6, 10, 14)
CAP = 3.00
TRIALS_BEFORE = 1369


class CircDateBoot(S.DateBoot):
    """``dev_stats.DateBoot`` interface over the v2 circular moving-block index matrix (same draws as ``bb``)."""

    def __init__(self, bb: bt.BlockBoot):
        self.u = np.array([str(d) for d in bb.u])
        self.pos = {d: i for i, d in enumerate(self.u)}
        self.W = np.stack([np.bincount(r, minlength=bb.D) for r in bb.IDX]).astype("float64")
        self.B = bb.B


# ---------------------------------------------------------------- frames
def load_frames() -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict]:
    raw, sha = {}, {}
    for name in (C.S4_NAME, C.D1_NAME):
        p = C.OOS_STEPS / f"{name}.parquet"
        sha[p.name] = sha256(p)
        f = pd.read_parquet(g12.assert_path(p))
        f["climate_date"] = pd.to_datetime(f["climate_date"]).dt.date
        f["as_of_ts"] = pd.to_datetime(f["as_of_ts"])
        g12.assert_frame(f, name=f"OOS {name}")
        raw[name] = f.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)
    a, b = raw[C.S4_NAME], raw[C.D1_NAME]
    common = sorted(set(a["snapshot_id"]) & set(b["snapshot_id"]))
    info = {"rows": {k: int(len(v)) for k, v in raw.items()}, "common_rows": len(common), "sha256": sha}
    frames = {k: v[v["snapshot_id"].isin(common)].reset_index(drop=True) for k, v in raw.items()}
    base = frames[C.S4_NAME]
    for k, f in frames.items():
        for c in base.columns:
            if c in PROB_COLS or c in ("p_market",) or c.startswith("p_") or c in ("has_lamph", "has_ifs"):
                continue
            if not _same(base[c], f[c]):
                raise ValueError(f"{k}: market column {c} differs between steps")
    c1 = pd.read_parquet(g12.assert_path(C.OOS_CANDLES))
    g12.g11.assert_frame_ts(c1, "available_at_ts", "OOS 1-min candles")
    c1 = c1[c1["market_ticker"].isin(set(base["market_ticker"]))].copy()
    c1["end_period_ts"] = pd.to_datetime(c1["end_period_ts"])
    info["candles"] = int(len(c1))
    info["sha256"][C.OOS_CANDLES.name] = sha256(C.OOS_CANDLES)
    return frames, c1, info


def series_of(ev) -> np.ndarray:
    return np.array([str(t).split("-", 1)[0] for t in ev])


# ---------------------------------------------------------------- Bar 1
def ll_ci(d: np.ndarray, dates, bb: bt.BlockBoot) -> dict:
    """Mean of per-event values with the circular block bootstrap (ratio of per-date sums)."""
    if len(d) == 0:
        return {"est": None, "lo": None, "hi": None, "n": 0}
    num = bb.per_date(d, dates)
    cnt = bb.per_date(np.ones(len(d)), dates)
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = num[bb.IDX].sum(axis=1) / cnt[bb.IDX].sum(axis=1)
    out = bt._ci(float(num.sum() / cnt.sum()), reps)
    out["n"] = int(len(d))
    out["p_ge_0"] = float(np.mean(reps[np.isfinite(reps)] >= 0))
    return out


def bar1_block(ev: pd.DataFrame, bb: bt.BlockBoot, mask=None) -> dict:
    e = ev if mask is None else ev[mask]
    return ll_ci((e["ll"] - e["ll_mkt"]).to_numpy(), e["climate_date"].to_numpy(), bb)


def middle_ll(f: pd.DataFrame, pcol: str, bb: bt.BlockBoot, mask=None) -> dict:
    g = f if mask is None else f[mask]
    y = g["y"].to_numpy(dtype="float64")
    pm = g["p_market"].to_numpy(dtype="float64")
    db = S.bin_ll(g[pcol].to_numpy(dtype="float64"), y) - S.bin_ll(pm, y)
    m = S.zone(pm) == v11score.MIDDLE
    return ll_ci(db[m], g["climate_date"].to_numpy()[m], bb)


# ---------------------------------------------------------------- Bar 2
def arrays_for(o: pd.DataFrame, bb: bt.BlockBoot, mask=None) -> dict:
    oo = o if mask is None else o[mask]
    return bt.strategy_arrays(oo, bb, bt.event_worst_case(oo) if len(oo) else pd.Series(dtype=float))


def taker_block(f: pd.DataFrame, pcol: str, cb: CircDateBoot, hours) -> dict:
    r, tr = v11score.taker(f, pcol, cb, hours)
    out = {}
    for zn in ("all", "middle"):
        s = {k: v for k, v in r[zn].items() if k != "_daily"}
        out[zn] = s
    out["per_city"] = {}
    for c in CITIES:
        sub = f[series_of(f["event_ticker"]) == c].reset_index(drop=True)
        rc, _ = v11score.taker(sub, pcol, cb, hours)
        out["per_city"][c] = {zn: {k: v for k, v in rc[zn].items() if k != "_daily"} for zn in ("all", "middle")}
    return out


# ---------------------------------------------------------------- bars
def verdict(prim: dict, b1: dict, g1: dict) -> dict:
    wc = prim.get("worst_event_loss") or {"est": 0.0, "lo": None, "hi": None}
    crit = [
        {"id": "B1_log_loss", "rule": "event delta log-loss (s4 hybrid stack - market) 95% CI upper bound < 0",
         "value": b1, "pass": b1["hi"] is not None and b1["hi"] < 0},
        {"id": "B2_pnl", "rule": "net maker P&L (Component A, unit size, 17:00 excluded) 95% CI lower bound > 0",
         "value": prim["pnl"], "pass": prim["pnl"]["lo"] is not None and prim["pnl"]["lo"] > 0},
        {"id": "B3_psr", "rule": "PSR(0) of the daily P&L >= 0.95", "value": prim["psr0"],
         "pass": prim["psr0"]["est"] is not None and prim["psr0"]["est"] >= 0.95},
        {"id": "B4_edge_per_fill", "rule": "net P&L per filled contract >= +1.0c (point estimate)",
         "value": prim["net_c_per_fill"], "pass": prim["net_c_per_fill"]["est"] >= 1.0 and prim["contracts"] > 0},
        {"id": "B5_worst_event", "rule": "worst-case settlement loss of any event's final held position <= $3.00",
         "value": wc, "pass": (wc["est"] or 0.0) <= CAP + 1e-9},
        {"id": "B6_leakage", "rule": "G1 leakage proof on the OOS store passes, planted leaks caught",
         "value": g1, "pass": bool(g1.get("passed"))},
    ]
    return {"criteria": crit, "all_pass": all(c["pass"] for c in crit)}


def g1_summary() -> dict:
    """B6 from the two G1 runs on the dev + OOS store (``python -m sports.spatial.run g1 [--cutoff-hour 21]``).

    Both main proofs (cutoffs 2026-06-19 23:00Z and 21:00Z: every point-in-time row after the cutoff randomised /
    deleted, features and every model's predictions of every row bit-identical) must pass, and each planted leak
    must be caught on the KPHL / KLAX rows alone at a cutoff where it can reach a KPHL / KLAX decision: the
    1-h-early LAMP reader at 21:00Z (KPHL 17:00 EDT / KLAX 14:00 PDT anchors), the 6-h-early IFS reader at 19:00Z.
    At the v1.2 cutoff 23:00Z the LAMP control is vacuous on KPHL / KLAX rows (their last anchor before it is
    21:00Z, outside the 22:40Z-23:00Z leak window); it is recorded, not counted."""
    runs = {}
    for name in ("g1.json", "g1_h21.json"):
        p = C.OOS_LOGS / name
        runs[name] = json.loads(p.read_text()) if p.exists() else {}
    a, b = runs["g1.json"], runs["g1_h21.json"]
    ctl = b.get("planted_leak_controls", {})
    main_ok = bool(a.get("trials")) and bool(b.get("trials"))  # assert_future_perturbation_invariant raises otherwise
    leaks_ok = all(ctl.get(t, {}).get("caught") for t in ("lamp_hourly", "ifs_point"))
    return {"passed": main_ok and leaks_ok, "main_proofs_passed": main_ok, "planted_leaks_caught_where_effective": leaks_ok,
            "digest": a.get("digest"), "digest_h21": b.get("digest"),
            "controls": {f"{t}@{v.get('cutoff')}": v.get("caught") for r in (a, b)
                         for t, v in r.get("planted_leak_controls", {}).items()},
            "runs": runs}


def run(out_path: Path, B: int = 2000, log=print) -> dict:
    assert_unscored()
    spec = C.frozen()
    t0 = time.time()
    g1 = g1_summary()
    pred = json.loads((C.OOS_LOGS / "predict.json").read_text())
    frames, c1, info = load_frames()
    base = frames[C.S4_NAME]
    dates = sorted(set(base["climate_date"]))
    bb = bt.BlockBoot(dates, B=B, block=7, seed=bt.SEED)
    cb = CircDateBoot(bb)
    cfg = V2Config()
    ex = bt.fill_extremes(base, c1, None, None, cfg.window_min)
    log(f"frames {info} dates {dates[0]}..{dates[-1]} ({len(dates)}), pulled {ex.attrs['pulled_candles']} of "
        f"{ex.attrs['candles']} candles")
    res: dict = {"spec_sha256": unlock.config_sha256(), "rows": {}, "per_city": {}, "per_anchor": {}, "zones": {},
                 "paired": {}, "paired_per_city": {}}
    orders, arrays = {}, {}
    for name, step, comps, role in ROWS:
        o = bt.simulate(frames[step], ex, ex, comps, cfg, {})
        o["city"] = series_of(o["event_ticker"])
        orders[name] = o
        arrays[name] = arrays_for(o, bb)
        m = bt.metrics(arrays[name], bb)
        m.update({"step": step, "components": comps or "none", "role": role})
        res["rows"][name] = m
        res["zones"][name] = bt.zone_breakdown(o)
        res["per_city"][name] = {c: bt.metrics(arrays_for(o, bb, o["city"] == c), bb) for c in CITIES}
        res["per_anchor"][name] = {f"{h:02d}:00": bt.metrics(arrays_for(o, bb, o["local_hour"] == h), bb)
                                   for h in ANCHORS}
        log(f"{name:9s} pnl {m['pnl']['est']:+8.2f} [{m['pnl']['lo']:+.2f}, {m['pnl']['hi']:+.2f}] fills {m['fills']}/"
            f"{m['orders']} net {m['net_c_per_fill']['est']:+.2f}c AS {m['adverse_c_per_fill']['est']:+.2f}c "
            f"SR {m['sharpe_daily']['est']:+.3f} PSR {m['psr0']['est']:.3f} wc {m.get('worst_event_loss', {}).get('est')}")
    for a, b in PAIRS:
        res["paired"][f"{a} - {b}"] = bt.paired(arrays[a], arrays[b], bb)
        res["paired_per_city"][f"{a} - {b}"] = {
            c: bt.paired(arrays_for(orders[a], bb, orders[a]["city"] == c),
                         arrays_for(orders[b], bb, orders[b]["city"] == c), bb) for c in CITIES}

    # Bar 1 and probability diagnostics
    ev = {s: event_table(frames[s]) for s in (C.S4_NAME, C.D1_NAME)}
    assert ev[C.S4_NAME].index.equals(ev[C.D1_NAME].index)
    e4, e1 = ev[C.S4_NAME], ev[C.D1_NAME]
    b1 = bar1_block(e4, bb)
    p1: dict = {"event_dll_vs_market": {}, "middle_dll_vs_market": {}, "per_city": {}, "per_anchor": {}}
    for s, e in ev.items():
        p1["event_dll_vs_market"][s] = bar1_block(e, bb)
        p1["middle_dll_vs_market"][s] = middle_ll(frames[s], "p_hybrid_stack", bb)
        p1["per_city"][s] = {c: bar1_block(e, bb, (e["city"] == c).to_numpy()) for c in CITIES}
        p1["per_anchor"][s] = {f"{h:02d}:00": bar1_block(e, bb, (e["local_hour"] == h).to_numpy())
                               for h in (6, 10, 14, 17)}
        p1[f"model_ll|{s}"] = float(e["ll"].mean())
    p1["market_ll"] = float(e4["ll_mkt"].mean())
    d41 = (e4["ll"] - e1["ll"]).to_numpy()
    p1["paired_event_s4_minus_d1"] = ll_ci(d41, e4["climate_date"].to_numpy(), bb)
    p1["paired_event_s4_minus_d1_per_city"] = {
        c: ll_ci(d41[(e4["city"] == c).to_numpy()], e4["climate_date"].to_numpy()[(e4["city"] == c).to_numpy()], bb)
        for c in CITIES}
    p1["per_city_middle"] = {s: {c: middle_ll(frames[s], "p_hybrid_stack", bb,
                                               (series_of(frames[s]["event_ticker"]) == c))
                                 for c in CITIES} for s in ev}
    # calibration (v1.1 Bar-1 routine on the same circular block draws; slope fits use the first 300 draws)
    cal = {}
    for s in ev:
        r = v11score.bar1(frames[s], "p_hybrid_stack", cb, 300)
        cal[s] = {k: r[k] for k in r if k.startswith("slope|") or k.startswith("dev|")}
    rm = v11score.bar1(base, "p_market", cb, 300)
    cal["market"] = {k: rm[k] for k in rm if k.startswith("slope|")}
    p1["calibration"] = cal
    p1["base_model_event_ll"] = {s: {m: float(v11score.event_ll(frames[s], f"p_{m}").mean())
                                     for m in ("emos_plus", "lgbm_residual", "catboost_residual", "mlx_dist_net",
                                               "hurdle_bqn", "hybrid_stack", "market")} for s in ev}
    res["bar1"] = p1

    # flat taker (secondary; fees included, M3 theta 2c), ex-17:00 and all anchors; middle-zone gross edge
    res["taker"] = {s: {"ex17": taker_block(frames[s], "p_hybrid_stack", cb, bt.EX17),
                        "all_anchors": taker_block(frames[s], "p_hybrid_stack", cb, None)} for s in ev}

    # LAMP / IFS missingness
    miss = {}
    for flag in ("has_lamph", "has_ifs"):
        if flag not in base.columns:
            continue
        evf = base.groupby(["event_ticker", "as_of_ts"])[flag].first()
        key = base["event_ticker"].astype(str) + "@" + base["as_of_ts"].astype(str)
        kf = pd.Series(evf.to_numpy(), index=evf.index.get_level_values(0).astype(str) + "@"
                       + evf.index.get_level_values(1).astype(str))
        m0 = (kf.reindex(e4.index) == 0).to_numpy()
        dts = sorted({str(d) for d in e4["climate_date"].to_numpy()[m0]})
        row = {"event_snapshots_missing": int(m0.sum()), "dates": dts,
               "per_city": {c: int((m0 & (e4["city"] == c).to_numpy()).sum()) for c in CITIES},
               "event_dll_s4_missing": bar1_block(e4, bb, m0), "event_dll_s4_present": bar1_block(e4, bb, ~m0),
               "event_dll_d1_missing": bar1_block(e1, bb, m0), "event_dll_d1_present": bar1_block(e1, bb, ~m0)}
        o = orders[PRIMARY]
        sid_missing = set(base.loc[(key.map(kf) == 0).to_numpy(), "snapshot_id"])
        om = o["snapshot_id"].isin(sid_missing)
        fl = o[o["filled"] & ~o["gated"]]
        row["s4_A_pnl_missing"] = float((fl.loc[om[fl.index], "net1"] * fl.loc[om[fl.index], "contracts"]).sum())
        row["s4_A_fills_missing"] = int(om[fl.index].sum())
        row["s4_A_pnl_present"] = float((fl.loc[~om[fl.index], "net1"] * fl.loc[~om[fl.index], "contracts"]).sum())
        miss[flag] = row
    res["missingness"] = miss

    # verdicts
    prim = res["rows"][PRIMARY]
    res["verdict"] = verdict(prim, b1, g1)
    res["verdict_per_city"] = {}
    for c in CITIES:
        pc = res["per_city"][PRIMARY][c]
        res["verdict_per_city"][c] = verdict(pc, p1["per_city"][C.S4_NAME][c], g1)
    n_trials = TRIALS_BEFORE + 1
    T = bb.D
    res["dsr_diagnostic"] = {k: {"cross_trial": dsr.deflated_sharpe(arrays[k]["pnl"], n_trials, bt.M3_VAR_SR),
                                 "null": dsr.deflated_sharpe(arrays[k]["pnl"], n_trials, 1.0 / (T - 1))}
                             for k in arrays}
    res["trials"] = {"before": TRIALS_BEFORE, "oos_rows": 1, "after": n_trials,
                     "note": "the OOS run is one confirmatory test of one pre-registered row (s4_A); the secondary "
                             "rows are diagnostics on the same data and select nothing"}
    res["inputs"] = info
    res["predictions"] = {k: {kk: v.get(kk) for kk in ("model_config_sha256", "coverage", "dev_reproduction",
                                                      "train_stations", "stack_train_stations", "aci_cross_check",
                                                      "oos_rows_predicted")} for k, v in pred.items() if not k.startswith("_")}
    res["g1"] = g1
    res["meta"] = {"git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                              cwd=C.REPO).stdout.strip(),
                   "frozen_spec": str(C.CONFIG_PATH.relative_to(C.REPO)), "bootstrap": spec["pass_bar"]["bootstrap"],
                   "amm_config": dataclasses.asdict(cfg.amm), "dates": [str(dates[0]), str(dates[-1])],
                   "n_dates": bb.D, "B": B, "block": bb.block, "seed": bt.SEED, "market_snapshots": int(len(base)),
                   "event_snapshots": int(len(e4)), "events_per_city": e4.groupby("city").size().to_dict(),
                   "pulled_candles_m3": ex.attrs["pulled_candles"], "candles": ex.attrs["candles"],
                   "seconds": round(time.time() - t0, 1)}
    out_path.write_text(json.dumps(res, indent=1, default=str) + "\n")
    entry = {"test": "spatial_oos_phl_lax", "status": "scored", "scored_at": C.stamp(),
             "spec_sha256": res["spec_sha256"], "git_head": res["meta"]["git_head"],
             "result_file": str(out_path), "result_sha256": sha256(out_path),
             "all_bars_pass": res["verdict"]["all_pass"],
             "bars": {c["id"]: c["pass"] for c in res["verdict"]["criteria"]}}
    ledger_record(entry)
    log(f"verdict {json.dumps(entry['bars'])} all_pass={entry['all_bars_pass']} -> {out_path} ({time.time() - t0:.0f}s)")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.REPO / "reports" / "spatial-oos-phl-lax.json"))
    a = ap.parse_args()
    with unlock.scope():
        run(Path(a.out))


if __name__ == "__main__":
    main()
