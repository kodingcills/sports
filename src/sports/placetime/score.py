"""Score the place-versus-time diagnostic exactly once and append the ledger entry.

    python -m sports.placetime.score --out research/reports/place_vs_time_diag_results.json

Pre-registration: ``research/specs/place_vs_time_diag_spec.md`` / ``configs/place_vs_time_diag_frozen.json``.

Cells (spec section 3): T7 = Arm T (5 development cities + PHL / LAX, 2026-08-21 .. 12-18; subsets T5 / T2), P13 =
Arm P (13 older unseen series, 2026-01-01 .. 08-20), E5 (development cities 2025-05-16 .. 2026-08-20, rebuilt store;
d1 rows in-sample, model-free metrics only; E5p / E5s date subsets), M5 (the frozen out-of-fold M3 development frame,
M3 + Component A reference), L13 (the 13 series inside the consumed 17-city evaluation), L17 (all 17).

Every per-cell number comes from the ``sports.spatial17.score`` functions unchanged (per-city Component A books,
dummy, flat taker, event log-loss). Toxicity = adverse selection per fill of the model-free mid + Component A dummy.
Contrasts: independent circular block bootstraps for disjoint dates, one paired index matrix for same dates.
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

from sports.spatial17 import score as S17
from sports.v2 import backtest as bt
from sports.v2.config import V2Config

from . import config as C
from .run import assert_unscored, g1_path, ledger_record

SEED, SEED_EARLY = 20261220, 20261221
B_DEFAULT = 2000
ANCHORS = (6, 10, 14)
MAKERS = ("d1_A", "mid_A")
OOS17_13 = ("KXHIGHTLV", "KXHIGHTATL", "KXHIGHTHOU", "KXHIGHTPHX", "KXHIGHTNOLA", "KXHIGHTSEA", "KXHIGHTBOS",
            "KXHIGHTOKC", "KXHIGHTDAL", "KXHIGHTDC", "KXHIGHTSATX", "KXHIGHTMIN", "KXHIGHTSFO")
D1_STATUS = {"T7": "out of sample in time", "T5": "out of sample in time", "T2": "out of sample in time and place",
             "P13": "spatially out of sample, temporally contemporaneous with training labels",
             "E5": "IN-SAMPLE (artifact fitted on these rows): not interpretable", "E5p": "IN-SAMPLE", "E5s": "IN-SAMPLE",
             "M5": "out-of-fold M3 (sibling model with city intercepts), not d1",
             "L13": "out of sample in time and place", "L17": "out of sample in time and place"}


# ---------------------------------------------------------------- inputs
def _prep(f: pd.DataFrame, c1: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = f.copy()
    f["climate_date"] = pd.to_datetime(f["climate_date"]).dt.date
    f["as_of_ts"] = pd.to_datetime(f["as_of_ts"])
    f = f.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)
    f["city"] = S17.series_of(f["event_ticker"])
    f["regime"] = "n/a"
    c1 = c1[c1["market_ticker"].isin(set(f["market_ticker"]))].copy()
    c1["end_period_ts"] = pd.to_datetime(c1["end_period_ts"])
    return f, c1


def load_store(st: C.Store) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    pred = json.loads((st.logs / "predict.json").read_text())
    if C.sha256_file(st.eval) != pred["eval_sha256"]:
        raise RuntimeError(f"{st.name}: evaluation frame changed since predict")
    fr = json.loads((st.logs / "frame.json").read_text())
    if C.sha256_file(st.candles) != fr["candles_sha256"]:
        raise RuntimeError(f"{st.name}: candles changed since frame")
    f, c1 = _prep(pd.read_parquet(st.eval), pd.read_parquet(st.candles))
    if set(f["city"]) - set(st.series) or set(f["station_id"]) - set(st.stations):
        raise RuntimeError(f"{st.name}: evaluation frame holds a foreign series / station")
    if f["climate_date"].min() < st.kalshi[0] or f["climate_date"].max() > st.kalshi[1]:
        raise RuntimeError(f"{st.name}: evaluation frame outside its window")
    return f, c1, {"eval_sha256": pred["eval_sha256"], "candles_sha256": fr["candles_sha256"],
                   "pred_sha256": pred["pred_sha256"], "coverage": pred["coverage"],
                   "two_fits_bit_identical": pred["two_fits_bit_identical"], "artifact": pred["artifact"]}


def load_oos17() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The consumed 17-city evaluation frame / candles, accepted only with the sha256 values it was scored with."""
    res = json.loads(C.OOS17_RESULTS.read_text())["inputs"]
    got = {"eval": C.sha256_file(C.OOS17_EVAL), "candles": C.sha256_file(C.OOS17_CANDLES)}
    if got != {"eval": res["eval_sha256"], "candles": res["candles_sha256"]}:
        raise RuntimeError(f"17-city inputs {got} differ from the scored ones")
    f, c1 = _prep(pd.read_parquet(C.OOS17_EVAL), pd.read_parquet(C.OOS17_CANDLES))
    return f, c1, {"eval_sha256": got["eval"], "candles_sha256": got["candles"]}


def load_m5() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The frozen out-of-fold M3 development eval frame and its candles (sha-checked as every dev score did)."""
    from sports.candidate import frames

    f, c1 = frames.load_base()
    f, c1 = _prep(f, c1)
    return f, c1, {"eval_sha256": C.sha256_file(bt.EVAL_PARQUET), "candles_sha256": C.sha256_file(bt.CANDLES_PARQUET)}


def sub(f: pd.DataFrame, c1: pd.DataFrame, lo=None, hi=None, cities=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = np.ones(len(f), dtype=bool)
    if lo is not None:
        m &= (f["climate_date"] >= lo).to_numpy()
    if hi is not None:
        m &= (f["climate_date"] <= hi).to_numpy()
    if cities is not None:
        m &= f["city"].isin(set(cities)).to_numpy()
    g = f[m].reset_index(drop=True)
    return g, c1[c1["market_ticker"].isin(set(g["market_ticker"]))]


# ---------------------------------------------------------------- per-cell simulation
@dataclasses.dataclass
class Cell:
    name: str
    f: pd.DataFrame
    orders: dict
    taker: pd.DataFrame
    events: pd.DataFrame
    cd: pd.Series  # (city, date) events per climate date, anchors 06 / 10 / 14

    @property
    def dates(self) -> list:
        return sorted(set(self.f["climate_date"]))


def simulate_cell(name: str, f: pd.DataFrame, c1: pd.DataFrame, cfg: V2Config) -> Cell:
    from sports.candidate.run import event_table

    ex = bt.fill_extremes(f, c1, None, None, cfg.window_min)
    fd = S17.dummy_frame(f)
    orders = {}
    for mk, src in (("d1_A", f), ("mid_A", fd)):
        o = pd.concat([bt.simulate(src[src["city"] == c], ex, ex, "A", cfg, {}) for c in sorted(set(src["city"]))],
                      ignore_index=True)
        o["city"] = S17.series_of(o["event_ticker"])
        orders[mk] = o
    bb = bt.BlockBoot(sorted(set(f["climate_date"])), B=10, block=7, seed=SEED)  # trade list only; no CI used
    tk = S17.taker_trades(f, S17.CircDateBoot(bb), bt.EX17)
    ev = event_table(f)
    ex17 = f[f["local_hour"].astype(int).isin(ANCHORS)]
    cd = ex17.drop_duplicates(["city", "climate_date"]).groupby("climate_date").size()
    return Cell(name, f, orders, tk, ev, cd)


# ---------------------------------------------------------------- statistics on an arbitrary date axis
def arrays(cell: Cell, mk: str, bb: bt.BlockBoot, hour: int | None = None) -> dict:
    o = cell.orders[mk]
    if hour is not None:
        o = o[o["local_hour"] == hour]
    a = S17.maker_arrays(o, bb)
    a["cd"] = bb.per_date(cell.cd.to_numpy(dtype="float64"), list(cell.cd.index))
    return a


def as_stat(a: dict, bb: bt.BlockBoot) -> tuple[float, np.ndarray]:
    """Adverse selection per fill (c): realised edge of all posted orders minus realised edge of filled orders."""
    with np.errstate(invalid="ignore", divide="ignore"):
        est = 100 * (a["edge_posted"].sum() / a["posted"].sum() - a["edge_filled"].sum() / a["fills"].sum())
        reps = 100 * (bb.reps_sum(a["edge_posted"]) / bb.reps_sum(a["posted"])
                      - bb.reps_sum(a["edge_filled"]) / bb.reps_sum(a["fills"]))
    return float(est), reps


def pcd_stat(a: dict, bb: bt.BlockBoot) -> tuple[float, np.ndarray]:
    """Net P&L per city-day (c)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(100 * a["pnl"].sum() / a["cd"].sum()), 100 * bb.reps_sum(a["pnl"]) / bb.reps_sum(a["cd"])


STATS = {"as": as_stat, "pcd": pcd_stat}


def _diff(ea, ra, eb, rb) -> dict:
    out = bt._ci(ea - eb, ra - rb)
    r = (ra - rb)[np.isfinite(ra - rb)]
    out["p_le_0"] = float(np.mean(r <= 0)) if len(r) else None
    out["a"], out["b"] = ea, eb
    return out


def contrast(a: Cell, ma: str, b: Cell, mb: str, stat: str, paired: bool, B: int, hour: int | None = None) -> dict:
    """``stat`` of cell a (maker ``ma``) minus cell b (maker ``mb``). Paired: one index matrix over the union of both
    cells' dates (seed 20261220). Independent: a on its own dates (seed 20261220), b on its own (seed 20261221)."""
    fn = STATS[stat]
    if paired:
        bb = bt.BlockBoot(sorted(set(a.dates) | set(b.dates)), B=B, block=7, seed=SEED)
        ea, ra = fn(arrays(a, ma, bb, hour), bb)
        eb, rb = fn(arrays(b, mb, bb, hour), bb)
    else:
        ba = bt.BlockBoot(a.dates, B=B, block=7, seed=SEED)
        bb_ = bt.BlockBoot(b.dates, B=B, block=7, seed=SEED_EARLY)
        ea, ra = fn(arrays(a, ma, ba, hour), ba)
        eb, rb = fn(arrays(b, mb, bb_, hour), bb_)
    out = _diff(ea, ra, eb, rb)
    out.update({"a_cell": a.name, "a_maker": ma, "b_cell": b.name, "b_maker": mb, "stat": stat,
                "pairing": "paired" if paired else "independent", "hour": hour})
    return out


def cell_metrics(cell: Cell, B: int) -> dict:
    bb = bt.BlockBoot(cell.dates, B=B, block=7, seed=SEED)
    out: dict = {"dates": [str(cell.dates[0]), str(cell.dates[-1])], "n_dates": len(cell.dates),
                 "cities": sorted(set(cell.f["city"])), "market_snapshots": int(len(cell.f)),
                 "event_snapshots": int(len(cell.events)), "city_days": int(cell.cd.sum()),
                 "d1_status": D1_STATUS.get(cell.name.split(":")[0], ""), "makers": {}, "per_anchor": {},
                 "per_city": {}}
    for mk in MAKERS:
        a = arrays(cell, mk, bb)
        m = S17.maker_metrics({k: v for k, v in a.items() if k != "cd"}, bb)
        m["wc_event"] = (m.get("worst_event_loss") or {}).get("est")
        e, r = pcd_stat(a, bb)
        m["pnl_per_city_day_c"] = bt._ci(e, r)
        out["makers"][mk] = m
        out["per_anchor"][mk] = {}
        for h in ANCHORS:
            ah = arrays(cell, mk, bb, h)
            mh = S17.maker_metrics({k: v for k, v in ah.items() if k != "cd"}, bb)
            out["per_anchor"][mk][f"{h:02d}:00"] = {k: mh[k] for k in ("pnl", "adverse_c_per_fill", "net_c_per_fill",
                                                                          "fill_rate", "orders", "fills", "stake")}
        out["per_city"][mk] = {}
        for c in sorted(set(cell.f["city"])):
            oc = cell.orders[mk][cell.orders[mk]["city"] == c]
            mc = S17.maker_metrics(S17.maker_arrays(oc, bb), bb)
            out["per_city"][mk][c] = {k: mc[k] for k in ("pnl", "adverse_c_per_fill", "net_c_per_fill", "fill_rate",
                                                         "orders", "fills", "stake", "roi")}
    da, db_ = arrays(cell, "d1_A", bb), arrays(cell, "mid_A", bb)
    out["paired_d1A_minus_midA"] = bt.paired({k: v for k, v in da.items() if k != "cd"},
                                             {k: v for k, v in db_.items() if k != "cd"}, bb)
    tk = cell.taker
    out["taker"] = S17.taker_metrics(tk, bb)
    out["taker_per_anchor"] = {f"{h:02d}:00": S17.taker_metrics(tk, bb, (tk["local_hour"] == h).to_numpy())
                               for h in ANCHORS}
    out["taker_per_city"] = {c: S17.taker_metrics(tk, bb, (tk["city"] == c).to_numpy())
                             for c in sorted(set(cell.f["city"]))}
    ev = cell.events
    d = (ev["ll"] - ev["ll_mkt"]).to_numpy()
    dts = ev["climate_date"].to_numpy()
    out["event_dll"] = S17.ll_ci(d, dts, bb)
    out["event_dll_per_anchor"] = {f"{h:02d}:00": S17.ll_ci(d[(ev["local_hour"] == h).to_numpy()],
                                                            dts[(ev["local_hour"] == h).to_numpy()], bb)
                                   for h in (6, 10, 14, 17)}
    out["event_dll_per_city"] = {c: S17.ll_ci(d[(ev["city"] == c).to_numpy()], dts[(ev["city"] == c).to_numpy()], bb)
                                 for c in sorted(set(ev["city"]))}
    return out


# ---------------------------------------------------------------- verdict (pure; unit-tested)
def verdict(con: dict, t7_pnl: dict, p13_pnl: dict) -> dict:
    tau, tau_usd, pi, pip, tau13 = (con[k] for k in ("tau", "tau_usd", "pi", "pi_prime", "tau13"))
    place_sig = pi["lo"] > 0 or pip["lo"] > 0
    checks = {
        "TIME": {"tau.lo > 0": tau["lo"] > 0, "tau_usd.hi < 0": tau_usd["hi"] < 0, "pi.lo <= 0": pi["lo"] <= 0,
                 "pi_prime.lo <= 0": pip["lo"] <= 0, "tau13.est > 0": tau13["est"] > 0},
        "PLACE": {"tau.lo <= 0": tau["lo"] <= 0, "T7 d1+A pnl.lo > 0": t7_pnl["lo"] > 0,
                  "pi.lo > 0 or pi_prime.lo > 0": place_sig, "P13 d1+A pnl.est < 0": p13_pnl["est"] < 0},
        "MIXED": {"tau.lo > 0": tau["lo"] > 0, "pi.lo > 0 or pi_prime.lo > 0": place_sig},
    }
    call = next((k for k in ("TIME", "PLACE", "MIXED") if all(checks[k].values())), "INCONCLUSIVE")
    return {"call": call, "checks": checks}


# ---------------------------------------------------------------- gate
def leakage_gate(stores: dict, infos: dict, spec: dict) -> dict:
    art_spec = spec["model"]
    checks, g1 = {}, {}
    for name, st in stores.items():
        info = infos[name]
        art = info["artifact"]
        checks[f"{name}_artifact_sha256_frozen"] = art["sha256"] == art_spec["artifact_sha256"]
        checks[f"{name}_artifact_train_stations_dev_only"] = sorted(art["train_stations"]) == sorted(C.DEV_STATIONS)
        checks[f"{name}_artifact_train_end_le_2026_08_19"] = art["train_max_climate_date"] <= art_spec["train_end_max"]
        checks[f"{name}_two_fits_bit_identical"] = bool(info["two_fits_bit_identical"])
        runs = {}
        for cut in st.g1_cutoffs(spec):
            p = g1_path(st, cut)
            runs[cut] = json.loads(p.read_text()) if p.exists() else {}
        checks[f"{name}_g1_main_both_cutoffs"] = all(r.get("trials") and r.get("passed") is not None for r in runs.values())
        checks[f"{name}_g1_planted_leaks_caught"] = all(r.get("planted_leak_controls") and all(
            v["caught"] for v in r["planted_leak_controls"].values()) for r in runs.values())
        g1[name] = {c: {k: r.get(k) for k in ("digest", "trials", "rows", "event_snapshots", "stations",
                                              "anchors_at_cutoff", "future_rows", "planted_leak_controls", "seconds")}
                    for c, r in runs.items()}
    return {"passed": all(checks.values()), "checks": checks, "g1": g1}


# ---------------------------------------------------------------- driver
def run(out_path: Path, B: int = B_DEFAULT, log=print) -> dict:
    assert_unscored()
    spec = C.frozen()
    t0 = time.time()
    cfg = V2Config()
    a_cfg = dataclasses.asdict(bt.amm_config(frozenset("A"), cfg.amm, {}))
    for k, v in spec["execution"]["amm"].items():
        if k == "portfolio_cap_cents":
            assert a_cfg["max_event_loss_cents"] * 4 == v
        elif a_cfg[k] != v:
            raise RuntimeError(f"Component A {k} = {a_cfg[k]} != frozen {v}")
    stores = C.stores(spec)
    raw, infos = {}, {}
    for name, st in stores.items():
        f_, c_, infos[name] = load_store(st)
        raw[name] = (f_, c_)
    f17, c17, info17 = load_oos17()
    fm5, cm5, info_m5 = load_m5()
    infos["oos17"], infos["m5"] = info17, info_m5

    late_lo, late_hi = C.LATE
    fd, cdv = raw["dev5"]
    fp, cp = raw["phllax"]
    f13, c13 = raw["p13"]
    t5 = sub(fd, cdv, late_lo, late_hi)
    e5 = sub(fd, cdv, None, C.CUTOFF)
    t2 = (fp, cp)
    t7 = (pd.concat([t5[0], t2[0]], ignore_index=True).sort_values("snapshot_id", kind="mergesort")
          .reset_index(drop=True), pd.concat([t5[1], t2[1]], ignore_index=True))
    p_lo, p_hi = f13["climate_date"].min(), f13["climate_date"].max()
    defs = {
        "T7": t7, "T5": t5, "T2": t2, "P13": (f13, c13), "E5": e5,
        "E5p": sub(e5[0], e5[1], p_lo, p_hi),
        "E5s": sub(e5[0], e5[1], pd.Timestamp("2025-08-21").date(), pd.Timestamp("2025-12-18").date()),
        "M5": (fm5, cm5), "L13": sub(f17, c17, cities=OOS17_13), "L17": (f17, c17),
    }
    cells: dict[str, Cell] = {}
    for name, (f, c1) in defs.items():
        t1 = time.time()
        cells[name] = simulate_cell(name, f, c1, cfg)
        o = cells[name].orders
        log(f"{name}: {len(f)} market snapshots, {len(cells[name].dates)} dates, {f['city'].nunique()} cities, "
            f"d1_A fills {int(o['d1_A']['filled'].sum())}, mid_A fills {int(o['mid_A']['filled'].sum())} "
            f"({time.time() - t1:.0f}s)")
    res: dict = {"spec_sha256": {"json": C.sha256_file(C.CONFIG_PATH), "md": C.sha256_file(C.SPEC_PATH)},
                 "cells": {}, "contrasts": {}, "reported_contrasts": {}}
    for name, cell in cells.items():
        res["cells"][name] = cell_metrics(cell, B)
        m = res["cells"][name]["makers"]
        log(f"{name}: d1_A {m['d1_A']['pnl']['est']:+.2f} AS {m['d1_A']['adverse_c_per_fill']['est']:.2f}c | "
            f"mid_A {m['mid_A']['pnl']['est']:+.2f} AS {m['mid_A']['adverse_c_per_fill']['est']:.2f}c | "
            f"dLL {res['cells'][name]['event_dll']['est']:+.4f} | taker {res['cells'][name]['taker']['pnl']['est']:+.2f}")
    K = cells
    con = {
        "tau": contrast(K["T5"], "mid_A", K["E5"], "mid_A", "as", False, B),
        "tau_usd": contrast(K["T5"], "d1_A", K["M5"], "d1_A", "pcd", False, B),
        "pi": contrast(K["L13"], "mid_A", K["T7"], "mid_A", "as", True, B),
        "pi_prime": contrast(K["P13"], "mid_A", K["E5p"], "mid_A", "as", True, B),
        "tau13": contrast(K["L13"], "mid_A", K["P13"], "mid_A", "as", False, B),
    }
    res["contrasts"] = con
    res["verdict"] = verdict(con, res["cells"]["T7"]["makers"]["d1_A"]["pnl"], res["cells"]["P13"]["makers"]["d1_A"]["pnl"])
    rep = {
        "tau_s (same season, T5 - E5s)": contrast(K["T5"], "mid_A", K["E5s"], "mid_A", "as", False, B),
        "pi with d1+A (L13 - T7)": contrast(K["L13"], "d1_A", K["T7"], "d1_A", "as", True, B),
        "tau with d1+A vs M3+A (T5 - M5)": contrast(K["T5"], "d1_A", K["M5"], "d1_A", "as", False, B),
        "pi vs all 17 (L17 - T7)": contrast(K["L17"], "mid_A", K["T7"], "mid_A", "as", True, B),
        "consistency: dummy E5 - M5 (same cities and dates)": contrast(K["E5"], "mid_A", K["M5"], "mid_A", "as", True, B),
        "consistency: dummy $/cd E5 - M5": contrast(K["E5"], "mid_A", K["M5"], "mid_A", "pcd", True, B),
        "T2 PHL/LAX late - T5 dev late (dummy AS)": contrast(K["T2"], "mid_A", K["T5"], "mid_A", "as", True, B),
    }
    for nm, (a, b, pr) in {"tau": ("T5", "E5", False), "pi": ("L13", "T7", True), "pi_prime": ("P13", "E5p", True),
                           "tau13": ("L13", "P13", False)}.items():
        rep[f"{nm} dummy $/cd"] = contrast(K[a], "mid_A", K[b], "mid_A", "pcd", pr, B)
        rep[f"{nm} d1+A $/cd"] = contrast(K[a], "d1_A", K[b], "d1_A", "pcd", pr, B)
        for h in ANCHORS:
            rep[f"{nm} @ {h:02d}:00 (dummy AS)"] = contrast(K[a], "mid_A", K[b], "mid_A", "as", pr, B, h)
    res["reported_contrasts"] = rep
    gate = leakage_gate(stores, infos, spec)
    res["leakage_gate"] = gate
    res["inputs"] = {k: {kk: vv for kk, vv in v.items() if kk != "artifact"} for k, v in infos.items()}
    res["artifact"] = infos["dev5"]["artifact"]
    res["trials"] = spec["trials"]
    res["meta"] = {"git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                              cwd=C.REPO).stdout.strip(),
                   "amm_component_A": a_cfg, "B": B, "block": 7, "seed": SEED, "seed_early": SEED_EARLY,
                   "seconds": round(time.time() - t0, 1)}
    out_path.write_text(json.dumps(res, indent=1, default=str) + "\n")
    entry = {"test": C.TEST_NAME, "status": "scored", "scored_at": C.stamp(), "spec_sha256": res["spec_sha256"],
             "git_head": res["meta"]["git_head"], "result_file": str(out_path), "result_sha256": C.sha256_file(out_path),
             "verdict": res["verdict"]["call"], "leakage_gate_passed": gate["passed"]}
    ledger_record(entry)
    log(f"verdict {res['verdict']['call']} gate {gate['passed']} -> {out_path} ({time.time() - t0:.0f}s)")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.REPO / "research" / "reports" / "place_vs_time_diag_results.json"))
    a = ap.parse_args()
    with C.all_scopes():
        run(Path(a.out))


if __name__ == "__main__":
    main()
