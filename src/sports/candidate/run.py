"""Development scoring of release candidate v1.2-a (pre-registered in ``configs/candidate_v1_2_a_preregistration.json``).

Rows (``config.ROWS``): the three baselines (M3 simple maker, s4 simple maker, M3 + Component A) must reproduce
their published numbers; the two new rows are ``s4_A`` (primary) and ``s4_A_kelly`` (diagnostic); ``s3_maker`` and
``d1_maker`` are reproductions used only by the s4-vs-s3 interaction diagnostic.

Everything runs through ``sports.v2.backtest`` (fill model, pull window, caps, metrics, circular 7-day moving-block
bootstrap, B = 2,000, seed 20261220, one index matrix shared by every row, slice and paired statistic).

    SPORTS_DATA_DIR=<root checkout>/data PYTHONPATH=src python -m sports.candidate.run --out reports/candidate-v1-2-a-dev.json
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
from sports.v2 import backtest as bt
from sports.v2 import guard as g2
from sports.v2.config import DEV_SERIES, V2Config

from . import config as C
from . import frames
from .sizing import KellySizer

CITIES = DEV_SERIES


def series_of(ev) -> np.ndarray:
    return np.array([str(t).split("-", 1)[0] for t in ev])


def season_of(dates) -> np.ndarray:
    return np.array([C.SEASONS[pd.Timestamp(d).month] for d in dates])


# ---------------------------------------------------------------- per-date arrays
def arrays_for(o: pd.DataFrame, bb: bt.BlockBoot, mask=None) -> dict:
    oo = o if mask is None else o[mask]
    return bt.strategy_arrays(oo, bb, bt.event_worst_case(oo) if len(oo) else pd.Series(dtype=float))


def pnl_daily(o: pd.DataFrame, bb: bt.BlockBoot, mask=None) -> np.ndarray:
    oo = o if mask is None else o[mask]
    fl = oo[oo["filled"] & ~oo["gated"]]
    return bb.per_date((fl["net1"] * fl["contracts"]).to_numpy(dtype="float64"), fl["climate_date"])


def diff_ci(daily: np.ndarray, bb: bt.BlockBoot) -> dict:
    reps = daily[bb.IDX].sum(axis=1)
    out = bt._ci(float(daily.sum()), reps)
    out["p_le_0"] = float(np.mean(reps <= 0))
    return out


def ratio_diff_ci(num: np.ndarray, den: np.ndarray, bb: bt.BlockBoot) -> dict:
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = num[bb.IDX].sum(axis=1) / den[bb.IDX].sum(axis=1)
    return bt._ci(float(num.sum() / den.sum()), reps)


# ---------------------------------------------------------------- event log-loss
def event_table(f: pd.DataFrame) -> pd.DataFrame:
    key = f["event_ticker"].astype(str) + "@" + f["as_of_ts"].astype(str)
    g = pd.DataFrame({"key": key, "pw": f["p_hybrid_stack"] * f["y"], "pm": f["p_market"] * f["y"],
                      "climate_date": f["climate_date"], "event_ticker": f["event_ticker"],
                      "local_hour": f["local_hour"]})
    t = g.groupby("key", sort=True).agg(pw=("pw", "sum"), pm=("pm", "sum"), climate_date=("climate_date", "first"),
                                         event_ticker=("event_ticker", "first"), local_hour=("local_hour", "first"))
    t["ll"] = -np.log(np.maximum(t["pw"], S.EPS))
    t["ll_mkt"] = -np.log(np.maximum(t["pm"], S.EPS))
    t["city"] = series_of(t["event_ticker"])
    t["season"] = season_of(t["climate_date"])
    return t


# ---------------------------------------------------------------- driver
def run(out_path: Path, B: int = 2000, log=print) -> dict:
    t0 = time.time()
    cfg = V2Config()
    base, c1 = frames.load_base()
    ex = bt.fill_extremes(base, c1, None, None, cfg.window_min)
    log(f"frames: {len(base)} market snapshots, {len(c1)} candles, M3 pull set {ex.attrs['pulled_candles']} "
        f"of {ex.attrs['candles']} candles ({time.time() - t0:.0f}s)")
    step_names = sorted({r[1] for r in C.ROWS})
    steps = {s: frames.load_step(s, base) for s in step_names}
    if not np.array_equal(steps["m3"]["p_hybrid_stack"].to_numpy(), base["p_hybrid_stack"].to_numpy()):
        raise g2.DevGuardViolation("m3 frame mismatch")
    s0 = frames.load_step("s0_m3", base)
    s0_bitwise = float(np.max(np.abs(s0["p_hybrid_stack"].to_numpy() - base["p_hybrid_stack"].to_numpy())))
    if s0_bitwise != 0.0:
        raise g2.DevGuardViolation(f"s0_m3 is not bit-identical to the M3 eval frame (max |dp| {s0_bitwise})")
    dates = sorted(set(base["climate_date"]))
    bb = bt.BlockBoot(dates, B=B)
    kelly = KellySizer(C.FixedKelly.from_m4())

    res: dict = {"rows": {}, "per_city": {}, "zones": {}, "paired": {}, "paired_per_city": {}, "repro": {}}
    orders: dict[str, pd.DataFrame] = {}
    arrays: dict[str, dict] = {}
    for name, step, comps, sizer, role in C.ROWS:
        sz = kelly if sizer == "fixed_kelly" else None
        o = bt.simulate(steps[step], ex, ex, comps, cfg, {}, sizer=sz)
        o["city"] = series_of(o["event_ticker"])
        o["season"] = season_of(o["climate_date"])
        orders[name] = o
        arrays[name] = arrays_for(o, bb)
        m = bt.metrics(arrays[name], bb)
        m.update({"step": step, "components": comps, "sizer": sizer or "unit", "role": role})
        res["rows"][name] = m
        res["zones"][name] = bt.zone_breakdown(o)
        res["per_city"][name] = {c: bt.metrics(arrays_for(o, bb, o["city"] == c), bb) for c in CITIES}
        log(f"{name:12s} pnl {m['pnl']['est']:8.2f} [{m['pnl']['lo']:.2f}, {m['pnl']['hi']:.2f}] fills {m['fills']} / "
            f"{m['orders']} contracts {m['contracts']} net {m['net_c_per_fill']['est']:.2f}c AS "
            f"{m['adverse_c_per_fill']['est']:.2f}c SR {m['sharpe_daily']['est']:.3f} "
            f"wc {m['worst_event_loss']['est']:.2f} ({time.time() - t0:.0f}s)")
    res["kelly_sizer"] = kelly.stats()

    # reproduction of the published baselines
    for name, tgt in C.REPRO_TARGETS.items():
        m = res["rows"][name]
        got = {"pnl": round(m["pnl"]["est"], 2), "orders": m["orders"], "fills": m["fills"]}
        ok = all(got[k] == (round(v, 2) if k == "pnl" else v) for k, v in tgt.items())
        res["repro"][name] = {"target": tgt, "got": got, "match": bool(ok)}

    # paired comparisons (row - baseline), same block indices
    pairs = [("s4_A", "m3_maker"), ("s4_A", "s4_maker"), ("s4_A", "m3_A"), ("s4_A_kelly", "s4_A"),
             ("s4_A_kelly", "m3_maker"), ("s4_A_kelly", "s4_maker"), ("s4_A_kelly", "m3_A"),
             ("s4_maker", "m3_maker"), ("m3_A", "m3_maker"), ("s4_maker", "s3_maker")]
    for a, b in pairs:
        res["paired"][f"{a} - {b}"] = bt.paired(arrays[a], arrays[b], bb)
    for a, b in [("s4_A", "m3_maker"), ("s4_A", "s4_maker"), ("s4_A", "m3_A"), ("s4_maker", "s3_maker")]:
        res["paired_per_city"][f"{a} - {b}"] = {
            c: bt.paired(arrays_for(orders[a], bb, orders[a]["city"] == c),
                         arrays_for(orders[b], bb, orders[b]["city"] == c), bb) for c in CITIES}
    # leave-one-city-out for the primary row vs each baseline
    res["leave_one_city_out"] = {}
    for b in C.BASELINES:
        res["leave_one_city_out"][f"s4_A - {b}"] = {
            c: diff_ci(pnl_daily(orders["s4_A"], bb, orders["s4_A"]["city"] != c)
                       - pnl_daily(orders[b], bb, orders[b]["city"] != c), bb) for c in CITIES}

    # probability-quality reproduction and the s4-vs-s3 interaction diagnostic
    ev = {s: event_table(steps[s]) for s in ("m3", "s3_lamp_ifs", "s4_agn", "d1_m3_agn")}
    keys = ev["m3"].index
    for s in ev:
        assert ev[s].index.equals(keys)
    res["event_ll_vs_market"] = {s: float((ev[s]["ll"] - ev[s]["ll_mkt"]).mean()) for s in ev}
    res["event_ll_targets"] = C.LL_TARGETS
    res["interaction"] = interaction(ev, orders, bb)

    # execution decision (pre-registered rule) and trial accounting
    res["execution_decision"] = decide(res)
    n_trials = C.TRIALS_BEFORE + len(C.NEW_ROWS)
    T = bb.D
    for k in arrays:
        res["rows"][k]["dsr"] = {"cross_trial": dsr.deflated_sharpe(arrays[k]["pnl"], n_trials, bt.M3_VAR_SR),
                                 "null": dsr.deflated_sharpe(arrays[k]["pnl"], n_trials, 1.0 / (T - 1))}
    res["trials"] = {"before": C.TRIALS_BEFORE, "new_rows": list(C.NEW_ROWS), "after": n_trials}
    res["meta"] = {
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "source_commits": C.SOURCE_COMMITS, "s4_spec": C.S4_SPEC,
        "inputs_sha256": {k: v for k, v in C.INPUT_SHA256.items()},
        "amm_config": dataclasses.asdict(cfg.amm), "fixed_kelly": dataclasses.asdict(C.FixedKelly.from_m4()),
        "dates": [str(min(dates)), str(max(dates))], "n_dates": bb.D, "B": B, "block": bb.block, "seed": bt.SEED,
        "market_snapshots": int(len(base)), "event_snapshots": int(len(keys)), "s0_bitwise_max_abs_dp": s0_bitwise,
        "pulled_candles_m3": ex.attrs["pulled_candles"], "candles": ex.attrs["candles"],
        "seconds": round(time.time() - t0, 1)}
    out_path.write_text(json.dumps(res, indent=1, default=str) + "\n")
    log(f"done in {time.time() - t0:.0f}s -> {out_path}")
    return res


def decide(res: dict) -> dict:
    rows = res["rows"]
    elig = {k: rows[k]["worst_event_loss"]["est"] <= C.EVENT_CAP_DOLLARS + 1e-9 for k in ("s4_maker", "s4_A")}
    cand = [k for k, v in elig.items() if v]
    pick = max(cand, key=lambda k: rows[k]["pnl"]["est"]) if cand else "s4_A"
    pr = res["paired"]["s4_A - s4_maker"]["pnl"]
    return {"rule": C.EXECUTION_DECISION_RULE, "eligible": elig,
            "pnl": {k: rows[k]["pnl"]["est"] for k in ("s4_maker", "s4_A")},
            "worst_event_loss": {k: rows[k]["worst_event_loss"]["est"] for k in ("s4_maker", "s4_A")},
            "paired_s4_A_minus_s4_maker": pr,
            "frozen_execution": "component_A" if pick == "s4_A" else "simple_maker", "row": pick}


def interaction(ev: dict, orders: dict, bb: bt.BlockBoot) -> dict:
    """Where does s4 beat s3?  Contrasts per city / season / anchor hour on simple-maker P&L and event log-loss:
    ``s4 - s3`` and the interaction ``(s4 - s3) - (d1 - s0)`` (agnostic switch with vs without the signals)."""
    out: dict = {}
    m = {k: orders[k] for k in ("m3_maker", "s3_maker", "s4_maker", "d1_maker")}
    slices = [("all", None)] + [(f"city {c}", ("city", c)) for c in CITIES] + \
             [(f"season {s}", ("season", s)) for s in ("MAM", "JJA", "SON", "DJF")] + \
             [(f"anchor {h:02d}:00", ("local_hour", h)) for h in (6, 10, 14, 17)]
    for label, sel in slices:
        def mk(o):
            return None if sel is None else (o[sel[0]] == sel[1]).to_numpy()

        row = {}
        if not (sel is not None and sel[0] == "local_hour" and sel[1] == 17):
            d43 = pnl_daily(m["s4_maker"], bb, mk(m["s4_maker"])) - pnl_daily(m["s3_maker"], bb, mk(m["s3_maker"]))
            d10 = pnl_daily(m["d1_maker"], bb, mk(m["d1_maker"])) - pnl_daily(m["m3_maker"], bb, mk(m["m3_maker"]))
            row["maker_s4_minus_s3"] = diff_ci(d43, bb)
            row["maker_interaction"] = diff_ci(d43 - d10, bb)
        e4, e3, e1, e0 = ev["s4_agn"], ev["s3_lamp_ifs"], ev["d1_m3_agn"], ev["m3"]
        msk = np.ones(len(e4), dtype=bool) if sel is None else (e4[sel[0]] == sel[1]).to_numpy()
        dts = e4["climate_date"].to_numpy()[msk]
        cnt = bb.per_date(np.ones(int(msk.sum())), dts)
        n43 = bb.per_date((e4["ll"] - e3["ll"]).to_numpy()[msk], dts)
        nint = bb.per_date(((e4["ll"] - e3["ll"]) - (e1["ll"] - e0["ll"])).to_numpy()[msk], dts)
        row["event_ll_s4_minus_s3"] = ratio_diff_ci(n43, cnt, bb)
        row["event_ll_interaction"] = ratio_diff_ci(nint, cnt, bb)
        row["event_snapshots"] = int(msk.sum())
        out[label] = row
    # concentration of the s4 - s3 maker gain over dates
    d43 = pnl_daily(m["s4_maker"], bb) - pnl_daily(m["s3_maker"], bb)
    order = np.sort(d43)[::-1]
    tot = float(d43.sum())
    out["concentration"] = {
        "total": tot, "dates_positive": int((d43 > 0).sum()), "dates_negative": int((d43 < 0).sum()),
        "dates_zero": int((d43 == 0).sum()),
        "top5_dates_share": float(order[:5].sum() / tot) if tot else None,
        "top10pct_dates_share": float(order[: max(1, len(order) // 10)].sum() / tot) if tot else None,
        "top_dates": [{"date": str(bb.u[i]), "delta": float(d43[i])} for i in np.argsort(-d43)[:5]],
        "bottom_dates": [{"date": str(bb.u[i]), "delta": float(d43[i])} for i in np.argsort(d43)[:5]],
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/candidate-v1-2-a-dev.json")
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    run(Path(a.out), a.B)


if __name__ == "__main__":
    main()
