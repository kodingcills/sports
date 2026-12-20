"""Challenger v1.1 ablation and head-to-head analysis (development dates only).

    python -m sports.v11.analyze ablation s0_m3 s1_intra ...   # marginal effects, keep / drop rule
    python -m sports.v11.analyze final s0_m3 <final_step> [--calib]

Keep / drop rule (fixed before any v1.1 result was seen): a step is kept when, against its reference on
the same scored snapshots, the hybrid stack's event log-loss falls (paired mean difference < 0) and the
20-80c middle per-market log-loss does not rise (paired mean difference <= 0). Bar-2 numbers are reported
for every step but never used to select, so the selection carries Bar-1 multiplicity only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import pandas as pd

from sports.analysis import dev_stats as S
from sports.backtest import m3_run

from . import guard, score
from .calib import walk_forward_recalibrate
from .run import CANDLES_PARQUET, LABELS_PARQUET, STEP_DIR, V11_CACHE

PCOL = "p_hybrid_stack"
ABLATION_RULES = ("taker_all", "taker_ex17", "maker_ex17")
B = 2000


def load_step(name: str) -> tuple[pd.DataFrame, dict]:
    f = pd.read_parquet(guard.assert_path(STEP_DIR / f"{name}.parquet"))
    meta = json.loads((STEP_DIR / f"{name}.json").read_text())
    return score.check_eval(f, f"step {name}"), meta


def load_candles(f: pd.DataFrame) -> pd.DataFrame:
    return score.check_candles(pd.read_parquet(guard.assert_path(CANDLES_PARQUET)), f)


def common(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    ids = None
    for f in frames.values():
        s = set(f["snapshot_id"])
        ids = s if ids is None else ids & s
    return {k: f[f["snapshot_id"].isin(ids)].reset_index(drop=True) for k, f in frames.items()}


def paired(fa, ta, fb, tb, boot, pa: str = PCOL, pb: str = PCOL) -> dict:
    out = {"event_ll": score.paired_ll(fa, pa, fb, pb, boot),
           "middle_ll": score.paired_ll(fa, pa, fb, pb, boot, middle_only=True)}
    for r in ta:
        if r in tb:
            out[f"pnl_{r}"] = score.paired_pnl(ta[r], tb[r], boot)
            out[f"pnl_{r}_middle"] = score.paired_pnl(ta[r], tb[r], boot, middle_only=True)
    return out


def ablation(specs: list[str], log=print) -> dict:
    """``specs``: step names, each optionally ``name@reference`` (default reference: the first step, M3).

    Every step is paired against its reference and against M3 on the common scored snapshots."""
    t0 = time.time()
    pairs = [(x.split("@")[0], x.split("@")[1] if "@" in x else None) for x in specs]
    names = [n for n, _ in pairs]
    raw = {n: load_step(n) for n in names}
    frames = common({n: v[0] for n, v in raw.items()})
    f0 = frames[names[0]]
    boot = S.DateBoot(f0["climate_date"], B)
    c1 = load_candles(f0)
    res, trades = {}, {}
    for n in names:
        r, tr = score.score_model(frames[n], PCOL, c1, boot, rules=ABLATION_RULES)
        meta = {k: raw[n][1][k] for k in ("feature_set", "agnostic", "hurdle_feature_set", "seconds",
                                          "model_config_sha256") if k in raw[n][1]}
        res[n] = {"meta": meta, **score.strip_daily(r), "n_rows": int(len(frames[n])),
                  "base_ll": {m: float(score.event_ll(frames[n], f"p_{m}").mean()) for m in
                              ("emos_plus", "lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn",
                               "hybrid_stack", "market")}}
        trades[n] = tr
        log(f"[{n}] scored {time.time() - t0:.0f}s")
    res[names[0]]["kept"] = True
    for n, ref in pairs[1:]:
        ref = ref or names[0]
        pv = paired(frames[n], trades[n], frames[ref], trades[ref], boot)
        p0 = pv if ref == names[0] else paired(frames[n], trades[n], frames[names[0]], trades[names[0]], boot)
        keep = pv["event_ll"]["est"] < 0 and pv["middle_ll"]["est"] <= 0
        res[n].update({"vs_ref": pv, "ref": ref, "vs_m3": p0, "kept": bool(keep)})
    out = {"steps": res, "order": names, "refs": {n: (r or names[0]) for n, r in pairs[1:]},
           "n_dates": int(f0["climate_date"].nunique()),
           "n_events": int(f0[["event_ticker", "as_of_ts"]].drop_duplicates().shape[0]), "n_rows": int(len(f0)),
           "dates": [str(f0["climate_date"].min()), str(f0["climate_date"].max())], "B": B,
           "seconds": round(time.time() - t0, 1)}
    return out


def final(m3_name: str, v11_name: str, extra: list[str], calib: bool, log=print) -> dict:
    t0 = time.time()
    names = [m3_name, v11_name] + [x for x in extra if x not in (m3_name, v11_name)]
    raw = {n: load_step(n) for n in names}
    frames = common({n: v[0] for n, v in raw.items()})
    fm, fv = frames[m3_name], frames[v11_name]
    boot = S.DateBoot(fm["climate_date"], B)
    c1 = load_candles(fm)
    out: dict = {"m3": m3_name, "v11": v11_name, "extra": extra, "models": {}, "paired": {}}
    trades = {}
    for n in names:
        r, tr = score.score_model(frames[n], PCOL, c1, boot)
        out["models"][n] = {"meta": {k: raw[n][1][k] for k in ("feature_set", "agnostic", "model_config_sha256", "hurdle_feature_set") if k in raw[n][1]},
                            **score.strip_daily(r)}
        trades[n] = tr
        log(f"[{n}] all rules {time.time() - t0:.0f}s")
    for n in names[1:]:
        out["paired"][n] = paired(frames[n], trades[n], fm, trades[m3_name], boot)
    # base models of the challenger: Bar 1 only (context)
    out["base_bar1"] = {}
    for n in (m3_name, v11_name):
        out["base_bar1"][n] = {m: score.bar1(frames[n], f"p_{m}", boot, 100)["event"]
                               for m in ("emos_plus", "lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn")}
    if calib:
        lab = pd.read_parquet(guard.assert_path(LABELS_PARQUET))
        folds = m3_run.folds(guard.DEV_END)
        out["calib"] = {}
        for method in ("beta", "isotonic"):
            g = fv.copy()
            g["p_calib"] = walk_forward_recalibrate(fv, PCOL, lab, folds, method)
            r, tr = score.score_model(g, "p_calib", c1, boot, rules=ABLATION_RULES)
            out["calib"][method] = {**score.strip_daily(r), "vs_v11": paired(g, tr, fv, {k: trades[v11_name][k]
                                                                                       for k in ABLATION_RULES},
                                                                           boot, pa="p_calib")}
            log(f"[calib {method}] {time.time() - t0:.0f}s")
    out["n_dates"] = int(fm["climate_date"].nunique())
    out["n_events"] = int(fm[["event_ticker", "as_of_ts"]].drop_duplicates().shape[0])
    out["n_rows"] = int(len(fm))
    out["dates"] = [str(fm["climate_date"].min()), str(fm["climate_date"].max())]
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _fmt(d):
    return "n/a" if d is None or d.get("est") is None else f"{d['est']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sports.v11.analyze")
    sub = p.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("ablation")
    a1.add_argument("names", nargs="+")
    a1.add_argument("--out", default=str(V11_CACHE / "ablation.json"))
    a2 = sub.add_parser("final")
    a2.add_argument("m3")
    a2.add_argument("v11")
    a2.add_argument("--extra", nargs="*", default=[])
    a2.add_argument("--calib", action="store_true")
    a2.add_argument("--out", default=str(V11_CACHE / "final.json"))
    a = p.parse_args(argv)
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    if a.cmd == "ablation":
        r = ablation(a.names, log=log)
        for n in r["order"]:
            s = r["steps"][n]
            b1 = s["bar1"]
            line = (f"{n:18s} ll {b1['event']['est']:+.4f} mid {b1['binary|middle 20-80c']['est']:+.4f} "
                    f"slope_mid {b1['slope|middle 20-80c']['est'][1]:.3f} "
                    f"tkr17 ${s['taker_ex17']['all']['net']:.0f} ({s['taker_ex17']['all']['n_trades']}) "
                    f"gross_mid {100 * (s['taker_ex17']['middle'].get('gross_edge_per_contract') or 0):.2f}c "
                    f"mkr ${s['maker_ex17']['all']['net']:.0f}")
            line += " | " + " ".join(f"{m[:4]} {v:.4f}" for m, v in s["base_ll"].items())
            if "vs_ref" in s:
                line += (f" | vs {s['ref']}: ll {_fmt(s['vs_ref']['event_ll'])} "
                         f"mid {_fmt(s['vs_ref']['middle_ll'])} kept={s['kept']}")
            log(line)
    else:
        r = final(a.m3, a.v11, a.extra, a.calib, log=log)
    with open(a.out, "w") as fh:
        json.dump(r, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return 0


if __name__ == "__main__":
    sys.exit(main())
