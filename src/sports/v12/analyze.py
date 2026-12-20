"""Challenger v1.2 ablation analysis, applied mechanically from ``configs/v12_preregistration.json``.

    python -m sports.v12.analyze decide            # which s3 / s4 specs the pre-registered rules select
    python -m sports.v12.analyze ablation          # score every step present, paired CIs vs s0, verdicts

Marginal CIs (each step vs the market) are the M3 / v1.1 date-clustered bootstrap (``dev_stats.DateBoot``,
B = 2,000) so that ``s0`` is comparable to the published M3 numbers. Every paired comparison vs ``s0`` (and
vs a step's reference) uses the pre-registered 7-day block bootstrap (``BlockBoot``: the scored window cut
into consecutive 7-day calendar blocks from 2025-05-16, blocks resampled with replacement, B = 2,000), with
one resampling matrix for every statistic so all paired differences share their draws.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sports.analysis import dev_stats as S
from sports.v11 import score

from . import guard
from .run import CANDLES_PARQUET, STEP_DIR, V12_CACHE

REPO = Path(__file__).resolve().parents[3]
PREREG = REPO / "configs" / "v12_preregistration.json"
PCOL = "p_hybrid_stack"
MIDDLE = score.MIDDLE


def prereg() -> dict:
    return json.loads(PREREG.read_text())


class BlockBoot(S.DateBoot):
    """Paired 7-day block bootstrap: consecutive calendar blocks of ``block_days`` resampled with replacement.

    Same interface as ``DateBoot`` (``W`` is a B x D matrix of per-date resampling counts)."""

    def __init__(self, dates, B: int = 2000, seed: int = 20261220, block_days: int = 7):
        self.u = np.array(sorted({str(d) for d in dates}))
        self.pos = {d: i for i, d in enumerate(self.u)}
        d0 = pd.Timestamp(self.u[0])
        blk = ((pd.to_datetime(self.u) - d0).days // block_days).to_numpy()
        nb = int(blk.max()) + 1
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, nb, (B, nb))
        cnt = np.stack([np.bincount(r, minlength=nb) for r in draws]).astype("float64")
        self.W = cnt[:, blk]
        self.B = B
        self.n_blocks = nb
        self.block_days = block_days


def load_step(name: str) -> tuple[pd.DataFrame, dict]:
    f = pd.read_parquet(guard.assert_path(STEP_DIR / f"{name}.parquet"))
    meta = json.loads((STEP_DIR / f"{name}.json").read_text())
    guard.assert_frame(f, name=f"step {name}")
    return score.check_eval(f, f"step {name}"), meta


def common(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    ids = None
    for f in frames.values():
        s = set(f["snapshot_id"])
        ids = s if ids is None else ids & s
    return {k: f[f["snapshot_id"].isin(ids)].reset_index(drop=True) for k, f in frames.items()}


# --------------------------------------------------------------------------
# paired statistics (block bootstrap)
# --------------------------------------------------------------------------
def _ratio_diff(ta: pd.DataFrame, tb: pd.DataFrame, boot, middle: bool) -> dict:
    """Paired difference of contract-weighted gross edge vs microprice per contract."""
    def parts(t):
        if middle:
            t = t[S.zone(t["p_market_row"].to_numpy()) == MIDDLE]
        C = t["contracts"].to_numpy(dtype="float64")
        g = ((t["payoff"] - t["pm_side"]) * C).to_numpy()
        i = boot.index(t["climate_date"])
        a = np.bincount(i, weights=g, minlength=len(boot.u))
        b = np.bincount(i, weights=C, minlength=len(boot.u))
        return a, b

    a1, b1 = parts(ta)
    a2, b2 = parts(tb)
    est = a1.sum() / b1.sum() - a2.sum() / b2.sum()
    n1, d1, n2, d2 = boot.W @ a1, boot.W @ b1, boot.W @ a2, boot.W @ b2
    ok = (d1 > 0) & (d2 > 0)
    rep = n1[ok] / d1[ok] - n2[ok] / d2[ok]
    return {"est": float(est), "lo": float(np.percentile(rep, 2.5)), "hi": float(np.percentile(rep, 97.5))}


def _slope_diff(fa: pd.DataFrame, fb: pd.DataFrame, boot, B: int, middle: bool) -> dict:
    """Paired difference of the calibration slope b in logit P(y) = a + b logit(p)."""
    m = S.zone(fa["p_market"].to_numpy()) == MIDDLE if middle else np.ones(len(fa), dtype=bool)
    y = fa["y"].to_numpy(dtype="float64")[m]
    d = fa["climate_date"].to_numpy()[m]
    Xa = np.column_stack([np.ones(m.sum()), S.logit(fa[PCOL].to_numpy())[m]])
    Xb = np.column_stack([np.ones(m.sum()), S.logit(fb[PCOL].to_numpy())[m]])
    est = S.logistic_fit(Xa, y)[1] - S.logistic_fit(Xb, y)[1]
    i = boot.index(d)
    reps = np.array([S.logistic_fit(Xa, y, boot.W[b][i], iters=12)[1] - S.logistic_fit(Xb, y, boot.W[b][i], iters=12)[1]
                     for b in range(min(B, boot.B))])
    return {"est": float(est), "lo": float(np.percentile(reps, 2.5)), "hi": float(np.percentile(reps, 97.5)), "B": len(reps)}


def paired(fa, ta, fb, tb, boot, slope_B: int) -> dict:
    assert (fa["snapshot_id"].to_numpy() == fb["snapshot_id"].to_numpy()).all()
    out = {"event_ll": score.paired_ll(fa, PCOL, fb, PCOL, boot),
           "middle_ll": score.paired_ll(fa, PCOL, fb, PCOL, boot, middle_only=True),
           "slope_all": _slope_diff(fa, fb, boot, slope_B, False),
           "slope_middle": _slope_diff(fa, fb, boot, slope_B, True)}
    for r in ("taker_all", "taker_ex17", "maker_ex17"):
        out[f"pnl_{r}"] = score.paired_pnl(ta[r], tb[r], boot)
        out[f"pnl_{r}_middle"] = score.paired_pnl(ta[r], tb[r], boot, middle_only=True)
    out["gross_edge_middle_taker_ex17"] = _ratio_diff(ta["taker_ex17"], tb["taker_ex17"], boot, True)
    out["gross_edge_all_taker_ex17"] = _ratio_diff(ta["taker_ex17"], tb["taker_ex17"], boot, False)
    return out


def passes(pv: dict, rule: dict) -> bool:
    """Pre-registered keep rule on paired (step - reference) differences."""
    return bool(pv["event_ll"]["est"] < rule["event_ll_lt"] and pv["middle_ll"]["est"] <= rule["middle_ll_le"])


# --------------------------------------------------------------------------
# decisions
# --------------------------------------------------------------------------
def decide(res: dict, pr: dict) -> dict:
    """Route selection per signal, the s3 spec and the s4 spec, from scored steps only."""
    rule = pr["keep_rule"]
    out = {"signals": {}}
    for sig, routes in pr["signals"].items():
        cand = []
        for route, step in routes.items():
            if step in res:
                pv = res[step]["vs_s0"]
                cand.append((pv["event_ll"]["est"], route, step, passes(pv, rule)))
        if len(cand) < len(routes):
            out["signals"][sig] = {"complete": False}
            continue
        ok = sorted(c for c in cand if c[3])
        best = ok[0] if ok else None
        out["signals"][sig] = {"complete": True, "kept": best is not None,
                               "route": best[1] if best else pr["default_route"],
                               "step": best[2] if best else None,
                               "candidates": [{"route": r, "step": s, "event_ll": e, "passes": p} for e, r, s, p in cand]}
    sigs = out["signals"]
    if all(v.get("complete") for v in sigs.values()):
        groups = pr["signal_groups"]
        fs = "m3+" + "+".join(groups[s] for s in pr["signals"])
        h_groups = [groups[s] for s in pr["signals"] if sigs[s]["route"] == "hurdle"]
        hfs = "m3" + "".join("+" + g for g in h_groups)
        out["s3"] = {"feature_set": fs, "hurdle_feature_set": hfs, "spec": f"{fs}:hurdle={hfs}"}
        if pr["s3_name"] in res:
            cands = [(res[s]["vs_s0"]["event_ll"]["est"], s) for s in
                     [sigs[x]["step"] for x in pr["signals"] if sigs[x]["kept"]] + [pr["s3_name"]]
                     if s and s in res and passes(res[s]["vs_s0"], rule)]
            best = min(cands)[1] if cands else pr["s0_name"]
            meta = res[best]["meta"] if best in res else {"feature_set": "m3", "hurdle_feature_set": "m3"}
            fs4 = meta["feature_set"] + "+agn"
            h4 = (meta.get("hurdle_feature_set") or meta["feature_set"]) + "+agn"
            out["s4"] = {"source_step": best, "feature_set": fs4, "hurdle_feature_set": h4,
                         "spec": f"{fs4}:agn:hurdle={h4}"}
    return out


# --------------------------------------------------------------------------
# ablation
# --------------------------------------------------------------------------
def ablation(names: list[str] | None = None, log=print) -> dict:
    t0 = time.time()
    pr = prereg()
    order = [s["name"] for s in pr["steps"]]
    names = names or [n for n in order if (STEP_DIR / f"{n}.parquet").exists()]
    raw = {n: load_step(n) for n in names}
    frames = common({n: v[0] for n, v in raw.items()})
    s0 = pr["s0_name"]
    f0 = frames[s0]
    bt = pr["bootstrap"]
    dboot = S.DateBoot(f0["climate_date"], bt["marginal"]["B"], bt["marginal"]["seed"])
    bboot = BlockBoot(f0["climate_date"], bt["paired"]["B"], bt["paired"]["seed"], bt["paired"]["block_days"])
    c1 = score.check_candles(pd.read_parquet(guard.assert_path(CANDLES_PARQUET)), f0)
    res, trades = {}, {}
    for n in names:
        r, tr = score.score_model(frames[n], PCOL, c1, dboot, rules=("taker_all", "taker_ex17", "maker_ex17"))
        meta = {k: raw[n][1].get(k) for k in ("feature_set", "agnostic", "hurdle_feature_set", "seconds",
                                               "model_config_sha256")}
        res[n] = {"meta": meta, **score.strip_daily(r), "n_rows": int(len(frames[n])),
                  "base_ll": {m: float(score.event_ll(frames[n], f"p_{m}").mean()) for m in
                              ("emos_plus", "lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn",
                               "hybrid_stack", "market")}}
        trades[n] = tr
        log(f"[{n}] scored {time.time() - t0:.0f}s")
    for n in names:
        if n == s0:
            continue
        res[n]["vs_s0"] = paired(frames[n], trades[n], f0, trades[s0], bboot, bt["paired"]["slope_B"])
        ref = next((s.get("reference") for s in pr["steps"] if s["name"] == n), None)
        if ref and ref != s0 and ref in frames:
            res[n]["vs_ref"] = paired(frames[n], trades[n], frames[ref], trades[ref], bboot, bt["paired"]["slope_B"])
            res[n]["ref"] = ref
        res[n]["passes_vs_s0"] = passes(res[n]["vs_s0"], pr["keep_rule"])
        log(f"[{n}] paired {time.time() - t0:.0f}s")
    out = {"steps": res, "order": names, "decisions": decide(res, pr), "s0_reproduction": repro(res.get(s0), pr),
           "n_dates": int(f0["climate_date"].nunique()),
           "n_events": int(f0[["event_ticker", "as_of_ts"]].drop_duplicates().shape[0]), "n_rows": int(len(f0)),
           "dates": [str(f0["climate_date"].min()), str(f0["climate_date"].max())],
           "bootstrap": {**bt, "paired_n_blocks": bboot.n_blocks}, "seconds": round(time.time() - t0, 1)}
    return out


def diagnostics(pairs: list[tuple[str, str]], log=print) -> dict:
    """Descriptive paired comparisons outside the pre-registered decisions (same snapshots, same block
    bootstrap); nothing here selects a step."""
    pr = prereg()
    names = sorted({x for pq in pairs for x in pq} | {pr["s0_name"]})
    raw = {n: load_step(n) for n in names}
    frames = common({n: v[0] for n, v in raw.items()})
    f0 = frames[pr["s0_name"]]
    bt = pr["bootstrap"]
    dboot = S.DateBoot(f0["climate_date"], bt["marginal"]["B"], bt["marginal"]["seed"])
    bboot = BlockBoot(f0["climate_date"], bt["paired"]["B"], bt["paired"]["seed"], bt["paired"]["block_days"])
    c1 = score.check_candles(pd.read_parquet(guard.assert_path(CANDLES_PARQUET)), f0)
    res, trades = {}, {}
    for n in names:
        r, tr = score.score_model(frames[n], PCOL, c1, dboot, rules=("taker_all", "taker_ex17", "maker_ex17"))
        res[n] = {"meta": {k: raw[n][1].get(k) for k in ("feature_set", "agnostic", "hurdle_feature_set")},
                  **score.strip_daily(r),
                  "base_ll": {m: float(score.event_ll(frames[n], f"p_{m}").mean()) for m in
                              ("emos_plus", "lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn",
                               "hybrid_stack", "market")}}
        trades[n] = tr
    out = {"steps": res, "pairs": {}}
    for a, b in pairs:
        out["pairs"][f"{a} - {b}"] = paired(frames[a], trades[a], frames[b], trades[b], bboot, bt["paired"]["slope_B"])
        log(f"{a} - {b}: ll {_fmt(out['pairs'][f'{a} - {b}']['event_ll'])}")
    return out


def repro(r: dict | None, pr: dict) -> dict:
    """Is ``s0`` the frozen M3 baseline? Compared at the published rounding."""
    if r is None:
        return {"checked": False}
    got = {"event_dll": round(r["bar1"]["event"]["est"], 4),
           "middle_dll": round(r["bar1"][f"binary|{MIDDLE}"]["est"], 4),
           "middle_gross_edge_c": round(100 * r["taker_ex17"]["middle"]["gross_edge_per_contract"], 2),
           "taker_ex17": round(r["taker_ex17"]["all"]["net"], 2),
           "maker_ex17": round(r["maker_ex17"]["all"]["net"], 2)}
    tgt = pr["s0_targets"]
    return {"checked": True, "got": got, "target": tgt, "match": all(abs(got[k] - tgt[k]) < 1e-9 for k in tgt)}


def bitwise_s0(diag_parquet: str) -> dict:
    """``s0`` probabilities vs the stored M3 development predictions (``data/diagnosis``), every model column."""
    f, _ = load_step(prereg()["s0_name"])
    d = pd.read_parquet(guard.assert_path(diag_parquet))
    guard.assert_frame(d, name="stored M3 development predictions")
    cols = [c for c in d.columns if c.startswith("p_") and c in f.columns]
    j = f[["snapshot_id"] + cols].merge(d[["snapshot_id"] + cols], on="snapshot_id", suffixes=("", "_m3"))
    out = {"rows_s0": int(len(f)), "rows_stored": int(len(d)), "rows_matched": int(len(j)),
           "max_abs_diff": {c: float(np.max(np.abs(j[c].to_numpy() - j[c + "_m3"].to_numpy()))) for c in cols}}
    out["identical"] = bool(len(j) == len(f) == len(d) and all(v == 0.0 for v in out["max_abs_diff"].values()))
    out["summary"] = (f"{out['rows_matched']:,} market snapshots, {len(cols)} probability columns, max |dp| = "
                      f"{max(out['max_abs_diff'].values()):.1e}")
    return out


def _fmt(d, k=4):
    return "n/a" if d is None or d.get("est") is None else f"{d['est']:+.{k}f} [{d['lo']:+.{k}f}, {d['hi']:+.{k}f}]"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sports.v12.analyze")
    p.add_argument("cmd", choices=["ablation", "decide", "bitwise", "diagnostics"])
    p.add_argument("--pairs", nargs="*", default=[], help="A-B ... (diagnostics)")
    p.add_argument("--diag", default=None, help="stored M3 development predictions parquet (bitwise)")
    p.add_argument("--names", nargs="*", default=None)
    p.add_argument("--out", default=str(V12_CACHE / "ablation.json"))
    a = p.parse_args(argv)
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    if a.cmd == "bitwise":
        b = bitwise_s0(a.diag)
        log(json.dumps(b, indent=1))
        (V12_CACHE / "s0_bitwise.json").write_text(json.dumps(b, indent=1) + "\n")
        return 0 if b["identical"] else 1
    if a.cmd == "diagnostics":
        d = diagnostics([tuple(x.split("-", 1)) for x in a.pairs], log=log)
        (V12_CACHE / "diagnostics.json").write_text(json.dumps(d, indent=1, default=str) + "\n")
        return 0
    r = ablation(a.names, log=log)
    for n in r["order"]:
        s = r["steps"][n]
        b1 = s["bar1"]
        line = (f"{n:14s} ll {b1['event']['est']:+.4f} mid {b1[f'binary|{MIDDLE}']['est']:+.4f} "
                f"tkr17 ${s['taker_ex17']['all']['net']:.2f} mkr17 ${s['maker_ex17']['all']['net']:.2f} "
                f"gmid {100 * (s['taker_ex17']['middle'].get('gross_edge_per_contract') or 0):.2f}c")
        if "vs_s0" in s:
            line += f" | vs s0 ll {_fmt(s['vs_s0']['event_ll'])} mid {_fmt(s['vs_s0']['middle_ll'])} pass={s['passes_vs_s0']}"
        log(line)
    log(json.dumps(r["decisions"], indent=1, default=str))
    log(json.dumps(r["s0_reproduction"], default=str))
    with open(a.out, "w") as fh:
        json.dump(r, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return 0


if __name__ == "__main__":
    sys.exit(main())
