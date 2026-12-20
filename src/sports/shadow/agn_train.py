"""Offline tooling of the city-agnostic challenger model (never imported by the live daemon).

* ``train``: the dev-only ``d1_m3_agn`` artifact (``train.parquet``, ``stack.pkl``, ``manifest.json``) under
  ``<data root>/shadow_l2_m3_compA/model/``; see ``agn_runtime`` for what it reproduces.
* ``skew``: live-path vs backtest features on development snapshots.

    SPORTS_DATA_DIR=<main checkout>/data python -m sports.shadow.agn_train train \\
        --frame <v1.2 frame_fixed25m.parquet> --oof-check <v1.2 steps/d1_m3_agn.parquet>
    SPORTS_DATA_DIR=<main checkout>/data python -m sports.shadow.agn_train skew --case KXHIGHNY 2026-07-14 10 ...
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import pickle
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .agn_runtime import LiveAgnStack, StationHistory, agn_config, build_agn_live_frame
from .compa_config import D1_MODEL_CONFIG_SHA256, assert_challenger_path, data_root
from .stack_runtime import STACK_COLS, _sha

log = logging.getLogger("sports.shadow.agn")
UTC = dt.timezone.utc


def _v12_columns() -> list[str]:
    from sports.features.v12_names import V12_BRACKET_COLUMNS, V12_EVENT_COLUMNS

    return list(V12_EVENT_COLUMNS) + list(V12_BRACKET_COLUMNS)


# --------------------------------------------------------------------------
# training artifact (development data only)
# --------------------------------------------------------------------------
def train_agn_artifact(db: str, frame_parquet: str, out_dir: str, *, workers: int = 3,
                       oof_check: str | None = None) -> dict:
    from sports.backtest import holdout, m3_run
    from sports.backtest.arena import KEY, _with_y, block_labels
    from sports.backtest.arena3 import apply_aci, walk_forward3
    from sports.backtest.engine import assert_embargo
    from sports.models.stack import HybridStack
    from sports.v12 import guard as g12
    from sports.v12.run import filtered_dev_store

    t0 = time.time()
    out = assert_challenger_path(Path(out_dir) / "manifest.json").parent
    out.mkdir(parents=True, exist_ok=True)
    W = holdout.HOLDOUT_START
    cfg = agn_config(workers=workers)
    sha = m3_run.model_config_sha(cfg)
    if sha != D1_MODEL_CONFIG_SHA256:
        raise RuntimeError(f"model config hash {sha} != d1_m3_agn {D1_MODEL_CONFIG_SHA256}")
    p_db = g12.assert_path(db)
    if "shadow" in p_db.name.lower():
        raise RuntimeError("refusing to train from a shadow store")
    src = duckdb.connect(str(p_db), read_only=True)
    try:
        dev = filtered_dev_store(src)
    finally:
        src.close()
    store_max = holdout.assert_dev_store(dev)
    log.info("dev store ready (%.0fs): %s", time.time() - t0, store_max)
    frame = pd.read_parquet(g12.assert_path(frame_parquet))
    frame["climate_date"] = pd.to_datetime(frame["climate_date"]).dt.date
    g12.assert_frame(frame, name="d1 training frame")
    assert frame["climate_date"].max() <= holdout.DEV_END
    frame_sha = _sha(Path(frame_parquet))
    frame = frame.drop(columns=[c for c in _v12_columns() if c in frame.columns])
    log.info("feature frame %d rows x %d columns (v1.2 signal columns dropped) (%.0fs)", len(frame), frame.shape[1],
             time.time() - t0)
    oof, diag = walk_forward3(dev, frame, cfg, log=lambda *a: log.info(" ".join(map(str, a))))
    log.info("walk-forward done (%.0fs)", time.time() - t0)
    folds = cfg.folds
    blocks = folds.blocks()
    labels_at = {w: block_labels(dev, w) for w, _ in blocks}
    labels_at[W] = block_labels(dev, W)
    boundary = W - dt.timedelta(days=folds.embargo_days)
    cols = ["snapshot_id", "climate_date", "station_id", "event_ticker", "as_of_ts", "local_hour", "bracket_lo",
            "bracket_hi", "p_market"]
    base_cols = [c for c in oof.columns if c.startswith("p_") and c not in ("p_hybrid_stack",)]
    o = frame[cols].merge(oof[["snapshot_id"] + base_cols], on="snapshot_id", how="inner").reset_index(drop=True)
    o = o.rename(columns={"p_hurdle_bqn": "p_hurdle_bqn_aci"})
    o["p_hurdle_bqn"], taus = apply_aci(o, labels_at, blocks + [(W, W + dt.timedelta(days=6))], cfg)
    if not np.allclose(o["p_hurdle_bqn"].to_numpy(), o["p_hurdle_bqn_aci"].to_numpy(), equal_nan=True):
        raise RuntimeError("ACI replay does not reproduce the walk-forward hurdle outputs")
    tau_w = taus[-1]["tau"]
    tr = _with_y(o[(o["climate_date"] < boundary) & (o["climate_date"] >= folds.base_start)], labels_at[W])
    assert_embargo(tr["climate_date"], W, folds.embargo_days)
    st = HybridStack(STACK_COLS, cfg.stack).fit(tr)
    if not st.fitted:
        raise RuntimeError("frozen stack did not fit")
    train = _with_y(frame[frame["climate_date"] < boundary], labels_at[W])
    assert_embargo(train["climate_date"], W, folds.embargo_days)
    assert train["climate_date"].max() <= holdout.DEV_END
    check = None
    if oof_check and Path(oof_check).exists():  # the published v1.2 d1_m3_agn step (development only)
        want = [c for c in STACK_COLS if c != "p_market"] + ["p_hybrid_stack"]
        ref = pd.read_parquet(g12.assert_path(oof_check), columns=["snapshot_id"] + want)
        mine = o[["snapshot_id"] + [c for c in want if c != "p_hybrid_stack"]].merge(
            oof[["snapshot_id", "p_hybrid_stack"]], on="snapshot_id")
        m = ref.merge(mine, on="snapshot_id", suffixes=("_ref", ""))
        check = {"rows": int(len(m)), "max_abs_diff": {c: float(np.nanmax(np.abs(m[c] - m[c + "_ref"]))) for c in want},
                 "nan_mismatch": {c: int((m[c].isna() != m[c + "_ref"].isna()).sum()) for c in want}}
        log.info("OOF reproduction vs %s: %s", oof_check, check)
    train.to_parquet(out / "train.parquet", index=False)
    with open(out / "stack.pkl", "wb") as fh:
        pickle.dump(st, fh)
    man = {
        "model": "m3_agn_hybrid_stack", "step": "d1_m3_agn", "feature_set": "m3+agn", "model_config_sha256": sha,
        "frozen_block_start": W.isoformat(), "train_end": str(train["climate_date"].max()),
        "train_rows": int(len(train)), "train_events": int(train[KEY].drop_duplicates().shape[0]),
        "stack_train_events": st.n_events, "stack_weights": st.weights(), "aci_tau": tau_w,
        "dev_store_max": store_max, "frame_sha256": frame_sha, "oof_reproduction": check,
        "train_sha256": _sha(out / "train.parquet"), "stack_sha256": _sha(out / "stack.pkl"),
        "built_utc": dt.datetime.now(UTC).isoformat(), "seconds": round(time.time() - t0, 1),
        "walk_forward_seconds": diag.get("seconds"),
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    log.info("artifact written to %s (%.0fs)", out, time.time() - t0)
    return man


# --------------------------------------------------------------------------
# live path vs backtest features (development dates only)
# --------------------------------------------------------------------------
def agn_skew_check(model_dir: str, cases: list[tuple[str, str, int]], *, tol: float = 1e-6) -> dict:
    """Each case (series, climate date, local hour) is rebuilt through ``build_agn_live_frame`` (historical tier,
    the same collectors) and compared with the frozen training rows of the same snapshot on every model input of
    the ``m3+agn`` feature set (NaN pattern included), then on the stack probability from both frames."""
    from zoneinfo import ZoneInfo

    from sports.contracts.schemas import STATIONS
    from sports.features.store import FEATURE_SETS

    d = Path(model_dir)
    man = json.loads((d / "manifest.json").read_text())
    root = d.parent
    hist = StationHistory(root / "history")
    ls = LiveAgnStack(d, man, cache_root=root / "cache" / "skew", history=hist, fit_now=True)
    train = pd.read_parquet(d / "train.parquet")
    train["climate_date"] = pd.to_datetime(train["climate_date"]).dt.date
    fs = FEATURE_SETS["m3+agn"]
    inputs = sorted(set(fs["event"]) | set(fs["bracket"]) | set(fs.get("bracket_extra", [])))
    out = []
    for series, day, hour in cases:
        D = dt.date.fromisoformat(day)
        if D > dt.date(2026, 8, 19):
            raise ValueError("skew cases must be development dates in the training frame")
        ev = f"{series}-{D:%y}{D.strftime('%b').upper()}{D:%d}"
        a = dt.datetime.combine(D, dt.time(hour), tzinfo=ZoneInfo(STATIONS[series].iana_tz)).astimezone(UTC)
        ref = train[(train["event_ticker"] == ev) & (pd.to_datetime(train["as_of_ts"]) == pd.Timestamp(a.replace(tzinfo=None)))]
        live, meta = build_agn_live_frame(series, ev, D, a, cfg=ls.cfg, cache=ls.anchor_cache(ev, a), history=hist,
                                          tier="historical")
        r = ref.set_index("snapshot_id").sort_index()
        lv = live.set_index("snapshot_id").sort_index()
        common = [c for c in lv.columns if c in r.columns and pd.api.types.is_numeric_dtype(lv[c])
                  and pd.api.types.is_numeric_dtype(r[c])]
        bad, bad_inputs = {}, {}
        for c in common:
            x, y = lv[c].astype("float64"), r[c].reindex(lv.index).astype("float64")
            nan_mismatch = int((x.isna() != y.isna()).sum())
            diff = float(np.nanmax(np.abs(x - y))) if (x.notna() & y.notna()).any() else 0.0
            if nan_mismatch or diff > tol:
                bad[c] = {"max_abs_diff": diff, "nan_mismatch": nan_mismatch}
                if c in inputs:
                    bad_inputs[c] = bad[c]
        missing_inputs = [c for c in inputs if c not in lv.columns]
        p_live = ls.predict_frame(lv.reset_index())
        p_ref = ls.predict_frame(r.reset_index())
        rec = {"event": ev, "hour": hour, "rows_live": int(len(lv)), "rows_ref": int(len(r)),
               "same_snapshots": sorted(lv.index) == sorted(r.index), "columns_compared": len(common),
               "model_inputs": len(inputs), "model_inputs_missing": missing_inputs,
               "model_inputs_differing": bad_inputs, "other_columns_differing": sorted(set(bad) - set(bad_inputs)),
               "stack_p_max_abs_diff": float(np.nanmax(np.abs(p_live - p_ref))),
               "store": {k: meta.get(k) for k in ("kalshi", "obs", "obs_history", "dsm", "cli", "nwp")}}
        log.info("agn skew %s %02d: %s", ev, hour, json.dumps(rec, default=str))
        out.append(rec)
    return {"cases": out}


def main(argv: list[str] | None = None) -> int:
    root = data_root()
    ap = argparse.ArgumentParser(prog="python -m sports.shadow.agn_train")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--db", default=str(root / "sports.duckdb"))
    t.add_argument("--frame", required=True, help="cached v1.2 development frame (frame_fixed25m.parquet)")
    t.add_argument("--out", default=str(root / "shadow_l2_m3_compA" / "model"))
    t.add_argument("--workers", type=int, default=3)
    t.add_argument("--oof-check", default=None, help="published v1.2 step steps/d1_m3_agn.parquet")
    k = sub.add_parser("skew")
    k.add_argument("--model-dir", default=str(root / "shadow_l2_m3_compA" / "model"))
    k.add_argument("--case", nargs=3, action="append", metavar=("SERIES", "DATE", "HOUR"), required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.cmd == "skew":
        res = agn_skew_check(a.model_dir, [(s_, d_, int(h_)) for s_, d_, h_ in a.case])
        print(json.dumps(res, indent=1, default=str))
        return 0
    man = train_agn_artifact(a.db, a.frame, a.out, workers=a.workers, oof_check=a.oof_check)
    print(json.dumps({k: man[k] for k in ("train_end", "train_rows", "stack_train_events", "aci_tau", "oof_reproduction",
                                          "seconds")}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
