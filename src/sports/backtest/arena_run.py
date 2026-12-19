"""Official Milestone-2 arena run: gates G1-G4, walk-forward arena, two-bar scorecard, report.

    python -m sports.arena --db data/sports.duckdb --report reports/milestone-2-hybrid-arena.md

The fold grid comes from the ingested slice (``ingest_meta.slice``). Refuses a
dirty git working tree (G4) unless ``--allow-dirty`` (recorded in the config,
so the run id differs). ``scorecard_runs`` (one row per model) and
``model_predictions`` are written only when every gate passes.

G1 on the real store: copy it, drop decision snapshots after the cutoff, then
randomise or delete every row of all five point-in-time tables with
``available_at_ts`` after the cutoff (3 trials). The digest of the full
feature store, the market microprice, every base model's walk-forward
predictions and the hybrid stack's predictions (all blocks up to the cutoff
date) must be bit-for-bit identical.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from sports.contracts import fees, leakage, oracle
from sports.contracts.schemas import OBS_AVAILABILITY_LAG, POINT_IN_TIME_TABLES, PUBLISH_LAG_SECONDS, ModelPrediction, ScorecardRun
from sports.ingest.store import bulk_insert

from . import arena_score, scorecard
from .arena import ALL_MODELS, PCOL, ArenaConfig, ArenaFolds, load_features, predictions_digest_frame, walk_forward
from .engine import dataset_sha256
from .run import gate_g2, gate_g3

UTC = dt.timezone.utc
REPO = Path(__file__).resolve().parents[3]
RUNG = {"market": 1, "emos_plus": 2, "lgbm_direct": 3, "lgbm_residual": 3, "catboost_residual": 3,
        "mlx_dist_net": 4, "hybrid_stack": 5}
HEADLINE_THRESHOLD = "0.05"
SEED = 20261219


def default_folds(con) -> ArenaFolds:
    sl = json.loads(con.execute("SELECT value FROM ingest_meta WHERE key = 'slice'").fetchone()[0])
    start, end = dt.date.fromisoformat(sl["start"]), dt.date.fromisoformat(sl["end"])
    span = (end - start).days + 1
    # longer slices get a longer warm-up (fixed rule, decided before any result was seen)
    return ArenaFolds(start, end, warmup_days=90 if span >= 600 else 60, meta_warmup_days=56 if span >= 600 else 42)


def leakage_proof(con, cfg: ArenaConfig, cutoff: dt.datetime, trials: int = 3, log=print) -> dict:
    work = leakage._clone(con)
    work.execute("DELETE FROM decision_snapshots WHERE as_of_ts > ?", [cutoff.replace(tzinfo=None)])
    until = cutoff.date()
    t = time.time()

    def fn(c):
        return predictions_digest_frame(c, cfg, until)

    rep = leakage.assert_future_perturbation_invariant(work, fn, cutoff, tables=POINT_IN_TIME_TABLES,
                                                       trials=trials, seed=SEED)
    base = fn(work)
    pred_cols = [PCOL[m] for m in ALL_MODELS]
    return {"cutoff": cutoff.isoformat(), "trials": rep.trials, "digest": rep.baseline_digest,
            "future_rows": rep.future_rows, "past_rows": rep.past_rows, "n_market_snapshots": int(len(base)),
            "n_feature_columns": int(len(base.columns) - len(pred_cols)),
            "predictions_compared": {m: int(base[PCOL[m]].notna().sum()) for m in ALL_MODELS},
            "blocks_compared": len(cfg.folds.blocks(until)),
            "stack_blocks_compared": len([b for b in cfg.folds.blocks(until) if b[0] >= cfg.folds.stack_start]),
            "seconds": round(time.time() - t, 1), "passed": True}


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


def run(db: str, *, allow_dirty: bool, report: str | None, json_out: str | None, B: int = 2000, workers: int = 3,
        leakage_cutoff: dt.datetime | None = None, skip_leakage: bool = False, log=print) -> int:
    t0 = time.time()
    dirty = bool(_git("status", "--porcelain=v1", "--untracked-files=all"))
    if dirty and not allow_dirty:
        raise leakage.DirtyWorkingTreeError("working tree is dirty; commit first or pass --allow-dirty")
    con = duckdb.connect(db)
    folds = default_folds(con)
    cfg = ArenaConfig(folds=folds, workers=workers)
    cutoff = leakage_cutoff or dt.datetime.combine(folds.stack_start + dt.timedelta(days=10), dt.time(23),
                                                   tzinfo=UTC)
    log(f"folds {folds.to_dict()}")
    ds = dataset_sha256(con)
    sizes = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in
             ("kalshi_markets", "kalshi_candles", "asos_observations", "cli_reports", "dsm_reports",
              "nwp_point_forecasts", "settlement_labels", "settlement_exceptions", "decision_snapshots")}
    sizes["event_snapshots"] = con.execute("SELECT count(*) FROM (SELECT DISTINCT event_ticker, as_of_ts "
                                           "FROM decision_snapshots)").fetchone()[0]
    sizes["city_days"] = con.execute("SELECT count(*) FROM settlement_labels").fetchone()[0]
    nwp_by = con.execute("SELECT source || CASE WHEN member = 'det' THEN '' ELSE '_' || member END, count(*) "
                         "FROM nwp_point_forecasts GROUP BY 1 ORDER BY 1").fetchall()
    sizes["nwp_rows_by_source"] = {k: v for k, v in nwp_by}
    ingest_summary = con.execute("SELECT value FROM ingest_meta WHERE key = 'ingest_throughput'").fetchone()
    scoring = {"log_loss_eps": scorecard.DEFAULT_EPS, "ece_bins": scorecard.DEFAULT_ECE_BINS, "ece_binning": "equal_mass",
               "bootstrap_B": B, "bootstrap_seed": SEED, "bootstrap_cluster": "climate_date",
               "label": "first non-preliminary CLI MAXIMUM (SPEC 4.7)",
               "evaluation_set": "event snapshots in [stack_start, end] with oracle auto-pass, label, market covered, "
                                 "every arena model predicted, exactly one winning bracket"}
    bar2_cfg = {"thresholds": list(arena_score.THRESHOLDS), "headline_threshold": HEADLINE_THRESHOLD,
                "fee_unit_default": str(fees.DEFAULT_FEE_UNIT), "fee_unit_sensitivity": str(fees.CENTICENT),
                "fill": "taker at candle close: YES at yes_ask, NO at 1 - yes_bid",
                "preregistered": arena_score.PREREGISTERED.to_dict(), "grid_size": len(arena_score.GRID),
                "maker": "secondary diagnostic: midpoint fill, zero fee, two-sided quotes only"}
    base_cfg = {"arena": cfg.to_dict(), "scoring": scoring, "bar2": bar2_cfg, "dirty_worktree": dirty,
                "leakage_cutoff": cutoff.isoformat(), "workers": workers,
                "obs_availability_lag_s": {k: int(v.total_seconds()) for k, v in OBS_AVAILABILITY_LAG.items()},
                "nwp_publish_lag_s": PUBLISH_LAG_SECONDS}

    gates: dict = {}
    g2 = gate_g2(con)
    gates["G2_oracle"] = {"rule": oracle.ORACLE_GATE_RULE, "passed": g2.passed, "comparable": g2.comparable,
                          "first_final": f"{g2.first_final_matches}/{g2.comparable}",
                          "pre_settlement": f"{g2.pre_settlement_matches}/{g2.comparable}",
                          "exceptions_expected": g2.exceptions_expected, "exceptions_recorded": g2.exceptions_recorded,
                          "reasons": list(g2.reasons)}
    log(f"G2 {gates['G2_oracle']}")
    gates["G3_invariants"] = gate_g3()
    log(f"G3 {gates['G3_invariants']}")
    if skip_leakage:
        gates["G1_leakage"] = {"passed": False, "error": "skipped (--skip-leakage)"}
    else:
        try:
            gates["G1_leakage"] = leakage_proof(con, cfg, cutoff, log=log)
        except leakage.FutureLeakageError as e:
            gates["G1_leakage"] = {"passed": False, "error": str(e)}
    log(f"G1 {gates['G1_leakage']}")
    gates["G4_provenance"] = {"passed": not dirty, "dirty_worktree": dirty}

    t = time.time()
    frame = load_features(con, cfg)
    log(f"features {frame.shape} {time.time() - t:.1f}s")
    preds, diag = walk_forward(con, frame, cfg, log=log)
    models = {m: PCOL[m] for m in ALL_MODELS}
    f, coverage = arena_score.eval_frame(con, frame, preds, models, folds.stack_start, folds.end,
                                         cfg.market.max_quote_age_min)
    log(f"coverage {coverage}")
    t = time.time()
    b1 = scorecard.bar1(f, models, baseline="market", B=B, seed=SEED)
    log(f"bar1 {time.time() - t:.1f}s")
    t = time.time()
    b2 = arena_score.bar2(f, {m: c for m, c in models.items() if m != "market"}, B=B, seed=SEED)
    log(f"bar2 {time.time() - t:.1f}s")
    blk = diag["blocks"]
    rounds = {m: [b[m].get("rounds") for b in blk if m in b] for m in ("lgbm_direct", "lgbm_residual",
                                                                       "catboost_residual", "mlx_dist_net")}
    fold_diag = {"n_blocks": len(blk), "n_stack_blocks": len(diag["stack"]), "walk_forward_seconds": diag["seconds"],
                 "first": {k: v for k, v in blk[0].items()} if blk else None,
                 "last": {k: v for k, v in blk[-1].items()} if blk else None,
                 "emos_converged_blocks": sum(1 for b in blk if b.get("emos_plus", {}).get("converged")),
                 "emos_termination": {m: sum(1 for b in blk if b.get("emos_plus", {}).get("message") == m)
                                      for m in sorted({b.get("emos_plus", {}).get("message", "") for b in blk})},
                 "emos_iterations_median": float(np.median([b["emos_plus"]["nit"] for b in blk if "emos_plus" in b]))
                 if blk else None,
                 "rounds_median": {m: float(np.median([r for r in v if r is not None])) if v else None
                                   for m, v in rounds.items()},
                 "stack_weights_last": diag["stack"][-1]["weights"] if diag["stack"] else None,
                 "stack_weights_first": diag["stack"][0]["weights"] if diag["stack"] else None,
                 "max_train_date_check": all(b["train_max_climate_date"] < b["block_start"] for b in blk)}
    details = {"coverage": coverage, "bar1": b1, "bar2": b2, "gates": gates, "folds": fold_diag,
               "dataset": sizes, "ingest_throughput": json.loads(ingest_summary[0]) if ingest_summary else None}
    all_pass = all(g.get("passed") for g in gates.values())
    git_sha = _git("rev-parse", "HEAD")
    fold_spec = folds.to_dict()
    written = []
    if all_pass:
        now = dt.datetime.now(UTC).replace(microsecond=0)
        fold_json = leakage.canonical_json(fold_spec)
        ov = b1["overall"]
        for name in ALL_MODELS:
            col, rung = PCOL[name], RUNG[name]
            config = {**base_cfg, "model_name": name, "baseline_rung": rung}
            prov = leakage.compute_run_provenance(REPO, dataset_sha256=ds, fold_spec=fold_spec, config=config)
            flat = b2["models"].get(name, {}).get("flat", {}).get(HEADLINE_THRESHOLD, {}).get("whole_cent")
            row = ScorecardRun(
                run_id=prov.run_id, git_sha=prov.git_sha, dataset_sha256=ds, fold_spec_sha256=prov.fold_spec_sha256,
                config_sha256=prov.config_sha256, created_at=now, model_name=name, baseline_rung=rung,
                n_events=ov["n_event_snapshots"], n_markets=ov["n_market_snapshots"],
                brier=ov[name]["brier"], log_loss=ov[name]["log_loss"], crps=ov[name]["crps"],
                ece_debiased=ov[name]["ece_debiased"], market_brier=ov["market"]["brier"],
                market_log_loss=ov["market"]["log_loss"], market_crps=ov["market"]["crps"],
                market_ece_debiased=ov["market"]["ece_debiased"],
                n_trades=flat["n_trades"] if flat else 0, fees_dollars=Decimal(flat["fees"]) if flat else Decimal(0),
                net_pnl_dollars=Decimal(flat["net_pnl"]) if flat else Decimal(0),
                fold_spec_json=fold_json, config_json=leakage.canonical_json(config),
                details_json=leakage.canonical_json({**details, "model_name": name}),
            )
            con.execute("DELETE FROM model_predictions WHERE run_id = ?", [prov.run_id])
            con.execute("DELETE FROM scorecard_runs WHERE run_id = ?", [prov.run_id])
            preds_rows = [ModelPrediction(run_id=prov.run_id, snapshot_id=s, market_ticker=mt, model_name=name,
                                          baseline_rung=rung, p_yes=float(min(max(p, 0.0), 1.0)))
                          for s, mt, p in zip(f["snapshot_id"], f["market_ticker"], f[col])]
            bulk_insert(con, "model_predictions", preds_rows)
            bulk_insert(con, "scorecard_runs", [row])
            written.append({"model": name, "run_id": prov.run_id, "predictions": len(preds_rows)})
    con.close()
    out = {"git_sha": git_sha, "dataset_sha256": ds, "fold_spec": fold_spec, "config": base_cfg, "gates": gates,
           "all_gates_passed": all_pass, "written": written, **details, "seconds": round(time.time() - t0, 1),
           "machine": {"platform": sys.platform, "cpu_count": os.cpu_count()}}
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
    if report:
        from .arena_report import render

        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(render(out))
    log(json.dumps({"all_gates_passed": all_pass, "written": written, "seconds": out["seconds"]}, default=str))
    return 0 if all_pass else 2
