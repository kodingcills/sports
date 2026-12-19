"""Official backtest run: gates G1-G4, walk-forward scoring, provenance, report.

    python -m sports.backtest --db data/sports.duckdb --report reports/milestone-1-emos.md

Refuses a dirty git working tree (G4) unless ``--allow-dirty`` is passed, in
which case the config records ``dirty_worktree: true`` (so the run id differs
from any clean run). Results go to ``scorecard_runs`` (one row per model,
run id = provenance hash) and ``model_predictions`` only if every gate passes.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from sports.contracts import fees, leakage, oracle
from sports.contracts.schemas import AUTO_PASS_STATUSES, POINT_IN_TIME_TABLES, ModelPrediction, ScorecardRun
from sports.ingest.store import bulk_insert

from . import scorecard
from .engine import BacktestConfig, dataset_sha256, predictions_digest, run_backtest

UTC = dt.timezone.utc
REPO = Path(__file__).resolve().parents[3]
MODELS = {"market_microprice": ("p_market", 1), "emos_normal_already_set": ("p_emos", 2)}
ABLATION = ("emos_p_already_set_0", "p_emos_p0")
HEADLINE_THRESHOLD = 0.05
THRESHOLDS = (0.02, 0.05, 0.08)
LEAKAGE_CUTOFF = dt.datetime(2026, 10, 23, 23, 0, tzinfo=UTC)


def gate_g2(con) -> oracle.OracleGateResult:
    counts = dict(con.execute("SELECT oracle_status, count(*) FROM settlement_labels GROUP BY 1").fetchall())
    n_exc = con.execute("SELECT count(*) FROM settlement_exceptions").fetchone()[0]
    return oracle.evaluate_oracle_gate(counts, n_exc)


def gate_g3() -> dict:
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "tests/test_bracket_math.py", "tests/test_kalshi_contracts.py"],
                       cwd=REPO, capture_output=True, text=True)
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    return {"passed": r.returncode == 0, "summary": tail, "seconds": round(time.time() - t, 1)}


def leakage_proof(con, cfg: BacktestConfig, cutoff: dt.datetime, trials: int = 3) -> dict:
    """G1 on the real store: perturb/delete every point-in-time row with available_at_ts > cutoff."""
    work = leakage._clone(con)
    work.execute("DELETE FROM decision_snapshots WHERE as_of_ts > ?", [cutoff.replace(tzinfo=None)])
    dates = [d for d in cfg.folds.eval_dates() if d <= cutoff.date()]

    def fn(c):
        return predictions_digest(c, cfg, dates)

    rep = leakage.assert_future_perturbation_invariant(work, fn, cutoff, tables=POINT_IN_TIME_TABLES,
                                                       trials=trials, seed=20261219)
    base = fn(work)
    return {"cutoff": cutoff.isoformat(), "eval_dates": [d.isoformat() for d in dates], "trials": rep.trials,
            "digest": rep.baseline_digest, "future_rows": rep.future_rows, "past_rows": rep.past_rows,
            "n_snapshots": int(len(base)), "n_emos_predictions": int(base["p_emos"].notna().sum()), "passed": True}


def build_eval_frame(res: dict, cfg: BacktestConfig) -> tuple[pd.DataFrame, dict]:
    f = res["frame"].copy()
    f["bracket_order"] = f.groupby(["event_ticker", "as_of_ts"])["bracket_lo"].rank(method="first", na_option="top")
    lab = f["label_f"]
    lo = f["bracket_lo"].astype("float64").fillna(-np.inf)
    hi = f["bracket_hi"].astype("float64").fillna(np.inf)
    f["y"] = ((lab >= lo) & (lab <= hi)).astype("int64").where(lab.notna())
    f["quote_fresh"] = (f["quote_age_min"].notna() & (f["quote_age_min"] <= cfg.market.max_quote_age_min)
                        & f["yes_bid_str"].notna() & f["yes_ask_str"].notna())
    g = f.groupby(["event_ticker", "as_of_ts"])
    ev = pd.DataFrame({
        "auto_pass": g["oracle_status"].first().isin(AUTO_PASS_STATUSES),
        "label": g["label_f"].first().notna(),
        "market": g["event_covered"].first().fillna(False).astype(bool),
        "emos": g["p_emos"].apply(lambda s: bool(s.notna().all())),
        "one_y": g["y"].apply(lambda s: s.notna().all() and s.sum() == 1),
        "n_one_sided": g["event_n_one_sided"].first(),
    })
    ev["common"] = ev["auto_pass"] & ev["label"] & ev["market"] & ev["emos"] & ev["one_y"]
    cov = {
        "event_snapshots_in_eval_window": int(len(ev)),
        "market_covered": int(ev["market"].sum()),
        "emos_predicted": int(ev["emos"].sum()),
        "oracle_auto_pass": int(ev["auto_pass"].sum()),
        "common_evaluation_set": int(ev["common"].sum()),
        "common_with_any_one_sided_bracket": int((ev["common"] & (ev["n_one_sided"] > 0)).sum()),
        "market_snapshots_in_eval_window": int(len(f)),
        "market_snapshots_two_sided_fresh": int(f["two_sided"].fillna(False).sum()),
    }
    keep = ev.index[ev["common"]]
    f = f.set_index(["event_ticker", "as_of_ts"]).loc[keep].reset_index()
    mism = f[(f["y"] == 1) != (f["result"] == "yes")]
    cov["label_vs_kalshi_result_disagreements_in_common_set"] = int(len(mism))
    return f.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True), cov


def run(db: str, *, allow_dirty: bool, report: str | None, json_out: str | None,
        leakage_cutoff: dt.datetime = LEAKAGE_CUTOFF, B: int = 2000) -> int:
    t0 = time.time()
    cfg = BacktestConfig()
    dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain=v1", "--untracked-files=all"],
                                capture_output=True, text=True, check=True).stdout.strip())
    if dirty and not allow_dirty:
        raise leakage.DirtyWorkingTreeError("working tree is dirty; commit first or pass --allow-dirty")
    con = duckdb.connect(db)
    ds = dataset_sha256(con)
    fold_spec = cfg.folds.to_dict()
    scoring = {"log_loss_eps": scorecard.DEFAULT_EPS, "ece_bins": scorecard.DEFAULT_ECE_BINS,
               "ece_binning": "equal_mass", "bootstrap_B": B, "bootstrap_seed": 20261219,
               "bootstrap_cluster": "climate_date", "label": "first non-preliminary CLI MAXIMUM (SPEC 4.7)",
               "evaluation_set": "event snapshots with oracle auto-pass, market covered, EMOS predicted"}
    bar2_cfg = {"thresholds": list(THRESHOLDS), "headline_threshold": HEADLINE_THRESHOLD, "contracts": 1,
                "fee_unit_default": str(fees.DEFAULT_FEE_UNIT), "fee_unit_sensitivity": str(fees.CENTICENT),
                "fill": "taker at candle close: YES at yes_ask, NO at 1 - yes_bid"}
    base_cfg = {"emos": cfg.emos.to_dict(), "market": cfg.market.to_dict(), "scoring": scoring, "bar2": bar2_cfg,
                "dirty_worktree": dirty, "leakage_cutoff": leakage_cutoff.isoformat()}

    gates = {}
    g2 = gate_g2(con)
    gates["G2_oracle"] = {"rule": oracle.ORACLE_GATE_RULE, "passed": g2.passed, "comparable": g2.comparable,
                          "first_final": f"{g2.first_final_matches}/{g2.comparable}",
                          "pre_settlement": f"{g2.pre_settlement_matches}/{g2.comparable}",
                          "exceptions_expected": g2.exceptions_expected, "exceptions_recorded": g2.exceptions_recorded,
                          "reasons": list(g2.reasons)}
    gates["G3_invariants"] = gate_g3()
    try:
        gates["G1_leakage"] = leakage_proof(con, cfg, leakage_cutoff)
    except leakage.FutureLeakageError as e:
        gates["G1_leakage"] = {"passed": False, "error": str(e)}
    gates["G4_provenance"] = {"passed": not dirty, "dirty_worktree": dirty}

    res = run_backtest(con, cfg)
    frame, coverage = build_eval_frame(res, cfg)
    models = {name: col for name, (col, _) in MODELS.items()}
    models[ABLATION[0]] = ABLATION[1]
    b1 = scorecard.bar1(frame, models, baseline="market_microprice", B=B)
    b2 = scorecard.bar2(frame, "p_emos", THRESHOLDS, B=B)
    quote_age = frame["quote_age_min"].describe(percentiles=[0.5, 0.9, 0.99]).to_dict()
    folds = res["folds"]
    details = {"coverage": coverage, "bar1": b1, "bar2": b2, "gates": gates, "quote_age_min": quote_age,
               "folds": {"n": len(folds), "first": folds[0] if folds else None, "last": folds[-1] if folds else None,
                         "all_converged": all(f["converged"] for f in folds),
                         "labels_below_running_max_max": max((f["labels_below_running_max"] for f in folds), default=0)}}
    all_pass = all(g.get("passed") for g in gates.values())
    git_sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
    written = []
    if all_pass:
        now = dt.datetime.now(UTC).replace(microsecond=0)
        fold_json = leakage.canonical_json(fold_spec)
        for name, (col, rung) in MODELS.items():
            config = {**base_cfg, "model_name": name, "baseline_rung": rung}
            cfg_json = leakage.canonical_json(config)
            if dirty:
                fold_h = hashlib.sha256(fold_json.encode()).hexdigest()
                cfg_h = hashlib.sha256(cfg_json.encode()).hexdigest()
                run_id = hashlib.sha256(leakage.canonical_json({"git_sha": git_sha, "dataset_sha256": ds,
                                                                "fold_spec_sha256": fold_h,
                                                                "config_sha256": cfg_h}).encode()).hexdigest()
                prov = leakage.RunProvenance(run_id, git_sha, ds, fold_h, cfg_h)
            else:
                prov = leakage.compute_run_provenance(REPO, dataset_sha256=ds, fold_spec=fold_spec, config=config)
            ov = b1["overall"]
            pnl = b2[f"{HEADLINE_THRESHOLD:.2f}"]["whole_cent"] if rung == 2 else None
            details_json = leakage.canonical_json({**details, "model_name": name})
            row = ScorecardRun(
                run_id=prov.run_id, git_sha=prov.git_sha, dataset_sha256=ds, fold_spec_sha256=prov.fold_spec_sha256,
                config_sha256=prov.config_sha256, created_at=now, model_name=name, baseline_rung=rung,
                n_events=ov["n_event_snapshots"], n_markets=ov["n_market_snapshots"],
                brier=ov[name]["brier"], log_loss=ov[name]["log_loss"], crps=ov[name]["crps"],
                ece_debiased=ov[name]["ece_debiased"], market_brier=ov["market_microprice"]["brier"],
                market_log_loss=ov["market_microprice"]["log_loss"], market_crps=ov["market_microprice"]["crps"],
                market_ece_debiased=ov["market_microprice"]["ece_debiased"],
                n_trades=pnl["n_trades"] if pnl else 0, fees_dollars=Decimal(pnl["fees"]) if pnl else Decimal(0),
                net_pnl_dollars=Decimal(pnl["net_pnl"]) if pnl else Decimal(0),
                fold_spec_json=fold_json, config_json=cfg_json, details_json=details_json,
            )
            con.execute("DELETE FROM model_predictions WHERE run_id = ?", [prov.run_id])
            con.execute("DELETE FROM scorecard_runs WHERE run_id = ?", [prov.run_id])
            preds = []
            for r in frame.itertuples(index=False):
                pv = float(getattr(r, col))
                if rung == 1:
                    preds.append(ModelPrediction(run_id=prov.run_id, snapshot_id=r.snapshot_id,
                                                 market_ticker=r.market_ticker, model_name=name, baseline_rung=1,
                                                 p_yes=pv))
                else:
                    preds.append(ModelPrediction(
                        run_id=prov.run_id, snapshot_id=r.snapshot_id, market_ticker=r.market_ticker,
                        model_name=name, baseline_rung=2, p_yes=pv, family="normal", loc_f=float(r.mu_f),
                        scale_f=float(r.sigma_f), censor_mode="hard" if pd.notna(r.running_max_f) else None,
                        p_already_set=float(r.p_already_set)))
            bulk_insert(con, "model_predictions", preds)
            bulk_insert(con, "scorecard_runs", [row])
            written.append({"model": name, "run_id": prov.run_id, "predictions": len(preds)})
    con.close()
    out = {"git_sha": git_sha, "dataset_sha256": ds, "fold_spec": fold_spec, "config": base_cfg, "gates": gates,
           "all_gates_passed": all_pass, "written": written, **details, "seconds": round(time.time() - t0, 1)}
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
    if report:
        from .report import render

        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(render(out))
    print(json.dumps({"all_gates_passed": all_pass, "written": written, "gates": gates,
                      "overall": b1["overall"], "seconds": out["seconds"]}, indent=1, default=str))
    return 0 if all_pass else 2
