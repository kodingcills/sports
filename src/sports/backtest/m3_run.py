"""Milestone-3 runners: development (climate dates <= 2026-08-20 only) and the frozen-holdout evaluation.

    python -m sports.m3 dev --db data/sports.duckdb --json data/m3_dev.json --frozen configs/m3_frozen.json
    python -m sports.m3 holdout --db data/sports.duckdb --report reports/milestone-3-alpha-and-shadow.md \\
        --json data/m3_holdout.json

Variants (every one is a full walk-forward of every model): spine ``fixed`` (06/10/14/17 local) or
``event`` (1-3 min after an information arrival, ``ingest.events``) x HFMETAR availability lag ``25m``
(Milestone-3 primary, above the 23.8-min worst IEM latency) or ``15m`` (Milestone-2 near-live value).

``dev`` opens only ``holdout.make_dev_store`` (no row available after 2026-08-21 04:00 UTC, no market,
label or snapshot after 2026-08-20), scores the development window, picks each model's flat edge
threshold per variant (best development net P&L, >= 30 trades), counts every evaluated strategy
configuration (deflated-Sharpe trials) and writes the frozen configuration.

``holdout`` refuses a dirty tree, a frozen configuration whose model hash differs from the code, or a
ledger entry (the holdout is scored exactly once). It runs G1 (real store, all M3 inputs, both spines,
every model), G2, G3, G4, then every variant's walk-forward over the full store with the stack frozen
at the holdout boundary, and scores 2026-08-21..2026-12-18.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from sports.contracts import leakage, oracle
from sports.contracts.schemas import (M2_OBS_AVAILABILITY_LAG, OBS_AVAILABILITY_LAG, POINT_IN_TIME_TABLES,
                                      PUBLISH_LAG_SECONDS)
from sports.ingest import events

from . import arena_score, dsr, holdout, m3_score, scorecard
from .arena import ArenaFolds
from .arena3 import ENSEMBLE_SPREAD_MODELS, M3_ALL, M3_PCOL, Arena3Config, digest_frame3, load_features3, walk_forward3
from .engine import dataset_sha256
from .kelly import KellyConfig
from .run import gate_g2, gate_g3

UTC = dt.timezone.utc
REPO = Path(__file__).resolve().parents[3]
SEED = 20261219
SERIES = ["KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA", "KXHIGHAUS", "KXHIGHDEN"]
DATA_START = dt.date(2024, 12, 19)
# 92-day warm-up: the weekly block grid (anchored at data_start + warm-up) then starts a block exactly on
# 2026-08-21, so no block straddles the development / holdout boundary (fixed before any M3 result).
WARMUP_DAYS = 92
META_WARMUP_DAYS = 56
VARIANTS = (("fixed", "25m"), ("event", "25m"), ("fixed", "15m"), ("event", "15m"))
LAGS = {"25m": OBS_AVAILABILITY_LAG, "15m": M2_OBS_AVAILABILITY_LAG}
PRIMARY = {"spine": "fixed", "lag": "25m", "model": "hybrid_stack", "sizing": "flat 1 contract"}
MIN_SELECT_TRADES = 30
# Strategy configurations evaluated before Milestone 3 (deflated-Sharpe trial count): Milestone 1, EMOS
# x 3 flat thresholds; Milestone 2, 6 models x (4 flat thresholds + 1 pre-registered selective + 168-point
# validation grid + 4 maker-midpoint thresholds) = 1,062. Total 1,065.
PRIOR_TRIALS = {"milestone_1": 3, "milestone_2": 6 * (4 + 1 + 168 + 4)}
BAR1_DIAG = {"hurdle_bqn_raw": "p_hurdle_bqn_raw"}
FROZEN_DEFAULT = REPO / "configs" / "m3_frozen.json"


def folds(end: dt.date) -> ArenaFolds:
    return ArenaFolds(DATA_START, end, warmup_days=WARMUP_DAYS, meta_warmup_days=META_WARMUP_DAYS)


def model_config_sha(cfg: Arena3Config) -> str:
    d = {k: v for k, v in cfg.to_dict().items() if k != "freeze_from"}
    return hashlib.sha256(leakage.canonical_json(d).encode()).hexdigest()


def relag(con: duckdb.DuckDBPyConnection, lags: dict) -> None:
    for kind, lag in lags.items():
        con.execute("UPDATE asos_observations SET available_at_ts = obs_ts + to_seconds(?) WHERE report_kind = ?",
                    [int(lag.total_seconds()), kind])


def variant_store(base: duckdb.DuckDBPyConnection, lag: str) -> duckdb.DuckDBPyConnection:
    if LAGS[lag] == OBS_AVAILABILITY_LAG:
        return base
    c = leakage._clone(base)
    c.execute("SET threads = 8")
    relag(c, LAGS[lag])
    return c


def make_spine(con: duckdb.DuckDBPyConnection, kind: str, start: dt.date, end: dt.date,
               as_of_max: dt.datetime | None = None) -> tuple[str, dict]:
    if kind == "fixed":
        q = ("CREATE OR REPLACE TEMP TABLE _spine_fixed AS SELECT snapshot_id, market_ticker, event_ticker, station_id, "
             "climate_date, as_of_ts FROM decision_snapshots WHERE climate_date BETWEEN ? AND ?")
        args = [start, end]
        if as_of_max is not None:
            q += " AND as_of_ts <= ?"
            args.append(as_of_max.replace(tzinfo=None))
        con.execute(q, args)
        n = con.execute("SELECT count(*), count(DISTINCT event_ticker || as_of_ts) FROM _spine_fixed").fetchone()
        return "_spine_fixed", {"market_snapshots": n[0], "event_snapshots": n[1]}
    sp, st = events.build_event_spine(con, SERIES, start, end)
    if as_of_max is not None:
        sp = sp[sp["as_of_ts"] <= pd.Timestamp(as_of_max.replace(tzinfo=None))]
    events.register_spine(con, sp, "_spine_event")
    st["event_snapshots"] = int(sp[["event_ticker", "as_of_ts"]].drop_duplicates().shape[0])
    return "_spine_event", st


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


def run_variant(con, cfg: Arena3Config, kind: str, lag: str, score_start: dt.date, score_end: dt.date, log=print):
    vcon = variant_store(con, lag)
    spine, sstats = make_spine(vcon, kind, DATA_START, cfg.folds.end)
    t = time.time()
    frame = load_features3(vcon, cfg, spine)
    holdout_dates = frame["climate_date"] > holdout.DEV_END
    log(f"[{kind}/{lag}] features {frame.shape} {time.time() - t:.1f}s; holdout-date rows {int(holdout_dates.sum())}")
    preds, diag = walk_forward3(vcon, frame, cfg, log=log)
    models = {m: M3_PCOL[m] for m in M3_ALL}
    f, cov = arena_score.eval_frame(vcon, frame, preds, {**models, **BAR1_DIAG}, score_start, score_end,
                                    cfg.market.max_quote_age_min)
    if vcon is not con:
        vcon.close()
    return {"frame_rows": int(len(frame)), "spine": sstats, "coverage": cov, "diag": diag}, f


def _strategy_rows(b2: dict) -> list[tuple[str, str, dict]]:
    rows = []
    for m, r in b2["models"].items():
        for th, s in r["flat"].items():
            rows.append((m, f"flat@{th}", s))
        if "kelly" in r:
            rows.append((m, "kelly", r["kelly"]))
    return rows


def score_variant(f: pd.DataFrame, thetas: dict[str, list[float]], kcfg: KellyConfig, B: int) -> dict:
    models = {m: M3_PCOL[m] for m in M3_ALL}
    b1 = scorecard.bar1(f, {**models, **BAR1_DIAG}, baseline="market", B=B, seed=SEED)
    spread = [M3_PCOL[m] for m in ENSEMBLE_SPREAD_MODELS]
    trade_models = {m: c for m, c in models.items() if m != "market"}
    b2 = m3_score.bar2_m3(f, trade_models, thetas, spread, kcfg, B=B, seed=SEED)
    return {"bar1": b1, "bar2": b2}


# --------------------------------------------------------------------------
# development
# --------------------------------------------------------------------------
def run_dev(db: str, *, json_out: str, frozen_out: str | None, B: int = 1000, workers: int = 4, log=print) -> dict:
    t0 = time.time()
    base = duckdb.connect(db, read_only=True)
    dev = holdout.make_dev_store(base)
    base.close()
    guard = holdout.assert_dev_store(dev)
    log(f"dev store {guard}")
    cfg = Arena3Config(folds=folds(holdout.DEV_END), workers=workers)
    kcfg = KellyConfig()
    all_th = {m: list(arena_score.THRESHOLDS) for m in M3_ALL if m != "market"}
    out: dict = {"git_sha": _git("rev-parse", "HEAD"), "dirty": bool(_git("status", "--porcelain")),
                 "dev_end": holdout.DEV_END.isoformat(), "dev_store_max": guard, "folds": cfg.folds.to_dict(),
                 "arena_config": cfg.to_dict(), "model_config_sha256": model_config_sha(cfg),
                 "kelly": kcfg.to_dict(), "variants": {}}
    for kind, lag in VARIANTS:
        key = f"{kind}_{lag}"
        info, f = run_variant(dev, cfg, kind, lag, cfg.folds.stack_start, holdout.DEV_END, log=log)
        holdout.assert_dev_frame(f)
        sc = score_variant(f, all_th, kcfg, B)
        out["variants"][key] = {**info, **sc}
        log(f"[{key}] scored {info['coverage']['common_evaluation_set']} event snapshots, "
            f"{time.time() - t0:.0f}s")
    # threshold selection (development only) and trials
    trials, selection = [], {}
    for key, v in out["variants"].items():
        sel = {}
        for m, r in v["bar2"]["models"].items():
            best = None
            for th, s in r["flat"].items():
                if s["n_trades"] >= MIN_SELECT_TRADES and (best is None or float(s["net_pnl"]) > best[1]):
                    best = (float(th), float(s["net_pnl"]))
            sel[m] = best[0] if best else max(arena_score.THRESHOLDS)
        selection[key] = sel
        for m, strat, s in _strategy_rows(v["bar2"]):
            trials.append({"variant": key, "model": m, "strategy": strat,
                           "sharpe_daily": dsr.sharpe(np.array(s["daily_net"]))})
    out["selection"] = selection
    out["trials"] = trials
    out["seconds"] = round(time.time() - t0, 1)
    Path(json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(json_out).write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
    dev_sha = hashlib.sha256(Path(json_out).read_bytes()).hexdigest()
    if frozen_out:
        frozen = {"milestone": 3, "dev_end": holdout.DEV_END.isoformat(),
                  "holdout": [holdout.HOLDOUT_START.isoformat(), holdout.HOLDOUT_END.isoformat()],
                  "model_config_sha256": out["model_config_sha256"], "arena_config": out["arena_config"],
                  "folds": {"data_start": DATA_START.isoformat(), "warmup_days": WARMUP_DAYS,
                            "meta_warmup_days": META_WARMUP_DAYS},
                  "kelly": kcfg.to_dict(), "flat_theta": selection, "primary": PRIMARY,
                  "stack": "weights frozen at the first holdout block (fit on development dates only)",
                  "dev_results_sha256": dev_sha, "dev_git_sha": out["git_sha"], "dev_trials": len(trials),
                  "dev_sharpe_var": float(np.var([t["sharpe_daily"] for t in trials], ddof=1)) if len(trials) > 1 else 0.0}
        Path(frozen_out).parent.mkdir(parents=True, exist_ok=True)
        Path(frozen_out).write_text(json.dumps(frozen, indent=1, sort_keys=True) + "\n")
    return out


# --------------------------------------------------------------------------
# G1 on the full Milestone-3 store
# --------------------------------------------------------------------------
G1_CUTOFF = dt.datetime(2026, 6, 19, 23, 0, tzinfo=UTC)


def m3_leakage_proof(con, *, cutoff: dt.datetime = G1_CUTOFF, trials: int = 3, workers: int = 4, log=print) -> dict:
    """Copy the store, keep snapshots up to ``cutoff``, perturb every later point-in-time row (all M3
    sources, 1-min candles included); fixed + event-driven features and every M3 model's predictions
    (hurdle-BQN + ACI and the stack included) on a short fold grid must not change."""
    g1_folds = ArenaFolds(dt.date(2026, 5, 1), cutoff.date(), warmup_days=28, meta_warmup_days=14)
    cfg = Arena3Config(folds=g1_folds, workers=workers)
    work = leakage._clone(con)
    work.execute("DELETE FROM decision_snapshots WHERE as_of_ts > ?", [cutoff.replace(tzinfo=None)])
    until = cutoff.date()

    def fn(c):
        c.execute("SET threads = 8")  # the clone runs single-threaded for its seeded perturbation only
        fx, _ = make_spine(c, "fixed", DATA_START, until, cutoff)
        ev, _ = make_spine(c, "event", DATA_START, until, cutoff)
        return digest_frame3(c, cfg, until, {"fixed": fx, "event": ev})

    t = time.time()
    first: dict = {}

    def fn_keep(c):
        r = fn(c)
        first.setdefault("frame", r)
        return r

    rep = leakage.assert_future_perturbation_invariant(work, fn_keep, cutoff, tables=POINT_IN_TIME_TABLES,
                                                       trials=trials, seed=SEED)
    base = first["frame"]
    by_src = dict(work.execute("""SELECT source, count(*) FROM nwp_point_forecasts WHERE available_at_ts > ?
                                  GROUP BY 1 ORDER BY 1""", [cutoff.replace(tzinfo=None)]).fetchall())
    m1 = work.execute("SELECT count(*) FROM kalshi_candles WHERE period_interval_min = 1 AND available_at_ts > ?",
                      [cutoff.replace(tzinfo=None)]).fetchone()[0]
    pc = [c for c in base.columns if c.startswith("p_")]
    out = {"cutoff": cutoff.isoformat(), "trials": rep.trials, "digest": rep.baseline_digest,
           "future_rows": rep.future_rows, "past_rows": rep.past_rows, "future_nwp_rows_by_source": by_src,
           "future_1min_candles": int(m1), "rows": {k: int((base["spine_kind"] == k).sum()) for k in ("fixed", "event")},
           "n_columns": int(base.shape[1]), "predictions_compared": {c: int(base[c].notna().sum()) for c in pc},
           "blocks": len(g1_folds.blocks(until)), "seconds": round(time.time() - t, 1), "passed": True}
    log(f"G1 {out}")
    return out


# --------------------------------------------------------------------------
# the official frozen-holdout evaluation
# --------------------------------------------------------------------------
def n_total_trials(frozen: dict, holdout_rows: int) -> int:
    return sum(PRIOR_TRIALS.values()) + int(frozen["dev_trials"]) + int(holdout_rows)


def run_holdout(db: str, *, frozen_path: str, report: str | None, json_out: str, ledger_path: str,
                dev_json: str | None, allow_dirty: bool = False, B: int = 2000, workers: int = 4, log=print) -> int:
    t0 = time.time()
    dirty = bool(_git("status", "--porcelain=v1", "--untracked-files=all"))
    if dirty and not allow_dirty:
        raise leakage.DirtyWorkingTreeError("working tree is dirty; commit first (G4)")
    ledger = holdout.HoldoutLedger(ledger_path)
    ledger.assert_unscored()
    frozen = json.loads(Path(frozen_path).read_text())
    cfg = Arena3Config(folds=folds(holdout.HOLDOUT_END), workers=workers, freeze_from=holdout.HOLDOUT_START)
    if model_config_sha(cfg) != frozen["model_config_sha256"]:
        raise holdout.HoldoutViolation("model configuration differs from the frozen development configuration")
    if holdout.HOLDOUT_START not in [w for w, _ in cfg.folds.blocks()]:
        raise holdout.HoldoutViolation("no block starts on the first holdout date")
    kcfg = KellyConfig(**frozen["kelly"])
    con = duckdb.connect(db)
    git_sha = _git("rev-parse", "HEAD")
    ds = dataset_sha256(con)
    sizes = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in
             ("kalshi_markets", "kalshi_candles", "asos_observations", "cli_reports", "dsm_reports",
              "nwp_point_forecasts", "settlement_labels", "settlement_exceptions", "decision_snapshots")}
    sizes["kalshi_candles_1m"] = con.execute("SELECT count(*) FROM kalshi_candles WHERE period_interval_min = 1").fetchone()[0]
    sizes["kalshi_candles_60m"] = con.execute("SELECT count(*) FROM kalshi_candles WHERE period_interval_min = 60").fetchone()[0]
    sizes["nwp_rows_by_source"] = dict(con.execute(
        "SELECT source || CASE WHEN member = 'det' THEN '' ELSE '_' || member END, count(*) FROM nwp_point_forecasts "
        "GROUP BY 1 ORDER BY 1").fetchall())
    sizes["aigfs_first_init"] = str(con.execute("SELECT min(init_ts) FROM nwp_point_forecasts WHERE source='AIGFS'").fetchone()[0])
    sizes["city_days"] = con.execute("SELECT count(*) FROM settlement_labels").fetchone()[0]
    m3_ingest = con.execute("SELECT value FROM ingest_meta WHERE key = 'm3_ingest'").fetchone()
    gates: dict = {}
    g2 = gate_g2(con)
    gates["G2_oracle"] = {"rule": oracle.ORACLE_GATE_RULE, "passed": g2.passed, "comparable": g2.comparable,
                          "first_final": f"{g2.first_final_matches}/{g2.comparable}",
                          "pre_settlement": f"{g2.pre_settlement_matches}/{g2.comparable}",
                          "exceptions_expected": g2.exceptions_expected, "exceptions_recorded": g2.exceptions_recorded}
    gates["G3_invariants"] = gate_g3()
    log(f"G2 {gates['G2_oracle']} G3 {gates['G3_invariants']}")
    try:
        gates["G1_leakage"] = m3_leakage_proof(con, workers=workers, log=log)
    except leakage.FutureLeakageError as e:
        gates["G1_leakage"] = {"passed": False, "error": str(e)}
    gates["G4_provenance"] = {"passed": not dirty, "dirty_worktree": dirty}
    if not all(g.get("passed") for g in gates.values()):
        con.close()
        log(json.dumps({"gates": gates}, default=str))
        return 2  # the holdout is not scored when a gate fails
    frames, infos = {}, {}
    for kind, lag in VARIANTS:
        key = f"{kind}_{lag}"
        infos[key], frames[key] = run_variant(con, cfg, kind, lag, holdout.HOLDOUT_START, holdout.HOLDOUT_END, log=log)
        assert frames[key]["climate_date"].min() >= holdout.HOLDOUT_START
    # ---- first holdout metric: record the ledger entry before computing it ----
    ledger.record({"git_sha": git_sha, "scored_at": dt.datetime.now(UTC).isoformat(timespec="seconds"),
                   "frozen_sha256": hashlib.sha256(Path(frozen_path).read_bytes()).hexdigest(),
                   "dataset_sha256": ds, "window": [holdout.HOLDOUT_START.isoformat(), holdout.HOLDOUT_END.isoformat()]})
    results = {}
    for key, f in frames.items():
        th = {m: [frozen["flat_theta"][key][m]] for m in frozen["flat_theta"][key]}
        results[key] = score_variant(f, th, kcfg, B)
        sens = m3_score.bar2_m3(f, {m: M3_PCOL[m] for m in ("hybrid_stack", "hurdle_bqn")},
                                {m: list(arena_score.THRESHOLDS) for m in ("hybrid_stack", "hurdle_bqn")}, [], kcfg,
                                B=B, seed=SEED, kelly_models=[])
        results[key]["theta_sensitivity"] = sens
        log(f"[{key}] holdout scored")
    rows = [(k, m, s, r) for k, v in results.items() for (m, s, r) in _strategy_rows(v["bar2"])]
    n_sens = sum(len(_strategy_rows(v["theta_sensitivity"])) for v in results.values())
    n_trials = n_total_trials(frozen, len(rows) + n_sens)
    dsr_rows = []
    for key, m, strat, s in rows:
        daily = np.array(s["daily_net"])
        d = dsr.deflated_sharpe(daily, n_trials, float(frozen["dev_sharpe_var"]))
        # second reading (fixed before the holdout run): Var[SR] = the null sampling variance 1 / (T - 1) of a
        # daily Sharpe estimate over the holdout's T days, instead of the cross-trial variance (which mixes in
        # real differences between strategies)
        d0 = dsr.deflated_sharpe(daily, n_trials, 1.0 / max(len(daily) - 1, 1))
        dsr_rows.append({"variant": key, "model": m, "strategy": strat, "net_pnl": s["net_pnl"],
                         "n_trades": s["n_trades"], **d, "sr0_null_var": d0["sr0_expected_max"], "dsr_null_var": d0["dsr"]})
    prov = leakage.compute_run_provenance(REPO, dataset_sha256=ds, fold_spec=cfg.folds.to_dict(),
                                          config={"arena": cfg.to_dict(), "frozen": frozen}) if not dirty else None
    out = {"git_sha": git_sha, "dataset_sha256": ds, "run_id": prov.run_id if prov else None, "gates": gates,
           "frozen": frozen, "folds": cfg.folds.to_dict(), "dataset": sizes,
           "m3_ingest": json.loads(m3_ingest[0]) if m3_ingest else None, "variants": infos, "results": results,
           "dsr": {"n_trials": n_trials, "prior_trials": PRIOR_TRIALS, "dev_trials": frozen["dev_trials"],
                   "holdout_rows": len(rows), "holdout_sensitivity_rows": n_sens,
                   "var_sr": frozen["dev_sharpe_var"], "rows": dsr_rows},
           "holdout": {"start": holdout.HOLDOUT_START.isoformat(), "end": holdout.HOLDOUT_END.isoformat(),
                       "days": holdout.HOLDOUT_DAYS},
           "nwp_publish_lag_s": PUBLISH_LAG_SECONDS,
           "obs_lags_s": {k: {kk: int(vv.total_seconds()) for kk, vv in v.items()} for k, v in LAGS.items()},
           "machine": {"platform": sys.platform, "cpu_count": os.cpu_count()}}
    out["seconds"] = round(time.time() - t0, 1)
    if dev_json and Path(dev_json).exists():
        out["dev"] = json.loads(Path(dev_json).read_text())
        out["dev_sha256_matches_frozen"] = hashlib.sha256(Path(dev_json).read_bytes()).hexdigest() == frozen["dev_results_sha256"]
    Path(json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(json_out).write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
    ledger.finalize(result_sha256=hashlib.sha256(Path(json_out).read_bytes()).hexdigest(), seconds=out["seconds"])
    con.close()
    if report:
        from .m3_report import render

        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(render(out))
    log(json.dumps({"gates_passed": True, "seconds": out["seconds"]}))
    return 0
