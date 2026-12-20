"""Challenger v1.1 development runner: feature frame, walk-forward ablations, evaluation frames.

    python -m sports.v11.run frame    --db <path to sports.duckdb>   # dev store + M3 + v1.1 features (cached)
    python -m sports.v11.run step NAME FEATURE_SET [--agn]          # one full walk-forward of every model
    python -m sports.v11.run g1                                      # G1 future-perturbation proof (dev store)

The root store is opened read-only and copied into the in-memory development store
(``holdout.make_dev_store``: nothing available after 2026-08-21 04:00 UTC, no market / label / snapshot
after 2026-08-20), the v1.1 side tables are added (``ingest.load_side_tables``) and the whole store is
re-checked (``guard.assert_dev_store``). Spine: fixed clock (06/10/14/17 local), HFMETAR lag 25 min
(the M3 primary variant). Folds: the frozen M3 weekly walk-forward (data start 2024-12-19, 92-day
warm-up, stack from +56 days, 1-day embargo); scored window 2025-05-16 .. 2026-08-20.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd

from sports.backtest import arena_score, holdout, m3_run
from sports.backtest.arena import ArenaFolds
from sports.backtest.arena3 import M3_ALL, M3_PCOL, Arena3Config, load_features3, walk_forward3
from sports.contracts import leakage
from sports.contracts.schemas import POINT_IN_TIME_TABLES
from sports.models.emos_plus import EmosPlusConfig
from sports.models.gbm import GbmConfig
from sports.models.hurdle_bqn import HurdleConfig
from sports.models.mlx_net import MlxConfig

from . import guard
from .features import add_v11_features
from .ingest import V11_CACHE, load_side_tables

REPO = Path(__file__).resolve().parents[3]
DEFAULT_DB = os.environ.get("SPORTS_DB", str(REPO / "data" / "sports.duckdb"))
FRAME_PARQUET = V11_CACHE / "frame_fixed25m.parquet"
STEP_DIR = V11_CACHE / "steps"
CANDLES_PARQUET = V11_CACHE / "candles_1m_dev.parquet"
LABELS_PARQUET = V11_CACHE / "labels_dev.parquet"
WORKERS = int(os.environ.get("V11_WORKERS", "3"))
V11_TABLES = POINT_IN_TIME_TABLES + ("afd_products",)


def dev_store(db: str = DEFAULT_DB, log=print) -> duckdb.DuckDBPyConnection:
    guard.assert_path(db)
    base = duckdb.connect(db, read_only=True)
    dev = holdout.make_dev_store(base)
    base.close()
    side = load_side_tables(dev)
    g = guard.assert_dev_store(dev)
    log(f"dev store {g} side tables {side}")
    return dev


def arena_config(feature_set: str, agnostic: bool, folds: ArenaFolds | None = None, workers: int = WORKERS,
                 hurdle_fs: str | None = None) -> Arena3Config:
    """Frozen M3 hyperparameters; only the feature sets (and, city-agnostic, the EMOS+ intercepts) change.

    ``hurdle_fs`` routes a different feature set to the Hurdle-BQN head (default: ``feature_set``)."""
    f = folds or m3_run.folds(guard.DEV_END)
    hfs = hurdle_fs or feature_set
    if feature_set == "m3" and hfs == "m3" and not agnostic:
        return Arena3Config(folds=f, workers=workers)
    return Arena3Config(folds=f, workers=workers, gbm=GbmConfig(feature_set=feature_set),
                        mlx=MlxConfig(feature_set=feature_set), hurdle=HurdleConfig(feature_set=hfs),
                        emos=EmosPlusConfig(city_intercepts=not agnostic))


def build_frame(dev: duckdb.DuckDBPyConnection, start: dt.date = guard.DATA_START, end: dt.date = guard.DEV_END,
                as_of_max: dt.datetime | None = None, log=print) -> tuple[pd.DataFrame, str]:
    guard.assert_dev_range(start, end, "frame")
    spine, st = m3_run.make_spine(dev, "fixed", start, end, as_of_max)
    t = time.time()
    f = load_features3(dev, arena_config("m3", False), spine)
    log(f"M3 features {f.shape} {time.time() - t:.0f}s ({st})")
    t = time.time()
    f = add_v11_features(dev, f, spine)
    log(f"v1.1 features {f.shape} {time.time() - t:.0f}s")
    guard.assert_frame_dates(f, name="feature frame")
    return f, spine


def load_frame(dev=None, refresh: bool = False, log=print) -> pd.DataFrame:
    if FRAME_PARQUET.exists() and not refresh:
        f = pd.read_parquet(guard.assert_path(FRAME_PARQUET))
        f["climate_date"] = pd.to_datetime(f["climate_date"]).dt.date
        guard.assert_frame_dates(f, name="cached feature frame")
        return f
    f, _ = build_frame(dev, log=log)
    FRAME_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    f.to_parquet(FRAME_PARQUET, index=False)
    return f


def run_step(dev, frame: pd.DataFrame, name: str, feature_set: str, agnostic: bool, hurdle_fs: str | None = None,
             log=print) -> pd.DataFrame:
    """Walk-forward every M3 model with ``feature_set``; returns the scored evaluation frame (dev window)."""
    out_path = STEP_DIR / f"{name}.parquet"
    cfg = arena_config(feature_set, agnostic, hurdle_fs=hurdle_fs)
    t = time.time()
    preds, diag = walk_forward3(dev, frame, cfg, log=log)
    models = {m: M3_PCOL[m] for m in M3_ALL}
    f, cov = arena_score.eval_frame(dev, frame, preds, {**models, "hurdle_bqn_raw": "p_hurdle_bqn_raw"},
                                    cfg.folds.stack_start, guard.DEV_END, cfg.market.max_quote_age_min)
    guard.assert_frame_dates(f, name=f"step {name} eval frame")
    keep = [c for c in f.columns if c in EVAL_KEEP or (c.startswith("p_") and not c.startswith("p_market_lag"))]
    ev = f[keep].copy()
    STEP_DIR.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(out_path, index=False)
    meta = {"name": name, "feature_set": feature_set, "agnostic": agnostic, "hurdle_feature_set": cfg.hurdle.feature_set,
            "config": cfg.to_dict(),
            "model_config_sha256": m3_run.model_config_sha(cfg), "coverage": cov, "seconds": round(time.time() - t, 1),
            "stack": diag["stack"][-1:], "aci": diag["aci"][-2:], "rows": int(len(ev)),
            "dates": [str(ev["climate_date"].min()), str(ev["climate_date"].max())]}
    (STEP_DIR / f"{name}.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    log(f"[{name}] {feature_set} agn={agnostic}: {len(ev)} rows, {meta['seconds']}s")
    return ev


EVAL_KEEP = ["snapshot_id", "market_ticker", "event_ticker", "station_id", "climate_date", "as_of_ts", "local_hour",
             "bracket_lo", "bracket_hi", "bracket_rank", "bracket_order", "n_brackets", "yes_bid", "yes_ask",
             "yes_bid_str", "yes_ask_str", "raw_mid", "p_market", "two_sided", "quote_fresh", "quote_age_min",
             "spread", "label_f", "y", "result", "volume", "open_interest"]


def export_candles(dev, tickers: list[str]) -> pd.DataFrame:
    """1-minute candles of the scored development markets (for the maker simulation)."""
    dev.register("_tk", pd.DataFrame({"t": sorted(set(tickers))}))
    c1 = dev.execute("""
        SELECT c.market_ticker, c.end_period_ts, CAST(c.yes_bid_close AS DOUBLE) AS bid_close,
               CAST(c.yes_ask_close AS DOUBLE) AS ask_close, CAST(c.price_low AS DOUBLE) AS price_low,
               CAST(c.price_high AS DOUBLE) AS price_high, CAST(c.volume AS DOUBLE) AS volume, c.available_at_ts
        FROM kalshi_candles c JOIN _tk ON c.market_ticker = _tk.t
        WHERE c.period_interval_min = 1 ORDER BY 1, 2""").df()
    dev.unregister("_tk")
    guard.assert_frame_ts(c1, "available_at_ts", "1-min candles")
    c1.to_parquet(CANDLES_PARQUET, index=False)
    return c1


# --------------------------------------------------------------------------
# G1 on the development store, every v1.1 feature + every model of the v1.1 configurations
# --------------------------------------------------------------------------
G1_CUTOFF = dt.datetime(2026, 6, 19, 23, 0, tzinfo=dt.timezone.utc)
G1_DATA_START = dt.date(2026, 1, 1)


def v11_leakage_proof(dev, configs: list[tuple[str, bool, str | None]], *, cutoff: dt.datetime = G1_CUTOFF, trials: int = 3,
                      workers: int = WORKERS, log=print) -> dict:
    """Copy the dev store, keep snapshots up to ``cutoff``, perturb every later row of every point-in-time
    table read by M3 or v1.1 (``afd_products`` and NBM qmd rows included); M3 + v1.1 features and every
    model's walk-forward predictions (base models, hurdle + ACI, stack) of each configuration on a short
    fold grid must be bit-for-bit identical."""
    guard.assert_dev_ts(cutoff, "G1 cutoff")
    folds = ArenaFolds(dt.date(2026, 5, 1), cutoff.date(), warmup_days=28, meta_warmup_days=14)
    work = leakage._clone(dev)
    work.execute("DELETE FROM decision_snapshots WHERE as_of_ts > ?", [cutoff.replace(tzinfo=None)])
    until = cutoff.date()

    def fn(c):
        c.execute("SET threads = 8")
        frame, _ = build_frame(c, G1_DATA_START, until, cutoff, log=lambda *_: None)
        parts = [frame]
        for fs, agn, hfs in configs:
            cfg = arena_config(fs, agn, folds=folds, workers=workers, hurdle_fs=hfs)
            preds, _ = walk_forward3(c, frame, cfg, until=until, log=lambda *_: None)
            preds = preds.rename(columns={k: f"{k}@{fs}{'+A' if agn else ''}{'|h=' + hfs if hfs else ''}"
                                          for k in preds.columns if k != "snapshot_id"})
            parts.append(preds)
        out = parts[0]
        for p in parts[1:]:
            out = out.merge(p, on="snapshot_id", how="left")
        return out.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)

    first: dict = {}

    def keep(c):
        r = fn(c)
        first.setdefault("frame", r)
        return r

    t = time.time()
    rep = leakage.assert_future_perturbation_invariant(work, keep, cutoff, tables=V11_TABLES, trials=trials,
                                                       seed=m3_run.SEED)
    base = first["frame"]
    cut = cutoff.replace(tzinfo=None)
    by_src = dict(work.execute("SELECT source, count(*) FROM nwp_point_forecasts WHERE available_at_ts > ? "
                               "GROUP BY 1 ORDER BY 1", [cut]).fetchall())
    from sports.features.v11_names import V11_BRACKET_COLUMNS, V11_EVENT_COLUMNS

    v11cols = [c for c in V11_EVENT_COLUMNS + V11_BRACKET_COLUMNS if c in base]
    pc = [c for c in base.columns if c.startswith("p_") and "@" in c]
    out = {"cutoff": cutoff.isoformat(), "trials": rep.trials, "digest": rep.baseline_digest,
           "future_rows": rep.future_rows, "past_rows": rep.past_rows, "future_nwp_rows_by_source": by_src,
           "rows": int(len(base)), "n_columns": int(base.shape[1]), "v11_feature_columns": len(v11cols),
           "v11_non_null": {c: int(base[c].notna().sum()) for c in v11cols},
           "predictions_compared": {c: int(base[c].notna().sum()) for c in pc},
           "configs": [f"{fs}{' (agnostic)' if a else ''}{' hurdle=' + h if h else ''}" for fs, a, h in configs],
           "blocks": len(folds.blocks(until)),
           "seconds": round(time.time() - t, 1), "passed": True}
    log(f"G1 {json.dumps({k: v for k, v in out.items() if k != 'v11_non_null'}, default=str)}")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sports.v11.run")
    p.add_argument("--db", default=DEFAULT_DB)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("frame")
    f.add_argument("--refresh", action="store_true")
    s = sub.add_parser("step")
    s.add_argument("name")
    s.add_argument("feature_set")
    s.add_argument("--agn", action="store_true")
    s.add_argument("--hurdle-fs", default=None)
    s2 = sub.add_parser("steps", help="several steps in one process: NAME=FEATURE_SET[:agn] ...")
    s2.add_argument("specs", nargs="+")
    g = sub.add_parser("g1")
    g.add_argument("configs", nargs="+", help="FEATURE_SET[:agn][:hurdle=FS] ...")
    g.add_argument("--trials", type=int, default=3)
    a = p.parse_args(argv)
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    dev = dev_store(a.db, log=log)
    if a.cmd == "frame":
        fr = load_frame(dev, refresh=a.refresh, log=log)
        log(f"frame {fr.shape} dates {fr['climate_date'].min()}..{fr['climate_date'].max()}")
        lab = dev.execute("SELECT * FROM settlement_labels").df()
        guard.assert_frame_dates(lab, name="labels")
        lab.to_parquet(LABELS_PARQUET, index=False)
        c1 = export_candles(dev, fr.loc[fr["climate_date"] >= guard.SCORE_START, "market_ticker"].tolist())
        log(f"1-min candles {len(c1)}")
    elif a.cmd in ("step", "steps"):
        fr = load_frame(dev, log=log)
        specs = [(a.name, a.feature_set, a.agn, a.hurdle_fs)] if a.cmd == "step" else [
            (x.split("=")[0], x.split("=")[1].split(":")[0], ":agn" in x,
             x.split(":hurdle=")[1].split(":")[0] if ":hurdle=" in x else None) for x in a.specs]
        for name, fs, agn, hfs in specs:
            run_step(dev, fr, name, fs, agn, hurdle_fs=hfs, log=log)
    else:
        cfgs = [(x.split(":")[0], ":agn" in x, x.split(":hurdle=")[1].split(":")[0] if ":hurdle=" in x else None)
                for x in a.configs]
        res = v11_leakage_proof(dev, cfgs, trials=a.trials, log=log)
        (V11_CACHE / "g1_v11.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    dev.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
