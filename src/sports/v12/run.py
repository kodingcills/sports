"""Challenger v1.2 development runner: frame, walk-forward steps, model-level G1 on the real development store.

    python -m sports.v12.run frame                      # dev store + M3 + v1.1 + v1.2 features (cached parquet)
    python -m sports.v12.run steps NAME=FS[:agn][:hurdle=FS] ...
    python -m sports.v12.run g1 FS[:agn][:hurdle=FS] ...  # future perturbation, every v1.2 feature + every model

``data/sports.duckdb`` is opened ``read_only=True`` (``SPORTS_DB`` / ``SPORTS_DATA_DIR`` may point at the
root checkout's store). The in-memory development store is built with the development filters inside
each read (``filtered_dev_store``): rows available after 2026-08-21 04:00 UTC and climate dates after
2026-08-20 are never materialised; the result is then re-checked by ``holdout.assert_dev_store`` and the
v1.1 / v1.2 guards. Spine, lag, folds and hyperparameters are the frozen M3 / v1.1 ones (``v11.run``).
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
from sports.backtest.arena3 import M3_ALL, M3_PCOL, load_features3, walk_forward3
from sports.contracts import leakage
from sports.contracts.schemas import POINT_IN_TIME_TABLES
from sports.v11 import guard as g11
from sports.v11.features import add_v11_features
from sports.v11.ingest import load_side_tables
from sports.v11.run import EVAL_KEEP, arena_config

from . import guard
from .features import AVAIL, KEY, add_v12_features, build_v12_raw
from .features import derive as derive_v12
from .ingest import IFS_DDL, IFS_STORE, LAMP_DDL, LAMP_STORE, V12_CACHE

REPO = Path(__file__).resolve().parents[3]
_DATA_DIR = os.environ.get("SPORTS_DATA_DIR")
DEFAULT_DB = os.environ.get("SPORTS_DB", str(Path(_DATA_DIR) / "sports.duckdb") if _DATA_DIR else str(REPO / "data" / "sports.duckdb"))
FRAME_PARQUET = V12_CACHE / "frame_fixed25m.parquet"
STEP_DIR = V12_CACHE / "steps"
CANDLES_PARQUET = V12_CACHE / "candles_1m_dev.parquet"
WORKERS = int(os.environ.get("V12_WORKERS", "3"))
V12_SIDE = ("lamp_hourly", "ifs_point")
G1_TABLES = POINT_IN_TIME_TABLES + ("afd_products",) + V12_SIDE


# --------------------------------------------------------------------------
# development store
# --------------------------------------------------------------------------
def filtered_dev_store(base: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyConnection:
    """``holdout.make_dev_store`` with the filters pushed into every read (same rows, same order)."""
    cut = guard.DEV_DATA_CUTOFF.replace(tzinfo=None)
    dst = duckdb.connect(":memory:")
    dst.execute("SET threads = 1")
    tables = [r[0] for r in base.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' "
        "AND table_type = 'BASE TABLE' ORDER BY table_name").fetchall()]
    for t in tables:
        cols = {r[0] for r in base.execute(f"DESCRIBE {t}").fetchall()}
        where, args = [], []
        if t in POINT_IN_TIME_TABLES:
            where.append("available_at_ts <= ?")
            args.append(cut)
        if t in holdout.CLIMATE_DATED and holdout.CLIMATE_DATED[t] in cols:
            where.append(f"{holdout.CLIMATE_DATED[t]} <= ?")
            args.append(guard.DEV_END)
        if t == "kalshi_candles":
            where.append("market_ticker IN (SELECT ticker FROM kalshi_markets WHERE climate_date <= ?)")
            args.append(guard.DEV_END)
        if t in ("model_predictions", "scorecard_runs"):
            where.append("FALSE")
        q = f"SELECT * FROM {t}" + (" WHERE " + " AND ".join(where) if where else "")
        arrow = base.execute(q, args).fetch_arrow_table()
        dst.register("_src", arrow)
        dst.execute(f"CREATE TABLE {t} AS SELECT * FROM _src")
        dst.unregister("_src")
        del arrow
    dst.execute("SET threads = 8")
    holdout.assert_dev_store(dst)
    return dst


def load_v12_side(dev: duckdb.DuckDBPyConnection, lamp: Path = LAMP_STORE, ifs: Path = IFS_STORE) -> dict:
    cut = guard.DEV_DATA_CUTOFF.replace(tzinfo=None)
    out = {}
    for path, table, ddl, dcol in ((lamp, "lamp_hourly", LAMP_DDL, "cycle_ts"), (ifs, "ifs_point", IFS_DDL, "target_date")):
        side = duckdb.connect(str(guard.assert_path(path)), read_only=True)
        df = side.execute(f"SELECT * FROM {table} WHERE available_at_ts <= ? ORDER BY station_id, 2, valid_ts"
                          + (", param" if table == "ifs_point" else ""), [cut]).df()
        side.close()
        guard.assert_source_frame(df, table, dcol)
        dev.execute(ddl)
        dev.register("_s", df)
        dev.execute(f"INSERT INTO {table} SELECT * FROM _s")
        dev.unregister("_s")
        out[table] = int(len(df))
    return out


def dev_store(db: str = DEFAULT_DB, log=print) -> duckdb.DuckDBPyConnection:
    p = guard.assert_path(db)
    if "shadow" in p.name.lower():
        raise guard.DevGuardViolation(f"refusing to open the live shadow store {p}")
    base = duckdb.connect(str(p), read_only=True)
    dev = filtered_dev_store(base)
    base.close()
    side11 = load_side_tables(dev)
    side12 = load_v12_side(dev)
    g = g11.assert_dev_store(dev)
    log(f"dev store {g} side tables {side11} {side12}")
    return dev


# --------------------------------------------------------------------------
# frame, steps
# --------------------------------------------------------------------------
def build_frame(dev, start: dt.date = guard.DATA_START, end: dt.date = guard.DEV_END,
                as_of_max: dt.datetime | None = None, log=print) -> tuple[pd.DataFrame, str]:
    g11.assert_dev_range(start, end, "frame")
    spine, st = m3_run.make_spine(dev, "fixed", start, end, as_of_max)
    t = time.time()
    f = load_features3(dev, arena_config("m3", False), spine)
    log(f"M3 features {f.shape} {time.time() - t:.0f}s ({st})")
    t = time.time()
    f = add_v11_features(dev, f, spine)
    log(f"v1.1 features {f.shape} {time.time() - t:.0f}s")
    t = time.time()
    f = add_v12_features(dev, f, spine)
    log(f"v1.2 features {f.shape} {time.time() - t:.0f}s")
    guard.assert_frame(f, name="feature frame")
    return f, spine


def load_frame(dev=None, refresh: bool = False, log=print) -> pd.DataFrame:
    if FRAME_PARQUET.exists() and not refresh:
        f = pd.read_parquet(guard.assert_path(FRAME_PARQUET))
        f["climate_date"] = pd.to_datetime(f["climate_date"]).dt.date
        guard.assert_frame(f, name="cached feature frame")
        return f
    f, _ = build_frame(dev, log=log)
    FRAME_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    f.to_parquet(FRAME_PARQUET, index=False)
    return f


def run_step(dev, frame: pd.DataFrame, name: str, feature_set: str, agnostic: bool, hurdle_fs: str | None = None,
             log=print) -> pd.DataFrame:
    cfg = arena_config(feature_set, agnostic, workers=WORKERS, hurdle_fs=hurdle_fs)
    t = time.time()
    preds, diag = walk_forward3(dev, frame, cfg, log=log)
    models = {m: M3_PCOL[m] for m in M3_ALL}
    f, cov = arena_score.eval_frame(dev, frame, preds, {**models, "hurdle_bqn_raw": "p_hurdle_bqn_raw"},
                                    cfg.folds.stack_start, guard.DEV_END, cfg.market.max_quote_age_min)
    guard.assert_frame(f, name=f"step {name} eval frame")
    keep = [c for c in f.columns if c in EVAL_KEEP or (c.startswith("p_") and not c.startswith("p_market_lag"))]
    ev = f[keep].copy()
    STEP_DIR.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(STEP_DIR / f"{name}.parquet", index=False)
    meta = {"name": name, "feature_set": feature_set, "agnostic": agnostic, "hurdle_feature_set": cfg.hurdle.feature_set,
            "config": cfg.to_dict(), "model_config_sha256": m3_run.model_config_sha(cfg), "coverage": cov,
            "seconds": round(time.time() - t, 1), "stack": diag["stack"][-1:], "aci": diag["aci"][-2:],
            "rows": int(len(ev)), "dates": [str(ev["climate_date"].min()), str(ev["climate_date"].max())]}
    (STEP_DIR / f"{name}.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    log(f"[{name}] {feature_set} agn={agnostic} hurdle={cfg.hurdle.feature_set}: {len(ev)} rows, {meta['seconds']}s")
    return ev


def export_candles(dev, tickers: list[str]) -> pd.DataFrame:
    dev.register("_tk", pd.DataFrame({"t": sorted(set(tickers))}))
    c1 = dev.execute("""
        SELECT c.market_ticker, c.end_period_ts, CAST(c.yes_bid_close AS DOUBLE) AS bid_close,
               CAST(c.yes_ask_close AS DOUBLE) AS ask_close, CAST(c.price_low AS DOUBLE) AS price_low,
               CAST(c.price_high AS DOUBLE) AS price_high, CAST(c.volume AS DOUBLE) AS volume, c.available_at_ts
        FROM kalshi_candles c JOIN _tk ON c.market_ticker = _tk.t
        WHERE c.period_interval_min = 1 ORDER BY 1, 2""").df()
    dev.unregister("_tk")
    g11.assert_frame_ts(c1, "available_at_ts", "1-min candles")
    c1.to_parquet(CANDLES_PARQUET, index=False)
    return c1


def parse_spec(x: str) -> tuple[str, bool, str | None]:
    fs = x.split(":")[0]
    return fs, ":agn" in x, (x.split(":hurdle=")[1].split(":")[0] if ":hurdle=" in x else None)


# --------------------------------------------------------------------------
# G1 on the real development store (features + every model's predictions), with a planted-leak control
# --------------------------------------------------------------------------
G1_CUTOFF = dt.datetime(2026, 6, 19, 23, 0, tzinfo=dt.timezone.utc)
G1_DATA_START = dt.date(2026, 1, 1)


def v12_leakage_proof(dev, configs: list[tuple[str, bool, str | None]], *, cutoff: dt.datetime = G1_CUTOFF,
                      trials: int = 3, workers: int = WORKERS, log=print) -> dict:
    """Keep snapshots up to ``cutoff``, randomise / delete every later row of every point-in-time table
    (M3 sources, v1.1 AFD + NBM qmd, v1.2 LAMP + IFS): the full frame (M3 + v1.1 + v1.2 features) and every
    model's walk-forward predictions (base models, hurdle + ACI, stack) of each configuration must be
    bit-identical. Then the same check with the v1.2 tables read through a planted 1-h availability leak
    must FAIL (negative control)."""
    g11.assert_dev_ts(cutoff, "G1 cutoff")
    folds = ArenaFolds(dt.date(2026, 5, 1), cutoff.date(), warmup_days=28, meta_warmup_days=14)
    until = cutoff.date()

    def fn_for(lamp_avail: str, ifs_avail: str, with_models: bool, end_ts: dt.datetime = cutoff):
        def fn(c):
            c.execute("SET threads = 8")
            spine, _ = m3_run.make_spine(c, "fixed", G1_DATA_START, end_ts.date(), end_ts)
            f = load_features3(c, arena_config("m3", False), spine)
            f = add_v11_features(c, f, spine)
            if lamp_avail == AVAIL and ifs_avail == AVAIL:
                f = add_v12_features(c, f, spine)
            else:  # planted leak: bypass the frame-level assert_pit so that G1 alone has to catch it
                raw = build_v12_raw(c, spine, lamp_avail=lamp_avail, ifs_avail=ifs_avail)
                f = derive_v12(f.merge(raw, on=KEY, how="left").copy())
            parts = [f]
            if with_models:
                for fs, agn, hfs in configs:
                    cfg = arena_config(fs, agn, folds=folds, workers=workers, hurdle_fs=hfs)
                    preds, _ = walk_forward3(c, f, cfg, until=until, log=lambda *_: None)
                    tag = f"{fs}{'+A' if agn else ''}{'|h=' + hfs if hfs else ''}"
                    parts.append(preds.rename(columns={k: f"{k}@{tag}" for k in preds.columns if k != "snapshot_id"}))
            out = parts[0]
            for p in parts[1:]:
                out = out.merge(p, on="snapshot_id", how="left")
            return out.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)
        return fn

    first: dict = {}
    fn = fn_for(AVAIL, AVAIL, True)

    def keep(c):
        r = fn(c)
        first.setdefault("frame", r)
        return r

    t = time.time()
    work = leakage._clone(dev)
    work.execute("DELETE FROM decision_snapshots WHERE as_of_ts > ?", [cutoff.replace(tzinfo=None)])
    rep = leakage.assert_future_perturbation_invariant(work, keep, cutoff, tables=G1_TABLES, trials=trials,
                                                       seed=m3_run.SEED)
    base = first["frame"]
    from sports.features.v12_names import V12_BRACKET_COLUMNS, V12_EVENT_COLUMNS

    v12cols = [c for c in V12_EVENT_COLUMNS + V12_BRACKET_COLUMNS if c in base]
    pc = [c for c in base.columns if c.startswith("p_") and "@" in c]
    out = {"cutoff": cutoff.isoformat(), "trials": rep.trials, "digest": rep.baseline_digest,
           "future_rows": rep.future_rows, "past_rows": rep.past_rows, "rows": int(len(base)),
           "n_columns": int(base.shape[1]), "v12_feature_columns": len(v12cols),
           "v12_non_null": {c: int(base[c].notna().sum()) for c in v12cols},
           "predictions_compared": {c: int(base[c].notna().sum()) for c in pc},
           "configs": [f"{fs}{' (agnostic)' if a else ''}{' hurdle=' + h if h else ''}" for fs, a, h in configs],
           "blocks": len(folds.blocks(until)), "seconds": round(time.time() - t, 1), "passed": True}
    log(f"G1 {json.dumps({k: v for k, v in out.items() if k not in ('v12_non_null', 'predictions_compared')}, default=str)}")
    # negative controls: a reader that trusts an earlier time than the true availability must be caught.
    # LAMP: 1 h early at the main cutoff (the 23:30Z bulletin, available 23:40Z, leaks into 23:00Z decisions);
    # IFS: 6 h early with the cutoff at 19:00Z (the 12Z run, available 19:45Z, leaks into 15Z..19Z decisions).
    controls = {}
    ifs_cut = cutoff.replace(hour=19)
    for tab, la, ia, cut in (("lamp_hourly", "(r.available_at_ts - INTERVAL 1 HOUR)", AVAIL, cutoff),
                             ("ifs_point", AVAIL, "(r.available_at_ts - INTERVAL 6 HOUR)", ifs_cut)):
        w = leakage._clone(dev)
        w.execute("DELETE FROM decision_snapshots WHERE as_of_ts > ?", [cut.replace(tzinfo=None)])
        t1 = time.time()
        try:
            leakage.assert_future_perturbation_invariant(w, fn_for(la, ia, False, cut), cut, tables=G1_TABLES,
                                                         trials=1, seed=m3_run.SEED)
            caught, msg = False, "NOT CAUGHT"
        except leakage.FutureLeakageError as e:
            caught, msg = True, str(e)[:200]
        controls[tab] = {"caught": caught, "cutoff": cut.isoformat(), "reader": la if tab == "lamp_hourly" else ia,
                         "message": msg, "seconds": round(time.time() - t1, 1)}
        log(f"G1 planted leak in {tab}: caught={caught}")
        w.close()
    out["planted_leak_controls"] = controls
    out["passed"] = out["passed"] and all(v["caught"] for v in controls.values())
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sports.v12.run")
    p.add_argument("--db", default=DEFAULT_DB)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("frame")
    f.add_argument("--refresh", action="store_true")
    s2 = sub.add_parser("steps")
    s2.add_argument("specs", nargs="+")
    g = sub.add_parser("g1")
    g.add_argument("configs", nargs="+")
    g.add_argument("--trials", type=int, default=3)
    a = p.parse_args(argv)
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    dev = dev_store(a.db, log=log)
    if a.cmd == "frame":
        fr = load_frame(dev, refresh=a.refresh, log=log)
        log(f"frame {fr.shape} dates {fr['climate_date'].min()}..{fr['climate_date'].max()}")
        c1 = export_candles(dev, fr.loc[fr["climate_date"] >= guard.SCORE_START, "market_ticker"].tolist())
        log(f"1-min candles {len(c1)}")
    elif a.cmd == "steps":
        fr = load_frame(dev, log=log)
        for x in a.specs:
            name, spec = x.split("=", 1)
            fs, agn, hfs = parse_spec(spec)
            run_step(dev, fr, name, fs, agn, hurdle_fs=hfs, log=log)
    else:
        res = v12_leakage_proof(dev, [parse_spec(x) for x in a.configs], trials=a.trials, log=log)
        (V12_CACHE / "g1_v12.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    dev.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
