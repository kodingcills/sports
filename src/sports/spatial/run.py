"""One-shot spatial out-of-sample run: frame, predictions, leakage proof (scoring is ``sports.spatial.score``).

    python -m sports.spatial.run frame      # KPHL / KLAX feature frame (M3 + v1.1 + v1.2 code) and 1-minute candles
    python -m sports.spatial.run predict    # dev-only walk-forward of s4_agn and d1_m3_agn, applied to KPHL / KLAX
    python -m sports.spatial.run g1         # G1 future-perturbation proof on a dev + OOS store, planted leaks

Everything runs inside ``unlock.scope()``. ``predict`` refuses to run once the ledger holds the scored entry.

Inputs: the isolated OOS store / side stores under ``config.OOS_DIR`` (read-only here), the root development store
``SPORTS_DATA_DIR/sports.duckdb`` (``read_only=True``: point-in-time CLI training labels; G1 copies it into memory),
and the stored Challenger v1.2 development frame and predictions (``SPATIAL_V12_DATA``, read-only).

Why the development rows are re-predicted: the v1.2 run did not keep its fitted models, so the frozen models are
re-fitted on exactly the frozen development rows. Their development predictions must equal the stored, sha256-
registered ``s4_agn`` / ``d1_m3_agn`` predictions; the result of that check is recorded with the predictions.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time

import duckdb
import numpy as np
import pandas as pd

from sports.backtest import arena_score, m3_run
from sports.backtest.arena import ArenaFolds
from sports.backtest.arena3 import M3_ALL, M3_PCOL, load_features3
from sports.candidate.frames import sha256
from sports.contracts import leakage
from sports.v11 import guard as g11
from sports.v11.features import add_v11_features
from sports.v11.ingest import AFD_DDL, load_side_tables
from sports.v11.run import EVAL_KEEP, arena_config
from sports.v12 import guard as g12
from sports.v12 import run as v12run
from sports.v12.features import AVAIL, KEY, add_v12_features, build_v12_raw
from sports.v12.features import derive as derive_v12

from . import config as C
from . import unlock
from .walk import SpatialLeak, walk_forward3_spatial

WORKERS = 3
PROB_COLS = ("p_market", "p_emos_plus", "p_lgbm_residual", "p_catboost_residual", "p_mlx_dist_net",
             "p_hurdle_bqn_raw", "p_hurdle_bqn", "p_hybrid_stack")


class LedgerRefused(AssertionError):
    """The spatial OOS test was already scored; it may not be re-run."""


# --------------------------------------------------------------------------
# ledger
# --------------------------------------------------------------------------
def ledger_entries() -> list[dict]:
    out = []
    for p in (C.LEDGER, C.ROOT_LEDGER):
        if p.exists():
            out += json.loads(p.read_text()).get("entries", [])
    return out


def assert_unscored() -> None:
    e = [x for x in ledger_entries() if x.get("test") == "spatial_oos_phl_lax" and x.get("status") == "scored"]
    if e:
        raise LedgerRefused(f"the spatial OOS test was already scored at {e[0].get('scored_at')}; refusing to re-run")


def ledger_record(entry: dict) -> None:
    for p in (C.LEDGER, C.ROOT_LEDGER):
        d = json.loads(p.read_text()) if p.exists() else {"entries": []}
        d["entries"].append(entry)
        p.write_text(json.dumps(d, indent=1, default=str) + "\n")


# --------------------------------------------------------------------------
# stores
# --------------------------------------------------------------------------
def oos_store(log=print) -> duckdb.DuckDBPyConnection:
    """In-memory OOS store: the development-window filter of ``v12.run.filtered_dev_store`` on the isolated store,
    plus the OOS LAMP / IFS side tables. AFD / NBM qmd (v1.1 ``afd`` / ``ens`` groups) are not inputs of s4 or d1
    and are not ingested: ``afd_products`` is created empty, no NBM_QMD rows exist."""
    assert unlock.active()
    base = duckdb.connect(str(g11.assert_path(C.OOS_DB)), read_only=True)
    st = v12run.filtered_dev_store(base)
    base.close()
    st.execute(AFD_DDL)
    side = v12run.load_v12_side(st, lamp=C.OOS_LAMP, ifs=C.OOS_IFS)
    g = g11.assert_dev_store(st)
    for t in ("asos_observations", "nwp_point_forecasts", "cli_reports", "dsm_reports", "decision_snapshots",
              "lamp_hourly", "ifs_point"):
        s = {r[0] for r in st.execute(f"SELECT DISTINCT station_id FROM {t}").fetchall()}
        if s - set(C.STATIONS):
            raise SpatialLeak(f"OOS store table {t} holds {sorted(s - set(C.STATIONS))}")
    ser = {r[0] for r in st.execute("SELECT DISTINCT series_ticker FROM kalshi_markets").fetchall()}
    if ser - set(C.SERIES):
        raise SpatialLeak(f"OOS store holds series {sorted(ser - set(C.SERIES))}")
    log(f"OOS store {g} side {side}")
    return st


def label_store(log=print) -> duckdb.DuckDBPyConnection:
    """Point-in-time CLI training labels of the five development stations only (root store, read-only)."""
    base = duckdb.connect(str(g11.assert_path(C.DEV_DB)), read_only=True)
    cut = g12.DEV_DATA_CUTOFF.replace(tzinfo=None)
    arrow = base.execute("SELECT * FROM cli_reports WHERE available_at_ts <= ? ORDER BY ALL", [cut]).to_arrow_table()
    base.close()
    con = duckdb.connect(":memory:")
    con.register("_c", arrow)
    con.execute("CREATE TABLE cli_reports AS SELECT * FROM _c")
    con.unregister("_c")
    st = {r[0] for r in con.execute("SELECT DISTINCT station_id FROM cli_reports").fetchall()}
    if st - set(C.DEV_STATIONS):
        raise SpatialLeak(f"label store holds {sorted(st - set(C.DEV_STATIONS))}")
    n, mx = con.execute("SELECT count(*), max(available_at_ts) FROM cli_reports").fetchone()
    log(f"label store: {n} development CLI rows, stations {sorted(st)}, max available {mx}")
    return con


def combined_store(log=print) -> duckdb.DuckDBPyConnection:
    """Development store (root, filtered, with its v1.1 / v1.2 side tables) plus every OOS row: the store G1 perturbs."""
    assert unlock.active()
    base = duckdb.connect(str(g11.assert_path(C.DEV_DB)), read_only=True)
    dev = v12run.filtered_dev_store(base)
    base.close()
    s11 = load_side_tables(dev, store=C.DEV_V11_STORE)
    s12 = v12run.load_v12_side(dev, lamp=C.DEV_LAMP, ifs=C.DEV_IFS)
    oos = oos_store(log)
    tabs = [r[0] for r in oos.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' "
                                      "AND table_type = 'BASE TABLE' ORDER BY 1").fetchall()]
    added = {}
    for t in tabs:
        if t in ("model_predictions", "scorecard_runs", "ingest_meta", "nwp_publish_lags"):
            continue
        arrow = oos.execute(f"SELECT * FROM {t}").to_arrow_table()
        if arrow.num_rows == 0:
            continue
        cols = [r[0] for r in dev.execute(f"DESCRIBE {t}").fetchall()]
        dev.register("_o", arrow)
        dev.execute(f"INSERT INTO {t} ({', '.join(cols)}) SELECT {', '.join(cols)} FROM _o")
        dev.unregister("_o")
        added[t] = arrow.num_rows
    oos.close()
    g = g11.assert_dev_store(dev)
    log(f"combined store {g} dev side {s11} {s12} OOS rows added {added}")
    return dev


# --------------------------------------------------------------------------
# frame
# --------------------------------------------------------------------------
def build_oos_frame(log=print) -> dict:
    t0 = time.time()
    st = oos_store(log)
    f, spine = v12run.build_frame(st, log=log)
    if set(f["station_id"]) != set(C.STATIONS):
        raise SpatialLeak(f"OOS frame stations {sorted(set(f['station_id']))}")
    C.OOS_FRAME.parent.mkdir(parents=True, exist_ok=True)
    f.to_parquet(C.OOS_FRAME, index=False)
    sc = f[f["climate_date"] >= C.SCORE_START]
    st.register("_tk", pd.DataFrame({"t": sorted(set(sc["market_ticker"]))}))
    c1 = st.execute("""
        SELECT c.market_ticker, c.end_period_ts, CAST(c.yes_bid_close AS DOUBLE) AS bid_close,
               CAST(c.yes_ask_close AS DOUBLE) AS ask_close, CAST(c.price_low AS DOUBLE) AS price_low,
               CAST(c.price_high AS DOUBLE) AS price_high, CAST(c.volume AS DOUBLE) AS volume, c.available_at_ts
        FROM kalshi_candles c JOIN _tk ON c.market_ticker = _tk.t
        WHERE c.period_interval_min = 1 ORDER BY 1, 2""").df()
    st.unregister("_tk")
    g11.assert_frame_ts(c1, "available_at_ts", "OOS 1-min candles")
    c1.to_parquet(C.OOS_CANDLES, index=False)
    ev = sc.drop_duplicates(list(KEY))
    out = {"rows": int(len(f)), "columns": int(f.shape[1]), "dates": [str(f["climate_date"].min()),
                                                                      str(f["climate_date"].max())],
           "scored_window_rows": int(len(sc)), "scored_window_event_snapshots": int(len(ev)),
           "per_station_event_snapshots": ev.groupby("station_id").size().to_dict(),
           "per_station_dates": ev.groupby("station_id")["climate_date"].nunique().to_dict(),
           "candles_1m": int(len(c1)), "candle_markets": int(c1["market_ticker"].nunique()),
           "lamp_missing_event_snapshots": int((ev["has_lamph"] == 0).sum()),
           "lamp_missing_by_station": ev[ev["has_lamph"] == 0].groupby("station_id").size().to_dict(),
           "lamp_missing_dates": sorted({str(d) for d in ev.loc[ev["has_lamph"] == 0, "climate_date"]}),
           "ifs_missing_event_snapshots": int((ev["has_ifs"] == 0).sum()),
           "ifs_missing_dates": sorted({str(d) for d in ev.loc[ev["has_ifs"] == 0, "climate_date"]}),
           "seconds": round(time.time() - t0, 1)}
    st.close()
    (C.OOS_LOGS / "frame.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    log(json.dumps({k: v for k, v in out.items() if "dates" not in k or k == "dates"}, default=str))
    return out


def load_dev_frame() -> pd.DataFrame:
    f = pd.read_parquet(g12.assert_path(C.DEV_FRAME))
    f["climate_date"] = pd.to_datetime(f["climate_date"]).dt.date
    if set(f["station_id"]) - set(C.DEV_STATIONS):
        raise SpatialLeak("development frame holds non-development stations")
    return f


def load_oos_frame(dev: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The OOS frame with the development frame's column set, order and dtypes (an all-NaN column written with
    another dtype, e.g. the never-ingested NBM-qmd availability, and an integer column without NaN that the
    development frame stores as float because it has NaN there, are cast; any other difference is refused)."""
    f = pd.read_parquet(g12.assert_path(C.OOS_FRAME))
    f["climate_date"] = pd.to_datetime(f["climate_date"]).dt.date
    g12.assert_frame(f, name="OOS frame")
    if set(f.columns) != set(dev.columns):
        raise ValueError(f"OOS frame columns differ from the development frame: "
                         f"{sorted(set(f.columns) ^ set(dev.columns))[:10]}")
    f = f[list(dev.columns)]
    cast = {}
    for c in dev.columns:
        if f[c].dtype != dev[c].dtype:
            lossless_int = (pd.api.types.is_integer_dtype(f[c]) and pd.api.types.is_float_dtype(dev[c])
                            and bool((f[c].astype(dev[c].dtype).astype(f[c].dtype) == f[c]).all()))
            if not (f[c].isna().all() or lossless_int):  # e.g. obs_n: int64 without NaN here, float64 with NaN in dev
                raise ValueError(f"OOS frame column {c}: dtype {f[c].dtype} != development {dev[c].dtype}")
            cast[c] = dev[c].dtype
    if cast:
        f = f.astype(cast)
    return f, {"cast_columns": {c: str(t) for c, t in sorted(cast.items())}}


# --------------------------------------------------------------------------
# predictions
# --------------------------------------------------------------------------
def reproduce(pdev: pd.DataFrame, name: str) -> dict:
    path = C.DEV_STEPS / f"{name}.parquet"
    got = sha256(path)
    if got != C.DEV_STEP_SHA256[f"{name}.parquet"]:
        raise g12.DevGuardViolation(f"{path.name}: sha256 {got} != registered")
    s = pd.read_parquet(path)
    x = pdev.set_index("snapshot_id").reindex(s["snapshot_id"].to_numpy())
    out = {"stored_rows": int(len(s)), "missing": int(x.index.isna().sum()), "sha256": got, "columns": {}}
    for c in PROB_COLS:
        if c == "p_market" or c not in s.columns:
            continue
        a, b = x[c].to_numpy(dtype="float64"), s[c].to_numpy(dtype="float64")
        nan_eq = bool(np.array_equal(np.isnan(a), np.isnan(b)))
        m = ~np.isnan(a) & ~np.isnan(b)
        out["columns"][c] = {"max_abs_dp": float(np.max(np.abs(a[m] - b[m]))) if m.any() else 0.0,
                             "bitwise_equal": bool(nan_eq and np.array_equal(a[m], b[m])), "nan_pattern_equal": nan_eq}
    out["bit_identical"] = all(v["bitwise_equal"] for v in out["columns"].values()) and out["missing"] == 0
    return out


def predict(log=print) -> dict:
    assert_unscored()
    C.frozen()
    dev_frame = load_dev_frame()
    oos_frame, cast = load_oos_frame(dev_frame)
    log(f"frames: development {dev_frame.shape}, OOS {oos_frame.shape} {cast}")
    lab = label_store(log)
    st = oos_store(log)
    C.OOS_STEPS.mkdir(parents=True, exist_ok=True)
    res = {"_frames": {"dev": list(dev_frame.shape), "oos": list(oos_frame.shape), **cast}}
    for name, spec in C.STEPS:
        t0 = time.time()
        fs, agn, hfs = v12run.parse_spec(spec)
        cfg = arena_config(fs, agn, workers=WORKERS, hurdle_fs=hfs)
        meta_dev = json.loads((C.DEV_STEPS / f"{name}.json").read_text())
        sha = m3_run.model_config_sha(cfg)
        if sha != meta_dev["model_config_sha256"]:
            raise ValueError(f"{name}: model config sha {sha} != frozen {meta_dev['model_config_sha256']}")
        log(f"[{name}] {spec}: model config sha {sha} (frozen)")
        pdev, poos, diag = walk_forward3_spatial(lab, dev_frame, oos_frame, cfg, log=log)
        rep = reproduce(pdev, name)
        log(f"[{name}] development reproduction: bit_identical={rep['bit_identical']} "
            f"max|dp| {max(v['max_abs_dp'] for v in rep['columns'].values()):.3g}")
        models = {m: M3_PCOL[m] for m in M3_ALL}
        f, cov = arena_score.eval_frame(st, oos_frame, poos, {**models, "hurdle_bqn_raw": "p_hurdle_bqn_raw"},
                                        cfg.folds.stack_start, C.SCORE_END, cfg.market.max_quote_age_min)
        g12.assert_frame(f, name=f"{name} OOS eval frame")
        extra = [c for c in ("has_lamph", "has_ifs") if c in f.columns]
        keep = [c for c in f.columns if c in EVAL_KEEP or (c.startswith("p_") and not c.startswith("p_market_lag"))]
        ev = f[keep + extra].copy()
        ev.to_parquet(C.OOS_STEPS / f"{name}.parquet", index=False)
        pdev.to_parquet(C.OOS_STEPS / f"{name}_dev_refit.parquet", index=False)
        meta = {"name": name, "spec": spec, "model_config_sha256": sha, "coverage": cov, "dev_reproduction": rep,
                "rows": int(len(ev)), "dates": [str(ev["climate_date"].min()), str(ev["climate_date"].max())],
                "train_stations": sorted({s for d in diag["blocks"] for s in d["train_stations"]}),
                "stack_train_stations": sorted({s for d in diag["stack"] for s in d["train_stations"]}),
                "aci_cross_check": diag["aci_cross_check"], "blocks": len(diag["blocks"]),
                "oos_rows_predicted": int(sum(d["oos_test_rows"] for d in diag["blocks"])),
                "seconds": round(time.time() - t0, 1)}
        (C.OOS_STEPS / f"{name}.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
        log(f"[{name}] OOS eval rows {len(ev)} coverage {cov} ({meta['seconds']}s)")
        res[name] = meta
    st.close()
    lab.close()
    return res


# --------------------------------------------------------------------------
# G1 (criterion B6) on the dev + OOS store
# --------------------------------------------------------------------------
G1_CUTOFF = v12run.G1_CUTOFF  # 2026-06-19 23:00 UTC (as the v1.2 proof)
G1_DATA_START = v12run.G1_DATA_START  # 2026-01-01


def spatial_leakage_proof(store, configs: list[tuple[str, bool, str | None]], *, cutoff: dt.datetime = G1_CUTOFF,
                          trials: int = 3, log=print) -> dict:
    """Randomise / delete every row available after ``cutoff`` in every point-in-time table (M3 sources, kalshi
    candles, CLI, AFD, LAMP, IFS) of the dev + OOS store: the M3 + v1.1 + v1.2 features of every row and every
    model's spatial walk-forward predictions (fitted on the development stations, applied to KPHL / KLAX) must be
    bit-identical. Then a LAMP reader 1 h early and an IFS reader 6 h early must be caught on the KPHL / KLAX rows
    alone (negative controls)."""
    g11.assert_dev_ts(cutoff, "G1 cutoff")
    folds = ArenaFolds(dt.date(2026, 5, 1), cutoff.date(), warmup_days=28, meta_warmup_days=14)
    until = cutoff.date()

    def fn_for(lamp_avail: str, ifs_avail: str, with_models: bool, end_ts: dt.datetime, oos_only: bool):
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
                fd = f[f["station_id"].isin(C.DEV_STATIONS)].reset_index(drop=True)
                fo = f[f["station_id"].isin(C.STATIONS)].reset_index(drop=True)
                for fs, agn, hfs in configs:
                    cfg = arena_config(fs, agn, folds=folds, workers=WORKERS, hurdle_fs=hfs)
                    pd_, po_, _ = walk_forward3_spatial(c, fd, fo, cfg, until=until, log=lambda *_: None,
                                                        oos_labels="drop")
                    preds = pd.concat([pd_, po_], ignore_index=True)
                    tag = f"{fs}{'+A' if agn else ''}{'|h=' + hfs if hfs else ''}"
                    parts.append(preds.rename(columns={k: f"{k}@{tag}" for k in preds.columns if k != "snapshot_id"}))
            out = parts[0]
            for p in parts[1:]:
                out = out.merge(p, on="snapshot_id", how="left")
            if oos_only:
                out = out[out["station_id"].isin(C.STATIONS)]
            return out.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)
        return fn

    first: dict = {}
    fn = fn_for(AVAIL, AVAIL, True, cutoff, False)

    def keep(c):
        r = fn(c)
        first.setdefault("frame", r)
        return r

    t = time.time()
    work = leakage._clone(store)
    work.execute("DELETE FROM decision_snapshots WHERE as_of_ts > ?", [cutoff.replace(tzinfo=None)])
    rep = leakage.assert_future_perturbation_invariant(work, keep, cutoff, tables=v12run.G1_TABLES, trials=trials,
                                                       seed=m3_run.SEED)
    work.close()
    base = first["frame"]
    oos = base[base["station_id"].isin(C.STATIONS)]
    pc = [c for c in base.columns if c.startswith("p_") and "@" in c]
    out = {"cutoff": cutoff.isoformat(), "trials": rep.trials, "digest": rep.baseline_digest,
           "future_rows": rep.future_rows, "past_rows": rep.past_rows, "rows": int(len(base)),
           "oos_rows": int(len(oos)), "oos_rows_by_station": oos.groupby("station_id").size().to_dict(),
           "n_columns": int(base.shape[1]),
           "oos_predictions_compared": {c: int(oos[c].notna().sum()) for c in pc},
           "configs": [f"{fs}{' (agnostic)' if a else ''}{' hurdle=' + h if h else ''}" for fs, a, h in configs],
           "blocks": len(folds.blocks(until)), "seconds": round(time.time() - t, 1), "passed": True}
    log(f"G1 {json.dumps({k: v for k, v in out.items() if k != 'oos_predictions_compared'}, default=str)}")
    controls = {}
    ifs_cut = cutoff.replace(hour=19)
    for tab, la, ia, cut in (("lamp_hourly", "(r.available_at_ts - INTERVAL 1 HOUR)", AVAIL, cutoff),
                             ("ifs_point", AVAIL, "(r.available_at_ts - INTERVAL 6 HOUR)", ifs_cut)):
        w = leakage._clone(store)
        w.execute("DELETE FROM decision_snapshots WHERE as_of_ts > ?", [cut.replace(tzinfo=None)])
        t1 = time.time()
        try:
            leakage.assert_future_perturbation_invariant(w, fn_for(la, ia, False, cut, True), cut,
                                                         tables=v12run.G1_TABLES, trials=1, seed=m3_run.SEED)
            caught, msg = False, "NOT CAUGHT"
        except leakage.FutureLeakageError as e:
            caught, msg = True, str(e)[:200]
        controls[tab] = {"caught": caught, "cutoff": cut.isoformat(), "reader": la if tab == "lamp_hourly" else ia,
                         "rows_digested": "KPHL / KLAX only", "message": msg, "seconds": round(time.time() - t1, 1)}
        log(f"G1 planted leak in {tab} (KPHL / KLAX rows only): caught={caught}")
        w.close()
    out["planted_leak_controls"] = controls
    out["passed"] = out["passed"] and all(v["caught"] for v in controls.values())
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sports.spatial.run")
    p.add_argument("cmd", choices=["frame", "predict", "g1"])
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--cutoff-hour", type=int, default=G1_CUTOFF.hour,
                   help="UTC hour of the G1 cutoff on 2026-06-19 (default 23, the v1.2 proof's; 21 is a KPHL 17:00 "
                        "EDT / KLAX 14:00 PDT anchor, where a 1-h-early LAMP read can reach KPHL / KLAX decisions)")
    a = p.parse_args(argv)
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    C.OOS_LOGS.mkdir(parents=True, exist_ok=True)
    C.frozen()
    with unlock.scope():
        if a.cmd == "frame":
            build_oos_frame(log)
        elif a.cmd == "predict":
            res = predict(log)
            (C.OOS_LOGS / "predict.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
        else:
            st = combined_store(log)
            fs, agn, hfs = v12run.parse_spec(C.S4_SPEC)
            cut = G1_CUTOFF.replace(hour=a.cutoff_hour)
            res = spatial_leakage_proof(st, [(fs, agn, hfs)], cutoff=cut, trials=a.trials, log=log)
            st.close()
            name = "g1.json" if a.cutoff_hour == G1_CUTOFF.hour else f"g1_h{a.cutoff_hour:02d}.json"
            (C.OOS_LOGS / name).write_text(json.dumps(res, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
