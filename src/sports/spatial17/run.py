"""17-city spatial OOS: frozen artifact, feature frame, predictions, leakage proof (scoring is ``spatial17.score``).

    python -m sports.spatial17.run artifact   # read-only copy of the live challenger's model files, sha256-checked
    python -m sports.spatial17.run frame      # agn_features (the live challenger's feature path) on the OOS store
    python -m sports.spatial17.run predict    # frozen LiveAgnStack on every OOS row (twice, independent fits)
    python -m sports.spatial17.run g1 --cutoff 2026-11-10T20:00   # future-perturbation proof + planted leaks

Everything runs inside ``unlock.scope17()``. Nothing is ever fitted on an out-of-sample row: the only fit is the
live class's deterministic base-model refit from the frozen development ``train.parquet`` (stack weights and ACI
temperature are loaded, not fitted). ``predict`` refuses to run once the ledger holds the scored entry.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import time

import duckdb
import numpy as np
import pandas as pd

from sports.candidate.frames import sha256
from sports.contracts import leakage
from sports.contracts.schemas import POINT_IN_TIME_TABLES
from sports.spatial import unlock

from . import config as C

SEED = 20261220
G1_TABLES = POINT_IN_TIME_TABLES  # nwp_point_forecasts, asos_observations, cli_reports, dsm_reports, kalshi_candles
G1_CUTOFFS = ("2026-11-10T20:00:00", "2026-11-10T22:00:00")
PLANTED_LEAKS = (("asos_observations", 1), ("nwp_point_forecasts", 6))  # (table, hours read early)


class Spatial17Leak(AssertionError):
    """A development station, a foreign series or a row outside the frozen window reached the 17-city run."""


class LedgerRefused(AssertionError):
    """The 17-city test was already scored; it may not be re-run."""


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
    e = [x for x in ledger_entries() if x.get("test") == C.TEST_NAME and x.get("status") == "scored"]
    if e:
        raise LedgerRefused(f"the 17-city test was already scored at {e[0].get('scored_at')}; refusing to re-run")


def ledger_record(entry: dict) -> None:
    for p in (C.LEDGER, C.ROOT_LEDGER):
        d = json.loads(p.read_text()) if p.exists() else {"entries": []}
        d["entries"].append(entry)
        p.write_text(json.dumps(d, indent=1, default=str) + "\n")


# --------------------------------------------------------------------------
# frozen artifact
# --------------------------------------------------------------------------
def copy_artifact(src=None, dst=None, log=print) -> dict:
    """Read-only copy of the live challenger's model files; accepted only with the frozen sha256 values."""
    spec = C.frozen()["candidate"]["probabilities"]
    src, dst = (src or C.LIVE_ARTIFACT), (dst or C.ARTIFACT_DIR)
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("train.parquet", "stack.pkl", "manifest.json"):
        shutil.copyfile(src / name, dst / name)  # reads the source, never writes it
    return verify_artifact(dst, spec, log)


def verify_artifact(d=None, spec: dict | None = None, log=print) -> dict:
    d = d or C.ARTIFACT_DIR
    spec = spec or C.frozen()["candidate"]["probabilities"]
    got = {n: sha256(d / n) for n in ("train.parquet", "stack.pkl")}
    if got != spec["artifact_sha256"]:
        raise Spatial17Leak(f"artifact sha256 {got} != frozen {spec['artifact_sha256']}")
    man = json.loads((d / "manifest.json").read_text())
    if man["train_sha256"] != got["train.parquet"] or man["stack_sha256"] != got["stack.pkl"]:
        raise Spatial17Leak("manifest hashes disagree with the files")
    if man["model_config_sha256"] != spec["model_config_sha256"]:
        raise Spatial17Leak("artifact model configuration is not d1_m3_agn")
    for k, v in spec["artifact_facts"].items():
        if man[k] != v:
            raise Spatial17Leak(f"artifact manifest {k} = {man[k]!r} != frozen {v!r}")
    tr = pd.read_parquet(d / "train.parquet", columns=["station_id", "climate_date"])
    st = sorted(set(tr["station_id"]))
    mx = pd.to_datetime(tr["climate_date"]).max().date()
    if st != sorted(C.DEV_STATIONS) or mx > C.TRAIN_END_MAX:
        raise Spatial17Leak(f"artifact trained on {st} up to {mx}")
    out = {"sha256": got, "train_stations": st, "train_max_climate_date": str(mx), "train_rows": int(len(tr)),
           **{k: man[k] for k in ("model", "step", "frozen_block_start", "train_end", "aci_tau", "stack_weights")}}
    log(f"artifact verified: {json.dumps({k: v for k, v in out.items() if k != 'stack_weights'}, default=str)}")
    return out


def load_model(log=print):
    """The live daemon's class, fitted once from the frozen development rows (deterministic seeds)."""
    from sports.shadow.agn_runtime import LiveAgnStack

    verify_artifact(log=log)
    man = json.loads((C.ARTIFACT_DIR / "manifest.json").read_text())
    t = time.time()
    ls = LiveAgnStack(C.ARTIFACT_DIR, man, cache_root=C.ARTIFACT_ROOT, history=None, fit_now=True)
    if ls.models is None:
        raise RuntimeError(f"frozen base-model fit failed: {ls.fit_error}")
    log(f"frozen base models fitted from train.parquet in {time.time() - t:.0f}s (tau {ls.tau})")
    return ls


# --------------------------------------------------------------------------
# store
# --------------------------------------------------------------------------
def _tables(con) -> list[str]:
    return [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' "
                                      "AND table_type = 'BASE TABLE' ORDER BY table_name").fetchall()]


def assert_oos_store(con) -> dict:
    """Only the 17 stations / series, Kalshi only inside the scored window, nothing of a development city."""
    tabs = set(_tables(con))
    out = {}
    for t in ("asos_observations", "nwp_point_forecasts", "cli_reports", "dsm_reports", "decision_snapshots"):
        if t in tabs:
            s = {r[0] for r in con.execute(f"SELECT DISTINCT station_id FROM {t}").fetchall()}
            if s - set(C.STATIONS):
                raise Spatial17Leak(f"{t} holds {sorted(s - set(C.STATIONS))}")
            out[t] = int(con.execute(f"SELECT count(*) FROM {t}").fetchone()[0])
    ser = {r[0] for r in con.execute("SELECT DISTINCT series_ticker FROM kalshi_markets").fetchall()}
    if ser - set(C.SERIES):
        raise Spatial17Leak(f"kalshi_markets holds {sorted(ser - set(C.SERIES))}")
    lo, hi = con.execute("SELECT min(climate_date), max(climate_date) FROM kalshi_markets").fetchone()
    if lo < C.SCORE_START or hi > C.SCORE_END:
        raise Spatial17Leak(f"kalshi markets {lo}..{hi} outside {C.SCORE_START}..{C.SCORE_END}")
    tk = {r[0].split("-", 1)[0] for r in con.execute("SELECT DISTINCT market_ticker FROM kalshi_candles").fetchall()}
    if tk - set(C.SERIES):
        raise Spatial17Leak(f"kalshi_candles holds {sorted(tk - set(C.SERIES))}")
    out["kalshi_markets"] = int(con.execute("SELECT count(*) FROM kalshi_markets").fetchone()[0])
    out["kalshi_climate_dates"] = [str(lo), str(hi)]
    return out


def oos_store(log=print) -> duckdb.DuckDBPyConnection:
    """In-memory copy of the isolated store (read-only source) plus the empty AFD table the v1.1 builder reads."""
    from sports.v11.ingest import AFD_DDL

    assert unlock.active("oos17")
    base = duckdb.connect(str(C.OOS_DB), read_only=True)
    st = duckdb.connect(":memory:")
    for t in _tables(base):
        arrow = base.execute(f"SELECT * FROM {t}").to_arrow_table()
        st.register("_s", arrow)
        st.execute(f"CREATE TABLE {t} AS SELECT * FROM _s")
        st.unregister("_s")
    base.close()
    st.execute(AFD_DDL)
    st.execute("SET threads = 8")
    log(f"OOS store {assert_oos_store(st)}")
    return st


# --------------------------------------------------------------------------
# features, predictions
# --------------------------------------------------------------------------
def features(con) -> pd.DataFrame:
    """The live challenger's feature path (``agn_runtime.agn_features``) over the store's decision snapshots."""
    from sports.shadow.agn_runtime import agn_config, agn_features

    return agn_features(con, agn_config(workers=1))


def predict_rows(ls, f: pd.DataFrame) -> pd.DataFrame:
    from sports.shadow.stack_runtime import STACK_COLS

    p = ls.predict_frame(f)
    base = ls.last_base.reset_index(drop=True)
    if not (base["snapshot_id"].to_numpy() == f.reset_index(drop=True)["snapshot_id"].to_numpy()).all():
        raise RuntimeError("prediction rows out of order")
    out = base[["snapshot_id"] + [c for c in STACK_COLS if c != "p_market"]].copy()
    out["p_hybrid_stack"] = np.asarray(p, dtype="float64")
    return out


def build_frame(log=print) -> dict:
    t0 = time.time()
    st = oos_store(log)
    f = features(st)
    f = f[(f["climate_date"] >= C.SCORE_START) & (f["climate_date"] <= C.SCORE_END)].reset_index(drop=True)
    if set(f["station_id"]) - set(C.STATIONS):
        raise Spatial17Leak(f"frame stations {sorted(set(f['station_id']))}")
    f.to_parquet(C.OOS_FRAME, index=False)
    st.register("_tk", pd.DataFrame({"t": sorted(set(f["market_ticker"]))}))
    c1 = st.execute("""
        SELECT c.market_ticker, c.end_period_ts, CAST(c.yes_bid_close AS DOUBLE) AS bid_close,
               CAST(c.yes_ask_close AS DOUBLE) AS ask_close, CAST(c.price_low AS DOUBLE) AS price_low,
               CAST(c.price_high AS DOUBLE) AS price_high, CAST(c.volume AS DOUBLE) AS volume, c.available_at_ts
        FROM kalshi_candles c JOIN _tk ON c.market_ticker = _tk.t
        WHERE c.period_interval_min = 1 ORDER BY 1, 2""").df()
    st.unregister("_tk")
    c1.to_parquet(C.OOS_CANDLES, index=False)
    ev = f.drop_duplicates(["event_ticker", "as_of_ts"])
    out = {"rows": int(len(f)), "columns": int(f.shape[1]),
           "dates": [str(f["climate_date"].min()), str(f["climate_date"].max())],
           "event_snapshots": int(len(ev)), "per_station_event_snapshots": ev.groupby("station_id").size().to_dict(),
           "per_station_dates": ev.groupby("station_id")["climate_date"].nunique().to_dict(),
           "candles_1m": int(len(c1)), "candle_markets": int(c1["market_ticker"].nunique()),
           "frame_sha256": sha256(C.OOS_FRAME), "candles_sha256": sha256(C.OOS_CANDLES),
           "seconds": round(time.time() - t0, 1)}
    st.close()
    (C.OOS_LOGS / "frame.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    log(json.dumps(out, default=str))
    return out


def predict(log=print) -> dict:
    """Frozen predictions for every OOS row, twice from two independent base-model fits (must be bit-identical),
    then the common evaluation set (oracle auto-pass, label, market coverage, every model present, one winner)."""
    from sports.backtest import arena_score
    from sports.backtest.arena3 import M3_ALL, M3_PCOL
    from sports.shadow.agn_runtime import agn_config
    from sports.v11.run import EVAL_KEEP

    assert_unscored()
    C.frozen()
    t0 = time.time()
    f = pd.read_parquet(C.OOS_FRAME)
    f["climate_date"] = pd.to_datetime(f["climate_date"]).dt.date
    if set(f["station_id"]) - set(C.STATIONS):
        raise Spatial17Leak("frame holds a non-OOS station")
    art = verify_artifact(log=log)
    runs = []
    for k in range(2):
        ls = load_model(log)
        runs.append(predict_rows(ls, f))
        del ls
    a, b = runs
    same = all(np.array_equal(a[c].to_numpy(dtype="float64"), b[c].to_numpy(dtype="float64"), equal_nan=True)
               for c in a.columns if c != "snapshot_id")
    if not same:
        raise RuntimeError("two independent fits of the frozen base models gave different OOS predictions")
    a.to_parquet(C.OOS_PRED, index=False)
    st = oos_store(log)
    cfg = agn_config()
    models = {m: M3_PCOL[m] for m in M3_ALL}
    ev, cov = arena_score.eval_frame(st, f, a, models, C.SCORE_START, C.SCORE_END, cfg.market.max_quote_age_min)
    st.close()
    keep = [c for c in ev.columns if c in EVAL_KEEP or (c.startswith("p_") and not c.startswith("p_market_lag"))]
    ev = ev[keep].copy()
    ev.to_parquet(C.OOS_EVAL, index=False)
    out = {"artifact": art, "rows_predicted": int(len(a)), "two_fits_bit_identical": same,
           "pred_sha256": sha256(C.OOS_PRED), "eval_sha256": sha256(C.OOS_EVAL), "coverage": cov,
           "eval_rows": int(len(ev)), "eval_event_snapshots": int(ev.drop_duplicates(["event_ticker", "as_of_ts"]).shape[0]),
           "eval_dates": [str(ev["climate_date"].min()), str(ev["climate_date"].max())],
           "seconds": round(time.time() - t0, 1)}
    (C.OOS_LOGS / "predict.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    log(json.dumps({k: v for k, v in out.items() if k != "artifact"}, default=str))
    return out


# --------------------------------------------------------------------------
# G1: future-perturbation proof on the OOS store, with planted leaks
# --------------------------------------------------------------------------
def g1_store(st, cutoff: dt.datetime) -> duckdb.DuckDBPyConnection:
    """The rows a snapshot of the two days before ``cutoff`` can need (40 days of history; 7 days of future rows,
    so that the perturbation is never vacuous); decision snapshots of those two days only."""
    cut = cutoff.replace(tzinfo=None)
    lo_ts, hi_ts = cut - dt.timedelta(days=40), cut + dt.timedelta(days=7)
    d_lo, d_hi = (cut - dt.timedelta(days=3)).date(), (cut + dt.timedelta(days=1)).date()
    w = duckdb.connect(":memory:")
    w.execute("SET threads = 1")
    for t in _tables(st):
        cols = {r[0] for r in st.execute(f"DESCRIBE {t}").fetchall()}
        if t == "decision_snapshots":
            q, args = "SELECT * FROM decision_snapshots WHERE as_of_ts > ? AND as_of_ts <= ?", [cut - dt.timedelta(days=2), cut]
        elif t == "kalshi_candles":
            q, args = ("SELECT * FROM kalshi_candles WHERE market_ticker IN (SELECT ticker FROM kalshi_markets "
                       "WHERE climate_date BETWEEN ? AND ?)", [d_lo, d_hi])
        elif "available_at_ts" in cols:
            q, args = f"SELECT * FROM {t} WHERE available_at_ts BETWEEN ? AND ?", [lo_ts, hi_ts]
        elif "climate_date" in cols:
            q, args = f"SELECT * FROM {t} WHERE climate_date BETWEEN ? AND ?", [d_lo, d_hi]
        else:
            q, args = f"SELECT * FROM {t}", []
        arrow = st.execute(q + " ORDER BY ALL", args).to_arrow_table()
        w.register("_s", arrow)
        w.execute(f"CREATE TABLE {t} AS SELECT * FROM _s")
        w.unregister("_s")
    return w


def _fn(ls, leak: tuple[str, int] | None = None):
    def fn(c):
        if leak is not None:  # planted leak: the reader sees every row of ``table`` ``hours`` early
            c = leakage._clone(c)
            c.execute(f"UPDATE {leak[0]} SET available_at_ts = available_at_ts - INTERVAL {int(leak[1])} HOUR")
        f = features(c)
        if f.empty:
            raise RuntimeError("G1 spine is empty")
        p = predict_rows(ls, f)
        out = f.merge(p.rename(columns={k: f"{k}@d1" for k in p.columns if k != "snapshot_id"}), on="snapshot_id")
        return out.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)
    return fn


def leakage_proof(cutoff: dt.datetime, trials: int = 3, log=print) -> dict:
    t0 = time.time()
    st = oos_store(log)
    w = g1_store(st, cutoff)
    st.close()
    ls = load_model(log)
    rep = leakage.assert_future_perturbation_invariant(w, _fn(ls), cutoff, tables=G1_TABLES, trials=trials, seed=SEED)
    base = _fn(ls)(w)
    out = {"cutoff": cutoff.isoformat(), "trials": rep.trials, "digest": rep.baseline_digest,
           "future_rows": rep.future_rows, "past_rows": rep.past_rows, "rows": int(len(base)),
           "event_snapshots": int(base.drop_duplicates(["event_ticker", "as_of_ts"]).shape[0]),
           "stations": sorted(set(base["station_id"])), "n_columns": int(base.shape[1]),
           "anchors_at_cutoff": sorted({str(r) for r in base.loc[base["as_of_ts"] == pd.Timestamp(cutoff.replace(tzinfo=None)), "station_id"]}),
           "passed": True}
    log(f"G1 main proof passed: {json.dumps({k: v for k, v in out.items() if k != 'past_rows'}, default=str)}")
    controls = {}
    for table, hours in PLANTED_LEAKS:
        t1 = time.time()
        try:
            leakage.assert_future_perturbation_invariant(w, _fn(ls, (table, hours)), cutoff, tables=G1_TABLES,
                                                         trials=1, seed=SEED)
            caught, msg = False, "NOT CAUGHT"
        except leakage.FutureLeakageError as e:
            caught, msg = True, str(e)[:240]
        controls[f"{table}-{hours}h"] = {"caught": caught, "message": msg, "seconds": round(time.time() - t1, 1)}
        log(f"G1 planted leak {table} read {hours} h early: caught={caught}")
    w.close()
    out["planted_leak_controls"] = controls
    out["passed"] = out["passed"] and all(v["caught"] for v in controls.values())
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sports.spatial17.run")
    p.add_argument("cmd", choices=["artifact", "frame", "predict", "g1"])
    p.add_argument("--cutoff", default=G1_CUTOFFS[0])
    p.add_argument("--trials", type=int, default=3)
    a = p.parse_args(argv)
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    C.OOS_LOGS.mkdir(parents=True, exist_ok=True)
    C.frozen()
    with unlock.scope17():
        if a.cmd == "artifact":
            res = copy_artifact(log=log)
            (C.OOS_LOGS / "artifact.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
        elif a.cmd == "frame":
            build_frame(log)
        elif a.cmd == "predict":
            predict(log)
        else:
            cut = dt.datetime.fromisoformat(a.cutoff).replace(tzinfo=dt.timezone.utc)
            res = leakage_proof(cut, a.trials, log)
            (C.OOS_LOGS / f"g1_{cut:%Y%m%dT%H%M}.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
