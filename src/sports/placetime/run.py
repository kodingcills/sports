"""Place-versus-time diagnostic: frozen artifact, feature frames, predictions, leakage proof (scoring: ``.score``).

    python -m sports.placetime.run artifact            # read-only copy of the live challenger's model, sha256-checked
    python -m sports.placetime.run frame <store>       # agn_features (the live challenger's feature path) per store
    python -m sports.placetime.run predict <store>     # frozen LiveAgnStack twice (bit-identical) + evaluation set
    python -m sports.placetime.run g1 <store> --cutoff 2026-11-10T20:00:00

The feature, prediction and G1 code is ``sports.spatial17.run``'s, unchanged; only the store, its station / series
set and its Kalshi window differ. Nothing is fitted on any store row: the only fit is the live class's deterministic
base-model refit from the frozen development ``train.parquet`` (stack weights and ACI temperature are loaded).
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

from sports.contracts import leakage
from sports.spatial17 import run as R17

from . import config as C


class PlaceTimeLeak(AssertionError):
    """A foreign station / series or a Kalshi row outside the store's window reached a store."""


class LedgerRefused(AssertionError):
    """The diagnostic was already scored; it may not be re-run."""


# ---------------------------------------------------------------- ledger
def ledger_entries() -> list[dict]:
    out = []
    for p in (C.LEDGER, C.ROOT_LEDGER):
        if p.exists():
            out += json.loads(p.read_text()).get("entries", [])
    return out


def assert_unscored() -> None:
    e = [x for x in ledger_entries() if x.get("test") == C.TEST_NAME and x.get("status") == "scored"]
    if e:
        raise LedgerRefused(f"the place-vs-time diagnostic was already scored at {e[0].get('scored_at')}")


def ledger_record(entry: dict) -> None:
    for p in (C.LEDGER, C.ROOT_LEDGER):
        p.parent.mkdir(parents=True, exist_ok=True)
        d = json.loads(p.read_text()) if p.exists() else {"entries": []}
        d["entries"].append(entry)
        p.write_text(json.dumps(d, indent=1, default=str) + "\n")


# ---------------------------------------------------------------- artifact
def copy_artifact(log=print) -> dict:
    return R17.copy_artifact(src=C.LIVE_ARTIFACT, dst=C.ARTIFACT_DIR, log=log)


def verify_artifact(log=print) -> dict:
    return R17.verify_artifact(C.ARTIFACT_DIR, log=log)


def load_model(log=print):
    from sports.shadow.agn_runtime import LiveAgnStack

    verify_artifact(log)
    man = json.loads((C.ARTIFACT_DIR / "manifest.json").read_text())
    t = time.time()
    ls = LiveAgnStack(C.ARTIFACT_DIR, man, cache_root=C.ARTIFACT_ROOT, history=None, fit_now=True)
    if ls.models is None:
        raise RuntimeError(f"frozen base-model fit failed: {ls.fit_error}")
    log(f"frozen base models fitted from train.parquet in {time.time() - t:.0f}s (tau {ls.tau})")
    return ls


# ---------------------------------------------------------------- store
def assert_store(con, st: C.Store) -> dict:
    """Only this store's stations / series; Kalshi climate dates inside its window."""
    tabs = set(R17._tables(con))
    out = {}
    for t in ("asos_observations", "nwp_point_forecasts", "cli_reports", "dsm_reports", "decision_snapshots"):
        if t in tabs:
            s = {r[0] for r in con.execute(f"SELECT DISTINCT station_id FROM {t}").fetchall()}
            if s - set(st.stations):
                raise PlaceTimeLeak(f"{st.name}: {t} holds {sorted(s - set(st.stations))}")
            out[t] = int(con.execute(f"SELECT count(*) FROM {t}").fetchone()[0])
    ser = {r[0] for r in con.execute("SELECT DISTINCT series_ticker FROM kalshi_markets").fetchall()}
    if ser - set(st.series):
        raise PlaceTimeLeak(f"{st.name}: kalshi_markets holds {sorted(ser - set(st.series))}")
    lo, hi = con.execute("SELECT min(climate_date), max(climate_date) FROM kalshi_markets").fetchone()
    if lo < st.kalshi[0] or hi > st.kalshi[1]:
        raise PlaceTimeLeak(f"{st.name}: kalshi markets {lo}..{hi} outside {st.kalshi}")
    tk = {r[0].split("-", 1)[0] for r in con.execute("SELECT DISTINCT market_ticker FROM kalshi_candles").fetchall()}
    if tk - set(st.series):
        raise PlaceTimeLeak(f"{st.name}: kalshi_candles holds {sorted(tk - set(st.series))}")
    out["kalshi_markets"] = int(con.execute("SELECT count(*) FROM kalshi_markets").fetchone()[0])
    out["kalshi_climate_dates"] = [str(lo), str(hi)]
    out["series"] = sorted(ser)
    return out


def open_store(st: C.Store, log=print) -> duckdb.DuckDBPyConnection:
    """In-memory copy of the store (read-only source) plus the empty AFD table the v1.1 builder reads."""
    from sports.v11.ingest import AFD_DDL

    base = duckdb.connect(str(st.db), read_only=True)
    mem = duckdb.connect(":memory:")
    for t in R17._tables(base):
        arrow = base.execute(f"SELECT * FROM {t}").to_arrow_table()
        mem.register("_s", arrow)
        mem.execute(f"CREATE TABLE {t} AS SELECT * FROM _s")
        mem.unregister("_s")
    base.close()
    mem.execute(AFD_DDL)
    mem.execute("SET threads = 8")
    log(f"{st.name} store {assert_store(mem, st)}")
    return mem


# ---------------------------------------------------------------- frame / predict
def build_frame(st: C.Store, log=print) -> dict:
    t0 = time.time()
    con = open_store(st, log)
    f = R17.features(con)
    f = f[(f["climate_date"] >= st.kalshi[0]) & (f["climate_date"] <= st.kalshi[1])].reset_index(drop=True)
    if set(f["station_id"]) - set(st.stations):
        raise PlaceTimeLeak(f"{st.name}: frame stations {sorted(set(f['station_id']))}")
    f.to_parquet(st.frame, index=False)
    con.register("_tk", pd.DataFrame({"t": sorted(set(f["market_ticker"]))}))
    c1 = con.execute("""
        SELECT c.market_ticker, c.end_period_ts, CAST(c.yes_bid_close AS DOUBLE) AS bid_close,
               CAST(c.yes_ask_close AS DOUBLE) AS ask_close, CAST(c.price_low AS DOUBLE) AS price_low,
               CAST(c.price_high AS DOUBLE) AS price_high, CAST(c.volume AS DOUBLE) AS volume, c.available_at_ts
        FROM kalshi_candles c JOIN _tk ON c.market_ticker = _tk.t
        WHERE c.period_interval_min = 1 ORDER BY 1, 2""").df()
    con.unregister("_tk")
    c1.to_parquet(st.candles, index=False)
    ev = f.drop_duplicates(["event_ticker", "as_of_ts"])
    out = {"store": st.name, "rows": int(len(f)), "columns": int(f.shape[1]),
           "dates": [str(f["climate_date"].min()), str(f["climate_date"].max())],
           "event_snapshots": int(len(ev)), "per_station_event_snapshots": ev.groupby("station_id").size().to_dict(),
           "per_station_dates": ev.groupby("station_id")["climate_date"].nunique().to_dict(),
           "candles_1m": int(len(c1)), "candle_markets": int(c1["market_ticker"].nunique()),
           "frame_sha256": C.sha256_file(st.frame), "candles_sha256": C.sha256_file(st.candles),
           "seconds": round(time.time() - t0, 1)}
    con.close()
    (st.logs / "frame.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    log(json.dumps(out, default=str))
    return out


def predict(st: C.Store, log=print) -> dict:
    from sports.backtest import arena_score
    from sports.backtest.arena3 import M3_ALL, M3_PCOL
    from sports.shadow.agn_runtime import agn_config
    from sports.v11.run import EVAL_KEEP

    assert_unscored()
    t0 = time.time()
    f = pd.read_parquet(st.frame)
    f["climate_date"] = pd.to_datetime(f["climate_date"]).dt.date
    if set(f["station_id"]) - set(st.stations):
        raise PlaceTimeLeak(f"{st.name}: frame holds a foreign station")
    art = verify_artifact(log)
    runs = []
    for _ in range(2):
        ls = load_model(log)
        runs.append(R17.predict_rows(ls, f))
        del ls
    a, b = runs
    same = all(np.array_equal(a[c].to_numpy(dtype="float64"), b[c].to_numpy(dtype="float64"), equal_nan=True)
               for c in a.columns if c != "snapshot_id")
    if not same:
        raise RuntimeError("two independent fits of the frozen base models gave different predictions")
    a.to_parquet(st.pred, index=False)
    con = open_store(st, log)
    cfg = agn_config()
    models = {m: M3_PCOL[m] for m in M3_ALL}
    ev, cov = arena_score.eval_frame(con, f, a, models, st.kalshi[0], st.kalshi[1], cfg.market.max_quote_age_min)
    con.close()
    keep = [c for c in ev.columns if c in EVAL_KEEP or (c.startswith("p_") and not c.startswith("p_market_lag"))]
    ev = ev[keep].copy()
    ev.to_parquet(st.eval, index=False)
    out = {"store": st.name, "artifact": art, "rows_predicted": int(len(a)), "two_fits_bit_identical": same,
           "pred_sha256": C.sha256_file(st.pred), "eval_sha256": C.sha256_file(st.eval), "coverage": cov,
           "eval_rows": int(len(ev)),
           "eval_event_snapshots": int(ev.drop_duplicates(["event_ticker", "as_of_ts"]).shape[0]),
           "eval_dates": [str(ev["climate_date"].min()), str(ev["climate_date"].max())],
           "seconds": round(time.time() - t0, 1)}
    (st.logs / "predict.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    log(json.dumps({k: v for k, v in out.items() if k != "artifact"}, default=str))
    return out


# ---------------------------------------------------------------- G1
def leakage_proof(st: C.Store, cutoff: dt.datetime, trials: int = 3, log=print) -> dict:
    """``spatial17.run.leakage_proof`` on this store: future perturbation of every point-in-time table after the
    cutoff must leave the features and frozen predictions of the two days up to it bit-identical; both planted leaks
    must be caught."""
    t0 = time.time()
    con = open_store(st, log)
    w = R17.g1_store(con, cutoff)
    con.close()
    ls = load_model(log)
    rep = leakage.assert_future_perturbation_invariant(w, R17._fn(ls), cutoff, tables=R17.G1_TABLES, trials=trials,
                                                       seed=R17.SEED)
    base = R17._fn(ls)(w)
    out = {"store": st.name, "cutoff": cutoff.isoformat(), "trials": rep.trials, "digest": rep.baseline_digest,
           "future_rows": rep.future_rows, "rows": int(len(base)),
           "event_snapshots": int(base.drop_duplicates(["event_ticker", "as_of_ts"]).shape[0]),
           "stations": sorted(set(base["station_id"])), "n_columns": int(base.shape[1]),
           "anchors_at_cutoff": sorted({str(r) for r in base.loc[base["as_of_ts"] == pd.Timestamp(cutoff.replace(tzinfo=None)), "station_id"]}),
           "passed": True}
    log(f"G1 main proof passed: {json.dumps(out, default=str)}")
    controls = {}
    for table, hours in R17.PLANTED_LEAKS:
        t1 = time.time()
        try:
            leakage.assert_future_perturbation_invariant(w, R17._fn(ls, (table, hours)), cutoff, tables=R17.G1_TABLES,
                                                         trials=1, seed=R17.SEED)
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


def g1_path(st: C.Store, cutoff: str):
    return st.logs / f"g1_{pd.Timestamp(cutoff):%Y%m%dT%H%M}.json"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sports.placetime.run")
    p.add_argument("cmd", choices=["artifact", "frame", "predict", "g1"])
    p.add_argument("store", nargs="?", choices=["dev5", "phllax", "p13"])
    p.add_argument("--cutoff")
    p.add_argument("--trials", type=int, default=3)
    a = p.parse_args(argv)
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    spec = C.frozen()
    C.LOGS.mkdir(parents=True, exist_ok=True)
    if a.cmd == "artifact":
        res = copy_artifact(log)
        (C.LOGS / "artifact.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
        return 0
    st = C.stores(spec)[a.store]
    st.logs.mkdir(parents=True, exist_ok=True)
    with st.scope():
        if a.cmd == "frame":
            build_frame(st, log)
        elif a.cmd == "predict":
            predict(st, log)
        else:
            cut = a.cutoff or st.g1_cutoffs(spec)[0]
            if cut not in st.g1_cutoffs(spec):
                raise ValueError(f"cutoff {cut} is not pre-registered for {st.name}: {st.g1_cutoffs(spec)}")
            c = dt.datetime.fromisoformat(cut).replace(tzinfo=dt.timezone.utc)
            res = leakage_proof(st, c, a.trials, log)
            g1_path(st, cut).write_text(json.dumps(res, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
