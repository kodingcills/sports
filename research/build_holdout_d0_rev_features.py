#!/usr/bin/env python3
"""Build the 2026-12-19.. holdout feature frames and frozen d0_00z_rev (h5_stack) predictions (HOLDOUT_PREREG.md s7).

Feature construction reuses the dev code paths unchanged: sports.placetime ingest (diag-place-vs-time worktree,
read-only) -> agn_features -> arena_score.eval_frame -> step2b_wn3_ablation / train_wn3_d0_00z loaders -> the
serialized frozen artifact (infer_frozen_d0_rev). No fit, no recalibration. Everything lands under data/spl87/
(gitignored); no dev store, parquet or daemon is written. This script computes no model-vs-outcome metric: scoring
happens only in research/eval_holdout_d0_rev.py. Climate dates before 2026-12-19 are built only as a feature
reproduction check against the dev frames.

Stages: m1 | m3 | lamp_restore | frame | repro | wn3 --end D [--dry-only] | assemble --end D
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
REPO = Path("/Users/tofuinparis/Projects/sports")
OUT = REPO / "data/spl87"
os.environ["PLACETIME_DIR"] = str(OUT / "frames")
PT_ROOT = Path("/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146")
sys.path.insert(0, str(PT_ROOT / "src"))
sys.path.insert(0, str(REPO / "research"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

WEATHER = ("2026-11-08", "2026-12-25")
KALSHI = ("2026-12-17", "2026-12-25")
HOLDOUT_START = dt.date(2026, 12, 19)
SERIES_STATION = {
    "KXHIGHAUS": "KAUS", "KXHIGHCHI": "KMDW", "KXHIGHDEN": "KDEN", "KXHIGHMIA": "KMIA", "KXHIGHNY": "KNYC",
    "KXHIGHPHIL": "KPHL", "KXHIGHLAX": "KLAX", "KXHIGHTATL": "KATL", "KXHIGHTBOS": "KBOS", "KXHIGHTDC": "KDCA",
    "KXHIGHTDAL": "KDFW", "KXHIGHTEWR": "KEWR", "KXHIGHTHOU": "KHOU", "KXHIGHTLV": "KLAS", "KXHIGHTMIN": "KMSP",
    "KXHIGHTNOLA": "KMSY", "KXHIGHTOKC": "KOKC", "KXHIGHTPHX": "KPHX", "KXHIGHTSAN": "KSAN",
    "KXHIGHTSATX": "KSAT", "KXHIGHTSDF": "KSDF", "KXHIGHTSEA": "KSEA", "KXHIGHTSFO": "KSFO", "KXHIGHTTTN": "KTTN",
}
BQ_BUDGET_BYTES = 300_000_000_000  # hard abort on cumulative ACTUAL billed bytes (about USD 1.88)
BQ_DAY1_ABORT_BYTES = 50_000_000_000  # abort if the first day actually bills more than this
# maximum_bytes_billed is checked against the dry-run UPPER bound (about 2.02 TB per 1-day query on this clustered view;
# actual billing with literal ST_DWITHIN is a few GB), so the per-query ceiling follows the dev backfill pattern.
BQ_QUERY_CAP = 2_500_000_000_000


def log(*x):
    print(dt.datetime.now().strftime("%H:%M:%S"), *x, flush=True)


def store():
    from sports.placetime import config as C

    return C.Store("hold24", {"series_station": SERIES_STATION, "scope": None, "weather": list(WEATHER),
                              "kalshi": list(KALSHI)})


def ingest(stage: str) -> None:
    from sports.placetime import config as C
    from sports.placetime import ingest as PI

    PI.RUN_ENV["SPORTS_KALSHI_CANDLE_RATE"] = "0.85"  # >= 1.17 s between Kalshi request starts
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    with C.all_scopes():
        PI.ingest(stage, store(), log)


def lamp_restore() -> None:
    """IEM serves hourly LAV runs only for roughly the last week and thins older days to 00/06/12/18Z. The dev frames were
    built from a 2026-12-19/20 fetch that was still hourly through 12-18, so copy those cached dev LAMP rows
    (init_ts is naive UTC, < 2026-12-19; dev stores opened read-only) into the holdout store. Holdout-date runs are not touched."""
    import duckdb

    dbs = sorted((PT_ROOT / "data/placetime").glob("*/sports.duckdb"))
    dbs += sorted(Path("/Users/tofuinparis/.t3/worktrees/sports/spatial-oos-17-cities-8a784f356ea3f0ee/data").rglob("*.duckdb"))
    con = duckdb.connect(str(store().db))
    cols = [r[0] for r in con.execute("describe nwp_point_forecasts").fetchall()]
    keys = [k for k in ("source", "member", "station_id", "init_ts", "fxx", "valid_ts", "var", "level") if k in cols]
    on = " and ".join(f"t.{k} = d.{k}" for k in keys)
    where = "d.source = 'LAMP' and d.init_ts >= TIMESTAMP '2026-12-01 00:00:00' and d.init_ts < TIMESTAMP '2026-12-19 00:00:00'"
    out = {"keys": keys, "stores": []}
    for i, path in enumerate(dbs):
        con.execute(f"attach '{path}' as dev{i} (read_only)")
        src = f"dev{i}.nwp_point_forecasts"
        conflicts = con.execute(f"select count(*) from {src} d join nwp_point_forecasts t on {on} "
                                f"where {where} and t.value is distinct from d.value").fetchone()[0]
        before = con.execute("select count(*) from nwp_point_forecasts").fetchone()[0]
        col_list = ", ".join(cols)
        con.execute(f"insert into nwp_point_forecasts ({col_list}) select {', '.join('d.' + c for c in cols)} from {src} d "
                    f"where {where} and not exists (select 1 from nwp_point_forecasts t where {on})")
        added = con.execute("select count(*) from nwp_point_forecasts").fetchone()[0] - before
        out["stores"].append({"db": str(path), "rows_added": added, "value_conflicts": conflicts})
        con.execute(f"detach dev{i}")
    con.close()
    (OUT / "lamp_restore_info.json").write_text(json.dumps(out, indent=1))
    log(json.dumps(out))


def frame() -> None:
    from sports.placetime import config as C
    from sports.placetime import run as PR
    from sports.backtest import arena_score
    from sports.shadow.agn_runtime import agn_config

    st = store()
    with C.all_scopes():
        con = PR.open_store(st, log)
        f = PR.R17.features(con)
        f["climate_date"] = pd.to_datetime(f["climate_date"]).dt.date
        f = f[(f["climate_date"] >= st.kalshi[0]) & (f["climate_date"] <= st.kalshi[1])].reset_index(drop=True)
        f.to_parquet(st.frame, index=False)
        preds = pd.DataFrame({"snapshot_id": f["snapshot_id"]})
        ev, cov = arena_score.eval_frame(con, f, preds, {}, st.kalshi[0], st.kalshi[1],
                                         agn_config().market.max_quote_age_min)
        con.close()
    ev[["snapshot_id", "label_f", "y"]].to_parquet(st.eval, index=False)
    per = f.drop_duplicates(["station_id", "climate_date"]).groupby("climate_date").size()
    per_ev = ev.drop_duplicates(["station_id", "climate_date"]).groupby("climate_date").size()
    info = {"frame_rows": int(len(f)), "eval_rows": int(len(ev)), "coverage": cov,
            "stations_per_date_frame": {str(k): int(v) for k, v in per.items()},
            "stations_per_date_eval": {str(k): int(v) for k, v in per_ev.items()}}
    (OUT / "frame_info.json").write_text(json.dumps(info, indent=1, default=str))
    log(json.dumps(info, default=str))


class GuardClient:
    """BigQuery client wrapper: each query keeps the caller's dev-pattern cap (dry_est * 1.1 + 100 MB); actual billed
    bytes are recorded after every job and the run aborts on the day-1 or cumulative limits."""

    def __init__(self, client):
        self.c, self.billed, self.day1, self.jobs = client, 0, 0, []

    def save(self):
        (OUT / "bq_jobs.json").write_text(json.dumps(
            {"bytes_billed": self.billed, "usd": round(self.billed / 1e12 * 6.25, 4), "jobs": self.jobs}, indent=1))

    def query(self, sql, job_config):
        if job_config.dry_run:
            return self.c.query(sql, job_config=job_config)
        cap = job_config.maximum_bytes_billed
        if not cap or cap > BQ_QUERY_CAP:
            raise RuntimeError(f"per-query cap out of range: {cap}")
        if self.billed > BQ_BUDGET_BYTES:
            raise RuntimeError("BigQuery budget exhausted")
        if "ST_DWITHIN" not in sql or " JOIN " in sql.upper():
            raise RuntimeError("query shape not allowed")
        job = self.c.query(sql, job_config=job_config)
        job.result()
        n = int(job.total_bytes_billed or 0)
        self.billed += n
        if len(self.jobs) < 2:
            self.day1 += n
        self.jobs.append({"job_id": job.job_id, "bytes_billed": n, "usd": round(n / 1e12 * 6.25, 4),
                          "max_bytes_billed": cap, "cum_bytes_billed": self.billed})
        self.save()
        log("bq job billed", n, "cum", self.billed)
        if self.day1 > BQ_DAY1_ABORT_BYTES:
            raise RuntimeError(f"ABORT: day 1 billed {self.day1} bytes > {BQ_DAY1_ABORT_BYTES}")
        if self.billed > BQ_BUDGET_BYTES:
            raise RuntimeError(f"ABORT: cumulative billed {self.billed} bytes > {BQ_BUDGET_BYTES}")
        return job


def wn3(end: dt.date) -> None:
    from google.cloud import bigquery
    import backfill_wn3_d1 as bf
    import backfill_wn3_d0_fall as bfall

    g = GuardClient(bigquery.Client.from_service_account_json(bf.CREDS, project=bf.PROJECT))
    dates = [HOLDOUT_START + dt.timedelta(days=i) for i in range((end - HOLDOUT_START).days + 1)]
    stns = sorted(SERIES_STATION.values())
    d0, d1 = [], []
    out0, out1 = OUT / "wn3_d0_00z_holdout.parquet", OUT / "wn3_d1_holdout.parquet"
    if (OUT / "bq_jobs.json").exists() and json.loads((OUT / "bq_jobs.json").read_text())["jobs"]:
        raise RuntimeError("bq_jobs.json already has billed jobs; refusing to re-bill without review")
    for d in dates:  # one day per query keeps each job small
        recs, _ = bfall.query_d0_batch(g, [d], stns, 0, f"h_{d}_00Z")
        d0.extend(recs)
        log("d0 00Z", d, len(recs), "stations")
        bf.run_batches(g, [([d], stns)], init_hour=17, cum_billed=0, all_records=d1, job_log=[])
        pd.DataFrame(d0).to_parquet(out0, index=False)
        pd.DataFrame(d1).to_parquet(out1, index=False)
    log("BQ total bytes billed", g.billed, "USD", round(g.billed / 1e12 * 6.25, 4))


def assemble(end: dt.date) -> None:
    import train_wn3_d0_00z as T
    import step2b_wn3_ablation as S2B
    from infer_frozen_d0_rev import load_frozen_d0_rev, predict_frozen_d0_rev

    bundle = load_frozen_d0_rev()  # also verifies feature-set and model-code hashes
    # dev side of the reproduction check (dev loader, rows <= 2026-12-18 by its own guard)
    dev, _ = T.load_unified_with_d0_00z_and_rev()
    dev = dev[dev["climate_date"] >= dt.date.fromisoformat(KALSHI[0])].copy()

    st = store()
    f = pd.read_parquet(st.frame)
    e = pd.read_parquet(st.eval)
    f["climate_date"] = pd.to_datetime(f["climate_date"]).dt.date
    f = f[f["climate_date"] <= end]
    stage = OUT / "staging"
    for name in ("dev5", "p13", "phllax"):
        d = stage / "data/placetime" / name
        d.mkdir(parents=True, exist_ok=True)
        (f if name == "dev5" else f.iloc[0:0]).to_parquet(d / "frame.parquet", index=False)
        (e if name == "dev5" else e.iloc[0:0]).to_parquet(d / "eval.parquet", index=False)
    (stage / "oos17").mkdir(parents=True, exist_ok=True)
    f.iloc[0:0].to_parquet(stage / "oos17/frame_oos17.parquet", index=False)
    e.iloc[0:0].to_parquet(stage / "oos17/eval_oos17.parquet", index=False)

    for src, new, out in ((T.WN3_00Z_PATH, OUT / "wn3_d0_00z_holdout.parquet", OUT / "wn3_d0_00z_all.parquet"),
                          (T.WN3_D1_PATH, OUT / "wn3_d1_holdout.parquet", OUT / "wn3_d1_all.parquet")):
        a, b = pd.read_parquet(src), pd.read_parquet(new)
        a["climate_date"] = pd.to_datetime(a["climate_date"]).dt.date
        b["climate_date"] = pd.to_datetime(b["climate_date"]).dt.date
        a = a[a["climate_date"] <= dt.date(2026, 12, 18)]
        if "wn3_init_hour" in a.columns:
            b = b[[c for c in a.columns if c in b.columns]]
        m = pd.concat([a, b], ignore_index=True)
        assert not m.duplicated(["station_id", "climate_date"]).any(), f"duplicate WN3 keys in {out.name}"
        m.to_parquet(out, index=False)

    S2B.PT_ROOT, S2B.OOS17_DIR, S2B.WN3_PATH = stage, stage / "oos17", OUT / "wn3_d1_all.parquet"
    T.WN3_00Z_PATH, T.WN3_D1_PATH, T.EVAL_END = OUT / "wn3_d0_00z_all.parquet", OUT / "wn3_d1_all.parquet", end
    M, audit = T.load_unified_with_d0_00z_and_rev()
    pr = predict_frozen_d0_rev(M, bundle=bundle)
    M["d0_rev_h5_stack"] = pr["p_h5_stack"].to_numpy()

    # reproduction check on the overlap dates (features and frozen-model predictions)
    cols = list(dict.fromkeys(bundle["manifest"]["feature_names"]["lgbm_catboost_residual_features"]))
    key = ["market_ticker", "as_of_ts"]
    ov = M[M["climate_date"] <= dt.date(2026, 12, 18)]
    j = dev.merge(ov, on=key, suffixes=("_dev", "_new"), how="inner")
    mism = {}
    for c in cols:
        if c + "_dev" not in j or c + "_new" not in j:
            continue
        x = pd.to_numeric(j[c + "_dev"], errors="coerce").to_numpy(float)
        y = pd.to_numeric(j[c + "_new"], errors="coerce").to_numpy(float)
        bad = ~np.isclose(x, y, rtol=1e-6, atol=1e-6, equal_nan=True)
        if bad.any():
            mism[c] = {"rows": int(bad.sum()), "max_abs": float(np.nanmax(np.abs(x - y)[bad])) if np.isfinite(x[bad] - y[bad]).any() else None}
    pdev = predict_frozen_d0_rev(dev, bundle=bundle)
    dv = dev[key].copy()
    dv["p_dev"] = pdev["p_h5_stack"].to_numpy()
    k = dv.merge(ov[key + ["d0_rev_h5_stack"]], on=key, how="inner")
    dp = (k["p_dev"] - k["d0_rev_h5_stack"]).abs()
    repro = {"dev_rows": int(len(dev)), "new_overlap_rows": int(len(ov)), "matched_rows": int(len(j)),
             "feature_cols_compared": len(cols), "mismatched_cols": mism,
             "pred_abs_diff_mean": float(dp.mean()), "pred_abs_diff_p99": float(dp.quantile(0.99)),
             "pred_abs_diff_max": float(dp.max())}

    H = M[M["climate_date"] >= HOLDOUT_START].reset_index(drop=True)
    H.to_parquet(REPO / "data/holdout_d0_rev_preds.parquet", index=False)

    a = H[H["local_hour"].isin((6, 10))].copy()
    asof = pd.to_datetime(a["as_of_ts"], utc=True)
    init = pd.to_datetime(a["wn3_init_time_utc"], utc=True)
    lag = (asof - init).dt.total_seconds() / 3600.0
    info = {"end": str(end), "holdout_rows": int(len(H)), "dates": sorted(str(x) for x in H["climate_date"].unique()),
            "stations_per_date": {str(k_): int(v) for k_, v in H.groupby("climate_date")["station_id"].nunique().items()},
            "rows_missing_d0_00z_06h10h": int(a["wn3_init_time_utc"].isna().sum()),
            "rows_missing_d1": int(H["wn3_tmax_mean_f_d1"].isna().sum()),
            "rows_missing_pred": int(H["d0_rev_h5_stack"].isna().sum()),
            "min_asof_minus_init_h_06h": float(lag[a["local_hour"] == 6].min()),
            "rows_06h10h_before_init_plus_8p5h": int((lag < 8.5).sum()),
            "rows_06h10h_before_init_plus_7p5h": int((lag < 449.68 / 60).sum()),
            "reproduction": repro}
    (OUT / "assemble_info.json").write_text(json.dumps(info, indent=1, default=str))
    log(json.dumps(info, default=str))


def repro() -> None:
    """Rebuilt non-WN3 feature columns vs the dev frames on the overlap dates (no holdout rows involved)."""
    import train_wn3_d0_00z as T

    dev_dirs = [PT_ROOT / "data/placetime" / n / "frame.parquet" for n in ("dev5", "p13", "phllax")]
    dev_dirs.append(Path("/Users/tofuinparis/.t3/worktrees/sports/spatial-oos-17-cities-8a784f356ea3f0ee/data/spatial_oos17/frame_oos17.parquet"))
    lo, hi = dt.date.fromisoformat(KALSHI[0]), dt.date(2026, 12, 18)

    def load(paths):
        x = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
        x["climate_date"] = pd.to_datetime(x["climate_date"]).dt.date
        return x[(x["climate_date"] >= lo) & (x["climate_date"] <= hi)]

    dev, new = load(dev_dirs), load([store().frame])
    man = json.loads((REPO / "data/frozen_d0_00z_rev_model/manifest.json").read_text())
    cols = [c for c in man["feature_names"]["lgbm_catboost_residual_features"] if c in dev and c in new]
    j = dev.merge(new, on=["market_ticker", "as_of_ts"], suffixes=("_dev", "_new"))
    mism = {}
    for c in cols:
        a = c + "_dev" if c + "_dev" in j else c
        b = c + "_new" if c + "_new" in j else c
        x = pd.to_numeric(j[a], errors="coerce").to_numpy(float)
        y = pd.to_numeric(j[b], errors="coerce").to_numpy(float)
        bad = ~np.isclose(x, y, rtol=1e-6, atol=1e-6, equal_nan=True)
        if bad.any():
            mism[c] = int(bad.sum())
    info = {"dev_rows": int(len(dev)), "new_rows": int(len(new)), "matched_rows": int(len(j)),
            "cols_compared": len(cols), "mismatched_cols": mism}
    (OUT / "repro_frame_info.json").write_text(json.dumps(info, indent=1))
    log(json.dumps(info))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["m1", "m3", "lamp_restore", "frame", "repro", "wn3", "assemble"])
    ap.add_argument("--end", default="2026-12-25")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage in ("m1", "m3"):
        ingest(a.stage)
    elif a.stage == "lamp_restore":
        lamp_restore()
    elif a.stage == "frame":
        frame()
    elif a.stage == "repro":
        repro()
    elif a.stage == "wn3":
        wn3(dt.date.fromisoformat(a.end))
    else:
        assemble(dt.date.fromisoformat(a.end))
