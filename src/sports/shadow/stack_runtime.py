"""Frozen M3 hybrid stack for the live maker shadow: dev-only training artifact + live inference.

Training (offline, once):  ``python -m sports.shadow.stack_runtime train``

Opens ``data/sports.duckdb`` **read-only**, keeps only the development store (``holdout.make_dev_store``:
nothing available after 2026-08-21 04:00 UTC, no climate date after 2026-08-20), and reproduces the M3
frozen-stack fit at the first holdout block ``W = 2026-08-21`` exactly as ``arena3.walk_forward3`` does:

* the fixed-clock feature frame (HFMETAR / METAR lag 25 min, the M3 default) and the M3 model settings
  (``Arena3Config`` defaults; their hash must equal the frozen ``model_config_sha256``);
* the development walk-forward (weekly blocks) for the out-of-fold base predictions, then the hybrid stack
  weights fitted on OOF rows with ``base_start <= climate_date < W - 1 day`` and labels known at ``W``;
* the hurdle head's ACI temperature replayed through the same blocks up to ``W``;
* the base-model training set: development rows ``climate_date < W - 1 day`` with labels known at ``W``.

Artifact (``data/shadow_l2/model/``, git-ignored): ``train.parquet`` (base-model training rows), ``stack.pkl``
(the fitted ``HybridStack``), ``manifest.json`` (hashes, tau, train end, OOF reproduction check). Base
models are not refitted on any later label: the burned holdout (2026-08-21..2026-12-18) is never used.

Live inference (``LiveStack``): base models are fitted once from ``train.parquet`` at load (deterministic
seeds; MLX nets are not picklable). Per (event, anchor) ``live_features`` builds an in-memory store of the
same tables the backtest reads (Kalshi markets + 60 / 1-minute candles, ASOS, DSM, NWP, station guidance,
AIGFS) from the same collectors, writes the decision-snapshot spine for the anchor and runs the same
``build_features(m3=True)``. Every row is filtered on ``available_at_ts <= as_of`` by the feature code.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import pickle
import sys
import threading
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

log = logging.getLogger("sports.shadow.stack")
UTC = dt.timezone.utc
STACK_COLS = ["p_market", "p_emos_plus", "p_lgbm_residual", "p_catboost_residual", "p_mlx_dist_net", "p_hurdle_bqn"]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------
# training artifact (development data only)
# --------------------------------------------------------------------------
def train_artifact(db: str, out_dir: str, *, workers: int = 3, oof_check: str | None = None) -> dict:
    from sports.backtest import holdout, m3_run
    from sports.backtest.arena import KEY, _with_y, block_labels
    from sports.backtest.arena3 import Arena3Config, apply_aci, load_features3, walk_forward3
    from sports.backtest.engine import assert_embargo
    from sports.models.stack import HybridStack

    from .m4_config import assert_shadow_path, load_frozen

    t0 = time.time()
    m4, _ = load_frozen()
    out = Path(out_dir)
    assert_shadow_path(out / "manifest.json")
    out.mkdir(parents=True, exist_ok=True)
    W = holdout.HOLDOUT_START
    cfg = Arena3Config(folds=m3_run.folds(holdout.DEV_END), workers=workers)
    sha = m3_run.model_config_sha(cfg)
    if sha != m4.model.model_config_sha256:
        raise RuntimeError(f"model config hash {sha} != frozen {m4.model.model_config_sha256}")
    src = duckdb.connect(db, read_only=True)
    try:
        dev = holdout.make_dev_store(src)
    finally:
        src.close()
    store_max = holdout.assert_dev_store(dev)
    log.info("dev store ready (%.0fs): %s", time.time() - t0, store_max)
    frame = load_features3(dev, cfg)
    assert frame["climate_date"].max() <= holdout.DEV_END
    log.info("feature frame %d rows (%.0fs)", len(frame), time.time() - t0)
    oof, diag = walk_forward3(dev, frame, cfg, log=lambda *a: log.info(" ".join(map(str, a))))
    log.info("walk-forward done (%.0fs)", time.time() - t0)
    folds = cfg.folds
    blocks = folds.blocks()
    labels_at = {w: block_labels(dev, w) for w, _ in blocks}
    labels_at[W] = block_labels(dev, W)
    boundary = W - dt.timedelta(days=folds.embargo_days)
    # OOF frame as walk_forward3 builds it (raw hurdle + ACI over the dev blocks plus the frozen block W)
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
    # base-model training rows for the frozen block W
    train = _with_y(frame[frame["climate_date"] < boundary], labels_at[W])
    assert_embargo(train["climate_date"], W, folds.embargo_days)
    assert train["climate_date"].max() <= holdout.DEV_END
    check = None
    if oof_check and Path(oof_check).exists():  # the M3 dev diagnosis' regenerated OOF (dev only)
        ref = pd.read_parquet(oof_check, columns=["snapshot_id"] + [c for c in STACK_COLS if c != "p_market"])
        m = ref.merge(o[["snapshot_id"] + [c for c in STACK_COLS if c != "p_market"]], on="snapshot_id",
                      suffixes=("_ref", ""))
        check = {"rows": int(len(m)), "max_abs_diff": {c: float(np.nanmax(np.abs(m[c] - m[c + "_ref"])))
                                                       for c in STACK_COLS if c != "p_market"}}
        log.info("OOF reproduction vs %s: %s", oof_check, check)
    train.to_parquet(out / "train.parquet", index=False)
    with open(out / "stack.pkl", "wb") as fh:
        pickle.dump(st, fh)
    man = {
        "model": "hybrid_stack", "model_config_sha256": sha, "frozen_block_start": W.isoformat(),
        "train_end": str(train["climate_date"].max()), "train_rows": int(len(train)),
        "train_events": int(train[KEY].drop_duplicates().shape[0]), "stack_train_events": st.n_events,
        "stack_weights": st.weights(), "aci_tau": tau_w, "dev_store_max": store_max,
        "oof_reproduction": check, "train_sha256": _sha(out / "train.parquet"), "stack_sha256": _sha(out / "stack.pkl"),
        "built_utc": dt.datetime.now(UTC).isoformat(), "seconds": round(time.time() - t0, 1),
        "walk_forward_seconds": diag.get("seconds"),
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    log.info("artifact written to %s (%.0fs)", out, time.time() - t0)
    return man


# --------------------------------------------------------------------------
# live inference
# --------------------------------------------------------------------------
class LiveStack:
    """Base models fitted once from the frozen training rows; stack weights + ACI temperature frozen.

    The fit runs in whichever thread calls ``warm`` / ``predict`` first; the daemon routes both through its
    single predictor thread (MLX arrays are bound to the thread that created their stream)."""

    def __init__(self, model_dir: Path, manifest: dict, fit_now: bool = False):
        from .stack_live import Prediction  # noqa: F401 - import check

        self.dir = Path(model_dir)
        self.man = manifest
        if _sha(self.dir / "train.parquet") != manifest["train_sha256"] or \
                _sha(self.dir / "stack.pkl") != manifest["stack_sha256"]:
            raise RuntimeError("artifact files do not match the manifest hashes")
        with open(self.dir / "stack.pkl", "rb") as fh:
            self.stack = pickle.load(fh)
        self.tau = float(manifest["aci_tau"])
        self.models: dict | None = None
        self.fit_error: str | None = None
        self.ready = threading.Event()
        self._lock = threading.Lock()
        if fit_now:
            self.warm()

    def warm(self) -> None:
        with self._lock:
            if not self.ready.is_set():
                self._fit()

    def _fit(self) -> None:
        try:
            from sports.backtest import holdout, m3_run
            from sports.backtest.arena3 import Arena3Config
            from sports.models.emos_plus import fit_emos_plus
            from sports.models.gbm import CatBoostResidual, LgbmResidual
            from sports.models.hurdle_bqn import HurdleBqn
            from sports.models.mlx_net import MlxDistNet
            from sports.backtest.arena import KEY

            t0 = time.time()
            cfg = Arena3Config(folds=m3_run.folds(holdout.DEV_END), workers=1)
            self.cfg = cfg
            train = pd.read_parquet(self.dir / "train.parquet")
            train["climate_date"] = pd.to_datetime(train["climate_date"]).dt.date
            ev_tr = train.drop_duplicates(KEY)
            models = {"emos_plus": fit_emos_plus(ev_tr, ev_tr["label_f"].to_numpy(dtype="float64"), cfg.emos)}
            trm = train[train["p_market"].notna()]
            for name, cls, kw in (("lgbm_residual", LgbmResidual, cfg.gbm), ("catboost_residual", CatBoostResidual, cfg.gbm),
                                  ("mlx_dist_net", MlxDistNet, cfg.mlx), ("hurdle_bqn", HurdleBqn, cfg.hurdle)):
                models[name] = cls(kw).fit(trm)
                log.info("frozen base model %s fitted (%.0fs)", name, time.time() - t0)
            self.models = models
            self.fit_seconds = round(time.time() - t0, 1)
        except Exception as e:  # noqa: BLE001
            self.fit_error = f"{type(e).__name__}: {e}"
            log.exception("frozen base-model fit failed")
        finally:
            self.ready.set()

    def predict_frame(self, test: pd.DataFrame) -> np.ndarray:
        """Hybrid-stack probabilities for a feature frame (one event snapshot or many)."""
        from sports.backtest.arena import KEY
        from sports.models.common import event_codes
        from sports.models.emos_plus import predict_markets
        from sports.models.hurdle_bqn import temper

        self.warm()
        if self.models is None:
            raise RuntimeError(f"base models unavailable: {self.fit_error}")
        te = test.reset_index(drop=True).copy()
        te["p_emos_plus"] = predict_markets(self.models["emos_plus"], te.drop_duplicates(KEY), te).to_numpy()
        tem = te["p_market"].notna().to_numpy()
        for name in ("lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn"):
            p = np.full(len(te), np.nan)
            if tem.any():
                p[tem] = self.models[name].predict(te[tem])
            te[f"p_{name}"] = p
        raw = te["p_hurdle_bqn"].to_numpy()
        cal = np.full(len(te), np.nan)
        ok = te.assign(_r=raw).groupby(KEY)["_r"].transform(lambda s: s.notna().all()).to_numpy(dtype=bool)
        if ok.any():
            b = te[ok]
            cal[ok] = temper(raw[ok], event_codes(b), self.tau)
        te["p_hurdle_bqn"] = cal
        self.last_base = te[["snapshot_id", "market_ticker"] + STACK_COLS].copy()
        return self.stack.predict(te)

    def predict(self, series: str, event_ticker: str, climate_date: dt.date, as_of: dt.datetime, markets: list[dict]):
        from .live_features import build_live_frame
        from .stack_live import Prediction

        t0 = time.time()
        self.warm()
        if self.models is None:
            return Prediction(None, f"model_unavailable: base models not fitted ({self.fit_error or 'still fitting'})")
        frame, meta = build_live_frame(series, event_ticker, climate_date, as_of, cfg=self.cfg)
        if frame is None or frame.empty:
            return Prediction(None, f"no_features: {meta.get('reason', 'empty frame')}", meta)
        p = self.predict_frame(frame)
        probs = {t: float(x) for t, x in zip(frame["market_ticker"], p)}
        want = {m["ticker"] for m in markets}
        meta["seconds"] = round(time.time() - t0, 1)
        meta["base"] = {r.market_ticker: {c: (None if pd.isna(getattr(r, c)) else round(float(getattr(r, c)), 6))
                                          for c in STACK_COLS} for r in self.last_base.itertuples(index=False)}
        if set(probs) != want or any(not np.isfinite(v) for v in probs.values()):
            missing = sorted(want - set(probs)) + sorted(t for t, v in probs.items() if not np.isfinite(v))
            return Prediction(None, f"model_incomplete: no stack probability for {missing[:6]}", meta)
        return Prediction(probs, "ready", meta)


def skew_check(model_dir: str, cases: list[tuple[str, str, int]], *, cache_root: Path | None = None,
               tol: float = 1e-6) -> dict:
    """Live-path vs backtest features on development snapshots (dev dates only).

    Each case (series, climate date ISO, local hour) is rebuilt through ``live_features`` (historical tier,
    the same collectors) and compared with the frozen training frame's rows for the same snapshot: every
    numeric column, NaN pattern included, and the stack probability from both frames (same fitted models,
    so any difference is feature skew)."""
    from zoneinfo import ZoneInfo

    from sports.contracts.schemas import STATIONS

    from .live_features import build_live_frame
    from .m4_config import REPO, assert_shadow_path

    d = Path(model_dir)
    man = json.loads((d / "manifest.json").read_text())
    ls = LiveStack(d, man, fit_now=True)
    train = pd.read_parquet(d / "train.parquet")
    train["climate_date"] = pd.to_datetime(train["climate_date"]).dt.date
    out = []
    for series, day, hour in cases:
        D = dt.date.fromisoformat(day)
        if D > dt.date(2026, 8, 19):
            raise ValueError("skew cases must be development dates in the training frame")
        ev = f"{series}-{D:%y}{D.strftime('%b').upper()}{D:%d}"
        a = dt.datetime.combine(D, dt.time(hour), tzinfo=ZoneInfo(STATIONS[series].iana_tz)).astimezone(UTC)
        ref = train[(train["event_ticker"] == ev) & (pd.to_datetime(train["as_of_ts"]) == pd.Timestamp(a.replace(tzinfo=None)))]
        cache = (cache_root or REPO / "data/shadow_l2/cache/skew") / f"{ev}_{hour:02d}"
        assert_shadow_path(cache / "x")
        live, meta = build_live_frame(series, ev, D, a, cfg=ls.cfg, tier="historical", cache=cache)
        r = ref.set_index("snapshot_id").sort_index()
        lv = live.set_index("snapshot_id").sort_index()
        common = [c for c in lv.columns if c in r.columns and pd.api.types.is_numeric_dtype(lv[c])
                  and pd.api.types.is_numeric_dtype(r[c])]
        bad = {}
        for c in common:
            x, y = lv[c].astype("float64"), r[c].reindex(lv.index).astype("float64")
            nan_mismatch = int((x.isna() != y.isna()).sum())
            diff = float(np.nanmax(np.abs(x - y))) if (x.notna() & y.notna()).any() else 0.0
            if nan_mismatch or diff > tol:
                bad[c] = {"max_abs_diff": diff, "nan_mismatch": nan_mismatch}
        p_live = ls.predict_frame(lv.reset_index())
        p_ref = ls.predict_frame(r.reset_index())
        rec = {"event": ev, "hour": hour, "rows_live": int(len(lv)), "rows_ref": int(len(r)),
               "same_snapshots": sorted(lv.index) == sorted(r.index), "columns_compared": len(common),
               "columns_differing": bad, "stack_p_max_abs_diff": float(np.nanmax(np.abs(p_live - p_ref))),
               "store": {k: meta.get(k) for k in ("kalshi", "obs", "dsm", "nwp")}}
        log.info("skew %s %02d: %s", ev, hour, json.dumps(rec, default=str))
        out.append(rec)
    return {"cases": out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sports.shadow.stack_runtime")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--db", default="data/sports.duckdb")
    t.add_argument("--out", default="data/shadow_l2/model")
    t.add_argument("--workers", type=int, default=3)
    t.add_argument("--oof-check", default="data/diagnosis/m3_dev_fixed25m_eval.parquet")
    k = sub.add_parser("skew")
    k.add_argument("--model-dir", default="data/shadow_l2/model")
    k.add_argument("--case", nargs=3, action="append", metavar=("SERIES", "DATE", "HOUR"), required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.cmd == "skew":
        res = skew_check(a.model_dir, [(s_, d_, int(h_)) for s_, d_, h_ in a.case])
        print(json.dumps(res, indent=1, default=str))
        return 0
    man = train_artifact(a.db, a.out, workers=a.workers, oof_check=a.oof_check)
    print(json.dumps({k: man[k] for k in ("train_end", "train_rows", "stack_train_events", "aci_tau", "oof_reproduction",
                                          "seconds")}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
