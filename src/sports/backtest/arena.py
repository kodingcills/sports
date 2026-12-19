"""Milestone-2 hybrid multi-model arena: one strict expanding walk-forward split for every model.

Fold grid (``ArenaFolds``): weekly blocks ``[W, W + 6]`` anchored at
``base_start = data_start + warmup_days``. For a block starting at W:

* training rows: market snapshots with ``climate_date < W - embargo_days``
  (asserted per block, ``assert_embargo``); every evaluation date E in the
  block therefore satisfies ``climate_date < E - 1 day`` as well;
* training labels: first non-preliminary CLI MAXIMUM with
  ``available_at_ts <= W 00:00 UTC`` (point-in-time read of ``cli_reports``);
  ``settlement_labels`` is never read here (scoring only);
* every base model (EMOS+, LightGBM direct/residual, CatBoost residual, MLX
  net) is refit on exactly those rows and predicts the block. Blocks are
  independent, so they run in parallel processes; each block's numbers do not
  depend on the process layout (fixed seeds and thread counts).

The hybrid stack starts at ``stack_start = base_start + meta_warmup_days``
on the same weekly grid. Its training rows are base-model predictions on
dates in ``[base_start, W - embargo_days)`` (each produced out of fold by a
model trained before that date's block) with labels known at W 00:00 UTC.

The market microprice (rung 1) needs no training and is computed for every
snapshot by the feature store.
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass, field

import duckdb
import numpy as np
import pandas as pd

from sports.features import build_features
from sports.ingest.snapshots import DECISION_LOCAL_HOURS
from sports.models.common import bracket_outcome
from sports.models.emos_plus import EmosPlusConfig, fit_emos_plus, predict_markets
from sports.models.gbm import CatBoostResidual, GbmConfig, LgbmDirect, LgbmResidual
from sports.models.mlx_net import MlxConfig, MlxDistNet
from sports.models.stack import HybridStack, StackConfig

from .engine import MarketConfig, assert_embargo, training_labels

UTC = dt.timezone.utc
KEY = ["event_ticker", "as_of_ts"]
BASE_MODELS = ("emos_plus", "lgbm_direct", "lgbm_residual", "catboost_residual", "mlx_dist_net")
ALL_MODELS = ("market",) + BASE_MODELS + ("hybrid_stack",)
PCOL = {"market": "p_market", **{m: f"p_{m}" for m in BASE_MODELS}, "hybrid_stack": "p_hybrid_stack"}


@dataclass(frozen=True)
class ArenaFolds:
    data_start: dt.date
    end: dt.date
    warmup_days: int = 60
    meta_warmup_days: int = 42
    block_days: int = 7
    embargo_days: int = 1
    train_as_of: str = "block start 00:00 UTC"
    retrain: str = "weekly (every block of 7 climate dates)"
    decision_local_hours: tuple[int, ...] = DECISION_LOCAL_HOURS

    @property
    def base_start(self) -> dt.date:
        return self.data_start + dt.timedelta(days=self.warmup_days)

    @property
    def stack_start(self) -> dt.date:
        return self.base_start + dt.timedelta(days=self.meta_warmup_days)

    def blocks(self, until: dt.date | None = None) -> list[tuple[dt.date, dt.date]]:
        end = min(self.end, until) if until else self.end
        out, w = [], self.base_start
        while w <= end:
            out.append((w, min(w + dt.timedelta(days=self.block_days - 1), end)))
            w += dt.timedelta(days=self.block_days)
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        d["decision_local_hours"] = list(self.decision_local_hours)
        d["base_start"] = self.base_start
        d["stack_start"] = self.stack_start
        return {k: (v.isoformat() if isinstance(v, dt.date) else v) for k, v in d.items()}


@dataclass(frozen=True)
class ArenaConfig:
    folds: ArenaFolds
    market: MarketConfig = field(default_factory=MarketConfig)
    emos: EmosPlusConfig = field(default_factory=EmosPlusConfig)
    gbm: GbmConfig = field(default_factory=GbmConfig)
    mlx: MlxConfig = field(default_factory=MlxConfig)
    stack: StackConfig = field(default_factory=StackConfig)
    workers: int = 3

    def to_dict(self) -> dict:
        return {"market": self.market.to_dict(), "emos_plus": self.emos.to_dict(), "gbm": self.gbm.to_dict(),
                "mlx": self.mlx.to_dict(), "stack": self.stack.to_dict()}


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_features(con: duckdb.DuckDBPyConnection, cfg: ArenaConfig) -> pd.DataFrame:
    f = build_features(con, mcfg=cfg.market)
    f["climate_date"] = pd.to_datetime(f["climate_date"]).dt.date
    return f


def block_labels(con: duckdb.DuckDBPyConnection, W: dt.date) -> pd.DataFrame:
    lab = training_labels(con, dt.datetime.combine(W, dt.time(0), tzinfo=UTC))
    lab["climate_date"] = pd.to_datetime(lab["climate_date"]).dt.date
    return lab


def _with_y(rows: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    t = rows.merge(lab, on=["station_id", "climate_date"], how="inner")
    t["y"] = bracket_outcome(t["label_f"], t["bracket_lo"], t["bracket_hi"])
    one = t.groupby(KEY)["y"].transform("sum") == 1
    return t[one].reset_index(drop=True)


# --------------------------------------------------------------------------
# one block (runs in a worker process)
# --------------------------------------------------------------------------
_G: dict = {}


def _init_worker(frame: pd.DataFrame) -> None:
    _G["frame"] = frame


def fit_predict_block(frame: pd.DataFrame, lab: pd.DataFrame, W: dt.date, W_end: dt.date, cfg: ArenaConfig,
                      boundary: dt.date) -> tuple[pd.DataFrame, dict]:
    """Fit every base model on rows before ``boundary`` and predict climate dates [W, W_end]."""
    t0 = time.time()
    train = _with_y(frame[frame["climate_date"] < boundary], lab)
    assert_embargo(train["climate_date"], W, cfg.folds.embargo_days)
    test = frame[(frame["climate_date"] >= W) & (frame["climate_date"] <= W_end)].copy()
    out = test[["snapshot_id"]].copy()
    diag: dict = {"block_start": W.isoformat(), "block_end": W_end.isoformat(), "train_rows": int(len(train)),
                  "train_events": int(train[KEY].drop_duplicates().shape[0]),
                  "train_max_climate_date": str(train["climate_date"].max()), "test_rows": int(len(test))}
    if test.empty:
        return out, diag
    # EMOS+ (event level, integer labels)
    t = time.time()
    ev_tr = train.drop_duplicates(KEY)
    m = fit_emos_plus(ev_tr, ev_tr["label_f"].to_numpy(dtype="float64"), cfg.emos)
    ev_te = test.drop_duplicates(KEY)
    out["p_emos_plus"] = predict_markets(m, ev_te, test).to_numpy()
    diag["emos_plus"] = {"converged": m.converged, "message": m.message, "nit": m.nit, "nll": m.nll,
                         "secs": round(time.time() - t, 2)}
    # LightGBM direct (no market input)
    t = time.time()
    ld = LgbmDirect(cfg.gbm).fit(train)
    out["p_lgbm_direct"] = ld.predict(test)
    diag["lgbm_direct"] = {"rounds": ld.n_rounds, "secs": round(time.time() - t, 2)}
    # residual-over-market models: covered snapshots only
    trm = train[train["p_market"].notna()]
    tem = test["p_market"].notna().to_numpy()
    for name, cls in (("lgbm_residual", LgbmResidual), ("catboost_residual", CatBoostResidual),
                      ("mlx_dist_net", MlxDistNet)):
        t = time.time()
        kw = cfg.mlx if cls is MlxDistNet else cfg.gbm
        mdl = cls(kw).fit(trm)
        p = np.full(len(test), np.nan)
        if tem.any():
            p[tem] = mdl.predict(test[tem])
        out[f"p_{name}"] = p
        diag[name] = {"rounds": getattr(mdl, "n_rounds", None), "secs": round(time.time() - t, 2)}
    diag["secs"] = round(time.time() - t0, 2)
    return out, diag


def _worker_block(args) -> tuple[pd.DataFrame, dict]:
    lab, W, W_end, cfg, boundary = args
    return fit_predict_block(_G["frame"], lab, W, W_end, cfg, boundary)


# --------------------------------------------------------------------------
# walk-forward
# --------------------------------------------------------------------------
def walk_forward(con: duckdb.DuckDBPyConnection, frame: pd.DataFrame, cfg: ArenaConfig,
                 until: dt.date | None = None, log=print) -> tuple[pd.DataFrame, dict]:
    """Base-model OOF predictions for every block, then the hybrid stack; returns (preds, diagnostics)."""
    folds = cfg.folds
    blocks = folds.blocks(until)
    tasks = []
    for W, W_end in blocks:
        boundary = W - dt.timedelta(days=folds.embargo_days)
        tasks.append((block_labels(con, W), W, W_end, cfg, boundary))
    cols = ["snapshot_id", "climate_date", "station_id", "event_ticker", "as_of_ts", "local_hour", "bracket_lo",
            "bracket_hi", "p_market"]
    slim = frame  # workers need every feature column
    preds, diags = [], []
    t0 = time.time()
    if cfg.workers > 1 and len(tasks) > 1:
        ctx = mp.get_context("spawn")
        with cf.ProcessPoolExecutor(cfg.workers, mp_context=ctx, initializer=_init_worker, initargs=(slim,)) as ex:
            for i, (p, d) in enumerate(ex.map(_worker_block, tasks)):
                preds.append(p)
                diags.append(d)
                log(f"  block {d['block_start']}..{d['block_end']}: train {d['train_events']} ev, "
                    f"test {d['test_rows']} rows, {d.get('secs')}s ({i + 1}/{len(tasks)}, {time.time() - t0:.0f}s)")
    else:
        for i, (lab, W, W_end, c, boundary) in enumerate(tasks):
            p, d = fit_predict_block(slim, lab, W, W_end, c, boundary)
            preds.append(p)
            diags.append(d)
            log(f"  block {d['block_start']}..{d['block_end']}: {d.get('secs')}s ({i + 1}/{len(tasks)})")
    base = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame(columns=["snapshot_id"])
    oof = frame[cols].merge(base, on="snapshot_id", how="inner")
    # hybrid stack (sequential, cheap)
    stack_cols = [PCOL[m] for m in ("market",) + BASE_MODELS]
    stack_preds, stack_diag = [], []
    for W, W_end, in [(a, b) for a, b in blocks if a >= folds.stack_start]:
        boundary = W - dt.timedelta(days=folds.embargo_days)
        lab = block_labels(con, W)
        tr = _with_y(oof[(oof["climate_date"] < boundary) & (oof["climate_date"] >= folds.base_start)], lab)
        assert_embargo(tr["climate_date"], W, folds.embargo_days)
        st = HybridStack(stack_cols, cfg.stack).fit(tr)
        te = oof[(oof["climate_date"] >= W) & (oof["climate_date"] <= W_end)]
        stack_preds.append(pd.DataFrame({"snapshot_id": te["snapshot_id"].to_numpy(),
                                         "p_hybrid_stack": st.predict(te)}))
        stack_diag.append({"block_start": W.isoformat(), "train_events": st.n_events, "fitted": st.fitted,
                           "train_max_climate_date": str(tr["climate_date"].max()), "weights": st.weights()})
    sp = pd.concat(stack_preds, ignore_index=True) if stack_preds else pd.DataFrame(
        columns=["snapshot_id", "p_hybrid_stack"])
    out = oof.drop(columns=[c for c in cols if c not in ("snapshot_id",)]).merge(sp, on="snapshot_id", how="left")
    out = out.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)
    return out, {"blocks": diags, "stack": stack_diag, "seconds": round(time.time() - t0, 1)}


def predictions_digest_frame(con: duckdb.DuckDBPyConnection, cfg: ArenaConfig, until: dt.date) -> pd.DataFrame:
    """Feature store + market microprice + every arena model's predictions (for the G1 leakage proof)."""
    frame = load_features(con, cfg)
    preds, _ = walk_forward(con, frame, cfg, until=until, log=lambda *_: None)
    out = frame.merge(preds, on="snapshot_id", how="left")
    return out.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)
