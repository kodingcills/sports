"""Milestone-3 arena: the Milestone-2 walk-forward with the M3 feature set, the hurdle-BQN head, online
ACI calibration, and a hybrid stack that can be frozen at the development / holdout boundary.

Fold grid, embargo and point-in-time label rules are exactly Milestone 2's (``arena.ArenaFolds``,
``arena.block_labels``, ``engine.assert_embargo``): weekly blocks, training rows with
``climate_date < W - 1 day``, labels = first non-preliminary CLI known at ``W 00:00 UTC``.

Models (``M3_ALL``): market microprice, EMOS+ (Milestone-2 design), LightGBM residual and CatBoost
residual (M3 features), the Milestone-2 MLX net (M3 features), ``hurdle_bqn`` (calibrated online by
``AciTemperature`` on its own out-of-fold outcomes, labels known at each block start), and the hybrid
stack (out-of-fold log-linear pool, per decision hour).

Freezing (``freeze_from``): from the first block with ``W >= freeze_from`` on, the stack weights are
the ones fitted at that block (training dates ``< freeze_from - 1 day``, i.e. development dates only)
and are never refitted. Base models keep their weekly refit (their hyperparameters are fixed), and the
ACI temperature keeps its pre-registered online update: both are model mechanics, not selections.
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import multiprocessing as mp
import time
from dataclasses import dataclass, field

import duckdb
import numpy as np
import pandas as pd

from sports.features import build_features
from sports.models.common import event_codes
from sports.models.emos_plus import EmosPlusConfig, fit_emos_plus, predict_markets
from sports.models.gbm import CatBoostResidual, GbmConfig, LgbmResidual
from sports.models.hurdle_bqn import AciConfig, AciTemperature, HurdleBqn, HurdleConfig, temper
from sports.models.mlx_net import MlxConfig, MlxDistNet
from sports.models.stack import HybridStack, StackConfig

from .arena import KEY, ArenaFolds, _with_y, block_labels
from .engine import MarketConfig, assert_embargo

M3_BASE = ("emos_plus", "lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn")
M3_ALL = ("market",) + M3_BASE + ("hybrid_stack",)
M3_PCOL = {"market": "p_market", **{m: f"p_{m}" for m in M3_BASE}, "hybrid_stack": "p_hybrid_stack"}
M3_LABEL = {"market": "Market microprice", "emos_plus": "EMOS+", "lgbm_residual": "LightGBM residual",
            "catboost_residual": "CatBoost residual", "mlx_dist_net": "MLX dist net (M2 head)",
            "hurdle_bqn": "Hurdle-BQN + ACI (new)", "hybrid_stack": "Hybrid stack"}
ENSEMBLE_SPREAD_MODELS = ("emos_plus", "lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn")


@dataclass(frozen=True)
class Arena3Config:
    folds: ArenaFolds
    market: MarketConfig = field(default_factory=MarketConfig)
    emos: EmosPlusConfig = field(default_factory=EmosPlusConfig)
    gbm: GbmConfig = field(default_factory=lambda: GbmConfig(feature_set="m3"))
    mlx: MlxConfig = field(default_factory=lambda: MlxConfig(feature_set="m3"))
    hurdle: HurdleConfig = field(default_factory=HurdleConfig)
    aci: AciConfig = field(default_factory=AciConfig)
    stack: StackConfig = field(default_factory=StackConfig)
    freeze_from: dt.date | None = None
    workers: int = 3

    def to_dict(self) -> dict:
        return {"market": self.market.to_dict(), "emos_plus": self.emos.to_dict(), "gbm": self.gbm.to_dict(),
                "mlx": self.mlx.to_dict(), "hurdle_bqn": self.hurdle.to_dict(), "aci": self.aci.to_dict(),
                "stack": self.stack.to_dict(),
                "freeze_from": self.freeze_from.isoformat() if self.freeze_from else None}


def load_features3(con: duckdb.DuckDBPyConnection, cfg: Arena3Config, spine: str = "decision_snapshots"
                   ) -> pd.DataFrame:
    f = build_features(con, spine=spine, mcfg=cfg.market, m3=True)
    f["climate_date"] = pd.to_datetime(f["climate_date"]).dt.date
    return f


# --------------------------------------------------------------------------
# one block (worker process)
# --------------------------------------------------------------------------
_G: dict = {}


def _init_worker(frame: pd.DataFrame) -> None:
    _G["frame"] = frame


def fit_predict_block3(frame: pd.DataFrame, lab: pd.DataFrame, W: dt.date, W_end: dt.date, cfg: Arena3Config,
                       boundary: dt.date) -> tuple[pd.DataFrame, dict]:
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
    t = time.time()
    ev_tr = train.drop_duplicates(KEY)
    m = fit_emos_plus(ev_tr, ev_tr["label_f"].to_numpy(dtype="float64"), cfg.emos)
    out["p_emos_plus"] = predict_markets(m, test.drop_duplicates(KEY), test).to_numpy()
    diag["emos_plus"] = {"converged": m.converged, "message": m.message, "nit": m.nit, "secs": round(time.time() - t, 2)}
    trm = train[train["p_market"].notna()]
    tem = test["p_market"].notna().to_numpy()
    for name, cls, kw in (("lgbm_residual", LgbmResidual, cfg.gbm), ("catboost_residual", CatBoostResidual, cfg.gbm),
                          ("mlx_dist_net", MlxDistNet, cfg.mlx), ("hurdle_bqn", HurdleBqn, cfg.hurdle)):
        t = time.time()
        mdl = cls(kw).fit(trm)
        p = np.full(len(test), np.nan)
        if tem.any():
            p[tem] = mdl.predict(test[tem])
        out[f"p_{name}"] = p
        diag[name] = {"rounds": getattr(mdl, "n_rounds", None), "secs": round(time.time() - t, 2)}
    diag["secs"] = round(time.time() - t0, 2)
    return out, diag


def _worker_block(args):
    lab, W, W_end, cfg, boundary = args
    return fit_predict_block3(_G["frame"], lab, W, W_end, cfg, boundary)


# --------------------------------------------------------------------------
# ACI over the hurdle head's out-of-fold outputs (sequential, labels known at each block start)
# --------------------------------------------------------------------------
def apply_aci(oof: pd.DataFrame, labels_at: dict[dt.date, pd.DataFrame], blocks: list[tuple[dt.date, dt.date]],
              cfg: Arena3Config, raw_col: str = "p_hurdle_bqn_raw", out_col: str = "p_hurdle_bqn"
              ) -> tuple[pd.Series, list]:
    aci = AciTemperature(cfg.aci)
    res = pd.Series(np.nan, index=oof.index)
    done: set = set()
    taus = []
    for W, W_end in blocks:
        boundary = W - dt.timedelta(days=cfg.folds.embargo_days)
        lab = labels_at[W]
        # consume every labelled, already-predicted day before the embargo boundary, in date order
        pending = sorted(d for d in oof.loc[res.notna(), "climate_date"].unique() if d < boundary and d not in done)
        for d in pending:
            day = oof[(oof["climate_date"] == d) & res.notna()]
            day = _with_y(day.assign(_pcal=res[day.index].to_numpy()), lab)
            if not day.empty:
                aci.update_day(str(d), day["_pcal"].to_numpy(), event_codes(day), day["y"].to_numpy())
            done.add(d)
        blk = oof[(oof["climate_date"] >= W) & (oof["climate_date"] <= W_end) & oof[raw_col].notna()]
        if not blk.empty:
            ok = blk.groupby(KEY)[raw_col].transform(lambda s: s.notna().all()).to_numpy(dtype=bool)
            b = blk[ok]
            if not b.empty:
                res.loc[b.index] = temper(b[raw_col].to_numpy(), event_codes(b), aci.tau)
        taus.append({"block_start": W.isoformat(), "tau": aci.tau})
    return res, taus


# --------------------------------------------------------------------------
# walk-forward
# --------------------------------------------------------------------------
def walk_forward3(con: duckdb.DuckDBPyConnection, frame: pd.DataFrame, cfg: Arena3Config,
                  until: dt.date | None = None, log=print) -> tuple[pd.DataFrame, dict]:
    folds = cfg.folds
    blocks = folds.blocks(until)
    labels_at = {W: block_labels(con, W) for W, _ in blocks}
    tasks = [(labels_at[W], W, W_end, cfg, W - dt.timedelta(days=folds.embargo_days)) for W, W_end in blocks]
    preds, diags = [], []
    t0 = time.time()
    if cfg.workers > 1 and len(tasks) > 1:
        ctx = mp.get_context("spawn")
        with cf.ProcessPoolExecutor(cfg.workers, mp_context=ctx, initializer=_init_worker, initargs=(frame,)) as ex:
            for i, (p, d) in enumerate(ex.map(_worker_block, tasks)):
                preds.append(p)
                diags.append(d)
                log(f"  block {d['block_start']}..{d['block_end']}: train {d['train_events']} ev, "
                    f"test {d['test_rows']} rows, {d.get('secs')}s ({i + 1}/{len(tasks)}, {time.time() - t0:.0f}s)")
    else:
        for i, (lab, W, W_end, c, boundary) in enumerate(tasks):
            p, d = fit_predict_block3(frame, lab, W, W_end, c, boundary)
            preds.append(p)
            diags.append(d)
            log(f"  block {d['block_start']}..{d['block_end']}: {d.get('secs')}s ({i + 1}/{len(tasks)})")
    cols = ["snapshot_id", "climate_date", "station_id", "event_ticker", "as_of_ts", "local_hour", "bracket_lo",
            "bracket_hi", "p_market"]
    base = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame(columns=["snapshot_id"])
    oof = frame[cols].merge(base, on="snapshot_id", how="inner").reset_index(drop=True)
    if "p_hurdle_bqn" in oof:
        oof = oof.rename(columns={"p_hurdle_bqn": "p_hurdle_bqn_raw"})
        oof["p_hurdle_bqn"], aci_taus = apply_aci(oof, labels_at, blocks, cfg)
    else:
        aci_taus = []
    stack_cols = [M3_PCOL[m] for m in ("market",) + M3_BASE]
    stack_preds, stack_diag = [], []
    frozen: HybridStack | None = None
    for W, W_end in [(a, b) for a, b in blocks if a >= folds.stack_start]:
        boundary = W - dt.timedelta(days=folds.embargo_days)
        if frozen is not None:
            st = frozen
        else:
            tr = _with_y(oof[(oof["climate_date"] < boundary) & (oof["climate_date"] >= folds.base_start)],
                         labels_at[W])
            assert_embargo(tr["climate_date"], W, folds.embargo_days)
            st = HybridStack(stack_cols, cfg.stack).fit(tr)
            if cfg.freeze_from is not None and W >= cfg.freeze_from:
                frozen = st
            stack_diag.append({"block_start": W.isoformat(), "train_events": st.n_events, "fitted": st.fitted,
                               "train_max_climate_date": str(tr["climate_date"].max()), "weights": st.weights(),
                               "frozen_here": frozen is st})
        te = oof[(oof["climate_date"] >= W) & (oof["climate_date"] <= W_end)]
        stack_preds.append(pd.DataFrame({"snapshot_id": te["snapshot_id"].to_numpy(), "p_hybrid_stack": st.predict(te)}))
    sp = pd.concat(stack_preds, ignore_index=True) if stack_preds else pd.DataFrame(
        columns=["snapshot_id", "p_hybrid_stack"])
    out = oof.drop(columns=[c for c in cols if c != "snapshot_id"]).merge(sp, on="snapshot_id", how="left")
    out = out.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)
    return out, {"blocks": diags, "stack": stack_diag, "aci": aci_taus, "seconds": round(time.time() - t0, 1)}


def digest_frame3(con: duckdb.DuckDBPyConnection, cfg: Arena3Config, until: dt.date, spines: dict[str, str]
                  ) -> pd.DataFrame:
    """Features + every M3 model's predictions for each spine (G1 on the real store)."""
    parts = []
    for kind, spine in spines.items():
        frame = load_features3(con, cfg, spine)
        preds, _ = walk_forward3(con, frame, cfg, until=until, log=lambda *_: None)
        f = frame.merge(preds, on="snapshot_id", how="left")
        f.insert(0, "spine_kind", kind)
        parts.append(f)
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["spine_kind", "snapshot_id"], kind="mergesort").reset_index(drop=True)
