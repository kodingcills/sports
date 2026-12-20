"""Spatial walk-forward: the frozen M3 / v1.2 walk-forward fitted on the five development stations only, with the
same fitted objects applied to the spatial out-of-sample stations.

``walk_forward3_spatial`` follows ``sports.backtest.arena3.walk_forward3`` line for line on the development frame
(same blocks, embargo, training rows, labels, fits, ACI and stack), so its development predictions must equal the
stored v1.2 predictions; the only addition is that every fitted object also predicts the out-of-sample rows of the
same block, in a separate call (the development test batch is never changed).

Isolation (asserted, not assumed):

* training rows / labels: ``frame_dev`` only, and the point-in-time labels are filtered to the development stations
  before any join (``dev_labels``); an out-of-sample station in a label table or in ``frame_dev`` raises;
* EMOS+, LightGBM, CatBoost, MLX and Hurdle-BQN are fitted on ``frame_dev`` rows (``fit_predict_block_spatial``);
* ACI: the frozen ``apply_aci`` runs on the development out-of-fold rows; the out-of-sample raw hurdle outputs of a
  block are tempered with that block's temperature (the one the development rows of the block received). The same
  result is cross-checked by running ``apply_aci`` on development + out-of-sample rows together with
  development-only labels (out-of-sample rows can then never enter an update);
* stack: fitted per block on development out-of-fold rows only, then applied to both.
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import multiprocessing as mp
import time

import numpy as np
import pandas as pd

from sports.backtest.arena import KEY, _with_y, block_labels
from sports.backtest.arena3 import M3_BASE, M3_PCOL, Arena3Config, apply_aci
from sports.backtest.engine import assert_embargo
from sports.models.common import event_codes
from sports.models.emos_plus import fit_emos_plus, predict_markets
from sports.models.gbm import CatBoostResidual, LgbmResidual
from sports.models.hurdle_bqn import HurdleBqn, temper
from sports.models.mlx_net import MlxDistNet
from sports.models.stack import HybridStack

from . import config as C

OOF_COLS = ["snapshot_id", "climate_date", "station_id", "event_ticker", "as_of_ts", "local_hour", "bracket_lo",
            "bracket_hi", "p_market"]


class SpatialLeak(AssertionError):
    """An out-of-sample station reached a fit, a label table or the training frame."""


def dev_labels(lab: pd.DataFrame, train_stations=C.DEV_STATIONS, oos_labels: str = "refuse") -> pd.DataFrame:
    """Point-in-time labels restricted to the training stations, before any join.

    ``oos_labels="refuse"`` (the scored run, whose label store holds development stations only): any other station
    raises. ``"drop"`` (the G1 proof, whose single dev + OOS store must also hold KPHL / KLAX CLI reports because
    their own 30-day station features read them): KPHL / KLAX label rows are removed here, so none can reach a fit;
    any station that is neither development nor spatial OOS still raises."""
    out = lab[lab["station_id"].isin(train_stations)].reset_index(drop=True)
    if len(out) != len(lab):
        other = set(lab["station_id"]) - set(train_stations)
        if oos_labels != "drop" or other - set(C.STATIONS):
            raise SpatialLeak(f"label table holds non-development stations {sorted(other)}")
    return out


def _check_split(frame_dev: pd.DataFrame, frame_oos: pd.DataFrame, train_stations) -> None:
    bad = set(frame_dev["station_id"]) - set(train_stations)
    if bad:
        raise SpatialLeak(f"development frame holds {sorted(bad)}")
    if set(frame_oos["station_id"]) & set(train_stations):
        raise SpatialLeak("out-of-sample frame holds development stations")
    if set(frame_dev["snapshot_id"]) & set(frame_oos["snapshot_id"]):
        raise SpatialLeak("snapshot ids shared between development and out-of-sample frames")


# --------------------------------------------------------------------------
# one block (worker process): arena3.fit_predict_block3 + out-of-sample predictions from the same fitted objects
# --------------------------------------------------------------------------
_G: dict = {}


def _init_worker(frame: pd.DataFrame, oos: pd.DataFrame) -> None:
    _G["frame"], _G["oos"] = frame, oos


def fit_predict_block_spatial(frame: pd.DataFrame, oos: pd.DataFrame, lab: pd.DataFrame, W: dt.date, W_end: dt.date,
                              cfg: Arena3Config, boundary: dt.date, train_stations=C.DEV_STATIONS
                              ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    t0 = time.time()
    train = _with_y(frame[frame["climate_date"] < boundary], lab)
    assert_embargo(train["climate_date"], W, cfg.folds.embargo_days)
    if set(train["station_id"]) - set(train_stations):
        raise SpatialLeak(f"block {W}: training rows from {sorted(set(train['station_id']) - set(train_stations))}")
    test = frame[(frame["climate_date"] >= W) & (frame["climate_date"] <= W_end)].copy()
    test_o = oos[(oos["climate_date"] >= W) & (oos["climate_date"] <= W_end)].copy()
    out = test[["snapshot_id"]].copy()
    out_o = test_o[["snapshot_id"]].copy()
    diag: dict = {"block_start": W.isoformat(), "block_end": W_end.isoformat(), "train_rows": int(len(train)),
                  "train_events": int(train[KEY].drop_duplicates().shape[0]),
                  "train_stations": sorted(set(train["station_id"])),
                  "train_max_climate_date": str(train["climate_date"].max()), "test_rows": int(len(test)),
                  "oos_test_rows": int(len(test_o))}
    if test.empty:
        return out, out_o, diag
    t = time.time()
    ev_tr = train.drop_duplicates(KEY)
    m = fit_emos_plus(ev_tr, ev_tr["label_f"].to_numpy(dtype="float64"), cfg.emos)
    out["p_emos_plus"] = predict_markets(m, test.drop_duplicates(KEY), test).to_numpy()
    if len(test_o):
        out_o["p_emos_plus"] = predict_markets(m, test_o.drop_duplicates(KEY), test_o).to_numpy()
    diag["emos_plus"] = {"converged": m.converged, "message": m.message, "nit": m.nit, "secs": round(time.time() - t, 2)}
    trm = train[train["p_market"].notna()]
    tem = test["p_market"].notna().to_numpy()
    tem_o = test_o["p_market"].notna().to_numpy()
    for name, cls, kw in (("lgbm_residual", LgbmResidual, cfg.gbm), ("catboost_residual", CatBoostResidual, cfg.gbm),
                          ("mlx_dist_net", MlxDistNet, cfg.mlx), ("hurdle_bqn", HurdleBqn, cfg.hurdle)):
        t = time.time()
        mdl = cls(kw).fit(trm)
        p = np.full(len(test), np.nan)
        if tem.any():
            p[tem] = mdl.predict(test[tem])
        out[f"p_{name}"] = p
        po = np.full(len(test_o), np.nan)
        if tem_o.any():
            po[tem_o] = mdl.predict(test_o[tem_o])
        out_o[f"p_{name}"] = po
        diag[name] = {"rounds": getattr(mdl, "n_rounds", None), "secs": round(time.time() - t, 2)}
    diag["secs"] = round(time.time() - t0, 2)
    return out, out_o, diag


def _worker_block(args):
    lab, W, W_end, cfg, boundary = args
    return fit_predict_block_spatial(_G["frame"], _G["oos"], lab, W, W_end, cfg, boundary)


# --------------------------------------------------------------------------
# walk-forward
# --------------------------------------------------------------------------
def walk_forward3_spatial(con, frame_dev: pd.DataFrame, frame_oos: pd.DataFrame, cfg: Arena3Config,
                          until: dt.date | None = None, train_stations=C.DEV_STATIONS, log=print,
                          oos_labels: str = "refuse") -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(development predictions, out-of-sample predictions, diagnostics); see the module docstring."""
    _check_split(frame_dev, frame_oos, train_stations)
    if cfg.freeze_from is not None:
        raise ValueError("the frozen v1.2 steps refit the stack every block (freeze_from is None)")
    folds = cfg.folds
    blocks = folds.blocks(until)
    labels_at = {W: dev_labels(block_labels(con, W), train_stations, oos_labels) for W, _ in blocks}
    tasks = [(labels_at[W], W, W_end, cfg, W - dt.timedelta(days=folds.embargo_days)) for W, W_end in blocks]
    preds, preds_o, diags = [], [], []
    t0 = time.time()
    if cfg.workers > 1 and len(tasks) > 1:
        ctx = mp.get_context("spawn")
        with cf.ProcessPoolExecutor(cfg.workers, mp_context=ctx, initializer=_init_worker,
                                    initargs=(frame_dev, frame_oos)) as ex:
            for i, (p, po, d) in enumerate(ex.map(_worker_block, tasks)):
                preds.append(p)
                preds_o.append(po)
                diags.append(d)
                log(f"  block {d['block_start']}..{d['block_end']}: train {d['train_events']} ev "
                    f"{','.join(d['train_stations'])}, test {d['test_rows']} + oos {d['oos_test_rows']} rows, "
                    f"{d.get('secs')}s ({i + 1}/{len(tasks)}, {time.time() - t0:.0f}s)")
    else:
        for i, (lab, W, W_end, c, boundary) in enumerate(tasks):
            p, po, d = fit_predict_block_spatial(frame_dev, frame_oos, lab, W, W_end, c, boundary, train_stations)
            preds.append(p)
            preds_o.append(po)
            diags.append(d)
            log(f"  block {d['block_start']}..{d['block_end']}: {d.get('secs')}s ({i + 1}/{len(tasks)})")
    for d in diags:
        if set(d["train_stations"]) - set(train_stations):
            raise SpatialLeak(f"block {d['block_start']} trained on {d['train_stations']}")

    def oof_of(frame, parts):
        base = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["snapshot_id"])
        o = frame[OOF_COLS].merge(base, on="snapshot_id", how="inner").reset_index(drop=True)
        return o.rename(columns={"p_hurdle_bqn": "p_hurdle_bqn_raw"})

    oof = oof_of(frame_dev, preds)
    oof_o = oof_of(frame_oos, preds_o)
    # ACI: the frozen routine on development rows; out-of-sample rows tempered with each block's temperature
    oof["p_hurdle_bqn"], aci_taus = apply_aci(oof, labels_at, blocks, cfg)
    tau_of = {pd.Timestamp(x["block_start"]).date(): x["tau"] for x in aci_taus}
    res_o = pd.Series(np.nan, index=oof_o.index)
    for W, W_end in blocks:
        blk = oof_o[(oof_o["climate_date"] >= W) & (oof_o["climate_date"] <= W_end) & oof_o["p_hurdle_bqn_raw"].notna()]
        if not blk.empty:
            ok = blk.groupby(KEY)["p_hurdle_bqn_raw"].transform(lambda s: s.notna().all()).to_numpy(dtype=bool)
            b = blk[ok]
            if not b.empty:
                res_o.loc[b.index] = temper(b["p_hurdle_bqn_raw"].to_numpy(), event_codes(b), tau_of[W])
    oof_o["p_hurdle_bqn"] = res_o
    aci_check = aci_cross_check(oof, oof_o, labels_at, blocks, cfg)
    # stack: fitted on development out-of-fold rows only, applied to both
    stack_cols = [M3_PCOL[m] for m in ("market",) + M3_BASE]
    sp, sp_o, stack_diag = [], [], []
    for W, W_end in [(a, b) for a, b in blocks if a >= folds.stack_start]:
        boundary = W - dt.timedelta(days=folds.embargo_days)
        tr = _with_y(oof[(oof["climate_date"] < boundary) & (oof["climate_date"] >= folds.base_start)], labels_at[W])
        assert_embargo(tr["climate_date"], W, folds.embargo_days)
        if set(tr["station_id"]) - set(train_stations):
            raise SpatialLeak(f"stack block {W} trained on {sorted(set(tr['station_id']))}")
        st = HybridStack(stack_cols, cfg.stack).fit(tr)
        stack_diag.append({"block_start": W.isoformat(), "train_events": st.n_events, "fitted": st.fitted,
                           "train_max_climate_date": str(tr["climate_date"].max()), "weights": st.weights(),
                           "train_stations": sorted(set(tr["station_id"]))})
        te = oof[(oof["climate_date"] >= W) & (oof["climate_date"] <= W_end)]
        sp.append(pd.DataFrame({"snapshot_id": te["snapshot_id"].to_numpy(), "p_hybrid_stack": st.predict(te)}))
        te_o = oof_o[(oof_o["climate_date"] >= W) & (oof_o["climate_date"] <= W_end)]
        if len(te_o):
            sp_o.append(pd.DataFrame({"snapshot_id": te_o["snapshot_id"].to_numpy(), "p_hybrid_stack": st.predict(te_o)}))

    def finish(o, parts):
        s = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["snapshot_id", "p_hybrid_stack"])
        r = o.drop(columns=[c for c in OOF_COLS if c != "snapshot_id"]).merge(s, on="snapshot_id", how="left")
        return r.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)

    return finish(oof, sp), finish(oof_o, sp_o), {"blocks": diags, "stack": stack_diag, "aci": aci_taus,
                                                  "aci_cross_check": aci_check, "seconds": round(time.time() - t0, 1)}


def aci_cross_check(oof: pd.DataFrame, oof_o: pd.DataFrame, labels_at: dict, blocks, cfg: Arena3Config) -> dict:
    """The frozen ``apply_aci`` on development + out-of-sample rows together, with development-only labels, must give
    the same tempered probabilities as the split computation above (out-of-sample rows can never update tau)."""
    both = pd.concat([oof.drop(columns=["p_hurdle_bqn"]), oof_o.drop(columns=["p_hurdle_bqn"])], ignore_index=True)
    res, _ = apply_aci(both, labels_at, blocks, cfg)
    a = np.concatenate([oof["p_hurdle_bqn"].to_numpy(dtype="float64"), oof_o["p_hurdle_bqn"].to_numpy(dtype="float64")])
    b = res.to_numpy(dtype="float64")
    same_nan = bool(np.array_equal(np.isnan(a), np.isnan(b)))
    m = ~np.isnan(a) & ~np.isnan(b)
    mx = float(np.max(np.abs(a[m] - b[m]))) if m.any() else 0.0
    if not same_nan or mx != 0.0:
        raise SpatialLeak(f"ACI cross-check failed (same NaN pattern {same_nan}, max |dp| {mx})")
    return {"rows": int(len(both)), "max_abs_dp": mx, "identical": True}
