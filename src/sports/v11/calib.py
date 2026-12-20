"""Walk-forward post-hoc recalibration of the hybrid stack's bracket probabilities (Challenger v1.1 test).

For each weekly block W of the frozen M3 grid (from the stack start), a calibrator is fitted on the
stack's own out-of-fold predictions of climate dates < W - 1 day whose first final CLI was issued by
W 00:00 UTC, applied to the block, and the event's brackets are renormalised to sum to 1:

* ``beta``     -- Beta calibration (Kull et al. 2017): logit q = a ln p - b ln(1 - p) + c, logistic MLE.
* ``isotonic`` -- pool-adjacent-violators isotonic map of p, linear interpolation between block knots.

Blocks with fewer than ``min_rows`` training rows keep the stack output unchanged.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from sports.analysis.dev_stats import logistic_fit
from sports.backtest.arena import ArenaFolds
from sports.models.common import event_codes

from . import guard

EPS = 1e-4


def _beta_fit(p, y):
    q = np.clip(p, EPS, 1 - EPS)
    X = np.column_stack([np.ones(len(q)), np.log(q), -np.log(1 - q)])
    return logistic_fit(X, y.astype("float64"), iters=50)


def _beta_apply(beta, p):
    q = np.clip(p, EPS, 1 - EPS)
    z = beta[0] + beta[1] * np.log(q) - beta[2] * np.log(1 - q)
    return 1 / (1 + np.exp(-z))


def _pav(p, y):
    o = np.argsort(p, kind="mergesort")
    x, v, w = p[o].astype("float64"), y[o].astype("float64"), np.ones(len(p))
    xs, vs, ws = [], [], []
    for xi, vi, wi in zip(x, v, w):
        xs.append([xi, xi]), vs.append(vi), ws.append(wi)
        while len(vs) > 1 and vs[-2] >= vs[-1]:
            tot = ws[-2] + ws[-1]
            vs[-2] = (vs[-2] * ws[-2] + vs[-1] * ws[-1]) / tot
            ws[-2] = tot
            xs[-2][1] = xs[-1][1]
            vs.pop(), ws.pop(), xs.pop()
    kx = np.array([(a + b) / 2 for a, b in xs])
    return kx, np.clip(np.array(vs), EPS, 1 - EPS)


def walk_forward_recalibrate(f: pd.DataFrame, pcol: str, labels: pd.DataFrame, folds: ArenaFolds, method: str,
                             min_rows: int = 2000) -> np.ndarray:
    guard.assert_frame_dates(f, name="recalibration frame")
    guard.assert_frame_dates(labels, name="labels")
    known = labels[["event_ticker", "cli_first_final_issued_ts"]].copy()
    known["cli_first_final_issued_ts"] = pd.to_datetime(known["cli_first_final_issued_ts"])
    g = f.merge(known, on="event_ticker", how="left")
    p = g[pcol].to_numpy(dtype="float64")
    out = p.copy()
    cd = g["climate_date"].to_numpy()
    for W, W_end in folds.blocks(guard.DEV_END):
        if W < folds.stack_start:
            continue
        blk = (cd >= W) & (cd <= W_end)
        if not blk.any():
            continue
        tr = (cd < W - dt.timedelta(days=folds.embargo_days)) & (
            g["cli_first_final_issued_ts"] <= pd.Timestamp(W)).to_numpy() & np.isfinite(p)
        if tr.sum() < min_rows:
            continue
        y = g["y"].to_numpy(dtype="float64")[tr]
        if method == "beta":
            out[blk] = _beta_apply(_beta_fit(p[tr], y), p[blk])
        elif method == "isotonic":
            kx, kv = _pav(p[tr], y)
            out[blk] = np.interp(p[blk], kx, kv)
        else:
            raise ValueError(method)
    codes = event_codes(g)
    s = np.bincount(codes, weights=out)
    return out / s[codes]
