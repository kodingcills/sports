"""Hybrid stack (arena model ``hybrid_stack``): out-of-fold log-linear pool with per-hour calibration.

For an event snapshot at local decision hour h with base-model bracket
probabilities p_{m,i} (market microprice, EMOS+, LightGBM direct/residual,
CatBoost residual, MLX net):

    z_i = sum_m w_{h,m} * log max(p_{m,i}, 1e-6),     p_i = softmax_i(z_i)

This is Dirichlet calibration without class biases (a bracket's position in
the grid is not a class), applied to the pooled log-odds; the overall scale of
w_h is the temperature, so temperature scaling is nested. The weights are fit
by minimising the multi-bracket cross-entropy plus ``ridge`` * ||w - w0||^2
(w0 = 1 on the market, 0 elsewhere) on base-model predictions that were
themselves out of fold (each made by a model trained strictly before its
block), restricted to climate dates before the stack block's embargo boundary
and labels known at the block's training time. No future fold is ever read.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .common import P_FLOOR, event_codes


@dataclass(frozen=True)
class StackConfig:
    ridge: float = 1e-3  # per event snapshot
    per_hour: bool = True
    min_events: int = 200

    def to_dict(self) -> dict:
        return asdict(self)


class HybridStack:
    name = "hybrid_stack"

    def __init__(self, base_cols: list[str], cfg: StackConfig = StackConfig(), market_col: str = "p_market"):
        self.base_cols = list(base_cols)
        self.cfg = cfg
        self.market_col = market_col

    def _arrays(self, df: pd.DataFrame):
        X = np.log(np.clip(df[self.base_cols].to_numpy(dtype="float64"), P_FLOOR, 1.0))
        codes = event_codes(df)
        hours = df["local_hour"].astype(int).to_numpy()
        return X, codes, hours

    def _groups(self, hours: np.ndarray) -> np.ndarray:
        if not self.cfg.per_hour:
            return np.zeros(len(hours), dtype=int)
        return np.searchsorted(self.hours_, hours)

    def fit(self, tr: pd.DataFrame) -> "HybridStack":
        tr = tr[tr[self.base_cols].notna().all(axis=1) & tr["y"].notna()]
        ok = tr.groupby(["event_ticker", "as_of_ts"])["y"].transform("sum") == 1
        tr = tr[ok]
        X, codes, hours = self._arrays(tr)
        self.hours_ = np.array(sorted(set(hours.tolist())) if self.cfg.per_hour else [0])
        g = self._groups(hours)
        G, Mn = len(self.hours_), X.shape[1]
        y = tr["y"].to_numpy(dtype="float64")
        n_ev = codes.max() + 1 if len(codes) else 0
        self.n_events = int(n_ev)
        w0 = np.zeros((G, Mn))
        w0[:, self.base_cols.index(self.market_col)] = 1.0
        if n_ev < self.cfg.min_events:
            self.W = w0
            self.fitted = False
            return self
        lam = self.cfg.ridge * n_ev

        def obj(flat):
            W = flat.reshape(G, Mn)
            z = np.einsum("nm,nm->n", X, W[g])
            zmax = np.full(n_ev, -np.inf)
            np.maximum.at(zmax, codes, z)
            e = np.exp(z - zmax[codes])
            s = np.bincount(codes, weights=e, minlength=n_ev)
            logp = z - zmax[codes] - np.log(s[codes])
            nll = -np.sum(y * logp)
            p = np.exp(logp)
            r = (p - y)[:, None] * X  # d nll / d W_{g(n)}
            grad = np.zeros((G, Mn))
            np.add.at(grad, g, r)
            d = W - w0
            return (nll + lam * np.sum(d * d)) / n_ev, (grad + 2 * lam * d).ravel() / n_ev

        res = minimize(obj, w0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.W = res.x.reshape(G, Mn)
        self.fitted = bool(res.success)
        self.train_nll = float(res.fun)
        return self

    def predict(self, te: pd.DataFrame) -> np.ndarray:
        out = np.full(len(te), np.nan)
        ok_ev = te[self.base_cols].notna().all(axis=1).groupby([te["event_ticker"], te["as_of_ts"]]).transform("all")
        sub = te[ok_ev.to_numpy()]
        if sub.empty:
            return out
        X, codes, hours = self._arrays(sub)
        g = np.searchsorted(self.hours_, hours) if self.cfg.per_hour else np.zeros(len(hours), dtype=int)
        known = np.isin(hours, self.hours_) if self.cfg.per_hour else np.ones(len(hours), dtype=bool)
        w0 = np.zeros(X.shape[1])
        w0[self.base_cols.index(self.market_col)] = 1.0
        Wr = np.where(known[:, None], self.W[np.clip(g, 0, len(self.hours_) - 1)], w0)
        z = np.einsum("nm,nm->n", X, Wr)
        n_ev = codes.max() + 1
        zmax = np.full(n_ev, -np.inf)
        np.maximum.at(zmax, codes, z)
        e = np.exp(z - zmax[codes])
        s = np.bincount(codes, weights=e, minlength=n_ev)
        out[ok_ev.to_numpy()] = e / s[codes]
        return out

    def weights(self) -> dict:
        return {str(int(h)): dict(zip(self.base_cols, map(float, w))) for h, w in zip(self.hours_, self.W)}
