"""Gradient-boosted arena models on market-level rows (one row per bracket snapshot).

* ``lgbm_direct``: LightGBM binary classifier of "this bracket resolves YES"
  from weather/physics features and the bracket's position relative to the
  forecasts and the running max. No market input (standalone weather model).
* ``lgbm_residual``: residual over the market,
  ``logit p = logit p_market + f(weather, microstructure, bracket)``, via
  LightGBM ``init_score = logit(p_market)``.
* ``catboost_residual``: the same residual target with CatBoost symmetric
  (oblivious) trees, ``baseline = logit(p_market)``, city and local decision
  hour as native categorical features (CatBoost builds their interactions).

All outputs are simplex-normalised across the brackets of each event
snapshot. Iteration counts come from early stopping on the most recent 15%
of training dates (internal, strictly inside the training fold); the model is
then refit on the whole fold with that count. Threads are fixed so results
are bit-for-bit reproducible.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from sports.features.store import (BRACKET_FEATURES, BRACKET_MARKET_FEATURES, EVENT_FEATURES, FEATURE_SETS,
                                   MARKET_EVENT_FEATURES)

from .common import event_codes, logit, sigmoid, simplex_normalize, time_val_split

DIRECT_FEATURES = EVENT_FEATURES + BRACKET_FEATURES
RESIDUAL_FEATURES = EVENT_FEATURES + MARKET_EVENT_FEATURES + BRACKET_FEATURES + BRACKET_MARKET_FEATURES
CAT_FEATURES = ["station_id", "local_hour_cat"]


def cat_features(feature_set: str) -> list[str]:
    """CatBoost categorical columns; a city-agnostic feature set (``+agn``) drops the station identity."""
    return [c for c in CAT_FEATURES if not (c == "station_id" and FEATURE_SETS[feature_set].get("agnostic"))]


def direct_features(feature_set: str) -> list[str]:
    fs = FEATURE_SETS[feature_set]
    return fs["event"] + fs["bracket"]


def residual_features(feature_set: str) -> list[str]:
    fs = FEATURE_SETS[feature_set]
    return fs["event"] + MARKET_EVENT_FEATURES + fs["bracket"] + BRACKET_MARKET_FEATURES


@dataclass(frozen=True)
class GbmConfig:
    threads: int = 4
    seed: int = 20261219
    max_rounds: int = 2000
    early_stop: int = 100
    val_frac: float = 0.15
    lgbm_direct: tuple = (("learning_rate", 0.03), ("num_leaves", 31), ("min_data_in_leaf", 200),
                          ("feature_fraction", 0.8), ("bagging_fraction", 0.8), ("bagging_freq", 1),
                          ("lambda_l2", 1.0))
    lgbm_residual: tuple = (("learning_rate", 0.02), ("num_leaves", 15), ("min_data_in_leaf", 400),
                            ("feature_fraction", 0.7), ("bagging_fraction", 0.8), ("bagging_freq", 1),
                            ("lambda_l2", 10.0))
    catboost: tuple = (("learning_rate", 0.05), ("depth", 6), ("l2_leaf_reg", 10.0), ("border_count", 128))
    feature_set: str = "m2"  # "m3" adds guidance, consensus and exact-cliff features (Milestone 3)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("lgbm_direct", "lgbm_residual", "catboost"):
            d[k] = dict(d[k])
        return d


def _lgb_params(cfg: GbmConfig, extra: tuple) -> dict:
    return {"objective": "binary", "verbose": -1, "num_threads": cfg.threads, "seed": cfg.seed,
            "deterministic": True, "force_col_wise": True, **dict(extra)}


def _fit_lgb(X: pd.DataFrame, y: np.ndarray, init: np.ndarray | None, dates: pd.Series, cfg: GbmConfig,
             extra: tuple):
    import lightgbm as lgb

    params = _lgb_params(cfg, extra)
    val = time_val_split(dates, cfg.val_frac)
    best = cfg.max_rounds // 4
    if val.any() and (~val).any():
        dtr = lgb.Dataset(X[~val], y[~val], init_score=None if init is None else init[~val], free_raw_data=False)
        dva = lgb.Dataset(X[val], y[val], init_score=None if init is None else init[val], reference=dtr)
        b = lgb.train(params, dtr, cfg.max_rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(cfg.early_stop, verbose=False)])
        best = max(int(b.best_iteration), 10)
    dall = lgb.Dataset(X, y, init_score=init)
    return lgb.train(params, dall, best), best


class LgbmDirect:
    name = "lgbm_direct"

    def __init__(self, cfg: GbmConfig = GbmConfig()):
        self.cfg = cfg

    def fit(self, tr: pd.DataFrame) -> "LgbmDirect":
        self.booster, self.n_rounds = _fit_lgb(tr[direct_features(self.cfg.feature_set)], tr["y"].to_numpy(), None,
                                               tr["climate_date"], self.cfg, self.cfg.lgbm_direct)
        return self

    def predict(self, te: pd.DataFrame) -> np.ndarray:
        p = self.booster.predict(te[direct_features(self.cfg.feature_set)], num_threads=self.cfg.threads)
        return simplex_normalize(p, event_codes(te))


class LgbmResidual:
    name = "lgbm_residual"

    def __init__(self, cfg: GbmConfig = GbmConfig()):
        self.cfg = cfg

    def fit(self, tr: pd.DataFrame) -> "LgbmResidual":
        init = logit(tr["p_market"].to_numpy())
        self.booster, self.n_rounds = _fit_lgb(tr[residual_features(self.cfg.feature_set)], tr["y"].to_numpy(), init,
                                               tr["climate_date"], self.cfg, self.cfg.lgbm_residual)
        return self

    def predict(self, te: pd.DataFrame) -> np.ndarray:
        raw = self.booster.predict(te[residual_features(self.cfg.feature_set)], raw_score=True,
                                   num_threads=self.cfg.threads)
        p = sigmoid(logit(te["p_market"].to_numpy()) + raw)
        return simplex_normalize(p, event_codes(te))


def _cat_frame(df: pd.DataFrame, feature_set: str = "m2") -> pd.DataFrame:
    X = df[residual_features(feature_set)].copy()
    if "station_id" in cat_features(feature_set):
        X["station_id"] = df["station_id"].astype(str).to_numpy()
    X["local_hour_cat"] = df["local_hour"].astype(int).astype(str).to_numpy()
    return X


class CatBoostResidual:
    name = "catboost_residual"

    def __init__(self, cfg: GbmConfig = GbmConfig()):
        self.cfg = cfg

    def _model(self, iters: int, use_best: bool):
        from catboost import CatBoostClassifier

        return CatBoostClassifier(iterations=iters, loss_function="Logloss", random_seed=self.cfg.seed,
                                  thread_count=self.cfg.threads, verbose=0, allow_writing_files=False,
                                  use_best_model=use_best, od_type="Iter" if use_best else None,
                                  od_wait=self.cfg.early_stop if use_best else None, **dict(self.cfg.catboost))

    def fit(self, tr: pd.DataFrame) -> "CatBoostResidual":
        from catboost import Pool

        X, y = _cat_frame(tr, self.cfg.feature_set), tr["y"].to_numpy().astype(int)
        base = logit(tr["p_market"].to_numpy())
        val = time_val_split(tr["climate_date"], self.cfg.val_frac)
        best = self.cfg.max_rounds // 4
        if val.any() and (~val).any():
            m = self._model(self.cfg.max_rounds // 2, True)
            m.fit(Pool(X[~val], y[~val], cat_features=cat_features(self.cfg.feature_set), baseline=base[~val]),
                  eval_set=Pool(X[val], y[val], cat_features=cat_features(self.cfg.feature_set), baseline=base[val]))
            best = max(int(m.get_best_iteration()) + 1, 10)
        self.model = self._model(best, False).fit(Pool(X, y, cat_features=cat_features(self.cfg.feature_set), baseline=base))
        self.n_rounds = best
        return self

    def predict(self, te: pd.DataFrame) -> np.ndarray:
        from catboost import Pool

        pool = Pool(_cat_frame(te, self.cfg.feature_set), cat_features=cat_features(self.cfg.feature_set),
                    baseline=logit(te["p_market"].to_numpy()))
        raw = self.model.predict(pool, prediction_type="RawFormulaVal", thread_count=self.cfg.threads)
        return simplex_normalize(sigmoid(raw), event_codes(te))
