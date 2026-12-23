"""Self-contained inference for the frozen d0_00z_rev (h5_stack) model.

Loads data/frozen_d0_00z_rev_model/ (every head, the ACI temperature and the per-hour HybridStack fit
ONLY on climate_date <= 2026-12-16, see research/HOLDOUT_PREREG.md section 3) and reproduces
research/infer_frozen_d0_rev.py exactly, without importing any research script and without the external
diag-place-vs-time worktree: the city-agnostic EMOS+ / CatBoost / MLX / hurdle BQN / HybridStack model code
that built the artifact is included below verbatim (its source sha256 values are recorded in the artifact
manifest under model_code_sha256 and are checked here against PORTED_MODEL_CODE_SHA256).

The only package imports are modules byte-identical between main and that worktree
(sports.models.emos, sports.contracts.cli_rounding).

Input df: bracket-level rows with the step2b_arm2_wn3_rev features already computed, plus event_ticker,
as_of_ts, station_id, local_hour, p_market, running_max_f, bracket_lo/hi, bracket_rank.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

HEADS5 = ("emos_plus", "lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn")
KEY = ["event_ticker", "as_of_ts"]
FEATURE_SET = "step2b_arm2_wn3_rev"

PORTED_MODEL_CODE_SHA256 = {
    "models/emos_plus.py": "2ad6858e596fe8e99540bf1427430a84eab14daaf42903408173e616a2bd2911",
    "models/gbm.py": "6a4486bdcbba80db6f9d1d6d4a49e02e3b97239b4d42d1a098e57308771bdde7",
    "models/mlx_net.py": "41d23a66fd5bcb5a92627cbe4969207fbc8f8fc71eeef9b4057245e7dce3e2d7",
    "models/hurdle_bqn.py": "34bdf8b860091aa39d75fea21cdbcc97ddaad3755a462b4dedea5e6ccf7f1645",
    "models/stack.py": "1be2d446720f8891cd2f86edd38ceea2b84ba07da63dc5e2e18961a51c6e6519",
    "models/common.py": "44aef01ec2d028d71a0d0acdcf0de8f31b74799e4c0b980a3bc973ea105784ba",
    "features/store.py": "b85aa55bb49f0b355c0de3d063367754d75c882c60d75859ab915e68bab0f44d",
}

# Feature-list constants from sports.features.store (identical in both trees). EVENT_FEATURES and
# BRACKET_FEATURES only feed the unused lgbm_direct list; residual / network inputs use the feature set.
EVENT_FEATURES: list[str] = []
BRACKET_FEATURES: list[str] = []
MARKET_EVENT_FEATURES = [
    "mkt_mean", "mkt_std", "mkt_mean_mom_1h", "mkt_mean_mom_3h", "overround_ask", "overround_mid",
    "event_n_one_sided", "mkt_p_max", "nwp_minus_mkt", "nbm_minus_mkt", "hrrr_minus_mkt", "mkt_minus_max",
]
BRACKET_MARKET_FEATURES = [
    "yes_bid", "yes_ask", "raw_mid", "spread", "one_sided", "p_market", "logit_p_market", "mom_1h", "mom_3h",
    "quote_age_min", "volume", "open_interest", "b_rel_mkt", "b_z_mkt",
]

# step2b_arm2_wn3_rev feature set, copied from data/frozen_d0_00z_rev_model/manifest.json ("feature_names").
# feature_set_sha256() of this dict must equal the manifest "feature_sha256".
FEATURE_SETS: dict[str, dict] = {
    "step2b_arm2_wn3_rev": {
        "event": [
            "nbm_tmax_f", "nbm_sd_f", "nbm_jump_f", "hrrr_day_max_f", "hrrr_rem_max_f", "hrrr_c1_max_f",
            "hrrr_jump_f", "hrrr_v18_f", "hrrr_v21_f", "hrrr_v24_f", "hrrr_slope_18_21", "gefs_mean_f",
            "gefs_spread_f", "gefs_jump_f", "hrrr_minus_nbm", "gefs_minus_nbm", "nwp_mean_f", "nwp_std_f",
            "unc_ratio_hrrr_nbm", "spread_ratio_gefs_nbm", "hrrr_age_h", "nbm_age_h", "gefs_age_h",
            "nwp_min_age_h", "up_nbm", "up_hrrr_rem", "up_gefs", "up_nwp_mean", "running_max_f", "obs_n",
            "temp_now_f", "temp_minus_max", "obs_age_min", "heat_rate_1h", "heat_rate_3h", "dewpoint_f",
            "dew_depression_f", "wind_speed_kt", "wind_gust_kt", "wind_sin", "wind_cos", "sky_cover",
            "obs_minus_hrrr_now", "lst_hour", "hours_to_1800_lst", "hours_to_peak", "doy_sin", "doy_cos",
            "cliff_up_f", "cliff_down_f", "dsm_max_f", "local_hour", "lamp_max_f", "lamp_rem_max_f",
            "lamp_now_f", "lamp_jump_f", "lamp_age_h", "has_lamp", "gfsmos_tmax_f", "gfsmos_jump_f",
            "has_gfsmos", "nbs_tmax_f", "nbs_sd_f", "nbs_jump_f", "nbs_rem_max_f", "has_nbs", "nbe_tmax_f",
            "nbe_sd_f", "nbe_jump_f", "has_nbe", "aigfs_max_f", "aigfs_jump_f", "has_aigfs", "cons_mean_f",
            "cons_median_f", "cons_std_f", "cons_range_f", "cons_n", "cons_jump_f", "cons_rem_max_f",
            "cons_sd_mean_f", "up_cons", "up_cons_rem", "lamp_minus_nbm", "nbs_minus_nbm", "aigfs_minus_cons",
            "obs_minus_lamp_now", "mt_tenths_to_next", "mt_next_gap_f", "mt_tenths_owned", "mt_exact_f_frac",
            "wn3_tmax_mean_f", "wn3_tmax_spread_f", "wn3_tmax_upper_skew_f", "wn3_tmax_lower_skew_f",
            "wn3_dtr_f", "wn3_peak_hour_lst", "wn3_minus_nbm", "wn3_minus_hrrr", "wn3_minus_temp_now",
            "wn3_spread_ratio_nbm", "wn3_rev_mean", "wn3_rev_spread",
        ],
        "bracket": [
            "b_center", "b_is_lower_tail", "b_is_upper_tail", "b_lo_edge", "b_hi_edge", "b_rel_nwp",
            "b_rel_nbm", "b_rel_hrrr", "b_z_nwp", "b_hi_minus_max", "b_dead", "bracket_rank", "n_brackets",
            "b_tenths_to_enter", "b_contains_atom", "b_atom_at_top", "b_exact_lo_edge", "b_exact_hi_edge",
            "b_cons_rel", "b_z_cons", "b_rel_wn3", "b_p_wn3", "b_p_wn3_minus_mkt", "wn3_rev_prob",
        ],
        "bracket_extra": [],
        "agnostic": False,  # the rev registration does not carry the base set agnostic flag; CatBoost keeps station_id
    },
}


# ---- begin verbatim models/common.py (city-agnostic implementation, sha256 44aef01ec2d028d7) ----
import numpy as np
import pandas as pd

P_FLOOR = 1e-6  # probabilities are floored before logs / normalisation (scoring clips at 1e-4 separately)


def logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype="float64"), eps, 1 - eps)
    return np.log(q / (1 - q))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype="float64")))


def event_codes(df: pd.DataFrame) -> np.ndarray:
    """Integer id per event snapshot (event_ticker, as_of_ts), in row order of first appearance."""
    return pd.factorize(df["event_ticker"].astype(str) + "@" + df["as_of_ts"].astype(str), sort=False)[0]


def simplex_normalize(p: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """p_i / sum_{j in event} p_j (rows of an event sum to 1); NaN stays NaN for the whole event.

    A non-finite input (NaN or +inf; -inf is floored like any negative) or a total that overflows makes the
    whole event NaN: it has no normalisation, and +inf used to leak out as an ``inf`` "probability"."""
    p = np.maximum(np.asarray(p, dtype="float64"), P_FLOOR)
    nonfinite = ~np.isfinite(p)
    tot = np.bincount(codes, weights=np.where(nonfinite, 0.0, p), minlength=codes.max() + 1 if len(codes) else 0)
    bad = (np.bincount(codes, weights=nonfinite.astype(float), minlength=len(tot)) > 0) | ~np.isfinite(tot)
    with np.errstate(invalid="ignore"):  # inf / inf in a bad event; overwritten with NaN below
        out = p / tot[codes]
    out[bad[codes]] = np.nan
    return out


def bracket_outcome(label_f: pd.Series, lo: pd.Series, hi: pd.Series) -> pd.Series:
    """1 if the integer label falls in [lo, hi] (open ends allowed), NaN when the label is unknown."""
    lab = label_f.astype("float64")
    lo_ = lo.astype("float64").fillna(-np.inf)
    hi_ = hi.astype("float64").fillna(np.inf)
    return ((lab >= lo_) & (lab <= hi_)).astype("float64").where(lab.notna())


def time_val_split(dates: pd.Series, frac: float = 0.15) -> np.ndarray:
    """Boolean mask of the most recent ``frac`` of distinct training dates (internal early-stopping set)."""
    d = np.sort(pd.unique(dates))
    if len(d) < 10:
        return np.zeros(len(dates), dtype=bool)
    cut = d[int(np.floor(len(d) * (1 - frac)))]
    return (dates >= cut).to_numpy()
# ---- end models/common.py ----


# ---- begin verbatim models/emos_plus.py (city-agnostic implementation, sha256 2ad6858e596fe8e9) ----
import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from sports.models.emos import SIGMA_MAX_F, SIGMA_MIN_F, UPSIDE_CLIP_F, _round_half_up, _row_log_lik, bracket_probs_for_event

MU_COLS = ("nbm", "hrrr", "gefs", "hrrr_c1", "hours", "up_hrrr", "nowcast_err", "hrrr_jump", "gefs_jump",
           "dew_dep", "sky")
SIG_COLS = ("log_nbm_sd", "log_gefs_sd", "hours", "disagree", "nwp_std", "sky")
SET_COLS = ("hours", "up_hrrr", "up_nbm", "temp_minus_max", "heat_rate", "hours_to_peak", "cliff_up")


@dataclass(frozen=True)
class EmosPlusConfig:
    ridge_city: float = 2.0
    ridge_coef: float = 1e-3
    max_iter: int = 300
    min_train_rows: int = 200
    # Challenger v1.1 city-agnostic mode: no per-station intercept (the field is left out of to_dict while
    # it holds its default, so the Milestone-3 frozen configuration hash is unchanged)
    city_intercepts: bool = True

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["city_intercepts"]:
            d.pop("city_intercepts")
        return d


def design(ev: pd.DataFrame) -> pd.DataFrame:
    """Raw inputs from event-level feature-store rows (one row per event snapshot)."""
    nbm = ev["nbm_tmax_f"].astype("float64")
    hrrr = ev["hrrr_day_max_f"].astype("float64")
    nbm_i, hrrr_i = nbm.fillna(hrrr), hrrr.fillna(nbm)
    gefs = ev["gefs_mean_f"].astype("float64").fillna(nbm_i)
    m = ev["running_max_f"].astype("float64")

    def up(x):
        return np.where(m.notna(), np.clip((x - m).fillna(-UPSIDE_CLIP_F), -UPSIDE_CLIP_F, UPSIDE_CLIP_F), 0.0)

    return pd.DataFrame({
        "nbm": nbm_i, "hrrr": hrrr_i, "gefs": gefs, "hrrr_c1": ev["hrrr_c1_max_f"].astype("float64").fillna(hrrr_i),
        "hours": ev["hours_to_1800_lst"].astype("float64"),
        "up_hrrr": up(ev["hrrr_rem_max_f"].astype("float64")), "up_nbm": up(nbm_i),
        "nowcast_err": ev["obs_minus_hrrr_now"].astype("float64").clip(-15, 15),
        "hrrr_jump": ev["hrrr_jump_f"].astype("float64").clip(-15, 15),
        "gefs_jump": ev["gefs_jump_f"].astype("float64").clip(-15, 15),
        "dew_dep": ev["dew_depression_f"].astype("float64").clip(0, 60), "sky": ev["sky_cover"].astype("float64"),
        "log_nbm_sd": np.log(ev["nbm_sd_f"].astype("float64").clip(lower=0.25)),
        "log_gefs_sd": np.log(ev["gefs_spread_f"].astype("float64").clip(lower=0.25)),
        "disagree": (hrrr_i - nbm_i).abs(), "nwp_std": ev["nwp_std_f"].astype("float64"),
        "temp_minus_max": ev["temp_minus_max"].astype("float64").clip(-30, 5),
        "heat_rate": ev["heat_rate_1h"].astype("float64").clip(-15, 15),
        "hours_to_peak": ev["hours_to_peak"].astype("float64"), "cliff_up": ev["cliff_up_f"].astype("float64"),
        "M": m, "city": ev["station_id"].astype(str),
    }, index=ev.index)


@dataclass
class EmosPlusModel:
    cities: list[str]
    center: dict[str, float]
    scale: dict[str, float]
    theta: np.ndarray
    n_train: int
    nll: float
    converged: bool
    message: str = ""
    nit: int = 0

    @staticmethod
    def layout(n_city: int) -> dict[str, slice]:
        i, out = 0, {}
        for name, k in (("a0", 1), ("a", len(MU_COLS)), ("a_city", n_city), ("b0", 1), ("b", len(SIG_COLS)),
                        ("c0", 1), ("c", len(SET_COLS))):
            out[name] = slice(i, i + k)
            i += k
        out["_n"] = slice(0, i)
        return out

    def _z(self, x: pd.DataFrame, cols) -> np.ndarray:
        z = np.column_stack([(x[c].to_numpy(dtype="float64") - self.center[c]) / self.scale[c] for c in cols])
        return np.nan_to_num(z, nan=0.0)

    def _city(self, x: pd.DataFrame) -> np.ndarray:
        idx = {c: i for i, c in enumerate(self.cities)}
        out = np.zeros((len(x), len(self.cities)))
        for r, c in enumerate(x["city"].to_numpy()):
            if c in idx:
                out[r, idx[c]] = 1.0
        return out

    def components(self, theta: np.ndarray, zmu, zsig, zset, city):
        L = self.layout(len(self.cities))
        mu = theta[L["a0"]][0] + zmu @ theta[L["a"]] + city @ theta[L["a_city"]]
        sig = np.clip(np.exp(theta[L["b0"]][0] + zsig @ theta[L["b"]]), SIGMA_MIN_F, SIGMA_MAX_F)
        p = expit(theta[L["c0"]][0] + zset @ theta[L["c"]])
        return mu, sig, p

    def predict_params(self, ev: pd.DataFrame) -> pd.DataFrame:
        x = design(ev)
        ok = (x["nbm"].notna() & x["hrrr"].notna()).to_numpy()
        mu, sig, p = (np.full(len(x), np.nan) for _ in range(3))
        if ok.any():
            xo = x[ok]
            m_, s_, p_ = self.components(self.theta, self._z(xo, MU_COLS), self._z(xo, SIG_COLS),
                                         self._z(xo, SET_COLS), self._city(xo))
            mu[ok], sig[ok] = m_, s_
            p[ok] = np.where(xo["M"].notna(), p_, 0.0)
        return pd.DataFrame({"mu_f": mu, "sigma_f": sig, "p_already_set": p}, index=ev.index)


def fit_emos_plus(train_ev: pd.DataFrame, labels: np.ndarray, cfg: EmosPlusConfig = EmosPlusConfig()) -> EmosPlusModel:
    x = design(train_ev)
    ok = (x["nbm"].notna() & x["hrrr"].notna()).to_numpy() & ~np.isnan(labels)
    x, y = x[ok], labels[ok].astype("float64")
    if len(x) < cfg.min_train_rows:
        raise ValueError(f"only {len(x)} training rows (< {cfg.min_train_rows})")
    cols = sorted(set(MU_COLS) | set(SIG_COLS) | set(SET_COLS))
    center = {c: float(np.nanmean(x[c])) if x[c].notna().any() else 0.0 for c in cols}
    scale = {c: (float(np.nanstd(x[c])) or 1.0) if x[c].notna().any() else 1.0 for c in cols}
    cities = sorted(x["city"].unique()) if cfg.city_intercepts else []
    model = EmosPlusModel(cities, center, scale, np.zeros(0), len(x), math.nan, False)
    L = model.layout(len(model.cities))
    zmu, zsig, zset, city = model._z(x, MU_COLS), model._z(x, SIG_COLS), model._z(x, SET_COLS), model._city(x)
    M = x["M"].to_numpy()
    rM = np.where(np.isnan(M), np.nan, _round_half_up(np.nan_to_num(M)))
    already = (~np.isnan(M)) & (np.maximum(y, np.nan_to_num(rM, nan=-1e9)) == rM)
    th0 = np.zeros(L["_n"].stop)
    th0[L["a0"]] = y.mean()
    th0[L["a"].start:L["a"].start + 3] = y.std() / 3.0  # nbm, hrrr, gefs
    th0[L["b0"]] = math.log(3.0)
    frac = float(np.clip(already[~np.isnan(M)].mean() if (~np.isnan(M)).any() else 0.2, 0.02, 0.98))
    th0[L["c0"]] = math.log(frac / (1 - frac))
    n = len(x)

    def obj(th):
        mu, sig, p = model.components(th, zmu, zsig, zset, city)
        nll = -_row_log_lik(mu, sig, p, y, M).sum()
        pen = cfg.ridge_city * float(np.sum(th[L["a_city"]] ** 2))
        pen += cfg.ridge_coef * float(np.sum(np.concatenate([th[L["a"]], th[L["b"]], th[L["c"]]]) ** 2))
        return (nll + pen) / n

    res = minimize(obj, th0, method="L-BFGS-B", options={"maxiter": cfg.max_iter})
    model.theta, model.nll, model.converged = res.x, float(res.fun), bool(res.success)
    model.message, model.nit = str(res.message), int(res.nit)
    return model


def predict_markets(model: EmosPlusModel, ev: pd.DataFrame, mk: pd.DataFrame) -> pd.Series:
    """Per-market P(YES) for the market rows ``mk`` (bracket_lo/hi) of the event snapshots in ``ev``."""
    pp = model.predict_params(ev)
    params = pd.concat([ev[["event_ticker", "as_of_ts", "running_max_f"]], pp], axis=1)
    out = pd.Series(np.nan, index=mk.index, dtype="float64")
    groups = mk.groupby(["event_ticker", "as_of_ts"], sort=False).groups
    for r in params.itertuples(index=False):
        if not np.isfinite(r.mu_f):
            continue
        idx = groups.get((r.event_ticker, r.as_of_ts))
        if idx is None:
            continue
        rows = mk.loc[idx]
        lo = [None if pd.isna(v) else int(v) for v in rows["bracket_lo"]]
        hi = [None if pd.isna(v) else int(v) for v in rows["bracket_hi"]]
        try:
            p = bracket_probs_for_event(r.mu_f, r.sigma_f, r.p_already_set, r.running_max_f, lo, hi)
        except ValueError:
            continue  # non-contiguous grid: not predicted (counted in coverage)
        out.loc[idx] = np.clip(p, 0.0, 1.0)
    return out
# ---- end models/emos_plus.py ----


# ---- begin verbatim models/gbm.py (city-agnostic implementation, sha256 6a4486bdcbba80db) ----
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd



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
# ---- end models/gbm.py ----


# ---- begin models/mlx_net.py (BR_COLS/br_cols renamed MLX_BR_COLS/mlx_br_cols to avoid the hurdle_bqn name clash) (city-agnostic implementation, sha256 41d23a66fd5bcb5a) ----
import math
import warnings
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd



EV_COLS = EVENT_FEATURES + MARKET_EVENT_FEATURES
MLX_BR_COLS = ["b_rel_nwp", "b_rel_mkt", "b_z_mkt", "b_z_nwp", "b_hi_minus_max", "b_dead", "b_is_lower_tail",
           "b_is_upper_tail", "yes_bid", "yes_ask", "spread", "one_sided", "mom_1h", "mom_3h", "quote_age_min"]
EDGE_INF = 1e3


def mlx_br_cols(feature_set: str) -> list[str]:
    """Bracket inputs: the fixed Milestone-2/3 columns plus a feature set's ``bracket_extra`` (Challenger v1.1)."""
    return MLX_BR_COLS + list(FEATURE_SETS[feature_set].get("bracket_extra", []))


@dataclass(frozen=True)
class MlxConfig:
    hidden: int = 64
    bracket_hidden: int = 32
    max_epochs: int = 30
    batch_events: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-2
    dropout: float = 0.2
    val_frac: float = 0.15
    fallback_epochs: int = 2
    rps_weight: float = 1.0
    dist_weight: float = 0.3
    seed: int = 20261219
    feature_set: str = "m2"  # "m3": Milestone-3 guidance / consensus / cliff event features

    def to_dict(self) -> dict:
        return asdict(self)


def ev_cols(feature_set: str) -> list[str]:
    return FEATURE_SETS[feature_set]["event"] + MARKET_EVENT_FEATURES


def _event_tensors(df: pd.DataFrame, k_max: int, feature_set: str = "m2"):
    """Pack market rows into [E, K] arrays (rows of an event ordered by bracket rank)."""
    df = df.sort_values(["event_ticker", "as_of_ts", "bracket_rank"], kind="mergesort")
    key = df["event_ticker"].astype(str) + "@" + df["as_of_ts"].astype(str)
    codes, uniq = pd.factorize(key, sort=False)
    E = len(uniq)
    pos = df.groupby(codes).cumcount().to_numpy()
    if E and pos.max() >= k_max:
        raise ValueError(f"event with more than {k_max} brackets")
    first = ~pd.Series(codes).duplicated().to_numpy()
    ev = df.loc[first, ev_cols(feature_set)].to_numpy(dtype="float64")

    def grid(values, fill):
        a = np.full((E, k_max), fill, dtype="float64")
        a[codes, pos] = values
        return a

    mask = grid(np.ones(len(df)), 0.0)
    lo = df["bracket_lo"].astype("float64").fillna(-EDGE_INF + 0.5).to_numpy() - 0.5
    hi = df["bracket_hi"].astype("float64").fillna(EDGE_INF - 0.5).to_numpy() + 0.5
    M = df.loc[first, "running_max_f"].to_numpy(dtype="float64")
    rM = np.floor(M + 0.5)
    atom = ((lo <= rM[codes]) & (rM[codes] < hi)).astype("float64")
    out = {
        "ev": ev, "br": np.stack([grid(df[c].to_numpy(dtype="float64"), 0.0) for c in mlx_br_cols(feature_set)], axis=-1),
        "lo": grid(lo, 0.0), "hi": grid(hi, 0.0), "mask": mask, "M": M, "atom": grid(atom, 0.0),
        "logp_mkt": grid(np.log(np.clip(df["p_market"].to_numpy(dtype="float64"), P_FLOOR, 1.0)), 0.0),
        "nwp_mean": df.loc[first, "nwp_mean_f"].to_numpy(dtype="float64"),
        "y": grid(df["y"].to_numpy(dtype="float64") if "y" in df else np.zeros(len(df)), 0.0),
    }
    return out, df.index.to_numpy(), codes, pos


class MlxDistNet:
    name = "mlx_dist_net"

    def __init__(self, cfg: MlxConfig = MlxConfig()):
        self.cfg = cfg

    # ------------------------------------------------------------------
    def _standardize(self, t: dict, fit: bool) -> dict:
        with warnings.catch_warnings():  # all-NaN columns in early folds are expected (mean 0, scale 1)
            warnings.simplefilter("ignore", RuntimeWarning)
            return self._standardize_impl(t, fit)

    def _standardize_impl(self, t: dict, fit: bool) -> dict:
        ev, br = t["ev"], t["br"]
        if fit:
            self.ev_mu = np.nanmean(ev, axis=0)
            self.ev_sd = np.nanstd(ev, axis=0)
            self.ev_mu = np.nan_to_num(self.ev_mu)
            self.ev_sd = np.where(np.isfinite(self.ev_sd) & (self.ev_sd > 1e-9), self.ev_sd, 1.0)
            m = t["mask"][..., None] > 0
            brf = np.where(m, br, np.nan).reshape(-1, br.shape[-1])
            self.br_mu = np.nan_to_num(np.nanmean(brf, axis=0))
            sd = np.nanstd(brf, axis=0)
            self.br_sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)
            nm = np.nanmean(t["nwp_mean"]) if np.isfinite(t["nwp_mean"]).any() else 60.0
            self.nwp_fill = float(nm)
        evz = np.clip(np.nan_to_num((ev - self.ev_mu) / self.ev_sd, nan=0.0), -8, 8)
        brz = np.clip(np.nan_to_num((br - self.br_mu) / self.br_sd, nan=0.0), -8, 8)
        nwp = np.where(np.isfinite(t["nwp_mean"]), t["nwp_mean"], self.nwp_fill)
        has_m = np.isfinite(t["M"]).astype("float64")
        return {**t, "evz": evz, "brz": brz, "nwp": nwp, "has_m": has_m, "Mf": np.nan_to_num(t["M"], nan=-EDGE_INF)}

    def _build(self, n_ev: int, n_br: int):
        import mlx.core as mx
        import mlx.nn as nn

        cfg = self.cfg

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.trunk = nn.Sequential(nn.Linear(n_ev, cfg.hidden), nn.SiLU(), nn.Dropout(cfg.dropout),
                                           nn.Linear(cfg.hidden, cfg.hidden), nn.SiLU(), nn.Dropout(cfg.dropout))
                self.dist = nn.Linear(cfg.hidden, 3)
                out = nn.Linear(cfg.bracket_hidden, 1)
                out.weight = mx.zeros_like(out.weight)
                out.bias = mx.zeros_like(out.bias)
                self.br = nn.Sequential(nn.Linear(cfg.hidden + n_br + 2, cfg.bracket_hidden), nn.SiLU(),
                                        nn.Dropout(cfg.dropout), out)
                self.ab = mx.array([1.0, 0.2])

            def __call__(self, b):
                h = self.trunk(b["evz"])
                d = self.dist(h)
                mu = b["nwp"] + 3.0 * d[:, 0]
                sig = nn.softplus(d[:, 1] + 1.0) + 0.5
                pset = mx.sigmoid(d[:, 2] - 1.0) * b["has_m"]
                # HARD conditioning on M_t; mu is kept >= M_t - 3 sigma for float32 stability
                M = b["Mf"]
                mu_e = mx.where(b["has_m"] > 0, mx.maximum(mu, M - 3.0 * sig), mu)

                def cdf(x):
                    return 0.5 * (1.0 + mx.erf((x - mu_e[:, None]) / (sig[:, None] * math.sqrt(2.0))))

                lo = mx.where(b["has_m"][:, None] > 0, mx.maximum(b["lo"], M[:, None]), b["lo"])
                cont = mx.maximum(cdf(b["hi"]) - cdf(lo), 0.0) * b["mask"]
                surv = mx.maximum(1.0 - 0.5 * (1.0 + mx.erf((M - mu_e) / (sig * math.sqrt(2.0)))), 1e-6)
                cont = mx.where(b["has_m"][:, None] > 0, cont / surv[:, None], cont)
                cont = cont / mx.maximum(mx.sum(cont, axis=1, keepdims=True), 1e-9)
                p_dist = pset[:, None] * b["atom"] + (1.0 - pset[:, None]) * cont
                logp_dist = mx.log(mx.maximum(p_dist, 1e-6))
                K = b["brz"].shape[1]
                hb = mx.broadcast_to(h[:, None, :], (h.shape[0], K, h.shape[1]))
                xb = mx.concatenate([hb, b["brz"], b["logp_mkt"][..., None], logp_dist[..., None]], axis=-1)
                c = self.br(xb)[..., 0]
                z = self.ab[0] * b["logp_mkt"] + self.ab[1] * logp_dist + c
                z = mx.where(b["mask"] > 0, z, -1e9)
                return z, logp_dist

        return Net()

    @staticmethod
    def _loss(net, b, cfg: MlxConfig):
        import mlx.core as mx

        z, logp_dist = net(b)
        logp = z - mx.logsumexp(z, axis=1, keepdims=True)
        ce = -mx.sum(b["y"] * logp, axis=1)
        p = mx.exp(logp) * b["mask"]
        rps = mx.sum((mx.cumsum(p, axis=1) - mx.cumsum(b["y"], axis=1)) ** 2 * b["mask"], axis=1)
        dist_ce = -mx.sum(b["y"] * logp_dist * b["mask"], axis=1)
        return mx.mean(ce + cfg.rps_weight * rps + cfg.dist_weight * dist_ce)

    def _to_mx(self, t: dict, idx: np.ndarray) -> dict:
        import mlx.core as mx

        keys = ("evz", "brz", "lo", "hi", "mask", "atom", "logp_mkt", "y", "nwp", "has_m", "Mf")
        return {k: mx.array(t[k][idx].astype(np.float32)) for k in keys}

    # ------------------------------------------------------------------
    def _train(self, t: dict, epochs: int, val: dict | None = None) -> list[float]:
        """Fresh net (fixed seed) trained ``epochs`` epochs on ``t``; returns per-epoch validation losses."""
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim

        mx.random.seed(self.cfg.seed)
        self.net = self._build(t["evz"].shape[1], t["brz"].shape[-1])
        mx.eval(self.net.parameters())
        opt = optim.AdamW(learning_rate=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        cfg = self.cfg
        loss_and_grad = nn.value_and_grad(self.net, lambda net, b: self._loss(net, b, cfg))
        rng = np.random.default_rng(self.cfg.seed)
        n = len(t["evz"])
        vb = self._to_mx(val, np.arange(len(val["evz"]))) if val is not None else None
        losses = []
        for _ in range(epochs):
            self.net.train()
            order = rng.permutation(n)
            for s in range(0, n, self.cfg.batch_events):
                b = self._to_mx(t, order[s:s + self.cfg.batch_events])
                loss, grads = loss_and_grad(self.net, b)
                opt.update(self.net, grads)
                mx.eval(self.net.parameters(), opt.state)
            if vb is not None:
                self.net.eval()
                losses.append(float(self._loss(self.net, vb, cfg).item()))
        self.net.eval()
        return losses

    def fit(self, tr: pd.DataFrame) -> "MlxDistNet":
        import mlx.core as mx

        
        mx.set_default_device(mx.gpu)
        tr = tr[tr["p_market"].notna() & tr["y"].notna()]
        ok = tr.groupby(["event_ticker", "as_of_ts"])["y"].transform("sum") == 1  # exactly one winning bracket
        tr = tr[ok]
        k_max = int(tr.groupby(["event_ticker", "as_of_ts"]).size().max())
        val = time_val_split(tr["climate_date"], self.cfg.val_frac)
        self.epochs = self.cfg.fallback_epochs
        if val.any() and (~val).any():
            ta, _, _, _ = _event_tensors(tr[~val], k_max, self.cfg.feature_set)
            tv, _, _, _ = _event_tensors(tr[val], k_max, self.cfg.feature_set)
            ta = self._standardize(ta, fit=True)
            tv = self._standardize(tv, fit=False)
            losses = self._train(ta, self.cfg.max_epochs, tv)
            self.epochs = int(np.argmin(losses)) + 1
            self.val_curve = losses
        t, _, _, _ = _event_tensors(tr, k_max, self.cfg.feature_set)
        t = self._standardize(t, fit=True)
        self.n_train_events = int(len(t["evz"]))
        self._train(t, self.epochs)
        self.n_rounds = self.epochs
        return self

    def predict(self, te: pd.DataFrame) -> np.ndarray:
        import mlx.core as mx

        mx.set_default_device(mx.gpu)
        out = np.full(len(te), np.nan)
        ok = te["p_market"].notna().to_numpy()
        sub = te[ok]
        if sub.empty:
            return out
        # the network is K-agnostic (per-bracket head + softmax), so the test grid may differ in size
        t, idx, codes, pos = _event_tensors(sub, int(sub.groupby(["event_ticker", "as_of_ts"]).size().max()),
                                            self.cfg.feature_set)
        t = self._standardize(t, fit=False)
        z, _ = self.net(self._to_mx(t, np.arange(len(t["evz"]))))
        p = np.array(mx.softmax(z, axis=1))
        vals = p[codes, pos].astype("float64")
        res = pd.Series(vals, index=idx).reindex(sub.index).to_numpy()
        out[ok] = res
        return out
# ---- end models/mlx_net.py ----


# ---- begin verbatim models/hurdle_bqn.py (city-agnostic implementation, sha256 34bdf8b860091aa3) ----
import math
import warnings
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from sports.contracts import cli_rounding as cr


BR_COLS = ["b_rel_nwp", "b_rel_mkt", "b_z_mkt", "b_z_nwp", "b_hi_minus_max", "b_dead", "b_is_lower_tail",
           "b_is_upper_tail", "yes_bid", "yes_ask", "spread", "one_sided", "mom_1h", "mom_3h", "quote_age_min",
           "b_tenths_to_enter", "b_contains_atom", "b_atom_at_top", "b_cons_rel", "b_z_cons"]
EDGE_INF = 1e3


def br_cols(feature_set: str) -> list[str]:
    """Bracket inputs: the fixed Milestone-2/3 columns plus a feature set's ``bracket_extra`` (Challenger v1.1)."""
    return BR_COLS + list(FEATURE_SETS[feature_set].get("bracket_extra", []))


@dataclass(frozen=True)
class HurdleConfig:
    hidden: int = 64
    bracket_hidden: int = 32
    degree: int = 8
    n_tau: int = 33
    smooth_f: float = 0.25
    eps_below: float = 0.002
    max_epochs: int = 30
    batch_events: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-2
    dropout: float = 0.2
    val_frac: float = 0.15
    fallback_epochs: int = 2
    rps_weight: float = 1.0
    dist_weight: float = 0.3
    seed: int = 20261219
    feature_set: str = "m3"

    def to_dict(self) -> dict:
        return asdict(self)


def _bernstein(degree: int, taus: np.ndarray) -> np.ndarray:
    from math import comb

    j = np.arange(degree + 1)
    t = taus[:, None]
    return np.array([[comb(degree, k) for k in j]], dtype="float64") * t ** j * (1 - t) ** (degree - j)


def event_tensors(df: pd.DataFrame, k_max: int, feature_set: str = "m3"):
    df = df.sort_values(["event_ticker", "as_of_ts", "bracket_rank"], kind="mergesort")
    key = df["event_ticker"].astype(str) + "@" + df["as_of_ts"].astype(str)
    codes, uniq = pd.factorize(key, sort=False)
    E = len(uniq)
    pos = df.groupby(codes).cumcount().to_numpy()
    if E and pos.max() >= k_max:
        raise ValueError(f"event with more than {k_max} brackets")
    first = ~pd.Series(codes).duplicated().to_numpy()
    ev_cols = FEATURE_SETS[feature_set]["event"] + MARKET_EVENT_FEATURES
    ev = df.loc[first, ev_cols].to_numpy(dtype="float64")

    def grid(values, fill):
        a = np.full((E, k_max), fill, dtype="float64")
        a[codes, pos] = values
        return a

    lo = df["bracket_lo"].astype("float64")
    hi = df["bracket_hi"].astype("float64")
    e_lo = np.where(lo.isna(), -EDGE_INF, cr.exact_lower_edge_f(lo.fillna(0).astype("int64").to_numpy()))
    e_hi = np.where(hi.isna(), EDGE_INF, cr.exact_lower_edge_f(hi.fillna(0).astype("int64").to_numpy() + 1))
    tc = df.loc[first, "running_max_tenth_c"]
    has_m = tc.notna().to_numpy()
    ti = tc.fillna(0).astype("int64").to_numpy()
    M = np.where(has_m, (9.0 * ti + 1600.0) / 50.0, np.nan)
    rM = cr.reported_f(ti).astype("float64")
    lo_i, hi_i = lo.fillna(-np.inf).to_numpy(), hi.fillna(np.inf).to_numpy()
    atom = ((lo_i <= rM[codes]) & (rM[codes] <= hi_i) & has_m[codes]).astype("float64")
    below = ((hi_i < rM[codes]) & has_m[codes]).astype("float64")
    cons = df.loc[first, "cons_mean_f"].to_numpy(dtype="float64")
    out = {
        "ev": ev, "br": np.stack([grid(df[c].to_numpy(dtype="float64"), 0.0) for c in br_cols(feature_set)], axis=-1),
        "elo": grid(e_lo, 0.0), "ehi": grid(e_hi, 0.0), "mask": grid(np.ones(len(df)), 0.0),
        "atom": grid(atom, 0.0), "below": grid(below, 0.0), "M": M, "cons": cons,
        "logp_mkt": grid(np.log(np.clip(df["p_market"].to_numpy(dtype="float64"), P_FLOOR, 1.0)), 0.0),
        "y": grid(df["y"].to_numpy(dtype="float64") if "y" in df else np.zeros(len(df)), 0.0),
    }
    return out, df.index.to_numpy(), codes, pos


class HurdleBqn:
    name = "hurdle_bqn"

    def __init__(self, cfg: HurdleConfig = HurdleConfig()):
        self.cfg = cfg
        taus = (np.arange(cfg.n_tau) + 0.5) / cfg.n_tau
        self.basis = _bernstein(cfg.degree, taus).astype(np.float32)  # [n_tau, d+1]

    # ------------------------------------------------------------------
    def _standardize(self, t: dict, fit: bool) -> dict:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ev, br = t["ev"], t["br"]
            if fit:
                self.ev_mu = np.nan_to_num(np.nanmean(ev, axis=0))
                sd = np.nanstd(ev, axis=0)
                self.ev_sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)
                m = t["mask"][..., None] > 0
                brf = np.where(m, br, np.nan).reshape(-1, br.shape[-1])
                self.br_mu = np.nan_to_num(np.nanmean(brf, axis=0))
                sd = np.nanstd(brf, axis=0)
                self.br_sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)
                c = t["cons"]
                self.cons_fill = float(np.nanmean(c)) if np.isfinite(c).any() else 60.0
        evz = np.clip(np.nan_to_num((ev - self.ev_mu) / self.ev_sd, nan=0.0), -8, 8)
        brz = np.clip(np.nan_to_num((br - self.br_mu) / self.br_sd, nan=0.0), -8, 8)
        cons = np.where(np.isfinite(t["cons"]), t["cons"], self.cons_fill)
        has_m = np.isfinite(t["M"]).astype("float64")
        # no running max (rare): the tail starts 25 F below the consensus and the hurdle is off
        M = np.where(has_m > 0, t["M"], cons - 25.0)
        return {**t, "evz": evz, "brz": brz, "has_m": has_m, "Mf": M}

    def _build(self, n_ev: int, n_br: int):
        import mlx.core as mx
        import mlx.nn as nn

        cfg = self.cfg
        basis = mx.array(self.basis)
        D = cfg.degree + 1

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.trunk = nn.Sequential(nn.Linear(n_ev, cfg.hidden), nn.SiLU(), nn.Dropout(cfg.dropout),
                                           nn.Linear(cfg.hidden, cfg.hidden), nn.SiLU(), nn.Dropout(cfg.dropout))
                self.hurdle = nn.Linear(cfg.hidden, 1)
                self.theta = nn.Linear(cfg.hidden, D)
                out = nn.Linear(cfg.bracket_hidden, 1)
                out.weight = mx.zeros_like(out.weight)
                out.bias = mx.zeros_like(out.bias)
                self.br = nn.Sequential(nn.Linear(cfg.hidden + n_br + 2, cfg.bracket_hidden), nn.SiLU(),
                                        nn.Dropout(cfg.dropout), out)
                self.ab = mx.array([1.0, 0.2])

            def dist(self, b, h):
                pi = mx.sigmoid(self.hurdle(h)[:, 0] - 1.0) * b["has_m"]
                inc = nn.softplus(self.theta(h) + 0.5)  # [E, D] >= 0
                theta = mx.cumsum(inc, axis=1)  # monotone, theta_0 >= 0
                q = theta @ basis.T  # [E, n_tau] quantiles of the excess (F)

                def cdf(x):  # x: [E, K] excess thresholds; smoothed empirical CDF over quantile levels
                    k = mx.sigmoid((x[..., None] - q[:, None, :]) / cfg.smooth_f)
                    return mx.mean(k, axis=-1)

                zero = cdf(mx.zeros_like(b["elo"]))
                M = b["Mf"][:, None]
                lo_x = mx.maximum(b["elo"] - M, 0.0)
                hi_x = mx.maximum(b["ehi"] - M, 0.0)
                denom = mx.maximum(1.0 - zero, 1e-6)
                F_hi = (cdf(hi_x) - zero) / denom
                F_lo = (cdf(lo_x) - zero) / denom
                cont = mx.maximum(F_hi - F_lo, 0.0) * b["mask"]
                cont = cont / mx.maximum(mx.sum(cont, axis=1, keepdims=True), 1e-9)
                p = pi[:, None] * b["atom"] + (1.0 - pi[:, None]) * cont
                nb = mx.sum(b["below"], axis=1, keepdims=True)
                spike = mx.where(nb > 0, b["below"] / mx.maximum(nb, 1.0), 0.0)
                eps = cfg.eps_below * (nb > 0)
                p = (1.0 - eps) * p + eps * spike
                return p, pi, q

            def __call__(self, b):
                h = self.trunk(b["evz"])
                p_dist, pi, q = self.dist(b, h)
                logp_dist = mx.log(mx.maximum(p_dist, 1e-6))
                K = b["brz"].shape[1]
                hb = mx.broadcast_to(h[:, None, :], (h.shape[0], K, h.shape[1]))
                xb = mx.concatenate([hb, b["brz"], b["logp_mkt"][..., None], logp_dist[..., None]], axis=-1)
                c = self.br(xb)[..., 0]
                z = self.ab[0] * b["logp_mkt"] + self.ab[1] * logp_dist + c
                z = mx.where(b["mask"] > 0, z, -1e9)
                return z, logp_dist, pi, q

        return Net()

    @staticmethod
    def _loss(net, b, cfg: HurdleConfig):
        import mlx.core as mx

        z, logp_dist, _, _ = net(b)
        logp = z - mx.logsumexp(z, axis=1, keepdims=True)
        ce = -mx.sum(b["y"] * logp, axis=1)
        p = mx.exp(logp) * b["mask"]
        rps = mx.sum((mx.cumsum(p, axis=1) - mx.cumsum(b["y"], axis=1)) ** 2 * b["mask"], axis=1)
        dist_ce = -mx.sum(b["y"] * logp_dist * b["mask"], axis=1)
        return mx.mean(ce + cfg.rps_weight * rps + cfg.dist_weight * dist_ce)

    def _to_mx(self, t: dict, idx: np.ndarray) -> dict:
        import mlx.core as mx

        keys = ("evz", "brz", "elo", "ehi", "mask", "atom", "below", "logp_mkt", "y", "has_m", "Mf")
        return {k: mx.array(t[k][idx].astype(np.float32)) for k in keys}

    def _train(self, t: dict, epochs: int, val: dict | None = None) -> list[float]:
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim

        mx.random.seed(self.cfg.seed)
        self.net = self._build(t["evz"].shape[1], t["brz"].shape[-1])
        mx.eval(self.net.parameters())
        opt = optim.AdamW(learning_rate=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        cfg = self.cfg
        loss_and_grad = nn.value_and_grad(self.net, lambda net, b: self._loss(net, b, cfg))
        rng = np.random.default_rng(self.cfg.seed)
        n = len(t["evz"])
        vb = self._to_mx(val, np.arange(len(val["evz"]))) if val is not None else None
        losses = []
        for _ in range(epochs):
            self.net.train()
            order = rng.permutation(n)
            for s in range(0, n, self.cfg.batch_events):
                b = self._to_mx(t, order[s:s + self.cfg.batch_events])
                _, grads = loss_and_grad(self.net, b)
                opt.update(self.net, grads)
                mx.eval(self.net.parameters(), opt.state)
            if vb is not None:
                self.net.eval()
                losses.append(float(self._loss(self.net, vb, cfg).item()))
        self.net.eval()
        return losses

    def fit(self, tr: pd.DataFrame) -> "HurdleBqn":
        import mlx.core as mx

        mx.set_default_device(mx.gpu)
        tr = tr[tr["p_market"].notna() & tr["y"].notna()]
        ok = tr.groupby(["event_ticker", "as_of_ts"])["y"].transform("sum") == 1
        tr = tr[ok]
        k_max = int(tr.groupby(["event_ticker", "as_of_ts"]).size().max())
        val = time_val_split(tr["climate_date"], self.cfg.val_frac)
        self.epochs = self.cfg.fallback_epochs
        if val.any() and (~val).any():
            ta, _, _, _ = event_tensors(tr[~val], k_max, self.cfg.feature_set)
            tv, _, _, _ = event_tensors(tr[val], k_max, self.cfg.feature_set)
            ta = self._standardize(ta, fit=True)
            tv = self._standardize(tv, fit=False)
            losses = self._train(ta, self.cfg.max_epochs, tv)
            self.epochs = int(np.argmin(losses)) + 1
            self.val_curve = losses
        t, _, _, _ = event_tensors(tr, k_max, self.cfg.feature_set)
        t = self._standardize(t, fit=True)
        self.n_train_events = int(len(t["evz"]))
        self._train(t, self.epochs)
        self.n_rounds = self.epochs
        return self

    def predict(self, te: pd.DataFrame, return_parts: bool = False):
        import mlx.core as mx

        mx.set_default_device(mx.gpu)
        out = np.full(len(te), np.nan)
        ok = te["p_market"].notna().to_numpy()
        sub = te[ok]
        if sub.empty:
            return (out, None) if return_parts else out
        t, idx, codes, pos = event_tensors(sub, int(sub.groupby(["event_ticker", "as_of_ts"]).size().max()),
                                           self.cfg.feature_set)
        t = self._standardize(t, fit=False)
        z, logp_dist, pi, q = self.net(self._to_mx(t, np.arange(len(t["evz"]))))
        p = np.array(mx.softmax(z, axis=1))
        vals = p[codes, pos].astype("float64")
        out[ok] = pd.Series(vals, index=idx).reindex(sub.index).to_numpy()
        if not return_parts:
            return out
        pd_ = np.exp(np.array(logp_dist))[codes, pos].astype("float64")
        parts = pd.DataFrame({"p_dist": pd.Series(pd_, index=idx).reindex(sub.index).to_numpy(),
                              "pi": pd.Series(np.array(pi)[codes], index=idx).reindex(sub.index).to_numpy()},
                             index=sub.index)
        return out, parts


# --------------------------------------------------------------------------
# online adaptive conformal calibration (ACI) of a bracket forecaster
# --------------------------------------------------------------------------
def aps_coverage_prob(p: np.ndarray, y_idx: int, alpha: float) -> float:
    """P(winning bracket in the randomised APS set of level 1 - alpha) (Romano et al. 2020).

    Brackets are added in decreasing probability; the boundary bracket is included with the probability
    that makes the set's expected mass exactly 1 - alpha. With ``c`` the mass ranked strictly above the
    winner: covered surely if ``c + p_y <= 1 - alpha``, never if ``c >= 1 - alpha``, otherwise with
    probability ``(1 - alpha - c) / p_y``. For calibrated forecasts the expected coverage is exactly
    ``1 - alpha``; a non-randomised set would over-cover and bias the temperature toward sharpening.
    """
    order = np.argsort(-p, kind="mergesort")
    rank = int(np.flatnonzero(order == y_idx)[0])
    c = float(p[order[:rank]].sum())
    py = float(p[y_idx])
    target = 1.0 - alpha
    if c + py <= target:
        return 1.0
    if c >= target or py <= 0:
        return 0.0
    return (target - c) / py


def temper(p: np.ndarray, codes: np.ndarray, tau: float | np.ndarray) -> np.ndarray:
    """softmax_i(log p_i / tau) within each event (rows of an event share ``codes``)."""
    z = np.log(np.clip(p, P_FLOOR, 1.0)) / tau
    zmax = np.full(codes.max() + 1, -np.inf)
    np.maximum.at(zmax, codes, z)
    e = np.exp(z - zmax[codes])
    s = np.bincount(codes, weights=e)
    return e / s[codes]


@dataclass(frozen=True)
class AciConfig:
    alpha: float = 0.2  # target miscoverage of the APS bracket set (80% sets)
    gamma: float = 0.05  # ACI step size on log temperature (Gibbs & Candes 2021, adapted)
    log_tau_bounds: tuple[float, float] = (-1.0, 1.0)

    def to_dict(self) -> dict:
        return asdict(self)


class AciTemperature:
    """Online temperature for a bracket forecaster, updated day by day on out-of-fold outcomes.

    ``log_tau <- clip(log_tau + gamma * (err_d - alpha))`` with ``err_d`` the expected miscoverage of the
    randomised 80% APS set of the *calibrated* forecasts on labelled day ``d`` (``aps_coverage_prob``;
    zero-mean for calibrated forecasts): under-coverage (overconfidence)
    raises the temperature (flatter forecasts), over-coverage lowers it. Days are consumed strictly in
    date order and only once their labels are known (the walk-forward passes labels known at the block
    start).
    """

    def __init__(self, cfg: AciConfig = AciConfig()):
        self.cfg = cfg
        self.log_tau = 0.0
        self.history: list[tuple[str, float, float]] = []

    @property
    def tau(self) -> float:
        return float(math.exp(self.log_tau))

    def update_day(self, day: str, p_cal: np.ndarray, codes: np.ndarray, y: np.ndarray) -> None:
        errs = []
        for c in np.unique(codes):
            m = codes == c
            yi = np.flatnonzero(y[m] == 1)
            if len(yi) != 1:
                continue
            errs.append(1.0 - aps_coverage_prob(p_cal[m], int(yi[0]), self.cfg.alpha))
        if not errs:
            return
        err = float(np.mean(errs))
        lo, hi = self.cfg.log_tau_bounds
        self.log_tau = float(min(max(self.log_tau + self.cfg.gamma * (err - self.cfg.alpha), lo), hi))
        self.history.append((day, err, self.tau))
# ---- end models/hurdle_bqn.py ----


# ---- begin verbatim models/stack.py (city-agnostic implementation, sha256 1be2d446720f8891) ----
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize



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
# ---- end models/stack.py ----



# ---------------------------------------------------------------------------------------------------
# Artifact loading and inference (mirrors research/infer_frozen_d0_rev.py)
# ---------------------------------------------------------------------------------------------------

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def feature_set_sha256(fs_name: str) -> str:
    fs = FEATURE_SETS[fs_name]
    payload = json.dumps({"event": list(fs["event"]), "bracket": list(fs["bracket"]),
                          "bracket_extra": list(fs.get("bracket_extra", [])),
                          "agnostic": bool(fs.get("agnostic", False))}, sort_keys=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _cfg(cls, d: dict):
    names = {f.name for f in fields(cls)}
    kw = {k: (tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v)
          for k, v in d.items() if k in names}
    return cls(**kw)


def _load_mlx_weights(net, path: Path) -> None:
    import mlx.core as mx

    w = mx.load(str(path))
    net.load_weights(list(w.items()))
    net.eval()
    mx.eval(net.parameters())


def load_frozen_d0_rev(artifact_dir: Path | str) -> dict:
    ad = Path(artifact_dir)
    man = json.loads((ad / "manifest.json").read_text())
    fs = man["feature_set"]
    if fs != FEATURE_SET:
        raise RuntimeError(f"unexpected feature set {fs}")
    if feature_set_sha256(fs) != man["feature_sha256"]:
        raise RuntimeError("feature set hash mismatch vs manifest")
    if list(man["feature_names"]["event"]) != FEATURE_SETS[fs]["event"] or \
            list(man["feature_names"]["bracket"]) != FEATURE_SETS[fs]["bracket"]:
        raise RuntimeError("feature names differ from manifest")
    for mod, want in man["model_code_sha256"].items():
        rel = "/".join(Path(mod).parts[-2:])
        if PORTED_MODEL_CODE_SHA256.get(rel) != want:
            raise RuntimeError(f"ported model code does not match the artifact build: {rel}")

    import lightgbm as lgb
    from catboost import CatBoostClassifier
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    b = {"manifest": man, "dir": ad}

    e = json.loads((ad / "emos_plus.json").read_text())
    b["emos_plus"] = EmosPlusModel(
        cities=list(e["cities"]), center=dict(e["center"]), scale=dict(e["scale"]),
        theta=np.asarray(e["theta"], dtype="float64"), n_train=int(e["n_train"]), nll=float(e["nll"]),
        converged=bool(e["converged"]), message=e.get("message", ""), nit=int(e.get("nit", 0)))
    b["emos_cfg"] = _cfg(EmosPlusConfig, man["configs"]["emos_plus"])

    lg = LgbmResidual(_cfg(GbmConfig, man["configs"]["gbm"]))
    lg.booster = lgb.Booster(model_file=str(ad / "lgbm_residual.txt"))
    lg.n_rounds = int(man["heads"]["lgbm_residual"]["n_rounds"])
    b["lgbm_residual"] = lg

    cb = CatBoostResidual(_cfg(GbmConfig, man["configs"]["gbm"]))
    cb.model = CatBoostClassifier()
    cb.model.load_model(str(ad / "catboost_residual.cbm"))
    cb.n_rounds = int(man["heads"]["catboost_residual"]["n_rounds"])
    b["catboost_residual"] = cb

    for name, cls, cfgcls, dims_key in (("mlx_dist_net", MlxDistNet, MlxConfig, "mlx_dist_net"),
                                        ("hurdle_bqn_raw", HurdleBqn, HurdleConfig, "hurdle_bqn_raw")):
        m = cls(_cfg(cfgcls, man["configs"][dims_key]))
        z = np.load(ad / f"{name}_std.npz")
        m.ev_mu, m.ev_sd, m.br_mu, m.br_sd = z["ev_mu"], z["ev_sd"], z["br_mu"], z["br_sd"]
        if name == "mlx_dist_net":
            m.nwp_fill = float(z["fill"][0])
        else:
            m.cons_fill = float(z["fill"][0])
        dims = man["heads"][name]["input_dims"]
        m.net = m._build(int(dims["n_ev"]), int(dims["n_br"]))
        _load_mlx_weights(m.net, ad / f"{name}.safetensors")
        m.n_rounds = int(man["heads"][name]["n_rounds"])
        b[name] = m

    st = man["meta_stack"]
    hs = HybridStack(list(st["base_cols"]), _cfg(StackConfig, man["configs"]["stack"]))
    hs.hours_ = np.asarray(st["hours"], dtype=int)
    hs.W = np.asarray([[st["weights"][str(int(h))][c] for c in st["base_cols"]] for h in st["hours"]],
                      dtype="float64")
    hs.fitted = bool(st["fitted"])
    b["stack"] = hs
    b["aci_tau"] = float(man["aci"]["tau_frozen"])
    return b


def predict_frozen_d0_rev(df: pd.DataFrame, artifact_dir: Path | str | None = None,
                          bundle: dict | None = None) -> pd.DataFrame:
    """Index-aligned frame with p_emos_plus, p_lgbm_residual, p_catboost_residual, p_mlx_dist_net,
    p_hurdle_bqn_raw, p_hurdle_bqn (ACI-tempered with the frozen tau) and p_h5_stack."""
    if bundle is None:
        if artifact_dir is None:
            raise ValueError("artifact_dir or bundle is required")
        bundle = load_frozen_d0_rev(artifact_dir)
    b = bundle
    te = df
    out = pd.DataFrame(index=te.index)
    out["p_emos_plus"] = predict_markets(b["emos_plus"], te.drop_duplicates(KEY), te).to_numpy()
    tem = te["p_market"].notna().to_numpy()
    for name in ("lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn_raw"):
        p = np.full(len(te), np.nan)
        if tem.any():
            p[tem] = b[name].predict(te[tem])
        out[f"p_{name}"] = p

    p_cal = np.full(len(te), np.nan)
    raw_ok = np.isfinite(out["p_hurdle_bqn_raw"].to_numpy())
    if raw_ok.any():
        blk = te[raw_ok]
        rawser = pd.Series(out["p_hurdle_bqn_raw"].to_numpy()[raw_ok], index=blk.index)
        ok = rawser.groupby([blk["event_ticker"], blk["as_of_ts"]]).transform(
            lambda s: s.notna().all()).to_numpy(dtype=bool)
        bb = blk[ok]
        if not bb.empty:
            vals = temper(rawser.loc[bb.index].to_numpy(), event_codes(bb), b["aci_tau"])
            pos = te.index.get_indexer(bb.index)
            p_cal[pos] = vals
    out["p_hurdle_bqn"] = p_cal

    sdf = te[["event_ticker", "as_of_ts", "local_hour", "p_market"]].copy()
    for h in HEADS5:
        sdf[f"p_{h}"] = out[f"p_{h}"].to_numpy()
    out["p_h5_stack"] = b["stack"].predict(sdf)
    return out
