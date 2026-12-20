"""EMOS+ (arena model ``emos_plus``): heteroscedastic EMOS + logistic already-set, richer inputs.

Same predictive law and likelihood as Milestone-1 EMOS (``emos.py``):

    Y ~ Normal(mu, sigma), HARD-conditioned on the running max M_t, mixed with
    an atom at nws_round(M_t) of weight p = P(Y = M_t) (already set);
    mu = a0 + a_city + a . z(x_mu),  log sigma = b0 + b . z(x_sigma),
    logit p = c0 + c . z(x_set)

fit jointly by maximum likelihood of the integer label (L-BFGS-B), with the
Milestone-2 feature store as inputs: NBM, HRRR (composite + latest cycle +
cycle jump), GEFS mean/spread, multi-model spread, the HRRR nowcast error and
intraday physics (heating rate, dew-point depression, sky cover, distance to
the rounding cliff). ``z()`` uses training-fold means/scales only; a missing
input enters as z = 0 (the training mean).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from .emos import SIGMA_MAX_F, SIGMA_MIN_F, UPSIDE_CLIP_F, _round_half_up, _row_log_lik, bracket_probs_for_event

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
