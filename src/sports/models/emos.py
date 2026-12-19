"""Baseline 2: distributional EMOS with an already-set mixture.

Predictive law for the daily maximum Y (deg F) at a decision snapshot:

    Y ~ Normal(mu, sigma)
    mu        = a0 + a_city + a1 z(nbm_tmax_f) + a2 z(hrrr_day_max_f)
                + a3 z(hours_to_1800_lst) + a4 z(hrrr upside)
    log sigma = b0 + b1 z(log nbm_sd_f) + b2 z(hours_to_1800_lst) + b3 z(|hrrr - nbm|)
    logit p   = c0 + c1 z(hours_to_1800_lst) + c2 z(hrrr upside) + c3 z(nbm upside)

``p = p_already_set`` is the probability that the reported high R already
equals ``nws_round(M_t)`` (the running max); upsides are the forecast maxima
minus ``M_t`` (clipped to +-15 F; no HRRR hours left -> -15; 0 when there is
no running max yet). Time-of-day terms enter ``mu`` because, under HARD
conditioning, late snapshots (Y just above M_t) are fitted by a ``mu`` below
M_t with the mass in the conditional tail; a time-invariant ``mu`` would let
those rows bias the early-day forecasts. ``z()`` are
standardisations whose means/scales are computed on the training fold only.
City intercepts ``a_city`` carry an L2 penalty (shrunk toward the pooled fit).

Fit: all parameters jointly by maximum likelihood of the *integer* label
under exactly the mixture ``bracket_math.bracket_probabilities`` uses:

    P(R = L) = p 1[L = r_M] + (1 - p) P(R = L | Y >= M_t)

with HARD conditioning on M_t (SPEC section 5), L-BFGS-B. Labels below r_M
cannot occur under the model (they would contradict an observed running max)
and are counted and clipped to r_M during fitting.

Prediction maps (mu, sigma, p, M_t) onto the event's Kalshi grid with
``bracket_probabilities``; rows without NWP inputs are not predicted.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr

from sports.contracts.bracket_math import HARD, Bracket, bracket_probabilities, normal, validate_grid

UPSIDE_CLIP_F = 15.0
SIGMA_MIN_F, SIGMA_MAX_F = 0.3, 30.0


@dataclass(frozen=True)
class EmosConfig:
    ridge_city: float = 2.0  # penalty weight on city intercepts (F^2 per training row-sum scale)
    ridge_coef: float = 1e-3  # small penalty on every non-intercept coefficient
    max_iter: int = 500
    min_train_rows: int = 200

    def to_dict(self) -> dict:
        return asdict(self)


def _round_half_up(x: np.ndarray) -> np.ndarray:
    return np.floor(x + 0.5)


def design(ev: pd.DataFrame, sd_fill: float | None = None) -> pd.DataFrame:
    """Raw (unstandardised) inputs from event-level snapshot features."""
    nbm = ev["nbm_tmax_f"].astype("float64")
    hrrr = ev["hrrr_day_max_f"].astype("float64")
    nbm_i = nbm.fillna(hrrr)
    hrrr_i = hrrr.fillna(nbm)
    sd = ev["nbm_sd_f"].astype("float64")
    if sd_fill is not None:
        sd = sd.fillna(sd_fill)
    m = ev["running_max_f"].astype("float64")
    rem = ev["hrrr_rem_max_f"].astype("float64")
    up_h = np.where(m.notna(), np.clip((rem - m).fillna(-UPSIDE_CLIP_F), -UPSIDE_CLIP_F, UPSIDE_CLIP_F), 0.0)
    up_n = np.where(m.notna(), np.clip((nbm_i - m).fillna(-UPSIDE_CLIP_F), -UPSIDE_CLIP_F, UPSIDE_CLIP_F), 0.0)
    return pd.DataFrame({
        "nbm": nbm_i, "hrrr": hrrr_i, "log_sd": np.log(sd.clip(lower=0.25)),
        "hours": ev["hours_to_1800_lst"].astype("float64"), "disagree": (hrrr_i - nbm_i).abs(),
        "up_hrrr": up_h, "up_nbm": up_n, "M": m, "city": ev["station_id"].astype(str),
    }, index=ev.index)


_MU = ("nbm", "hrrr", "hours", "up_hrrr")
_SIG = ("log_sd", "hours", "disagree")
_SET = ("hours", "up_hrrr", "up_nbm")


@dataclass
class EmosModel:
    cities: list[str]
    center: dict[str, float]
    scale: dict[str, float]
    sd_fill: float
    theta: np.ndarray
    n_train: int
    nll: float
    n_label_below_running_max: int
    converged: bool
    meta: dict = field(default_factory=dict)

    # parameter layout
    @staticmethod
    def layout(n_city: int) -> dict[str, slice]:
        i = 0
        out = {}
        for name, k in (("a0", 1), ("a_mu", len(_MU)), ("a_city", n_city), ("b0", 1), ("b", len(_SIG)),
                        ("c0", 1), ("c", len(_SET))):
            out[name] = slice(i, i + k)
            i += k
        out["_n"] = slice(0, i)
        return out

    def _z(self, x: pd.DataFrame, cols) -> np.ndarray:
        return np.column_stack([(x[c].to_numpy() - self.center[c]) / self.scale[c] for c in cols])

    def components(self, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _components(self.theta, x, self)

    def predict_params(self, ev: pd.DataFrame) -> pd.DataFrame:
        x = design(ev, self.sd_fill)
        ok = x["nbm"].notna() & x["hrrr"].notna()
        mu = np.full(len(x), np.nan)
        sig = np.full(len(x), np.nan)
        p = np.full(len(x), np.nan)
        if ok.any():
            m_, s_, p_ = self.components(x[ok])
            mu[ok.to_numpy()] = m_
            sig[ok.to_numpy()] = s_
            p[ok.to_numpy()] = np.where(x.loc[ok, "M"].notna(), p_, 0.0)
        return pd.DataFrame({"mu_f": mu, "sigma_f": sig, "p_already_set": p}, index=ev.index)


def _components(theta: np.ndarray, x: pd.DataFrame, m: EmosModel):
    L = EmosModel.layout(len(m.cities))
    zmu = m._z(x, _MU)
    city = np.zeros((len(x), len(m.cities)))
    idx = {c: i for i, c in enumerate(m.cities)}
    for r, c in enumerate(x["city"].to_numpy()):
        if c in idx:
            city[r, idx[c]] = 1.0
    mu = theta[L["a0"]][0] + zmu @ theta[L["a_mu"]] + city @ theta[L["a_city"]]
    ls = theta[L["b0"]][0] + m._z(x, _SIG) @ theta[L["b"]]
    sig = np.clip(np.exp(ls), SIGMA_MIN_F, SIGMA_MAX_F)
    lg = theta[L["c0"]][0] + m._z(x, _SET) @ theta[L["c"]]
    return mu, sig, expit(lg)


def _log_interval(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """log(Phi(hi) - Phi(lo)) for lo < hi, stable in both tails."""
    use_sf = lo > 0
    a = np.where(use_sf, -hi, lo)  # lower-tail form: Phi(hi)-Phi(lo) = Phi(-lo)-Phi(-hi)
    b = np.where(use_sf, -lo, hi)
    lb, la = log_ndtr(b), log_ndtr(a)
    return lb + np.log1p(-np.exp(np.minimum(la - lb, -1e-300)))


def _row_log_lik(mu, sig, p, L, M):
    has_m = ~np.isnan(M)
    rM = np.where(has_m, _round_half_up(np.nan_to_num(M)), -np.inf)
    Le = np.where(has_m, np.maximum(L, rM), L)
    hi = (Le + 0.5 - mu) / sig
    lo_edge = np.where(has_m, np.maximum(Le - 0.5, np.nan_to_num(M)), Le - 0.5)
    lo = (lo_edge - mu) / sig
    log_q = _log_interval(lo, hi)
    log_q = log_q - np.where(has_m, log_ndtr(-(np.nan_to_num(M) - mu) / sig), 0.0)  # / P(Y >= M)
    atom = has_m & (Le == rM)
    pp = np.where(has_m, p, 0.0)
    q = np.exp(np.minimum(log_q, 0.0))
    lik = np.where(atom, pp + (1 - pp) * q, (1 - pp) * q)
    return np.log(np.maximum(lik, 1e-300))


def fit_emos(train_ev: pd.DataFrame, labels: np.ndarray, cfg: EmosConfig = EmosConfig()) -> EmosModel:
    """Fit on training event-snapshots (``labels`` = integer reported highs)."""
    sd_fill = float(np.nanmedian(train_ev["nbm_sd_f"].astype("float64"))) if train_ev["nbm_sd_f"].notna().any() else 2.0
    x = design(train_ev, sd_fill)
    ok = (x["nbm"].notna() & x["hrrr"].notna()).to_numpy() & ~np.isnan(labels)
    x, y = x[ok], labels[ok].astype("float64")
    if len(x) < cfg.min_train_rows:
        raise ValueError(f"only {len(x)} training rows (< {cfg.min_train_rows})")
    cols = sorted(set(_MU) | set(_SIG) | set(_SET))
    center = {c: float(x[c].mean()) for c in cols}
    scale = {c: float(x[c].std(ddof=0)) or 1.0 for c in cols}
    cities = sorted(x["city"].unique())
    model = EmosModel(cities, center, scale, sd_fill, np.zeros(0), len(x), math.nan, 0, False)
    L = EmosModel.layout(len(cities))
    M = x["M"].to_numpy()
    rM = np.where(np.isnan(M), np.nan, _round_half_up(np.nan_to_num(M)))
    below = (~np.isnan(M)) & (y < rM)
    model.n_label_below_running_max = int(below.sum())
    already = (~np.isnan(M)) & (np.maximum(y, np.nan_to_num(rM, nan=-1e9)) == rM)
    th0 = np.zeros(L["_n"].stop)
    th0[L["a0"]] = y.mean()
    th0[L["a_mu"].start:L["a_mu"].start + 2] = y.std() / 2.0  # nbm, hrrr
    th0[L["b0"]] = math.log(3.0)
    frac = float(np.clip(already[~np.isnan(M)].mean() if (~np.isnan(M)).any() else 0.2, 0.02, 0.98))
    th0[L["c0"]] = math.log(frac / (1 - frac))
    n = len(x)

    def obj(th):
        mu, sig, p = _components(th, x, model)
        nll = -_row_log_lik(mu, sig, p, y, M).sum()
        pen = cfg.ridge_city * float(np.sum(th[L["a_city"]] ** 2))
        coef = np.concatenate([th[L["a_mu"]], th[L["b"]], th[L["c"]]])
        pen += cfg.ridge_coef * n * float(np.sum(coef ** 2)) / max(n, 1)
        return (nll + pen) / n

    res = minimize(obj, th0, method="L-BFGS-B", options={"maxiter": cfg.max_iter})
    model.theta = res.x
    model.nll = float(res.fun)
    model.converged = bool(res.success)
    model.meta = {"message": str(res.message), "nit": int(res.nit)}
    return model


def grid_from_markets(lo: list, hi: list) -> tuple[list[Bracket], list[int]]:
    """Order an event's markets into a contiguous bracket grid; returns (grid, order)."""
    keys = [(-math.inf if a is None else a) for a in lo]
    order = sorted(range(len(lo)), key=lambda i: keys[i])
    grid = [Bracket(lo[i], hi[i]) for i in order]
    validate_grid(grid)
    if grid[0].lo is not None or grid[-1].hi is not None:
        raise ValueError("grid is not closed by open tails")
    return grid, order


def bracket_probs_for_event(mu: float, sigma: float, p_set: float, running_max_f: float | None,
                            lo: list, hi: list) -> np.ndarray:
    """P(YES) per market (in the given market order) under the EMOS mixture."""
    grid, order = grid_from_markets(lo, hi)
    rm = None if running_max_f is None or (isinstance(running_max_f, float) and math.isnan(running_max_f)) \
        else float(running_max_f)
    probs = bracket_probabilities(normal(float(mu), float(sigma)), grid, rm, HARD,
                                  p_already_set=float(p_set) if rm is not None else 0.0)
    out = np.empty(len(lo))
    for k, i in enumerate(order):
        out[i] = probs[k]
    return out
