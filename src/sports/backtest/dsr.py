"""Deflated Sharpe ratio (Bailey & Lopez de Prado 2014) for a strategy chosen among many trials.

Daily net P&L series (one value per scored climate date, 0 on days without trades) give the per-day
Sharpe ``SR = mean / std`` (no annualisation). The probabilistic Sharpe ratio against a benchmark
``SR*`` is

    PSR(SR*) = Phi( (SR - SR*) sqrt(T - 1) / sqrt(1 - g3 SR + (g4 - 1) / 4 SR^2) )

with ``g3`` / ``g4`` the skewness / (non-excess) kurtosis of the daily P&L. The deflated Sharpe ratio
sets ``SR*`` to the expected maximum Sharpe among ``N`` independent trials with Sharpe variance ``V``:

    SR0 = sqrt(V) ((1 - gamma) Phi^-1(1 - 1/N) + gamma Phi^-1(1 - 1/(N e))),   DSR = PSR(SR0)

(``gamma`` = Euler-Mascheroni). ``N`` counts every strategy configuration evaluated in Milestones 2 and 3
(``trials``), and ``V`` is the variance of the per-day Sharpe ratios of the trials whose daily P&L was
recorded (the Milestone-3 development trials).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329


def sharpe(daily: np.ndarray) -> float:
    d = np.asarray(daily, dtype="float64")
    if len(d) < 2 or np.std(d, ddof=1) == 0:
        return 0.0
    return float(np.mean(d) / np.std(d, ddof=1))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    if n_trials < 2 or var_sr <= 0:
        return 0.0
    a = norm.ppf(1.0 - 1.0 / n_trials)
    b = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(var_sr) * ((1 - EULER_GAMMA) * a + EULER_GAMMA * b))


def probabilistic_sharpe(daily: np.ndarray, sr_star: float) -> float:
    d = np.asarray(daily, dtype="float64")
    T = len(d)
    sr = sharpe(d)
    if T < 3:
        return float("nan")
    g3 = float(skew(d, bias=False)) if np.std(d) > 0 else 0.0
    g4 = float(kurtosis(d, fisher=False, bias=False)) if np.std(d) > 0 else 3.0
    den = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr
    if den <= 0:
        return float("nan")
    return float(norm.cdf((sr - sr_star) * math.sqrt(T - 1) / math.sqrt(den)))


def deflated_sharpe(daily: np.ndarray, n_trials: int, var_sr: float) -> dict:
    d = np.asarray(daily, dtype="float64")
    sr0 = expected_max_sharpe(n_trials, var_sr)
    return {"T_days": int(len(d)), "sharpe_daily": sharpe(d), "skew": float(skew(d, bias=False)) if len(d) > 2 else None,
            "kurtosis": float(kurtosis(d, fisher=False, bias=False)) if len(d) > 3 else None,
            "n_trials": int(n_trials), "var_sr_trials": float(var_sr), "sr0_expected_max": sr0,
            "psr_vs_0": probabilistic_sharpe(d, 0.0), "dsr": probabilistic_sharpe(d, sr0)}
