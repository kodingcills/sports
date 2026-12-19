"""Shared helpers for the Milestone-2 arena models (market-level frames, one row per bracket)."""

from __future__ import annotations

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
    """p_i / sum_{j in event} p_j (rows of an event sum to 1); NaN stays NaN for the whole event."""
    p = np.maximum(np.asarray(p, dtype="float64"), P_FLOOR)
    tot = np.bincount(codes, weights=np.nan_to_num(p, nan=0.0), minlength=codes.max() + 1 if len(codes) else 0)
    bad = np.bincount(codes, weights=np.isnan(p).astype(float), minlength=len(tot)) > 0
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
