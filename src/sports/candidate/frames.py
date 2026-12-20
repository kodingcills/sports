"""Guarded loading of the probability frames scored by the candidate run.

Every v1.2 step frame must carry exactly the market snapshots of the frozen M3 development eval frame with
identical market columns (quotes, labels, flags); only the model probability columns may differ. ``s0_m3`` must
equal the M3 eval frame bit for bit. Files are checked against their pre-registered sha256 before use.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from sports.v2 import backtest as bt
from sports.v2 import guard as g2
from sports.v12 import guard as g12

from .config import INPUT_SHA256, STEP_DIR

PROB_COLS = ("p_emos_plus", "p_lgbm_residual", "p_catboost_residual", "p_mlx_dist_net", "p_hurdle_bqn_raw",
             "p_hurdle_bqn", "p_hybrid_stack")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_sha(path: Path) -> str:
    path = Path(path)
    want = INPUT_SHA256.get(path.name)
    got = sha256(path)
    if want is not None and got != want:
        raise g2.DevGuardViolation(f"{path.name}: sha256 {got} != pre-registered {want}")
    return got


def load_base() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The M3 development eval frame and its 1-minute candles (sorted, guarded, as ``sports.v2.backtest``)."""
    check_sha(bt.EVAL_PARQUET)
    check_sha(bt.CANDLES_PARQUET)
    return bt.load_frames()


def load_step(name: str, base: pd.DataFrame, step_dir: Path = STEP_DIR) -> pd.DataFrame:
    """A v1.2 step's predictions on the base frame's rows and order (``name == 'm3'`` returns ``base``)."""
    if name == "m3":
        return base
    path = g2.assert_not_holdout_path(Path(step_dir) / f"{name}.parquet")
    check_sha(path)
    s = pd.read_parquet(path)
    g12.assert_frame(s, name=f"step {name}")
    g2.assert_frame_dates(s, name=f"step {name}")
    g2.assert_frame_cities(s, name=f"step {name}")
    s = s.set_index("snapshot_id").reindex(base["snapshot_id"].to_numpy())
    if s.index.isna().any() or len(s) != len(base) or s["market_ticker"].isna().any():
        raise g2.DevGuardViolation(f"step {name}: snapshot set differs from the M3 eval frame")
    out = base.copy()
    for c in base.columns:
        if c == "snapshot_id" or c in PROB_COLS:
            continue
        a, b = base[c], s[c].reset_index(drop=True)
        if c == "climate_date":
            b = pd.to_datetime(b).dt.date
        elif c == "as_of_ts":
            b = pd.to_datetime(b)
        if not _same(a, b):
            raise g2.DevGuardViolation(f"step {name}: market column {c} differs from the M3 eval frame")
    for c in PROB_COLS:
        out[c] = s[c].to_numpy(dtype="float64")
    if not np.isfinite(out["p_hybrid_stack"].to_numpy()).all():
        raise g2.DevGuardViolation(f"step {name}: non-finite stack probability")
    return out


def _same(a: pd.Series, b: pd.Series) -> bool:
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    na, nb = a.isna().to_numpy(), b.isna().to_numpy()
    if not np.array_equal(na, nb):
        return False
    a, b = a[~na], b[~nb]
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b) and not pd.api.types.is_bool_dtype(a):
        return bool(np.array_equal(a.to_numpy(dtype="float64"), b.to_numpy(dtype="float64")))
    return bool((a.astype(str).to_numpy() == b.astype(str).to_numpy()).all())
