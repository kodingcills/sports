"""Paths and constants of the one-shot 17-city spatial out-of-sample test
(``configs/spatial_oos_17_cities_frozen.json``, ``research/specs/oos_17_cities_spec.md``).

Isolation: every byte of the 17 cities lives under ``data/spatial_oos17/`` of this checkout (git-ignored): its own
DuckDB store, HTTP cache, a read-only copy of the frozen challenger artifact, frames, predictions, logs and the
ledger. The root research store is never opened. The live challenger's artifact directory is only read (its two
model files are copied and checked against the sha256 values frozen in the spec).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
from pathlib import Path

from sports.spatial import unlock

REPO = unlock.REPO
CONFIG_PATH = unlock.CONFIG17_PATH
SPEC_PATH = unlock.SPEC17_PATH

OOS_DIR = Path(os.environ.get("SPATIAL_OOS17_DIR", REPO / "data" / "spatial_oos17"))
OOS_DB = OOS_DIR / "sports_oos17.duckdb"
OOS_CACHE = OOS_DIR / "cache"
OOS_FRAME = OOS_DIR / "frame_oos17.parquet"
OOS_CANDLES = OOS_DIR / "candles_1m_oos17.parquet"
OOS_PRED = OOS_DIR / "pred_oos17.parquet"
OOS_EVAL = OOS_DIR / "eval_oos17.parquet"
OOS_LOGS = OOS_DIR / "logs"
LEDGER = OOS_DIR / "spatial_oos17_ledger.json"
# the artifact lives under a ``shadow_l2_m3_compA/model`` directory so that the live class's own path guard accepts it
ARTIFACT_ROOT = OOS_DIR / "artifact"
ARTIFACT_DIR = ARTIFACT_ROOT / "shadow_l2_m3_compA" / "model"

ROOT_DATA = Path(os.environ.get("SPORTS_DATA_DIR", "/Users/tofuinparis/Projects/sports/data"))
ROOT_LEDGER = ROOT_DATA / "spatial_oos17_ledger.json"  # second copy outside this worktree
LIVE_ARTIFACT = ROOT_DATA / "shadow_l2_m3_compA" / "model"  # read-only source of the frozen model files

SERIES_STATION = dict(unlock.SERIES_STATION17)
STATIONS = unlock.STATIONS17
SERIES = unlock.SERIES17
DEV_STATIONS = ("KNYC", "KMDW", "KMIA", "KAUS", "KDEN")

WEATHER_START = dt.date(2026, 7, 15)
SCORE_START = dt.date(2026, 8, 21)
SCORE_END = dt.date(2026, 12, 18)
TRAIN_END_MAX = dt.date(2026, 8, 19)
TEST_NAME = "spatial_oos_17_cities"

MIN_FREE_GIB = 5.0
DISK_PATH = "/System/Volumes/Data"


def frozen() -> dict:
    for path, want in ((CONFIG_PATH, unlock.CONFIG17_SHA256), (SPEC_PATH, unlock.SPEC17_SHA256)):
        if unlock.config_sha256(path) != want:
            raise unlock.UnlockRefused(f"{path.name} changed after the pre-registration")
    return json.loads(CONFIG_PATH.read_text())


def free_gib(path: str = DISK_PATH) -> float:
    return shutil.disk_usage(path).free / 2**30


def assert_disk(what: str, min_free: float = MIN_FREE_GIB) -> float:
    f = free_gib()
    if f < min_free:
        raise RuntimeError(f"{what}: only {f:.2f} GiB free on {DISK_PATH} (< {min_free} GiB); stopping")
    return f


def stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def regime_of(station: str, spec: dict | None = None) -> str:
    r = (spec or frozen())["regimes"]
    for k in ("Coastal", "Mountain", "Inland"):
        if station in r[k]:
            return k
    raise KeyError(station)
