"""Paths and constants of the one-shot spatial out-of-sample run (``configs/spatial_oos_phl_lax_frozen.json``).

Isolation: every Philadelphia / Los Angeles byte lives under ``data/spatial_oos/`` of this checkout (git-ignored):
its own DuckDB store, its own HTTP cache, its own LAMP / IFS side stores, frames and predictions. The five-city
development inputs are only ever read: the root research store (``SPORTS_DATA_DIR/sports.duckdb``) opened
``read_only=True`` and the stored Challenger v1.2 frame / predictions / side stores (``SPATIAL_V12_DATA``), each
checked against a recorded sha256 where one was pre-registered. Nothing here opens the live shadow store.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
from pathlib import Path

from sports.v11 import guard as g11

from . import unlock

REPO = unlock.REPO
CONFIG_PATH = unlock.CONFIG_PATH

OOS_DIR = Path(os.environ.get("SPATIAL_OOS_DIR", REPO / "data" / "spatial_oos"))
OOS_DB = OOS_DIR / "sports_oos.duckdb"
OOS_CACHE = OOS_DIR / "cache"
OOS_LAMP = OOS_DIR / "v12_lamp_oos.duckdb"
OOS_IFS = OOS_DIR / "v12_ifs_oos.duckdb"
OOS_FRAME = OOS_DIR / "frame_oos_fixed25m.parquet"
OOS_CANDLES = OOS_DIR / "candles_1m_oos.parquet"
OOS_STEPS = OOS_DIR / "steps"
OOS_LOGS = OOS_DIR / "logs"
LEDGER = OOS_DIR / "spatial_oos_ledger.json"

# read-only development inputs
ROOT_DATA = Path(os.environ.get("SPORTS_DATA_DIR", "/Users/tofuinparis/Projects/sports/data"))
DEV_DB = ROOT_DATA / "sports.duckdb"
ROOT_LEDGER = ROOT_DATA / "spatial_oos_ledger.json"  # second copy, outside this worktree, so a deleted worktree cannot re-arm the run
V12_DATA = Path(os.environ.get("SPATIAL_V12_DATA",
                               "/Users/tofuinparis/.t3/worktrees/sports/challenger-v1-2-orthogo-f85be26ee863cc73/data"))
DEV_FRAME = V12_DATA / "v12_cache" / "frame_fixed25m.parquet"
DEV_STEPS = V12_DATA / "v12_cache" / "steps"
DEV_V11_STORE = V12_DATA / "v11_features.duckdb"
DEV_LAMP = V12_DATA / "v12_lamp.duckdb"
DEV_IFS = V12_DATA / "v12_ifs.duckdb"

STATIONS = unlock.STATIONS  # ("KLAX", "KPHL")
SERIES = unlock.SERIES
CITY_NAMES = ("KXHIGHPHIL", "KXHIGHLAX")
DEV_STATIONS = g11.DEV_STATIONS
INGEST_START = g11.DATA_START  # 2024-12-19: the development frame's first climate date (30-day station features)
SCORE_START = g11.SCORE_START  # 2025-05-16
SCORE_END = g11.DEV_END  # 2026-08-20

# the frozen candidate (configs/spatial_oos_phl_lax_frozen.json "candidate")
S4_NAME, S4_SPEC = "s4_agn", "m3+lamp+ifs+agn:agn:hurdle=m3+lamp+agn"
D1_NAME, D1_SPEC = "d1_m3_agn", "m3+agn:agn:hurdle=m3+agn"  # secondary: city-agnostic M3 (no LAMP / IFS)
STEPS = ((S4_NAME, S4_SPEC), (D1_NAME, D1_SPEC))
# sha256 of the stored development predictions the spatial walk-forward must reproduce on the five dev stations
# (pre-registered in sports.candidate.config.INPUT_SHA256)
DEV_STEP_SHA256 = {
    "s4_agn.parquet": "3010a5f71f8413df00694073520e733c1d09b49922d75190a6630c60959c9ba0",
    "d1_m3_agn.parquet": "659f011a5b5f7aaaae268f58d89751305b92c082f4b4fa491f57ebe78175d703",
}

MIN_FREE_GIB = 5.0
DISK_PATH = "/System/Volumes/Data"


def frozen() -> dict:
    if unlock.config_sha256() != unlock.CONFIG_SHA256:
        raise unlock.UnlockRefused("the frozen spatial OOS specification changed")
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
