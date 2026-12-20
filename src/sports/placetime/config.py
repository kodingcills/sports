"""Paths and constants of the place-versus-time diagnostic (``configs/place_vs_time_diag_frozen.json``,
``research/specs/place_vs_time_diag_spec.md``).

Isolation: every byte this diagnostic downloads or builds lives under ``data/placetime/`` of this checkout
(git-ignored): one DuckDB store and HTTP cache per store group (``dev5``, ``phllax``, ``p13``), a read-only copy of
the frozen challenger artifact, frames, predictions, logs and the ledger. The root research store is never opened.
The root HTTP cache, ``data/diagnosis/``, the live challenger artifact and the consumed 17-city files are only read.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import os
import shutil
from pathlib import Path

from sports.spatial import unlock

REPO = unlock.REPO
CONFIG_PATH = REPO / "configs" / "place_vs_time_diag_frozen.json"
SPEC_PATH = REPO / "research" / "specs" / "place_vs_time_diag_spec.md"
# frozen at ed028b6 (pushed before any new byte was downloaded)
CONFIG_SHA256 = "a9f639a577c82bdc68a384005dbd6c1a1fca17e4685340177f9e4407f4d65404"
SPEC_SHA256 = "ce961899e6f07679974521eab697fcb944385dce62a2f63a14d05af663fc4613"

DIR = Path(os.environ.get("PLACETIME_DIR", REPO / "data" / "placetime"))
LOGS = DIR / "logs"
LEDGER = DIR / "placetime_ledger.json"
ARTIFACT_ROOT = DIR / "artifact"
ARTIFACT_DIR = ARTIFACT_ROOT / "shadow_l2_m3_compA" / "model"  # the live class's path guard wants this suffix

ROOT_DATA = Path(os.environ.get("SPORTS_DATA_DIR", "/Users/tofuinparis/Projects/sports/data"))
ROOT_LEDGER = ROOT_DATA / "placetime_ledger.json"
ROOT_CACHE = ROOT_DATA / "cache"
LIVE_ARTIFACT = ROOT_DATA / "shadow_l2_m3_compA" / "model"
DIAG_EVAL = ROOT_DATA / "diagnosis" / "m3_dev_fixed25m_eval.parquet"
DIAG_CANDLES = ROOT_DATA / "diagnosis" / "m3_dev_candles_1m.parquet"
OOS17_DIR = Path(os.environ.get(
    "SPATIAL_OOS17_DIR",
    "/Users/tofuinparis/.t3/worktrees/sports/spatial-oos-17-cities-8a784f356ea3f0ee/data/spatial_oos17"))
OOS17_EVAL = OOS17_DIR / "eval_oos17.parquet"
OOS17_CANDLES = OOS17_DIR / "candles_1m_oos17.parquet"
OOS17_RESULTS = REPO / "research" / "reports" / "oos_17_cities_results.json"
OOS17_ERRATUM = REPO / "research" / "reports" / "oos_17_cities_taker_erratum.json"

DEV_STATIONS = ("KNYC", "KMDW", "KMIA", "KAUS", "KDEN")
TRAIN_END_MAX = dt.date(2026, 8, 19)
CUTOFF = dt.date(2026, 8, 20)  # last early date; the late window starts the day after
LATE = (dt.date(2026, 8, 21), dt.date(2026, 12, 18))
TEST_NAME = "place_vs_time_diag"

MIN_FREE_GIB = 5.0
DISK_PATH = "/System/Volumes/Data"


class FrozenChanged(AssertionError):
    """The pre-registered spec or config changed after the freeze."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def frozen() -> dict:
    for path, want in ((CONFIG_PATH, CONFIG_SHA256), (SPEC_PATH, SPEC_SHA256)):
        got = sha256_file(path)
        if got != want:
            raise FrozenChanged(f"{path.name}: sha256 {got} != frozen {want}")
    return json.loads(CONFIG_PATH.read_text())


def _d(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


class Store:
    """One isolated ingest group: its stations / series, windows, scope and paths."""

    def __init__(self, name: str, spec: dict):
        self.name = name
        self.series_station: dict[str, str] = dict(spec["series_station"])
        self.series = tuple(sorted(self.series_station))
        self.stations = tuple(sorted(self.series_station.values()))
        self.scope_name = spec["scope"]
        self.weather = (_d(spec["weather"][0]), _d(spec["weather"][1]))
        self.kalshi = (_d(spec["kalshi"][0]), _d(spec["kalshi"][1]))
        self.dir = DIR / name
        self.db = self.dir / "sports.duckdb"
        self.cache = self.dir / "cache"
        self.frame = self.dir / "frame.parquet"
        self.candles = self.dir / "candles_1m.parquet"
        self.pred = self.dir / "pred.parquet"
        self.eval = self.dir / "eval.parquet"
        self.logs = LOGS / name

    def scope(self):
        if self.scope_name is None:
            return contextlib.nullcontext()
        if self.scope_name == "phl_lax":
            return unlock.scope()
        if self.scope_name == "oos17":
            return unlock.scope17()
        raise KeyError(self.scope_name)

    def g1_cutoffs(self, spec: dict | None = None) -> tuple[str, ...]:
        return tuple((spec or frozen())["leakage_gate"]["g1_cutoffs"][self.name])


def stores(spec: dict | None = None) -> dict[str, Store]:
    spec = spec or frozen()
    return {k: Store(k, v) for k, v in spec["stores"].items()}


@contextlib.contextmanager
def all_scopes():
    """Both spatial scopes at once (scoring reads PHL / LAX and the 13 series together)."""
    with unlock.scope(), unlock.scope17():
        yield


def free_gib(path: str = DISK_PATH) -> float:
    return shutil.disk_usage(path).free / 2**30


def assert_disk(what: str, min_free: float = MIN_FREE_GIB) -> float:
    f = free_gib()
    if f < min_free:
        raise RuntimeError(f"{what}: only {f:.2f} GiB free on {DISK_PATH} (< {min_free} GiB); stopping")
    return f


def stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
