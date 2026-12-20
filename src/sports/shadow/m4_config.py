"""Milestone-4 pre-registered maker-shadow configuration: schema, invariants and storage isolation.

``configs/m4_maker_shadow_frozen.json`` is loaded through ``load_frozen`` only. Besides parsing it into a
strict schema (unknown keys are rejected), it enforces the invariants the evaluation depends on:

* the referenced M3 frozen model configuration exists and its file hash matches the recorded hash;
* the watched universe is the development cities only (never the spatial holdout KXHIGHPHIL / KXHIGHLAX)
  and starts after the burned holdout;
* the fill rule is strict trade-through (touch never fills), 17:00 local is not an entry hour, the
  cancel window is :51-:56, the maker fee is 0 and the Kelly diagnostic uses no shrink;
* every storage path is inside ``data/shadow_l2/`` (or the ``data/shadow_l2.log`` log), so the daemon
  can never write the research store ``data/sports.duckdb`` or anything else.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

REPO = Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO / "configs" / "m4_maker_shadow_frozen.json"
SHADOW_DIR = Path("data/shadow_l2")
SHADOW_LOG = Path("data/shadow_l2.log")
SPATIAL_HOLDOUT_SERIES = frozenset({"KXHIGHPHIL", "KXHIGHLAX"})
DEV_SERIES = frozenset({"KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA", "KXHIGHAUS", "KXHIGHDEN"})
BURNED_HOLDOUT = (dt.date(2026, 8, 21), dt.date(2026, 12, 18))
FORBIDDEN_STORE_NAMES = ("sports.duckdb", "sports_m1.duckdb", "dev_1y.duckdb")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelRef(_Strict):
    name: Literal["hybrid_stack"]
    frozen_config: str
    frozen_config_sha256: str
    model_config_sha256: str
    dev_git_sha: str
    dev_end: dt.date
    spine: Literal["fixed"]
    lag: Literal["25m"]
    training: str


class Universe(_Strict):
    series: tuple[str, ...]
    excluded_series: tuple[str, ...]
    forward_start: dt.date
    burned_holdout: tuple[dt.date, dt.date]


class Strategy(_Strict):
    type: Literal["maker_join_touch"]
    theta: float
    contracts: int
    sizing: Literal["flat"]
    entry_local_hours: tuple[int, ...]
    excluded_entry_local_hours: tuple[int, ...]
    rest_minutes: int
    require_two_sided_quote: bool
    hold_to_settlement: bool
    rule: str


class Execution(_Strict):
    fill_rule: Literal["strict_trade_through"]
    touch_fills: Literal[False]
    fill_triggers: tuple[Literal["trade_print", "book_cross"], ...]
    fill_definition: str
    cancel_window_minutes: tuple[int, ...]
    cancel_window_rule: str
    maker_fee_rate: float
    taker_orders: Literal[False]


class Kelly(_Strict):
    role: Literal["diagnostic_size_only"]
    shrink: Literal["none"]
    edge_source: str
    bankroll: float
    depth_cap: int
    fee_rate: float


class Telemetry(_Strict):
    markout_horizons_seconds: tuple[int, ...]
    markout_sign: str
    mid_move_sign: str
    heartbeat_every_cycle: bool
    daily_reconciliation: bool


class Polling(_Strict):
    cycle_seconds: float
    max_requests_per_second: float
    market_refresh_seconds: float
    trade_sweep_seconds: float
    settlement_check_seconds: float
    request_timeout_seconds: float


class Recording(_Strict):
    levels_per_side: int
    levels_min_interval_seconds: float
    top_of_book_every_poll: Literal[True]
    min_free_gb_levels: float
    min_free_gb_any: float


class Storage(_Strict):
    db: str
    log: str
    heartbeat: str
    lock: str
    model_dir: str


class EvalWindow(_Strict):
    start: dt.date
    max_days: int
    max_fills: int
    stop_rule: str


class Bar1(_Strict):
    metric: str
    rule: str


class Bar2(_Strict):
    metric: str
    net_pnl_ci95_lower_gt: float
    psr0_min: float
    net_per_fill_min_dollars: float


class Realism(_Strict):
    fill_rate_reference: float
    fill_rate_tolerance_pp: float
    edge_per_fill_tolerance_dollars: float
    edge_reference: str
    on_fail: str


class PassFail(_Strict):
    evaluation_window: EvalWindow
    bar1: Bar1
    bar2: Bar2
    realism: Realism
    reporting: str


class M4Config(_Strict):
    milestone: Literal[4]
    name: str
    frozen_on: dt.date
    description: str
    model: ModelRef
    universe: Universe
    strategy: Strategy
    execution: Execution
    kelly: Kelly
    telemetry: Telemetry
    polling: Polling
    recording: Recording
    storage: Storage
    pass_fail: PassFail

    @model_validator(mode="after")
    def _invariants(self) -> "M4Config":
        u, s, e, pf = self.universe, self.strategy, self.execution, self.pass_fail
        bad = set(u.series) & SPATIAL_HOLDOUT_SERIES
        if bad:
            raise ValueError(f"spatial-holdout series may not be watched: {sorted(bad)}")
        if not set(u.series) <= DEV_SERIES:
            raise ValueError(f"only development cities may be watched: {sorted(set(u.series) - DEV_SERIES)}")
        if not SPATIAL_HOLDOUT_SERIES <= set(u.excluded_series):
            raise ValueError("KXHIGHPHIL and KXHIGHLAX must be listed as excluded")
        if tuple(u.burned_holdout) != BURNED_HOLDOUT or u.forward_start <= BURNED_HOLDOUT[1]:
            raise ValueError("forward window must start after the burned holdout 2026-08-21..2026-12-18")
        if pf.evaluation_window.start != u.forward_start:
            raise ValueError("evaluation window must start at universe.forward_start")
        if self.model.dev_end >= BURNED_HOLDOUT[0]:
            raise ValueError("model must be fit on development dates before the burned holdout")
        if 17 in s.entry_local_hours or 17 not in s.excluded_entry_local_hours:
            raise ValueError("17:00 local must be excluded from entries")
        if any(not 0 <= h <= 23 for h in s.entry_local_hours) or len(set(s.entry_local_hours)) != len(s.entry_local_hours):
            raise ValueError("entry_local_hours must be distinct hours 0..23")
        if not 0 < s.theta < 0.5 or s.contracts != 1 or s.rest_minutes <= 0:
            raise ValueError("theta in (0, 0.5), 1 contract, positive rest window")
        if tuple(e.cancel_window_minutes) != (51, 52, 53, 54, 55, 56):
            raise ValueError("cancel window must be minutes :51-:56")
        if e.maker_fee_rate != 0.0 or self.kelly.fee_rate != 0.0:
            raise ValueError("maker fee must be 0 (weather series maker multiplier 0)")
        if not e.fill_triggers:
            raise ValueError("at least one strict fill trigger is required")
        r = self.recording
        if r.levels_per_side < 1 or not 0 < r.min_free_gb_any < r.min_free_gb_levels:
            raise ValueError("recording: at least one level per side and 0 < min_free_gb_any < min_free_gb_levels")
        if tuple(self.telemetry.markout_horizons_seconds) != (60, 300, 900):
            raise ValueError("markouts are pre-registered at 1, 5 and 15 minutes")
        for k, v in self.storage.model_dump().items():
            assert_shadow_path(v, allow_log=(k == "log"))
        return self


def assert_shadow_path(path: str | Path, *, allow_log: bool = False) -> Path:
    """Refuse any path the shadow daemon could write that is not under ``data/shadow_l2/``.

    The single exception is the log file ``data/shadow_l2.log`` (``allow_log``). Research stores
    (``sports.duckdb`` and friends) are refused by name as well, wherever they are.
    """
    p = Path(path)
    if p.name in FORBIDDEN_STORE_NAMES:
        raise ValueError(f"refusing to write a research store: {p}")
    rel = p
    if p.is_absolute():
        try:
            rel = p.resolve().relative_to(REPO.resolve())
        except ValueError as e:
            raise ValueError(f"shadow storage must live inside the repository's data/shadow_l2/: {p}") from e
    parts = Path(*[x for x in rel.parts if x not in (".",)]).parts
    if ".." in parts:
        raise ValueError(f"no parent traversal in shadow paths: {p}")
    if allow_log and Path(*parts) == SHADOW_LOG:
        return p
    if parts[:2] != SHADOW_DIR.parts or len(parts) < 3:
        raise ValueError(f"shadow storage must be under {SHADOW_DIR}/: {p}")
    return p


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frozen(path: str | Path = CONFIG_PATH, *, repo: Path = REPO) -> tuple[M4Config, str]:
    """Parse and validate the frozen config; returns (config, sha256 of the config file)."""
    raw = Path(path).read_bytes()
    cfg = M4Config.model_validate(json.loads(raw))
    m3 = repo / cfg.model.frozen_config
    if file_sha256(m3) != cfg.model.frozen_config_sha256:
        raise ValueError(f"{cfg.model.frozen_config} hash does not match the pre-registered reference")
    m3j = json.loads(m3.read_text())
    if m3j.get("model_config_sha256") != cfg.model.model_config_sha256 or m3j.get("dev_git_sha") != cfg.model.dev_git_sha:
        raise ValueError("M3 frozen model config / dev sha mismatch")
    if m3j.get("primary", {}).get("model") != cfg.model.name:
        raise ValueError("M3 primary model is not the hybrid stack")
    return cfg, hashlib.sha256(raw).hexdigest()
