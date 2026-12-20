"""City-agnostic M3 + Component A live L2 shadow (challenger): frozen configuration, schema and storage isolation.

``configs/m3_agn_compA_shadow.json`` is loaded through ``load_challenger`` only. Besides parsing it into a strict
schema (unknown keys are rejected), it enforces what the side-by-side comparison with the baseline M4 maker shadow
(``configs/m4_maker_shadow_frozen.json``) depends on:

* the probability source is the Challenger v1.2 step ``d1_m3_agn`` (feature set ``m3+agn``, Hurdle-BQN on
  ``m3+agn``, EMOS+ without city intercepts, frozen M3 hyperparameters); the v1.2 signals (hourly LAMP bulletins,
  ECMWF IFS) are not inputs, so a LAMP / IFS outage cannot stop quoting;
* the execution is Challenger v2 Component A exactly as pre-registered for release candidate v1.2-a
  (``configs/candidate_v1_2_a_preregistration.json`` ``amm_config``: simplex-aware logit AMM, B and C off,
  $3.00 worst-case event loss, 3 contracts per bracket side, $12.00 portfolio);
* universe, anchors (06 / 10 / 14 local, 17:00 excluded), the :51-:56 pull window, strict trade-through fills,
  the 60-minute rest window, markout horizons and polling cadence are identical to the baseline daemon's frozen
  values (checked against the baseline config file at load), so both daemons see the same books and feeds; the
  only polling value allowed to differ is the request pace, which may be slower (never faster) than the
  baseline's because both daemons share one IP address and the baseline's rate budget comes first;
* every storage path resolves inside ``<data root>/shadow_l2_m3_compA/``; the baseline's ``<data root>/shadow_l2/``
  (its store, lock, heartbeat, model and caches) and the research stores are refused by path and by name.

The data root is ``SPORTS_DATA_DIR`` when set (the main checkout's ``data/`` when the daemon runs from a worktree),
else ``<repo>/data``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from .m4_config import (BURNED_HOLDOUT, CONFIG_PATH as BASELINE_CONFIG_PATH, DEV_SERIES, FORBIDDEN_STORE_NAMES, REPO,
                        SPATIAL_HOLDOUT_SERIES, Execution, Polling, Recording, Telemetry, Universe)

CONFIG_PATH = REPO / "configs" / "m3_agn_compA_shadow.json"
CANDIDATE_PREREG = REPO / "configs" / "candidate_v1_2_a_preregistration.json"
CHALLENGER_DIR = "shadow_l2_m3_compA"
BASELINE_DIR = "shadow_l2"
BASELINE_LOG = "shadow_l2.log"
D1_MODEL_CONFIG_SHA256 = "c2ff85cef0b9198cd3a3fbfec3c4f021d99b8656a7a574c3b3440a7a3b2c1ecc"  # v12 step d1_m3_agn


def data_root() -> Path:
    env = os.environ.get("SPORTS_DATA_DIR")
    return Path(env).expanduser().resolve() if env else (REPO / "data").resolve()


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AgnModelRef(_Strict):
    name: Literal["m3_agn_hybrid_stack"]
    step: Literal["d1_m3_agn"]
    feature_set: Literal["m3+agn"]
    hurdle_feature_set: Literal["m3+agn"]
    agnostic: Literal[True]
    excluded_signals: tuple[str, ...]
    model_config_sha256: str
    m3_frozen_config: str
    m3_frozen_config_sha256: str
    dev_end: dt.date
    spine: Literal["fixed"]
    lag: Literal["25m"]
    training: str
    feature_build_delay_seconds: float
    iem_requests_per_second: float


class AmmParams(_Strict):
    gamma: float
    half_spread_base: float
    half_spread_var: float
    min_edge: float
    improve_ticks: int
    max_depth_ticks: int
    prob_floor: float
    logit_clip: float
    order_size: int
    max_bracket_contracts: int
    max_event_loss_cents: int
    portfolio_cap_cents: int
    two_sided: bool
    use_jacobian: bool
    use_simplex_skew: Literal[False]
    use_router: Literal[False]


class CompAStrategy(_Strict):
    type: Literal["component_a_logit_amm"]
    components: tuple[Literal["A"], ...]
    entry_local_hours: tuple[int, ...]
    excluded_entry_local_hours: tuple[int, ...]
    rest_minutes: int
    probability_normalisation: Literal["sum_to_one"]
    hold_to_settlement: bool
    amm: AmmParams
    rule: str


class Risk(_Strict):
    enforcement: str
    kill_switch: str
    max_book_age_seconds: float


class Storage(_Strict):
    db: str
    log: str
    heartbeat: str
    lock: str
    model_dir: str
    cache_dir: str
    history_dir: str


class Realism(_Strict):
    fill_rate_reference: float
    fill_rate_tolerance_pp: float
    edge_per_fill_tolerance_dollars: float
    edge_reference: str
    reference_source: str


class SettlementSource(_Strict):
    record: tuple[str, ...]
    development_label_source: str


class Comparison(_Strict):
    baseline_config: str
    baseline_config_sha256: str
    rule: str
    trials: str


class ChallengerConfig(_Strict):
    name: str
    role: Literal["challenger"]
    paper_only: Literal[True]
    frozen_on: dt.date
    description: str
    model: AgnModelRef
    universe: Universe
    strategy: CompAStrategy
    execution: Execution
    risk: Risk
    telemetry: Telemetry
    polling: Polling
    recording: Recording
    storage: Storage
    realism: Realism
    settlement_source: SettlementSource
    comparison: Comparison

    @model_validator(mode="after")
    def _invariants(self) -> "ChallengerConfig":
        u, s, e, a = self.universe, self.strategy, self.execution, self.strategy.amm
        if set(u.series) & SPATIAL_HOLDOUT_SERIES:
            raise ValueError("spatial-holdout series may not be watched")
        if not set(u.series) <= DEV_SERIES or not SPATIAL_HOLDOUT_SERIES <= set(u.excluded_series):
            raise ValueError("only development cities; KXHIGHPHIL and KXHIGHLAX listed as excluded")
        if tuple(u.burned_holdout) != BURNED_HOLDOUT or u.forward_start <= BURNED_HOLDOUT[1]:
            raise ValueError("forward window must start after the burned holdout 2026-08-21..2026-12-18")
        if self.model.dev_end >= BURNED_HOLDOUT[0]:
            raise ValueError("model must be fit on development dates before the burned holdout")
        if self.model.model_config_sha256 != D1_MODEL_CONFIG_SHA256:
            raise ValueError("model_config_sha256 is not the d1_m3_agn (m3+agn) frozen configuration")
        if not {"lamp_hourly", "ifs_point"} <= set(self.model.excluded_signals):
            raise ValueError("the v1.2 hourly LAMP and IFS signals must be excluded")
        if not 0 <= self.model.feature_build_delay_seconds <= 300 or not 0 < self.model.iem_requests_per_second <= 0.5:
            raise ValueError("feature_build_delay_seconds in [0, 300], iem_requests_per_second in (0, 0.5]")
        if 17 in s.entry_local_hours or 17 not in s.excluded_entry_local_hours:
            raise ValueError("17:00 local must be excluded from entries")
        if tuple(s.components) != ("A",):
            raise ValueError("Component A only (B and C off)")
        if a.max_event_loss_cents != 300 or a.order_size != 1 or a.max_bracket_contracts != 3 or a.portfolio_cap_cents != 1200:
            raise ValueError("Component A caps are frozen at $3.00 / event, 1 contract / order, 3 / bracket side, $12.00")
        if tuple(e.cancel_window_minutes) != (51, 52, 53, 54, 55, 56) or e.maker_fee_rate != 0.0:
            raise ValueError("cancel window :51-:56 and maker fee 0")
        if tuple(self.telemetry.markout_horizons_seconds) != (60, 300, 900):
            raise ValueError("markouts at 1, 5 and 15 minutes")
        r = self.recording
        if r.levels_per_side < 1 or not 0 < r.min_free_gb_any < r.min_free_gb_levels:
            raise ValueError("recording: at least one level per side and 0 < min_free_gb_any < min_free_gb_levels")
        if self.risk.max_book_age_seconds <= 0:
            raise ValueError("max_book_age_seconds must be positive")
        for v in self.storage.model_dump().values():
            check_storage_value(v)  # resolved again (symlinks followed) by assert_challenger_path at run time
        return self


def _check_rel_parts(parts: tuple[str, ...], shown) -> None:
    if parts[:1] == (BASELINE_DIR,) or parts == (BASELINE_LOG,):
        raise ValueError(f"refusing the baseline daemon's storage: {shown}")
    if parts[:1] != (CHALLENGER_DIR,) or len(parts) < 2:
        raise ValueError(f"challenger storage must be under {CHALLENGER_DIR}/: {shown}")


def check_storage_value(path: str) -> None:
    """Lexical check of a configured storage path: relative, no traversal, under ``shadow_l2_m3_compA/``."""
    p = Path(path)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"storage paths are relative to the data root, without '..': {path}")
    if p.name in FORBIDDEN_STORE_NAMES:
        raise ValueError(f"refusing a research store: {path}")
    _check_rel_parts(tuple(x for x in p.parts if x != "."), path)


def assert_challenger_path(path: str | Path, root: Path | None = None) -> Path:
    """Resolve ``path`` (relative to the data root, symlinks followed) and refuse anything outside
    ``<root>/shadow_l2_m3_compA/``.

    The baseline daemon's directory ``<root>/shadow_l2/`` and its log ``<root>/shadow_l2.log`` are refused
    explicitly (component-wise, so ``shadow_l2_m3_compA`` is never mistaken for ``shadow_l2``), as is any research
    store by file name, wherever it is."""
    root_r = (root or data_root()).resolve()
    p = Path(path)
    if p.name in FORBIDDEN_STORE_NAMES:
        raise ValueError(f"refusing a research store: {p}")
    if ".." in p.parts:
        raise ValueError(f"no parent traversal in challenger paths: {p}")
    full = (p if p.is_absolute() else root_r / p).resolve()
    if not full.is_relative_to(root_r):
        raise ValueError(f"challenger storage must live under the data root {root_r}: {p}")
    _check_rel_parts(full.relative_to(root_r).parts, p)
    return full


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidate_amm_config() -> dict:
    """The pre-registered Component A ``amm_config`` of release candidate v1.2-a."""
    return json.loads(CANDIDATE_PREREG.read_text())["execution"]["amm_config"]


def load_challenger(path: str | Path = CONFIG_PATH, *, repo: Path = REPO) -> tuple[ChallengerConfig, str]:
    """Parse and validate the frozen challenger config; returns (config, sha256 of the config file)."""
    raw = Path(path).read_bytes()
    cfg = ChallengerConfig.model_validate(json.loads(raw))
    m3 = repo / cfg.model.m3_frozen_config
    if file_sha256(m3) != cfg.model.m3_frozen_config_sha256:
        raise ValueError(f"{cfg.model.m3_frozen_config} hash does not match the recorded reference")
    base_path = repo / cfg.comparison.baseline_config
    if file_sha256(base_path) != cfg.comparison.baseline_config_sha256:
        raise ValueError(f"{cfg.comparison.baseline_config} hash does not match the recorded baseline")
    base = json.loads(base_path.read_text())
    # apples to apples: everything that decides what the daemon sees and when is the baseline's frozen value
    same = {"universe": base["universe"], "execution": base["execution"], "telemetry": base["telemetry"],
            "polling": base["polling"], "recording": base["recording"]}
    for k, v in same.items():
        mine = json.loads(getattr(cfg, k).model_dump_json())
        if k == "polling":  # both daemons share one IP: the challenger may pace slower, never faster
            if not 0 < mine["max_requests_per_second"] <= v["max_requests_per_second"]:
                raise ValueError("the challenger may not poll faster than the baseline")
            mine = {**mine, "max_requests_per_second": v["max_requests_per_second"]}
        if mine != v:
            raise ValueError(f"{k} differs from the baseline M4 shadow's frozen {k}")
    bs = base["strategy"]
    if (tuple(cfg.strategy.entry_local_hours), tuple(cfg.strategy.excluded_entry_local_hours), cfg.strategy.rest_minutes) != \
            (tuple(bs["entry_local_hours"]), tuple(bs["excluded_entry_local_hours"]), bs["rest_minutes"]):
        raise ValueError("anchors / exclusions / rest window differ from the baseline")
    amm = cfg.strategy.amm.model_dump()
    pre = candidate_amm_config()
    pre_cmp = {k: pre[k] for k in amm if k in pre}
    pre_cmp["portfolio_cap_cents"] = pre["portfolio_cap_cents"]
    if {k: amm[k] for k in pre_cmp} != pre_cmp:
        raise ValueError("Component A parameters differ from the release-candidate pre-registration")
    return cfg, hashlib.sha256(raw).hexdigest()


def baseline_paths(root: Path | None = None) -> dict[str, Path]:
    """The baseline daemon's storage (never opened for writing here; used only to prove disjointness)."""
    root = (root or data_root()).resolve()
    base = json.loads(BASELINE_CONFIG_PATH.read_text())["storage"]
    return {k: (root / Path(v).relative_to("data")).resolve() for k, v in base.items()}
