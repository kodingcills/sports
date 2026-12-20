"""Challenger v2 frozen configuration (development only).

Settlement source priority (Kalshi ``GLOBALTEMPERATURE`` contract terms, current revision): the contract
settles on the **first official non-preliminary report** from, in order of priority,

    1. The Weather Company (TWC)  -- listed FIRST in the current terms
    2. National Weather Service (NWS) -- Daily Climate Report (CLI) / Daily Summary Message (DSM)

``SETTLEMENT_SOURCE_PRIORITY`` records that order. The toxicity schedule therefore treats the TWC daily-summary
publication window as a settlement-information window ahead of the NWS CLI / DSM windows. The development
store holds no archived TWC publication timestamps, so the backtest can only model the NWS windows (DSM
intermediate / final issuances and the CLI release) from ``dsm_reports`` / ``cli_reports``; the TWC window is
a configured live-only window (``TWC_WINDOW_LOCAL``) and is reported as not back-tested.

Fees: every ``KXHIGH*`` / ``KXLOW*`` series has a 0% maker fee (quadratic taker fee multiplier x1, MECNET
6-bracket mutually exclusive events), so passive fills pay no fee. Taker combinatorial arbitrage closes in a
~10 ms median window, so v2 never takes: every order is ``post_only`` and cross-bracket incoherence is captured
passively through the resting quotes.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

# ---------------------------------------------------------------- universe / holdout
DEV_SERIES: tuple[str, ...] = ("KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA", "KXHIGHAUS", "KXHIGHDEN")
DEV_STATIONS: tuple[str, ...] = ("KNYC", "KMDW", "KMIA", "KAUS", "KDEN")
SERIES_STATION = dict(zip(DEV_SERIES, DEV_STATIONS))
FORBIDDEN_SERIES: tuple[str, ...] = ("KXHIGHPHIL", "KXHIGHLAX")
FORBIDDEN_STATIONS: tuple[str, ...] = ("KPHL", "KLAX")
DEV_START = dt.date(2025, 5, 16)
DEV_END = dt.date(2026, 8, 20)
DEV_DATA_CUTOFF_UTC = dt.datetime(2026, 8, 21, 4, 0)  # naive UTC, as stored

# ---------------------------------------------------------------- settlement
SETTLEMENT_SOURCE_PRIORITY: tuple[str, ...] = ("TWC", "NWS")  # first official non-preliminary report wins
TWC_WINDOW_LOCAL: tuple[int, int] = (0, 90)  # minutes after local midnight; live-only, no archived timestamps

# ---------------------------------------------------------------- grid
TICK_CENTS = 1
MIN_PRICE_CENTS = 1
MAX_PRICE_CENTS = 99
N_BRACKETS = 6
TRIALS_BEFORE_V2 = 1325


@dataclass(frozen=True)
class AMMConfig:
    """Logit market maker. Prices in dollars; spreads / premia in dollars."""

    gamma: float = 0.02          # inventory aversion: logits shift by -gamma * J(p) q (q in contracts)
    half_spread_base: float = 0.01   # c0: constant part of the half-spread
    half_spread_var: float = 0.04    # c1: scales p(1 - p) (0.25 at p = 0.5 -> +1c)
    min_edge: float = 0.02       # an order is posted only if model value - price >= min_edge (M3 theta)
    improve_ticks: int = 1       # at most this many ticks inside the touch (queue priority), never crossing
    max_depth_ticks: int = 3     # at most this many ticks behind the touch
    prob_floor: float = 1e-6     # reservation prices live in [floor, 1 - (n-1) floor]
    logit_clip: float = 30.0     # softmax coordinates clipped to [-clip, clip] before exp
    order_size: int = 1          # contracts per order (apples-to-apples with the M3 1-contract maker)
    max_bracket_contracts: int = 3   # |net YES position| per bracket
    max_event_loss_cents: int = 300  # worst-case settlement loss per event (held + resting), cents
    max_city_day_loss_cents: int = 600  # worst-case loss summed over a city's events of one climate date
    two_sided: bool = True       # quote both sides of a bracket when each clears min_edge
    use_jacobian: bool = True    # (a) correlated inventory skew
    use_simplex_skew: bool = True    # (b) passive mispricing skew
    simplex_kappa: float = 1.0   # weight of the projection signal (price units)
    use_router: bool = True      # (b) synthetic-side router
    projection: str = "kl"       # "kl" or "euclid"


@dataclass(frozen=True)
class ToxicityConfig:
    """Toxicity schedule (minutes are clock minutes; windows are inclusive of their start, exclusive of end+1)."""

    metar_start_minute: int = 51
    metar_end_minute: int = 56            # :51:00 - :56:59 (spec)
    receipt_lag_ext_min: int = 2          # extension for delayed receipt: -> :58:59
    synoptic_hours_utc: tuple[int, ...] = (5, 11, 17, 23)  # 6-hour max/min groups 1sxxx / 2sxxx at hh:51Z
    synoptic_pre_min: int = 6             # pull from hh:45:00
    synoptic_post_min: int = 6            # through (hh+1):05:59
    speci_pull_min: int = 8               # pull for 8 minutes after a SPECI observation time
    settlement_pull_min: int = 5          # +- around DSM / CLI issuance
    use_speci: bool = True
    use_synoptic: bool = True
    use_settlement: bool = True
    regime_gating: bool = True            # walk-forward markout gating per (local hour, zone) bucket
    gate_min_fills: int = 40              # bucket needs this many prior fills before it can be gated
    gate_lookback_days: int = 90
    gate_embargo_days: int = 2            # settlement-based markouts are used only 2+ days later
    gate_threshold_cents: float = 0.0     # gate when trailing mean net per fill < threshold
    toxicity_premium: bool = True         # add trailing adverse selection (>= 0) to the half-spread
    premium_weight: float = 0.5
    hours: tuple[int, ...] = (6, 10, 14, 17)  # 17:00 re-admitted; the gate decides from trailing markouts


@dataclass(frozen=True)
class RateLimitConfig:
    write_tokens: int = 10        # write budget per refill period
    max_live_orders: int = 6      # never more resting orders than this (the cancel reserve covers them all)


@dataclass(frozen=True)
class V2Config:
    amm: AMMConfig = field(default_factory=AMMConfig)
    tox: ToxicityConfig = field(default_factory=ToxicityConfig)
    rl: RateLimitConfig = field(default_factory=RateLimitConfig)
    window_min: int = 60          # rest window after the anchor (as M3)
    name: str = "v2_full"
