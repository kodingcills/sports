"""Development / spatial / holdout / read-only guards for Challenger v2.

* Dates: a climate date is allowed only if ``DEV_START <= d <= DEV_END`` (2026-08-20); a timestamp only if
  ``<= DEV_DATA_CUTOFF_UTC`` (2026-08-21 04:00 UTC).
* Cities: only the five development series / stations. ``KXHIGHPHIL`` / ``KXHIGHLAX`` (and KPHL / KLAX) are
  refused by name.
* Files: any path whose name contains ``holdout`` (or the ledger) is refused before it is opened.
* Stores: ``open_store_read_only`` is the only way this package opens DuckDB, always ``read_only=True``.
* Orders: ``PaperGateway`` is the only order sink; it records intents in memory and has no network code.
  ``LIVE_TRADING_ENABLED`` is a module constant ``False`` and ``PaperGateway.submit`` refuses any intent
  flagged live.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .config import (DEV_DATA_CUTOFF_UTC, DEV_END, DEV_SERIES, DEV_START, DEV_STATIONS, FORBIDDEN_SERIES,
                     FORBIDDEN_STATIONS)

LIVE_TRADING_ENABLED = False
FORBIDDEN_FILE_NAMES = ("m3_holdout.json", "m3_holdout.log", "holdout_ledger.json")
DEV_END_ORDINAL = DEV_END.toordinal()
DEV_START_ORDINAL = DEV_START.toordinal()


class DevGuardViolation(AssertionError):
    """A holdout date, a holdout file, a forbidden city or a write path was touched."""


class LiveOrderRefused(RuntimeError):
    """Paper mode: a live order intent was submitted."""


# ---------------------------------------------------------------- dates
def date_ordinal_allowed(ordinal: int) -> bool:
    """Pure predicate on proleptic ordinals (used by the Z3 proof): DEV_START <= d <= DEV_END."""
    return DEV_START_ORDINAL <= ordinal <= DEV_END_ORDINAL


def assert_dev_date(d: dt.date) -> dt.date:
    if not date_ordinal_allowed(d.toordinal()):
        raise DevGuardViolation(f"climate date {d} outside development window {DEV_START}..{DEV_END}")
    return d


def assert_frame_dates(df: pd.DataFrame, col: str = "climate_date", name: str = "frame") -> tuple:
    if df.empty:
        raise DevGuardViolation(f"{name}: empty, cannot verify dates")
    d = pd.to_datetime(df[col]).dt.date
    lo, hi = d.min(), d.max()
    if hi > DEV_END:
        raise DevGuardViolation(f"{name}: climate date {hi} > {DEV_END}")
    if lo < DEV_START:
        raise DevGuardViolation(f"{name}: climate date {lo} < {DEV_START}")
    return lo, hi


def assert_frame_ts(df: pd.DataFrame, col: str, name: str = "frame") -> tuple:
    if df.empty:
        return None, None
    ts = pd.to_datetime(df[col])
    if ts.max() > pd.Timestamp(DEV_DATA_CUTOFF_UTC):
        raise DevGuardViolation(f"{name}: {col} {ts.max()} > development cutoff {DEV_DATA_CUTOFF_UTC}")
    return ts.min(), ts.max()


# ---------------------------------------------------------------- cities
def series_of(ticker: str) -> str:
    return str(ticker).split("-", 1)[0]


def series_allowed(series: str) -> bool:
    return series in DEV_SERIES and series not in FORBIDDEN_SERIES


def ticker_allowed(ticker: str) -> bool:
    return series_allowed(series_of(ticker))


def station_allowed(station: str) -> bool:
    return station in DEV_STATIONS and station not in FORBIDDEN_STATIONS


def assert_frame_cities(df: pd.DataFrame, name: str = "frame") -> None:
    cols = [c for c in ("market_ticker", "event_ticker") if c in df.columns]
    for c in cols:
        bad = sorted({t for t in df[c].astype(str).unique() if not ticker_allowed(t)})
        if bad:
            raise DevGuardViolation(f"{name}: non-development tickers {bad[:5]}")
    if "station_id" in df.columns:
        bad = sorted({s for s in df["station_id"].astype(str).unique() if not station_allowed(s)})
        if bad:
            raise DevGuardViolation(f"{name}: non-development stations {bad}")


# ---------------------------------------------------------------- files / stores
def assert_not_holdout_path(path: str | Path) -> Path:
    p = Path(path)
    if p.name in FORBIDDEN_FILE_NAMES or "holdout" in str(p).lower():
        raise DevGuardViolation(f"refusing to open holdout artifact {p}")
    return p


def open_store_read_only(path: str | Path):
    """The only DuckDB open in this package: read-only, never the shadow store."""
    import duckdb

    p = assert_not_holdout_path(path)
    if "shadow" in p.name.lower():
        raise DevGuardViolation(f"refusing to open the live shadow store {p}")
    return duckdb.connect(str(p), read_only=True)


# ---------------------------------------------------------------- orders
@dataclass(frozen=True)
class OrderIntent:
    client_order_id: str
    market_ticker: str
    side: int            # +1 YES bid, -1 NO bid
    price_cents: int     # YES price of the resting order
    size: int
    post_only: bool = True
    live: bool = False


@dataclass
class PaperGateway:
    """Records order intents; never sends anything anywhere."""

    log: list = field(default_factory=list)
    seen: set = field(default_factory=set)

    def submit(self, intent: OrderIntent) -> bool:
        if intent.live or LIVE_TRADING_ENABLED:
            raise LiveOrderRefused(f"paper mode: live intent {intent.client_order_id} refused")
        if not intent.post_only:
            raise LiveOrderRefused("v2 never takes: non post-only intent refused")
        if not ticker_allowed(intent.market_ticker):
            raise DevGuardViolation(f"non-development market {intent.market_ticker}")
        if intent.client_order_id in self.seen:  # idempotent: a duplicate client order id is a no-op
            return False
        self.seen.add(intent.client_order_id)
        self.log.append(intent)
        return True
