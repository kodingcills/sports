"""Toxicity schedule: when resting quotes must be pulled.

Windows (all times UTC; the five development stations sit on whole-hour offsets, so clock minutes agree):

* **METAR**: routine hourly reports at hh:51; quotes are pulled hh:51:00 - hh:56:59 (spec) plus a configurable
  receipt-lag extension (default +2 min -> hh:58:59).
* **Synoptic 6-hour groups**: the 05/11/17/23:51Z METARs carry the 6-hour max / min groups (``1sxxx`` /
  ``2sxxx``), which can move the running daily maximum; the pull widens to hh:45:00 - (hh+1):05:59.
* **SPECI**: an unscheduled special report pulls quotes for ``speci_pull_min`` minutes from its observation
  time (station specific).
* **Settlement information**: NWS DSM (intermediate and final) and CLI issuances pull quotes for
  +- ``settlement_pull_min`` minutes. Settlement source priority is TWC first, then NWS (``config``): the TWC
  window is live-only (no archived publication timestamps), so the backtest models the NWS windows only.
* **Markout regime gating**: (local hour x price zone) buckets whose trailing settlement markout per fill is
  negative are not quoted (walk-forward, embargoed; see ``backtest``). This replaces the blanket 17:00 exclusion.

1-minute candles: a candle ending at ``T`` holds the prints of ``(T - 1 min, T]``; it is ignored when that
minute lies inside a pull window.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd

from .config import ToxicityConfig


@dataclass(frozen=True)
class Window:
    start: dt.datetime
    end: dt.datetime  # inclusive end (to the minute: hh:mm:59)
    reason: str


def metar_window(ts: dt.datetime, cfg: ToxicityConfig) -> bool:
    m = ts.minute
    return cfg.metar_start_minute <= m <= cfg.metar_end_minute + cfg.receipt_lag_ext_min


def synoptic_window(ts: dt.datetime, cfg: ToxicityConfig) -> bool:
    if not cfg.use_synoptic:
        return False
    h, m = ts.hour, ts.minute
    if h in cfg.synoptic_hours_utc and m >= cfg.metar_start_minute - cfg.synoptic_pre_min:
        return True
    prev = (h - 1) % 24
    return prev in cfg.synoptic_hours_utc and m <= cfg.synoptic_post_min - 1


def in_event_window(ts: dt.datetime, windows) -> str | None:
    for w in windows:
        if w.start <= ts <= w.end:
            return w.reason
    return None


def toxic_reason(ts: dt.datetime, cfg: ToxicityConfig, windows=()) -> str | None:
    """Why quotes must be pulled at ``ts`` (None = quoting allowed by the clock schedule)."""
    if metar_window(ts, cfg):
        return "metar"
    if synoptic_window(ts, cfg):
        return "synoptic"
    return in_event_window(ts, windows)


def event_windows(speci: pd.DataFrame | None, settle: pd.DataFrame | None, cfg: ToxicityConfig) -> pd.DataFrame:
    """Station-specific pull windows ``(station_id, start, end, reason)``."""
    rows = []
    if cfg.use_speci and speci is not None and len(speci):
        s = pd.to_datetime(speci["obs_ts"])
        rows.append(pd.DataFrame({"station_id": speci["station_id"].to_numpy(), "start": s,
                                  "end": s + pd.Timedelta(minutes=cfg.speci_pull_min) - pd.Timedelta(seconds=1),
                                  "reason": "speci"}))
    if cfg.use_settlement and settle is not None and len(settle):
        t = pd.to_datetime(settle["issued_at_ts"])
        d = pd.Timedelta(minutes=cfg.settlement_pull_min)
        rows.append(pd.DataFrame({"station_id": settle["station_id"].to_numpy(), "start": t - d, "end": t + d,
                                  "reason": settle.get("kind", pd.Series(["settlement"] * len(settle))).to_numpy()}))
    if not rows:
        return pd.DataFrame(columns=["station_id", "start", "end", "reason"])
    return pd.concat(rows, ignore_index=True)


def candle_pull_sql(cfg: ToxicityConfig | None, end_col: str = "c.end_period_ts") -> str:
    """SQL predicate (DuckDB) true when a 1-minute candle's print minute is inside a clock pull window.

    ``cfg is None`` reproduces the M3 development simulator exactly (candle end minutes 52-56)."""
    if cfg is None:
        return f"minute({end_col}) IN (52, 53, 54, 55, 56)"
    t = f"({end_col} - INTERVAL 1 MINUTE)"
    lo, hi = cfg.metar_start_minute, cfg.metar_end_minute + cfg.receipt_lag_ext_min
    parts = [f"minute({t}) BETWEEN {lo} AND {hi}"]
    if cfg.use_synoptic:
        hs = ", ".join(str(h) for h in cfg.synoptic_hours_utc)
        hs1 = ", ".join(str((h + 1) % 24) for h in cfg.synoptic_hours_utc)
        parts.append(f"(hour({t}) IN ({hs}) AND minute({t}) >= {lo - cfg.synoptic_pre_min})")
        parts.append(f"(hour({t}) IN ({hs1}) AND minute({t}) <= {cfg.synoptic_post_min - 1})")
    return "(" + " OR ".join(parts) + ")"
