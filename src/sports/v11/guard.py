"""Hard development-window guard for every Challenger v1.1 ingestion, feature fit, selection and benchmark.

* Dates: climate dates must be <= ``DEV_END`` (2026-08-20) and timestamps <= ``DEV_DATA_CUTOFF``
  (2026-08-21 04:00 UTC, before the 2026-08-21 LST day starts at any development station). The burned
  holdout 2026-08-21 .. 2026-12-18 is never requested, read or scored.
* Places: only the five development stations and their NWS forecast offices. The spatial out-of-sample
  set (Philadelphia ``KXHIGHPHIL`` / KPHL / WFO PHI and Los Angeles ``KXHIGHLAX`` / KLAX / WFO LOX) is
  refused by name, so no request, feature or descriptor can touch it.
* Spatial unlock: ``sports.spatial.unlock.scope()`` (the one-shot spatial out-of-sample run of
  ``configs/spatial_oos_phl_lax_frozen.json``) admits exactly KPHL / KXHIGHPHIL / PHI and KLAX / KXHIGHLAX / LOX;
  outside that scope they are refused as above.
* Files: holdout artifacts (``data/m3_holdout.json``, ``data/holdout_ledger.json`` or any name containing
  ``holdout``) are refused.

The checks raise ``DevGuardViolation`` (a ``holdout.HoldoutViolation``), never warn.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

from sports.backtest import holdout
from sports.spatial import unlock

UTC = dt.timezone.utc
DEV_END: dt.date = holdout.DEV_END  # 2026-08-20
DEV_DATA_CUTOFF: dt.datetime = holdout.DEV_DATA_CUTOFF  # 2026-08-21 04:00 UTC
DATA_START = dt.date(2024, 12, 19)
SCORE_START = dt.date(2025, 5, 16)  # first scored development date (M3 stack start)
DEV_STATIONS = ("KAUS", "KDEN", "KMDW", "KMIA", "KNYC")
DEV_SERIES = ("KXHIGHAUS", "KXHIGHDEN", "KXHIGHCHI", "KXHIGHMIA", "KXHIGHNY")
# NWS forecast office of each development station (Area Forecast Discussion PIL = AFD + office)
DEV_WFO = {"KNYC": "OKX", "KMDW": "LOT", "KMIA": "MFL", "KAUS": "EWX", "KDEN": "BOU"}
FORBIDDEN_SERIES = frozenset({"KXHIGHPHIL", "KXHIGHLAX", "KXLOWTPHIL", "KXLOWTLAX", "KXLOWPHIL", "KXLOWLAX"})
FORBIDDEN_STATIONS = frozenset({"KPHL", "PHL", "KLAX", "LAX"})
FORBIDDEN_WFOS = frozenset({"PHI", "LOX"})
FORBIDDEN_FILE_NAMES = ("m3_holdout.json", "m3_holdout.log", "holdout_ledger.json")


class DevGuardViolation(holdout.HoldoutViolation):
    """Challenger v1.1 code tried to touch a holdout date, a spatial-holdout city or a holdout file."""


def _date(d) -> dt.date:
    if isinstance(d, dt.datetime):
        return d.date()
    if isinstance(d, dt.date):
        return d
    return pd.Timestamp(d).date()


def _naive_utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


def assert_dev_date(d, what: str = "date") -> dt.date:
    x = _date(d)
    if x > DEV_END:
        raise DevGuardViolation(f"{what} {x} is after the development end {DEV_END}")
    return x


def assert_dev_range(start, end, what: str = "range") -> tuple[dt.date, dt.date]:
    """A request / fit / benchmark window must end on or before ``DEV_END``."""
    a, b = _date(start), _date(end)
    if a > b:
        raise DevGuardViolation(f"{what}: start {a} after end {b}")
    assert_dev_date(b, f"{what} end")
    return a, b


def assert_dev_ts(ts, what: str = "timestamp") -> pd.Timestamp:
    t = _naive_utc(ts)
    if t > pd.Timestamp(DEV_DATA_CUTOFF.replace(tzinfo=None)):
        raise DevGuardViolation(f"{what} {t} is after the development data cutoff {DEV_DATA_CUTOFF}")
    return t


def assert_frame_dates(df: pd.DataFrame, col: str = "climate_date", name: str = "frame") -> tuple:
    """``max(df[col]) <= DEV_END``; refuses an empty frame (a vacuous check proves nothing)."""
    if df is None or len(df) == 0:
        raise DevGuardViolation(f"{name}: empty, cannot verify its dates")
    d = pd.to_datetime(df[col])
    lo, hi = d.min().date(), d.max().date()
    if hi > DEV_END:
        raise DevGuardViolation(f"{name}: max({col}) = {hi} > development end {DEV_END}")
    return lo, hi


def assert_frame_ts(df: pd.DataFrame, col: str, name: str = "frame") -> tuple:
    if df is None or len(df) == 0:
        raise DevGuardViolation(f"{name}: empty, cannot verify its timestamps")
    t = pd.to_datetime(df[col])
    if t.dt.tz is not None:
        t = t.dt.tz_convert("UTC").dt.tz_localize(None)
    if t.max() > pd.Timestamp(DEV_DATA_CUTOFF.replace(tzinfo=None)):
        raise DevGuardViolation(f"{name}: max({col}) = {t.max()} > development cutoff {DEV_DATA_CUTOFF}")
    return t.min(), t.max()


def stations_in_scope() -> tuple[str, ...]:
    """The development stations, plus KPHL / KLAX inside ``sports.spatial.unlock.scope()`` only."""
    return DEV_STATIONS + (unlock.STATIONS if unlock.active() else ())


def series_in_scope() -> tuple[str, ...]:
    return DEV_SERIES + (unlock.SERIES if unlock.active() else ())


def assert_station(station: str) -> str:
    s = str(station).upper()
    if unlock.station_ok(s):
        return s
    if s in FORBIDDEN_STATIONS or s not in DEV_STATIONS:
        raise DevGuardViolation(f"station {station!r} is not a development station {DEV_STATIONS}")
    return s


def assert_series(series: str) -> str:
    s = str(series).upper()
    if unlock.series_ok(s):
        return s
    if s in FORBIDDEN_SERIES or s not in DEV_SERIES:
        raise DevGuardViolation(f"series {series!r} is not a development series {DEV_SERIES}")
    return s


def assert_wfo(wfo: str) -> str:
    w = str(wfo).upper()
    if w.startswith("AFD"):
        w = w[3:]
    if unlock.wfo_ok(w):
        return w
    if w in FORBIDDEN_WFOS or w not in DEV_WFO.values():
        raise DevGuardViolation(f"forecast office {wfo!r} is not a development office {sorted(DEV_WFO.values())}")
    return w


def assert_frame_stations(df: pd.DataFrame, col: str = "station_id", name: str = "frame") -> None:
    bad = sorted(set(df[col].astype(str).str.upper()) - set(stations_in_scope()))
    if bad:
        raise DevGuardViolation(f"{name}: non-development stations {bad}")


def assert_path(p) -> Path:
    path = Path(p)
    if path.name in FORBIDDEN_FILE_NAMES or "holdout" in path.name.lower():
        raise DevGuardViolation(f"refusing to open holdout artifact {path}")
    return path


def assert_dev_store(con) -> dict:
    """Re-check an in-memory development store: holdout.assert_dev_store + stations + v1.1 tables."""
    out = holdout.assert_dev_store(con)
    tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    for t in ("asos_observations", "nwp_point_forecasts", "cli_reports", "dsm_reports", "decision_snapshots"):
        if t in tables:
            st = [r[0] for r in con.execute(f"SELECT DISTINCT station_id FROM {t}").fetchall()]
            bad = sorted(set(st) - set(stations_in_scope()))
            if bad:
                raise DevGuardViolation(f"{t} holds non-development stations {bad}")
    if "kalshi_markets" in tables:
        ser = [r[0] for r in con.execute("SELECT DISTINCT series_ticker FROM kalshi_markets").fetchall()]
        bad = sorted(set(ser) - set(series_in_scope()))
        if bad:
            raise DevGuardViolation(f"kalshi_markets holds non-development series {bad}")
    if "afd_products" in tables:
        mx = con.execute("SELECT max(available_at_ts) FROM afd_products").fetchone()[0]
        if mx is not None:
            assert_dev_ts(mx, "afd_products.available_at_ts")
        w = [r[0] for r in con.execute("SELECT DISTINCT wfo FROM afd_products").fetchall()]
        for x in w:
            assert_wfo(x)
        out["afd_products"] = str(mx)
    return out
