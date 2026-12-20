"""Guard unlocks for the one-shot spatial out-of-sample runs.

Two frozen specifications, each with its own scope:

* ``scope()``: ``configs/spatial_oos_phl_lax_frozen.json`` (scored 2026-12-20). Admits exactly KPHL / KXHIGHPHIL / PHI
  and KLAX / KXHIGHLAX / LOX.
* ``scope17()``: ``configs/spatial_oos_17_cities_frozen.json`` + ``research/specs/oos_17_cities_spec.md``. Admits
  exactly the 17 unseen ``KXHIGHT*`` series and their ASOS stations (no forecast office: the AFD group is not an
  input of the frozen model).

The development guards (``sports.v11.guard``, ``sports.v12.guard``, ``sports.v2.guard``) ask ``station_ok`` /
``series_ok`` / ``ticker_ok`` / ``wfo_ok`` whether a spatial name is admitted. They answer ``True`` only inside a
scope, which re-hashes its frozen file(s) and refuses to open if they changed. Outside every scope the guards refuse
the spatial names exactly as before (the pure Z3-verified predicates are not touched). Only the exact names of the
open scope(s) are admitted. Each scope also adds its series -> station pairs to ``sports.v2.config.SERIES_STATION``
(the fill simulator maps tickers to stations through it) and removes them on exit.

Nothing here touches dates: the development guards keep refusing every date after 2026-08-20. The 17-city run never
passes its out-of-sample rows through a research date guard; it uses the live challenger's feature path, which has
no date guard, and asserts its own window explicitly (``sports.spatial17.config``).
"""

from __future__ import annotations

import contextlib
import hashlib
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

# ---------------------------------------------------------------- PHL / LAX (scored; kept as it was unlocked)
CONFIG_PATH = REPO / "configs" / "spatial_oos_phl_lax_frozen.json"
CONFIG_SHA256 = "74809cbab00db1a33b4ac9f2a9dbc898c24af8a30976a5286f178cd65005a8e7"
STATIONS: tuple[str, ...] = ("KLAX", "KPHL")
SERIES: tuple[str, ...] = ("KXHIGHLAX", "KXHIGHPHIL")
SERIES_STATION: dict[str, str] = {"KXHIGHPHIL": "KPHL", "KXHIGHLAX": "KLAX"}
WFO: dict[str, str] = {"KPHL": "PHI", "KLAX": "LOX"}

# ---------------------------------------------------------------- 17 unseen cities (pre-registered 03aaa04)
CONFIG17_PATH = REPO / "configs" / "spatial_oos_17_cities_frozen.json"
CONFIG17_SHA256 = "e084f23c000d736c37eba3b47a692b7bfb4b811741b9c2cd4731fb16209bc5d1"
SPEC17_PATH = REPO / "research" / "specs" / "oos_17_cities_spec.md"
SPEC17_SHA256 = "a46008d7f5847e26c7cd2c5f42fb3bf2255c9431f7afb6e0d6d06e3355dc95c2"
SERIES_STATION17: dict[str, str] = {
    "KXHIGHTLV": "KLAS", "KXHIGHTSAN": "KSAN", "KXHIGHTATL": "KATL", "KXHIGHTHOU": "KHOU", "KXHIGHTPHX": "KPHX",
    "KXHIGHTNOLA": "KMSY", "KXHIGHTSDF": "KSDF", "KXHIGHTSEA": "KSEA", "KXHIGHTBOS": "KBOS", "KXHIGHTOKC": "KOKC",
    "KXHIGHTDAL": "KDFW", "KXHIGHTDC": "KDCA", "KXHIGHTSATX": "KSAT", "KXHIGHTTTN": "KTTN", "KXHIGHTMIN": "KMSP",
    "KXHIGHTSFO": "KSFO", "KXHIGHTEWR": "KEWR",
}
STATIONS17: tuple[str, ...] = tuple(sorted(SERIES_STATION17.values()))
SERIES17: tuple[str, ...] = tuple(sorted(SERIES_STATION17))


@dataclass(frozen=True)
class _Scope:
    name: str
    files: tuple[tuple[Path, str], ...]
    stations: tuple[str, ...]
    series: tuple[str, ...]
    series_station: dict
    wfos: tuple[str, ...]


_SCOPES = {
    "phl_lax": _Scope("phl_lax", ((CONFIG_PATH, CONFIG_SHA256),), STATIONS, SERIES, SERIES_STATION,
                      tuple(WFO.values())),
    "oos17": _Scope("oos17", ((CONFIG17_PATH, CONFIG17_SHA256), (SPEC17_PATH, SPEC17_SHA256)), STATIONS17, SERIES17,
                    SERIES_STATION17, ()),
}
_STATE: dict[str, int] = {k: 0 for k in _SCOPES}


class UnlockRefused(AssertionError):
    """A frozen specification changed after the unlock, so its spatial names stay refused."""


def config_sha256(path: Path = CONFIG_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def active(name: str | None = None) -> bool:
    """Is any scope open (or the named one)?"""
    if name is not None:
        return _STATE[name] > 0
    return any(v > 0 for v in _STATE.values())


def _open() -> list[_Scope]:
    return [s for k, s in _SCOPES.items() if _STATE[k] > 0]


def active_stations() -> tuple[str, ...]:
    return tuple(x for s in _open() for x in s.stations)


def active_series() -> tuple[str, ...]:
    return tuple(x for s in _open() for x in s.series)


def station_ok(station) -> bool:
    return str(station).upper() in active_stations()


def series_ok(series) -> bool:
    return str(series).upper() in active_series()


def ticker_ok(ticker) -> bool:
    return str(ticker).split("-", 1)[0] in active_series()


def wfo_ok(wfo) -> bool:
    w = str(wfo).upper()
    w = w[3:] if w.startswith("AFD") else w
    return any(w in s.wfos for s in _open())


@contextlib.contextmanager
def _enter(sc: _Scope, files: tuple[tuple[Path, str], ...]):
    for path, want in files:
        got = config_sha256(path)
        if got != want:
            raise UnlockRefused(f"{path}: sha256 {got} != unlocked {want}")
    from sports.v2 import config as v2c

    added = [k for k in sc.series_station if k not in v2c.SERIES_STATION]
    for k in added:
        v2c.SERIES_STATION[k] = sc.series_station[k]
    _STATE[sc.name] += 1
    try:
        yield
    finally:
        _STATE[sc.name] -= 1
        if _STATE[sc.name] == 0:
            for k in added:
                v2c.SERIES_STATION.pop(k, None)


@contextlib.contextmanager
def scope(path: Path = CONFIG_PATH):
    """Admit the two PHL / LAX stations / series to the development guards for the duration of the block."""
    sc = _SCOPES["phl_lax"]
    with _enter(sc, ((Path(path), CONFIG_SHA256),)):
        yield


@contextlib.contextmanager
def scope17(config: Path = CONFIG17_PATH, spec: Path = SPEC17_PATH):
    """Admit the 17 unseen stations / series (and nothing else) for the duration of the block."""
    sc = _SCOPES["oos17"]
    with _enter(sc, ((Path(config), CONFIG17_SHA256), (Path(spec), SPEC17_SHA256))):
        yield
