"""Guard unlock for the one-shot spatial out-of-sample run (``configs/spatial_oos_phl_lax_frozen.json``).

The frozen specification requires one guard-unlock commit that admits KPHL / KXHIGHPHIL and KLAX / KXHIGHLAX to the
development guards *for this run only*, changes no model, feature, threshold, fill-model or execution parameter, and
records the sha256 of the frozen file. This module is that unlock:

* ``CONFIG_SHA256`` is the sha256 of the frozen file at the time of the unlock.
* The development guards (``sports.v11.guard``, ``sports.v12.guard``, ``sports.v2.guard``) ask ``station_ok`` /
  ``series_ok`` / ``ticker_ok`` / ``wfo_ok`` whether a spatial name is admitted. They answer ``True`` only inside
  ``scope()``, which re-hashes the frozen file and refuses to open if it changed. Outside ``scope()`` every guard
  refuses the spatial names exactly as before (the pure Z3-verified predicates are not touched at all).
* Only these exact names are admitted. Bare ``PHL`` / ``LAX``, the ``KXLOWT*`` series and every other station stay
  refused inside the scope too.
* ``scope()`` also adds the two series -> station pairs to ``sports.v2.config.SERIES_STATION`` (the fill simulator
  maps tickers to stations through it) and removes them on exit.

Nothing here touches dates: the spatial run uses the development window 2025-05-16 .. 2026-08-20 and the burned
temporal holdout 2026-08-21 .. 2026-12-18 stays refused everywhere.
"""

from __future__ import annotations

import contextlib
import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO / "configs" / "spatial_oos_phl_lax_frozen.json"
CONFIG_SHA256 = "74809cbab00db1a33b4ac9f2a9dbc898c24af8a30976a5286f178cd65005a8e7"

STATIONS: tuple[str, ...] = ("KLAX", "KPHL")
SERIES: tuple[str, ...] = ("KXHIGHLAX", "KXHIGHPHIL")
SERIES_STATION: dict[str, str] = {"KXHIGHPHIL": "KPHL", "KXHIGHLAX": "KLAX"}
WFO: dict[str, str] = {"KPHL": "PHI", "KLAX": "LOX"}

_STATE = {"depth": 0}


class UnlockRefused(AssertionError):
    """The frozen specification changed after the unlock, so the spatial names stay refused."""


def config_sha256(path: Path = CONFIG_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def active() -> bool:
    return _STATE["depth"] > 0


def station_ok(station) -> bool:
    return active() and str(station).upper() in STATIONS


def series_ok(series) -> bool:
    return active() and str(series).upper() in SERIES


def ticker_ok(ticker) -> bool:
    return active() and str(ticker).split("-", 1)[0] in SERIES


def wfo_ok(wfo) -> bool:
    w = str(wfo).upper()
    w = w[3:] if w.startswith("AFD") else w
    return active() and w in WFO.values()


@contextlib.contextmanager
def scope(path: Path = CONFIG_PATH):
    """Admit the two spatial stations / series to the development guards for the duration of the block."""
    got = config_sha256(path)
    if got != CONFIG_SHA256:
        raise UnlockRefused(f"{path}: sha256 {got} != unlocked {CONFIG_SHA256}")
    from sports.v2 import config as v2c

    added = [k for k in SERIES_STATION if k not in v2c.SERIES_STATION]
    for k in added:
        v2c.SERIES_STATION[k] = SERIES_STATION[k]
    _STATE["depth"] += 1
    try:
        yield
    finally:
        _STATE["depth"] -= 1
        if _STATE["depth"] == 0:
            for k in added:
                v2c.SERIES_STATION.pop(k, None)
