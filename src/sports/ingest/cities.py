"""Milestone-1 city registry.

Series, CLI PIL, station and LST offset come from ``schemas.STATIONS``
(probe 1). Station coordinates are the airport/observing-site points probe 2
used for NWP point extraction (research/spikes/probe-2-weather-archive/probe.py,
CITIES). DSM PILs follow the CLI PIL suffix (DSMNYC, DSMMDW, ...).
"""

from __future__ import annotations

from dataclasses import dataclass

from sports.contracts.schemas import STATIONS, Station


@dataclass(frozen=True)
class City:
    key: str  # short CLI-style name, e.g. "NY"
    station: Station
    lat: float
    lon: float
    iem_asos_id: str  # IEM asos.py station id (ICAO without the leading K)

    @property
    def series_ticker(self) -> str:
        return self.station.series_ticker

    @property
    def station_id(self) -> str:
        return self.station.station_id

    @property
    def cli_pil(self) -> str:
        return self.station.cli_pil

    @property
    def dsm_pil(self) -> str:
        return "DSM" + self.station.cli_pil[3:]


def _c(key: str, series: str, lat: float, lon: float) -> City:
    st = STATIONS[series]
    return City(key, st, lat, lon, st.station_id[1:])


CITIES: dict[str, City] = {
    c.key: c
    for c in (
        _c("NY", "KXHIGHNY", 40.7789, -73.9692),  # KNYC Central Park
        _c("CHI", "KXHIGHCHI", 41.7860, -87.7524),  # KMDW Midway
        _c("MIA", "KXHIGHMIA", 25.7906, -80.3164),  # KMIA
        _c("AUS", "KXHIGHAUS", 30.1830, -97.6799),  # KAUS Bergstrom
        _c("DEN", "KXHIGHDEN", 39.8466, -104.6562),  # KDEN
    )
}
M1_CITY_KEYS = tuple(CITIES)


def resolve_cities(names: list[str] | tuple[str, ...]) -> list[City]:
    """Accept short keys (NY), series (KXHIGHNY), stations (KNYC) or CLI PILs."""
    out = []
    for n in names:
        u = n.upper()
        hit = [c for c in CITIES.values() if u in (c.key, c.series_ticker, c.station_id, c.cli_pil)]
        if not hit:
            raise ValueError(f"unknown city {n!r}; known: {', '.join(CITIES)}")
        out.append(hit[0])
    return out
