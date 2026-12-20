"""Static physical descriptors of the five development stations (city-agnostic mode).

Only the development stations are described; a new station (e.g. a later zero-shot test) needs its own
entry built the same way, never fitted on its data. Coordinates are the probe-2 observing-site points
(``ingest.cities``); elevations are the IEM network-metadata ASOS elevations (NY/IL/FL/TX/CO_ASOS, read 2026-12-19); the water body is the nearest
large body that drives a sea / lake breeze, with its bearing (direction FROM which onshore wind blows,
degrees true, the centre of the Milestone-2 onshore sectors where one exists) and straight-line
distance from the site to its shore.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import guard

WATER_SCALE_KM = 50.0  # proximity weight exp(-distance / 50 km)
STATION_DESCRIPTORS: dict[str, dict] = {
    # station: lat, lon, elevation (m), water body bearing (deg, onshore FROM), distance to its shore (km)
    "KNYC": {"lat": 40.7789, "lon": -73.9692, "elev_m": 27.0, "water_bearing_deg": 180.0, "water_dist_km": 18.0},
    "KMDW": {"lat": 41.7860, "lon": -87.7524, "elev_m": 188.0, "water_bearing_deg": 80.0, "water_dist_km": 13.0},
    "KMIA": {"lat": 25.7906, "lon": -80.3164, "elev_m": 4.0, "water_bearing_deg": 110.0, "water_dist_km": 12.0},
    "KAUS": {"lat": 30.1830, "lon": -97.6799, "elev_m": 146.0, "water_bearing_deg": 135.0, "water_dist_km": 240.0},
    "KDEN": {"lat": 39.8466, "lon": -104.6562, "elev_m": 1656.0, "water_bearing_deg": float("nan"),
             "water_dist_km": 1500.0},
}
# The two spatial out-of-sample stations (configs/spatial_oos_phl_lax_frozen.json), built the same way and fixed
# before any of their rows was ingested; ``descriptors`` reaches them only through the guard, i.e. inside
# ``sports.spatial.unlock.scope()``. Coordinates: probe-2 observing-site points (``ingest.cities``); elevations: IEM
# PA_ASOS / CA_ASOS network metadata (read 2026-12-20; the same source gives KNYC 27.0 m). Water body: KPHL -> the
# nearest large saline body, Delaware Bay (its upper limit near Hope Creek NJ, 39.45 N 75.48 W: 51 km at 205 deg,
# onshore from the SSW; the open Atlantic shore is ~90 km to the SE); KLAX -> the Pacific (Santa Monica Bay shore
# at Dockweiler Beach: 4 km at 250 deg, the perpendicular to a coastline trending 339 deg).
STATION_DESCRIPTORS_SPATIAL_OOS: dict[str, dict] = {
    "KPHL": {"lat": 39.8683, "lon": -75.2311, "elev_m": 2.0, "water_bearing_deg": 205.0, "water_dist_km": 51.0},
    "KLAX": {"lat": 33.9382, "lon": -118.3866, "elev_m": 32.0, "water_bearing_deg": 250.0, "water_dist_km": 4.0},
}

# The 17 unseen stations of configs/spatial_oos_17_cities_frozen.json (research/specs/oos_17_cities_spec.md section 5),
# fixed by its rule before any of their rows was ingested; reachable only through the guard, i.e. inside
# ``sports.spatial.unlock.scope17()``. NaN bearing beyond 250 km (as KDEN).
STATION_DESCRIPTORS_SPATIAL_OOS17: dict[str, dict] = {
    "KLAS": {"lat": 36.0719, "lon": -115.1634, "elev_m": 663.0, "water_bearing_deg": float("nan"), "water_dist_km": 380.0},
    "KSAN": {"lat": 32.7336, "lon": -117.1831, "elev_m": 9.0, "water_bearing_deg": 285.0, "water_dist_km": 7.0},
    "KATL": {"lat": 33.6403, "lon": -84.4269, "elev_m": 315.0, "water_bearing_deg": float("nan"), "water_dist_km": 380.0},
    "KHOU": {"lat": 29.6375, "lon": -95.2825, "elev_m": 14.0, "water_bearing_deg": 85.0, "water_dist_km": 27.0},
    "KPHX": {"lat": 33.4278, "lon": -112.0035, "elev_m": 337.0, "water_bearing_deg": float("nan"), "water_dist_km": 280.0},
    "KMSY": {"lat": 29.9928, "lon": -90.2508, "elev_m": 0.0, "water_bearing_deg": 355.0, "water_dist_km": 5.0},
    "KSDF": {"lat": 38.1741, "lon": -85.7365, "elev_m": 146.0, "water_bearing_deg": float("nan"), "water_dist_km": 410.0},
    "KSEA": {"lat": 47.4447, "lon": -122.3136, "elev_m": 137.0, "water_bearing_deg": 270.0, "water_dist_km": 3.0},
    "KBOS": {"lat": 42.3606, "lon": -71.0106, "elev_m": 9.0, "water_bearing_deg": 70.0, "water_dist_km": 4.0},
    "KOKC": {"lat": 35.3886, "lon": -97.6003, "elev_m": 397.0, "water_bearing_deg": float("nan"), "water_dist_km": 700.0},
    "KDFW": {"lat": 32.8974, "lon": -97.022, "elev_m": 182.0, "water_bearing_deg": float("nan"), "water_dist_km": 420.0},
    "KDCA": {"lat": 38.8483, "lon": -77.0342, "elev_m": 20.0, "water_bearing_deg": 110.0, "water_dist_km": 47.0},
    "KSAT": {"lat": 29.5328, "lon": -98.4636, "elev_m": 236.0, "water_bearing_deg": 140.0, "water_dist_km": 210.0},
    "KTTN": {"lat": 40.2764, "lon": -74.8164, "elev_m": 65.0, "water_bearing_deg": 65.0, "water_dist_km": 51.0},
    "KMSP": {"lat": 44.8831, "lon": -93.2289, "elev_m": 265.0, "water_bearing_deg": 20.0, "water_dist_km": 230.0},
    "KSFO": {"lat": 37.6196, "lon": -122.3656, "elev_m": 5.0, "water_bearing_deg": 280.0, "water_dist_km": 12.0},
    "KEWR": {"lat": 40.6825, "lon": -74.1694, "elev_m": 2.0, "water_bearing_deg": 170.0, "water_dist_km": 16.0},
}


def descriptors(station_ids: pd.Series) -> pd.DataFrame:
    """Per-row static descriptor columns (``stn_*``) for a Series of development station ids."""
    for s in pd.unique(station_ids):
        guard.assert_station(s)
    d = pd.DataFrame.from_dict({**STATION_DESCRIPTORS, **STATION_DESCRIPTORS_SPATIAL_OOS,
                                **STATION_DESCRIPTORS_SPATIAL_OOS17}, orient="index")
    d["stn_lat"] = d["lat"]
    d["stn_elev_m"] = d["elev_m"]
    d["stn_water_logkm"] = np.log10(d["water_dist_km"])
    d["stn_water_w"] = np.exp(-d["water_dist_km"] / WATER_SCALE_KM)
    out = d.loc[station_ids.to_numpy(), ["stn_lat", "stn_elev_m", "stn_water_logkm", "stn_water_w", "lat", "lon",
                                         "water_bearing_deg"]]
    return out.reset_index(drop=True).set_index(station_ids.index)


def solar_position(lat_deg: np.ndarray, lon_deg: np.ndarray, ts_utc: pd.Series) -> dict[str, np.ndarray]:
    """NOAA low-precision solar geometry (declination / equation of time from the fractional year).

    Returns the solar elevation at ``ts_utc``, the elevation at local solar noon, hours since solar noon,
    hours to sunset, the day length, and the fraction of the day's clear-sky top-of-atmosphere insolation
    (integral of max(sin elevation, 0)) still to come after ``ts_utc``."""
    t = pd.to_datetime(ts_utc)
    doy = t.dt.day_of_year.to_numpy(dtype="float64")
    hour = (t.dt.hour + t.dt.minute / 60.0 + t.dt.second / 3600.0).to_numpy(dtype="float64")
    g = 2 * math.pi / 365.0 * (doy - 1 + (hour - 12) / 24)
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))  # minutes
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    lat = np.deg2rad(np.asarray(lat_deg, dtype="float64"))
    lon = np.asarray(lon_deg, dtype="float64")
    noon_utc_h = 12.0 - lon / 15.0 - eot / 60.0
    ha = np.deg2rad(15.0 * (hour - noon_utc_h))

    def elev(h):
        return np.arcsin(np.clip(np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(h), -1, 1))

    h0 = np.arccos(np.clip(-np.tan(lat) * np.tan(dec), -1, 1))  # sunset hour angle (rad)
    day_len = 2 * np.rad2deg(h0) / 15.0
    # insolation integral of sin(elev) over hour angle h: a h + b sin h, a = sin lat sin dec, b = cos lat cos dec
    a, b = np.sin(lat) * np.sin(dec), np.cos(lat) * np.cos(dec)

    def integ(h):
        return a * h + b * np.sin(h)

    hh = np.clip(ha, -h0, h0)
    total = integ(h0) - integ(-h0)
    rem = np.where(total > 0, (integ(h0) - integ(hh)) / np.where(total > 0, total, 1.0), 0.0)
    return {"sun_elev_deg": np.rad2deg(elev(ha)), "sun_noon_elev_deg": np.rad2deg(elev(np.zeros_like(ha))),
            "h_since_solar_noon": np.rad2deg(ha) / 15.0, "h_to_sunset": np.rad2deg(h0 - ha) / 15.0,
            "day_len_h": day_len, "insol_rem_frac": np.clip(rem, 0.0, 1.0)}
