#!/usr/bin/env python3
"""Track 1: pull Open-Meteo Previous-Runs hourly 2 m temperature (fixed lead offsets day0/day1/day2)
for the 24 KXHIGH stations, 2025-05-14 .. 2026-12-18 (strictly <= 2026-12-18, holdout never requested).

Free public API, $0 BigQuery. Raw hourly JSON cached (gitignored) under data/track1_multinwp/raw/.
Output: data/track1_multinwp/openmeteo_prevruns_hourly.parquet
"""
from __future__ import annotations
import json, time, urllib.request, urllib.error
from pathlib import Path
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
OUT = REPO / "data/track1_multinwp"
RAW = OUT / "raw"
RAW.mkdir(parents=True, exist_ok=True)
START, END = "2025-05-14", "2026-12-18"

STATIONS = {
    "KNYC": (40.7789, -73.9692, -5), "KMDW": (41.7860, -87.7524, -6), "KMIA": (25.7906, -80.3164, -5),
    "KAUS": (30.1830, -97.6799, -6), "KLAX": (33.9382, -118.3866, -8), "KDEN": (39.8466, -104.6562, -7),
    "KPHL": (39.8683, -75.2311, -5), "KATL": (33.6403, -84.4269, -5), "KBOS": (42.3606, -71.0106, -5),
    "KDCA": (38.8483, -77.0342, -5), "KDFW": (32.8974, -97.0220, -6), "KHOU": (29.6375, -95.2825, -6),
    "KSEA": (47.4447, -122.3136, -8), "KSFO": (37.6196, -122.3656, -8), "KPHX": (33.4278, -112.0035, -7),
    "KLAS": (36.0719, -115.1634, -8), "KMSP": (44.8831, -93.2289, -6), "KSAT": (29.5328, -98.4636, -6),
    "KOKC": (35.3886, -97.6003, -6), "KMSY": (29.9928, -90.2508, -6), "KSAN": (32.7336, -117.1831, -8),
    "KEWR": (40.6825, -74.1694, -5), "KTTN": (40.2764, -74.8164, -5), "KSDF": (38.1741, -85.7365, -5),
}
MODELS = ["ecmwf_ifs025", "ecmwf_aifs025_single", "gfs_global", "gfs_hrrr", "ncep_nbm_conus",
          "icon_global", "gem_global"]
VARS = ["temperature_2m", "temperature_2m_previous_day1", "temperature_2m_previous_day2"]


def fetch(st, m):
    fp = RAW / f"{st}_{m}.json"
    if fp.exists():
        return json.loads(fp.read_text()), True
    lat, lon, _ = STATIONS[st]
    u = (f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
         f"&hourly={','.join(VARS)}&models={m}&start_date={START}&end_date={END}&timezone=UTC&temperature_unit=fahrenheit")
    for attempt in range(6):
        try:
            with urllib.request.urlopen(u, timeout=120) as r:
                j = json.loads(r.read())
            fp.write_text(json.dumps(j))
            return j, False
        except urllib.error.HTTPError as e:
            body = e.read()[:200]
            print(f"HTTP {e.code} {st} {m}: {body!r}; sleep", flush=True)
            time.sleep(20 * (attempt + 1) if e.code == 429 else 5)
        except Exception as e:
            print(f"ERR {st} {m}: {e!r}; sleep", flush=True)
            time.sleep(5)
    raise RuntimeError(f"failed {st} {m}")


def main():
    rows = []
    n_net = 0
    for st in STATIONS:
        for m in MODELS:
            j, cached = fetch(st, m)
            if not cached:
                n_net += 1
                time.sleep(1.0)
            h = j["hourly"]
            d = pd.DataFrame({"time_utc": pd.to_datetime(h["time"])})
            for v in VARS:
                d[v] = h.get(v, [None] * len(d))
            d["station_id"] = st
            d["model"] = m
            d["grid_lat"] = j.get("latitude")
            d["grid_lon"] = j.get("longitude")
            rows.append(d)
        print(f"{st} done (net calls {n_net})", flush=True)
    D = pd.concat(rows, ignore_index=True)
    D = D.rename(columns={"temperature_2m": "t_day0", "temperature_2m_previous_day1": "t_day1",
                          "temperature_2m_previous_day2": "t_day2"})
    assert D.time_utc.max() < pd.Timestamp("2026-12-20"), D.time_utc.max()
    D.to_parquet(OUT / "openmeteo_prevruns_hourly.parquet", index=False)
    print("saved", len(D), "rows; net calls", n_net)


if __name__ == "__main__":
    main()
