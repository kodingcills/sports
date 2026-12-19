"""Probe 4 (Milestone 3): publish lags of the free station-guidance products and AI-NWP availability.

Run: uv run python research/spikes/probe-4-m3-guidance/probe.py

Measured, recent window only (as probe 2 did for gridded NWP; old S3 objects can be re-copied):

* LAMP (LAV): NOMADS directory listing ``com/lmp/prod/lmp.YYYYMMDD/`` gives the write time
  (minute resolution) of ``lmp.tHH30z.lavtxt.ascii``. IEM's ``mos.py`` labels that bulletin with
  ``runtime = HH:00`` (checked: KNYC 2026-12-18 12:00 runtime TMP 38/39/40 = the 1230 UTC bulletin),
  so lag = write time - HH:00.
* NBS / NBE (NBM text): S3 ``LastModified`` of ``blend.YYYYMMDD/HH/text/blend_nbstx.tHHz`` /
  ``blend_nbetx.tHHz`` in ``noaa-nbm-grib2-pds``.
* GFS MOS (MAV): no publish timestamp could be read (NOMADS ``com/gfs_mos`` listing returns an empty
  body, IEM AFOS ``entered`` equals the WMO header time). Recorded as unmeasured.
* AIGFS / AIGEFS: archive depth (day prefixes) in ``noaa-nws-graphcastgfs-pds``.

Writes evidence/lags.csv (one row per product and cycle) and evidence/summary.json.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import re
import time
from pathlib import Path

import numpy as np
import requests

EV = Path(__file__).parent / "evidence"
UTC = dt.timezone.utc
NOMADS_UA = "Mozilla/5.0 (research script)"
S3_NBM = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
S3_AI = "https://noaa-nws-graphcastgfs-pds.s3.amazonaws.com"


def s3_list(base: str, prefix: str, delimiter: str | None = None) -> tuple[list[dict], list[str]]:
    keys, prefixes, token = [], [], None
    while True:
        p = {"list-type": "2", "prefix": prefix}
        if delimiter:
            p["delimiter"] = delimiter
        if token:
            p["continuation-token"] = token
        r = requests.get(base, params=p, timeout=60)
        r.raise_for_status()
        t = r.text
        keys += [{"key": k, "last_modified": lm} for k, lm in
                 re.findall(r"<Key>([^<]+)</Key><LastModified>([^<]+)</LastModified>", t)]
        prefixes += re.findall(r"<Prefix>([^<]+)</Prefix>", t)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", t)
        if not m:
            return keys, prefixes
        token = m.group(1)


def lamp_rows(days: list[dt.date]) -> list[dict]:
    out = []
    for d in days:
        body = ""
        for attempt in range(6):
            r = requests.get(f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/lmp/prod/lmp.{d:%Y%m%d}/",
                             headers={"User-Agent": NOMADS_UA}, timeout=60)
            body = r.text
            if body:
                break
            time.sleep(30)
        for hh, stamp in re.findall(r"lmp\.t(\d\d)30z\.lavtxt\.ascii</a>\s+(\d\d-\w{3}-\d{4} \d\d:\d\d)", body):
            run = dt.datetime.combine(d, dt.time(int(hh)), tzinfo=UTC)
            w = dt.datetime.strptime(stamp, "%d-%b-%Y %H:%M").replace(tzinfo=UTC)
            out.append({"product": "LAMP", "runtime": run.isoformat(), "written": w.isoformat(),
                        "lag_min": (w - run).total_seconds() / 60, "source": "nomads listing"})
        time.sleep(5)
    return out


def nbm_text_rows(days: list[dt.date]) -> list[dict]:
    out = []
    for d in days:
        for hh in range(24):
            keys, _ = s3_list(S3_NBM, f"blend.{d:%Y%m%d}/{hh:02d}/text/")
            for k in keys:
                m = re.search(r"blend_(nbs|nbe)tx\.t(\d\d)z$", k["key"])
                if not m:
                    continue
                run = dt.datetime.combine(d, dt.time(hh), tzinfo=UTC)
                w = dt.datetime.fromisoformat(k["last_modified"].replace("Z", "+00:00"))
                out.append({"product": m.group(1).upper(), "runtime": run.isoformat(), "written": w.isoformat(),
                            "lag_min": (w - run).total_seconds() / 60, "source": "s3 LastModified"})
    return out


def summarize(rows: list[dict]) -> dict:
    out = {}
    for prod in sorted({r["product"] for r in rows}):
        lag = np.array([r["lag_min"] for r in rows if r["product"] == prod])
        out[prod] = {"n": int(len(lag)), "p50_min": float(np.percentile(lag, 50)),
                     "p95_min": float(np.percentile(lag, 95)), "p99_min": float(np.percentile(lag, 99)),
                     "max_min": float(lag.max()), "p99_plus_10_min": float(np.percentile(lag, 99) + 10),
                     "cycles": sorted({dt.datetime.fromisoformat(r["runtime"]).hour for r in rows
                                       if r["product"] == prod})}
    return out


def main() -> None:
    EV.mkdir(parents=True, exist_ok=True)
    today = dt.datetime.now(UTC).date()
    lamp_days = [today - dt.timedelta(days=i) for i in (2, 1)]  # NOMADS keeps ~2 days
    nbm_days = [today - dt.timedelta(days=i) for i in range(7, 0, -1)]
    rows = lamp_rows(lamp_days) + nbm_text_rows(nbm_days)
    with open(EV / "lags.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["product", "runtime", "written", "lag_min", "source"])
        w.writeheader()
        w.writerows(rows)
    _, ai_days = s3_list(S3_AI, "aigfs.", "/")
    ai = sorted(p[6:14] for p in ai_days if re.match(r"aigfs\.\d{8}/$", p))
    _, ens = s3_list(S3_AI, "EAGLE_ensemble/", "/")
    summary = {"measured_at": dt.datetime.now(UTC).isoformat(timespec="seconds"), "lags": summarize(rows),
               "GFS_MOS": "unmeasured: NOMADS com/gfs_mos listing returned an empty body; IEM AFOS 'entered' "
                          "equals the WMO header (cycle) time, not a receive time",
               "AIGFS_days": {"n": len(ai), "first": ai[0] if ai else None, "last": ai[-1] if ai else None},
               "AIGEFS_prefixes": ens[:5]}
    (EV / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
