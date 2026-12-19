#!/usr/bin/env python3
"""Probe 2: Free point-in-time historical weather archive (NOAA AWS NODD + IEM ASOS/HFMETAR/DSM/CLI).

Anonymous S3 (no AWS credentials) + public IEM HTTP endpoints. Deterministic fixed dates.
Writes raw evidence to ./evidence/. Run:  .venv/bin/python probe.py   (needs herbie-data, cfgrib, pyarrow, pandas, numpy)
"""
from __future__ import annotations

import csv, datetime as dt, io, json, math, os, re, sys, time, hashlib
import urllib.parse, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EV = ROOT / "evidence"
EV.mkdir(exist_ok=True)
UA = {"User-Agent": "probe-2-weather-archive/1.0 (research; anonymous)"}
TODAY = dt.date(2026, 12, 19)
UTC = dt.timezone.utc

# Kalshi daily-high cities (station ids per public Kalshi/NWS CLI usage; exact mapping is Probe 1's job)
CITIES = {
    "NYC": ("KNYC", 40.7789, -73.9692), "CHI": ("KMDW", 41.7860, -87.7524),
    "MIA": ("KMIA", 25.7906, -80.3164), "AUS": ("KAUS", 30.1830, -97.6799),
    "LAX": ("KLAX", 33.9382, -118.3866), "DEN": ("KDEN", 39.8466, -104.6562),
    "PHL": ("KPHL", 39.8683, -75.2311), "DCA": ("KDCA", 38.8472, -77.0345),
    "PHX": ("KPHX", 33.4278, -112.0037), "SFO": ("KSFO", 37.6196, -122.3656),
}


def log(*a):
    print(*a, flush=True)


def http(url, headers=None, method="GET", timeout=120, retries=3):
    h = dict(UA); h.update(headers or {})
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=h, method=method)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return e.code, dict(e.headers), b""
            last = e
        except Exception as e:  # network hiccup
            last = e
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"failed {url}: {last}")


def s3_list(bucket, prefix="", delimiter="/"):
    """Anonymous ListObjectsV2. Returns (prefixes, [(key, last_modified_iso, size)])."""
    prefixes, objs, tok = [], [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if delimiter:
            q["delimiter"] = delimiter
        if tok:
            q["continuation-token"] = tok
        st, _, body = http(f"https://{bucket}.s3.amazonaws.com/?" + urllib.parse.urlencode(q))
        if st != 200:
            raise RuntimeError(f"list {bucket}/{prefix} HTTP {st}")
        t = body.decode()
        prefixes += [p for p in re.findall(r"<Prefix>(.*?)</Prefix>", t) if p != prefix]
        objs += re.findall(r"<Contents><Key>(.*?)</Key><LastModified>(.*?)</LastModified>.*?<Size>(\d+)</Size>", t)
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", t)
        if not m:
            break
        tok = m.group(1)
    return prefixes, objs


def parse_iso(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def save_json(name, obj):
    (EV / name).write_text(json.dumps(obj, indent=2, default=str))


def save_csv(name, rows, cols=None):
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(EV / name, index=False)
    return df


# ----------------------------------------------------------------------------------------------
# Part 1: archive depth & late-2026 continuity
# ----------------------------------------------------------------------------------------------
BUCKETS = {
    "HRRR": "noaa-hrrr-bdp-pds",
    "GEFS": "noaa-gefs-pds",
    "NBM": "noaa-nbm-grib2-pds",
    "RRFS_OPS": "noaa-rrfs-ops-pds",
    "RRFS_RETRO": "noaa-rrfs-pds",
    "AI_GLOBAL": "noaa-nws-graphcastgfs-pds",
}
GUESSED_BUCKETS = ["noaa-rrfs-pds-1", "noaa-aigfs-pds", "noaa-aigefs-pds", "noaa-aigfs", "noaa-aigefs",
                   "noaa-ncep-aigfs", "noaa-aigfs-ops-pds", "noaa-graphcast-pds"]


def part1_archive_depth():
    log("[1] archive depth")
    out = {"probed_at_utc": dt.datetime.now(UTC).isoformat(), "buckets": {}, "guessed_bucket_checks": {}}
    for label, b in BUCKETS.items():
        try:
            prefixes, objs = s3_list(b)
        except Exception as e:
            out["buckets"][label] = {"bucket": b, "error": str(e)}
            continue
        fam = {}
        for p in prefixes:
            m = re.match(r"(.*?)\.(\d{8})/$", p)
            key = m.group(1) if m else p
            fam.setdefault(key, []).append(m.group(2) if m else None)
        summ = {}
        for k, v in fam.items():
            ds = sorted(x for x in v if x)
            summ[k] = {"n_day_prefixes": len(ds), "earliest": ds[0] if ds else None, "latest": ds[-1] if ds else None}
            if ds:  # continuity: missing days inside span
                d0 = dt.datetime.strptime(ds[0], "%Y%m%d").date(); d1 = dt.datetime.strptime(ds[-1], "%Y%m%d").date()
                span = (d1 - d0).days + 1
                summ[k]["missing_days_in_span"] = span - len(set(ds))
        out["buckets"][label] = {"bucket": b, "anonymous_access": True, "families": summ,
                                "root_objects": [o[0] for o in objs]}
    # AIGEFS lives under EAGLE_ensemble/
    try:
        prefixes, _ = s3_list("noaa-nws-graphcastgfs-pds", "EAGLE_ensemble/")
        ds = sorted(m.group(1) for p in prefixes for m in [re.match(r"EAGLE_ensemble/aigefs\.(\d{8})/$", p)] if m)
        out["buckets"]["AIGEFS"] = {"bucket": "noaa-nws-graphcastgfs-pds", "prefix": "EAGLE_ensemble/aigefs.YYYYMMDD/",
                                   "n_day_prefixes": len(ds), "earliest": ds[0] if ds else None, "latest": ds[-1] if ds else None}
    except Exception as e:
        out["buckets"]["AIGEFS"] = {"error": str(e)}
    for b in GUESSED_BUCKETS:
        st, _, _ = http(f"https://{b}.s3.amazonaws.com/?list-type=2&max-keys=1")
        out["guessed_bucket_checks"][b] = f"HTTP {st}"
    # GEFS layout change: when did atmos/pgrb2sp25 appear?
    layout = {}
    for d in ["20170101", "20191218", "20200901", "20200923", "20200924", "20201001", "20210101"]:
        try:
            p, _ = s3_list("noaa-gefs-pds", f"gefs.{d}/00/")
            layout[d] = p
        except Exception as e:
            layout[d] = str(e)
    out["gefs_layout_by_date"] = layout
    # cycle availability for latest days (is the product still being produced today?)
    cyc = {}
    for label, b, fmt in [("HRRR", "noaa-hrrr-bdp-pds", "hrrr.{d}/conus/"), ("GEFS", "noaa-gefs-pds", "gefs.{d}/"),
                          ("NBM", "noaa-nbm-grib2-pds", "blend.{d}/"), ("RRFS", "noaa-rrfs-ops-pds", "rrfs.{d}/"),
                          ("AIGFS", "noaa-nws-graphcastgfs-pds", "aigfs.{d}/")]:
        for d in ["20261218", "20261219"]:
            try:
                if label == "HRRR":
                    _, o = s3_list(b, fmt.format(d=d), "")
                    c = sorted(set(re.findall(r"hrrr\.t(\d\d)z\.wrfsfc", " ".join(x[0] for x in o))))
                else:
                    p, _ = s3_list(b, fmt.format(d=d))
                    c = sorted(x.rstrip("/").split("/")[-1] for x in p if x != fmt.format(d=d))
                cyc[f"{label}_{d}"] = c
            except Exception as e:
                cyc[f"{label}_{d}"] = str(e)
    out["cycles_present"] = cyc
    # RRFS product types on 2026-12-18 12z
    _, o = s3_list("noaa-rrfs-ops-pds", "rrfs.20261218/12/", "")
    kinds = {}
    for k, lm, sz in o:
        n = k.split("/")[-1]
        m = re.match(r"rrfs\.t\d\dz\.(.*)\.(f\d+)\.(\w+)\.grib2$", n)
        if m:
            kinds.setdefault(f"{m.group(1)}.{m.group(3)}", set()).add(m.group(2))
    out["rrfs_20261218_12z_products"] = {k: len(v) for k, v in sorted(kinds.items())}
    save_json("01_archive_depth.json", out)
    return out


# ----------------------------------------------------------------------------------------------
# Part 2: LastModified publish-lag audit
# ----------------------------------------------------------------------------------------------
# product definitions: key builders returning the S3 keys (grib objects) for a (date, cycle)
def k_hrrr(d, c, f):
    return "noaa-hrrr-bdp-pds", f"hrrr.{d}/conus/hrrr.t{c}z.wrfsfcf{f:02d}.grib2"


PRODUCTS = {
    # name: (bucket, list prefix fn, key regex, cycles, fxx list)
    "HRRR_sfc": ("noaa-hrrr-bdp-pds", lambda d: f"hrrr.{d}/conus/", r"hrrr\.t(\d\d)z\.wrfsfcf(\d\d)\.grib2$",
                 ["00", "06", "12", "18"], [0, 6, 12, 24, 36]),
    "GEFS_0p25_members": ("noaa-gefs-pds", lambda d: f"gefs.{d}/", r"atmos/pgrb2sp25/(ge[cp]\d\d)\.t(\d\d)z\.pgrb2s\.0p25\.f(\d{3})$",
                          ["00", "06", "12", "18"], [0, 6, 12, 24, 36]),
    "NBM_core_co": ("noaa-nbm-grib2-pds", lambda d: f"blend.{d}/", r"core/blend\.t(\d\d)z\.core\.f(\d{3})\.co\.grib2$",
                    ["01", "07", "12", "13"], [6, 12, 24, 36]),
    "NBM_qmd_co": ("noaa-nbm-grib2-pds", lambda d: f"blend.{d}/", r"qmd/blend\.t(\d\d)z\.qmd\.f(\d{3})\.co\.grib2$",
                   ["00", "06", "12", "18"], [6, 12, 24, 36]),
    "RRFS_3km_conus": ("noaa-rrfs-ops-pds", lambda d: f"rrfs.{d}/", r"rrfs\.t(\d\d)z\.2dfld\.3km\.f(\d{3})\.conus\.grib2$",
                       ["00", "06", "12", "18"], [0, 6, 12, 24, 36]),
    "AIGFS_sfc": ("noaa-nws-graphcastgfs-pds", lambda d: f"aigfs.{d}/", r"aigfs\.t(\d\d)z\.sfc\.f(\d{3})\.grib2$",
                  ["00", "06", "12", "18"], [6, 12, 24, 36]),
    "AIGEFS_sfc_members": ("noaa-nws-graphcastgfs-pds", lambda d: f"EAGLE_ensemble/aigefs.{d}/",
                           r"(mem\d{3})/model/atmos/grib2/aigefs\.t(\d\d)z\.sfc\.f(\d{3})\.grib2$",
                           ["00", "06", "12", "18"], [6, 12, 24, 36]),
}


def collect_day(product, d):
    bucket, pfx, rx, cycles, fxxs = PRODUCTS[product]
    try:
        _, objs = s3_list(bucket, pfx(d), "")
    except Exception as e:
        return [{"product": product, "date": d, "error": str(e)}]
    rows = []
    for key, lm, sz in objs:
        m = re.search(rx, key)
        if not m:
            continue
        g = m.groups()
        member = None
        if len(g) == 3:
            member, c, f = g
        else:
            c, f = g
        if c not in cycles or int(f) not in fxxs:
            continue
        init = dt.datetime.strptime(d + c, "%Y%m%d%H").replace(tzinfo=UTC)
        lmt = parse_iso(lm)
        rows.append({"product": product, "date": d, "cycle": c, "fxx": int(f), "member": member or "",
                     "key": key, "size_bytes": int(sz), "last_modified_utc": lmt.isoformat(),
                     "init_time_utc": init.isoformat(),
                     "lag_min": round((lmt - init).total_seconds() / 60, 2)})
    return rows


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else None


def part2_lag():
    log("[2] LastModified lag audit")
    recent_days = [(dt.date(2026, 12, 12) + dt.timedelta(days=i)).strftime("%Y%m%d") for i in range(8)]  # 12..19
    old_days = ["20260618", "20260619", "20251218", "20251219", "20241218", "20241219"]
    jobs = [(p, d) for p in PRODUCTS for d in recent_days + old_days]
    rows = []
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(lambda j: collect_day(*j), jobs):
            rows += r
    df = pd.DataFrame(rows)
    df.to_csv(EV / "02_lastmodified_objects.csv", index=False)
    ok = df[df.get("lag_min").notna()].copy() if "lag_min" in df else df

    # ensemble products: a cycle/fxx is usable only when the LAST member lands
    def agg_members(g):
        return pd.Series({"n_members": len(g), "lag_min": g.lag_min.max(), "lag_min_first_member": g.lag_min.min()})

    recs = []
    for (prod, d, c, f), g in ok.groupby(["product", "date", "cycle", "fxx"]):
        if g.member.iloc[0] != "" or (g.member != "").any():
            recs.append({"product": prod, "date": d, "cycle": c, "fxx": f, "n_members": len(g),
                         "lag_min": g.lag_min.max(), "lag_min_first_member": g.lag_min.min()})
        else:
            recs.append({"product": prod, "date": d, "cycle": c, "fxx": f, "n_members": 1,
                         "lag_min": g.lag_min.max(), "lag_min_first_member": g.lag_min.max()})
    per = pd.DataFrame(recs)
    per["period"] = np.where(per.date.isin(recent_days), "recent_2026-12-12..19", "old_" + per.date.str[:6])
    per.to_csv(EV / "02_lastmodified_per_cycle_fxx.csv", index=False)

    summ = []
    for (prod, period), g in per.groupby(["product", "period"]):
        a = g.lag_min.values
        summ.append({"product": prod, "period": period, "n_cycle_fxx": len(a),
                     "min": round(float(a.min()), 1), "p50": round(pct(a, 50), 1), "p95": round(pct(a, 95), 1),
                     "p99": round(pct(a, 99), 1), "max": round(float(a.max()), 1),
                     "p99_plus_10": round(pct(a, 99) + 10, 1),
                     "n_lag_gt_24h": int((a > 24 * 60).sum()), "n_lag_gt_7d": int((a > 7 * 24 * 60).sum())})
    sdf = pd.DataFrame(summ).sort_values(["product", "period"])
    sdf.to_csv(EV / "02_lastmodified_lag_summary.csv", index=False)
    byf = per[per.period.str.startswith("recent")].groupby(["product", "fxx"]).lag_min.agg(
        n="count", p50="median", p95=lambda x: np.percentile(x, 95), max="max").round(1).reset_index()
    byf.to_csv(EV / "02_lastmodified_recent_by_fxx.csv", index=False)

    # full scan for rewritten LastModified across history: monthly sample days, 12z cycle (00z for global)
    log("[2b] historical rewrite scan")
    scan_days = []
    y, m = 2020, 6
    while (y, m) <= (2026, 12):
        scan_days.append(f"{y}{m:02d}15")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    scan_products = {
        "HRRR_sfc": lambda d: ("noaa-hrrr-bdp-pds", f"hrrr.{d}/conus/", r"hrrr\.t12z\.wrfsfcf(06|24)\.grib2$"),
        "GEFS_0p25_members": lambda d: ("noaa-gefs-pds", f"gefs.{d}/00/atmos/pgrb2sp25/", r"ge[cp]\d\d\.t00z\.pgrb2s\.0p25\.f024$"),
        "NBM_core_co": lambda d: ("noaa-nbm-grib2-pds", f"blend.{d}/12/core/", r"blend\.t12z\.core\.f024\.co\.grib2$"),
        "NBM_qmd_co": lambda d: ("noaa-nbm-grib2-pds", f"blend.{d}/12/qmd/", r"blend\.t12z\.qmd\.f024\.co\.grib2$"),
    }

    def scan(job):
        prod, d = job
        b, pfx, rx = scan_products[prod](d)
        try:
            _, objs = s3_list(b, pfx, "")
        except Exception as e:
            return [{"product": prod, "date": d, "error": str(e)}]
        out = []
        for key, lm, sz in objs:
            if re.search(rx, key):
                cyc_h = 0 if prod.startswith("GEFS") else 12
                init = dt.datetime.strptime(d, "%Y%m%d").replace(hour=cyc_h, tzinfo=UTC)
                lmt = parse_iso(lm)
                out.append({"product": prod, "date": d, "key": key, "last_modified_utc": lmt.isoformat(),
                            "lag_hours": round((lmt - init).total_seconds() / 3600, 2)})
        if not out:
            out = [{"product": prod, "date": d, "key": "", "last_modified_utc": "", "lag_hours": None, "note": "not found"}]
        return out

    srows = []
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(scan, [(p, d) for p in scan_products for d in scan_days]):
            srows += r
    scan_df = pd.DataFrame(srows)
    scan_df.to_csv(EV / "02_historical_rewrite_scan_monthly.csv", index=False)
    # older HRRR years too (2014-2019)
    hrows = []
    for d in [f"{y}0715" for y in range(2014, 2021)] + [f"{y}0115" for y in range(2015, 2021)]:
        hrows += scan(("HRRR_sfc", d))
    pd.DataFrame(hrows).to_csv(EV / "02_historical_rewrite_scan_hrrr_2014_2020.csv", index=False)

    # daily scan (every day) to catch isolated rewrites that monthly sampling misses.
    # DISABLED by default: ~9k full-prefix S3 listings; this loop hung the previous run.
    # Opt in with PROBE2_DAILY_SCAN=1 (still hard-capped by a wall-clock deadline below).
    if os.environ.get("PROBE2_DAILY_SCAN") != "1":
        log("[2c] daily historical rewrite scan skipped (set PROBE2_DAILY_SCAN=1 to enable)")
        return sdf, scan_df
    log("[2c] daily historical rewrite scan")
    deadline = time.time() + float(os.environ.get("PROBE2_DAILY_SCAN_MAX_S", "120"))
    all_days = []
    dd = dt.date(2020, 9, 24)
    while dd <= dt.date(2026, 12, 18):
        all_days.append(dd.strftime("%Y%m%d")); dd += dt.timedelta(days=1)
    daily_products = {
        "HRRR_sfc": lambda d: ("noaa-hrrr-bdp-pds", f"hrrr.{d}/conus/", r"hrrr\.t\d\dz\.wrfsfcf\d\d\.grib2$"),
        "GEFS_0p25_members": lambda d: ("noaa-gefs-pds", f"gefs.{d}/", r"atmos/pgrb2sp25/ge[cp]\d\d\.t\d\dz\.pgrb2s\.0p25\.f(000|024|036)$"),
        "NBM_core_co": lambda d: ("noaa-nbm-grib2-pds", f"blend.{d}/", r"core/blend\.t\d\dz\.core\.f(006|024)\.co\.grib2$"),
        "NBM_qmd_co": lambda d: ("noaa-nbm-grib2-pds", f"blend.{d}/", r"qmd/blend\.t\d\dz\.qmd\.f(006|024)\.co\.grib2$"),
    }

    def dscan(job):
        prod, d = job
        if time.time() > deadline:
            return [{"product": prod, "date": d, "error": "skipped_deadline"}]
        b, pfx, rx = daily_products[prod](d)
        try:
            _, objs = s3_list(b, pfx, "")
        except Exception as e:
            return [{"product": prod, "date": d, "error": str(e)}]
        out = []
        for key, lm, sz in objs:
            if re.search(rx, key):
                c = int(re.search(r"\.t(\d\d)z\.", key).group(1))
                init = dt.datetime.strptime(d, "%Y%m%d").replace(hour=c, tzinfo=UTC)
                lmt = parse_iso(lm)
                out.append({"product": prod, "date": d, "cycle": f"{c:02d}", "key": key,
                            "last_modified_utc": lmt.isoformat(),
                            "lag_hours": round((lmt - init).total_seconds() / 3600, 3)})
        return out

    drows = []
    with ThreadPoolExecutor(12) as ex:
        for rr in ex.map(dscan, [(p, d) for p in daily_products for d in all_days]):
            drows += rr
    ddf = pd.DataFrame(drows)
    # per product/date/cycle: max lag
    pc = ddf.dropna(subset=["lag_hours"]).groupby(["product", "date", "cycle"]).agg(
        n_objects=("lag_hours", "size"), max_lag_hours=("lag_hours", "max"),
        last_modified_utc=("last_modified_utc", "max")).reset_index()
    # flag threshold: lag > 12h is far beyond any normal publish lag measured (<= ~7.5h for QMD)
    pc["rewritten_flag"] = pc.max_lag_hours > 12
    pc.to_csv(EV / "02_historical_rewrite_scan_daily.csv", index=False)
    summ2 = pc.groupby("product").agg(n_day_cycles=("rewritten_flag", "size"),
                                     n_rewritten=("rewritten_flag", "sum"),
                                     max_lag_hours=("max_lag_hours", "max")).reset_index()
    summ2.to_csv(EV / "02_historical_rewrite_scan_daily_summary.csv", index=False)
    pc[pc.rewritten_flag].to_csv(EV / "02_historical_rewritten_day_cycles.csv", index=False)
    return sdf, scan_df


# ----------------------------------------------------------------------------------------------
# Part 3: byte-range GRIB2 subsetting + point extraction + storage budget
# ----------------------------------------------------------------------------------------------
SUBSET_CASES = [
    # label, url, list of (var, level, extra-substring-or-None)
    ("HRRR_sfc_f06", "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.20261218/conus/hrrr.t12z.wrfsfcf06.grib2",
     [("TMP", "2 m above ground", None), ("DPT", "2 m above ground", None), ("UGRD", "10 m above ground", None),
      ("VGRD", "10 m above ground", None), ("TCDC", "entire atmosphere", None)]),
    ("GEFS_gep01_f024", "https://noaa-gefs-pds.s3.amazonaws.com/gefs.20261218/00/atmos/pgrb2sp25/gep01.t00z.pgrb2s.0p25.f024",
     [("TMP", "2 m above ground", None), ("DPT", "2 m above ground", None), ("UGRD", "10 m above ground", None),
      ("VGRD", "10 m above ground", None), ("TCDC", "entire atmosphere", None)]),
    ("GEFS_gec00_f024", "https://noaa-gefs-pds.s3.amazonaws.com/gefs.20261218/00/atmos/pgrb2sp25/gec00.t00z.pgrb2s.0p25.f024",
     [("TMP", "2 m above ground", None)]),
    ("NBM_core_f024", "https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.20261218/12/core/blend.t12z.core.f024.co.grib2",
     [("TMP", "2 m above ground", None), ("DPT", "2 m above ground", None), ("TCDC", "surface", None)]),
    ("NBM_core_f036_TMAX", "https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.20261218/12/core/blend.t12z.core.f036.co.grib2",
     [("TMAX", "2 m above ground", None)]),
    ("NBM_qmd_f024", "https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.20261218/12/qmd/blend.t12z.qmd.f024.co.grib2",
     [("TMP", "2 m above ground", "% level")]),
    ("RRFS_3km_conus_f06", "https://noaa-rrfs-ops-pds.s3.amazonaws.com/rrfs.20261218/12/rrfs.t12z.2dfld.3km.f006.conus.grib2",
     [("TMP", "2 m above ground", None), ("DPT", "2 m above ground", None), ("UGRD", "10 m above ground", None),
      ("VGRD", "10 m above ground", None), ("TCDC", "entire atmosphere", None)]),
    ("AIGFS_sfc_f024", "https://noaa-nws-graphcastgfs-pds.s3.amazonaws.com/aigfs.20261216/00/model/atmos/grib2/aigfs.t00z.sfc.f024.grib2",
     [("TMP", "2 m above ground", None), ("DPT", "2 m above ground", None)]),
]


def parse_idx(text):
    lines = [l for l in text.splitlines() if l.strip()]
    recs = []
    for l in lines:
        p = l.split(":")
        recs.append({"n": int(p[0]), "start": int(p[1]), "fields": p[2:] , "raw": l})
    for i, r in enumerate(recs):
        r["end"] = recs[i + 1]["start"] - 1 if i + 1 < len(recs) else ""
    return recs


def nearest_points(ds, cities):
    lat = ds.latitude.values; lon = ds.longitude.values
    lon = np.where(lon > 180, lon - 360, lon)
    out = {}
    for name, (st, la, lo) in cities.items():
        if lat.ndim == 1:  # regular grid
            iy = int(np.abs(lat - la).argmin()); ix = int(np.abs(lon - lo).argmin())
            out[name] = (iy, ix, float(lat[iy]), float(lon[ix]))
        else:
            d = (lat - la) ** 2 + ((lon - lo) * math.cos(math.radians(la))) ** 2
            iy, ix = np.unravel_index(int(d.argmin()), d.shape)
            out[name] = (int(iy), int(ix), float(lat[iy, ix]), float(lon[iy, ix]))
    return out


def part3_byterange():
    log("[3] byte-range subsetting")
    import cfgrib
    tmpdir = ROOT / ".probe_tmp"; tmpdir.mkdir(exist_ok=True)
    results, point_rows, idx_samples = [], [], {}
    for label, url, wanted in SUBSET_CASES:
        t0 = time.time()
        st, hdr, idxb = http(url + ".idx")
        if st != 200:
            results.append({"case": label, "url": url, "error": f"idx HTTP {st}"}); continue
        idx_txt = idxb.decode()
        idx_samples[label] = idx_txt
        recs = parse_idx(idx_txt)
        sel = []
        for var, lev, extra in wanted:
            for r in recs:
                f = r["fields"]
                if len(f) >= 3 and f[1] == var and f[2] == lev and (extra is None or any(extra in x for x in f[3:])):
                    sel.append(r)
        t_idx = time.time() - t0
        blob = b""; nbytes = 0; t1 = time.time(); statuses = []
        # merge contiguous ranges
        ranges = []
        for r in sel:
            s, e = r["start"], r["end"]
            if ranges and e != "" and ranges[-1][1] != "" and s == ranges[-1][1] + 1:
                ranges[-1][1] = e
            elif ranges and ranges[-1][1] != "" and s == ranges[-1][1] + 1:
                ranges[-1][1] = e
            else:
                ranges.append([s, e])
        for s, e in ranges:
            rng = f"bytes={s}-{e}" if e != "" else f"bytes={s}-"
            st2, h2, b2 = http(url, headers={"Range": rng})
            statuses.append(st2); blob += b2; nbytes += len(b2)
        t_rng = time.time() - t1
        fp = tmpdir / f"{label}.grib2"; fp.write_bytes(blob)
        t2 = time.time()
        dss = cfgrib.open_datasets(str(fp), backend_kwargs={"indexpath": ""})
        vals = []
        for ds in dss:
            pts = nearest_points(ds, CITIES)
            for v in ds.data_vars:
                arr = ds[v].values
                for city, (iy, ix, gla, glo) in pts.items():
                    x = float(arr[iy, ix]) if arr.ndim == 2 else float(arr[iy])
                    row = {"case": label, "var": v, "city": city, "grid_lat": round(gla, 4), "grid_lon": round(glo, 4),
                           "value": x}
                    for c in ["quantile", "step", "valid_time"]:
                        pass
                    if "quantile" in ds.coords:
                        row["quantile"] = float(ds.coords["quantile"].values)
                    vals.append(row)
        t_dec = time.time() - t2
        point_rows += vals
        full = None
        st3, h3, _ = http(url, method="HEAD")
        full = int(h3.get("Content-Length", h3.get("content-length", 0)) or 0)
        results.append({"case": label, "url": url, "n_messages_selected": len(sel), "n_http_ranges": len(ranges),
                        "range_http_status": statuses, "idx_bytes": len(idxb), "range_bytes_downloaded": nbytes,
                        "full_grib_bytes": full, "pct_of_full": round(100 * nbytes / full, 3) if full else None,
                        "t_idx_s": round(t_idx, 3), "t_range_s": round(t_rng, 3), "t_decode_extract_s": round(t_dec, 3),
                        "t_total_s": round(time.time() - t0, 3), "n_point_values": len(vals),
                        "selected_idx_lines": [r["raw"] for r in sel][:30]})
        log("   ", label, "msgs", len(sel), "bytes", nbytes, "/", full, "t", round(time.time() - t0, 2))
    save_json("03_byterange_subset_results.json", results)
    pdf = pd.DataFrame(point_rows)
    pdf.to_csv(EV / "03_extracted_point_values_sample.csv", index=False)
    (EV / "03_idx_samples.txt").write_text("\n\n".join(f"===== {k} =====\n" + v for k, v in idx_samples.items()))

    # storage budget: write representative point tables to parquet and scale
    log("[3b] storage budget")
    rng = np.random.default_rng(0)
    budget = []
    # design assumptions (documented in verdict): per city-day
    designs = [
        # name, rows per city-day, columns (value cols), description
        ("HRRR_hourly_runs", 24 * 19 * 5, ["tmp2m", "dpt2m", "ugrd10", "vgrd10", "tcdc"],
         "24 inits/day x f00..f18 (extended cycles truncated to 18) x 5 vars"),
        ("GEFS_31_members", 4 * 13 * 31 * 5, [f"m{i:02d}" for i in range(1)],
         "4 inits/day x f00..f36 every 3h (13 steps) x 31 members x 5 vars; stored long"),
        ("NBM_core_hourly", 24 * 36 * 4, ["tmp2m", "dpt2m", "tcdc", "tmp2m_sd"],
         "24 inits/day x f01..f36 x 4 fields"),
        ("NBM_qmd_percentiles", 24 * 12 * 21, ["pct"],
         "24 inits/day x 12 three-hourly steps to f36 x 21 percentile levels of TMP 2m"),
        ("OBS_hfmetar_5min", 288, ["tmpc_tgroup"], "5-min HFMETAR"),
        ("OBS_asos1min", 1440, ["tmpf"], "1-min ASOS"),
        ("OBS_metar_hourly", 30, ["tmpf"], "hourly + specials"),
    ]
    for name, rows_per_city_day, cols, desc in designs:
        n = rows_per_city_day * 30  # one city-month
        base = pd.Timestamp("2025-01-01")
        d = {"city": pd.Categorical(["NYC"] * n),
             "init_time_utc": base + pd.to_timedelta(rng.integers(0, 30 * 24 * 60, n), unit="m"),
             "valid_time_utc": base + pd.to_timedelta(rng.integers(0, 32 * 24 * 60, n), unit="m"),
             "available_at_utc": base + pd.to_timedelta(rng.integers(0, 30 * 24 * 60, n), unit="m")}
        if name.startswith("GEFS"):
            d["member"] = pd.Categorical(rng.integers(0, 31, n).astype(str))
            d["var"] = pd.Categorical(rng.choice(["tmp2m", "dpt2m", "ugrd10", "vgrd10", "tcdc"], n))
            d["value"] = rng.normal(280, 10, n).astype("float32")
        elif name == "NBM_qmd_percentiles":
            d["quantile"] = rng.choice(np.arange(0, 1.01, 0.05), n).astype("float32")
            d["value"] = rng.normal(280, 10, n).astype("float32")
        else:
            for c in cols:
                d[c] = rng.normal(280, 10, n).astype("float32")
        df = pd.DataFrame(d)
        fp = tmpdir / f"budget_{name}.parquet"
        df.to_parquet(fp, compression="zstd", index=False)
        b_per_row = fp.stat().st_size / n
        per_city_year = b_per_row * rows_per_city_day * 365 / 1e6
        budget.append({"table": name, "design": desc, "rows_per_city_day": rows_per_city_day,
                       "parquet_zstd_bytes_per_row": round(b_per_row, 2),
                       "MB_per_city_year": round(per_city_year, 2),
                       "MB_per_year_5_cities": round(per_city_year * 5, 1),
                       "MB_per_year_10_cities": round(per_city_year * 10, 1)})
    bdf = save_csv("03_storage_budget_point_parquet.csv", budget)
    for f in tmpdir.glob("*"):
        f.unlink()
    tmpdir.rmdir()
    return results, bdf


# ----------------------------------------------------------------------------------------------
# Part 4: IEM
# ----------------------------------------------------------------------------------------------
IEM = "https://mesonet.agron.iastate.edu"
T_RE = re.compile(r"\bT([01])(\d{3})([01])(\d{3})\b")
BODY_RE = re.compile(r"\s(M?\d\d)/(M?\d\d|//)?(?=\s|$)")
SIX_RE = re.compile(r"\b1([01])(\d{3})\b")


def c_from(sign, val):
    return (-1 if sign == "1" else 1) * int(val) / 10


def parse_metar_temps(m):
    res = {"tgroup_tmpc": None, "body_tmpc": None, "six_hr_max_tmpc": None, "is_hfmetar": "MADISHF" in m}
    t = T_RE.search(m)
    if t:
        res["tgroup_tmpc"] = c_from(t.group(1), t.group(2))
    # body temp is the token before RMK
    pre = m.split(" RMK")[0]
    b = BODY_RE.findall(pre)
    if b:
        bb = b[-1][0]
        res["body_tmpc"] = (-1 if bb.startswith("M") else 1) * int(bb.lstrip("M"))
    if " RMK" in m:
        s = SIX_RE.search(m.split(" RMK", 1)[1])
        if s:
            res["six_hr_max_tmpc"] = c_from(s.group(1), s.group(2))
    return res


def part4_iem():
    log("[4] IEM")
    out = {}
    sts = ["NYC", "LGA", "MDW", "MIA"]
    q = "&".join(f"station={s}" for s in sts)
    # 4a raw METAR with T-group, incl HFMETAR (report_type=1), July 2026 sample
    url = (f"{IEM}/cgi-bin/request/asos.py?{q}&data=tmpf&data=metar&year1=2026&month1=7&day1=14&year2=2026&month2=7&day2=17"
           "&tz=UTC&format=onlycomma&missing=M&report_type=1&report_type=3&report_type=4")
    st, _, body = http(url)
    (EV / "04_iem_asos_metar_hfmetar_2026-07-14_16.csv").write_bytes(body)
    df = pd.read_csv(io.BytesIO(body), dtype=str)
    parsed = df.metar.fillna("").apply(parse_metar_temps).apply(pd.Series)
    df = pd.concat([df, parsed], axis=1)
    df["tmpf_num"] = pd.to_numeric(df.tmpf, errors="coerce")
    df["tgroup_tmpf"] = df.tgroup_tmpc * 1.8 + 32
    df["body_tmpf"] = df.body_tmpc * 1.8 + 32
    summ = []
    for (s, hf), g in df.groupby(["station", "is_hfmetar"]):
        gg = g.dropna(subset=["tgroup_tmpc", "body_tmpc"])
        body_off = gg[(gg.body_tmpf.round() - gg.tgroup_tmpf.round()).abs() >= 1]
        withtmpf = gg.dropna(subset=["tmpf_num"])
        follows_t = withtmpf[(withtmpf.tmpf_num - withtmpf.tgroup_tmpf).abs() <= 0.5]
        frac = withtmpf[withtmpf.tmpf_num % 1 != 0]
        summ.append({"station": s, "kind": "HFMETAR_5min" if hf else "METAR_hourly_or_special",
                     "rows": len(g), "rows_with_T_group": int(g.tgroup_tmpc.notna().sum()),
                     "tmpf_missing": int(g.tmpf_num.isna().sum()),
                     "tmpf_non_integer_count": int(len(frac)),
                     "rows_where_wholeC_body_rounds_to_different_F_than_Tgroup": int(len(body_off)),
                     "tmpf_within_0.5F_of_Tgroup": int(len(follows_t)), "tmpf_present_rows": int(len(withtmpf)),
                     "rows_with_6hr_max_group": int(g.six_hr_max_tmpc.notna().sum())})
    sdf = save_csv("04_iem_tgroup_vs_body_summary.csv", summ)
    ex = df[(df.body_tmpf.round() - df.tgroup_tmpf.round()).abs() >= 1].dropna(subset=["tgroup_tmpc", "body_tmpc"])
    ex = ex.groupby(["station", "is_hfmetar"]).head(3)
    ex[["station", "valid", "tmpf", "body_tmpc", "body_tmpf", "tgroup_tmpc", "tgroup_tmpf", "is_hfmetar", "metar"]].to_csv(
        EV / "04_iem_tgroup_vs_body_examples.csv", index=False)
    six = df[df.six_hr_max_tmpc.notna()].groupby("station").head(2)
    six[["station", "valid", "tmpf", "tgroup_tmpc", "six_hr_max_tmpc", "metar"]].to_csv(EV / "04_iem_6hr_max_group_examples.csv", index=False)
    out["tgroup_summary"] = summ

    # 4b HFMETAR near-real-time latency
    url = (f"{IEM}/cgi-bin/request/asos.py?{q}&data=tmpf&data=metar&hours=6&tz=UTC&format=onlycomma&missing=M"
           "&report_type=1&report_type=3&report_type=4")
    now = dt.datetime.now(UTC)
    st, _, body = http(url)
    (EV / "04_iem_recent_6h_metar_hfmetar.csv").write_bytes(body)
    r = pd.read_csv(io.BytesIO(body), dtype=str)
    lat = []
    for s in sts:
        for hf in [True, False]:
            rr = r[(r.station == s) & (r.metar.fillna("").str.contains("MADISHF") == hf)]
            if len(rr):
                last = pd.to_datetime(rr.valid.max()).tz_localize("UTC")
                lat.append({"station": s, "kind": "HFMETAR_5min" if hf else "METAR", "latest_valid_utc": str(last),
                            "queried_at_utc": now.isoformat(timespec="seconds"),
                            "latest_obs_age_min": round((now - last).total_seconds() / 60, 1)})
    save_csv("04_iem_recent_latency.csv", lat)
    out["recent_latency"] = lat

    # 4c 1-min / 5-min ASOS coverage and lag
    cov = []
    checks = ["2000-07-01", "2005-07-01", "2010-07-01", "2015-07-01", "2020-07-01", "2023-07-01", "2025-07-01", "2026-07-15"]
    for d in checks:
        d2 = (dt.date.fromisoformat(d) + dt.timedelta(days=1)).isoformat()
        for s in sts:
            for smp in ["1min", "5min"]:
                u = (f"{IEM}/cgi-bin/request/asos1min.py?station={s}&vars=tmpf&sts={d}T00:00Z&ets={d2}T00:00Z"
                     f"&sample={smp}&what=download&tz=UTC&delim=comma")
                st, _, b = http(u)
                lines = b.decode(errors="replace").splitlines()
                rows = [l for l in lines[1:] if l.strip()]
                nonmiss = [l for l in rows if not l.split(",")[-1].strip() in ("M", "")]
                cov.append({"station": s, "sample": smp, "date": d, "http": st, "rows": len(rows),
                            "rows_with_tmpf": len(nonmiss)})
                if d == "2026-07-15" and s == "NYC":
                    (EV / f"04_iem_asos{smp}_NYC_2026-07-15.csv").write_bytes(b)
    save_csv("04_iem_asos1min_5min_coverage.csv", cov)
    lag = []
    for s in sts:
        u = (f"{IEM}/cgi-bin/request/asos1min.py?station={s}&vars=tmpf&sts=2026-12-01T00:00Z&ets=2026-12-19T23:00Z"
             "&sample=1min&what=download&tz=UTC&delim=comma")
        now = dt.datetime.now(UTC)
        st, _, b = http(u)
        lines = [l for l in b.decode().splitlines()[1:] if l.strip()]
        last = lines[-1].split(",")[2] if lines else None
        lag.append({"station": s, "latest_1min_valid_utc": last, "queried_at_utc": now.isoformat(timespec="seconds"),
                    "lag_days": round((now - pd.to_datetime(last).tz_localize("UTC")).total_seconds() / 86400, 2) if last else None})
    save_csv("04_iem_asos1min_recent_lag.csv", lag)
    out["asos1min_lag"] = lag

    # 4d DSM
    dsm = {}
    for pil in ["DSMNYC", "DSMLGA", "DSMMDW", "DSMMIA"]:
        u = f"{IEM}/cgi-bin/afos/retrieve.py?pil={pil}&fmt=text&sdate=2026-07-14T00:00Z&edate=2026-07-17T12:00Z&order=asc&limit=999"
        st, _, b = http(u)
        (EV / f"04_iem_dsm_{pil}_2026-07-14_17.txt").write_bytes(b)
        txt = b.decode(errors="replace")
        prods = [p for p in txt.split("\x01") if pil in p]
        hdrs = [re.search(r"\n(\w{6} \w{4} \d{6})", p).group(1) for p in prods if re.search(r"\n(\w{6} \w{4} \d{6})", p)]
        # historical presence
        hist = {}
        for yr in ["2010", "2015", "2020", "2024"]:
            u2 = f"{IEM}/cgi-bin/afos/retrieve.py?pil={pil}&fmt=text&sdate={yr}-07-14T00:00Z&edate={yr}-07-17T12:00Z&order=asc&limit=999"
            st2, _, b2 = http(u2)
            hist[yr] = len([p for p in b2.decode(errors="replace").split("\x01") if pil in p])
        dsm[pil] = {"products_2026-07-14..17": len(prods), "wmo_headers": hdrs, "historical_product_counts_jul14_17": hist}
    out["dsm"] = dsm

    # 4e raw CLI with issuance timestamps, incl prelim and possible corrections
    cli = {}
    for pil in ["CLINYC", "CLIMDW", "CLIMIA", "CLILGA"]:
        u = f"{IEM}/cgi-bin/afos/retrieve.py?pil={pil}&fmt=zip&sdate=2026-07-01T00:00Z&edate=2026-08-01T12:00Z&order=asc&limit=9999"
        st, _, b = http(u)
        recs = []
        if st == 200 and b[:2] == b"PK":
            z = zipfile.ZipFile(io.BytesIO(b))
            (EV / f"04_iem_cli_{pil}_2026-07.zip").write_bytes(b)
            for n in sorted(z.namelist()):
                t = z.read(n).decode(errors="replace")
                h = re.search(r"\n(\w{4}\d\d \w{4} \d{6}(?: \w+)?)\n", t)
                summ = re.search(r"CLIMATE SUMMARY FOR ([A-Z]+ \d+ \d{4})", t)
                recs.append({"file": n, "wmo_header": h.group(1) if h else None,
                             "summary_for": summ.group(1) if summ else None,
                             "preliminary_as_of_4pm": "VALID TODAY AS OF" in t,
                             "correction": bool(re.search(r"\bCOR\b|CORRECT", t)),
                             "max": (re.search(r"MAXIMUM\s+(-?\d+)", t) or [None, None])[1]})
        rdf = pd.DataFrame(recs)
        if len(rdf):
            rdf.to_csv(EV / f"04_iem_cli_{pil}_2026-07_index.csv", index=False)
        cli[pil] = {"http": st, "n_products_jul2026": len(recs),
                    "n_preliminary": int(rdf.preliminary_as_of_4pm.sum()) if len(rdf) else 0,
                    "n_correction_flagged": int(rdf.correction.sum()) if len(rdf) else 0,
                    "n_distinct_summary_days": int(rdf.summary_for.nunique()) if len(rdf) else 0}
        # also save plain text sample
        u = f"{IEM}/cgi-bin/afos/retrieve.py?pil={pil}&fmt=text&sdate=2026-07-14T00:00Z&edate=2026-07-16T12:00Z&order=asc&limit=999"
        st, _, b = http(u)
        (EV / f"04_iem_cli_{pil}_sample_2026-07-14_16.txt").write_bytes(b)
    # corrections across a longer span: count COR products in 2025-2026
    for pil in ["CLINYC", "CLIMDW", "CLIMIA"]:
        u = f"{IEM}/cgi-bin/afos/retrieve.py?pil={pil}&fmt=zip&sdate=2025-01-01T00:00Z&edate=2026-12-19T00:00Z&order=asc&limit=9999"
        st, _, b = http(u)
        if st == 200 and b[:2] == b"PK":
            z = zipfile.ZipFile(io.BytesIO(b))
            n_cor = 0; n_all = 0; ex_cor = []
            finals = {}
            for n in sorted(z.namelist()):
                t = z.read(n).decode(errors="replace"); n_all += 1
                if re.search(r"\bCOR\b|CORRECTED", t):
                    n_cor += 1
                    if len(ex_cor) < 3: ex_cor.append(n)
                if "VALID TODAY AS OF" in t:
                    continue
                s = re.search(r"CLIMATE SUMMARY FOR ([A-Z]+ \d+ \d{4})", t)
                mx = re.search(r"MAXIMUM\s+(-?\d+)", t)
                if s and mx:
                    finals.setdefault(s.group(1), []).append(int(mx.group(1)))
            multi = {k: v for k, v in finals.items() if len(v) > 1}
            diff = {k: v for k, v in multi.items() if len(set(v)) > 1}
            cli[pil].update({"n_products_2025_to_2026": n_all, "n_corrected_2025_to_2026": n_cor,
                             "corrected_examples": ex_cor, "days_with_multiple_final_reports": len(multi),
                             "days_where_final_reports_disagree_on_max": len(diff),
                             "disagree_examples": dict(list(diff.items())[:5])})
    out["cli"] = cli
    save_json("04_iem_summary.json", out)
    return out


def main():
    t0 = time.time()
    only = sys.argv[1:]  # optional subset: 1 2 3 4
    res = {}
    if not only or "1" in only:
        res["depth"] = part1_archive_depth()
    if not only or "2" in only:
        part2_lag()
    if not only or "3" in only:
        part3_byterange()
    if not only or "4" in only:
        part4_iem()
    manifest = []
    for p in sorted(EV.iterdir()):
        manifest.append({"file": p.name, "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    save_json("00_manifest.json", {"generated_at_utc": dt.datetime.now(UTC).isoformat(),
                                  "runtime_s": round(time.time() - t0, 1), "files": manifest})
    log("done in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
