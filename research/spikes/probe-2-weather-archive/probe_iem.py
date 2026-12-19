#!/usr/bin/env python3
"""Probe 2 / Step 4: IEM ASOS/METAR T-group precision, 5-min HFMETAR, 1-min/5-min ASOS, DSM, raw CLI.

Bounded: fixed windows, per-request timeout 60s, total wall-clock budget ~150s (remaining checks skipped and logged).
Writes evidence/04_iem_*.  Run: .venv/bin/python probe_iem.py
Stations: NYC (KNYC), LGA (KLGA), MDW (KMDW), MIA (KMIA).
Windows: recent 2026-12-10..2026-12-18 ; 1-year-old 2025-12-10..2025-12-18.
"""
from __future__ import annotations
import csv, datetime as dt, io, json, re, sys, time, urllib.request, urllib.error, zipfile
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
EV = ROOT / "evidence"; EV.mkdir(exist_ok=True)
IEM = "https://mesonet.agron.iastate.edu"
UA = {"User-Agent": "probe-2-weather-archive/1.0 (research; anonymous)"}
UTC = dt.timezone.utc
STS = ["NYC", "LGA", "MDW", "MIA"]
T0 = time.time(); BUDGET = 150
LOG = []

def http(url, timeout=60):
    t = time.time()
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            b = r.read(); st = r.status; hd = dict(r.headers)
    except urllib.error.HTTPError as e:
        st, hd, b = e.code, dict(e.headers), e.read()
    except Exception as e:
        st, hd, b = -1, {}, str(e).encode()
    LOG.append({"url": url, "http": st, "bytes": len(b), "s": round(time.time() - t, 2)})
    return st, hd, b

def left():
    return BUDGET - (time.time() - T0)

def save_csv(name, rows):
    pd.DataFrame(rows).to_csv(EV / name, index=False)

T_RE = re.compile(r"\bT([01])(\d{3})([01])(\d{3})\b")
SIX_RE = re.compile(r"\b1([01])(\d{3})\b")
BODY_RE = re.compile(r"\s(M?\d\d)/(M?\d\d|//)?(?=\s|$)")

def c_from(s, v):
    return (-1 if s == "1" else 1) * int(v) / 10

def parse_metar(m):
    res = {"tgroup_tmpc": None, "body_tmpc": None, "six_hr_max_tmpc": None, "is_hfmetar": "MADISHF" in m}
    t = T_RE.search(m)
    if t: res["tgroup_tmpc"] = c_from(t.group(1), t.group(2))
    pre = m.split(" RMK")[0]
    b = BODY_RE.findall(pre)
    if b:
        bb = b[-1][0]
        res["body_tmpc"] = (-1 if bb.startswith("M") else 1) * int(bb.lstrip("M"))
    if " RMK" in m:
        s = SIX_RE.search(m.split(" RMK", 1)[1])
        if s: res["six_hr_max_tmpc"] = c_from(s.group(1), s.group(2))
    return res

def asos_url(sts, y1, m1, d1, y2, m2, d2, extra=""):
    q = "&".join(f"station={s}" for s in sts)
    return (f"{IEM}/cgi-bin/request/asos.py?{q}&data=tmpf&data=max_tmpf_6hr&data=metar"
            f"&year1={y1}&month1={m1}&day1={d1}&year2={y2}&month2={m2}&day2={d2}"
            "&tz=UTC&format=onlycomma&missing=M&report_type=1&report_type=3&report_type=4" + extra)

out = {"probed_at_utc": dt.datetime.now(UTC).isoformat(timespec="seconds")}

# ---------------- 4a: raw METAR + T-group vs body vs tmpf ----------------
windows = {"recent_2026-12-10..18": (2026, 12, 10, 2026, 12, 19), "old_2025-12-10..18": (2025, 12, 10, 2025, 12, 19)}
summ, examples, six_ex = [], [], []
for wname, (y1, m1, d1, y2, m2, d2) in windows.items():
    u = asos_url(STS, y1, m1, d1, y2, m2, d2)
    st, _, b = http(u)
    (EV / f"04_iem_asos_metar_hfmetar_{wname}.csv").write_bytes(b)
    if st != 200: continue
    df = pd.read_csv(io.BytesIO(b), dtype=str)
    p = df.metar.fillna("").apply(parse_metar).apply(pd.Series)
    df = pd.concat([df, p], axis=1)
    df["tmpf_num"] = pd.to_numeric(df.tmpf, errors="coerce")
    df["m6"] = pd.to_numeric(df["max_tmpf_6hr"], errors="coerce") if "max_tmpf_6hr" in df.columns else float("nan")
    df["tg_f"] = df.tgroup_tmpc * 1.8 + 32
    df["body_f"] = df.body_tmpc * 1.8 + 32
    df["window"] = wname
    for (s, hf), g in df.groupby(["station", "is_hfmetar"]):
        gg = g.dropna(subset=["tgroup_tmpc", "body_tmpc"])
        off = gg[(gg.body_f.round() - gg.tg_f.round()).abs() >= 1]
        wt = gg.dropna(subset=["tmpf_num"])
        follows_t = wt[(wt.tmpf_num - wt.tg_f).abs() <= 0.11]
        follows_body = wt[(wt.tmpf_num - wt.body_f).abs() <= 0.11]
        summ.append({"window": wname, "station": s, "kind": "HFMETAR_5min" if hf else "METAR_hourly_or_special",
            "rows": len(g), "rows_with_T_group": int(g.tgroup_tmpc.notna().sum()),
            "tmpf_missing": int(g.tmpf_num.isna().sum()),
            "tmpf_non_integer": int((g.tmpf_num.dropna() % 1 != 0).sum()),
            "rows_body_rounds_to_different_F_than_Tgroup": int(len(off)),
            "tmpf_matches_Tgroup_within_0.11F": int(len(follows_t)),
            "tmpf_matches_wholeC_body_within_0.11F": int(len(follows_body)),
            "tmpf_present_rows_with_T_and_body": int(len(wt)),
            "rows_with_6hr_max_group": int(g.six_hr_max_tmpc.notna().sum()),
            "rows_max_tmpf_6hr_col_nonnull": int(g.m6.notna().sum())})
    ex = df[((df.body_f.round() - df.tg_f.round()).abs() >= 1)].dropna(subset=["tgroup_tmpc", "body_tmpc"])
    ex = ex.groupby(["station", "is_hfmetar"]).head(2)
    examples.append(ex[["window", "station", "valid", "tmpf", "body_tmpc", "body_f", "tgroup_tmpc", "tg_f", "is_hfmetar", "metar"]])
    sx = df[df.six_hr_max_tmpc.notna()].groupby("station").head(2)
    six_ex.append(sx[[c for c in ["window", "station", "valid", "tmpf", "max_tmpf_6hr", "tgroup_tmpc", "six_hr_max_tmpc", "metar"] if c in sx.columns]])
save_csv("04_iem_tgroup_vs_body_summary.csv", summ)
if examples: pd.concat(examples).to_csv(EV / "04_iem_tgroup_vs_body_examples.csv", index=False)
if six_ex: pd.concat(six_ex).to_csv(EV / "04_iem_6hr_max_group_examples.csv", index=False)
out["tgroup_summary"] = summ

# ---------------- 4b: near-real-time latency of HFMETAR / METAR ----------------
u = (f"{IEM}/cgi-bin/request/asos.py?" + "&".join(f"station={s}" for s in STS) +
     "&data=tmpf&data=metar&hours=6&tz=UTC&format=onlycomma&missing=M&report_type=1&report_type=3&report_type=4")
now = dt.datetime.now(UTC); st, _, b = http(u)
(EV / "04_iem_recent_6h_metar_hfmetar.csv").write_bytes(b)
lat = []
if st == 200:
    r = pd.read_csv(io.BytesIO(b), dtype=str)
    for s in STS:
        for hf in (True, False):
            rr = r[(r.station == s) & (r.metar.fillna("").str.contains("MADISHF") == hf)]
            if len(rr):
                last = pd.to_datetime(rr.valid.max()).tz_localize("UTC")
                lat.append({"station": s, "kind": "HFMETAR_5min" if hf else "METAR", "latest_valid_utc": str(last),
                            "queried_at_utc": now.isoformat(timespec="seconds"),
                            "latest_obs_age_min": round((now - last).total_seconds() / 60, 1)})
save_csv("04_iem_recent_latency.csv", lat); out["recent_latency"] = lat

# ---------------- 4c: 1-min / 5-min ASOS endpoints ----------------
ep = []
for u in [f"{IEM}/cgi-bin/request/asos5min.py?station=NYC",
          f"{IEM}/cgi-bin/request/asos1min.py?station=NYC&vars=tmpf&sts=2026-12-15T00:00Z&ets=2026-12-16T00:00Z&sample=1min&what=download&tz=UTC&delim=comma",
          f"{IEM}/cgi-bin/request/asos1min.py?station=NYC&vars=tmpf&sts=2026-12-15T00:00Z&ets=2026-12-16T00:00Z&sample=5min&what=download&tz=UTC&delim=comma"]:
    st, hd, b = http(u)
    ep.append({"url": u, "http": st, "content_type": hd.get("Content-Type"), "bytes": len(b),
               "first_lines": " | ".join(b.decode(errors="replace").splitlines()[:3])[:300]})
save_csv("04_iem_asos1min_endpoint_checks.csv", ep); out["asos1min_endpoints"] = ep

cov = []
for d in ["2005-12-15", "2010-12-15", "2015-12-15", "2020-12-15", "2023-12-15", "2025-12-15", "2026-12-15"]:
    d2 = (dt.date.fromisoformat(d) + dt.timedelta(days=1)).isoformat()
    for s in STS:
        for smp in ["1min", "5min"]:
            if left() < 40: cov.append({"station": s, "sample": smp, "date": d, "http": "SKIPPED_BUDGET"}); continue
            u = (f"{IEM}/cgi-bin/request/asos1min.py?station={s}&vars=tmpf&sts={d}T00:00Z&ets={d2}T00:00Z"
                 f"&sample={smp}&what=download&tz=UTC&delim=comma")
            st, _, b = http(u, timeout=45)
            lines = b.decode(errors="replace").splitlines()
            hdr = lines[0] if lines else ""
            rows = [l for l in lines[1:] if l.strip()]
            vals = [l.split(",")[-1].strip() for l in rows]
            nonmiss = [v for v in vals if v not in ("M", "")]
            nonint = [v for v in nonmiss if "." in v and not v.endswith(".0")]
            cov.append({"station": s, "sample": smp, "date": d, "http": st, "header": hdr, "rows": len(rows),
                        "rows_with_tmpf": len(nonmiss), "non_integer_tmpf_values": len(nonint),
                        "sample_values": " ".join(nonmiss[:5])})
            if d in ("2026-12-15", "2025-12-15") and s == "NYC":
                (EV / f"04_iem_asos{smp}_NYC_{d}.csv").write_bytes(b)
save_csv("04_iem_asos1min_5min_coverage.csv", cov)

lag = []
for s in STS:
    for smp in ["1min", "5min"]:
        u = (f"{IEM}/cgi-bin/request/asos1min.py?station={s}&vars=tmpf&sts=2026-10-01T00:00Z&ets=2026-12-19T23:59Z"
             f"&sample={smp}&what=download&tz=UTC&delim=comma")
        now = dt.datetime.now(UTC); st, _, b = http(u, timeout=60)
        lines = [l for l in b.decode(errors="replace").splitlines()[1:] if l.strip()]
        good = [l for l in lines if l.split(",")[-1].strip() not in ("M", "")]
        last = good[-1].split(",")[2] if good else None
        lag.append({"station": s, "sample": smp, "http": st, "rows": len(lines), "rows_with_tmpf": len(good),
                    "latest_valid_utc": last, "queried_at_utc": now.isoformat(timespec="seconds"),
                    "lag_days": round((now - pd.to_datetime(last).tz_localize("UTC")).total_seconds() / 86400, 2) if last else None})
save_csv("04_iem_asos1min_5min_recent_lag.csv", lag); out["asos1min_5min_lag"] = lag

# ---------------- 4d: DSM ----------------
dsm = {}
for pil in ["DSMNYC", "DSMLGA", "DSMMDW", "DSMMIA"]:
    rec = {}
    for label, (sd, ed) in {"recent_2026-12": ("2026-12-10T00:00Z", "2026-12-19T12:00Z"),
                            "old_2025-12": ("2025-12-10T00:00Z", "2025-12-19T12:00Z")}.items():
        u = f"{IEM}/cgi-bin/afos/retrieve.py?pil={pil}&fmt=text&sdate={sd}&edate={ed}&order=asc&limit=999"
        st, _, b = http(u)
        (EV / f"04_iem_dsm_{pil}_{label}.txt").write_bytes(b)
        txt = b.decode(errors="replace")
        prods = [p for p in txt.split("\x01") if pil in p]
        hdrs = [re.search(r"\n(\w{6} \w{4} \d{6})", p).group(1) for p in prods if re.search(r"\n(\w{6} \w{4} \d{6})", p)]
        rec[label] = {"http": st, "n_products": len(prods), "wmo_headers": hdrs[:12]}
        if label == "recent_2026-12" and prods:
            rec["sample_product"] = prods[-1].strip()[:600]
    hist = {}
    for yr in ["2005", "2010", "2015", "2020", "2024"]:
        u2 = f"{IEM}/cgi-bin/afos/retrieve.py?pil={pil}&fmt=text&sdate={yr}-12-10T00:00Z&edate={yr}-12-13T12:00Z&order=asc&limit=999"
        st2, _, b2 = http(u2)
        hist[yr] = len([p for p in b2.decode(errors="replace").split("\x01") if pil in p])
    rec["historical_product_counts_dec10_13"] = hist
    dsm[pil] = rec
out["dsm"] = dsm

# IEM daily summary JSON (includes max temp fields?) — check schema
dj = {}
for s in ["NYC", "MDW", "MIA"]:
    u = f"{IEM}/api/1/daily.json?station={s}&network={'NY' if s=='NYC' else ('IL' if s=='MDW' else 'FL')}_ASOS&year=2026&month=12"
    st, _, b = http(u)
    try:
        j = json.loads(b); rows = j.get("data", [])
        dj[s] = {"http": st, "n": len(rows), "keys": sorted(rows[0].keys()) if rows else [], "last_row": rows[-1] if rows else None}
    except Exception as e:
        dj[s] = {"http": st, "error": str(e), "head": b[:200].decode(errors="replace")}
out["daily_json"] = dj

# ---------------- 4e: raw CLI text with issuance timestamps ----------------
cli = {}
for pil in ["CLINYC", "CLILGA", "CLIMDW", "CLIMIA"]:
    rec = {}
    for label, (sd, ed) in {"recent_2026-12": ("2026-12-10T00:00Z", "2026-12-19T12:00Z"),
                            "old_2025-12": ("2025-12-10T00:00Z", "2025-12-19T12:00Z")}.items():
        u = f"{IEM}/cgi-bin/afos/retrieve.py?pil={pil}&fmt=zip&sdate={sd}&edate={ed}&order=asc&limit=9999"
        st, _, b = http(u)
        items = []
        if st == 200 and b[:2] == b"PK":
            z = zipfile.ZipFile(io.BytesIO(b))
            (EV / f"04_iem_cli_{pil}_{label}.zip").write_bytes(b)
            for n in sorted(z.namelist()):
                t = z.read(n).decode(errors="replace")
                h = re.search(r"\n(\w{6} \w{4} \d{6}(?: \w+)?)", t)
                s = re.search(r"CLIMATE SUMMARY FOR ([A-Z]+ \d+ \d{4})", t)
                mx = re.search(r"^\s*MAXIMUM\s+(-?\d+)", t, re.M)
                items.append({"file": n, "wmo_header": h.group(1) if h else None,
                              "summary_for": s.group(1) if s else None,
                              "preliminary": "VALID TODAY AS OF" in t or "VALID AS OF" in t,
                              "corrected": bool(re.search(r"\bCOR\b|CORRECTED", t)),
                              "max": mx.group(1) if mx else None})
        rec[label] = {"http": st, "n_products": len(items), "products": items}
    # nwstext API alternative
    u = f"{IEM}/api/1/nwstext/{pil}"
    st, _, b = http(u)
    rec["api_nwstext_latest"] = {"url": u, "http": st, "head": b.decode(errors="replace")[:300]}
    u = f"{IEM}/json/afos_list.json?pil={pil}&limit=5"
    st, _, b = http(u)
    rec["json_afos_list"] = {"url": u, "http": st, "head": b.decode(errors="replace")[:400]}
    cli[pil] = rec
out["cli"] = cli

out["requests"] = LOG
out["runtime_s"] = round(time.time() - T0, 1)
(EV / "04_iem_summary.json").write_text(json.dumps(out, indent=2, default=str))
print("done", out["runtime_s"], "s; requests:", len(LOG), "non200:", [(l["url"][:90], l["http"]) for l in LOG if l["http"] != 200])
