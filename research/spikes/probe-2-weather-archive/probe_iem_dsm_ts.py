#!/usr/bin/env python3
"""DSM issuance timestamps: afos retrieve fmt=zip (filenames carry YYYYMMDDHHMM) and afos list API."""
import io, json, zipfile, urllib.request, csv
from pathlib import Path
EV = Path(__file__).resolve().parent / "evidence"
IEM = "https://mesonet.agron.iastate.edu"
UA = {"User-Agent": "probe-2-weather-archive/1.0 (research; anonymous)"}
def get(u):
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
res = {}
rows = []
for pil in ["DSMNYC", "DSMLGA", "DSMMDW", "DSMMIA"]:
    u = f"{IEM}/cgi-bin/afos/retrieve.py?pil={pil}&fmt=zip&sdate=2026-12-10T00:00Z&edate=2026-12-19T12:00Z&order=asc&limit=999"
    st, b = get(u)
    names = []
    if st == 200 and b[:2] == b"PK":
        z = zipfile.ZipFile(io.BytesIO(b)); names = sorted(z.namelist())
        (EV / f"04_iem_dsm_{pil}_recent_2026-12.zip").write_bytes(b)
    rows.append({"pil": pil, "url": u, "http": st, "n_files": len(names), "filenames": " ".join(names)})
    u2 = f"{IEM}/api/1/nws/afos/list.json?pil={pil}"
    st2, b2 = get(u2)
    res[pil] = {"zip": rows[-1], "list_api": {"url": u2, "http": st2, "head": b2.decode(errors='replace')[:700]}}
with open(EV / "04_iem_dsm_zip_timestamps.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
(EV / "04_iem_dsm_list_api.json").write_text(json.dumps(res, indent=1))
for r in rows: print(r["pil"], r["http"], r["n_files"], r["filenames"][:600])
for p, v in res.items(): print(p, v["list_api"]["http"], v["list_api"]["head"][:500])
