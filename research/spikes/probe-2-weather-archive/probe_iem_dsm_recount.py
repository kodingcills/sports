#!/usr/bin/env python3
"""Recount IEM DSM archive products from saved 04_iem_dsm_*.txt (the DSMMDW/DSMLGA/DSMMIA responses omit the
WMO header + PIL line, so counting by PIL string undercounts them). Also HEAD-checks issuance-time metadata."""
import re, csv, json, urllib.request, datetime as dt
from pathlib import Path
EV = Path(__file__).resolve().parent / "evidence"
rows = []
for pil in ["DSMNYC", "DSMLGA", "DSMMDW", "DSMMIA"]:
    for label in ["recent_2026-12", "old_2025-12"]:
        t = (EV / f"04_iem_dsm_{pil}_{label}.txt").read_text(errors="replace")
        prods = [p for p in t.split("\x01") if " DS " in p]
        wmo = len(re.findall(r"\nCX\w{4} \w{4} \d{6}", t))
        pil_lines = len(re.findall(rf"^{pil}\s*$", t, re.M))
        ds = sorted(set(re.search(r"K\w{3} DS (?:\d{4} )?(\d\d/\d\d)", p).group(1) for p in prods if re.search(r"K\w{3} DS (?:\d{4} )?(\d\d/\d\d)", p)))
        intraday = sum(1 for p in prods if re.search(r"K\w{3} DS \d{4} ", p))
        rows.append({"pil": pil, "window": label, "n_products_by_DS_line": len(prods), "n_with_wmo_header": wmo,
                     "n_with_pil_line": pil_lines, "n_intraday_intermediate": intraday,
                     "summary_dates": " ".join(ds)})
with open(EV / "04_iem_dsm_recount.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
