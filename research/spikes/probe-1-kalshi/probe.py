#!/usr/bin/env python3
"""Probe 1: Kalshi Weather API & NWS CLI Settlement Oracle.

Runs live, unauthenticated checks against Kalshi's public REST API and the
Iowa Environmental Mesonet (IEM) CLI archives, and writes raw evidence to
./evidence/. Standard library + requests only.

Usage:  python3 probe.py
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import os
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from zoneinfo import ZoneInfo

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.join(HERE, "evidence")
RAW = os.path.join(EV, "cli_raw")
DOCS = os.path.join(HERE, "docs")
KB = "https://api.elections.kalshi.com/trade-api/v2"
IEM = "https://mesonet.agron.iastate.edu"
UTC = dt.timezone.utc

# US daily-high series discovered from GET /series?category=Climate and Weather.
# series -> (CLI PIL parsed from rules_primary, IEM station id, IANA tz, std UTC offset h)
SERIES = {
    "KXHIGHNY":   ("CLINYC", "KNYC", "America/New_York", -5),
    "KXHIGHCHI":  ("CLIMDW", "KMDW", "America/Chicago", -6),
    "KXHIGHMIA":  ("CLIMIA", "KMIA", "America/New_York", -5),
    "KXHIGHAUS":  ("CLIAUS", "KAUS", "America/Chicago", -6),
    "KXHIGHLAX":  ("CLILAX", "KLAX", "America/Los_Angeles", -8),
    "KXHIGHDEN":  ("CLIDEN", "KDEN", "America/Denver", -7),
    "KXHIGHPHIL": ("CLIPHL", "KPHL", "America/New_York", -5),
    "KXHIGHTATL": ("CLIATL", "KATL", "America/New_York", -5),
    "KXHIGHTBOS": ("CLIBOS", "KBOS", "America/New_York", -5),
    "KXHIGHTDC":  ("CLIDCA", "KDCA", "America/New_York", -5),
    "KXHIGHTDAL": ("CLIDFW", "KDFW", "America/Chicago", -6),
    "KXHIGHTHOU": ("CLIHOU", "KHOU", "America/Chicago", -6),
    "KXHIGHTSEA": ("CLISEA", "KSEA", "America/Los_Angeles", -8),
    "KXHIGHTSFO": ("CLISFO", "KSFO", "America/Los_Angeles", -8),
    "KXHIGHTPHX": ("CLIPHX", "KPHX", "America/Phoenix", -7),
    "KXHIGHTLV":  ("CLILAS", "KLAS", "America/Los_Angeles", -8),
    "KXHIGHTMIN": ("CLIMSP", "KMSP", "America/Chicago", -6),
    "KXHIGHTSATX": ("CLISAT", "KSAT", "America/Chicago", -6),
    "KXHIGHTOKC": ("CLIOKC", "KOKC", "America/Chicago", -6),
    "KXHIGHTNOLA": ("CLIMSY", "KMSY", "America/Chicago", -6),
    "KXHIGHTSAN": ("CLISAN", "KSAN", "America/Los_Angeles", -8),
    "KXHIGHTEWR": ("CLIEWR", "KEWR", "America/New_York", -5),
    "KXHIGHTTTN": ("CLITTN", "KTTN", "America/New_York", -5),
}
ORACLE_START = dt.date(2025, 1, 1)   # oracle window start (event climate date)
MIN_GAP_S = 0.15

S = requests.Session()
S.headers.update({"User-Agent": "probe-1-kalshi/1.0 (research; unauthenticated)", "Accept": "*/*"})
_last = [0.0]
REQUEST_LOG = []


def get(url, params=None, tries=8, binary=False):
    for i in range(tries):
        wait = MIN_GAP_S - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        try:
            r = S.get(url, params=params, timeout=90)
        except requests.RequestException as e:
            _last[0] = time.time()
            time.sleep(2 + 2 * i)
            continue
        _last[0] = time.time()
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 + 2 * i)
            continue
        return r
    return r


def jdump(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, ensure_ascii=False)
        f.write("\n")


def parse_ts(s):
    if not s:
        return None
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def paged(path, params):
    out, cur = [], ""
    while True:
        p = dict(params)
        if cur:
            p["cursor"] = cur
        r = get(KB + path, p)
        if r.status_code != 200:
            raise RuntimeError(f"{path} {p} -> {r.status_code} {r.text[:200]}")
        d = r.json()
        out += d.get("markets", d.get("trades", []))
        cur = d.get("cursor") or ""
        if not cur:
            return out


# ---------------------------------------------------------------- 1. auth
def check_auth(sample_hist_ticker, sample_live_ticker):
    checks = [
        ("GET /series?category=Climate and Weather", "/series", {"category": "Climate and Weather"}),
        ("GET /series/KXHIGHNY", "/series/KXHIGHNY", None),
        ("GET /markets?series_ticker=KXHIGHNY", "/markets", {"series_ticker": "KXHIGHNY", "limit": 5}),
        ("GET /events?series_ticker=KXHIGHNY", "/events", {"series_ticker": "KXHIGHNY", "limit": 5}),
        ("GET /historical/cutoff", "/historical/cutoff", None),
        ("GET /historical/markets?series_ticker=KXHIGHNY", "/historical/markets", {"series_ticker": "KXHIGHNY", "limit": 5}),
        ("GET /historical/markets/{hist_ticker}", f"/historical/markets/{sample_hist_ticker}", None),
        ("GET /historical/markets/{hist_ticker}/candlesticks", f"/historical/markets/{sample_hist_ticker}/candlesticks",
         {"start_ts": 1761000000, "end_ts": 1761300000, "period_interval": 60}),
        ("GET /historical/trades?ticker={hist_ticker}", "/historical/trades", {"ticker": sample_hist_ticker, "limit": 5}),
        ("GET /markets/{live_settled_ticker}", f"/markets/{sample_live_ticker}", None),
        ("GET /series/KXHIGHNY/markets/{live_settled_ticker}/candlesticks",
         f"/series/KXHIGHNY/markets/{sample_live_ticker}/candlesticks",
         {"start_ts": 1797200000, "end_ts": 1797600000, "period_interval": 60}),
        ("GET /markets/trades?ticker={live_settled_ticker}", "/markets/trades", {"ticker": sample_live_ticker, "limit": 5}),
        ("GET /markets/{live_ticker}/orderbook", f"/markets/{sample_live_ticker}/orderbook", None),
        ("GET /series/fee_changes?show_historical=true", "/series/fee_changes", {"show_historical": "true"}),
        ("GET /historical/fills (user-scoped)", "/historical/fills", None),
        ("GET /historical/orders (user-scoped)", "/historical/orders", None),
    ]
    rows = []
    for label, path, params in checks:
        r = get(KB + path, params)
        rows.append({
            "check": label,
            "url": r.url,
            "http_status": r.status_code,
            "auth_headers_sent": "none",
            "bytes": len(r.content),
            "body_prefix": r.text[:160].replace("\n", " "),
        })
    jdump(os.path.join(EV, "auth_checks.json"), rows)
    return rows


# ------------------------------------------------------- 2. series discovery
def discover_series():
    r = get(KB + "/series", {"category": "Climate and Weather"})
    d = r.json()
    jdump(os.path.join(EV, "series_climate_weather_list.json"), d)
    highs = [s for s in d.get("series", []) if re.search(r"HIGH", s["ticker"])]
    return d, highs


def series_meta(tickers):
    out = {}
    for t in tickers:
        r = get(KB + f"/series/{t}")
        if r.status_code == 200:
            out[t] = r.json().get("series")
    jdump(os.path.join(EV, "series_metadata_high_temp.json"), out)
    return out


# -------------------------------------------------------- 3. markets download
def all_markets_for_series(s):
    hist = paged("/historical/markets", {"series_ticker": s, "limit": 1000})
    live = paged("/markets", {"series_ticker": s, "limit": 1000})
    by = {}
    for m in hist:
        m["_source_endpoint"] = "historical"
        by[m["ticker"]] = m
    for m in live:
        if m["ticker"] not in by:
            m["_source_endpoint"] = "live"
            by[m["ticker"]] = m
    return list(by.values()), len(hist), len(live)


MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}


def event_date(event_ticker):
    m = re.search(r"-(\d{2})([A-Z]{3})(\d{2})$", event_ticker)
    if not m:
        return None
    return dt.date(2000 + int(m.group(1)), MONTHS[m.group(2)], int(m.group(3)))


# ------------------------------------------------------------- 4. candles
def candles_for(series, m, historical):
    st = int(parse_ts(m["open_time"]).timestamp()) - 3600
    en = int(parse_ts(m["close_time"]).timestamp()) + 3600
    path = f"/historical/markets/{m['ticker']}/candlesticks" if historical else f"/series/{series}/markets/{m['ticker']}/candlesticks"
    r = get(KB + path, {"start_ts": st, "end_ts": en, "period_interval": 60})
    return r, path


def bid_ask_present(c):
    yb, ya = c.get("yes_bid") or {}, c.get("yes_ask") or {}
    vals = [v for k, v in list(yb.items()) + list(ya.items()) if v is not None]
    return bool(vals)


# ------------------------------------------------------------- 5. fees
def fee_evidence(smeta):
    res = {"series_fee_fields": {t: {"fee_type": s.get("fee_type"), "fee_multiplier": s.get("fee_multiplier")}
                                 for t, s in sorted(smeta.items())}}
    r = get(KB + "/series/fee_changes", {"show_historical": "true"})
    fc = r.json() if r.status_code == 200 else {"http_status": r.status_code, "body": r.text[:300]}
    arr = fc.get("series_fee_change_arr", []) if isinstance(fc, dict) else []
    res["fee_changes_http_status"] = r.status_code
    res["fee_changes_total_rows"] = len(arr)
    res["fee_changes_for_high_temp_series"] = [x for x in arr if x.get("series_ticker") in SERIES or "HIGH" in x.get("series_ticker", "")]
    jdump(os.path.join(EV, "kalshi_series_fee_changes.json"), fc)
    # official fee schedule PDF (kalshi.com may rate-limit scripted clients)
    pdf_path = os.path.join(EV, "kalshi-fee-schedule.pdf")
    attempts = []
    for ua in ["Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"]:
        rr = requests.get("https://kalshi.com/docs/kalshi-fee-schedule.pdf", headers={"User-Agent": ua}, timeout=60)
        attempts.append({"url": "https://kalshi.com/docs/kalshi-fee-schedule.pdf", "status": rr.status_code,
                         "content_type": rr.headers.get("content-type")})
        if rr.status_code == 200 and rr.content[:4] == b"%PDF":
            with open(pdf_path, "wb") as f:
                f.write(rr.content)
    res["fee_schedule_pdf_attempts"] = attempts
    txt_path = os.path.join(DOCS, "kalshi-fee-schedule.txt")
    if os.path.exists(pdf_path):
        os.system(f"pdftotext -layout {pdf_path} {txt_path}")
    if os.path.exists(txt_path):
        t = open(txt_path, errors="replace").read()
        res["fee_schedule_text_source"] = "evidence/kalshi-fee-schedule.pdf -> docs/kalshi-fee-schedule.txt"
        res["fee_schedule_formula_lines"] = [l.strip() for l in t.splitlines() if re.search(r"fees = |^P = |^C = |^M = |round up|Last updated", l)]
        res["fee_schedule_mentions_high_temp_series"] = sorted(set(re.findall(r"\bKX?HIGH\w*", t)))
        res["fee_schedule_effective"] = re.findall(r"Last updated and effective: ([A-Za-z]+ \d+, \d{4})", t)[:1]
    else:
        res["fee_schedule_text_source"] = None
    jdump(os.path.join(EV, "fee_evidence.json"), res)
    return res


# ------------------------------------------------------------- 6. CLI parsing
MON_FULL = {m: i for i, m in enumerate(["JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST",
                                        "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER"], 1)}


def parse_cli_text(text, fallback_year):
    lines = text.split("\n")
    rec = {"wmo_header": None, "wmo_bbb": None, "pil": None, "corrected_flag": False,
           "preliminary": False, "summary_date": None, "high": None, "high_raw": None,
           "body_issued_line": None, "station_line": None}
    for i, l in enumerate(lines):
        m = re.match(r"^([A-Z]{4}\d{2}) (\w{4}) (\d{6})(?: ([A-Z]{3}))?\s*$", l)
        if m and i + 1 < len(lines):
            rec["wmo_header"] = f"{m.group(1)} {m.group(2)} {m.group(3)}" + (f" {m.group(4)}" if m.group(4) else "")
            rec["wmo_bbb"] = m.group(4)
            rec["cccc"] = m.group(2)
            rec["wmo_ddhhmm"] = m.group(3)
            rec["pil"] = lines[i + 1].strip()
            break
    if re.search(r"^\s*CORRECTED", text, re.M) or (rec["wmo_bbb"] or "").startswith("CC"):
        rec["corrected_flag"] = True
    if "VALID TODAY AS OF" in text or "VALID AS OF" in text:
        rec["preliminary"] = True
    m = re.search(r"CLIMATE SUMMARY FOR ([A-Z]+) (\d+) (\d{4})", text)
    if m:
        rec["summary_date"] = dt.date(int(m.group(3)), MON_FULL[m.group(1)], int(m.group(2))).isoformat()
        rec["station_line"] = m.group(0)
    m = re.search(r"^\s*MAXIMUM\s+(-?\d+|MM|M)R?(?:\s|$)(.*)$", text, re.M)
    if m:
        rec["high_raw"] = m.group(1)
        rec["high"] = int(m.group(1)) if re.fullmatch(r"-?\d+", m.group(1)) else None
        rec["high_record_flag"] = "R" in m.group(2)[:8]
    # body issuance line e.g. "230 AM EDT FRI OCT 23 2026"
    m = re.search(r"^\s*(\d{3,4} [AP]M [A-Z]{3} [A-Z]{3} [A-Z]{3} \d+ \d{4})\s*$", text, re.M)
    if m:
        rec["body_issued_line"] = m.group(1)
    return rec


def fetch_cli_archive(pil, start, end):
    """Download every AFOS product for a PIL in [start, end] via IEM zip; dedupe identical texts."""
    url = f"{IEM}/cgi-bin/afos/retrieve.py"
    params = {"pil": pil, "fmt": "zip", "limit": 9999, "sdate": start.isoformat(), "edate": end.isoformat()}
    r = get(url, params)
    if r.status_code != 200:
        raise RuntimeError(f"AFOS {pil} {r.status_code}")
    os.makedirs(RAW, exist_ok=True)
    z = zipfile.ZipFile(io.BytesIO(r.content))
    outdir = os.path.join(RAW, pil)
    os.makedirs(outdir, exist_ok=True)
    seen = {}
    for info in z.infolist():
        raw = z.read(info)
        text = raw.decode("utf-8", "replace")
        key = text.strip()
        fm = re.search(r"_(\d{12})\.txt$", info.filename)
        fts = fm.group(1) if fm else None
        if key in seen:
            seen[key]["filenames"].append(info.filename)
            continue
        rec = parse_cli_text(text, start.year)
        rec["pil_req"] = pil
        rec["filenames"] = [info.filename]
        rec["filename_ts"] = fts
        # transmission timestamp: WMO header DDHHMM (UTC) anchored on IEM filename timestamp (UTC)
        tx = None
        if fts and rec.get("wmo_ddhhmm"):
            base = dt.datetime.strptime(fts, "%Y%m%d%H%M").replace(tzinfo=UTC)
            dd = int(rec["wmo_ddhhmm"][:2]); hh = int(rec["wmo_ddhhmm"][2:4]); mi = int(rec["wmo_ddhhmm"][4:6])
            cand = base.replace(day=1)  # placeholder
            # choose month/year so that day dd is closest to filename ts
            best = None
            for shift in (-1, 0, 1):
                y, mo = base.year, base.month + shift
                if mo == 0:
                    y, mo = y - 1, 12
                if mo == 13:
                    y, mo = y + 1, 1
                try:
                    c = dt.datetime(y, mo, dd, hh, mi, tzinfo=UTC)
                except ValueError:
                    continue
                if best is None or abs((c - base).total_seconds()) < abs((best - base).total_seconds()):
                    best = c
            tx = best
        rec["transmitted_utc"] = tx.isoformat() if tx else None
        rec["iem_filename_utc"] = (dt.datetime.strptime(fts, "%Y%m%d%H%M").replace(tzinfo=UTC).isoformat() if fts else None)
        tag = (tx or dt.datetime.strptime(fts, "%Y%m%d%H%M").replace(tzinfo=UTC)).strftime("%Y%m%d%H%M")
        fn = f"{pil}_{tag}" + (f"_{rec['wmo_bbb']}" if rec["wmo_bbb"] else "") + ".txt"
        k = 2
        while os.path.exists(os.path.join(outdir, fn)) and open(os.path.join(outdir, fn), errors="replace").read().strip() != key:
            fn = f"{pil}_{tag}_{k}.txt"
            k += 1
        with open(os.path.join(outdir, fn), "w") as f:
            f.write(text)
        rec["saved_as"] = f"cli_raw/{pil}/{fn}"
        seen[key] = rec
    recs = sorted(seen.values(), key=lambda r: (r["transmitted_utc"] or "", r["saved_as"]))
    return recs, r.url


def iem_cli_json(station, year):
    r = get(f"{IEM}/json/cli.py", {"station": station, "year": year})
    if r.status_code != 200:
        return None, r
    return r.json(), r


# ------------------------------------------------------------- 7. brackets
def bracket_of(m):
    st = m.get("strike_type")
    fl, cp = m.get("floor_strike"), m.get("cap_strike")
    sub = m.get("yes_sub_title") or m.get("subtitle") or ""
    if st == "between" and fl is not None and cp is not None:
        return ("between", int(fl), int(cp))
    if st == "greater" and fl is not None:
        return ("greater", int(fl), None)
    if st == "less" and cp is not None:
        return ("less", None, int(cp))
    nums = [int(x) for x in re.findall(r"-?\d+", sub.replace("º", "°"))]
    if "between" in sub or " to " in sub:
        if len(nums) >= 2:
            return ("between", nums[0], nums[1])
    if "above" in sub or "higher" in sub or sub.startswith(">"):
        if nums:
            return ("greater", nums[0] - 1, None) if ("above" in sub or "higher" in sub) else ("greater", nums[0], None)
    if "below" in sub or "lower" in sub or sub.startswith("<"):
        if nums:
            return ("less", None, nums[0] + 1) if ("below" in sub or "lower" in sub) else ("less", None, nums[0])
    return ("unknown", None, None)


def in_bracket(v, b):
    if v is None:
        return False
    k, lo, hi = b
    if k == "between":
        return lo <= v <= hi
    if k == "greater":
        return v > lo
    if k == "less":
        return v < hi
    return False


def bracket_str(b):
    k, lo, hi = b
    return {"between": f"[{lo},{hi}]", "greater": f">{lo}", "less": f"<{hi}"}.get(k, "unknown")


# ------------------------------------------------------------- main
def main():
    os.makedirs(EV, exist_ok=True)
    t0 = time.time()
    summary = {"probe_run_utc": dt.datetime.now(UTC).isoformat()}

    # cutoff
    r = get(KB + "/historical/cutoff")
    cutoff = r.json()
    jdump(os.path.join(EV, "historical_cutoff.json"), {"http_status": r.status_code, "url": r.url, "response": cutoff})
    summary["cutoff"] = cutoff
    print("cutoff", cutoff, flush=True)

    # discovery
    series_list, highs = discover_series()
    smeta = series_meta(sorted(SERIES) + ["KXHIGHHOU", "KXHOUHIGH", "HIGHNY", "KXDENHIGH"])
    print("series discovered", len(series_list.get("series", [])), "HIGH-like", len(highs), flush=True)

    # sample tickers for auth checks
    hist_sample = get(KB + "/historical/markets", {"event_ticker": "KXHIGHNY-26OCT22"}).json()["markets"]
    jdump(os.path.join(EV, "settled_market_historical_KXHIGHNY-26OCT22.json"),
          get(KB + "/historical/markets", {"event_ticker": "KXHIGHNY-26OCT22"}).json())
    live_sample = get(KB + "/markets", {"event_ticker": "KXHIGHNY-26DEC17"}).json()
    jdump(os.path.join(EV, "settled_market_live_KXHIGHNY-26DEC17.json"), live_sample)
    hs = sorted(hist_sample, key=lambda m: m["ticker"])[2]["ticker"]
    ls = sorted(live_sample["markets"], key=lambda m: m["ticker"])[2]["ticker"]
    auth = check_auth(hs, ls)
    for a in auth:
        print("auth", a["http_status"], a["check"], flush=True)

    # markets per series: depth
    depth_rows = []
    events_by_series = {}
    markets_by_series = {}
    station_map = {}
    for s, (pil, iem_st, tz, std_off) in SERIES.items():
        ms, nh, nl = all_markets_for_series(s)
        markets_by_series[s] = ms
        evs = defaultdict(list)
        for m in ms:
            evs[m["event_ticker"]].append(m)
        events_by_series[s] = evs
        settled_evs = {e: mm for e, mm in evs.items() if all(x.get("status") in ("finalized", "settled") for x in mm)}
        dates = sorted(d for d in (event_date(e) for e in settled_evs) if d)
        hist_dates = sorted(d for d in (event_date(e) for e, mm in settled_evs.items() if mm[0]["_source_endpoint"] == "historical") if d)
        # rules: latest settled event
        latest_e = max(settled_evs, key=lambda e: event_date(e) or dt.date(1900, 1, 1)) if settled_evs else None
        lm = sorted(settled_evs[latest_e], key=lambda m: m["ticker"])[0] if latest_e else {}
        rp = lm.get("rules_primary", "")
        pil_in_rules = re.search(r"\((CLI\w+)\)", rp)
        # station names from latest CLI text
        depth_rows.append({
            "series": s,
            "n_markets_total": len(ms),
            "n_from_historical_endpoint": nh,
            "n_from_live_endpoint": nl,
            "n_events_settled": len(settled_evs),
            "first_settled_event_date": dates[0].isoformat() if dates else None,
            "last_settled_event_date": dates[-1].isoformat() if dates else None,
            "first_event_in_historical_tier": hist_dates[0].isoformat() if hist_dates else None,
            "last_event_in_historical_tier": hist_dates[-1].isoformat() if hist_dates else None,
            "latest_rules_primary": rp,
            "cli_pil_in_rules": pil_in_rules.group(1) if pil_in_rules else None,
        })
        print("series", s, len(ms), dates[0] if dates else None, dates[-1] if dates else None, flush=True)
    jdump(os.path.join(EV, "series_depth.json"), depth_rows)

    # station map
    smap = {}
    for s, (pil, iem_st, tz, std_off) in SERIES.items():
        row = next(d for d in depth_rows if d["series"] == s)
        meta = smeta.get(s, {})
        # latest raw CLI header for station naming
        lr = get(f"{IEM}/api/1/nws/afos/list.json", {"pil": pil})
        cli_name, cli_pid, cli_office = None, None, None
        try:
            cli_pid = lr.json()["data"][0]["product_id"]
            txt = get(f"{IEM}/api/1/nwstext/{cli_pid}").text
            mm = re.search(r"\.\.\.(?:THE )?(.+?) CLIMATE SUMMARY FOR", txt)
            cli_name = mm.group(1).strip() if mm else None
            cli_office = cli_pid.split("-")[1]
        except Exception:
            pass
        ij, _ = iem_cli_json(iem_st, 2026)
        iem_name = ij["results"][-1]["name"] if ij and ij.get("results") else None
        # close-time check: local clock close vs LST day end, for latest settled and a July event
        evs = events_by_series[s]
        ct = {}
        for e, mm in evs.items():
            d = event_date(e)
            if d and all(x.get("status") in ("finalized", "settled") for x in mm):
                ct[d] = mm[0]["close_time"]
        def close_desc(d):
            if d not in ct:
                return None
            c = parse_ts(ct[d]).astimezone(ZoneInfo(tz))
            lst = parse_ts(ct[d]).astimezone(dt.timezone(dt.timedelta(hours=std_off)))
            return {"close_time_utc": ct[d], "close_local_clock": c.isoformat(), "close_local_standard_time": lst.replace(tzinfo=None).isoformat() + " LST"}
        summer = [d for d in ct if d.year == 2026 and d.month == 7]
        winter = [d for d in ct if d.year == 2026 and d.month == 12]
        latest_e = max((e for e in evs if event_date(e)), key=lambda e: event_date(e), default=None)
        lm = sorted(evs[latest_e], key=lambda m: m["ticker"])[0] if latest_e else {}
        smap[s] = {
            "series_title": meta.get("title"),
            "cli_pil": pil,
            "cli_pil_in_rules_primary": row["cli_pil_in_rules"],
            "cli_station_name_in_product": cli_name,
            "cli_issuing_wfo": cli_office,
            "cli_latest_product_id": cli_pid,
            "iem_cli_station_id": iem_st,
            "iem_cli_station_name": iem_name,
            "iana_tz": tz,
            "settlement_sources": meta.get("settlement_sources"),
            "contract_terms_url": meta.get("contract_terms_url"),
            "fee_type": meta.get("fee_type"),
            "fee_multiplier": meta.get("fee_multiplier"),
            "latest_rules_primary": row["latest_rules_primary"],
            "latest_rules_secondary": lm.get("rules_secondary"),
            "latest_early_close_condition": lm.get("early_close_condition"),
            "close_time_summer_example": close_desc(sorted(summer)[len(summer) // 2]) if summer else None,
            "close_time_winter_example": close_desc(sorted(winter)[len(winter) // 2]) if winter else None,
            "first_settled_event_date": row["first_settled_event_date"],
        }
        print("station", s, pil, cli_name, iem_st, flush=True)
    jdump(os.path.join(EV, "station_to_ticker_map.json"), smap)

    # contract terms
    terms_url = (smeta.get("KXHIGHNY") or {}).get("contract_terms_url")
    if terms_url:
        rr = get(terms_url)
        if rr.status_code == 200:
            with open(os.path.join(EV, "contract_terms_GLOBALTEMPERATURE.pdf"), "wb") as f:
                f.write(rr.content)
            os.system(f"pdftotext -layout {EV}/contract_terms_GLOBALTEMPERATURE.pdf {EV}/contract_terms_GLOBALTEMPERATURE.txt")

    # candles & trades: depth + fields
    candle_rows = []
    saved_candle_samples = set()
    for s in SERIES:
        evs = events_by_series[s]
        settled = [(event_date(e), e, mm) for e, mm in evs.items() if event_date(e) and all(x.get("status") in ("finalized", "settled") for x in mm)]
        settled.sort(key=lambda x: (x[0], x[1]))
        if not settled:
            continue
        picks = {}
        picks["earliest"] = settled[0]
        # earliest event served from historical tier, and a mid-history one, and latest
        hist_settled = [x for x in settled if x[2][0]["_source_endpoint"] == "historical"]
        if hist_settled:
            picks["latest_historical_tier"] = hist_settled[-1]
            picks["mid_history"] = settled[len(settled) // 2]
        picks["latest_settled"] = settled[-1]
        for label, (d, e, mm) in picks.items():
            m = max(mm, key=lambda x: float(x.get("volume_fp") or 0))
            historical = m["_source_endpoint"] == "historical"
            r, path = candles_for(s, m, historical)
            cs = r.json().get("candlesticks", []) if r.status_code == 200 else []
            # 1-minute candles check
            r1, path1 = (get(KB + (f"/historical/markets/{m['ticker']}/candlesticks" if historical else f"/series/{s}/markets/{m['ticker']}/candlesticks"),
                             {"start_ts": int(parse_ts(m["open_time"]).timestamp()) - 3600,
                              "end_ts": int(parse_ts(m["close_time"]).timestamp()) + 3600, "period_interval": 1}), None)
            cs1 = r1.json().get("candlesticks", []) if r1.status_code == 200 else []
            tr_path = "/historical/trades" if historical else "/markets/trades"
            trs = paged(tr_path, {"ticker": m["ticker"], "limit": 1000})
            row = {
                "series": s, "pick": label, "event": e, "event_date": d.isoformat(), "market": m["ticker"],
                "tier": "historical" if historical else "live",
                "candles_60m_path": path, "candles_60m_status": r.status_code, "n_candles_60m": len(cs),
                "n_candles_60m_with_bid_ask": sum(1 for c in cs if bid_ask_present(c)),
                "candles_1m_status": r1.status_code, "n_candles_1m": len(cs1),
                "n_candles_1m_with_bid_ask": sum(1 for c in cs1 if bid_ask_present(c)),
                "candle_keys_60m": sorted(cs[len(cs) // 2].keys()) if cs else None,
                "candle_price_keys": sorted((cs[len(cs) // 2].get("price") or {}).keys()) if cs else None,
                "candle_yes_bid_keys": sorted((cs[len(cs) // 2].get("yes_bid") or {}).keys()) if cs else None,
                "trades_path": tr_path, "n_trades_first_page": len(trs),
                "trade_keys": sorted(trs[0].keys()) if trs else None,
            }
            candle_rows.append(row)
            key = (label, historical)
            if s in ("KXHIGHNY",) or (label == "earliest" and s in ("KXHIGHCHI",)):
                fn = f"candlesticks_{'historical' if historical else 'live'}_{m['ticker']}_60m.json"
                jdump(os.path.join(EV, fn), {"request_path": path, "http_status": r.status_code, "response": r.json() if r.ok else r.text})
                jdump(os.path.join(EV, f"candlesticks_{'historical' if historical else 'live'}_{m['ticker']}_1m.json"),
                      {"http_status": r1.status_code, "response": r1.json() if r1.ok else r1.text})
                jdump(os.path.join(EV, f"trades_{'historical' if historical else 'live'}_{m['ticker']}.json"),
                      {"request_path": tr_path, "n_trades": len(trs), "trades": trs[:200]})
        print("candles", s, flush=True)
    with open(os.path.join(EV, "candles_trades_depth.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(candle_rows[0].keys()))
        w.writeheader()
        for r_ in candle_rows:
            w.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in r_.items()})

    # orderbook sample
    ob_t = get(KB + "/markets", {"series_ticker": "KXHIGHNY", "status": "open", "limit": 1}).json()["markets"][0]["ticker"]
    rr = get(KB + f"/markets/{ob_t}/orderbook")
    jdump(os.path.join(EV, f"orderbook_live_{ob_t}.json"), {"http_status": rr.status_code, "response": rr.json() if rr.ok else rr.text})

    # fees
    fees = fee_evidence(smeta)
    print("fees", json.dumps(fees["series_fee_fields"])[:300], flush=True)

    # ---------------- oracle ----------------
    cli_arch = {}
    iem_json = {}
    today = dt.datetime.now(UTC).date()
    for s, (pil, iem_st, tz, std_off) in SERIES.items():
        recs, url = fetch_cli_archive(pil, ORACLE_START - dt.timedelta(days=2), today + dt.timedelta(days=1))
        cli_arch[pil] = recs
        for y in range(ORACLE_START.year, today.year + 1):
            ij, r_ = iem_cli_json(iem_st, y)
            if ij:
                iem_json[(iem_st, y)] = {x["valid"]: x for x in ij["results"]}
                if s in ("KXHIGHNY", "KXHIGHLAX") or y == 2026:
                    os.makedirs(os.path.join(EV, "iem_cli_json"), exist_ok=True)
                    jdump(os.path.join(EV, "iem_cli_json", f"cli_{iem_st}_{y}.json"), ij)
        print("cli", pil, len(recs), flush=True)
    # Preliminary vs final by clock: a CLI for climate date D is preliminary if transmitted
    # before the LST day D ends (= 00:00 LST on D+1). Overrides the text flag, which some
    # offices omit or attach to post-midnight issues.
    PIL_STD = {v[0]: v[3] for v in SERIES.values()}
    PIL_STD.update({'CLIAUS': -6, 'CLISAT': -6, 'CLIDEN': -7})
    for pil, recs in cli_arch.items():
        off = PIL_STD[pil]
        for rc in recs:
            rc['preliminary_text_flag'] = rc['preliminary']
            if rc['summary_date'] and rc['transmitted_utc']:
                d0 = dt.date.fromisoformat(rc['summary_date'])
                day_end = dt.datetime.combine(d0 + dt.timedelta(days=1), dt.time(0, 0), tzinfo=dt.timezone(dt.timedelta(hours=off)))
                rc['preliminary'] = parse_ts(rc['transmitted_utc']) < day_end
                rc['lst_day_end_utc'] = day_end.astimezone(UTC).isoformat()
    # index CLI products by summary date
    cli_by_day = {}
    for pil, recs in cli_arch.items():
        idx = defaultdict(list)
        for rc in recs:
            if rc["summary_date"]:
                idx[rc["summary_date"]].append(rc)
        cli_by_day[pil] = idx
    # save parsed index
    with open(os.path.join(EV, "cli_products_index.csv"), "w", newline="") as f:
        cols = ["pil", "summary_date", "transmitted_utc", "iem_filename_utc", "wmo_header", "wmo_bbb", "corrected_flag",
                "preliminary", "preliminary_text_flag", "lst_day_end_utc", "high_raw", "high", "body_issued_line", "saved_as", "filenames"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for pil, recs in sorted(cli_arch.items()):
            for rc in recs:
                w.writerow({**rc, "pil": pil, "filenames": ";".join(rc["filenames"])})

    rows = []
    for s, (pil, iem_st, tz, std_off) in SERIES.items():
        for e, mm in events_by_series[s].items():
            d = event_date(e)
            if not d or d < ORACLE_START:
                continue
            if not all(x.get("status") in ("finalized", "settled") for x in mm):
                continue
            mm = sorted(mm, key=lambda m: m["ticker"])
            results = [m["result"] for m in mm]
            yes = [m for m in mm if m["result"] == "yes"]
            vals = sorted(set(m.get("expiration_value", "") for m in mm) - {""})
            settle_ts = max((m.get("settlement_ts") or "") for m in mm)
            close_t = mm[0]["close_time"]
            exp_num = None
            exp_kind = "none"
            if len(vals) == 1:
                v = vals[0]
                if re.fullmatch(r"-?\d+(\.\d+)?", v):
                    exp_num = int(round(float(v)))
                    exp_kind = "numeric"
                else:
                    exp_kind = "nonnumeric"
            elif len(vals) > 1:
                exp_kind = "conflicting"
            brackets = [bracket_of(m) for m in mm]
            win_b = bracket_of(yes[0]) if len(yes) == 1 else None
            # CLI versions
            prods = cli_by_day[pil].get(d.isoformat(), [])
            prelim = [p for p in prods if p["preliminary"]]
            final = [p for p in prods if not p["preliminary"]]
            first_final = final[0] if final else None
            last_final = final[-1] if final else None
            ij = iem_json.get((iem_st, d.year), {}).get(d.isoformat())
            iem_high = ij.get("high") if ij else None
            if isinstance(iem_high, str):
                iem_high = int(iem_high) if re.fullmatch(r"-?\d+", iem_high) else None
            # settlement lag
            lag_h = None
            if settle_ts:
                day_end_lst = dt.datetime.combine(d + dt.timedelta(days=1), dt.time(0, 0), tzinfo=dt.timezone(dt.timedelta(hours=std_off)))
                lag_h = round((parse_ts(settle_ts) - day_end_lst).total_seconds() / 3600, 2)
            row = {
                "series": s, "event_ticker": e, "climate_date": d.isoformat(), "tier": mm[0]["_source_endpoint"],
                "n_markets": len(mm), "results": ",".join(results),
                "settlement_ts_utc": settle_ts, "settle_lag_h_after_lst_day_end": lag_h,
                "expiration_values": " | ".join(vals), "expiration_kind": exp_kind, "expiration_value_int": exp_num,
                "winning_market": yes[0]["ticker"] if len(yes) == 1 else None,
                "winning_bracket": bracket_str(win_b) if win_b else None,
                "brackets": ";".join(bracket_str(b) for b in brackets),
                "iem_json_high": iem_high, "iem_json_product": ij.get("product") if ij else None,
                "n_cli_prelim": len(prelim), "n_cli_final": len(final),
                "cli_first_final_high": first_final["high"] if first_final else None,
                "cli_first_final_tx_utc": first_final["transmitted_utc"] if first_final else None,
                "cli_first_final_file": first_final["saved_as"] if first_final else None,
                "cli_last_final_high": last_final["high"] if last_final else None,
                "cli_last_final_tx_utc": last_final["transmitted_utc"] if last_final else None,
                "cli_final_versions": ";".join(f"{p['transmitted_utc']}={p['high_raw']}{'*' if p['corrected_flag'] else ''}" for p in final),
                "cli_prelim_versions": ";".join(f"{p['transmitted_utc']}={p['high_raw']}" for p in prelim),
            }
            # classification
            # "first official non-preliminary report that includes the relevant data": first final
            # (post-LST-day-end) CLI whose MAXIMUM is numeric (skip MM).
            final_numeric = [p for p in final if p["high"] is not None]
            first_final = final_numeric[0] if final_numeric else None
            last_final = final_numeric[-1] if final_numeric else None
            last_prelim = [p for p in prelim if p["high"] is not None]
            last_prelim = last_prelim[-1] if last_prelim else None
            settle_dt = parse_ts(settle_ts) if settle_ts else None
            avail_before_settle = [p for p in final_numeric if settle_dt and parse_ts(p["transmitted_utc"]) <= settle_dt]
            later_after_settle = [p for p in final_numeric if settle_dt and parse_ts(p["transmitted_utc"]) > settle_dt]
            # Kalshi's settled integer: numeric expiration_value, else None
            kv = exp_num
            status = None
            if any(r_ == "scalar" for r_ in results):
                status = "SCALAR_SETTLEMENT"
            elif len(mm) != 6 or len(yes) != 1:
                status = "NONSTANDARD_STRUCTURE"
            elif kv is None:
                # expiration_value missing or a bracket label: fall back to winning bracket
                if first_final is None:
                    status = "NO_CLI_FINAL_IN_IEM_ARCHIVE"
                elif in_bracket(first_final["high"], win_b):
                    status = "BRACKET_ONLY_MATCH_FIRST_FINAL_CLI"
                elif any(in_bracket(p["high"], win_b) for p in final_numeric[1:]):
                    status = "BRACKET_ONLY_MATCH_LATER_CLI_REVISION"
                else:
                    status = "BRACKET_ONLY_MISMATCH"
            elif not in_bracket(kv, win_b):
                status = "INTERNAL_INCONSISTENT_EXPVAL_VS_WINNER"
            elif first_final is None:
                status = "NO_CLI_FINAL_IN_IEM_ARCHIVE"
            elif kv == first_final["high"]:
                status = "MATCH_FIRST_FINAL_CLI"
            elif any(p["high"] == kv for p in final_numeric[1:]):
                revs = [p for p in final_numeric[1:] if p["high"] == kv]
                if settle_dt and parse_ts(revs[0]["transmitted_utc"]) <= settle_dt:
                    status = "MATCH_CLI_REVISION_ISSUED_BEFORE_SETTLEMENT"
                else:
                    status = "MATCH_CLI_REVISION_ISSUED_AFTER_SETTLEMENT"
            elif last_prelim and kv == last_prelim["high"]:
                status = "MISMATCH_KALSHI_EQUALS_PRELIMINARY_CLI"
            else:
                status = "MISMATCH_UNEXPLAINED"
            row["oracle_status"] = status
            row["iem_json_matches_first_final"] = (iem_high == first_final["high"]) if (first_final and iem_high is not None) else None
            row["winner_contains_iem_json_high"] = in_bracket(iem_high, win_b) if (win_b and iem_high is not None) else None
            row["cli_first_final_high"] = first_final["high"] if first_final else None
            row["cli_first_final_tx_utc"] = first_final["transmitted_utc"] if first_final else None
            row["cli_first_final_file"] = first_final["saved_as"] if first_final else None
            row["cli_last_final_high"] = last_final["high"] if last_final else None
            row["cli_last_prelim_high"] = last_prelim["high"] if last_prelim else None
            row["cli_finals_available_before_settlement"] = ";".join(f"{p['transmitted_utc']}={p['high']}" for p in avail_before_settle)
            row["cli_finals_after_settlement"] = ";".join(f"{p['transmitted_utc']}={p['high']}" for p in later_after_settle)
            row["bracket_outcome_consistent_with_first_final_cli"] = (in_bracket(first_final["high"], win_b) if (win_b and first_final) else None)
            row["kalshi_minus_first_final_cli"] = (kv - first_final["high"]) if (kv is not None and first_final) else None
            rows.append(row)
    rows.sort(key=lambda r_: (r_["climate_date"], r_["series"]))
    cols = list(rows[0].keys())
    with open(os.path.join(EV, "settlement_oracle_crosscheck.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    jdump(os.path.join(EV, "settlement_oracle_crosscheck.json"), rows)

    st = Counter(r_["oracle_status"] for r_ in rows)
    by_series = defaultdict(Counter)
    for r_ in rows:
        by_series[r_["series"]][r_["oracle_status"]] += 1
    anomalies = [r_ for r_ in rows if not r_["oracle_status"].startswith("MATCH_FIRST_FINAL_CLI")]
    summary.update({
        "oracle_window": [ORACLE_START.isoformat(), max(r_["climate_date"] for r_ in rows)],
        "oracle_n_event_days": len(rows),
        "oracle_status_counts": dict(st),
        "oracle_by_series": {k: dict(v) for k, v in sorted(by_series.items())},
        "oracle_anomalies": anomalies,
        "iem_json_vs_first_final_disagreements": [
            {k: r_[k] for k in ("series", "event_ticker", "iem_json_high", "cli_first_final_high", "cli_last_final_high", "expiration_values", "oracle_status")}
            for r_ in rows if r_["iem_json_matches_first_final"] is False],
        "runtime_s": round(time.time() - t0, 1),
    })
    jdump(os.path.join(EV, "probe_summary.json"), summary)
    print(json.dumps({k: summary[k] for k in ("oracle_n_event_days", "oracle_status_counts", "runtime_s")}, indent=1))


if __name__ == "__main__":
    main()
