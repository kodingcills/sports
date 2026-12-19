"""IEM ingest: raw NWS CLI and DSM products, ASOS METAR/SPECI/HFMETAR, settlement oracle.

Sources (Iowa Environmental Mesonet, anonymous):

* CLI / DSM: ``cgi-bin/afos/retrieve.py?pil=...&fmt=zip``. Every zip entry is
  one product; its filename carries the UTC timestamp (``CLINYC_202611010654``).
  Issuance = WMO header DDHHMM anchored to that filename timestamp (probe 1).
  ``fmt=text`` strips headers for several DSM PILs (probe 2), so zip only.
* ASOS: ``cgi-bin/request/asos.py`` with ``data=metar``, one request per
  report type (3 = routine METAR, 4 = SPECI, 1 = 5-min HFMETAR / MADISHF) so
  each row's kind is known without guessing. The 0.1 C T-group and the RMK
  6-hour max group are parsed from the raw text (``metar.parse_metar_temps``);
  IEM ``tmpf`` is kept for audit only (it is ``M`` on every HFMETAR row).
* ``available_at_ts`` for observations = ``obs_ts + OBS_AVAILABILITY_LAG``
  (schemas.py; observed IEM age + safety margin). Never ``obs_ts`` itself.

Settlement oracle (Gate G2, decided rule: pre-settlement CLI match):
``oracle_statuses`` reproduces probe 1's classification on the ingested
slice and writes every event-day to ``settlement_labels`` and every
non-auto-pass event-day to ``settlement_exceptions``.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import logging
import re
import zipfile
from collections import defaultdict
from typing import Iterable

from sports.contracts import oracle as oracle_mod
from sports.contracts.metar import parse_metar_temps
from sports.contracts.schemas import (
    AUTO_PASS_STATUSES,
    OBS_AVAILABILITY_LAG,
    AsosObservation,
    CliReport,
    DsmReport,
    KalshiMarket,
    SettlementException,
    SettlementLabel,
    lst_day_bounds_utc,
)

from .cities import City
from .http import CachedClient

log = logging.getLogger(__name__)

IEM = "https://mesonet.agron.iastate.edu"
UTC = dt.timezone.utc
REPORT_TYPES = {"METAR": 3, "SPECI": 4, "HFMETAR": 1}

_WMO_RE = re.compile(r"^([A-Z]{4}\d{2}) (\w{4}) (\d{6})(?: ([A-Z]{3}))?\s*$")
_FNAME_TS_RE = re.compile(r"_(\d{12})(?:\.txt)?$")
_MON_FULL = {m: i for i, m in enumerate(
    ("JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST",
     "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER"), 1)}
_SUMMARY_RE = re.compile(r"CLIMATE SUMMARY FOR ([A-Z]+) (\d+) (\d{4})")
_MAX_RE = re.compile(r"^\s*MAXIMUM\s+(-?\d+|MM|M)R?(?:\s|$)", re.M)


# --------------------------------------------------------------------------
# AFOS products (CLI, DSM)
# --------------------------------------------------------------------------
def afos_zip(client: CachedClient, pil: str, sdate: dt.date, edate: dt.date) -> list[tuple[str, str]]:
    """(filename, text) for every product of ``pil`` in [sdate, edate]."""
    params = {"pil": pil, "fmt": "zip", "limit": 9999, "order": "asc",
              "sdate": f"{sdate.isoformat()}T00:00Z", "edate": f"{edate.isoformat()}T00:00Z"}

    def ok(b: bytes) -> None:
        if b[:2] != b"PK":
            raise ValueError(f"AFOS {pil}: not a zip: {b[:120]!r}")

    body = client.get(f"iem/afos/{pil}_{sdate}_{edate}.zip", f"{IEM}/cgi-bin/afos/retrieve.py", params, validate=ok)
    z = zipfile.ZipFile(io.BytesIO(body))
    return [(n, z.read(n).decode("utf-8", "replace")) for n in sorted(z.namelist())]


def quarter_chunks(lo: dt.date, hi_excl: dt.date) -> list[tuple[dt.date, dt.date]]:
    """Split [lo, hi_excl) at calendar-quarter starts.

    Interior chunks are whole quarters, so their cache files are reused when
    the slice is extended; only the clipped first and last chunks change.
    """
    out, a = [], lo
    while a < hi_excl:
        q = (a.month - 1) // 3
        nxt = dt.date(a.year + (q == 3), 1 if q == 3 else 3 * q + 4, 1)
        b = min(nxt, hi_excl)
        out.append((a, b))
        a = b
    return out


def afos_products(client: CachedClient, pil: str, lo: dt.date, hi_excl: dt.date) -> list[tuple[str, str]]:
    """``afos_zip`` over quarter chunks (IEM caps one request at 9,999 products)."""
    out: list[tuple[str, str]] = []
    for a, b in quarter_chunks(lo, hi_excl):
        out += afos_zip(client, pil, a, b)
    return out


def _filename_ts(name: str) -> dt.datetime | None:
    m = _FNAME_TS_RE.search(name.rsplit("/", 1)[-1])
    return dt.datetime.strptime(m.group(1), "%Y%m%d%H%M").replace(tzinfo=UTC) if m else None


def wmo_header(text: str) -> tuple[str | None, str | None, str | None]:
    """(full header line, DDHHMM, BBB) of the first WMO abbreviated heading."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        m = _WMO_RE.match(line.strip("\r"))
        if m and i + 1 < len(lines):
            hdr = f"{m.group(1)} {m.group(2)} {m.group(3)}" + (f" {m.group(4)}" if m.group(4) else "")
            return hdr, m.group(3), m.group(4)
    return None, None, None


def anchored_wmo_time(ddhhmm: str, anchor: dt.datetime) -> dt.datetime:
    """WMO DDHHMM resolved to the month (anchor month +-1) closest to ``anchor``."""
    dd, hh, mi = int(ddhhmm[:2]), int(ddhhmm[2:4]), int(ddhhmm[4:6])
    best = None
    for shift in (-1, 0, 1):
        y, mo = anchor.year, anchor.month + shift
        if mo == 0:
            y, mo = y - 1, 12
        elif mo == 13:
            y, mo = y + 1, 1
        try:
            c = dt.datetime(y, mo, dd, hh, mi, tzinfo=UTC)
        except ValueError:
            continue
        if best is None or abs((c - anchor).total_seconds()) < abs((best - anchor).total_seconds()):
            best = c
    if best is None:
        raise ValueError(f"cannot anchor WMO time {ddhhmm} near {anchor}")
    return best


def issuance_ts(filename: str, text: str) -> tuple[dt.datetime, str | None, str | None]:
    fts = _filename_ts(filename)
    hdr, ddhhmm, bbb = wmo_header(text)
    if fts is None and ddhhmm is None:
        raise ValueError(f"no issuance time for {filename}")
    if ddhhmm is None:
        return fts, hdr, bbb
    return anchored_wmo_time(ddhhmm, fts), hdr, bbb


def parse_cli(text: str) -> tuple[dt.date | None, int | None, bool]:
    """(summary date, MAXIMUM or None for MM/missing, corrected flag)."""
    m = _SUMMARY_RE.search(text)
    day = dt.date(int(m.group(3)), _MON_FULL[m.group(1)], int(m.group(2))) if m and m.group(1) in _MON_FULL else None
    mx = _MAX_RE.search(text)
    high = int(mx.group(1)) if mx and re.fullmatch(r"-?\d+", mx.group(1)) else None
    _, _, bbb = wmo_header(text)
    corrected = bool(re.search(r"^\s*CORRECTED", text, re.M)) or (bbb or "").startswith("CC")
    return day, high, corrected


def cli_rows(city: City, products: Iterable[tuple[str, str]]) -> tuple[list[CliReport], dict[str, int]]:
    st = city.station
    seen: dict[tuple, dict] = {}
    stats = {"products": 0, "unparsed_date": 0, "duplicates": 0}
    for name, text in products:
        stats["products"] += 1
        day, high, corrected = parse_cli(text)
        if day is None:
            stats["unparsed_date"] += 1
            continue
        issued, hdr, _ = issuance_ts(name, text)
        sha = hashlib.sha256(text.encode()).hexdigest()
        key = (day, issued, sha)
        if key in seen:
            stats["duplicates"] += 1
            continue
        seen[key] = dict(day=day, issued=issued, hdr=hdr, high=high, corrected=corrected, text=text, sha=sha)
    rows = []
    by_day: dict[dt.date, list[dict]] = defaultdict(list)
    for v in seen.values():
        by_day[v["day"]].append(v)
    for day, vs in sorted(by_day.items()):
        _, day_end = lst_day_bounds_utc(day, st.lst_utc_offset_h)
        for rank, v in enumerate(sorted(vs, key=lambda x: (x["issued"], x["sha"])), 1):
            rows.append(CliReport(
                pil=st.cli_pil, station_id=st.station_id, summary_date=day, lst_utc_offset_h=st.lst_utc_offset_h,
                issued_at_ts=v["issued"], wmo_header=v["hdr"], is_preliminary=v["issued"] < day_end,
                is_corrected=v["corrected"], maximum_f=v["high"], version_rank=rank, raw_text=v["text"],
                raw_text_sha256=v["sha"], available_at_ts=v["issued"],
            ))
    return rows, stats


_DSM_RE = re.compile(
    r"\b(?P<stn>K[A-Z0-9]{3}) DS (?:COR )?(?:(?P<hhmm>\d{4}) )?(?:COR )?(?P<dd>\d{2})/(?P<mm>\d{2}) "
    r"(?:(?P<max>-?\d+?)(?P<maxt>\d{4})|(?P<maxm>M+))/"
)


def parse_dsm(text: str, station_id: str, anchor: dt.datetime) -> list[dict]:
    """DSM records for ``station_id``: date, optional intermediate time, max F and its time (LST)."""
    out = []
    for m in _DSM_RE.finditer(text):
        if m.group("stn") != station_id:
            continue
        dd, mm = int(m.group("dd")), int(m.group("mm"))
        day = None
        for y in (anchor.year, anchor.year - 1, anchor.year + 1):
            try:
                c = dt.date(y, mm, dd)
            except ValueError:
                continue
            if c <= anchor.date() + dt.timedelta(days=1) and (day is None or c > day):
                day = c
        if day is None:
            continue
        mx = int(m.group("max")) if m.group("max") is not None else None
        out.append(dict(day=day, hhmm=m.group("hhmm"), max_f=mx, max_t=m.group("maxt")))
    return out


def dsm_rows(city: City, products: Iterable[tuple[str, str]]) -> tuple[list[DsmReport], dict[str, int]]:
    rows: dict[tuple, DsmReport] = {}
    stats = {"products": 0, "records": 0, "unparsed": 0}
    for name, text in products:
        stats["products"] += 1
        fts = _filename_ts(name)
        issued, _, _ = issuance_ts(name, text)
        # conservative: a product is usable no earlier than both stamps
        avail = max(issued, fts) if fts else issued
        recs = parse_dsm(text, city.station_id, fts or issued)
        if not recs:
            stats["unparsed"] += 1
            continue
        sha = hashlib.sha256(text.encode()).hexdigest()
        for r in recs:
            stats["records"] += 1
            row = DsmReport(
                pil=city.dsm_pil, station_id=city.station_id, summary_date=r["day"], issued_at_ts=issued,
                is_intermediate=r["hhmm"] is not None, as_of_lst_hhmm=r["hhmm"], max_f=r["max_f"],
                max_time_lst_hhmm=r["max_t"], raw_text=text, raw_text_sha256=sha, available_at_ts=avail,
            )
            rows[(row.summary_date, row.issued_at_ts, sha)] = row
    return [rows[k] for k in sorted(rows)], stats


# --------------------------------------------------------------------------
# ASOS METAR / SPECI / HFMETAR
# --------------------------------------------------------------------------
def asos_csv(client: CachedClient, city: City, kind: str, start: dt.date, end_excl: dt.date) -> str:
    params = [("station", city.iem_asos_id), ("data", "tmpf"), ("data", "metar"),
              ("year1", start.year), ("month1", start.month), ("day1", start.day),
              ("year2", end_excl.year), ("month2", end_excl.month), ("day2", end_excl.day),
              ("tz", "UTC"), ("format", "onlycomma"), ("missing", "M"), ("report_type", REPORT_TYPES[kind])]

    def ok(b: bytes) -> None:
        if not b.startswith(b"station,"):
            raise ValueError(f"asos.py {city.station_id} {kind}: unexpected body {b[:120]!r}")

    key = f"iem/asos/{city.station_id}_{kind}_{start}_{end_excl}.csv"
    return client.get(key, f"{IEM}/cgi-bin/request/asos.py", params, validate=ok).decode()


def asos_csv_chunks(client: CachedClient, city: City, kind: str, lo: dt.date, hi_excl: dt.date) -> list[str]:
    """``asos_csv`` over quarter chunks (a 2-year 5-min HFMETAR request is ~200k rows)."""
    return [asos_csv(client, city, kind, a, b) for a, b in quarter_chunks(lo, hi_excl)]


def asos_rows_chunked(city: City, kind: str, texts: list[str]) -> tuple[list[AsosObservation], dict[str, int]]:
    """``asos_rows`` per chunk, merged by ``obs_ts`` (first chunk wins on a boundary duplicate)."""
    rows: dict[dt.datetime, AsosObservation] = {}
    stats = {"rows": 0, "duplicates": 0, "no_tgroup": 0, "kind_mismatch": 0}
    for t in texts:
        rs, st = asos_rows(city, kind, t)
        for k in stats:
            stats[k] += st[k]
        for r in rs:
            if r.obs_ts in rows:
                stats["duplicates"] += 1
                continue
            rows[r.obs_ts] = r
    return [rows[k] for k in sorted(rows)], stats


def asos_rows(city: City, kind: str, csv_text: str) -> tuple[list[AsosObservation], dict[str, int]]:
    lag = OBS_AVAILABILITY_LAG[kind]
    rows: dict[dt.datetime, AsosObservation] = {}
    stats = {"rows": 0, "duplicates": 0, "no_tgroup": 0, "kind_mismatch": 0}
    for r in csv.DictReader(io.StringIO(csv_text)):
        raw = (r.get("metar") or "").strip()
        if not raw or raw == "M":
            continue
        is_hf = "MADISHF" in raw
        if is_hf != (kind == "HFMETAR"):
            stats["kind_mismatch"] += 1
            continue
        stats["rows"] += 1
        obs_ts = dt.datetime.strptime(r["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
        if obs_ts in rows:
            stats["duplicates"] += 1  # keep the first row IEM returns for this minute
            continue
        t = parse_metar_temps(raw)
        tmpf = r.get("tmpf")
        iem_tmpf = None if kind == "HFMETAR" or tmpf in (None, "", "M") else float(tmpf)
        if t.tgroup_tenth_c is None:
            stats["no_tgroup"] += 1
        rows[obs_ts] = AsosObservation(
            station_id=city.station_id, obs_ts=obs_ts, report_kind=kind, raw_text=raw,
            tgroup_tenth_c=t.tgroup_tenth_c, body_whole_c=t.body_whole_c,
            six_hr_max_tenth_c=t.six_hr_max_tenth_c, iem_tmpf=iem_tmpf, whole_f=None,
            precision="TENTH_C" if t.tgroup_tenth_c is not None else "WHOLE_C",
            available_at_ts=obs_ts + lag,
        )
    return [rows[k] for k in sorted(rows)], stats


# --------------------------------------------------------------------------
# Settlement oracle (probe-1 classification on the ingested slice)
# --------------------------------------------------------------------------
def _in(v: int | None, lo: int | None, hi: int | None) -> bool:
    return v is not None and (lo is None or v >= lo) and (hi is None or v <= hi)


def classify_event(markets: list[KalshiMarket], cli: list[CliReport]) -> tuple[str, dict]:
    """Oracle status of one settled event-day plus the evidence fields.

    Statuses follow probe 1. Situations probe 1 labelled outside the
    schema's enum (bracket-only mismatch, a revision issued only after
    settlement, expiration value outside the winning bracket, no single YES
    market) are MISMATCH_UNEXPLAINED with an explanatory note.
    """
    finals = sorted((c for c in cli if not c.is_preliminary and c.maximum_f is not None),
                    key=lambda c: (c.issued_at_ts, c.raw_text_sha256))
    prelims = sorted((c for c in cli if c.is_preliminary and c.maximum_f is not None),
                     key=lambda c: (c.issued_at_ts, c.raw_text_sha256))
    first = finals[0] if finals else None
    yes = [m for m in markets if m.result == "yes"]
    settle = max((m.settlement_ts for m in markets if m.settlement_ts), default=None)
    vals = sorted({(m.expiration_value or "").strip() for m in markets} - {""})
    kv = None
    if len(vals) == 1 and re.fullmatch(r"-?\d+(\.\d+)?", vals[0]):
        kv = int(round(float(vals[0])))
    win = yes[0].reported_bracket() if len(yes) == 1 else (None, None)
    ev = dict(kalshi_settled_high=kv, winning_bracket_lo=win[0], winning_bracket_hi=win[1],
              winning_market=yes[0].ticker if len(yes) == 1 else None,
              cli_first_final_high=first.maximum_f if first else None,
              cli_first_final_issued_ts=first.issued_at_ts if first else None, settlement_ts=settle, note="")

    def before_settle(c: CliReport) -> bool:
        return settle is not None and c.issued_at_ts <= settle

    if any(m.result == "scalar" for m in markets):
        return "SCALAR_SETTLEMENT", ev
    if len(yes) != 1:
        ev["note"] = f"{len(yes)} YES markets"
        return "MISMATCH_UNEXPLAINED", ev
    lo, hi = win
    if kv is None:
        if first is None:
            return "NO_CLI_FINAL_IN_IEM_ARCHIVE", ev
        if _in(first.maximum_f, lo, hi):
            return "BRACKET_ONLY_MATCH_FIRST_FINAL_CLI", ev
        later = [c for c in finals[1:] if _in(c.maximum_f, lo, hi)]
        if later and before_settle(later[0]):
            return "BRACKET_ONLY_MATCH_LATER_CLI_REVISION", ev
        ev["note"] = "bracket-only: no CLI version issued before settlement falls in the winning bracket"
        return "MISMATCH_UNEXPLAINED", ev
    if not _in(kv, lo, hi):
        ev["note"] = f"expiration_value {kv} outside winning bracket"
        return "MISMATCH_UNEXPLAINED", ev
    if first is None:
        return "NO_CLI_FINAL_IN_IEM_ARCHIVE", ev
    if kv == first.maximum_f:
        return "MATCH_FIRST_FINAL_CLI", ev
    revs = [c for c in finals[1:] if c.maximum_f == kv]
    if revs and before_settle(revs[0]):
        return "MATCH_CLI_REVISION_ISSUED_BEFORE_SETTLEMENT", ev
    if prelims and kv == prelims[-1].maximum_f:
        return "MISMATCH_KALSHI_EQUALS_PRELIMINARY_CLI", ev
    if revs:
        ev["note"] = "Kalshi value equals a CLI revision issued only after settlement"
    return "MISMATCH_UNEXPLAINED", ev


def oracle_statuses(
    markets: list[KalshiMarket], cli: list[CliReport], station_of_series: dict[str, str]
) -> tuple[list[SettlementLabel], list[SettlementException]]:
    by_event: dict[str, list[KalshiMarket]] = defaultdict(list)
    for m in markets:
        by_event[m.event_ticker].append(m)
    cli_idx: dict[tuple[str, dt.date], list[CliReport]] = defaultdict(list)
    for c in cli:
        cli_idx[(c.station_id, c.summary_date)].append(c)
    labels, exceptions = [], []
    for e in sorted(by_event):
        ms = sorted(by_event[e], key=lambda m: m.ticker)
        series, day = ms[0].series_ticker, ms[0].climate_date
        stn = station_of_series[series]
        status, ev = classify_event(ms, cli_idx.get((stn, day), []))
        labels.append(SettlementLabel(
            event_ticker=e, series_ticker=series, station_id=stn, climate_date=day, oracle_status=status,
            n_markets=len(ms), label_f=ev["cli_first_final_high"], **ev,
        ))
        if status not in AUTO_PASS_STATUSES:
            exceptions.append(SettlementException(
                event_ticker=e, series_ticker=series, climate_date=day, oracle_status=status,
                kalshi_settled_high=ev["kalshi_settled_high"], cli_first_final_high=ev["cli_first_final_high"],
                winning_bracket_lo=ev["winning_bracket_lo"], winning_bracket_hi=ev["winning_bracket_hi"],
                settlement_ts=ev["settlement_ts"], note=ev["note"] or status, reviewed=False,
            ))
    return labels, exceptions


def oracle_gate(labels: list[SettlementLabel], exceptions_recorded: int) -> oracle_mod.OracleGateResult:
    counts: dict[str, int] = defaultdict(int)
    for lab in labels:
        counts[lab.oracle_status] += 1
    return oracle_mod.evaluate_oracle_gate(dict(counts), exceptions_recorded)
