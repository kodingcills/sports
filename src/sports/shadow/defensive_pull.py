"""Defensive METAR / SPECI quote-puller for Component A (maker adverse-selection protection).

The feed polls free public observation sources and, when a report for a station could move the settlement of one of
its active events, emits a pull signal: maker quotes on the affected event are withdrawn for ``cooldown_s`` seconds
(optionally until the model recomputes). It never takes and never decides a direction; it only removes quotes.

Sources (all free; none needs a key)
------------------------------------
* ``TgftpSource``: NOAA TGFTP ``/data/observations/metar/stations/<ICAO>.TXT`` (latest report per station), one GET
  per station with ``If-Modified-Since`` / ``If-None-Match`` so an unchanged file costs a 304.
* ``AwcSource``: aviationweather.gov ``/api/data/metar?ids=...&format=json`` (all stations in one GET, ETag aware);
  carries ``metarType`` (METAR / SPECI) and the receipt time.
* ``KalshiWeatherSource``: Kalshi's public ``/trade-api/v2/live_data/weather/{city}`` feed. Off by default; it refuses
  to send a request unless constructed with ``enabled=True`` **and** ``SPORTS_ALLOW_KALSHI_WEATHER=1`` is set, so tests
  and the research tooling can never spend the shared Kalshi read budget by accident.

Triggers (per station, climate day in local standard time as the NWS CLI)
-------------------------------------------------------------------------
* ``speci``: any new SPECI.
* ``new_max``: the report's whole-degree F temperature exceeds the running maximum of the climate day.
* ``crossing``: the running maximum crosses a bracket threshold of an active event (a subset of ``new_max``,
  reported separately because it changes the winning bracket for certain).
* ``approach``: the temperature is within ``near_f`` below the next threshold above the running maximum.
* ``jump``: |temperature - previous report| >= ``jump_f``.

Only reports received within ``max_report_age_s`` of their observation time trigger (a restart's backfill never
pulls). Reports are de-duplicated across sources on (station, observation time); the first source to deliver wins
and every source's delivery latency is recorded.

Threading
---------
``DefensivePullFeed.start_thread()`` runs the pollers on their own asyncio loop in a daemon thread (HTTP calls go
through ``asyncio.to_thread`` so one slow host never blocks the others). The L2 loop only calls the non-blocking
``drain()`` / ``QuotePullPolicy.is_pulled()`` and ``PullLogger.flush(con)`` on its own DuckDB connection.
"""

from __future__ import annotations

import asyncio
import collections
import datetime as dt
import json
import math
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Callable, Iterable, Sequence

from ..contracts.metar import parse_metar_temps
from ..contracts.schemas import STATIONS

UTC = dt.timezone.utc
TGFTP_URL = "https://tgftp.nws.noaa.gov/data/observations/metar/stations/{icao}.TXT"
AWC_URL = "https://aviationweather.gov/api/data/metar"
KALSHI_WEATHER_URL = "https://api.elections.kalshi.com/trade-api/v2/live_data/weather/{city}"
USER_AGENT = "sports-weather-research/0.1 (defensive quote-pull; polite polling)"
SMOKE_STATIONS = ("KNYC", "KORD", "KMDW", "KMIA", "KAUS", "KDEN", "KLAX", "KPHL")

# local-standard-time offsets (NWS climate day); settlement stations from the contract registry plus KORD
LST_OFFSET_H: dict[str, int] = {s.station_id: s.lst_utc_offset_h for s in STATIONS.values()}
LST_OFFSET_H.setdefault("KORD", -6)


# ---------------------------------------------------------------- observations
def tenth_c_to_whole_f(tenth_c: int) -> int:
    """Whole-degree F as the ASOS / CLI rounding (half up) of a 0.1 C reading, in exact integer arithmetic."""
    num = 9 * int(tenth_c) + 1600  # F = num / 50
    return (num + 25) // 50


@dataclass(frozen=True)
class Obs:
    station: str
    obs_ts: dt.datetime          # UTC, aware
    kind: str                    # METAR | SPECI
    tenth_c: int | None          # T-group (0.1 C) when present, else body whole C x 10
    precision: str               # TENTH_C | WHOLE_C | NONE
    raw: str
    source: str
    received_ts: dt.datetime     # UTC, aware: when this process had the report

    @property
    def temp_f(self) -> int | None:
        return None if self.tenth_c is None else tenth_c_to_whole_f(self.tenth_c)

    @property
    def latency_s(self) -> float:
        return (self.received_ts - self.obs_ts).total_seconds()


_HDR_RE = re.compile(r"\b([A-Z][A-Z0-9]{3})\s+(\d{2})(\d{2})(\d{2})Z\b")


def obs_time_from_raw(raw: str, ref: dt.datetime) -> tuple[str, dt.datetime] | None:
    """(ICAO, observation time) from the ``CCCC ddhhmmZ`` group; the month / year come from ``ref`` (handles a
    report from the last day of the previous month)."""
    m = _HDR_RE.search(raw)
    if not m:
        return None
    icao, d, h, mi = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
    if h > 23 or mi > 59 or d < 1 or d > 31:
        return None
    y, mo = ref.year, ref.month
    for _ in range(2):
        try:
            t = dt.datetime(y, mo, d, h, mi, tzinfo=UTC)
        except ValueError:
            t = None
        if t is not None and t <= ref + dt.timedelta(hours=2):
            return icao, t
        mo -= 1
        if mo == 0:
            y, mo = y - 1, 12
    return None


def obs_from_raw(raw: str, source: str, received_ts: dt.datetime, kind: str | None = None,
                 station: str | None = None, obs_ts: dt.datetime | None = None) -> Obs | None:
    raw = " ".join(raw.split())
    if not raw:
        return None
    if obs_ts is None or station is None:
        hit = obs_time_from_raw(raw, received_ts)
        if hit is None:
            return None
        station = station or hit[0]
        obs_ts = obs_ts or hit[1]
    if kind is None:
        kind = "SPECI" if raw.startswith("SPECI") else "METAR"
    t = parse_metar_temps(raw)
    if t.tgroup_tenth_c is not None:
        tc, prec = t.tgroup_tenth_c, "TENTH_C"
    elif t.body_whole_c is not None:
        tc, prec = t.body_whole_c * 10, "WHOLE_C"
    else:
        tc, prec = None, "NONE"
    return Obs(station, obs_ts, kind, tc, prec, raw, source, received_ts)


def parse_tgftp(text: str, received_ts: dt.datetime, routine_minutes: Iterable[int] = range(45, 60)) -> Obs | None:
    """TGFTP station file: ``yyyy/mm/dd hh:mm`` then the report. TGFTP drops the METAR / SPECI keyword; a report
    whose minute lies outside the station's routine window (default :45-:59) is classed SPECI."""
    lines = [x.strip() for x in text.strip().splitlines() if x.strip()]
    if len(lines) < 2:
        return None
    raw = " ".join(lines[1:])
    o = obs_from_raw(raw, "tgftp", received_ts)
    if o is None:
        return None
    if not raw.startswith("SPECI") and o.obs_ts.minute not in set(routine_minutes):
        o = Obs(o.station, o.obs_ts, "SPECI", o.tenth_c, o.precision, o.raw, o.source, o.received_ts)
    return o


def parse_awc_json(payload, received_ts: dt.datetime) -> list[Obs]:
    out = []
    for r in payload if isinstance(payload, list) else []:
        try:
            raw = str(r.get("rawOb") or "")
            st = str(r.get("icaoId") or "") or None
            ot = r.get("obsTime")
            ots = dt.datetime.fromtimestamp(int(ot), tz=UTC) if ot is not None else None
            kind = str(r.get("metarType") or "").upper() or None
            if kind not in ("METAR", "SPECI"):
                kind = None
        except (TypeError, ValueError, AttributeError, OverflowError):
            continue
        o = obs_from_raw(raw, "awc", received_ts, kind=kind, station=st, obs_ts=ots)
        if o is not None:
            out.append(o)
    return out


# ---------------------------------------------------------------- resilience
@dataclass
class CircuitBreaker:
    """Opens after ``threshold`` consecutive failures; stays open ``base_open_s`` x 2^(trips-1) (capped)."""

    threshold: int = 3
    base_open_s: float = 60.0
    max_open_s: float = 900.0
    failures: int = 0
    trips: int = 0
    open_until: float = 0.0

    def allow(self, now: float) -> bool:
        return now >= self.open_until

    def success(self) -> None:
        self.failures = 0
        self.trips = 0

    def failure(self, now: float) -> bool:
        """Record a failure; True when this failure opened the breaker."""
        self.failures += 1
        if self.failures >= self.threshold:
            self.trips += 1
            self.failures = 0
            self.open_until = now + min(self.max_open_s, self.base_open_s * 2 ** (self.trips - 1))
            return True
        return False

    @property
    def is_open(self) -> bool:
        return time.monotonic() < self.open_until


def backoff_delay(attempt: int, base: float = 2.0, cap: float = 60.0, rng: random.Random | None = None) -> float:
    """Full-jitter exponential backoff."""
    r = rng or random
    return r.uniform(0, min(cap, base * 2 ** max(0, attempt)))


@dataclass
class FetchResult:
    source: str
    key: str
    status: int | None
    ok: bool
    changed: bool
    elapsed_s: float
    error: str | None = None
    obs: list = field(default_factory=list)


class _HttpSource:
    name = "http"

    def __init__(self, session=None, timeout_s: float = 8.0, clock: Callable[[], dt.datetime] | None = None):
        if session is None:
            import requests

            session = requests.Session()
            session.headers["User-Agent"] = USER_AGENT
        self.session = session
        self.timeout_s = timeout_s
        self.clock = clock or (lambda: dt.datetime.now(UTC))
        self.validators: dict[str, dict] = {}
        self.breakers: dict[str, CircuitBreaker] = collections.defaultdict(CircuitBreaker)
        self.retry_after: dict[str, float] = {}

    def _conditional_headers(self, key: str) -> dict:
        v = self.validators.get(key, {})
        h = {}
        if v.get("etag"):
            h["If-None-Match"] = v["etag"]
        if v.get("last_modified"):
            h["If-Modified-Since"] = v["last_modified"]
        return h

    def _get(self, key: str, url: str, params: dict | None = None) -> tuple[FetchResult, object | None]:
        now = time.monotonic()
        br = self.breakers[key]
        if not br.allow(now) or now < self.retry_after.get(key, 0.0):
            return FetchResult(self.name, key, None, False, False, 0.0, "circuit_open"), None
        t0 = time.monotonic()
        try:
            r = self.session.get(url, params=params, headers=self._conditional_headers(key), timeout=self.timeout_s)
        except Exception as e:  # network errors of any kind feed the breaker
            br.failure(time.monotonic())
            return FetchResult(self.name, key, None, False, False, time.monotonic() - t0, type(e).__name__), None
        el = time.monotonic() - t0
        st = int(getattr(r, "status_code", 0) or 0)
        if st == 304:
            br.success()
            return FetchResult(self.name, key, st, True, False, el), None
        if st == 429 or st >= 500:
            br.failure(time.monotonic())
            ra = _retry_after_s(getattr(r, "headers", {}) or {})
            if ra:
                self.retry_after[key] = time.monotonic() + ra
            return FetchResult(self.name, key, st, False, False, el, f"http_{st}"), None
        if st != 200:
            br.failure(time.monotonic())
            return FetchResult(self.name, key, st, False, False, el, f"http_{st}"), None
        hd = getattr(r, "headers", {}) or {}
        self.validators[key] = {"etag": hd.get("ETag") or hd.get("etag"),
                                "last_modified": hd.get("Last-Modified") or hd.get("last-modified")}
        br.success()
        return FetchResult(self.name, key, st, True, True, el), r


def _retry_after_s(headers) -> float:
    v = headers.get("Retry-After") or headers.get("retry-after")
    if not v:
        return 0.0
    try:
        return max(0.0, float(v))
    except ValueError:
        try:
            return max(0.0, (parsedate_to_datetime(v) - dt.datetime.now(UTC)).total_seconds())
        except (TypeError, ValueError):
            return 0.0


class TgftpSource(_HttpSource):
    name = "tgftp"

    def fetch(self, station: str) -> FetchResult:
        res, r = self._get(station, TGFTP_URL.format(icao=station))
        if r is not None:
            o = parse_tgftp(r.text, self.clock())
            if o is None:
                self.breakers[station].failure(time.monotonic())
                res.ok, res.error = False, "parse_error"
            elif o.station != station:
                res.ok, res.error = False, f"station_mismatch:{o.station}"
            else:
                res.obs = [o]
        return res

    async def poll(self, stations: Sequence[str]) -> list[FetchResult]:
        return list(await asyncio.gather(*[asyncio.to_thread(self.fetch, s) for s in stations]))


class AwcSource(_HttpSource):
    name = "awc"

    def __init__(self, *a, hours: int = 2, **k):  # the API rejects fractional hours (HTTP 400)
        super().__init__(*a, **k)
        self.hours = int(hours)

    def fetch_all(self, stations: Sequence[str]) -> FetchResult:
        key = ",".join(sorted(stations))
        res, r = self._get(key, AWC_URL, {"ids": key, "format": "json", "hours": self.hours})
        if r is not None:
            try:
                payload = json.loads(r.text) if r.text.strip() else []
            except ValueError:
                self.breakers[key].failure(time.monotonic())
                res.ok, res.error = False, "parse_error"
                return res
            res.obs = [o for o in parse_awc_json(payload, self.clock()) if o.station in set(stations)]
        return res

    async def poll(self, stations: Sequence[str]) -> list[FetchResult]:
        return [await asyncio.to_thread(self.fetch_all, stations)]


class KalshiWeatherSource(_HttpSource):
    """Optional and off by default (see module docstring). ``city_of`` maps an ICAO station to Kalshi's city key."""

    name = "kalshi_weather"
    ENV_FLAG = "SPORTS_ALLOW_KALSHI_WEATHER"

    def __init__(self, city_of: dict[str, str], *a, enabled: bool = False, **k):
        super().__init__(*a, **k)
        self.city_of = dict(city_of)
        self.enabled = bool(enabled)

    @property
    def active(self) -> bool:
        return self.enabled and os.environ.get(self.ENV_FLAG) == "1"

    def fetch(self, station: str) -> FetchResult:
        if not self.active:
            return FetchResult(self.name, station, None, False, False, 0.0, "disabled")
        city = self.city_of.get(station)
        if not city:
            return FetchResult(self.name, station, None, False, False, 0.0, "no_city")
        res, r = self._get(station, KALSHI_WEATHER_URL.format(city=city), {"detailed": "true"})
        if r is not None:
            try:
                payload = json.loads(r.text)
            except ValueError:
                res.ok, res.error = False, "parse_error"
                return res
            res.obs = [o for o in (obs_from_raw(x, self.name, self.clock()) for x in _raw_reports(payload))
                       if o is not None and o.station == station]
        return res

    async def poll(self, stations: Sequence[str]) -> list[FetchResult]:
        if not self.active:
            return []
        return list(await asyncio.gather(*[asyncio.to_thread(self.fetch, s) for s in stations]))


def _raw_reports(payload) -> list[str]:
    """Every string in a JSON document that looks like a raw METAR / SPECI (schema-agnostic)."""
    out = []

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str) and _HDR_RE.search(x) and ("/" in x):
            out.append(x)

    walk(payload)
    return out


# ---------------------------------------------------------------- trigger detection
@dataclass(frozen=True)
class TriggerConfig:
    speci: bool = True
    new_max: bool = True
    near_f: int = 1                 # approach: within near_f below the next threshold above the running max
    jump_f: int = 3                 # |T - previous report| >= jump_f
    cooldown_s: float = 600.0       # pull length
    until_recompute: bool = False   # keep pulled after the cooldown until the model recomputes the event
    max_report_age_s: float = 1800.0  # older deliveries (restart backfill) update state but never pull


@dataclass(frozen=True)
class PullSignal:
    station: str
    event_tickers: tuple
    reasons: tuple
    kind: str
    obs_ts: dt.datetime
    detected_ts: dt.datetime
    latency_s: float
    temp_f: int | None
    running_max_before_f: int | None
    until_ts: dt.datetime
    source: str


@dataclass
class _StationState:
    climate_date: dt.date | None = None
    running_max_f: int | None = None
    last_temp_f: int | None = None
    last_obs_ts: dt.datetime | None = None


def climate_date_of(station: str, ts: dt.datetime) -> dt.date:
    off = LST_OFFSET_H.get(station, -5)
    return (ts.astimezone(UTC) + dt.timedelta(hours=off)).date()


def thresholds_from_brackets(brackets: Iterable[tuple]) -> tuple[int, ...]:
    """Integer F values at which the winning bracket changes: every finite ``lo`` and ``hi + 1`` (brackets are
    inclusive integer ranges ``[lo, hi]``; open tails have ``None`` / NaN)."""
    def finite(x):
        try:
            v = float(x)
        except (TypeError, ValueError):
            return None  # None, pandas NA
        return v if math.isfinite(v) else None

    out = set()
    for lo, hi in brackets:
        lo, hi = finite(lo), finite(hi)
        if lo is not None:
            out.add(int(lo))
        if hi is not None:
            out.add(int(hi) + 1)
    return tuple(sorted(out))


class MetarTriggerDetector:
    """Per-station running state; ``observe`` returns pull signals for the station's active events."""

    def __init__(self, cfg: TriggerConfig | None = None):
        self.cfg = cfg or TriggerConfig()
        self.state: dict[str, _StationState] = collections.defaultdict(_StationState)
        self.events: dict[str, dict[str, tuple]] = collections.defaultdict(dict)  # station -> ev -> (date, thr)
        self.seen: dict[tuple, Obs] = {}
        self.latency: list[dict] = []

    def set_event(self, station: str, event_ticker: str, climate_date: dt.date, thresholds: Sequence[int]) -> None:
        self.events[station][event_ticker] = (climate_date, tuple(sorted(int(t) for t in thresholds)))

    def drop_event(self, station: str, event_ticker: str) -> None:
        self.events[station].pop(event_ticker, None)

    def seed_running_max(self, station: str, climate_date: dt.date, running_max_f: int | None) -> None:
        s = self.state[station]
        s.climate_date, s.running_max_f = climate_date, running_max_f

    def observe(self, o: Obs) -> list[PullSignal]:
        k2 = (o.station, o.obs_ts)
        self.latency.append({"station": o.station, "obs_ts": o.obs_ts, "source": o.source, "kind": o.kind,
                             "latency_s": o.latency_s, "first": k2 not in self.seen})
        if k2 in self.seen:
            first = self.seen[k2]
            if o.kind == "SPECI" and first.kind != "SPECI":  # a later source may know the report type better
                self.seen[k2] = Obs(first.station, first.obs_ts, "SPECI", first.tenth_c, first.precision,
                                    first.raw, first.source, first.received_ts)
            return []
        self.seen[k2] = o
        if len(self.seen) > 20_000:  # bounded memory
            for kk in list(self.seen)[:10_000]:
                self.seen.pop(kk, None)
        s = self.state[o.station]
        if s.last_obs_ts is not None and o.obs_ts < s.last_obs_ts:
            return []  # out-of-order older report: never moves state backwards
        d = climate_date_of(o.station, o.obs_ts)
        if s.climate_date != d:
            s.climate_date, s.running_max_f = d, None
        t = o.temp_f
        before = s.running_max_f
        prev_t = s.last_temp_f
        reasons = []
        if self.cfg.speci and o.kind == "SPECI":
            reasons.append("speci")
        thr_all = set()
        affected = []
        for ev, (ed, thr) in self.events.get(o.station, {}).items():
            if ed == d:
                affected.append(ev)
                thr_all.update(thr)
        if t is not None:
            if self.cfg.new_max and before is not None and t > before:
                reasons.append("new_max")
                if any(before < x <= t for x in thr_all):
                    reasons.append("crossing")
            ref = t if before is None else max(t, before)
            up = [x for x in thr_all if x > ref]
            if self.cfg.near_f > 0 and up and min(up) - t <= self.cfg.near_f and (before is None or t >= before):
                reasons.append("approach")
            if self.cfg.jump_f > 0 and prev_t is not None and abs(t - prev_t) >= self.cfg.jump_f:
                reasons.append("jump")
            s.running_max_f = t if before is None else max(before, t)
            s.last_temp_f = t
        s.last_obs_ts = o.obs_ts
        if not reasons or not affected or o.latency_s > self.cfg.max_report_age_s:
            return []
        until = o.received_ts + dt.timedelta(seconds=self.cfg.cooldown_s)
        return [PullSignal(o.station, tuple(sorted(affected)), tuple(dict.fromkeys(reasons)), o.kind, o.obs_ts,
                           o.received_ts, o.latency_s, t, before, until, o.source)]


# ---------------------------------------------------------------- quote-pull policy
class QuotePullPolicy:
    """Which events must have no resting maker quotes right now (thread-safe)."""

    def __init__(self, until_recompute: bool = False):
        self.until_recompute = until_recompute
        self._lock = threading.Lock()
        self.pulled_until: dict[str, dt.datetime] = {}
        self.await_recompute: dict[str, dt.datetime] = {}

    def on_signal(self, sig: PullSignal) -> list[str]:
        with self._lock:
            for ev in sig.event_tickers:
                cur = self.pulled_until.get(ev)
                if cur is None or sig.until_ts > cur:
                    self.pulled_until[ev] = sig.until_ts
                if self.until_recompute:
                    self.await_recompute[ev] = max(self.await_recompute.get(ev, sig.detected_ts), sig.detected_ts)
        return list(sig.event_tickers)

    def on_recompute(self, event_ticker: str, model_ts: dt.datetime) -> None:
        """The model recomputed the event with data as of ``model_ts``; clears a recompute hold it covers."""
        with self._lock:
            t = self.await_recompute.get(event_ticker)
            if t is not None and model_ts >= t:
                self.await_recompute.pop(event_ticker, None)

    def is_pulled(self, event_ticker: str, now: dt.datetime) -> bool:
        with self._lock:
            u = self.pulled_until.get(event_ticker)
            if u is not None and now < u:
                return True
            return event_ticker in self.await_recompute

    def gate(self, event_ticker: str, chosen: list, now: dt.datetime) -> list:
        """Component A hook: drop every order planned for a pulled event (``compa_l2.plan_event()["chosen"]``)."""
        return [] if self.is_pulled(event_ticker, now) else chosen


# ---------------------------------------------------------------- logging (DuckDB, flushed from the L2 thread)
LOG_DDL = {
    "dp_obs": ("station VARCHAR, obs_ts TIMESTAMPTZ, kind VARCHAR, source VARCHAR, received_ts TIMESTAMPTZ, "
               "latency_s DOUBLE, tenth_c INTEGER, temp_f INTEGER, first_delivery BOOLEAN, backlog BOOLEAN, "
               "raw VARCHAR"),
    "dp_signals": ("station VARCHAR, event_tickers VARCHAR, reasons VARCHAR, kind VARCHAR, obs_ts TIMESTAMPTZ, "
                   "detected_ts TIMESTAMPTZ, latency_s DOUBLE, temp_f INTEGER, running_max_before_f INTEGER, "
                   "until_ts TIMESTAMPTZ, source VARCHAR"),
    "dp_fetch": ("ts TIMESTAMPTZ, source VARCHAR, key VARCHAR, status INTEGER, ok BOOLEAN, changed BOOLEAN, "
                 "elapsed_s DOUBLE, error VARCHAR"),
}


class PullLogger:
    """Bounded thread-safe buffers; ``flush(con)`` writes them with one ``executemany`` per table."""

    def __init__(self, maxlen: int = 50_000):
        self._buf = {k: collections.deque(maxlen=maxlen) for k in LOG_DDL}
        self._lock = threading.Lock()
        self.dropped = 0

    def obs(self, o: Obs, first: bool, backlog: bool = False) -> None:
        self._put("dp_obs", (o.station, o.obs_ts, o.kind, o.source, o.received_ts, o.latency_s, o.tenth_c, o.temp_f,
                             first, backlog, o.raw))

    def signal(self, s: PullSignal) -> None:
        self._put("dp_signals", (s.station, ",".join(s.event_tickers), ",".join(s.reasons), s.kind, s.obs_ts,
                                 s.detected_ts, s.latency_s, s.temp_f, s.running_max_before_f, s.until_ts, s.source))

    def fetch(self, ts: dt.datetime, r: FetchResult) -> None:
        self._put("dp_fetch", (ts, r.source, r.key, r.status, r.ok, r.changed, r.elapsed_s, r.error))

    def _put(self, table: str, row: tuple) -> None:
        with self._lock:
            b = self._buf[table]
            if len(b) == b.maxlen:
                self.dropped += 1
            b.append(row)

    def pending(self) -> int:
        with self._lock:
            return sum(len(b) for b in self._buf.values())

    def flush(self, con) -> dict:
        with self._lock:
            rows = {k: list(b) for k, b in self._buf.items()}
            for b in self._buf.values():
                b.clear()
        n = {}
        for t, rs in rows.items():
            con.execute(f"CREATE TABLE IF NOT EXISTS {t} ({LOG_DDL[t]})")
            if rs:
                ph = ", ".join(["?"] * len(rs[0]))
                con.executemany(f"INSERT INTO {t} VALUES ({ph})", rs)
            n[t] = len(rs)
        return n


# ---------------------------------------------------------------- the feed
@dataclass(frozen=True)
class PollSchedule:
    base_s: float = 30.0      # every source, every station
    fast_s: float = 10.0      # around the routine report minute
    fast_minutes: tuple = tuple(range(50, 60)) + (0, 1, 2)

    def interval(self, now: dt.datetime) -> float:
        return self.fast_s if now.minute in self.fast_minutes else self.base_s


class DefensivePullFeed:
    def __init__(self, stations: Sequence[str], sources: Sequence, detector: MetarTriggerDetector | None = None,
                 policy: QuotePullPolicy | None = None, logger: PullLogger | None = None,
                 schedule: PollSchedule | None = None, clock: Callable[[], dt.datetime] | None = None):
        self.stations = tuple(stations)
        self.sources = list(sources)
        self.detector = detector or MetarTriggerDetector()
        self.policy = policy or QuotePullPolicy(self.detector.cfg.until_recompute)
        self.logger = logger or PullLogger()
        self.schedule = schedule or PollSchedule()
        self.clock = clock or (lambda: dt.datetime.now(UTC))
        self._signals: collections.deque = collections.deque(maxlen=10_000)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.errors = collections.Counter()
        self.cycles = 0
        self._primed: set = set()
        self._delivered: dict = {}   # (source, station, obs_ts) already delivered (insertion-ordered, bounded)
        self._newest: dict = {}      # (source, station) -> newest obs_ts delivered

    # -- processing (used by the pollers and by offline replay)
    def ingest(self, results: Iterable[FetchResult]) -> list[PullSignal]:
        """Feed fetch results through the detector. A report a source already delivered is dropped (AWC returns its
        whole window on every changed response). Reports in a source's first successful response for a key, and
        reports older than the newest one that source already delivered for the station, are backlog: they update
        state and are logged with ``backlog``, and their age is not a delivery latency."""
        out = []
        for r in results:
            self.logger.fetch(self.clock(), r)
            if not r.ok and r.error:
                self.errors[(r.source, r.error)] += 1
            backlog = r.ok and r.changed and (r.source, r.key) not in self._primed
            if r.ok and r.changed:
                self._primed.add((r.source, r.key))
            for o in sorted(r.obs, key=lambda x: x.obs_ts):
                sk = (o.source, o.station, o.obs_ts)
                if sk in self._delivered:
                    continue
                self._delivered[sk] = None
                if len(self._delivered) > 50_000:
                    for kk in list(self._delivered)[:25_000]:
                        self._delivered.pop(kk, None)
                newest = self._newest.get((o.source, o.station))
                late = newest is not None and o.obs_ts < newest
                self._newest[(o.source, o.station)] = o.obs_ts if newest is None else max(newest, o.obs_ts)
                first = (o.station, o.obs_ts) not in self.detector.seen
                sigs = self.detector.observe(o)
                self.logger.obs(o, first, backlog or late)
                for s in sigs:
                    self.policy.on_signal(s)
                    self.logger.signal(s)
                    out.append(s)
        if out:
            with self._lock:
                self._signals.extend(out)
        return out

    def drain(self) -> list[PullSignal]:
        """Non-blocking: every signal produced since the last call."""
        with self._lock:
            out = list(self._signals)
            self._signals.clear()
        return out

    async def _source_loop(self, src) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                res = await src.poll(self.stations)
                self.ingest(res)
            except Exception as e:  # a poller must never die
                self.errors[(getattr(src, "name", "?"), type(e).__name__)] += 1
            self.cycles += 1
            wait = max(0.5, self.schedule.interval(self.clock()) - (time.monotonic() - t0))
            await asyncio.sleep(wait * random.uniform(0.9, 1.1))

    async def run(self, seconds: float | None = None) -> None:
        tasks = [asyncio.create_task(self._source_loop(s)) for s in self.sources]
        try:
            if seconds is None:
                while not self._stop.is_set():
                    await asyncio.sleep(0.5)
            else:
                await asyncio.sleep(seconds)
        finally:
            self._stop.set()
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def start_thread(self) -> threading.Thread:
        self._stop.clear()
        self._thread = threading.Thread(target=lambda: asyncio.run(self.run()), name="defensive-pull", daemon=True)
        self._thread.start()
        return self._thread

    def stop(self, timeout: float = 15.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)


# ---------------------------------------------------------------- live smoke test (read-only, NOAA / AWC only)
def smoke(seconds: float = 45.0, stations: Sequence[str] = SMOKE_STATIONS, schedule: PollSchedule | None = None
          ) -> dict:
    """Poll TGFTP + AWC for ``seconds`` and report parsing, delivery latency and errors. Sends no Kalshi request."""
    sources = [TgftpSource(), AwcSource()]
    det = MetarTriggerDetector(TriggerConfig())
    for s in stations:  # an active pseudo-event per station so the trigger path is exercised end to end
        det.set_event(s, f"SMOKE-{s}", climate_date_of(s, dt.datetime.now(UTC)), ())
    feed = DefensivePullFeed(stations, sources, det, schedule=schedule or PollSchedule(base_s=15.0, fast_s=10.0))
    t0 = time.monotonic()
    asyncio.run(feed.run(seconds))
    wall = time.monotonic() - t0
    import duckdb

    con = duckdb.connect(":memory:")
    feed.logger.flush(con)
    con.execute("SET TimeZone = 'UTC'")
    obs = con.execute("""SELECT station, source, kind, obs_ts, latency_s, temp_f, tenth_c, backlog FROM dp_obs
                         QUALIFY row_number() OVER (PARTITION BY station, source ORDER BY obs_ts DESC) = 1
                         ORDER BY station, source""").fetchall()
    new = con.execute("""SELECT station, source, kind, obs_ts, latency_s, first_delivery FROM dp_obs
                         WHERE NOT backlog ORDER BY obs_ts, station, source""").fetchall()
    sigs = con.execute("SELECT station, reasons, kind, obs_ts, latency_s, source FROM dp_signals ORDER BY obs_ts").fetchall()
    fetch = con.execute("""SELECT source, count(*), count(*) FILTER (WHERE ok), count(*) FILTER (WHERE status = 304),
                                  count(*) FILTER (WHERE NOT ok), median(elapsed_s), max(elapsed_s),
                                  list(DISTINCT error) FILTER (WHERE error IS NOT NULL)
                           FROM dp_fetch GROUP BY source ORDER BY source""").fetchall()
    con.close()
    return {
        "seconds": round(wall, 1), "stations": list(stations),
        "latest": [{"station": r[0], "source": r[1], "kind": r[2], "obs_ts": r[3].isoformat(),
                    "age_min": round(r[4] / 60.0, 2), "temp_f": r[5], "tenth_c": r[6], "backlog": r[7]} for r in obs],
        "new_deliveries": [{"station": r[0], "source": r[1], "kind": r[2], "obs_ts": r[3].isoformat(),
                            "latency_min": round(r[4] / 60.0, 2), "first_source": r[5]} for r in new],
        "signals": [{"station": r[0], "reasons": r[1], "kind": r[2], "obs_ts": r[3].isoformat(),
                     "latency_min": round(r[4] / 60.0, 2), "source": r[5]} for r in sigs],
        "fetch": [{"source": r[0], "requests": r[1], "ok": r[2], "not_modified": r[3], "errors": r[4],
                   "median_rtt_s": round(r[5], 3) if r[5] is not None else None,
                   "max_rtt_s": round(r[6], 3) if r[6] is not None else None, "error_kinds": r[7]} for r in fetch],
        "errors": {f"{k[0]}:{k[1]}": v for k, v in feed.errors.items()},
        "kalshi_requests": 0,
    }


def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke", help="read-only live smoke test against NOAA TGFTP + aviationweather.gov")
    s.add_argument("--seconds", type=float, default=45.0)
    s.add_argument("--stations", default=",".join(SMOKE_STATIONS))
    s.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "smoke":
        res = smoke(a.seconds, [x.strip().upper() for x in a.stations.split(",") if x.strip()])
        txt = json.dumps(res, indent=2, default=str)
        if a.out:
            with open(a.out, "w") as fh:
                fh.write(txt + "\n")
        print(txt)


if __name__ == "__main__":
    main()


__all__ = ["Obs", "TriggerConfig", "PullSignal", "MetarTriggerDetector", "QuotePullPolicy", "PullLogger",
           "DefensivePullFeed", "TgftpSource", "AwcSource", "KalshiWeatherSource", "CircuitBreaker", "PollSchedule",
           "parse_tgftp", "parse_awc_json", "obs_from_raw", "thresholds_from_brackets", "tenth_c_to_whole_f",
           "climate_date_of", "backoff_delay", "smoke"]
