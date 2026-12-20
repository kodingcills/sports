"""Kalshi 1-minute bid/ask candles around the decision anchors (Milestone 3, event-driven snapshots).

Event-driven snapshots (``sports.ingest.events``) fire 1-3 minutes after an
information arrival, i.e. at arbitrary minutes. A 60-minute candle would be up
to an hour stale there, which would let a model trade against a quote the
market had already moved away from. The quote for every snapshot is therefore
the latest *1-minute* candle with ``end_period_ts <= as_of_ts`` (still
``available_at_ts = end_period_ts``), falling back to the 60-minute candle.

One request per market covers ``[first anchor - 5 min, last anchor + 70 min]``
of local clock time on the climate date (historical tier:
``/historical/markets/{t}/candlesticks``; live tier: the batch
``/markets/candlesticks``, at most ``LIVE_BATCH_MAX_CANDLES`` candles per
call). Rows are kept only inside ``[anchor - KEEP_BEFORE, anchor + KEEP_AFTER]``
for each anchor, which is every minute an event-driven snapshot of that anchor
can quote at (``events.MAX_DELAY`` <= 60 min) and keeps the store small.
Responses are cached gzip-compressed (``kalshi/candles1m/...json.gz``).

Measured 2026-12-19: a 13-hour 1-minute window is one 50-token call
(~205 KB JSON, ~630 candles: minutes without a book change are absent), so
the ingest is bound by the same ~4 calls/s token bucket as the 60-minute
candles (``pipeline.KALSHI_CANDLE_RATE``).
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import gzip
import json
import logging
from zoneinfo import ZoneInfo

from sports.contracts import fees
from sports.contracts.schemas import STATIONS, KalshiCandle

from .http import CachedClient, HttpError, _atomic_write
from .kalshi import KALSHI_API, normalize_or_drop

log = logging.getLogger(__name__)
UTC = dt.timezone.utc
INTERVAL = 1
ANCHOR_LOCAL_HOURS = (6, 10, 14, 17)
FETCH_BEFORE = dt.timedelta(minutes=5)
FETCH_AFTER = dt.timedelta(minutes=70)
KEEP_BEFORE = dt.timedelta(minutes=5)
KEEP_AFTER = dt.timedelta(minutes=65)
LIVE_BATCH_MAX_CANDLES = 9000
_TZ = {s.series_ticker: s.iana_tz for s in STATIONS.values()}


def anchors_utc(series: str, day: dt.date) -> list[dt.datetime]:
    tz = ZoneInfo(_TZ[series])
    return [dt.datetime.combine(day, dt.time(h), tzinfo=tz).astimezone(UTC) for h in ANCHOR_LOCAL_HOURS]


def fetch_window(series: str, day: dt.date) -> tuple[int, int]:
    a = anchors_utc(series, day)
    return int((a[0] - FETCH_BEFORE).timestamp()), int((a[-1] + FETCH_AFTER).timestamp())


def keep_mask_ts(series: str, day: dt.date, end_ts: int) -> bool:
    t = dt.datetime.fromtimestamp(end_ts, UTC)
    return any(a - KEEP_BEFORE <= t <= a + KEEP_AFTER for a in anchors_utc(series, day))


def _read_gz(client: CachedClient, key: str):
    p = client.cache_path(key)
    if p.exists() and not client.refresh:
        client._bump("cache_hits")
        return json.loads(gzip.decompress(p.read_bytes()))
    return None


def _write_gz(client: CachedClient, key: str, obj) -> None:
    _atomic_write(client.cache_path(key), gzip.compress(json.dumps(obj).encode(), 6))


def hist_minute_candles(client: CachedClient, ticker: str, series: str, day: dt.date) -> list[dict]:
    key = f"kalshi/candles1m/historical/{ticker}.json.gz"
    got = _read_gz(client, key)
    if got is not None:
        return got.get("candlesticks", [])
    a, b = fetch_window(series, day)
    r = client.fetch(f"{KALSHI_API}/historical/markets/{ticker}/candlesticks",
                     params={"start_ts": a, "end_ts": b, "period_interval": INTERVAL}, allow_status=(404,))
    cs = r.json().get("candlesticks", []) if r.status_code == 200 else []
    _write_gz(client, key, {"ticker": ticker, "status": r.status_code, "candlesticks": cs})
    return cs


def live_minute_batch(client: CachedClient, batch: list[tuple[str, str, dt.date]]) -> dict[str, list[dict]]:
    out, todo = {}, []
    for t, ser, day in batch:
        got = _read_gz(client, f"kalshi/candles1m/live/{t}.json.gz")
        if got is not None:
            out[t] = got.get("candlesticks", [])
        else:
            todo.append((t, ser, day))
    if not todo:
        return out
    a = min(fetch_window(s, d)[0] for _, s, d in todo)
    b = max(fetch_window(s, d)[1] for _, s, d in todo)
    r = client.fetch(f"{KALSHI_API}/markets/candlesticks",
                     params={"market_tickers": ",".join(t for t, _, _ in todo), "start_ts": a, "end_ts": b,
                             "period_interval": INTERVAL})
    got = {x["market_ticker"]: x.get("candlesticks", []) for x in r.json().get("markets", [])}
    for t, ser, day in todo:
        lo, hi = fetch_window(ser, day)
        cs = [c for c in got.get(t, []) if lo <= c["end_period_ts"] <= hi]
        _write_gz(client, f"kalshi/candles1m/live/{t}.json.gz", {"ticker": t, "candlesticks": cs})
        out[t] = cs
    return out


def live_batches(markets: list[tuple[str, str, dt.date]], max_candles: int = LIVE_BATCH_MAX_CANDLES):
    by_day: dict[dt.date, list] = {}
    for m in markets:
        by_day.setdefault(m[2], []).append(m)
    out = []
    for day in sorted(by_day):
        batch: list = []
        for m in sorted(by_day[day]):
            trial = batch + [m]
            a = min(fetch_window(s, d)[0] for _, s, d in trial)
            b = max(fetch_window(s, d)[1] for _, s, d in trial)
            if batch and len(trial) * ((b - a) // 60 + 1) > max_candles:
                out.append(batch)
                batch = [m]
            else:
                batch = trial
        if batch:
            out.append(batch)
    return out


def collect_minute_candles(client: CachedClient, markets: list[tuple[str, str, dt.date, str]],
                           workers: int = 4, progress=None) -> tuple[list[KalshiCandle], dict]:
    """``markets``: (ticker, series, climate_date, source_tier). Returns kept 1-min candles and stats."""
    hist = [(t, s, d) for t, s, d, tier in markets if tier == "historical"]
    live = [(t, s, d) for t, s, d, tier in markets if tier == "live"]
    raw: list[fees.NormalizedCandle] = []
    dropped: dict[str, int] = {}
    stats = {"historical_markets": len(hist), "live_markets": len(live), "raw_candles": 0, "errors": 0}

    def keep(t, s, d, cs):
        n = 0
        wins = [(int((a - KEEP_BEFORE).timestamp()), int((a + KEEP_AFTER).timestamp())) for a in anchors_utc(s, d)]
        for c in cs:
            e = c["end_period_ts"]
            if any(lo <= e <= hi for lo, hi in wins):
                x = normalize_or_drop(c, t, INTERVAL, dropped)  # crossed archived quotes: dropped and counted
                if x is not None:
                    raw.append(x)
                    n += 1
        stats["raw_candles"] += len(cs)
        return n

    def one(m):
        try:
            return m, hist_minute_candles(client, *m)
        except HttpError as e:  # recorded, never silently treated as "no quotes"
            log.warning("1-min candles %s: %s", m[0], e)
            stats["errors"] += 1
            return m, None

    with cf.ThreadPoolExecutor(workers) as ex:
        for i, (m, cs) in enumerate(ex.map(one, hist)):
            if cs is not None:
                keep(*m, cs)
            if progress and (i + 1) % 1000 == 0:
                progress(i + 1, len(hist))
        for res in ex.map(lambda b: live_minute_batch(client, b), live_batches(live)):
            for t, cs in res.items():
                s, d = next((s, d) for tt, s, d in live if tt == t)
                keep(t, s, d, cs)
    merged = fees.dedupe_candles(raw)
    stats["crossed_candles_dropped"] = sum(dropped.values())
    stats["crossed_candle_markets"] = dict(sorted(dropped.items()))
    stats["kept_candles"] = len(merged)
    return [KalshiCandle.from_normalized(c) for c in merged], stats
