"""Kalshi settled markets and 60-minute bid/ask candles, both API tiers.

Public, unauthenticated REST (probe 1). Rules applied here:

* ``/historical/cutoff`` is read on every run and recorded in ``ingest_meta``.
* Markets are listed from BOTH ``/historical/markets`` and ``/markets`` for
  each series (paged) and deduplicated by ticker. A ticker present in both
  tiers keeps the historical row (``source_tier = historical``).
* Candles: historical-tier markets via
  ``/historical/markets/{ticker}/candlesticks``; live-tier markets via the
  batch ``/markets/candlesticks?market_tickers=...``. Tickers listed in both
  tiers are fetched from both and merged with ``fees.dedupe_candles``
  (identical duplicates collapse to the historical row, differing duplicates
  raise ``CandleTierConflict``).
* Field names are normalised with ``fees.normalize_candle`` (historical
  ``close``/``volume`` vs live ``close_dollars``/``volume_fp``).
* The climate date comes from the event ticker only (``KalshiMarket``
  validator), never from ``close_time``.
* 60-minute candles suffice for Milestone 1: every decision time is on the
  hour (local and UTC offsets are whole hours), so the candle ending exactly
  at ``as_of_ts`` is already available (``available_at_ts = end_period_ts``).
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
import logging
import re
from decimal import Decimal
from typing import Any, Iterable

from sports.contracts import fees
from sports.contracts.schemas import KalshiCandle, KalshiMarket

from .http import CachedClient, _atomic_write

log = logging.getLogger(__name__)

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"
CANDLE_INTERVAL_MIN = 60
LIVE_BATCH_TICKERS = 60  # at most 10 events x 6 markets per batch request
LIVE_BATCH_MAX_CANDLES = 9000  # API cap is 10,000 requested candlesticks per batch call
UTC = dt.timezone.utc


def parse_ts(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(UTC)


def _dollars(v: Any) -> Decimal | None:
    if v is None or v == "":
        return None
    return Decimal(str(v))


def fetch_cutoff(client: CachedClient) -> dict[str, str]:
    """Always fetched live (never cached): the tier boundary moves over time."""
    return client.fetch(f"{KALSHI_API}/historical/cutoff").json()


def list_series_markets(client: CachedClient, series: str, tier: str) -> list[dict]:
    """All markets of one series in one tier (paged, cached per page)."""
    path = "/historical/markets" if tier == "historical" else "/markets"
    out: list[dict] = []
    cursor = ""
    page = 0
    while True:
        params = {"series_ticker": series, "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        d = client.get_json(f"kalshi/markets/{tier}/{series}/page{page:04d}.json", KALSHI_API + path, params)
        out += d.get("markets", [])
        cursor = d.get("cursor") or ""
        page += 1
        if not cursor:
            return out


_SUB_BETWEEN = re.compile(r"^(-?\d+)° to (-?\d+)°$")
_SUB_ABOVE = re.compile(r"^(-?\d+)° or above$")
_SUB_BELOW = re.compile(r"^(-?\d+)° or below$")


def strike_from_subtitle(ticker: str, yes_sub_title: str | None) -> tuple[str, float | None, float | None]:
    """(strike_type, floor_strike, cap_strike) from ``yes_sub_title`` when the API leaves them null.

    Observed on 125 event-days of Jan-Feb 2025 (one market per event, always
    the YES market). Same semantics as the API fields (SPEC 4.3): "70° to 71°"
    -> between 70..71; "84° or above" -> greater, floor 83 (YES iff R >= 84);
    "53° or below" -> less, cap 54 (YES iff R <= 53). The ticker's strike code
    must agree (B70.5, T83, T54), otherwise this raises.
    """
    t = (yes_sub_title or "").strip()
    code = ticker.rsplit("-", 1)[1]
    if m := _SUB_BETWEEN.match(t):
        lo, hi = int(m.group(1)), int(m.group(2))
        out, want = ("between", float(lo), float(hi)), f"B{(lo + hi) / 2:g}"
    elif m := _SUB_ABOVE.match(t):
        f = int(m.group(1)) - 1
        out, want = ("greater", float(f), None), f"T{f}"
    elif m := _SUB_BELOW.match(t):
        c = int(m.group(1)) + 1
        out, want = ("less", None, float(c)), f"T{c}"
    else:
        raise ValueError(f"{ticker}: cannot parse yes_sub_title {yes_sub_title!r}")
    if code != want:
        raise ValueError(f"{ticker}: subtitle {yes_sub_title!r} implies strike code {want}, ticker has {code}")
    return out


def market_row(m: dict, tier: str) -> KalshiMarket:
    """Validated ``KalshiMarket`` from an API market object."""
    if not m.get("strike_type") and m.get("floor_strike") is None and m.get("cap_strike") is None:
        st, fl, cp = strike_from_subtitle(m["ticker"], m.get("yes_sub_title"))
        m = {**m, "strike_type": st, "floor_strike": fl, "cap_strike": cp}
    return KalshiMarket(
        ticker=m["ticker"],
        event_ticker=m["event_ticker"],
        series_ticker=fees.parse_kalshi_ticker(m["event_ticker"]).series_ticker,
        climate_date=fees.parse_kalshi_ticker(m["event_ticker"]).climate_date,
        strike_type=m.get("strike_type") or None,
        floor_strike=float(m["floor_strike"]) if m.get("floor_strike") is not None else None,
        cap_strike=float(m["cap_strike"]) if m.get("cap_strike") is not None else None,
        yes_sub_title=m.get("yes_sub_title"),
        result=(m.get("result") or None),
        settlement_value_dollars=_dollars(m.get("settlement_value_dollars")),
        expiration_value=m.get("expiration_value"),
        settlement_ts=parse_ts(m.get("settlement_ts")),
        close_time=parse_ts(m["close_time"]),
        rules_primary=m.get("rules_primary") or "",
        status=m.get("status") or "",
        source_tier=tier,
    )


def collect_markets(
    client: CachedClient, series: Iterable[str], start: dt.date, end: dt.date
) -> tuple[list[dict], dict[str, set[str]], dict[str, int]]:
    """Raw market objects for events with climate_date in [start, end], both tiers.

    Returns (markets deduped by ticker, tiers each ticker appeared in, counts).
    """
    by_ticker: dict[str, dict] = {}
    tiers: dict[str, set[str]] = {}
    counts = {"historical_listed": 0, "live_listed": 0, "overlap": 0, "unparseable_event_tickers": 0}
    for s in series:
        for tier in ("historical", "live"):
            for m in list_series_markets(client, s, tier):
                try:
                    d = fees.parse_kalshi_ticker(m["event_ticker"]).climate_date
                except ValueError:
                    # e.g. legacy "HIGHCHI-2-24FEB28": no documented shape; counted, never in scope
                    counts["unparseable_event_tickers"] += 1
                    continue
                if not (start <= d <= end):
                    continue
                counts[f"{tier}_listed"] += 1
                tiers.setdefault(m["ticker"], set()).add(tier)
                if m["ticker"] not in by_ticker or tier == "historical":
                    by_ticker[m["ticker"]] = {**m, "_tier": tier}
    counts["overlap"] = sum(1 for t in tiers.values() if len(t) == 2)
    return [by_ticker[t] for t in sorted(by_ticker)], tiers, counts


def _window(m: dict) -> tuple[int, int]:
    a = int(parse_ts(m["open_time"]).timestamp()) - 3600
    b = int(parse_ts(m["close_time"]).timestamp()) + 3600
    return a, b


def _hist_candles(client: CachedClient, m: dict) -> list[dict]:
    a, b = _window(m)
    d = client.get_json(
        f"kalshi/candles/historical/{m['ticker']}_{CANDLE_INTERVAL_MIN}m.json",
        f"{KALSHI_API}/historical/markets/{m['ticker']}/candlesticks",
        {"start_ts": a, "end_ts": b, "period_interval": CANDLE_INTERVAL_MIN},
        allow_status=(404,),
    )
    return (d or {}).get("candlesticks", [])


def _live_batch(client: CachedClient, batch: list[dict]) -> dict[str, list[dict]]:
    """Live-tier candles for up to LIVE_BATCH_TICKERS markets, cached per market."""
    out: dict[str, list[dict]] = {}
    todo = []
    for m in batch:
        p = client.cache_path(f"kalshi/candles/live/{m['ticker']}_{CANDLE_INTERVAL_MIN}m.json")
        if p.exists() and not client.refresh:
            out[m["ticker"]] = json.loads(p.read_bytes()).get("candlesticks", [])
            client._bump("cache_hits")
        else:
            todo.append(m)
    if not todo:
        return out
    a = min(_window(m)[0] for m in todo)
    b = max(_window(m)[1] for m in todo)
    r = client.fetch(
        f"{KALSHI_API}/markets/candlesticks",
        params={"market_tickers": ",".join(m["ticker"] for m in todo), "start_ts": a, "end_ts": b,
                "period_interval": CANDLE_INTERVAL_MIN},
    )
    got = {x["market_ticker"]: x.get("candlesticks", []) for x in r.json().get("markets", [])}
    for m in todo:
        t = m["ticker"]
        if t not in got:
            # fall back to the single-market live endpoint
            ser = fees.parse_kalshi_ticker(m["event_ticker"]).raw_series
            ma, mb = _window(m)
            d = client.get_json(
                f"kalshi/candles/live/{t}_{CANDLE_INTERVAL_MIN}m.json",
                f"{KALSHI_API}/series/{ser}/markets/{t}/candlesticks",
                {"start_ts": ma, "end_ts": mb, "period_interval": CANDLE_INTERVAL_MIN},
                allow_status=(404,),
            )
            out[t] = (d or {}).get("candlesticks", [])
            continue
        lo, hi = _window(m)
        cs = [c for c in got[t] if lo <= c["end_period_ts"] <= hi]
        _atomic_write(client.cache_path(f"kalshi/candles/live/{t}_{CANDLE_INTERVAL_MIN}m.json"),
                      json.dumps({"ticker": t, "candlesticks": cs}).encode())
        out[t] = cs
    return out


def live_batches(markets: list[dict], max_candles: int = LIVE_BATCH_MAX_CANDLES) -> list[list[dict]]:
    """Group live-tier markets by climate date so one request stays under the API cap.

    The batch endpoint rejects requests where tickers x hours in the shared
    window exceed 10,000 candlesticks; same-date events share a ~2-day window.
    """
    by_day: dict[dt.date, list[dict]] = {}
    for m in markets:
        by_day.setdefault(fees.parse_kalshi_ticker(m["event_ticker"]).climate_date, []).append(m)
    out = []
    for day in sorted(by_day):
        batch: list[dict] = []
        for m in sorted(by_day[day], key=lambda x: x["ticker"]):
            trial = batch + [m]
            a = min(_window(x)[0] for x in trial)
            b = max(_window(x)[1] for x in trial)
            if batch and (len(trial) > LIVE_BATCH_TICKERS or len(trial) * ((b - a) // 3600 + 1) > max_candles):
                out.append(batch)
                batch = [m]
            else:
                batch = trial
        if batch:
            out.append(batch)
    return out


CROSSED_CLOSE = "invariant violated: yes_bid_close > yes_ask_close"


def normalize_or_drop(c: dict, ticker: str, interval: int, dropped: dict) -> fees.NormalizedCandle | None:
    """``fees.normalize_candle``, except that a candle whose archived close quotes are crossed (bid > ask) is
    dropped and counted in ``dropped[ticker]`` instead of aborting the whole ingest. This is an exchange archive
    defect (first seen 2026-12-20 in KXHIGHPHIL-26MAY13-B78.5, whose archived ``yes_ask`` is stuck at $0.10 for
    the whole day while bids and trades reach $0.99); no development market has one, so development ingests are
    unchanged. Every other invariant still raises."""
    try:
        return fees.normalize_candle(c, ticker, interval)
    except ValueError as e:
        if str(e) != CROSSED_CLOSE:
            raise
        dropped[ticker] = dropped.get(ticker, 0) + 1
        return None


def collect_candles(
    client: CachedClient, markets: list[dict], tiers: dict[str, set[str]], workers: int = 4
) -> tuple[list[KalshiCandle], dict[str, int]]:
    """Fetch, normalise and tier-merge 60-minute candles for ``markets``."""
    hist = [m for m in markets if "historical" in tiers[m["ticker"]]]
    live = [m for m in markets if "live" in tiers[m["ticker"]]]
    raw: list[fees.NormalizedCandle] = []
    dropped: dict[str, int] = {}
    stats = {"historical_markets": len(hist), "live_markets": len(live),
             "both_tier_markets": sum(1 for m in markets if len(tiers[m["ticker"]]) == 2)}
    with cf.ThreadPoolExecutor(workers) as ex:
        for m, cs in zip(hist, ex.map(lambda m: _hist_candles(client, m), hist)):
            raw += [x for x in (normalize_or_drop(c, m["ticker"], CANDLE_INTERVAL_MIN, dropped) for c in cs) if x]
        batches = live_batches(live)
        for res in ex.map(lambda b: _live_batch(client, b), batches):
            for t, cs in res.items():
                raw += [x for x in (normalize_or_drop(c, t, CANDLE_INTERVAL_MIN, dropped) for c in cs) if x]
    stats["crossed_candles_dropped"] = sum(dropped.values())
    stats["crossed_candle_markets"] = dict(sorted(dropped.items()))
    stats["raw_candles"] = len(raw)
    merged = fees.dedupe_candles(raw)  # raises CandleTierConflict on differing duplicates
    stats["merged_candles"] = len(merged)
    stats["tier_duplicates_collapsed"] = len(raw) - len(merged)
    return [KalshiCandle.from_normalized(c) for c in merged], stats


def settled_scope(markets: list[dict]) -> list[dict]:
    """Keep only events whose every market is settled (finalized/settled)."""
    ev: dict[str, list[dict]] = {}
    for m in markets:
        ev.setdefault(m["event_ticker"], []).append(m)
    keep = {e for e, ms in ev.items() if all(x.get("status") in ("finalized", "settled") for x in ms)}
    return [m for m in markets if m["event_ticker"] in keep]
