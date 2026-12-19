"""Kalshi fee model, spread-crossing P&L, candle normalisation, ticker parsing.

Every rule here is taken from research/spikes/probe-1-kalshi (verdict.md and
evidence/). Money is handled as ``decimal.Decimal`` throughout; no floats.

Fees (evidence/kalshi-fee-schedule.txt, evidence/fee_evidence.json)
    taker fee  = round_up(M * 0.07   * C * P * (1 - P)), M = 1 on every
                 high-temperature series (fee_type "quadratic", multiplier 1)
    maker fee  = round_up(M * 0.0175 * C * P * (1 - P)), maker M default 0
    settlement fee: none.
    "round up = rounds up such that the fee + positionCost is rounded to a
    centicent" (formula text). The same schedule's "General Trading Fees
    Table" instead lists values equal to the fee rounded up to a whole cent
    (e.g. 1 contract at $0.50 -> $0.02, not $0.0175). The two disagree.

    Decided (SPEC.md section 4.5): the default unit is the whole cent
    (``CENT``). It reproduces all 21 rows of the schedule's example table and
    never charges less than the centicent reading, so P&L computed with it is
    the conservative one. ``unit=CENTICENT`` (formula text) stays available as
    an explicit parameter for sensitivity runs. Which unit Kalshi applied to
    historical fills is unverified (user fills need auth).
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from typing import Any, Iterable, Literal, Mapping

__all__ = [
    "CENT",
    "CENTICENT",
    "DEFAULT_FEE_UNIT",
    "MAKER_FEE_RATE",
    "MAKER_MULTIPLIER_DEFAULT",
    "SETTLEMENT_FEE",
    "TAKER_FEE_RATE",
    "TAKER_MULTIPLIER_WEATHER",
    "CandleTierConflict",
    "NormalizedCandle",
    "ParsedTicker",
    "TradePnl",
    "dedupe_candles",
    "maker_fee",
    "normalize_candle",
    "parse_kalshi_ticker",
    "route_market_tier",
    "taker_fee",
    "taker_round_trip_to_settlement",
]

TAKER_FEE_RATE = Decimal("0.07")
MAKER_FEE_RATE = Decimal("0.0175")
TAKER_MULTIPLIER_WEATHER = Decimal(1)  # every HIGH series: fee_multiplier 1
MAKER_MULTIPLIER_DEFAULT = Decimal(0)  # schedule: maker M "default is 0"
SETTLEMENT_FEE = Decimal(0)  # schedule: "There is no settlement fee."
CENTICENT = Decimal("0.0001")
CENT = Decimal("0.01")
DEFAULT_FEE_UNIT = CENT  # conservative; reproduces the schedule's example table

_ONE = Decimal(1)
_ZERO = Decimal(0)


def _dec(x: Any, name: str) -> Decimal:
    if isinstance(x, float):
        raise TypeError(f"{name}: pass Decimal, int or str, not float (exact money arithmetic)")
    d = Decimal(x)
    if not d.is_finite():
        raise ValueError(f"{name} must be finite")
    return d


def _ceil_to(x: Decimal, unit: Decimal) -> Decimal:
    return (x / unit).to_integral_value(rounding=ROUND_CEILING) * unit


def _quadratic_fee(rate: Decimal, price, contracts, multiplier, unit: Decimal) -> Decimal:
    p = _dec(price, "price")
    c = _dec(contracts, "contracts")
    m = _dec(multiplier, "multiplier")
    if not _ZERO <= p <= _ONE:
        raise ValueError("price must be in [0, 1] dollars")
    if c < 0:
        raise ValueError("contracts must be >= 0")
    if m < 0:
        raise ValueError("multiplier must be >= 0")
    if unit not in (CENTICENT, CENT):
        raise ValueError("unit must be CENTICENT or CENT")
    raw = m * rate * c * p * (_ONE - p)
    if raw == 0:
        return _ZERO
    position_cost = c * p
    # "rounds up such that the fee + positionCost is rounded to a <unit>"
    return _ceil_to(raw + position_cost, unit) - position_cost


def taker_fee(price, contracts, multiplier=TAKER_MULTIPLIER_WEATHER, *, unit: Decimal = DEFAULT_FEE_UNIT) -> Decimal:
    """Taker fee in dollars for ``contracts`` filled at ``price`` dollars."""
    return _quadratic_fee(TAKER_FEE_RATE, price, contracts, multiplier, unit)


def maker_fee(price, contracts, multiplier=MAKER_MULTIPLIER_DEFAULT, *, unit: Decimal = DEFAULT_FEE_UNIT) -> Decimal:
    """Maker fee; zero on weather series (maker multiplier default 0)."""
    return _quadratic_fee(MAKER_FEE_RATE, price, contracts, multiplier, unit)


# --------------------------------------------------------------------------
# Spread-crossing P&L (Bar 2)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TradePnl:
    side: Literal["yes", "no"]
    contracts: Decimal
    fill_price: Decimal  # dollars per contract paid for the bought side
    cost: Decimal  # contracts * fill_price
    fee: Decimal
    payout: Decimal  # $1 per winning contract, $0 otherwise
    net: Decimal  # payout - cost - fee - settlement fee


def taker_round_trip_to_settlement(
    side: Literal["yes", "no"],
    yes_bid,
    yes_ask,
    contracts,
    outcome_yes: bool,
    *,
    unit: Decimal = DEFAULT_FEE_UNIT,
) -> TradePnl | None:
    """Buy ``side`` by crossing the spread, hold to settlement.

    Buying YES lifts the YES ask. Buying NO lifts the NO ask, which equals
    1 - yes_bid (probe 1: the live book holds bids only and best yes ask =
    1 - best no bid). A side whose ask is >= $1 (YES ask 1.0000 or YES bid
    0.0000, the values candles carry when that side of the book is empty) is
    untradeable and returns None. Settlement fee is zero.
    """
    bid = _dec(yes_bid, "yes_bid")
    ask = _dec(yes_ask, "yes_ask")
    c = _dec(contracts, "contracts")
    if not (_ZERO <= bid <= _ONE and _ZERO <= ask <= _ONE):
        raise ValueError("quotes must be in [0, 1]")
    if bid > ask:
        raise ValueError("crossed quote: yes_bid > yes_ask")
    if c <= 0:
        raise ValueError("contracts must be > 0")
    if side == "yes":
        fill = ask
        wins = outcome_yes
    elif side == "no":
        fill = _ONE - bid
        wins = not outcome_yes
    else:
        raise ValueError("side must be 'yes' or 'no'")
    if fill >= _ONE or fill <= _ZERO:
        return None
    cost = c * fill
    fee = taker_fee(fill, c, unit=unit)
    payout = c if wins else _ZERO
    return TradePnl(side, c, fill, cost, fee, payout, payout - cost - fee - SETTLEMENT_FEE)


# --------------------------------------------------------------------------
# Candle normalisation (historical vs live tier field names)
# --------------------------------------------------------------------------
class CandleTierConflict(ValueError):
    """Two tiers returned different values for the same candle key."""


@dataclass(frozen=True)
class NormalizedCandle:
    market_ticker: str
    period_interval_min: int
    end_period_ts: dt.datetime  # UTC
    source_tier: Literal["historical", "live"]
    yes_bid_open: Decimal | None
    yes_bid_high: Decimal | None
    yes_bid_low: Decimal | None
    yes_bid_close: Decimal | None
    yes_ask_open: Decimal | None
    yes_ask_high: Decimal | None
    yes_ask_low: Decimal | None
    yes_ask_close: Decimal | None
    price_open: Decimal | None
    price_high: Decimal | None
    price_low: Decimal | None
    price_close: Decimal | None
    price_mean: Decimal | None
    price_previous: Decimal | None
    volume: Decimal | None
    open_interest: Decimal | None

    def values_key(self) -> tuple:
        """Everything except the tier label (used to compare tiers)."""
        return tuple(getattr(self, f) for f in self.__dataclass_fields__ if f != "source_tier")


_OHLC = ("open", "high", "low", "close")
_PRICE = ("open", "high", "low", "close", "mean", "previous")
PERIOD_INTERVALS_MIN = (1, 60, 1440)


def _opt_dec(v: Any) -> Decimal | None:
    if v is None:
        return None
    if isinstance(v, float):
        raise TypeError("candle values must arrive as strings (fixed-point dollars), not floats")
    return Decimal(v)


def normalize_candle(raw: Mapping[str, Any], market_ticker: str, period_interval_min: int) -> NormalizedCandle:
    """Normalise one candlestick from either tier.

    Historical tier: open_interest, volume, and OHLC keys ``close`` etc.
    Live tier: open_interest_fp, volume_fp, and ``close_dollars`` etc.
    Both carry dollar strings (e.g. "0.3800"). Mixed or unknown shapes raise.
    """
    if period_interval_min not in PERIOD_INTERVALS_MIN:
        raise ValueError(f"period_interval_min must be one of {PERIOD_INTERVALS_MIN}")
    hist = "volume" in raw or "open_interest" in raw
    live = "volume_fp" in raw or "open_interest_fp" in raw
    if hist == live:
        raise ValueError("cannot tell candle tier (need exactly one of volume/open_interest vs *_fp)")
    tier: Literal["historical", "live"] = "historical" if hist else "live"
    sfx = "" if hist else "_dollars"

    def group(name: str, keys: tuple[str, ...]) -> dict[str, Decimal | None]:
        g = raw.get(name) or {}
        bad = [k for k in g if (k.endswith("_dollars")) != (sfx == "_dollars")]
        if bad:
            raise ValueError(f"{name} has keys from the other tier: {bad}")
        return {k: _opt_dec(g.get(k + sfx)) for k in keys}

    bid = group("yes_bid", _OHLC)
    ask = group("yes_ask", _OHLC)
    price = group("price", _PRICE)
    ts = raw["end_period_ts"]
    if not isinstance(ts, int):
        raise TypeError("end_period_ts must be integer epoch seconds")
    candle = NormalizedCandle(
        market_ticker=market_ticker,
        period_interval_min=period_interval_min,
        end_period_ts=dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc),
        source_tier=tier,
        **{f"yes_bid_{k}": v for k, v in bid.items()},
        **{f"yes_ask_{k}": v for k, v in ask.items()},
        **{f"price_{k}": v for k, v in price.items()},
        volume=_opt_dec(raw.get("volume" if hist else "volume_fp")),
        open_interest=_opt_dec(raw.get("open_interest" if hist else "open_interest_fp")),
    )
    if (
        candle.yes_bid_close is not None
        and candle.yes_ask_close is not None
        and candle.yes_bid_close > candle.yes_ask_close
    ):
        raise ValueError("invariant violated: yes_bid_close > yes_ask_close")
    return candle


def dedupe_candles(candles: Iterable[NormalizedCandle]) -> list[NormalizedCandle]:
    """Merge candles from both tiers, deduplicating on (ticker, interval, end ts).

    Probe 1 found the tiers overlap around the historical cutoff and said to
    query both and dedupe. It did not observe a conflicting overlap, so a
    conflict is not silently resolved: identical values collapse to one row
    (historical tier kept), differing values raise ``CandleTierConflict``.
    """
    out: dict[tuple, NormalizedCandle] = {}
    for c in candles:
        key = (c.market_ticker, c.period_interval_min, c.end_period_ts)
        prev = out.get(key)
        if prev is None:
            out[key] = c
            continue
        if prev.values_key() != c.values_key():
            raise CandleTierConflict(f"conflicting candles for {key}: {prev.source_tier} vs {c.source_tier}")
        if c.source_tier == "historical":
            out[key] = c
    return [out[k] for k in sorted(out, key=lambda k: (k[0], k[1], k[2]))]


def route_market_tier(settlement_ts: dt.datetime | None, market_settled_cutoff: dt.datetime) -> str:
    """Primary tier for a market given /historical/cutoff ``market_settled_ts``.

    Settled strictly before the cutoff -> "historical"; otherwise "live". This
    picks where to look first; callers still query both tiers around the
    cutoff and dedupe by ticker (probe 1: KXHIGHLAX-26OCT22 settled after the
    cutoff and was still on the live endpoint).
    """
    if settlement_ts is not None and settlement_ts < market_settled_cutoff:
        return "historical"
    return "live"


# --------------------------------------------------------------------------
# Ticker parsing: climate date comes from the event ticker, not close_time
# --------------------------------------------------------------------------
_MONTHS = {m: i for i, m in enumerate(
    ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"), 1)}
# Series prefix, one or two dashes (legacy MIA/AUS market tickers use
# "HIGHMIA--23MAY11-T89"), YYMONDD, optional market strike suffix.
_TICKER_RE = re.compile(
    r"^(?P<series>[A-Z][A-Z0-9]*)-{1,2}(?P<yy>\d{2})(?P<mon>[A-Z]{3})(?P<dd>\d{2})"
    r"(?:-(?P<strike>[A-Z][0-9]+(?:\.[0-9]+)?))?$"
)


@dataclass(frozen=True)
class ParsedTicker:
    raw: str
    series_ticker: str  # canonical modern series (legacy HIGHNY -> KXHIGHNY)
    raw_series: str  # prefix exactly as it appears in the ticker
    is_legacy: bool  # True for pre-KX tickers (HIGHNY-..., HIGHMIA--...)
    climate_date: dt.date
    event_ticker: str  # canonical "<raw_series>-<YYMONDD>" as Kalshi lists the event
    strike_code: str | None  # e.g. "B67.5", "T86"; None for an event ticker


def parse_kalshi_ticker(ticker: str) -> ParsedTicker:
    """Parse an event or market ticker of a daily-high series.

    Modern:  KXHIGHNY-26OCT22, KXHIGHNY-26OCT22-B67.5, KXHIGHTDC-26JUL04-T100
    Legacy:  HIGHNY-21AUG06-T86, HIGHCHI-24APR20-B50.5, HIGHMIA--23MAY11-T89
             (event ticker HIGHMIA-23MAY11)
    The climate date is the YYMONDD token: the NWS climate day (LST) the
    market settles on. Never derive it from close_time, which changed regime
    during 2026 (probe 1).
    """
    m = _TICKER_RE.match(ticker)
    if not m:
        raise ValueError(f"not a dated Kalshi ticker: {ticker!r}")
    mon = _MONTHS.get(m.group("mon"))
    if mon is None:
        raise ValueError(f"bad month {m.group('mon')!r} in {ticker!r}")
    day = dt.date(2000 + int(m.group("yy")), mon, int(m.group("dd")))  # raises on bad day
    raw_series = m.group("series")
    legacy = not raw_series.startswith("KX")
    series = ("KX" + raw_series) if legacy else raw_series
    token = f"{m.group('yy')}{m.group('mon')}{m.group('dd')}"
    return ParsedTicker(
        raw=ticker,
        series_ticker=series,
        raw_series=raw_series,
        is_legacy=legacy,
        climate_date=day,
        event_ticker=f"{raw_series}-{token}",
        strike_code=m.group("strike"),
    )
