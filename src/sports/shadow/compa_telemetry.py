"""Queue-depth and time-of-day markout telemetry for the challenger shadow (pure helpers + a store-backed tracker).

Everything here runs in-process on the L2 snapshots the challenger daemon already polls: no request is made.

* **Depth** (``book_depth``): for a paper quote on one side of one book, ``depth_ahead`` = total resting contracts
  on our side at or strictly better than our price (a YES bid at ``b``: YES bids priced ``>= b``; a NO bid, i.e. a
  YES offer at ``a``: NO bids priced ``>= 1 - a``), ``qty_at_price`` (the part of it at exactly our price),
  ``top_of_book_depth`` (size at our side's best level) and ``spread_cents`` (best YES ask - best YES bid).
  Logged at every paper post, every re-post after the :51-:56 pull, and every paper fill (``log_depth``).
* **Markouts** (``MarkoutTracker``): for every paper fill, the live L2 mid and microprice at fill + 1 / 5 / 30
  minutes and the signed markout ``side * (price_yes(t_fill + h) - post_yes_px) * 100`` in cents per contract
  (> 0 favourable, < 0 adverse selection), tagged with the order's entry-anchor bucket (``06:00`` / ``10:00`` /
  ``14:00`` local, else ``other``) and the local hour of the fill. A horizon is measured on the first two-sided
  snapshot polled at or after it falls due; when the fill is learnt late (a trade print pulled by the round-robin
  sweep, or a restart), the first two-sided ``l2_tops`` row at or after the due time is used instead
  (``source = 'l2_tops'``), so the value is the same snapshot the live path would have seen. A horizon without a
  two-sided book within ``MAX_WAIT`` of its due time is written with NULL prices (``source = 'missed'``).

Each strategy writes its own tables (``l2_*`` for M3 + Component A, ``dummy_*`` for the zero-weather control), so
the two accounts never mix.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from decimal import Decimal
from zoneinfo import ZoneInfo

from sports.contracts.schemas import STATIONS

UTC = dt.timezone.utc
D0 = Decimal(0)
ONE = Decimal(1)
HUNDRED = Decimal(100)
HORIZONS_S = (60, 300, 1800)
TOD_ANCHORS = (6, 10, 14)
LIVE_TOLERANCE = dt.timedelta(seconds=45)  # a snapshot more than ~2 polls after the due time is not "at" it
MAX_WAIT = dt.timedelta(minutes=5)
TRACK_DAYS = 1  # fills older than this are not restored after a restart
_TZ = {s.series_ticker: s.iana_tz for s in STATIONS.values()}

DEPTH_COLS = ("ts TIMESTAMP, run_id VARCHAR, strategy_id VARCHAR, order_id VARCHAR, event VARCHAR, ticker VARCHAR, "
              "event_ticker VARCHAR, climate_date DATE, local_hour INTEGER, side INTEGER, post_yes_px DECIMAL(6,4), "
              "depth_ahead DECIMAL(16,2), qty_at_price DECIMAL(16,2), top_of_book_depth DECIMAL(16,2), "
              "spread_cents DOUBLE, yes_bid DECIMAL(6,4), yes_ask DECIMAL(6,4), book_ts TIMESTAMP, book_age_s DOUBLE")
MARKOUT_COLS = ("strategy_id VARCHAR, order_id VARCHAR, horizon_s INTEGER, ticker VARCHAR, event_ticker VARCHAR, "
                "climate_date DATE, local_hour INTEGER, tod_bucket VARCHAR, fill_local_hour INTEGER, side INTEGER, "
                "contracts INTEGER, post_yes_px DECIMAL(6,4), fill_ts TIMESTAMP, due_ts TIMESTAMP, "
                "measured_ts TIMESTAMP, source VARCHAR, mid_yes DECIMAL(7,5), microprice_yes DOUBLE, "
                "markout_mid_cents DOUBLE, markout_micro_cents DOUBLE, PRIMARY KEY (order_id, horizon_s)")


def naive(ts: dt.datetime) -> dt.datetime:
    return ts.astimezone(UTC).replace(tzinfo=None)


def aware(ts: dt.datetime) -> dt.datetime:
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts


def series_of(event_ticker: str) -> str:
    return event_ticker.split("-", 1)[0]


def local_hour(event_ticker: str, ts: dt.datetime) -> int | None:
    tz = _TZ.get(series_of(event_ticker))
    return aware(ts).astimezone(ZoneInfo(tz)).hour if tz else None


def tod_bucket(anchor_local_hour: int | None) -> str:
    return f"{anchor_local_hour:02d}:00" if anchor_local_hour in TOD_ANCHORS else "other"


# ---------------------------------------------------------------- depth
@dataclass(frozen=True)
class Depth:
    depth_ahead: Decimal
    qty_at_price: Decimal
    top_of_book_depth: Decimal
    spread_cents: float | None


def book_depth(book, side: int, post_yes_px: Decimal) -> Depth:
    """Depth on our side of ``book`` (an ``l2daemon.L2``) for a YES bid (``side`` +1) at ``post_yes_px`` or a NO
    bid / YES offer (``side`` -1) at YES price ``post_yes_px``."""
    if side == 1:
        levels, ours = book.yes, post_yes_px
    else:
        levels, ours = book.no, ONE - post_yes_px
    ahead = sum((q for p, q in levels if p >= ours), D0)
    at = sum((q for p, q in levels if p == ours), D0)
    top = levels[0][1] if levels else D0
    yb, ya = book.yes_bid, book.yes_ask
    spread = float((ya - yb) * HUNDRED) if yb is not None and ya is not None else None
    return Depth(ahead, at, top, spread)


def microprice(yes_bid, yes_bid_qty, yes_ask, yes_ask_qty) -> float | None:
    """Size-weighted mid: the bid weighted by the ask size and the ask by the bid size."""
    if None in (yes_bid, yes_bid_qty, yes_ask, yes_ask_qty):
        return None
    bq, aq = float(yes_bid_qty), float(yes_ask_qty)
    if bq <= 0 or aq <= 0:
        return None
    return (float(yes_bid) * aq + float(yes_ask) * bq) / (bq + aq)


def book_microprice(book) -> float | None:
    return microprice(book.yes_bid, book.yes_bid_qty, book.yes_ask, book.yes_ask_qty)


def log_depth(con, table: str, run_id: str, strategy_id: str, o, event: str, book, book_ts: dt.datetime | None,
              now: dt.datetime) -> Depth | None:
    """One ``<table>`` row for order ``o`` (an ``mk.Order``) against its book; nothing when no book was polled."""
    if book is None:
        return None
    d = book_depth(book, o.side, o.post_yes_px)
    age = (now - book_ts).total_seconds() if book_ts is not None else None
    con.execute(f"INSERT INTO {table} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [naive(now), run_id, strategy_id, o.order_id, event, o.ticker, o.event_ticker, o.climate_date,
                 o.local_hour, o.side, o.post_yes_px, d.depth_ahead, d.qty_at_price, d.top_of_book_depth,
                 d.spread_cents, book.yes_bid, book.yes_ask, naive(book_ts) if book_ts else None, age])
    return d


# ---------------------------------------------------------------- markouts
@dataclass
class PendingFill:
    order_id: str
    ticker: str
    event_ticker: str
    climate_date: dt.date
    local_hour: int
    side: int
    contracts: int
    post_yes_px: Decimal
    fill_ts: dt.datetime
    done: set = field(default_factory=set)


class MarkoutTracker:
    """Post-fill markouts at ``horizons`` for one strategy, written to ``table`` (``MARKOUT_COLS``)."""

    def __init__(self, table: str, strategy_id: str, horizons: tuple[int, ...] = HORIZONS_S):
        self.table, self.strategy_id, self.horizons = table, strategy_id, tuple(horizons)
        self.pending: dict[str, PendingFill] = {}

    def add(self, f: PendingFill) -> None:
        if set(self.horizons) - f.done:
            self.pending[f.order_id] = f

    def restore(self, con, rows, now: dt.datetime) -> None:
        """``rows``: (order_id, ticker, event_ticker, climate_date, local_hour, side, contracts, post_yes_px,
        fill_ts) of filled orders; those filled within ``TRACK_DAYS`` resume with their measured horizons done."""
        cut = now - dt.timedelta(days=TRACK_DAYS)
        for oid, t, ev, cd, h, side, n, px, fts in rows:
            if fts is None or aware(fts) < cut:
                continue
            done = {int(x) for (x,) in con.execute(f"SELECT horizon_s FROM {self.table} WHERE order_id = ?",
                                                    [oid]).fetchall()}
            self.add(PendingFill(oid, t, ev, cd, int(h), int(side), int(n or 1), Decimal(str(px)), aware(fts), done))

    def _write(self, con, f: PendingFill, h: int, due: dt.datetime, measured: dt.datetime | None, source: str,
               mid: Decimal | None, micro: float | None) -> None:
        mo = float(f.side * (mid - f.post_yes_px) * HUNDRED) if mid is not None else None
        mm = f.side * (micro - float(f.post_yes_px)) * 100.0 if micro is not None else None
        con.execute(f"INSERT OR IGNORE INTO {self.table} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [self.strategy_id, f.order_id, h, f.ticker, f.event_ticker, f.climate_date, f.local_hour,
                     tod_bucket(f.local_hour), local_hour(f.event_ticker, f.fill_ts), f.side, f.contracts,
                     f.post_yes_px, naive(f.fill_ts), naive(due), naive(measured) if measured else None, source, mid,
                     micro, mo, mm])
        f.done.add(h)

    def _from_tops(self, con, f: PendingFill, h: int, due: dt.datetime) -> bool:
        r = con.execute("""SELECT ts, yes_bid, yes_bid_qty, yes_ask, yes_ask_qty FROM l2_tops
                           WHERE ticker = ? AND ts >= ? AND ts <= ? AND yes_bid IS NOT NULL AND yes_ask IS NOT NULL
                           ORDER BY ts LIMIT 1""", [f.ticker, naive(due), naive(due + MAX_WAIT)]).fetchone()
        if r is None:
            return False
        ts, b, bq, a, aq = r
        self._write(con, f, h, due, aware(ts), "l2_tops", (Decimal(str(b)) + Decimal(str(a))) / 2,
                    microprice(b, bq, a, aq))
        return True

    def _settle(self, con, f: PendingFill, now: dt.datetime, book=None, book_ts: dt.datetime | None = None) -> None:
        for h in self.horizons:
            if h in f.done:
                continue
            due = f.fill_ts + dt.timedelta(seconds=h)
            at = book_ts or now
            if at < due:
                continue
            if book is not None and at - due <= LIVE_TOLERANCE:
                if book.mid is not None:
                    self._write(con, f, h, due, at, "live", book.mid, book_microprice(book))
                continue  # one-sided right now: a later snapshot (or l2_tops) settles it
            if self._from_tops(con, f, h, due):
                continue
            if now > due + MAX_WAIT:
                self._write(con, f, h, due, None, "missed", None, None)
        if set(self.horizons) <= f.done:
            self.pending.pop(f.order_id, None)

    def on_book(self, con, ticker: str, book, ts: dt.datetime) -> None:
        """Called with every freshly polled snapshot of ``ticker``."""
        for f in [f for f in self.pending.values() if f.ticker == ticker]:
            self._settle(con, f, ts, book, ts)

    def sweep(self, con, now: dt.datetime) -> None:
        """Once per cycle: horizons whose live snapshot was missed (late fill, closed market, restart)."""
        for f in list(self.pending.values()):
            last_due = f.fill_ts + dt.timedelta(seconds=max(self.horizons))
            if now - last_due > dt.timedelta(days=TRACK_DAYS):
                self.pending.pop(f.order_id, None)
                continue
            self._settle(con, f, now)
