"""Milestone-4 live L2 maker shadow daemon (paper only, hard read-only against Kalshi).

    python -m sports.shadow.l2daemon [--config configs/m4_maker_shadow_frozen.json] [--once] [--max-cycles N]

Pre-registered in ``configs/m4_maker_shadow_frozen.json`` (validated by ``m4_config.load_frozen``). Every
cycle (``cycle_seconds``):

1. Refresh the open markets of the development series (never KXHIGHPHIL / KXHIGHLAX) whose climate date
   is on or after the forward start (2026-12-19).
2. Poll the full L2 book of every watched market (public REST). Every poll writes a top-of-book row
   (``l2_tops``); every *changed* book writes all its levels (``l2_book_levels``).
3. Pull new public trade prints (``l2_trades``): every cycle for markets with a live paper order, round-robin
   (about every ``trade_sweep_seconds``) for the rest.
4. Entry anchors (06/10/14 local on the event's climate date; 17:00 excluded): ask the frozen hybrid
   stack (``stack_live``) for the event in a worker thread, then apply ``maker_l2.decide`` to the current
   book. Every market gets a decision row (Bar 1 inputs: model p and the book top with sizes); a qualifying
   one gets one paper order (``l2_orders``) with its queue position (displayed size ahead at our price).
5. Orders rest ``rest_minutes``; pulled :51-:56 and re-posted after (``l2_order_events``); fill only on a
   strict trade-through print or book cross outside the cancel window.
6. After a fill: 1 / 5 / 15 minute markouts against the live mid (``l2_markouts``).
7. Settlements (``l2_markets.result``) and the daily reconciliation (``l2_daily``): fills, fill rate,
   realised net per fill, markouts, and the 1-minute-candle strict-fill simulator replayed on the same
   orders (realism gates).
8. A heartbeat row (``l2_heartbeat``), ``heartbeat.json`` and one log line per cycle.

Storage: ``data/shadow_l2/shadow_l2.duckdb`` only (``m4_config.assert_shadow_path``); a ``flock`` on
``data/shadow_l2/daemon.lock`` keeps a single instance. No order-entry code exists in this package and
the HTTP session refuses every non-GET request, every account / order path and every signed request.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import duckdb
import numpy as np

from sports.contracts.schemas import STATIONS

from . import maker_l2 as mk
from .client import KALSHI_API, PAPER_ONLY, ReadOnlySession
from .m4_config import CONFIG_PATH, FORBIDDEN_STORE_NAMES, REPO, M4Config, assert_shadow_path, load_frozen
from .stack_live import FrozenStackPredictor, Prediction

log = logging.getLogger("sports.shadow.l2")
UTC = dt.timezone.utc
D0 = Decimal(0)
ONE = Decimal(1)
MAX_ENTRY_DELAY = dt.timedelta(minutes=15)
EXPIRY_GRACE = dt.timedelta(seconds=90)
MARKOUT_MAX_WAIT = dt.timedelta(minutes=5)
_ST = {s.series_ticker: s for s in STATIONS.values()}

DDL = {
    "l2_runs": "run_id VARCHAR, started_ts TIMESTAMP, pid INTEGER, git_sha VARCHAR, config_sha256 VARCHAR, "
               "m3_config_sha256 VARCHAR, model_status VARCHAR, paper_only BOOLEAN, series VARCHAR",
    "l2_markets": "ticker VARCHAR PRIMARY KEY, event_ticker VARCHAR, series VARCHAR, climate_date DATE, "
                  "strike_type VARCHAR, floor_strike DOUBLE, cap_strike DOUBLE, close_ts TIMESTAMP, "
                  "first_seen_ts TIMESTAMP, last_seen_ts TIMESTAMP, status VARCHAR, result VARCHAR, settled_seen_ts TIMESTAMP",
    "l2_tops": "ts TIMESTAMP, ticker VARCHAR, yes_bid DECIMAL(6,4), yes_bid_qty DECIMAL(16,2), yes_ask DECIMAL(6,4), "
               "yes_ask_qty DECIMAL(16,2), n_yes_levels INTEGER, n_no_levels INTEGER, changed BOOLEAN, book_hash VARCHAR",
    "l2_book_levels": "ts TIMESTAMP, ticker VARCHAR, book_side VARCHAR, level INTEGER, price DECIMAL(6,4), qty DECIMAL(16,2)",
    "l2_trades": "trade_id VARCHAR PRIMARY KEY, ticker VARCHAR, created_ts TIMESTAMP, yes_price DECIMAL(6,4), "
                 "no_price DECIMAL(6,4), count DECIMAL(16,2), taker_side VARCHAR, first_seen_ts TIMESTAMP",
    "l2_decisions": "decision_id VARCHAR PRIMARY KEY, run_id VARCHAR, ts TIMESTAMP, series VARCHAR, event_ticker VARCHAR, "
                    "ticker VARCHAR, climate_date DATE, local_hour INTEGER, anchor_ts TIMESTAMP, model VARCHAR, "
                    "model_status VARCHAR, latency_s DOUBLE, p DOUBLE, yes_bid DECIMAL(6,4), yes_bid_qty DECIMAL(16,2), "
                    "yes_ask DECIMAL(6,4), yes_ask_qty DECIMAL(16,2), mid DECIMAL(7,5), action VARCHAR, reason VARCHAR, "
                    "kelly_diag_contracts INTEGER",
    "l2_orders": "order_id VARCHAR PRIMARY KEY, decision_id VARCHAR, ticker VARCHAR, event_ticker VARCHAR, climate_date DATE, "
                 "local_hour INTEGER, side INTEGER, post_yes_px DECIMAL(6,4), cost DECIMAL(6,4), p DOUBLE, mid0 DECIMAL(7,5), "
                 "posted_ts TIMESTAMP, expires_ts TIMESTAMP, queue_ahead_qty DECIMAL(16,2), status VARCHAR, "
                 "fill_ts TIMESTAMP, fill_trigger VARCHAR, fill_ref VARCHAR, fill_seen_ts TIMESTAMP",
    "l2_order_events": "ts TIMESTAMP, order_id VARCHAR, event VARCHAR, detail VARCHAR",
    "l2_markouts": "order_id VARCHAR, horizon_s INTEGER, due_ts TIMESTAMP, measured_ts TIMESTAMP, mid_yes DECIMAL(7,5), "
                   "markout DECIMAL(8,5), mid_move DECIMAL(8,5), PRIMARY KEY (order_id, horizon_s)",
    "l2_daily": "climate_date DATE PRIMARY KEY, computed_ts TIMESTAMP, orders INTEGER, fills INTEGER, fill_rate DOUBLE, "
                "net_pnl DOUBLE, net_per_fill DOUBLE, markout_60 DOUBLE, markout_300 DOUBLE, markout_900 DOUBLE, "
                "sim_fills INTEGER, sim_fill_rate DOUBLE, sim_net_per_fill DOUBLE, fill_rate_gate BOOLEAN, "
                "edge_gate BOOLEAN, detail VARCHAR",
    "l2_heartbeat": "ts TIMESTAMP, run_id VARCHAR, cycle INTEGER, markets INTEGER, books_polled INTEGER, books_changed INTEGER, "
                    "levels_written INTEGER, trades_new INTEGER, decisions INTEGER, orders_resting INTEGER, "
                    "orders_pulled INTEGER, fills_total INTEGER, requests INTEGER, rate_limited INTEGER, errors INTEGER, "
                    "seconds DOUBLE, model_status VARCHAR, status VARCHAR",
    "l2_errors": "ts TIMESTAMP, run_id VARCHAR, where_ VARCHAR, message VARCHAR",
    "l2_predictions": "ts TIMESTAMP, run_id VARCHAR, series VARCHAR, event_ticker VARCHAR, local_hour INTEGER, "
                      "anchor_ts TIMESTAMP, model VARCHAR, status VARCHAR, latency_s DOUBLE, probs VARCHAR, meta VARCHAR",
}


def create_tables(con: duckdb.DuckDBPyConnection) -> None:
    for t, cols in DDL.items():
        con.execute(f"CREATE TABLE IF NOT EXISTS {t} ({cols})")


def naive(ts: dt.datetime) -> dt.datetime:
    return ts.astimezone(UTC).replace(tzinfo=None)


def aware(ts: dt.datetime) -> dt.datetime:
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts


def event_date(event_ticker: str) -> dt.date:
    """``KXHIGHNY-26DEC20`` -> 2026-12-20."""
    return dt.datetime.strptime(event_ticker.rsplit("-", 1)[1], "%y%b%d").date()


def parse_ts(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(UTC)


# --------------------------------------------------------------------------
# rate-limited read-only Kalshi reader
# --------------------------------------------------------------------------
class RateLimitExhausted(RuntimeError):
    pass


class Limiter:
    def __init__(self, rps: float, clock=time.monotonic, sleep=time.sleep):
        self.gap = 1.0 / rps
        self.clock, self.sleep = clock, sleep
        self.next = 0.0
        self.lock = threading.Lock()

    def acquire(self) -> None:
        with self.lock:
            now = self.clock()
            wait = self.next - now
            self.next = max(now, self.next) + self.gap
        if wait > 0:
            self.sleep(wait)


class KalshiReader:
    """GET-only public market data, paced by ``Limiter``; 429 / 5xx retried with backoff, never fatal."""

    def __init__(self, session: ReadOnlySession, rps: float, timeout: float, sleep=time.sleep, retries: int = 4):
        assert isinstance(session, ReadOnlySession), "the shadow reader only accepts a ReadOnlySession"
        self.s, self.timeout, self.sleep, self.retries = session, timeout, sleep, retries
        self.limiter = Limiter(rps, sleep=sleep)
        self.requests = 0
        self.rate_limited = 0

    def get(self, path: str, params=None) -> dict:
        for attempt in range(self.retries + 1):
            self.limiter.acquire()
            self.requests += 1
            r = self.s.get(f"{KALSHI_API}{path}", params=params, timeout=self.timeout)
            if r.status_code == 429 or r.status_code >= 500:
                if r.status_code == 429:
                    self.rate_limited += 1
                ra = r.headers.get("Retry-After", "")
                wait = float(ra) if ra.replace(".", "", 1).isdigit() else min(2.0 ** attempt, 30.0)
                if attempt < self.retries:
                    self.sleep(wait)
                    continue
                raise RateLimitExhausted(f"{r.status_code} after {self.retries} retries: {path}")
            r.raise_for_status()
            return r.json()
        raise RuntimeError("unreachable")

    def open_markets(self, series: str) -> list[dict]:
        out, cursor = [], None
        for _ in range(20):
            params = {"series_ticker": series, "status": "open", "limit": 200}
            if cursor:
                params["cursor"] = cursor
            d = self.get("/markets", params)
            out += d.get("markets", [])
            cursor = d.get("cursor")
            if not cursor:
                break
        return out

    def orderbook(self, ticker: str) -> dict:
        d = self.get(f"/markets/{ticker}/orderbook")
        return d.get("orderbook_fp") or d.get("orderbook") or {}

    def trades(self, ticker: str, min_ts: int | None) -> list[dict]:
        out, cursor = [], None
        for _ in range(10):
            params = {"ticker": ticker, "limit": 1000}
            if min_ts:
                params["min_ts"] = int(min_ts)
            if cursor:
                params["cursor"] = cursor
            d = self.get("/markets/trades", params)
            out += d.get("trades", [])
            cursor = d.get("cursor")
            if not cursor or not d.get("trades"):
                break
        return out

    def market(self, ticker: str) -> dict:
        return self.get(f"/markets/{ticker}").get("market", {})

    def candles_1m(self, series: str, ticker: str, start_ts: int, end_ts: int) -> list[dict]:
        d = self.get(f"/series/{series}/markets/{ticker}/candlesticks",
                     {"start_ts": int(start_ts), "end_ts": int(end_ts), "period_interval": 1})
        return d.get("candlesticks", [])


# --------------------------------------------------------------------------
# L2 book parsing
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class L2:
    yes: tuple[tuple[Decimal, Decimal], ...]  # YES bids (price, qty), best first
    no: tuple[tuple[Decimal, Decimal], ...]  # NO bids, best first

    @classmethod
    def parse(cls, ob: dict) -> "L2":
        def side(dollars_key: str, cents_key: str):
            raw = ob.get(dollars_key)
            lv = []
            if raw:
                lv = [(Decimal(str(p)), Decimal(str(q))) for p, q in raw]
            else:
                lv = [(Decimal(int(p)) / 100, Decimal(str(q))) for p, q in (ob.get(cents_key) or [])]
            lv = [(p, q) for p, q in lv if q > 0 and D0 < p < ONE]
            return tuple(sorted(lv, key=lambda x: x[0], reverse=True))

        return cls(side("yes_dollars", "yes"), side("no_dollars", "no"))

    @property
    def yes_bid(self) -> Decimal | None:
        return self.yes[0][0] if self.yes else None

    @property
    def yes_bid_qty(self) -> Decimal | None:
        return self.yes[0][1] if self.yes else None

    @property
    def yes_ask(self) -> Decimal | None:
        return ONE - self.no[0][0] if self.no else None

    @property
    def yes_ask_qty(self) -> Decimal | None:
        return self.no[0][1] if self.no else None

    @property
    def mid(self) -> Decimal | None:
        if self.yes_bid is None or self.yes_ask is None:
            return None
        return (self.yes_bid + self.yes_ask) / 2

    def digest(self) -> str:
        return hashlib.sha1(repr((self.yes, self.no)).encode()).hexdigest()[:16]

    def qty_at(self, side: int, post_yes_px: Decimal) -> Decimal:
        """Displayed size already resting at our price on our side (queue ahead of a new order)."""
        if side == mk.YES:
            return sum((q for p, q in self.yes if p == post_yes_px), D0)
        return sum((q for p, q in self.no if p == ONE - post_yes_px), D0)


# --------------------------------------------------------------------------
# the daemon
# --------------------------------------------------------------------------
@dataclass
class L2ShadowDaemon:
    cfg: M4Config
    config_sha256: str
    session: ReadOnlySession | None = None
    clock: object = None
    sleep: object = time.sleep
    predictor: object = None
    db_path: str | None = None  # tests only: a temporary store; production always uses cfg.storage.db
    write_heartbeat_file: bool = True

    def __post_init__(self):
        assert PAPER_ONLY, "the shadow daemon is paper-only"
        if self.db_path is None:
            self.db_path = str(REPO / assert_shadow_path(self.cfg.storage.db))
        else:
            check_test_db_path(self.db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.session = self.session or ReadOnlySession()
        pol = self.cfg.polling
        self.kalshi = KalshiReader(self.session, pol.max_requests_per_second, pol.request_timeout_seconds,
                                   sleep=self.sleep)
        self.predictor = self.predictor or FrozenStackPredictor(
            REPO / self.cfg.storage.model_dir, self.cfg.model.model_config_sha256, self.cfg.model.dev_end)
        self.con = None
        self.run_id = uuid.uuid4().hex[:12]
        self.series = tuple(self.cfg.universe.series)
        self.markets: dict[str, dict] = {}
        self.l2: dict[str, L2] = {}
        self.last_hash: dict[str, str] = {}  # book digest at the last depth-level write
        self.last_top: dict[str, str] = {}  # book digest at the last poll
        self.last_levels_ts: dict[str, dt.datetime] = {}
        self.mode = "full"
        self.last_trade_ts: dict[str, int] = {}
        self.orders: dict[str, mk.Order] = {}
        self.decided: set[tuple[str, int]] = set()
        self.jobs: dict[tuple[str, int], tuple[cf.Future, dt.datetime, dt.datetime]] = {}
        self.pool = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="stack")
        if hasattr(self.predictor, "warm"):  # base-model fit on the same (single) thread as every prediction
            self.pool.submit(self.predictor.warm)
        self.n_cycles = 0
        self.errors = 0
        self.t_markets = self.t_settle = None
        self.sweep_pos = 0
        with self.db():
            create_tables(self.con)
            self._restore()
            self.con.execute("INSERT INTO l2_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                             [self.run_id, naive(self.now()), os.getpid(), _git_sha(), self.config_sha256,
                              self.cfg.model.frozen_config_sha256, self.predictor.status(), PAPER_ONLY,
                              ",".join(self.series)])

    @contextlib.contextmanager
    def db(self, attempts: int = 10):
        """The store is opened per cycle and closed in between, so it can be inspected read-only between
        cycles. A reader holding the file lock delays the cycle (retried), it never crashes the daemon."""
        for i in range(attempts):
            try:
                self.con = duckdb.connect(str(self.db_path))
                break
            except duckdb.IOException as e:
                if i == attempts - 1:
                    raise
                log.warning("store busy (%s); retrying", e)
                self.sleep(1.0)
        try:
            yield self.con
        finally:
            self.con.close()
            self.con = None

    def now(self) -> dt.datetime:
        return self.clock() if self.clock else dt.datetime.now(UTC)

    def _err(self, where: str, e: Exception | str) -> None:
        self.errors += 1
        msg = f"{type(e).__name__}: {e}" if isinstance(e, Exception) else str(e)
        log.warning("error in %s: %s", where, msg)
        if self.con is not None:
            self.con.execute("INSERT INTO l2_errors VALUES (?, ?, ?, ?)", [naive(self.now()), self.run_id, where, msg[:2000]])

    # ---------------------------------------------------------------- restore after restart
    def _restore(self) -> None:
        for (ev, h) in self.con.execute("SELECT DISTINCT event_ticker, local_hour FROM l2_decisions").fetchall():
            self.decided.add((ev, int(h)))
        for t, mx in self.con.execute("SELECT ticker, max(created_ts) FROM l2_trades GROUP BY 1").fetchall():
            self.last_trade_ts[t] = int(aware(mx).timestamp())
        rows = self.con.execute("""SELECT order_id, ticker, event_ticker, climate_date, local_hour, side, post_yes_px, cost, p,
                                          mid0, posted_ts, expires_ts, status, fill_ts, fill_trigger, fill_ref
                                   FROM l2_orders WHERE status IN ('resting', 'pulled') OR
                                        (status = 'filled' AND fill_ts > ?)""",
                                [naive(self.now() - dt.timedelta(days=1))]).fetchall()
        for r in rows:
            o = mk.Order(r[0], r[1], r[2], r[3], int(r[4]), int(r[5]), Decimal(str(r[6])), Decimal(str(r[7])), float(r[8]),
                         Decimal(str(r[9])), aware(r[10]), aware(r[11]), r[12], aware(r[13]) if r[13] else None, r[14], r[15])
            o.markouts_done = {int(h) for (h,) in self.con.execute(
                "SELECT horizon_s FROM l2_markouts WHERE order_id = ?", [o.order_id]).fetchall()}
            self.orders[o.order_id] = o

    # ---------------------------------------------------------------- markets
    def refresh_markets(self, now: dt.datetime) -> None:
        start = self.cfg.universe.forward_start
        for ser in self.series:
            assert ser not in self.cfg.universe.excluded_series
            try:
                ms = self.kalshi.open_markets(ser)
            except Exception as e:  # noqa: BLE001
                self._err(f"markets {ser}", e)
                continue
            for m in ms:
                try:
                    cd = event_date(m["event_ticker"])
                except (KeyError, ValueError):
                    continue
                if cd < start or not m.get("event_ticker", "").startswith(ser + "-"):
                    continue
                t = m["ticker"]
                close = parse_ts(m["close_time"]) if m.get("close_time") else None
                rec = {"ticker": t, "event_ticker": m["event_ticker"], "series": ser, "climate_date": cd,
                       "strike_type": m.get("strike_type"), "floor_strike": m.get("floor_strike"),
                       "cap_strike": m.get("cap_strike"), "close_ts": close}
                new = t not in self.markets
                self.markets[t] = rec
                if new:
                    self.con.execute("""INSERT INTO l2_markets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', NULL, NULL)
                                        ON CONFLICT (ticker) DO UPDATE SET last_seen_ts = excluded.last_seen_ts""",
                                     [t, rec["event_ticker"], ser, cd, rec["strike_type"], rec["floor_strike"],
                                      rec["cap_strike"], naive(close) if close else None, naive(now), naive(now)])
            # drop markets that closed (still settled later from l2_markets)
        for t in [t for t, r in self.markets.items() if r["close_ts"] and r["close_ts"] < now]:
            del self.markets[t]
        self.con.execute("UPDATE l2_markets SET last_seen_ts = ? WHERE ticker IN (SELECT unnest(?))",
                         [naive(now), list(self.markets)])

    # ---------------------------------------------------------------- books
    def disk_mode(self) -> str:
        """'full' | 'tops' (no depth levels: free space below min_free_gb_levels) | 'paused' (below min_free_gb_any)."""
        free_gb = shutil.disk_usage(Path(self.db_path).parent).free / 1e9
        r = self.cfg.recording
        return "paused" if free_gb < r.min_free_gb_any else "tops" if free_gb < r.min_free_gb_levels else "full"

    def poll_books(self, now: dt.datetime) -> tuple[int, int, int]:
        polled = changed = levels = 0
        rc = self.cfg.recording
        record_levels = self.mode == "full"
        for t in list(self.markets):
            try:
                book = L2.parse(self.kalshi.orderbook(t))
            except Exception as e:  # noqa: BLE001
                self._err(f"orderbook {t}", e)
                continue
            ts = self.now()
            polled += 1
            h = book.digest()
            ch = self.last_top.get(t) != h
            self.l2[t] = book
            self.con.execute("INSERT INTO l2_tops VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                             [naive(ts), t, book.yes_bid, book.yes_bid_qty, book.yes_ask, book.yes_ask_qty,
                              len(book.yes), len(book.no), ch, h])
            if ch:
                changed += 1
            last = self.last_levels_ts.get(t)
            if record_levels and self.last_hash.get(t) != h and \
                    (last is None or (ts - last).total_seconds() >= rc.levels_min_interval_seconds):
                k = rc.levels_per_side
                rows = [(naive(ts), t, "yes_bid", i, p, q) for i, (p, q) in enumerate(book.yes[:k])]
                rows += [(naive(ts), t, "no_bid", i, p, q) for i, (p, q) in enumerate(book.no[:k])]
                if rows:
                    self.con.executemany("INSERT INTO l2_book_levels VALUES (?, ?, ?, ?, ?, ?)", rows)
                levels += len(rows)
                self.last_hash[t] = h
                self.last_levels_ts[t] = ts
            self.last_top[t] = h
            self._book_fills(t, book, ts)
            self._markouts(t, book, ts)
        return polled, changed, levels

    # ---------------------------------------------------------------- trades
    def sweep_slice(self) -> list[str]:
        """Round-robin share of the watched markets for this cycle, so every market's prints are pulled about
        every ``trade_sweep_seconds`` without a burst of requests in one cycle."""
        pol = self.cfg.polling
        allm = sorted(self.markets)
        if not allm:
            return []
        k = max(1, -(-len(allm) * pol.cycle_seconds // pol.trade_sweep_seconds))
        k = int(min(k, len(allm)))
        start = self.sweep_pos % len(allm)
        self.sweep_pos = start + k
        return [allm[(start + i) % len(allm)] for i in range(k)]

    def poll_trades(self, now: dt.datetime) -> int:
        live = {o.ticker for o in self.orders.values() if o.status in ("resting", "pulled")}
        tickers = sorted(set(self.sweep_slice()) | live)
        n_new = 0
        for t in tickers:
            try:
                tr = self.kalshi.trades(t, self.last_trade_ts.get(t))
            except Exception as e:  # noqa: BLE001
                self._err(f"trades {t}", e)
                continue
            rows = []
            for x in tr:
                try:
                    yp = Decimal(str(x.get("yes_price_dollars") if x.get("yes_price_dollars") is not None
                                     else Decimal(x["yes_price"]) / 100))
                    npx = Decimal(str(x.get("no_price_dollars") if x.get("no_price_dollars") is not None
                                      else Decimal(x["no_price"]) / 100))
                    cnt = Decimal(str(x.get("count_fp") if x.get("count_fp") is not None else x.get("count", 0)))
                    ts = parse_ts(x["created_time"])
                except (KeyError, ValueError, TypeError, ArithmeticError):
                    continue
                rows.append((x["trade_id"], t, ts, yp, npx, cnt, x.get("taker_side")))
            if not rows:
                continue
            seen = {r[0] for r in self.con.execute("SELECT trade_id FROM l2_trades WHERE trade_id IN (SELECT unnest(?))",
                                                   [[r[0] for r in rows]]).fetchall()}
            new = [r for r in {r[0]: r for r in rows}.values() if r[0] not in seen]
            if new:
                self.con.executemany("INSERT INTO l2_trades VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                     [(i, tk, naive(ts), yp, npx, c, side, naive(now)) for i, tk, ts, yp, npx, c, side in new])
            n_new += len(new)
            self.last_trade_ts[t] = max(self.last_trade_ts.get(t, 0), max(int(r[2].timestamp()) for r in rows))
            self._trade_fills(t, sorted(rows, key=lambda r: r[2]), now)
        return n_new

    # ---------------------------------------------------------------- fills
    def _fill(self, o: mk.Order, ts: dt.datetime, trigger: str, ref: str, now: dt.datetime) -> None:
        o.status, o.fill_ts, o.fill_trigger, o.fill_ref = "filled", ts, trigger, ref
        self.con.execute("""UPDATE l2_orders SET status = 'filled', fill_ts = ?, fill_trigger = ?, fill_ref = ?,
                            fill_seen_ts = ? WHERE order_id = ?""", [naive(ts), trigger, ref, naive(now), o.order_id])
        self.con.execute("INSERT INTO l2_order_events VALUES (?, ?, 'fill', ?)",
                         [naive(ts), o.order_id, f"{trigger} {ref}"])
        log.info("paper fill %s %s %s @ %s (%s %s)", o.order_id, o.ticker, "YES" if o.side == mk.YES else "NO",
                 o.post_yes_px, trigger, ref)

    def _trade_fills(self, t: str, rows: list, now: dt.datetime) -> None:
        cm = tuple(self.cfg.execution.cancel_window_minutes)
        if "trade_print" not in self.cfg.execution.fill_triggers:
            return
        for o in [o for o in self.orders.values() if o.ticker == t and o.status in ("resting", "pulled")]:
            for tid, _, ts, yp, _, cnt, _ in rows:
                if mk.order_live_at(o, ts, cm) and mk.trade_fills(o, yp):
                    self._fill(o, ts, "trade_print", f"trade {tid} yes_price {yp} count {cnt}", now)
                    break

    def _book_fills(self, t: str, book: L2, ts: dt.datetime) -> None:
        if "book_cross" not in self.cfg.execution.fill_triggers:
            return
        cm = tuple(self.cfg.execution.cancel_window_minutes)
        for o in [o for o in self.orders.values() if o.ticker == t and o.status in ("resting", "pulled")]:
            if mk.order_live_at(o, ts, cm) and mk.book_fills(o, book.yes_bid, book.yes_ask):
                self._fill(o, ts, "book_cross", f"bid {book.yes_bid} ask {book.yes_ask}", ts)

    # ---------------------------------------------------------------- markouts
    def _markouts(self, t: str, book: L2, ts: dt.datetime) -> None:
        for o in [o for o in self.orders.values() if o.ticker == t and o.status == "filled" and o.fill_ts]:
            for h in self.cfg.telemetry.markout_horizons_seconds:
                if h in o.markouts_done:
                    continue
                due = o.fill_ts + dt.timedelta(seconds=h)
                if ts < due:
                    continue
                mid = book.mid
                if mid is None and ts < due + MARKOUT_MAX_WAIT:
                    continue  # wait a little for a two-sided book
                mo = mk.markout(o.side, mid, o.post_yes_px) if mid is not None else None
                mm = mk.mid_move(o.side, mid, o.mid0) if mid is not None else None
                self.con.execute("INSERT OR IGNORE INTO l2_markouts VALUES (?, ?, ?, ?, ?, ?, ?)",
                                 [o.order_id, h, naive(due), naive(ts), mid, mo, mm])
                o.markouts_done.add(h)
                log.info("markout %s h=%ss mid %s markout %s mid_move %s", o.order_id, h, mid, mo, mm)

    # ---------------------------------------------------------------- order lifecycle
    def order_lifecycle(self, now: dt.datetime) -> None:
        cm = tuple(self.cfg.execution.cancel_window_minutes)
        for o in list(self.orders.values()):
            if o.status in ("resting", "pulled") and now > o.expires_ts + EXPIRY_GRACE:
                o.status = "expired"
                self.con.execute("UPDATE l2_orders SET status = 'expired' WHERE order_id = ?", [o.order_id])
                self.con.execute("INSERT INTO l2_order_events VALUES (?, ?, 'expire', ?)",
                                 [naive(o.expires_ts), o.order_id, "rest window ended unfilled"])
            elif o.status == "resting" and mk.in_cancel_window(now, cm) and now <= o.expires_ts:
                o.status = "pulled"
                self.con.execute("UPDATE l2_orders SET status = 'pulled' WHERE order_id = ?", [o.order_id])
                self.con.execute("INSERT INTO l2_order_events VALUES (?, ?, 'pull', ?)",
                                 [naive(now), o.order_id, "ASOS :51-:56 cancel window"])
            elif o.status == "pulled" and not mk.in_cancel_window(now, cm) and now <= o.expires_ts:
                o.status = "resting"
                self.con.execute("UPDATE l2_orders SET status = 'resting' WHERE order_id = ?", [o.order_id])
                self.con.execute("INSERT INTO l2_order_events VALUES (?, ?, 'repost', ?)",
                                 [naive(now), o.order_id, f"re-posted at {o.post_yes_px}"])
        # filled orders whose markouts are complete leave memory (they stay in the store)
        hz = set(self.cfg.telemetry.markout_horizons_seconds)
        for k in [k for k, o in self.orders.items() if o.status == "expired" or
                  (o.status == "filled" and hz <= o.markouts_done)]:
            del self.orders[k]

    # ---------------------------------------------------------------- entry anchors
    def anchors(self, now: dt.datetime) -> int:
        st = self.cfg.strategy
        n = 0
        events: dict[str, list[dict]] = {}
        for m in self.markets.values():
            events.setdefault(m["event_ticker"], []).append(m)
        for ev, ms in events.items():
            ser, cd = ms[0]["series"], ms[0]["climate_date"]
            if cd < self.cfg.universe.forward_start:
                continue
            for h, a in mk.entry_anchors_utc(_ST[ser].iana_tz, cd, tuple(st.entry_local_hours)):
                key = (ev, h)
                if key in self.decided or now < a or not mk.entry_hour_allowed(h, tuple(st.entry_local_hours),
                                                                              tuple(st.excluded_entry_local_hours)):
                    continue
                if key in self.jobs:
                    fut, anchor, submitted = self.jobs[key]
                    if fut.done():
                        del self.jobs[key]
                        try:
                            pred = fut.result()
                        except Exception as e:  # noqa: BLE001
                            pred = Prediction(None, f"predictor_error: {type(e).__name__}: {e}")
                        n += self._decide_event(ev, ser, cd, h, anchor, pred, now)
                    continue
                if now - a > MAX_ENTRY_DELAY:
                    n += self._decide_event(ev, ser, cd, h, a, Prediction(None, "missed_anchor: daemon not running at the anchor"), now)
                    continue
                mlist = sorted(ms, key=lambda m: m["ticker"])
                self.jobs[key] = (self.pool.submit(self.predictor.predict, ser, ev, cd, a, mlist), a, now)
        return n

    def _decide_event(self, ev: str, ser: str, cd: dt.date, h: int, anchor: dt.datetime, pred: Prediction,
                      now: dt.datetime) -> int:
        st = self.cfg.strategy
        self.decided.add((ev, h))
        ms = sorted([m for m in self.markets.values() if m["event_ticker"] == ev], key=lambda m: m["ticker"])
        latency = (now - anchor).total_seconds()
        late = pred.probs is not None and now - anchor > MAX_ENTRY_DELAY
        self.con.execute("INSERT INTO l2_predictions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         [naive(now), self.run_id, ser, ev, h, naive(anchor), self.cfg.model.name, pred.status, latency,
                          json.dumps(pred.probs) if pred.probs else None, json.dumps(pred.meta, default=str)[:20000]])
        status = pred.status if not late else f"late: prediction {latency:.0f}s after the anchor"
        probs = pred.probs if not late else None
        decs = []
        for m in ms:
            t = m["ticker"]
            book = self.l2.get(t)
            p = probs.get(t) if probs else None
            d = mk.decide(p, book.yes_bid if book else None, book.yes_ask if book else None, st.theta) \
                if probs else mk.Decision(0, None, None, book.mid if book else None, status)
            decs.append((m, book, p, d))
        kelly = self._kelly_diag(decs)
        for (m, book, p, d), kd in zip(decs, kelly):
            did = uuid.uuid4().hex[:16]
            action = {mk.YES: "yes_bid", mk.NO: "no_bid"}.get(d.side, "none")
            self.con.execute("INSERT INTO l2_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                             [did, self.run_id, naive(now), ser, ev, m["ticker"], cd, h, naive(anchor),
                              self.cfg.model.name, status, latency, p, book.yes_bid if book else None,
                              book.yes_bid_qty if book else None, book.yes_ask if book else None,
                              book.yes_ask_qty if book else None, d.mid, action, d.reason, kd])
            if d.side == 0:
                continue
            o = mk.Order(uuid.uuid4().hex[:16], m["ticker"], ev, cd, h, d.side, d.post_yes_px, d.cost, float(p),
                         d.mid, now, now + dt.timedelta(minutes=st.rest_minutes))
            q = book.qty_at(d.side, d.post_yes_px)
            pulled = mk.in_cancel_window(now, tuple(self.cfg.execution.cancel_window_minutes))
            o.status = "pulled" if pulled else "resting"
            self.orders[o.order_id] = o
            self.con.execute("INSERT INTO l2_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL)",
                             [o.order_id, did, o.ticker, ev, cd, h, o.side, o.post_yes_px, o.cost, o.p, o.mid0,
                              naive(o.posted_ts), naive(o.expires_ts), q, o.status])
            self.con.execute("INSERT INTO l2_order_events VALUES (?, ?, 'post', ?)",
                             [naive(now), o.order_id, f"{action} @ {o.post_yes_px} queue_ahead {q}" + (" (pulled: cancel window)" if pulled else "")])
            log.info("paper post %s %s %s @ %s p=%.4f mid=%s queue_ahead=%s", o.order_id, o.ticker, action,
                     o.post_yes_px, o.p, o.mid0, q)
        log.info("decision %s %02d:00 local: %s (%d markets, %d orders)", ev, h, status, len(ms),
                 sum(1 for *_, d in decs if d.side))
        return len(ms)

    def _kelly_diag(self, decs: list) -> list[int | None]:
        """Diagnostic multinomial Kelly size (maker prices, fee 0, stack p used directly, no shrink)."""
        if not decs or any(p is None for _, _, p, _ in decs) or not any(d.side for *_, d in decs):
            return [None] * len(decs)
        from sports.backtest.kelly import solve_event

        p = np.array([x[2] for x in decs], dtype=float)
        p = p / p.sum()
        price_y = np.array([float(d.post_yes_px) if d.side == mk.YES else 0.5 for *_, d in decs])
        price_n = np.array([float(d.post_yes_px) if d.side == mk.NO else 0.5 for *_, d in decs])
        yes_ok = np.array([d.side == mk.YES for *_, d in decs])
        no_ok = np.array([d.side == mk.NO for *_, d in decs])
        try:
            y, n, _ = solve_event(p, price_y, price_n, yes_ok, no_ok, self.cfg.kelly.bankroll,
                                  self.cfg.kelly.depth_cap, fee_rate=self.cfg.kelly.fee_rate)
        except Exception as e:  # noqa: BLE001
            self._err("kelly_diag", e)
            return [None] * len(decs)
        return [int(np.floor(y[i] + 1e-9)) if yes_ok[i] else int(np.floor(n[i] + 1e-9)) if no_ok[i] else 0
                for i in range(len(decs))]

    # ---------------------------------------------------------------- settlement + reconciliation
    def settlements(self, now: dt.datetime) -> None:
        rows = self.con.execute("""SELECT DISTINCT m.ticker FROM l2_markets m JOIN l2_decisions d USING (ticker)
                                   WHERE m.result IS NULL AND m.close_ts < ?""", [naive(now)]).fetchall()
        for (t,) in rows:
            try:
                m = self.kalshi.market(t)
            except Exception as e:  # noqa: BLE001
                self._err(f"market {t}", e)
                continue
            res = m.get("result")
            if res in ("yes", "no") and m.get("status") in ("settled", "finalized", "determined"):
                self.con.execute("UPDATE l2_markets SET status = ?, result = ?, settled_seen_ts = ? WHERE ticker = ?",
                                 [m.get("status"), res, naive(now), t])

    def reconcile(self, now: dt.datetime) -> list[dict]:
        out = []
        days = self.con.execute("""SELECT d.climate_date FROM l2_decisions d JOIN l2_markets m USING (ticker)
                                          LEFT JOIN l2_orders o ON o.decision_id = d.decision_id
                                   WHERE d.climate_date NOT IN (SELECT climate_date FROM l2_daily)
                                   GROUP BY 1 HAVING bool_and(m.result IS NOT NULL)
                                          AND bool_and(o.status IS NULL OR o.status IN ('filled', 'expired'))""").fetchall()
        for (cd,) in days:
            try:
                out.append(self._reconcile_day(cd, now))
            except Exception as e:  # noqa: BLE001
                self._err(f"reconcile {cd}", e)
        return out

    def _reconcile_day(self, cd: dt.date, now: dt.datetime) -> dict:
        import pandas as pd

        from sports.analysis.dev_stats import maker_fills
        from sports.contracts import fees

        o = self.con.execute("""SELECT o.order_id, o.ticker, m.series, o.side, o.post_yes_px, o.cost, o.mid0, o.posted_ts,
                                       o.expires_ts, o.status, m.result
                                FROM l2_orders o JOIN l2_markets m USING (ticker) WHERE o.climate_date = ?""", [cd]).df()
        o["filled"] = o["status"] == "filled"
        o["net"] = [float(mk.settle_net(int(s), Decimal(str(c)), r)) for s, c, r in zip(o["side"], o["cost"], o["result"])]
        mo = self.con.execute("""SELECT k.horizon_s, avg(k.markout) FROM l2_markouts k JOIN l2_orders o USING (order_id)
                                 WHERE o.climate_date = ? GROUP BY 1""", [cd]).fetchall()
        mo = {int(h): (float(v) if v is not None else None) for h, v in mo}
        fills = o[o["filled"]]
        rec = {"climate_date": cd.isoformat(), "orders": len(o), "fills": int(o["filled"].sum()),
               "fill_rate": float(o["filled"].mean()) if len(o) else None,
               "net_pnl": float(fills["net"].sum()), "net_per_fill": float(fills["net"].mean()) if len(fills) else None,
               "markouts": mo}
        # realism replay: the development 1-minute candle strict trade-through simulator on the same orders
        c_rows = []
        for _, r in o.iterrows():
            a = aware(r["posted_ts"])
            try:
                cs = self.kalshi.candles_1m(r["series"], r["ticker"], int(a.timestamp()) - 60,
                                            int(aware(r["expires_ts"]).timestamp()) + 60)
            except Exception as e:  # noqa: BLE001
                self._err(f"candles {r['ticker']}", e)
                cs = None
            if cs is None:
                c_rows = None
                break
            for c in cs:
                n = fees.normalize_candle(c, r["ticker"], 1)
                c_rows.append({"market_ticker": r["ticker"], "end_period_ts": n.end_period_ts.replace(tzinfo=None),
                               "price_low": _f(n.price_low), "price_high": _f(n.price_high),
                               "bid_close": _f(n.yes_bid_close), "ask_close": _f(n.yes_ask_close), "volume": _f(n.volume)})
        sim = {"sim_fills": None, "sim_fill_rate": None, "sim_net_per_fill": None}
        if c_rows is not None and len(o):
            orders = pd.DataFrame({"snapshot_id": o["order_id"], "market_ticker": o["ticker"],
                                   "as_of_ts": [aware(x).replace(tzinfo=None) for x in o["posted_ts"]],
                                   "side": o["side"].astype(int), "post_yes_px": o["post_yes_px"].astype(float),
                                   "mid0": o["mid0"].astype(float), "fill": o["cost"].astype(float),
                                   "payoff": o["net"].astype(float) + o["cost"].astype(float)})
            c1 = pd.DataFrame(c_rows, columns=["market_ticker", "end_period_ts", "price_low", "price_high", "bid_close",
                                                "ask_close", "volume"])
            s = maker_fills(orders, c1, window_min=self.cfg.strategy.rest_minutes)
            sf = s[s["filled"]]
            sim = {"sim_fills": int(s["filled"].sum()), "sim_fill_rate": float(s["filled"].mean()),
                   "sim_net_per_fill": float(sf["net1"].mean()) if len(sf) else None}
        rec.update(sim)
        rec["bar1"] = self._bar1_day(cd)
        rz = self.cfg.pass_fail.realism
        rec["fill_rate_gate"] = (None if rec["fill_rate"] is None else
                                 abs(rec["fill_rate"] - rz.fill_rate_reference) * 100 <= rz.fill_rate_tolerance_pp)
        rec["edge_gate"] = (None if rec["net_per_fill"] is None or rec["sim_net_per_fill"] is None else
                            abs(rec["net_per_fill"] - rec["sim_net_per_fill"]) <= rz.edge_per_fill_tolerance_dollars)
        self.con.execute("INSERT OR REPLACE INTO l2_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         [cd, naive(now), rec["orders"], rec["fills"], rec["fill_rate"], rec["net_pnl"], rec["net_per_fill"],
                          mo.get(60), mo.get(300), mo.get(900), rec["sim_fills"], rec["sim_fill_rate"],
                          rec["sim_net_per_fill"], rec["fill_rate_gate"], rec["edge_gate"], json.dumps(rec, default=str)])
        log.info("daily reconciliation %s", json.dumps(rec, default=str))
        return rec

    def _bar1_day(self, cd: dt.date) -> dict:
        """Mean multi-bracket log-loss of the stack vs the book microprice over the day's event anchors that
        have a model probability and a two-sided book on every bracket (a daily input to Bar 1)."""
        d = self.con.execute("""SELECT d.event_ticker, d.local_hour, d.ticker, d.p, d.yes_bid, d.yes_bid_qty, d.yes_ask,
                                       d.yes_ask_qty, m.result
                                FROM l2_decisions d JOIN l2_markets m USING (ticker)
                                WHERE d.climate_date = ? AND d.p IS NOT NULL""", [cd]).fetchall()
        groups: dict = {}
        for ev, h, _, p, b, bq, a, aq, res in d:
            groups.setdefault((ev, h), []).append((p, b, bq, a, aq, res))
        model, market = [], []
        for rows in groups.values():
            if any(r[1] is None or r[3] is None or not r[2] or not r[4] for r in rows) or sum(r[5] == "yes" for r in rows) != 1:
                continue
            p = np.array([r[0] for r in rows], dtype=float)
            micro = np.array([(float(b) * float(aq) + float(a) * float(bq)) / (float(bq) + float(aq))
                              for _, b, bq, a, aq, _ in rows])
            w = [r[5] == "yes" for r in rows].index(True)
            model.append(-np.log(max(p[w] / p.sum(), 1e-4)))
            market.append(-np.log(max(micro[w] / micro.sum(), 1e-4)))
        if not model:
            return {"event_anchors": 0}
        return {"event_anchors": len(model), "logloss_stack": float(np.mean(model)),
                "logloss_market_microprice": float(np.mean(market)), "delta": float(np.mean(model) - np.mean(market))}

    # ---------------------------------------------------------------- one cycle
    def _due(self, last: dt.datetime | None, now: dt.datetime, every: float) -> bool:
        return last is None or (now - last).total_seconds() >= every

    def cycle(self) -> dict:
        with self.db():
            return self._cycle()

    def _cycle(self) -> dict:
        t0 = time.time()
        now = self.now()
        req0, rl0, err0 = self.kalshi.requests, self.kalshi.rate_limited, self.errors
        mode = self.disk_mode()
        if mode != self.mode:
            log.warning("disk guard: recording mode %s -> %s", self.mode, mode)
            self.mode = mode
        if mode == "paused":  # nearly out of disk: heartbeat only, no market data written
            hb = {"ts": now.isoformat(), "run_id": self.run_id, "pid": os.getpid(), "cycle": self.n_cycles,
                  "status": "paused_low_disk", "paper_only": PAPER_ONLY}
            log.warning("heartbeat %s", json.dumps(hb))
            return hb
        pol = self.cfg.polling
        if self._due(self.t_markets, now, pol.market_refresh_seconds):
            self.refresh_markets(now)
            self.t_markets = now
        polled, changed, levels = self.poll_books(now)
        trades_new = self.poll_trades(now)
        decisions = self.anchors(self.now())
        self.order_lifecycle(self.now())
        if self._due(self.t_settle, now, pol.settlement_check_seconds):
            self.settlements(now)
            self.reconcile(now)
            try:
                from .live_features import prune_cache

                prune_cache(now=now)
            except Exception as e:  # noqa: BLE001
                self._err("prune_cache", e)
            self.t_settle = now
        self.n_cycles += 1
        resting = sum(1 for o in self.orders.values() if o.status == "resting")
        pulled = sum(1 for o in self.orders.values() if o.status == "pulled")
        fills_total = self.con.execute("SELECT count(*) FROM l2_orders WHERE status = 'filled'").fetchone()[0]
        secs = round(time.time() - t0, 2)
        hb = {"ts": now.isoformat(), "run_id": self.run_id, "pid": os.getpid(), "cycle": self.n_cycles,
              "markets": len(self.markets), "books_polled": polled, "books_changed": changed, "levels_written": levels,
              "trades_new": trades_new, "decisions": decisions, "orders_resting": resting, "orders_pulled": pulled,
              "fills_total": fills_total, "requests": self.kalshi.requests - req0,
              "rate_limited": self.kalshi.rate_limited - rl0, "errors": self.errors - err0, "errors_total": self.errors,
              "seconds": secs, "model_status": self.predictor.status(), "paper_only": PAPER_ONLY,
              "recording": self.mode,
              "status": "ok" if self.errors == err0 else "degraded"}
        self.con.execute("INSERT INTO l2_heartbeat VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         [naive(now), self.run_id, hb["cycle"], hb["markets"], polled, changed, levels, trades_new,
                          decisions, resting, pulled, fills_total, hb["requests"], hb["rate_limited"], hb["errors"],
                          secs, hb["model_status"], hb["status"]])
        if self.write_heartbeat_file:
            p = REPO / self.cfg.storage.heartbeat
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(hb, indent=1))
            tmp.replace(p)
        log.info("heartbeat %s", json.dumps(hb))
        return hb

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


def check_test_db_path(path: str | Path) -> None:
    """An explicit (test) store: anywhere except a research store, and never inside data/ outside shadow_l2."""
    p = Path(path).resolve()
    if p.name in FORBIDDEN_STORE_NAMES:
        raise ValueError(f"refusing to open a research store: {p}")
    data = (REPO / "data").resolve()
    if data in p.parents and (REPO / "data" / "shadow_l2").resolve() not in p.parents:
        raise ValueError(f"refusing to write inside data/ outside data/shadow_l2/: {p}")


def _f(x) -> float | None:
    return None if x is None else float(x)


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


class AlreadyRunning(RuntimeError):
    pass


def acquire_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as e:
        fh.seek(0)
        raise AlreadyRunning(f"another shadow daemon holds {path} (pid {fh.read().strip() or '?'})") from e
    fh.seek(0)
    fh.truncate()
    fh.write(str(os.getpid()))
    fh.flush()
    return fh


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sports.shadow.l2daemon", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIG_PATH))
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--max-cycles", type=int, default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import warnings

    import pandas as pd

    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)  # feature-frame fragmentation noise
    os.chdir(REPO)
    cfg, sha = load_frozen(a.config)
    try:
        lock = acquire_lock(REPO / cfg.storage.lock)
    except AlreadyRunning as e:
        log.error("%s", e)
        return 3
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    d = L2ShadowDaemon(cfg, sha)
    log.info("M4 maker shadow start: run %s pid %s config sha256 %s model %s (%s); series %s; paper only %s; db %s",
             d.run_id, os.getpid(), sha, cfg.model.name, d.predictor.status(), ",".join(d.series), PAPER_ONLY, d.db_path)
    n = 0
    try:
        while not stop.is_set():
            t0 = time.time()
            try:
                d.cycle()
            except Exception as e:  # noqa: BLE001 - the recorder must survive anything transient
                d._err("cycle", e)
            n += 1
            if a.once or (a.max_cycles is not None and n >= a.max_cycles):
                break
            stop.wait(max(1.0, cfg.polling.cycle_seconds - (time.time() - t0)))
    finally:
        d.close()
        lock.close()
        log.info("M4 maker shadow stopped after %d cycles", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
