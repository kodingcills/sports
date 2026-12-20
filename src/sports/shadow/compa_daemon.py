"""City-agnostic M3 + Component A live L2 paper shadow (challenger; paper only, hard read-only against Kalshi).

    SPORTS_DATA_DIR=<main checkout>/data python -m sports.shadow.compa_daemon [--config configs/m3_agn_compA_shadow.json]
        [--once] [--max-cycles N]

Runs beside the baseline M4 maker shadow (``sports.shadow.l2daemon``) as an apples-to-apples A/B: the same series,
the same public L2 order books and trade prints polled at the same cadence, the same weather collectors, the same
06 / 10 / 14 local anchors, :51-:56 pull window, 60-minute rest and strict trade-through fill rule. Only the
probability source (``agn_runtime``: Challenger v1.2 ``d1_m3_agn``, city-agnostic M3 without the hourly LAMP / IFS
signals) and the execution (``compa_l2``: Component A logit AMM with the Z3-proven $3.00 event cap) differ.

Everything the baseline records is recorded with the baseline's own code (``L2ShadowDaemon``: top of book every
poll, depth levels of changed books, trade prints, the order lifecycle, 1 / 5 / 15 minute markouts, settlements,
the daily reconciliation with the 1-minute candle simulator replay, Bar-1 log-loss inputs, heartbeats), plus:

* ``l2_event_state`` / ``l2_event_risk``: each event's bracket order and, after every post and every paper fill,
  the held worst case, the conservative worst case (held + any subset of resting orders) and the climate date's
  portfolio worst case; a breach (impossible by the caps) triggers the kill switch (``l2_kill``) for the date;
* ``l2_settlement_sources``: per event, the settlement source named by the market rules, the event and the series
  (The Weather Company / National Weather Service) and the NWS CLI code the rules cite; ``l2_daily`` carries the
  day's source classes next to the reconciliation (development labels are NWS CLI);
* hardening: GET retries with jittered exponential backoff on connection errors / timeouts / 5xx / malformed
  JSON, connection-pool reset after a network error, adaptive slow-down after HTTP 429 (honouring Retry-After),
  a circuit breaker that stops hammering an unreachable API (one error per cycle while open), hourly DuckDB
  CHECKPOINT plus a FORCE CHECKPOINT at shutdown, the baseline's disk guard (depth levels stop below 3 GB free,
  all market-data writes pause below 1 GB), pruned caches and a size-capped rotating log;
* telemetry (``compa_telemetry``, no extra request): ``l2_depth_ahead`` = resting contracts at or better than each
  paper quote on its side of the book, the top-of-book size and the spread, at every post, re-post and fill;
  ``l2_markouts_tod`` = the live L2 mid and microprice 1 / 5 / 30 minutes after every paper fill, the signed
  markout in cents per contract and the entry-anchor bucket (06:00 / 10:00 / 14:00 local);
* the in-process zero-weather control (``dummy_control``): a Kalshi-midpoint +/- 2c passive quoter with Component
  A's post-only band, caps, pull window, rest window and strict fill rule, deciding at the challenger's own anchor
  decisions on the same book view and filled by the same snapshots and prints; its quotes, depth, fills, markouts,
  risk and daily P&L go to ``dummy_*`` tables only (``strategy_id = 'dummy_midpoint'``).

Storage is ``<data root>/shadow_l2_m3_compA/`` only (``compa_config.assert_challenger_path``), never the baseline's
``<data root>/shadow_l2/``; a ``flock`` on its own lock keeps a single instance. No order-entry code exists in this
package and the HTTP session refuses every non-GET request, every account / order path and every signed request.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import logging
import logging.handlers
import os
import random
import signal
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import requests

from sports.v2 import amm

from . import compa_l2 as ca
from . import compa_telemetry as tm
from . import maker_l2 as mk
from .agn_runtime import AgnPredictor
from .client import PAPER_ONLY, ReadOnlySession
from .compa_config import (CONFIG_PATH, assert_challenger_path, baseline_paths, data_root,
                           load_challenger)
from .dummy_control import DDL as DUMMY_DDL
from .dummy_control import STRATEGY_ID as DUMMY_ID
from .dummy_control import DummyMidpointEngine
from .l2daemon import (DDL as BASE_DDL, MAX_ENTRY_DELAY, AlreadyRunning, KalshiReader, L2, L2ShadowDaemon,
                       RateLimitExhausted, _git_sha, acquire_lock, aware, check_test_db_path, naive)
from .stack_live import Prediction

log = logging.getLogger("sports.shadow.compa")
UTC = dt.timezone.utc
CHECKPOINT_EVERY = dt.timedelta(minutes=60)
LOG_MAX_BYTES = 20_000_000
LOG_BACKUPS = 5

DDL = dict(BASE_DDL)
DDL["l2_orders"] = BASE_DDL["l2_orders"] + (", bracket INTEGER, contracts INTEGER, price_cents INTEGER, edge DOUBLE, "
                                            "queue_ticks INTEGER, reservation DOUBLE, half_spread DOUBLE, route VARCHAR")
DDL["l2_decisions"] = BASE_DDL["l2_decisions"] + (", reservation DOUBLE, center DOUBLE, half_spread DOUBLE, "
                                                  "quotable BOOLEAN, n_orders INTEGER")
DDL["l2_daily"] = ("climate_date DATE PRIMARY KEY, computed_ts TIMESTAMP, orders INTEGER, fills INTEGER, "
                   "contracts INTEGER, fill_rate DOUBLE, net_pnl DOUBLE, net_per_fill DOUBLE, markout_60 DOUBLE, "
                   "markout_300 DOUBLE, markout_900 DOUBLE, sim_fills INTEGER, sim_fill_rate DOUBLE, "
                   "sim_net_per_fill DOUBLE, fill_rate_gate BOOLEAN, edge_gate BOOLEAN, worst_event_loss DOUBLE, "
                   "worst_event_pnl DOUBLE, max_conservative_wc DOUBLE, cap_breaches INTEGER, kill_switch BOOLEAN, "
                   "settlement_sources VARCHAR, detail VARCHAR")
DDL["l2_heartbeat"] = BASE_DDL["l2_heartbeat"] + (", recording VARCHAR, network_errors INTEGER, reconnects INTEGER, "
                                                  "circuit_open BOOLEAN, max_event_wc_cents INTEGER, "
                                                  "portfolio_wc_cents INTEGER, kill_switch BOOLEAN")
DDL["l2_event_state"] = ("event_ticker VARCHAR PRIMARY KEY, series VARCHAR, climate_date DATE, tickers VARCHAR, "
                         "first_decision_ts TIMESTAMP")
DDL["l2_event_risk"] = ("ts TIMESTAMP, run_id VARCHAR, event_ticker VARCHAR, climate_date DATE, trigger VARCHAR, "
                        "held_wc_cents INTEGER, conservative_wc_cents INTEGER, date_portfolio_wc_cents INTEGER, "
                        "n_resting INTEGER, net_yes VARCHAR, breach BOOLEAN")
DDL["l2_settlement_sources"] = ("event_ticker VARCHAR PRIMARY KEY, series VARCHAR, climate_date DATE, "
                                "first_seen_ts TIMESTAMP, source_class VARCHAR, mentions_twc BOOLEAN, "
                                "mentions_nws BOOLEAN, cli_code VARCHAR, market_class VARCHAR, event_sources VARCHAR, "
                                "series_sources VARCHAR, rules_primary VARCHAR, rules_secondary VARCHAR")
DDL["l2_kill"] = "ts TIMESTAMP, run_id VARCHAR, climate_date DATE, reason VARCHAR"
DDL["l2_depth_ahead"] = tm.DEPTH_COLS
DDL["l2_markouts_tod"] = tm.MARKOUT_COLS
DDL.update(DUMMY_DDL)
STRATEGY_ID = "m3_compA"


def create_tables(con) -> None:
    for t, cols in DDL.items():
        con.execute(f"CREATE TABLE IF NOT EXISTS {t} ({cols})")


# --------------------------------------------------------------------------
# hardened read-only reader
# --------------------------------------------------------------------------
class CircuitOpen(RuntimeError):
    """The API failed repeatedly; requests are skipped until the cool-down ends (no request is sent)."""


class HardenedKalshiReader(KalshiReader):
    """``KalshiReader`` (GET only, ``ReadOnlySession`` only, the same pacing) plus reconnects, adaptive 429
    slow-down, jittered backoff and a circuit breaker. 4xx other than 429 are raised at once (never retried)."""

    def __init__(self, session: ReadOnlySession, rps: float, timeout: float, sleep=time.sleep, retries: int = 4,
                 clock=time.monotonic, circuit_after: int = 6, circuit_base_s: float = 30.0,
                 circuit_max_s: float = 300.0, slowdown_s: float = 120.0, rng=None):
        super().__init__(session, rps, timeout, sleep=sleep, retries=retries)
        self.clock = clock
        self.base_gap = self.limiter.gap
        self.circuit_after, self.circuit_base_s, self.circuit_max_s = circuit_after, circuit_base_s, circuit_max_s
        self.slowdown_s = slowdown_s
        self.rng = rng or random.Random(20261220)
        self.fail_streak = 0
        self.circuit_until = 0.0
        self.circuit_opens = 0
        self.slow_until = 0.0
        self.network_errors = 0
        self.reconnects = 0
        self.markets_seen: dict[str, dict] = {}

    @property
    def circuit_open(self) -> bool:
        return self.clock() < self.circuit_until

    def _backoff(self, attempt: int, retry_after: str | None = None) -> float:
        ra = (retry_after or "").strip()
        if ra.replace(".", "", 1).isdigit():
            return min(float(ra), 30.0)
        return min(2.0 ** attempt, 30.0) * (0.5 + self.rng.random())

    def _reset_pool(self) -> None:
        """Drop pooled sockets so the next request opens a fresh connection (graceful reconnect)."""
        for ad in list(self.s.adapters.values()):
            with contextlib.suppress(Exception):
                ad.close()
        self.reconnects += 1

    def _failure(self) -> None:
        self.fail_streak += 1
        if self.fail_streak >= self.circuit_after:
            hold = min(self.circuit_base_s * (2 ** self.circuit_opens), self.circuit_max_s)
            self.circuit_until = self.clock() + hold
            self.circuit_opens += 1
            self.fail_streak = 0
            log.warning("Kalshi circuit open for %.0fs after repeated failures", hold)

    def _success(self) -> None:
        self.fail_streak = 0
        self.circuit_opens = 0
        if self.limiter.gap > self.base_gap and self.clock() >= self.slow_until:
            self.limiter.gap = max(self.base_gap, self.limiter.gap / 2)

    def _slow_down(self) -> None:
        self.limiter.gap = min(self.limiter.gap * 2, self.base_gap * 2)  # at most half pace: cycles stay near 20 s
        self.slow_until = self.clock() + self.slowdown_s

    def get(self, path: str, params=None) -> dict:
        from .client import KALSHI_API

        if self.circuit_open:
            raise CircuitOpen(f"Kalshi circuit open for another {self.circuit_until - self.clock():.0f}s")
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            self.limiter.acquire()
            self.requests += 1
            try:
                r = self.s.get(f"{KALSHI_API}{path}", params=params, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
                self.network_errors += 1
                last = e
                self._reset_pool()
                if attempt < self.retries:
                    self.sleep(self._backoff(attempt))
                    continue
                self._failure()
                raise
            if r.status_code == 429 or r.status_code >= 500:
                if r.status_code == 429:
                    self.rate_limited += 1
                    self._slow_down()
                if attempt < self.retries:
                    self.sleep(self._backoff(attempt, r.headers.get("Retry-After")))
                    continue
                self._failure()
                raise RateLimitExhausted(f"{r.status_code} after {self.retries} retries: {path}")
            r.raise_for_status()
            try:
                body = r.json()
            except ValueError as e:  # truncated / non-JSON body: transient
                last = e
                if attempt < self.retries:
                    self.sleep(self._backoff(attempt))
                    continue
                self._failure()
                raise
            self._success()
            return body
        raise RuntimeError(f"unreachable ({last})")

    def open_markets(self, series: str) -> list[dict]:
        out = super().open_markets(series)
        for m in out:
            if m.get("ticker"):
                self.markets_seen[m["ticker"]] = {k: m.get(k) for k in ("event_ticker", "rules_primary", "rules_secondary")}
        return out

    def event(self, event_ticker: str) -> dict:
        return self.get(f"/events/{event_ticker}").get("event", {})

    def series_meta(self, series: str) -> dict:
        return self.get(f"/series/{series}").get("series", {})


# --------------------------------------------------------------------------
# the daemon
# --------------------------------------------------------------------------
@dataclass
class CompAShadowDaemon(L2ShadowDaemon):
    # cfg is a ChallengerConfig (the base field is reused, so the positional order cfg, config_sha256 is kept)
    root: Path | None = None
    reader_clock: object = None
    telemetry: bool = True  # depth / time-of-day markouts / dummy control (tests switch it off to compare requests)

    def __post_init__(self):
        assert PAPER_ONLY and self.cfg.paper_only, "the challenger shadow is paper-only"
        self.root = Path(self.root or data_root()).resolve()
        st = self.cfg.storage
        if self.db_path is None:
            self.db_path = str(assert_challenger_path(st.db, self.root))
        else:
            check_test_db_path(self.db_path)
        self._assert_disjoint_from_baseline()
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.session = self.session or ReadOnlySession()
        pol = self.cfg.polling
        kw = {"clock": self.reader_clock} if self.reader_clock else {}
        self.kalshi = HardenedKalshiReader(self.session, pol.max_requests_per_second, pol.request_timeout_seconds,
                                           sleep=self.sleep, **kw)
        if self.predictor is None:
            m = self.cfg.model
            self.predictor = AgnPredictor(assert_challenger_path(st.model_dir, self.root), m.model_config_sha256,
                                          m.dev_end, cache_root=assert_challenger_path(st.cache_dir, self.root),
                                          history_root=assert_challenger_path(st.history_dir, self.root),
                                          delay_seconds=m.feature_build_delay_seconds,
                                          iem_rps=m.iem_requests_per_second)
        self.acfg = ca.amm_config(self.cfg.strategy.amm)
        self.portfolio_cap = int(self.cfg.strategy.amm.portfolio_cap_cents)
        self.con = None
        self.run_id = uuid.uuid4().hex[:12]
        self.tracker = tm.MarkoutTracker("l2_markouts_tod", STRATEGY_ID)
        ex = self.cfg.execution
        self.dummy = DummyMidpointEngine(
            self.acfg, self.portfolio_cap, tuple(ex.cancel_window_minutes), tuple(ex.fill_triggers),
            self.cfg.strategy.rest_minutes, dt.timedelta(seconds=pol.trade_sweep_seconds + 2 * pol.cycle_seconds),
            self.run_id, lambda t: (self.l2.get(t), self.book_ts.get(t)), self._err) if self.telemetry else None
        self.series = tuple(self.cfg.universe.series)
        self.markets, self.l2, self.last_hash, self.last_top, self.last_levels_ts = {}, {}, {}, {}, {}
        self.book_ts: dict[str, dt.datetime] = {}
        self.mode = "full"
        self.last_trade_ts, self.orders, self.decided, self.jobs = {}, {}, set(), {}
        self.ev_tickers: dict[str, tuple[str, ...]] = {}
        self.ev_date: dict[str, dt.date] = {}
        self.order_meta: dict[str, tuple[str, int, int, int]] = {}  # order_id -> (event, bracket, contracts, cents)
        self.positions: dict[str, amm.Position] = {}
        self.killed: set[dt.date] = set()
        self.sources_done: set[str] = set()
        self.series_sources: dict[str, str] = {}
        import concurrent.futures as cf

        self.pool = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="agn-stack")
        if hasattr(self.predictor, "warm"):
            self.pool.submit(self.predictor.warm)
        self.n_cycles = 0
        self.errors = 0
        self._cycle_err_keys: set[str] = set()
        self.t_markets = self.t_settle = self.t_checkpoint = None
        self.sweep_pos = 0
        wal = Path(str(self.db_path) + ".wal")
        if wal.exists():
            log.warning("store WAL %s present at start (unclean stop); DuckDB replays it on open", wal)
        with self.db():
            create_tables(self.con)
            self._restore()
            self.con.execute("INSERT INTO l2_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                             [self.run_id, naive(self.now()), os.getpid(), _git_sha(), self.config_sha256,
                              self.cfg.model.model_config_sha256, self.predictor.status(), PAPER_ONLY,
                              ",".join(self.series)])
            if self.dummy is not None:
                self.dummy.record_run(self.con, self.now())
            self.con.execute("CHECKPOINT")

    def _assert_disjoint_from_baseline(self) -> None:
        mine = {Path(self.db_path).resolve(), assert_challenger_path(self.cfg.storage.lock, self.root),
                assert_challenger_path(self.cfg.storage.heartbeat, self.root),
                assert_challenger_path(self.cfg.storage.log, self.root)}
        base = baseline_paths(self.root)
        base_dir = (self.root / "shadow_l2").resolve()
        for p in mine:
            if p in base.values() or p.is_relative_to(base_dir):
                raise ValueError(f"challenger path {p} collides with the baseline daemon's storage")

    # ---------------------------------------------------------------- errors (one row per cause per cycle)
    def _err(self, where: str, e: Exception | str) -> None:
        if isinstance(e, CircuitOpen):
            if "circuit" in self._cycle_err_keys:
                return
            self._cycle_err_keys.add("circuit")
            where = "kalshi circuit"
        super()._err(where, e)

    def _safe(self, where: str, fn, *args) -> None:
        """Telemetry / control work: a failure is recorded as an error and never disturbs the challenger."""
        try:
            fn(*args)
        except Exception as e:  # noqa: BLE001
            self._err(where, e)

    # ---------------------------------------------------------------- restore after restart
    def _restore(self) -> None:
        super()._restore()
        for ev, ser, cd, tk in self.con.execute("SELECT event_ticker, series, climate_date, tickers FROM l2_event_state").fetchall():
            self.ev_tickers[ev] = tuple(json.loads(tk))
            self.ev_date[ev] = cd
        rows = self.con.execute("""SELECT order_id, event_ticker, bracket, contracts, price_cents, side, status
                                   FROM l2_orders WHERE bracket IS NOT NULL""").fetchall()
        fills: dict[str, list] = {}
        for oid, ev, j, size, pc, side, status in rows:
            self.order_meta[oid] = (ev, int(j), int(size), int(pc))
            if status == "filled":
                fills.setdefault(ev, []).append((int(j), int(side), int(size), int(pc)))
        for ev, fl in fills.items():
            if ev in self.ev_tickers:
                self.positions[ev] = ca.held_from_fills(len(self.ev_tickers[ev]), fl)
        self.killed = {cd for (cd,) in self.con.execute("SELECT DISTINCT climate_date FROM l2_kill").fetchall()}
        self.sources_done = {e for (e,) in self.con.execute("SELECT event_ticker FROM l2_settlement_sources").fetchall()}
        # resting orders withdrawn by a kill switch never come back
        for oid in [k for k, o in self.orders.items() if o.climate_date in self.killed]:
            del self.orders[oid]
        if self.telemetry:
            now = self.now()
            self.tracker.restore(self.con, self.con.execute(
                """SELECT order_id, ticker, event_ticker, climate_date, local_hour, side, coalesce(contracts, 1),
                          post_yes_px, fill_ts FROM l2_orders WHERE status = 'filled'""").fetchall(), now)
            self.dummy.restore(self.con, now)

    # ---------------------------------------------------------------- books: remember when each book was seen
    def _book_fills(self, t: str, book: L2, ts: dt.datetime) -> None:
        self.book_ts[t] = ts
        super()._book_fills(t, book, ts)
        if self.telemetry:
            self._safe(f"dummy book fills {t}", self.dummy.on_book, self.con, t, book, ts)

    def _trade_fills(self, t: str, rows: list, now: dt.datetime) -> None:
        super()._trade_fills(t, rows, now)
        if self.telemetry:
            self._safe(f"dummy trade fills {t}", self.dummy.on_trades, self.con, t, rows, now)

    def _markouts(self, t: str, book: L2, ts: dt.datetime) -> None:
        super()._markouts(t, book, ts)
        if self.telemetry:
            self._safe(f"markouts {t}", self.tracker.on_book, self.con, t, book, ts)
            self._safe(f"dummy markouts {t}", self.dummy.on_markouts, self.con, t, book, ts)

    def order_lifecycle(self, now: dt.datetime) -> None:
        before = {k: o.status for k, o in self.orders.items()}
        super().order_lifecycle(now)
        if not self.telemetry:
            return
        for k, o in self.orders.items():
            if before.get(k) == "pulled" and o.status == "resting":
                self._safe(f"depth {k}", self._depth, o, "repost", now)
        self._safe("dummy lifecycle", self.dummy.lifecycle, self.con, now)

    def _depth(self, o: mk.Order, event: str, now: dt.datetime) -> None:
        tm.log_depth(self.con, "l2_depth_ahead", self.run_id, STRATEGY_ID, o, event, self.l2.get(o.ticker),
                     self.book_ts.get(o.ticker), now)

    def _track_fill(self, o: mk.Order, ts: dt.datetime, now: dt.datetime) -> None:
        self._depth(o, "fill", now)
        meta = self.order_meta.get(o.order_id)
        self.tracker.add(tm.PendingFill(o.order_id, o.ticker, o.event_ticker, o.climate_date, o.local_hour, o.side,
                                        meta[2] if meta else 1, o.post_yes_px, ts))

    # ---------------------------------------------------------------- settlement source metadata
    def refresh_markets(self, now: dt.datetime) -> None:
        super().refresh_markets(now)
        new = sorted({m["event_ticker"] for m in self.markets.values()} - self.sources_done)
        for ev in new:
            try:
                self._record_sources(ev, now)
            except Exception as e:  # noqa: BLE001
                self._err(f"settlement sources {ev}", e)

    def _record_sources(self, ev: str, now: dt.datetime) -> None:
        ms = [m for m in self.markets.values() if m["event_ticker"] == ev]
        ser, cd = ms[0]["series"], ms[0]["climate_date"]
        rules = [self.kalshi.markets_seen.get(m["ticker"], {}) for m in ms]
        rp = next((r.get("rules_primary") for r in rules if r.get("rules_primary")), None)
        rs = next((r.get("rules_secondary") for r in rules if r.get("rules_secondary")), None)
        e = self.kalshi.event(ev)
        ev_src = e.get("settlement_sources") or []
        if ser not in self.series_sources:
            self.series_sources[ser] = json.dumps(self.kalshi.series_meta(ser).get("settlement_sources") or [])
        names = [x.get("name", "") + " " + x.get("url", "") for x in ev_src + json.loads(self.series_sources[ser])]
        allc = ca.classify_settlement_source(rp, rs, *names)
        mkt = ca.classify_settlement_source(rp, rs)
        self.con.execute("""INSERT INTO l2_settlement_sources VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT (event_ticker) DO NOTHING""",
                         [ev, ser, cd, naive(now), allc["source_class"], allc["mentions_twc"], allc["mentions_nws"],
                          mkt["cli_code"], mkt["source_class"], json.dumps(ev_src), self.series_sources[ser],
                          rp, rs])
        self.sources_done.add(ev)
        log.info("settlement source %s: rules %s, event %s, CLI code %s", ev, mkt["source_class"],
                 [x.get("name") for x in ev_src], mkt["cli_code"])

    # ---------------------------------------------------------------- risk
    def _resting_of(self, ev: str) -> list[tuple]:
        return [(self.order_meta[o.order_id][1], o.side, self.order_meta[o.order_id][2], self.order_meta[o.order_id][3])
                for o in self.orders.values() if o.event_ticker == ev and o.status in ("resting", "pulled")
                and o.order_id in self.order_meta]

    def _event_wc(self, ev: str) -> tuple[int, int]:
        n = len(self.ev_tickers[ev])
        return ca.event_risk(self.positions.get(ev) or amm.Position(n), self._resting_of(ev))

    def _date_events(self, cd: dt.date) -> list[str]:
        return [e for e, d in self.ev_date.items() if d == cd and e in self.ev_tickers]

    def _others_wc(self, ev: str, cd: dt.date) -> int:
        return sum(self._event_wc(e)[1] for e in self._date_events(cd) if e != ev)

    def _risk(self, ev: str, cd: dt.date, trigger: str, now: dt.datetime) -> tuple[int, int, int]:
        held_wc, cons = self._event_wc(ev)
        port = sum(self._event_wc(e)[1] for e in self._date_events(cd))
        cap = self.acfg.max_event_loss_cents
        breach = held_wc > cap or cons > cap or port > self.portfolio_cap
        pos = self.positions.get(ev)
        self.con.execute("INSERT INTO l2_event_risk VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         [naive(now), self.run_id, ev, cd, trigger, held_wc, cons, port, len(self._resting_of(ev)),
                          json.dumps(pos.net_yes() if pos else []), breach])
        if breach:
            self._kill(cd, f"{ev} {trigger}: held {held_wc}c, conservative {cons}c, date portfolio {port}c "
                           f"(caps {cap}c / {self.portfolio_cap}c)", now)
        return held_wc, cons, port

    def _kill(self, cd: dt.date, reason: str, now: dt.datetime) -> None:
        self.killed.add(cd)
        self.con.execute("INSERT INTO l2_kill VALUES (?, ?, ?, ?)", [naive(now), self.run_id, cd, reason[:2000]])
        for o in [o for o in self.orders.values() if o.climate_date == cd and o.status in ("resting", "pulled")]:
            o.status = "withdrawn"
            self.con.execute("UPDATE l2_orders SET status = 'withdrawn' WHERE order_id = ?", [o.order_id])
            self.con.execute("INSERT INTO l2_order_events VALUES (?, ?, 'withdraw', ?)", [naive(now), o.order_id, "kill switch"])
            del self.orders[o.order_id]
        self._err("risk kill switch", reason)

    def _fill(self, o: mk.Order, ts: dt.datetime, trigger: str, ref: str, now: dt.datetime) -> None:
        super()._fill(o, ts, trigger, ref, now)
        if self.telemetry:
            self._safe(f"fill telemetry {o.order_id}", self._track_fill, o, ts, now)
        meta = self.order_meta.get(o.order_id)
        if meta is None:
            return
        ev, j, size, pc = meta
        n = len(self.ev_tickers[ev])
        self.positions[ev] = (self.positions.get(ev) or amm.Position(n)).add(j, o.side, size, pc)
        held_wc, cons, port = self._risk(ev, o.climate_date, "fill", now)
        log.info("risk %s after fill: held worst case %dc, conservative %dc, date portfolio %dc", ev, held_wc, cons, port)

    # ---------------------------------------------------------------- Component A at an anchor
    def _decide_event(self, ev: str, ser: str, cd: dt.date, h: int, anchor: dt.datetime, pred: Prediction,
                      now: dt.datetime) -> int:
        st = self.cfg.strategy
        self.decided.add((ev, h))
        ms = sorted([m for m in self.markets.values() if m["event_ticker"] == ev], key=ca.bracket_key)
        tickers = tuple(m["ticker"] for m in ms)
        latency = (now - anchor).total_seconds()
        late = pred.probs is not None and now - anchor > MAX_ENTRY_DELAY
        self.con.execute("INSERT INTO l2_predictions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         [naive(now), self.run_id, ser, ev, h, naive(anchor), self.cfg.model.name, pred.status, latency,
                          json.dumps(pred.probs) if pred.probs else None, json.dumps(pred.meta, default=str)[:20000]])
        status = pred.status if not late else f"late: prediction {latency:.0f}s after the anchor"
        probs = pred.probs if not late else None
        p = ca.normalised(probs, tickers) if probs else None
        known = self.ev_tickers.get(ev)
        block = None
        if probs is None:
            block = status
        elif p is None:
            block = "model probabilities incomplete or invalid for the event's brackets"
        elif known is not None and known != tickers:
            block = "bracket set changed since the event's first decision"
        elif cd in self.killed:
            block = "kill switch active for the climate date"
        view = ca.event_view(tickers, self.l2, self.book_ts, now, self.cfg.risk.max_book_age_seconds)
        plan = None
        if block is None:
            if known is None:
                self.ev_tickers[ev], self.ev_date[ev] = tickers, cd
                self.con.execute("INSERT INTO l2_event_state VALUES (?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                                 [ev, ser, cd, json.dumps(list(tickers)), naive(now)])
            held = self.positions.get(ev) or amm.Position(len(tickers))
            plan = ca.plan_event(p, view, held, self._resting_of(ev), self.acfg, self._others_wc(ev, cd),
                                 self.portfolio_cap)
        by_j: dict[int, list] = {}
        for q, size in (plan["chosen"] if plan else []):
            by_j.setdefault(q.bracket, []).append((q, size))
        n_orders = 0
        for j, m in enumerate(ms):
            t = m["ticker"]
            book = self.l2.get(t)
            pj = float(p[j]) if p is not None else (probs.get(t) if probs else None)
            qs = by_j.get(j, [])
            action = ("both" if len(qs) == 2 else {1: "yes_bid", -1: "no_bid"}[qs[0][0].side]) if qs else "none"
            if plan is None:
                reason = block
            elif not view.quotable[j]:
                reason = f"not quotable: {view.why[j]}"
            elif qs:
                reason = "; ".join(f"{'YES bid' if q.side == 1 else 'NO bid (YES offer)'} @ {q.price_cents}c edge "
                                   f"{q.edge:.4f} queue {q.queue:+d}" for q, _ in qs)
            else:
                reason = (f"no quote cleared min_edge {self.acfg.min_edge} inside the post-only band"
                          " or the caps")
            did = uuid.uuid4().hex[:16]
            r_j = float(plan["r"][j]) if plan else None
            c_j = float(plan["center"][j]) if plan else None
            h_j = float(plan["h"][j]) if plan else None
            self.con.execute("INSERT INTO l2_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                             "?, ?, ?, ?, ?)",
                             [did, self.run_id, naive(now), ser, ev, t, cd, h, naive(anchor), self.cfg.model.name, status,
                              latency, pj, book.yes_bid if book else None, book.yes_bid_qty if book else None,
                              book.yes_ask if book else None, book.yes_ask_qty if book else None, view.mid[j], action,
                              reason, None, r_j, c_j, h_j, bool(view.quotable[j]), len(qs)])
            for q, size in qs:
                n_orders += 1
                self._paper_quote(q, size, j, did, m, ev, cd, h, pj, view.mid[j], book, plan, now, st)
        if plan is not None:
            held_wc, cons, port = self._risk(ev, cd, "post", now)
            log.info("decision %s %02d:00 local: %s (%d markets, %d orders; held wc %dc, conservative %dc, date %dc)",
                     ev, h, status, len(ms), n_orders, held_wc, cons, port)
        else:
            log.info("decision %s %02d:00 local: %s (%d markets, no orders)", ev, h, block, len(ms))
        if self.telemetry:
            # the control decides at this same instant on this same view; it needs no prediction, only the timing
            skip = (pred.status if (pred.status or "").startswith("missed_anchor") else
                    f"late: {latency:.0f}s after the anchor" if now - anchor > MAX_ENTRY_DELAY else None)
            self._safe(f"dummy decision {ev}", self.dummy.decide, self.con, ev, ser, cd, h, anchor, ms, view, now, skip)
        return len(ms)

    def _paper_quote(self, q, size: int, j: int, did: str, m: dict, ev: str, cd: dt.date, h: int, pj: float,
              mid: Decimal | None, book: L2, plan: dict, now: dt.datetime, st) -> None:
        px = Decimal(int(q.price_cents)) / 100
        cost = ca.order_cost(q.side, q.price_cents)
        o = mk.Order(uuid.uuid4().hex[:16], m["ticker"], ev, cd, h, q.side, px, cost, float(pj),
                     mid if mid is not None else px, now, now + dt.timedelta(minutes=st.rest_minutes))
        qa = book.qty_at(q.side, px) if book else Decimal(0)
        pulled = mk.in_cancel_window(now, tuple(self.cfg.execution.cancel_window_minutes))
        o.status = "pulled" if pulled else "resting"
        self.orders[o.order_id] = o
        self.order_meta[o.order_id] = (ev, j, int(size), int(q.price_cents))
        action = "yes_bid" if q.side == 1 else "no_bid"
        self.con.execute("INSERT INTO l2_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, "
                         "?, ?, ?, ?, ?, ?, ?, ?)",
                         [o.order_id, did, o.ticker, ev, cd, h, o.side, o.post_yes_px, o.cost, o.p, o.mid0,
                          naive(o.posted_ts), naive(o.expires_ts), qa, o.status, j, int(size), int(q.price_cents),
                          float(q.edge), int(q.queue), float(plan["r"][j]), float(plan["h"][j]), q.route])
        self.con.execute("INSERT INTO l2_order_events VALUES (?, ?, 'post', ?)",
                         [naive(now), o.order_id, f"{action} @ {o.post_yes_px} x{size} queue_ahead {qa}"
                          + (" (pulled: cancel window)" if pulled else "")])
        log.info("paper post %s %s %s @ %s x%d p=%.4f r=%.4f edge=%.4f queue=%+d queue_ahead=%s", o.order_id, o.ticker,
                 action, o.post_yes_px, size, o.p, float(plan["r"][j]), q.edge, q.queue, qa)
        if self.telemetry:
            self._safe(f"depth {o.order_id}", self._depth, o, "post", now)

    # ---------------------------------------------------------------- reconciliation
    def reconcile(self, now: dt.datetime) -> list[dict]:
        out = []
        days = self.con.execute("""SELECT d.climate_date FROM l2_decisions d JOIN l2_markets m USING (ticker)
                                          LEFT JOIN l2_orders o ON o.decision_id = d.decision_id
                                   WHERE d.climate_date NOT IN (SELECT climate_date FROM l2_daily)
                                   GROUP BY 1 HAVING bool_and(m.result IS NOT NULL)
                                          AND bool_and(o.status IS NULL OR o.status IN ('filled', 'expired', 'withdrawn'))
                                """).fetchall()
        for (cd,) in days:
            try:
                out.append(self._reconcile_day(cd, now))
            except Exception as e:  # noqa: BLE001
                self._err(f"reconcile {cd}", e)
        if self.telemetry:
            self._safe("dummy reconcile", self.dummy.reconcile, self.con, now)
        return out

    def _reconcile_day(self, cd: dt.date, now: dt.datetime) -> dict:
        import pandas as pd

        from sports.analysis.dev_stats import maker_fills
        from sports.contracts import fees

        from .l2daemon import _f

        o = self.con.execute("""SELECT o.order_id, o.ticker, o.event_ticker, m.series, o.side, o.post_yes_px, o.cost, o.mid0,
                                       o.posted_ts, o.expires_ts, o.status, m.result, coalesce(o.contracts, 1) AS contracts
                                FROM l2_orders o JOIN l2_markets m USING (ticker) WHERE o.climate_date = ?""", [cd]).df()
        o["filled"] = o["status"] == "filled"
        o["net"] = [float(mk.settle_net(int(s), Decimal(str(c)), r)) for s, c, r in zip(o["side"], o["cost"], o["result"])]
        mo = self.con.execute("""SELECT k.horizon_s, avg(k.markout) FROM l2_markouts k JOIN l2_orders o USING (order_id)
                                 WHERE o.climate_date = ? GROUP BY 1""", [cd]).fetchall()
        mo = {int(h): (float(v) if v is not None else None) for h, v in mo}
        fills = o[o["filled"]]
        contracts = int(fills["contracts"].sum()) if len(fills) else 0
        net = float((fills["net"] * fills["contracts"]).sum()) if len(fills) else 0.0
        # realised per-event worst case of the final held position (from the store), and realised event P&L
        wc, ev_pnl = [], []
        held = self.con.execute("""SELECT o.event_ticker, s.tickers, o.bracket, o.side, coalesce(o.contracts, 1), o.price_cents
                                   FROM l2_orders o JOIN l2_event_state s USING (event_ticker)
                                   WHERE o.climate_date = ? AND o.status = 'filled' AND o.bracket IS NOT NULL""",
                                [cd]).fetchall()
        by_ev: dict = {}
        for ev, tk, j, side, size, pc in held:
            by_ev.setdefault(ev, (len(json.loads(tk)), []))[1].append((j, side, size, pc))
        for ev, (n, fl) in by_ev.items():
            wc.append(int(amm.worst_case_loss_cents(ca.held_from_fills(n, fl))))
        for _, g in fills.groupby("event_ticker"):
            ev_pnl.append(float((g["net"] * g["contracts"]).sum()))
        risk = self.con.execute("""SELECT max(conservative_wc_cents), count(*) FILTER (WHERE breach) FROM l2_event_risk
                                   WHERE climate_date = ?""", [cd]).fetchone()
        src = dict(self.con.execute("""SELECT source_class, count(*) FROM l2_settlement_sources WHERE climate_date = ?
                                       GROUP BY 1""", [cd]).fetchall())
        rec = {"climate_date": cd.isoformat(), "orders": len(o), "fills": int(o["filled"].sum()), "contracts": contracts,
               "fill_rate": float(o["filled"].mean()) if len(o) else None, "net_pnl": net,
               "net_per_fill": (net / contracts) if contracts else None, "markouts": mo,
               "worst_event_loss": (max(wc) / 100.0) if wc else 0.0,
               "worst_event_pnl": min(ev_pnl) if ev_pnl else None,
               "max_conservative_wc": (risk[0] / 100.0) if risk and risk[0] is not None else None,
               "cap_breaches": int(risk[1] or 0) if risk else 0, "kill_switch": cd in self.killed,
               "settlement_sources": src}
        c_rows: list | None = []
        for _, r in o.iterrows():
            a = aware(r["posted_ts"])
            try:
                cs = self.kalshi.candles_1m(r["series"], r["ticker"], int(a.timestamp()) - 60,
                                            int(aware(r["expires_ts"]).timestamp()) + 60)
            except Exception as e:  # noqa: BLE001
                self._err(f"candles {r['ticker']}", e)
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
        rz = self.cfg.realism
        rec["fill_rate_gate"] = (None if rec["fill_rate"] is None else
                                 abs(rec["fill_rate"] - rz.fill_rate_reference) * 100 <= rz.fill_rate_tolerance_pp)
        rec["edge_gate"] = (None if rec["net_per_fill"] is None or rec["sim_net_per_fill"] is None else
                            abs(rec["net_per_fill"] - rec["sim_net_per_fill"]) <= rz.edge_per_fill_tolerance_dollars)
        self.con.execute("INSERT OR REPLACE INTO l2_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                         "?, ?, ?)",
                         [cd, naive(now), rec["orders"], rec["fills"], contracts, rec["fill_rate"], net, rec["net_per_fill"],
                          mo.get(60), mo.get(300), mo.get(900), rec["sim_fills"], rec["sim_fill_rate"],
                          rec["sim_net_per_fill"], rec["fill_rate_gate"], rec["edge_gate"], rec["worst_event_loss"],
                          rec["worst_event_pnl"], rec["max_conservative_wc"], rec["cap_breaches"], rec["kill_switch"],
                          json.dumps(src), json.dumps(rec, default=str)])
        log.info("daily reconciliation %s", json.dumps(rec, default=str))
        return rec

    # ---------------------------------------------------------------- one cycle
    def _risk_summary(self, today: set) -> tuple[int, int]:
        ev_wc = [self._event_wc(e)[1] for e in self.ev_tickers if self.ev_date.get(e) in today]
        by_date: dict = {}
        for e in self.ev_tickers:
            d = self.ev_date.get(e)
            if d in today:
                by_date[d] = by_date.get(d, 0) + self._event_wc(e)[1]
        return (max(ev_wc) if ev_wc else 0), (max(by_date.values()) if by_date else 0)

    def _cycle(self) -> dict:
        t0 = time.time()
        now = self.now()
        self._cycle_err_keys = set()
        req0, rl0, err0 = self.kalshi.requests, self.kalshi.rate_limited, self.errors
        ne0, rc0 = self.kalshi.network_errors, self.kalshi.reconnects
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
        if self.telemetry:
            self._safe("markout sweep", self.tracker.sweep, self.con, self.now())
            self._safe("dummy markout sweep", self.dummy.tracker.sweep, self.con, self.now())
        if self._due(self.t_settle, now, pol.settlement_check_seconds):
            self.settlements(now)
            self.reconcile(now)
            try:
                if hasattr(self.predictor, "prune"):
                    self.predictor.prune(now=now)
            except Exception as e:  # noqa: BLE001
                self._err("prune_cache", e)
            self._forget_old_events(now)
            self.t_settle = now
        if self._due(self.t_checkpoint, now, CHECKPOINT_EVERY.total_seconds()):
            try:
                self.con.execute("CHECKPOINT")
            except Exception as e:  # noqa: BLE001
                self._err("checkpoint", e)
            self.t_checkpoint = now
        self.n_cycles += 1
        resting = sum(1 for o in self.orders.values() if o.status == "resting")
        pulled = sum(1 for o in self.orders.values() if o.status == "pulled")
        fills_total = self.con.execute("SELECT count(*) FROM l2_orders WHERE status = 'filled'").fetchone()[0]
        today = {m["climate_date"] for m in self.markets.values()}
        max_wc, port_wc = self._risk_summary(today)
        kill = bool(self.killed & today)
        secs = round(time.time() - t0, 2)
        n_err = self.errors - err0
        hb = {"ts": now.isoformat(), "run_id": self.run_id, "pid": os.getpid(), "cycle": self.n_cycles,
              "markets": len(self.markets), "books_polled": polled, "books_changed": changed, "levels_written": levels,
              "trades_new": trades_new, "decisions": decisions, "orders_resting": resting, "orders_pulled": pulled,
              "fills_total": fills_total, "requests": self.kalshi.requests - req0,
              "rate_limited": self.kalshi.rate_limited - rl0, "errors": n_err, "errors_total": self.errors,
              "network_errors": self.kalshi.network_errors - ne0, "reconnects": self.kalshi.reconnects - rc0,
              "circuit_open": self.kalshi.circuit_open, "max_event_wc_cents": max_wc, "portfolio_wc_cents": port_wc,
              "kill_switch": kill, "seconds": secs, "model": self.cfg.model.name,
              "model_status": self.predictor.status(), "paper_only": PAPER_ONLY, "recording": self.mode,
              "status": "ok" if n_err == 0 and not self.kalshi.circuit_open else "degraded"}
        if self.telemetry:  # heartbeat.json / log only: the l2_heartbeat table keeps its columns
            hb.update({"markouts_pending": len(self.tracker.pending), **self.dummy.stats(),
                       "dummy_fills_total": self.con.execute(
                           "SELECT count(*) FROM dummy_orders WHERE status = 'filled'").fetchone()[0],
                       "dummy_strategy": DUMMY_ID})
        self.con.execute("INSERT INTO l2_heartbeat VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         [naive(now), self.run_id, hb["cycle"], hb["markets"], polled, changed, levels, trades_new,
                          decisions, resting, pulled, fills_total, hb["requests"], hb["rate_limited"], hb["errors"],
                          secs, hb["model_status"], hb["status"], self.mode, hb["network_errors"], hb["reconnects"],
                          hb["circuit_open"], max_wc, port_wc, kill])
        if self.write_heartbeat_file:
            p = assert_challenger_path(self.cfg.storage.heartbeat, self.root)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(hb, indent=1))
            tmp.replace(p)
        log.info("heartbeat %s", json.dumps(hb))
        return hb

    def _forget_old_events(self, now: dt.datetime, keep_days: int = 3) -> None:
        cut = now.date() - dt.timedelta(days=keep_days)
        for ev in [e for e, d in self.ev_date.items() if d < cut]:
            for k in ("ev_tickers", "ev_date", "positions"):
                getattr(self, k).pop(ev, None)
        for oid in [k for k, v in self.order_meta.items() if v[0] not in self.ev_tickers and k not in self.orders]:
            del self.order_meta[oid]
        if self.telemetry:
            self.dummy.forget(now, keep_days)

    def final_checkpoint(self) -> None:
        with self.db():
            self.con.execute("FORCE CHECKPOINT")


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    fh = logging.handlers.RotatingFileHandler(log_path, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUPS)
    fh.setFormatter(fmt)
    root.addHandler(fh)
    se = logging.StreamHandler(sys.stderr)  # launchd's stderr file: warnings and crashes only
    se.setLevel(logging.WARNING)
    se.setFormatter(fmt)
    root.addHandler(se)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sports.shadow.compa_daemon", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIG_PATH))
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--max-cycles", type=int, default=None)
    a = ap.parse_args(argv)
    import warnings

    import pandas as pd

    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)  # feature-frame fragmentation noise
    cfg, sha = load_challenger(a.config)
    root = data_root()
    setup_logging(assert_challenger_path(cfg.storage.log, root))
    try:
        lock = acquire_lock(assert_challenger_path(cfg.storage.lock, root))
    except AlreadyRunning as e:
        log.error("%s", e)
        return 3
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda *_: stop.set())
    d = CompAShadowDaemon(cfg=cfg, config_sha256=sha, root=root)
    log.info("challenger shadow start: run %s pid %s config sha256 %s model %s (%s); execution Component A "
             "(event cap %dc, portfolio %dc); series %s; paper only %s; data root %s; db %s",
             d.run_id, os.getpid(), sha, cfg.model.name, d.predictor.status(), cfg.strategy.amm.max_event_loss_cents,
             cfg.strategy.amm.portfolio_cap_cents, ",".join(d.series), PAPER_ONLY, root, d.db_path)
    n = 0
    try:
        while not stop.is_set():
            t0 = time.time()
            try:
                d.cycle()
            except Exception as e:  # noqa: BLE001 - the recorder must survive anything transient
                log.exception("cycle failed")
                with contextlib.suppress(Exception), d.db():
                    d._err("cycle", e)
            n += 1
            if a.once or (a.max_cycles is not None and n >= a.max_cycles):
                break
            stop.wait(max(1.0, cfg.polling.cycle_seconds - (time.time() - t0)))
    finally:
        d.close()
        with contextlib.suppress(Exception):
            d.final_checkpoint()
        lock.close()
        log.info("challenger shadow stopped after %d cycles", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
