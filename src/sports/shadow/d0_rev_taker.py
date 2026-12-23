"""WS-fed L2 book-walk IOC taker sizer and policy for d0_00z_rev (h5_stack). PAPER ONLY.

Implements the pre-registered policy in research/HOLDOUT_PREREG.md section 4, with the sizing arithmetic of
research/eval_oct_dec_edge_levers.py / research/sim_d0_rev_policy.py, applied to the live displayed book
instead of the averaged slippage curves:
* Candidates: 20-80c two-sided quotes, model_ev > 0 after the taker fee, abs_edge >= tier (8c primary,
  10c secondary); first qualifying signal per market_ticker.
* Morning-only station-local entry hours: 06h+10h (primary) or 06h-only (secondary); 14h/17h blocked.
* Edge-tiered sweep: largest N <= 200 such that the marginal contract price + taker fee <= win prob - 3c.
* Quarter-Kelly stake on the 1-lot cost at the touch; per-city cap 5%, per-day cap 25% of a fixed bankroll.
* IOC: walk displayed depth, accept partial fills, cancel the remainder; record VWAP and fees.

Books come from the WS orderbook feed (YES bids / NO bids), so no REST book polling is needed. The
AdaptiveRateLimiter paces any remaining metadata REST calls at <= 4 req/s and halves the pace for 120 s
after an HTTP 429.

There is NO order-entry code in this module. Every order intent is a PaperOrder, and any attempt to run
with paper_only=False raises LiveExecutionRefused.
"""
from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

PAPER_ONLY_HARD_GUARD = True  # module-level constant; live execution is not implemented in this release

ALLOWED_HOUR_MODES = {"06h_10h": (6, 10), "06h_only": (6,)}
BLOCKED_HOURS = (14, 17)


class LiveExecutionRefused(RuntimeError):
    """Raised whenever anything asks this engine to trade with real capital."""


def kalshi_taker_fee_1lot(price: float) -> float:
    """Per-contract taker fee in dollars: ceil-to-cent of 0.07*P*(1-P) (1-lot convention, conservative)."""
    raw = 0.07 * price * (1.0 - price)
    return math.ceil(round(raw * 100.0, 9)) / 100.0


# ---------------------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TakerPolicyConfig:
    stations: tuple[str, ...]
    hour_mode: str = "06h_10h"
    edge_tier: float = 0.08
    buffer: float = 0.03
    kelly_fraction: float = 0.25
    city_cap_frac: float = 0.05
    day_cap_frac: float = 0.25
    bankroll_usd: float = 5000.0
    max_contracts: int = 200
    price_min: float = 0.20
    price_max: float = 0.80
    paper_only: bool = True

    @property
    def entry_hours(self) -> tuple[int, ...]:
        return ALLOWED_HOUR_MODES[self.hour_mode]

    def validate(self) -> "TakerPolicyConfig":
        if self.paper_only is not True:
            raise LiveExecutionRefused("paper_only must be true: this engine has no live order entry")
        if self.hour_mode not in ALLOWED_HOUR_MODES:
            raise ValueError(f"hour_mode must be one of {sorted(ALLOWED_HOUR_MODES)}")
        if len(self.stations) != 24 or len(set(self.stations)) != 24:
            raise ValueError("universe must be the 24 KXHIGH stations")
        if not (0 < self.kelly_fraction <= 1 and 0 < self.city_cap_frac <= self.day_cap_frac <= 1):
            raise ValueError("invalid sizing fractions")
        if self.edge_tier not in (0.08, 0.10):
            raise ValueError("edge_tier must be a pre-registered tier (0.08 or 0.10)")
        return self


def load_policy_config(path: Path | str) -> TakerPolicyConfig:
    d = json.loads(Path(path).read_text())
    if d.get("paper_only") is not True:
        raise LiveExecutionRefused("config paper_only must be true")
    p = d["policy"]
    cfg = TakerPolicyConfig(
        stations=tuple(d["universe"]["stations"]),
        hour_mode=p["hour_mode"],
        edge_tier=float(p["edge_tier"]),
        buffer=float(p["buffer"]),
        kelly_fraction=float(p["kelly_fraction"]),
        city_cap_frac=float(p["city_cap_frac"]),
        day_cap_frac=float(p["day_cap_frac"]),
        bankroll_usd=float(p["bankroll_usd"]),
        max_contracts=int(p.get("max_contracts", 200)),
        price_min=float(p.get("price_min", 0.20)),
        price_max=float(p.get("price_max", 0.80)),
        paper_only=True,
    )
    return cfg.validate()


def entry_hour_allowed(local_hour: int, hour_mode: str = "06h_10h") -> bool:
    if hour_mode not in ALLOWED_HOUR_MODES:
        raise ValueError(f"hour_mode must be one of {sorted(ALLOWED_HOUR_MODES)}")
    return int(local_hour) in ALLOWED_HOUR_MODES[hour_mode]


# ---------------------------------------------------------------------------------------------------
# WS L2 book
# ---------------------------------------------------------------------------------------------------

def _norm_levels(levels) -> dict[float, float]:
    """Accept {price: qty} mappings or [[price, qty], ...] lists; prices in dollars (cents if > 1)."""
    out: dict[float, float] = {}
    if levels is None:
        return out
    items = levels.items() if isinstance(levels, Mapping) else levels
    for p, q in items:
        pf, qf = float(p), float(q)
        if pf > 1.0:
            pf = pf / 100.0
        pf = round(pf, 4)
        if qf > 0 and 0.0 < pf < 1.0:
            out[pf] = out.get(pf, 0.0) + qf
    return out


@dataclass
class WSL2Book:
    """Kalshi WS book: resting YES bids and NO bids. A NO bid at q is a YES ask at 1 - q."""
    ticker: str
    yes_bids: dict[float, float] = field(default_factory=dict)
    no_bids: dict[float, float] = field(default_factory=dict)
    valid: bool = True

    @classmethod
    def from_ws(cls, ticker: str, yes_bids, no_bids, valid: bool = True) -> "WSL2Book":
        return cls(ticker, _norm_levels(yes_bids), _norm_levels(no_bids), valid)

    @classmethod
    def from_snapshot_msg(cls, msg: dict) -> "WSL2Book":
        yes = msg.get("yes_dollars_fp", msg.get("yes_dollars", msg.get("yes")))
        no = msg.get("no_dollars_fp", msg.get("no_dollars", msg.get("no")))
        if yes is None and msg.get("yes") is None and "yes" in msg:
            yes = []
        return cls(msg.get("market_ticker", ""), _norm_levels(yes), _norm_levels(no), True)

    def apply_delta(self, side: str, price: float, delta: float) -> None:
        book = self.yes_bids if side == "yes" else self.no_bids
        p = round(float(price) / 100.0 if float(price) > 1.0 else float(price), 4)
        nq = book.get(p, 0.0) + float(delta)
        if nq <= 1e-9:
            book.pop(p, None)
        else:
            book[p] = nq

    def best_yes_bid(self) -> float | None:
        return max(self.yes_bids) if self.yes_bids else None

    def best_yes_ask(self) -> float | None:
        return round(1.0 - max(self.no_bids), 4) if self.no_bids else None

    def asks_for(self, side: str) -> list[tuple[float, float]]:
        """Ask ladder (price ascending, qty) for buying 'yes' or 'no'."""
        if side == "yes":
            opp = self.no_bids
        elif side == "no":
            opp = self.yes_bids
        else:
            raise ValueError("side must be 'yes' or 'no'")
        return sorted((round(1.0 - p, 4), q) for p, q in opp.items())


@dataclass(frozen=True)
class BookWalk:
    requested: int
    filled: int
    cost: float
    vwap: float | None
    levels: tuple[tuple[float, int], ...]

    @property
    def partial(self) -> bool:
        return self.filled < self.requested


def walk_book(asks: Sequence[tuple[float, float]], qty: int, limit: float | None = None) -> BookWalk:
    """IOC buy of qty contracts against the displayed ask ladder; never past limit; partial fills allowed."""
    left, cost, used = int(qty), 0.0, []
    for price, avail in asks:
        if left <= 0:
            break
        if limit is not None and price > limit + 1e-12:
            break
        take = min(left, int(math.floor(avail + 1e-9)))
        if take <= 0:
            continue
        cost += price * take
        used.append((price, take))
        left -= take
    filled = int(qty) - left
    return BookWalk(int(qty), filled, cost, (cost / filled) if filled else None, tuple(used))


def marginal_prices(asks: Sequence[tuple[float, float]], n_max: int) -> list[float]:
    """Price of the k-th contract (1-indexed) for k = 1..min(n_max, displayed depth)."""
    out: list[float] = []
    for price, avail in asks:
        for _ in range(int(math.floor(avail + 1e-9))):
            if len(out) >= n_max:
                return out
            out.append(price)
    return out


# ---------------------------------------------------------------------------------------------------
# Candidate selection and sizing
# ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Candidate:
    side: str            # 'yes' or 'no'
    price: float         # executable touch price for the side
    fee: float
    model_ev: float
    abs_edge: float
    win_prob: float
    qualifies: bool
    reason: str


def evaluate_candidate(p_model: float, book: WSL2Book, cfg: TakerPolicyConfig, local_hour: int) -> Candidate:
    yb, ya = book.best_yes_bid(), book.best_yes_ask()
    if not entry_hour_allowed(local_hour, cfg.hour_mode):
        return Candidate("", math.nan, math.nan, math.nan, math.nan, math.nan, False, "hour_blocked")
    if not book.valid or yb is None or ya is None or not (ya > yb):
        return Candidate("", math.nan, math.nan, math.nan, math.nan, math.nan, False, "no_two_sided_book")
    q = 0.5 * (yb + ya)  # raw mid, the market probability used by research (p_market)
    if not (cfg.price_min <= q <= cfg.price_max):
        return Candidate("", math.nan, math.nan, math.nan, math.nan, math.nan, False, "outside_20_80c")
    ask_yes, ask_no = ya, round(1.0 - yb, 4)
    fee_yes, fee_no = kalshi_taker_fee_1lot(ask_yes), kalshi_taker_fee_1lot(ask_no)
    ev_yes = p_model - ask_yes - fee_yes
    ev_no = (1.0 - p_model) - ask_no - fee_no
    buy_yes = ev_yes >= ev_no
    side = "yes" if buy_yes else "no"
    ev = ev_yes if buy_yes else ev_no
    price = ask_yes if buy_yes else ask_no
    fee = fee_yes if buy_yes else fee_no
    pw = p_model if buy_yes else 1.0 - p_model
    abs_edge = abs(p_model - q)
    if not ev > 0.0:
        return Candidate(side, price, fee, ev, abs_edge, pw, False, "model_ev_not_positive")
    if abs_edge < cfg.edge_tier - 1e-12:
        return Candidate(side, price, fee, ev, abs_edge, pw, False, "below_edge_tier")
    return Candidate(side, price, fee, ev, abs_edge, pw, True, "ok")


@dataclass
class PaperOrder:
    ticker: str
    station_id: str
    climate_date: str
    side: str
    requested: int
    filled: int
    vwap: float | None
    fee_per_contract: float
    stake_usd: float
    limit_price: float | None
    levels: tuple[tuple[float, int], ...]
    tier_nmax: int
    budget_usd: float
    paper_only: bool = True
    time_in_force: str = "IOC"


@dataclass
class DayLedger:
    """Fixed (non-compounding) bankroll deployment accounting for one climate date."""
    bankroll_usd: float
    city_cap_frac: float
    day_cap_frac: float
    deployed_day: float = 0.0
    deployed_city: dict[str, float] = field(default_factory=dict)
    seen_markets: set[str] = field(default_factory=set)

    def city_left(self, station: str) -> float:
        return self.city_cap_frac * self.bankroll_usd - self.deployed_city.get(station, 0.0)

    def day_left(self) -> float:
        return self.day_cap_frac * self.bankroll_usd - self.deployed_day

    def deploy(self, station: str, stake: float) -> None:
        self.deployed_day += stake
        self.deployed_city[station] = self.deployed_city.get(station, 0.0) + stake


def tier_nmax(asks: Sequence[tuple[float, float]], win_prob: float, buffer: float, max_contracts: int = 200) -> int:
    marg = marginal_prices(asks, max_contracts)
    nmax = 0
    for n in range(1, len(marg) + 1):
        mp = marg[n - 1]
        if mp + kalshi_taker_fee_1lot(mp) <= win_prob - buffer + 1e-9:
            nmax = n
        else:
            break
    return nmax


def size_and_walk(ticker: str, station_id: str, climate_date: str, cand: Candidate, book: WSL2Book,
                  ledger: DayLedger, cfg: TakerPolicyConfig) -> PaperOrder | None:
    asks = book.asks_for(cand.side)
    nmax = tier_nmax(asks, cand.win_prob, cfg.buffer, cfg.max_contracts)
    if nmax <= 0:
        return None
    c1 = cand.price + cand.fee
    f_kelly = max(0.0, (cand.win_prob - c1) / max(1e-9, 1.0 - c1))
    k_stake = cfg.kelly_fraction * f_kelly * ledger.bankroll_usd
    budget = min(k_stake, ledger.city_left(station_id), ledger.day_left())
    if budget <= 0:
        return None
    n = 0
    for k in range(1, nmax + 1):
        w = walk_book(asks, k)
        cst = w.filled * (w.vwap + kalshi_taker_fee_1lot(w.vwap))
        if cst <= budget + 1e-12:
            n = k
        else:
            break
    if n <= 0:
        return None
    limit = marginal_prices(asks, n)[-1]
    fill = walk_book(asks, n, limit=limit)  # IOC with a limit at the n-th contract's price
    fee = kalshi_taker_fee_1lot(fill.vwap) if fill.filled else 0.0
    stake = fill.filled * ((fill.vwap or 0.0) + fee)
    ledger.deploy(station_id, stake)
    return PaperOrder(ticker, station_id, climate_date, cand.side, n, fill.filled, fill.vwap, fee, stake, limit,
                      fill.levels, nmax, budget, paper_only=True)


class D0RevPaperEngine:
    """Paper-only decision engine. Consumes WS L2 books; never submits orders anywhere."""

    def __init__(self, cfg: TakerPolicyConfig, paper_only: bool = True):
        if paper_only is not True or cfg.paper_only is not True or not PAPER_ONLY_HARD_GUARD:
            raise LiveExecutionRefused("d0_00z_rev engine is paper-only; live execution is not implemented")
        self.cfg = cfg.validate()
        self.paper_only = True
        self.ledgers: dict[str, DayLedger] = {}

    def ledger(self, climate_date: str) -> DayLedger:
        if climate_date not in self.ledgers:
            self.ledgers[climate_date] = DayLedger(self.cfg.bankroll_usd, self.cfg.city_cap_frac, self.cfg.day_cap_frac)
        return self.ledgers[climate_date]

    def on_signal(self, ticker: str, station_id: str, climate_date: str, local_hour: int, p_model: float,
                  book: WSL2Book) -> tuple[PaperOrder | None, str]:
        if station_id not in self.cfg.stations:
            return None, "station_not_in_universe"
        if not entry_hour_allowed(local_hour, self.cfg.hour_mode):
            return None, "hour_blocked"
        led = self.ledger(climate_date)
        if ticker in led.seen_markets:
            return None, "already_traded_market"
        cand = evaluate_candidate(p_model, book, self.cfg, local_hour)
        if not cand.qualifies:
            return None, cand.reason
        led.seen_markets.add(ticker)  # first qualifying signal per market_ticker
        order = size_and_walk(ticker, station_id, climate_date, cand, book, led, self.cfg)
        return order, ("paper_order" if order is not None else "zero_size")

    def submit_live(self, *args, **kwargs):
        raise LiveExecutionRefused("live order submission is not implemented; paper_only=True is enforced")

    def execute(self, order: PaperOrder, live: bool = False) -> PaperOrder:
        if live or not self.paper_only or order.paper_only is not True:
            raise LiveExecutionRefused("refusing live execution")
        return order  # paper fill already simulated by the book walk


# ---------------------------------------------------------------------------------------------------
# Adaptive REST pacing for metadata calls
# ---------------------------------------------------------------------------------------------------

class AdaptiveRateLimiter:
    """<= max_rps pacing; on HTTP 429 the pace is halved for backoff_s seconds (gap doubled)."""

    def __init__(self, max_rps: float = 4.0, backoff_s: float = 120.0,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        if not (0 < max_rps <= 4.0):
            raise ValueError("max_rps must be in (0, 4]")
        self.base_gap = 1.0 / max_rps
        self.backoff_s = float(backoff_s)
        self.clock, self.sleep = clock, sleep
        self._next_ok = -math.inf
        self._slow_until = -math.inf
        self._lock = threading.Lock()
        self.n_429 = 0

    def on_429(self) -> None:
        with self._lock:
            self.n_429 += 1
            self._slow_until = self.clock() + self.backoff_s

    def current_gap(self) -> float:
        return self.base_gap * 2.0 if self.clock() < self._slow_until else self.base_gap

    def in_backoff(self) -> bool:
        return self.clock() < self._slow_until

    def acquire(self) -> float:
        """Block until the next request slot; returns the waited seconds."""
        with self._lock:
            now = self.clock()
            wait = max(0.0, self._next_ok - now)
            start = now + wait
            self._next_ok = start + self.current_gap()
        if wait > 0:
            self.sleep(wait)
        return wait
