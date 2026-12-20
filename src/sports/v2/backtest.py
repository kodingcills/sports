"""Challenger v2 development backtest (frozen M3 development predictions; development dates and cities only).

Inputs (read-only; never a holdout artifact):

* ``data/diagnosis/m3_dev_fixed25m_eval.parquet`` -- the frozen M3 development out-of-fold predictions (fixed
  clock 06/10/14/17 local, 25-min observation lag; climate dates 2025-05-16 .. 2026-08-20; 5 cities; 9,161
  event snapshots x 6 brackets), the same frame the M3 diagnosis and Challenger v1.1 scored.
* ``data/diagnosis/m3_dev_candles_1m.parquet`` -- 1-minute candles of those markets.
* ``data/sports.duckdb`` (``read_only=True``) -- SPECI observation times and NWS DSM / CLI issuance times for the
  five development stations up to the development cutoff (2026-08-21 04:00 UTC), for the toxicity schedule.

Execution model (identical to the M3 maker rule unless a v2 component changes it): one decision per event
snapshot at the anchor, orders rest 60 minutes, fill only on a strictly better 1-minute print (touching never
fills), prints inside a pull window are ignored (the order is pulled and re-posted at the same price), maker
fee 0, filled contracts held to settlement. With no v2 component switched on the simulator reproduces the M3
maker ex-17:00 row exactly ($433.50, 11,056 fills of 20,987 orders).

Components:

* ``A`` -- logit AMM: softmax reservation prices with multinomial-Jacobian inventory skew, variance-scaled
  half-spread, two-sided quotes up to one tick inside / three ticks behind the touch, exposure caps.
* ``B`` -- simplex: passive mispricing skew from the KL projection of the book mids + synthetic-side router.
* ``C`` -- toxicity: the v2 pull schedule (METAR :51:00-:58:59, synoptic, SPECI, DSM / CLI), a walk-forward
  adverse-selection premium per local hour and walk-forward markout gating per (local hour, price zone),
  with the 17:00 anchor re-admitted under the gate.

    SPORTS_DATA_DIR=<checkout>/data PYTHONPATH=src python -m sports.v2.backtest --out reports/challenger-v2-dev.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import amm, guard, schedule, simplex
from .config import (DEV_DATA_CUTOFF_UTC, DEV_END, DEV_START, DEV_STATIONS, SERIES_STATION, TRIALS_BEFORE_V2,
                     AMMConfig, ToxicityConfig, V2Config)

# the research store and the frozen M3 development frames; set SPORTS_DATA_DIR to read them from another checkout
ROOT_DATA = Path(os.environ.get("SPORTS_DATA_DIR", Path(__file__).resolve().parents[3] / "data"))
EVAL_PARQUET = ROOT_DATA / "diagnosis" / "m3_dev_fixed25m_eval.parquet"
CANDLES_PARQUET = ROOT_DATA / "diagnosis" / "m3_dev_candles_1m.parquet"
STORE = ROOT_DATA / "sports.duckdb"
PCOL = "p_hybrid_stack"
THETA = 0.02
EX17 = (6, 10, 14)
SEED = 20261220
M3_VAR_SR = 0.03803  # cross-trial variance of the daily Sharpe recorded by Milestone 3
ZONES = ("tails <10c / >90c", "shoulders 10-20c / 80-90c", "middle 20-80c")


def zone_of(pm: float) -> str:
    d = min(pm, 1 - pm)
    if d < 0.10:
        return ZONES[0]
    if d < 0.20:
        return ZONES[1]
    return ZONES[2]


# ---------------------------------------------------------------- loading (guarded)
def load_frames(eval_path: Path = EVAL_PARQUET, candles_path: Path = CANDLES_PARQUET) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = pd.read_parquet(guard.assert_not_holdout_path(eval_path))
    guard.assert_frame_dates(f, name="M3 dev eval frame")
    guard.assert_frame_cities(f, name="M3 dev eval frame")
    f["climate_date"] = pd.to_datetime(f["climate_date"]).dt.date
    f["as_of_ts"] = pd.to_datetime(f["as_of_ts"])
    f = f.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)
    c1 = pd.read_parquet(guard.assert_not_holdout_path(candles_path))
    guard.assert_frame_ts(c1, "available_at_ts", "1-min candles")
    guard.assert_frame_ts(c1, "end_period_ts", "1-min candles")
    known = set(f["market_ticker"].unique())
    if set(c1["market_ticker"].unique()) - known:
        raise guard.DevGuardViolation("1-min candles hold non-development markets")
    c1["end_period_ts"] = pd.to_datetime(c1["end_period_ts"])
    return f, c1


def load_event_windows(store: Path = STORE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SPECI observation times and NWS DSM / CLI issuance times (development stations, <= dev cutoff)."""
    con = guard.open_store_read_only(store)
    st = ", ".join(f"'{s}'" for s in DEV_STATIONS)
    lo = (pd.Timestamp(DEV_START) - pd.Timedelta(days=2)).to_pydatetime()
    cut = DEV_DATA_CUTOFF_UTC
    speci = con.execute(f"""SELECT station_id, obs_ts FROM asos_observations
                            WHERE report_kind = 'SPECI' AND station_id IN ({st}) AND obs_ts >= ? AND obs_ts <= ?""",
                        [lo, cut]).df()
    dsm = con.execute(f"""SELECT station_id, issued_at_ts, 'dsm' AS kind FROM dsm_reports
                          WHERE station_id IN ({st}) AND summary_date <= ? AND issued_at_ts >= ? AND issued_at_ts <= ?""",
                      [DEV_END, lo, cut]).df()
    cli = con.execute(f"""SELECT station_id, issued_at_ts, 'cli' AS kind FROM cli_reports
                          WHERE station_id IN ({st}) AND summary_date <= ? AND issued_at_ts >= ? AND issued_at_ts <= ?""",
                      [DEV_END, lo, cut]).df()
    con.close()
    for df, col in ((speci, "obs_ts"), (dsm, "issued_at_ts"), (cli, "issued_at_ts")):
        guard.assert_frame_ts(df, col, col)
    return speci, pd.concat([dsm, cli], ignore_index=True)


# ---------------------------------------------------------------- fill windows
def fill_extremes(f: pd.DataFrame, c1: pd.DataFrame, tox: ToxicityConfig | None, windows: pd.DataFrame | None,
                  window_min: int = 60) -> pd.DataFrame:
    """Per market snapshot: lowest / highest print outside pull windows in (as_of, as_of + window], and the
    touch at the end of the window. ``tox is None`` = the M3 simulator's pull set (candle end minutes 52-56)."""
    import duckdb

    con = duckdb.connect(":memory:")
    st = f["market_ticker"].map(lambda t: SERIES_STATION[guard.series_of(t)])
    o = pd.DataFrame({"snapshot_id": f["snapshot_id"].to_numpy(), "market_ticker": f["market_ticker"].to_numpy(),
                      "station_id": st.to_numpy(), "as_of_ts": f["as_of_ts"].to_numpy()})
    mk = o.drop_duplicates("market_ticker")[["market_ticker", "station_id"]]
    c = c1[["market_ticker", "end_period_ts", "price_low", "price_high", "bid_close", "ask_close"]]
    con.register("o", o)
    con.register("c0", c)
    con.register("mk", mk)
    clock = schedule.candle_pull_sql(tox, "c.end_period_ts")
    con.execute(f"""CREATE TEMP TABLE c AS SELECT c.*, mk.station_id, ({clock}) AS pulled
                    FROM c0 c JOIN mk USING (market_ticker)""")
    if windows is not None and len(windows):
        w = windows[["station_id", "start", "end"]].copy()
        con.register("w", w)
        con.execute("""UPDATE c SET pulled = TRUE WHERE rowid IN (
                         SELECT c.rowid FROM c JOIN w ON c.station_id = w.station_id
                           AND c.end_period_ts > w.start AND c.end_period_ts <= w."end" + INTERVAL 1 MINUTE)""")
    r = con.execute(f"""
        SELECT o.snapshot_id,
               min(c.price_low) FILTER (WHERE NOT c.pulled) AS lo,
               max(c.price_high) FILTER (WHERE NOT c.pulled) AS hi,
               arg_max(c.bid_close, c.end_period_ts) AS bid_end, arg_max(c.ask_close, c.end_period_ts) AS ask_end,
               count(*) FILTER (WHERE c.pulled) AS n_pulled
        FROM o LEFT JOIN c ON c.market_ticker = o.market_ticker AND c.end_period_ts > o.as_of_ts
                          AND c.end_period_ts <= o.as_of_ts + INTERVAL {int(window_min)} MINUTE
        GROUP BY o.snapshot_id""").df()
    pulled_total = con.execute("SELECT count(*) FILTER (WHERE pulled), count(*) FROM c").fetchone()
    con.close()
    r = r.set_index("snapshot_id").reindex(f["snapshot_id"].to_numpy())
    r.attrs["pulled_candles"] = int(pulled_total[0])
    r.attrs["candles"] = int(pulled_total[1])
    return r


# ---------------------------------------------------------------- walk-forward toxicity statistics
class WalkForward:
    """Per-date aggregates of posted / filled orders, queried with an embargo and a lookback."""

    def __init__(self, tox: ToxicityConfig):
        self.tox = tox
        self.by_date: dict = defaultdict(lambda: defaultdict(lambda: np.zeros(4)))  # date -> bucket -> [np, se, nf, sn]
        self.queue: dict = defaultdict(lambda: defaultdict(lambda: np.zeros(2)))     # date -> queue -> [posted, filled]

    def add(self, d, hour, zone, edge_posted, filled, net, queue):
        a = self.by_date[d][(hour, zone)]
        a[0] += 1
        a[1] += edge_posted
        if filled:
            a[2] += 1
            a[3] += net
        q = self.queue[d][max(-3, min(1, queue))]
        q[0] += 1
        q[1] += 1 if filled else 0

    def _window(self, d):
        hi = d.toordinal() - self.tox.gate_embargo_days
        lo = hi - self.tox.gate_lookback_days
        return [x for x in self.by_date if lo < x.toordinal() <= hi]

    def stats(self, d) -> tuple[dict, dict, dict]:
        """(gate: (hour, zone) -> bool, premium: hour -> dollars, fill table: queue -> prob)."""
        days = self._window(d)
        agg: dict = defaultdict(lambda: np.zeros(4))
        qa: dict = defaultdict(lambda: np.zeros(2))
        for x in days:
            for k, v in self.by_date[x].items():
                agg[k] += v
            for k, v in self.queue[x].items():
                qa[k] += v
        gate, prem_h = {}, defaultdict(lambda: np.zeros(4))
        for (h, z), v in agg.items():
            prem_h[h] += v
            if v[2] >= self.tox.gate_min_fills:
                gate[(h, z)] = (v[3] / v[2]) * 100 < self.tox.gate_threshold_cents
        prem = {}
        for h, v in prem_h.items():
            if v[2] >= self.tox.gate_min_fills and v[0] > 0:
                as_ = v[1] / v[0] - v[3] / v[2]
                prem[h] = max(0.0, as_) * self.tox.premium_weight
        tot = sum(v[0] for v in qa.values())
        table = None
        if tot >= 500:
            table = {}
            for k in (1, 0, -1, -2, -3):
                v = qa.get(k)
                table[k] = float(v[1] / v[0]) if v is not None and v[0] >= 50 else amm.DEFAULT_FILL_PRIOR[k]
        return gate, prem, table


# ---------------------------------------------------------------- simulation
def amm_config(components: frozenset, base: AMMConfig, sub: dict | None = None) -> AMMConfig:
    sub = sub or {}
    if "A" in components:
        cfg = base
    else:  # the M3 rule: directional, join the touch, theta = 0.02, no caps, no inventory skew
        cfg = dataclasses.replace(base, use_jacobian=False, improve_ticks=0, max_depth_ticks=0, two_sided=False,
                                  half_spread_base=THETA, half_spread_var=0.0, min_edge=THETA,
                                  max_bracket_contracts=10**6, max_event_loss_cents=10**9)
    b_on = "B" in components
    cfg = dataclasses.replace(cfg, use_simplex_skew=b_on and sub.get("skew", True),
                              use_router=b_on and sub.get("router", True))
    if "A" in components and sub.get("jacobian") is False:
        cfg = dataclasses.replace(cfg, use_jacobian=False)
    return cfg


def simulate(f: pd.DataFrame, ex_m3: pd.DataFrame, ex_v2: pd.DataFrame, components, cfg: V2Config,
             sub: dict | None = None, sizer=None, portfolio=None) -> pd.DataFrame:
    """Every posted order (incl. gated shadow orders) with its fill and settlement outcome.

    ``sizer`` (component A only): ``sizer(quotes, p, held, acfg, other_events_wc, portfolio_cap) -> [(quote, size)]``
    replaces the unit-size ``amm.select_orders``; the realised-fill cap check below still applies.

    ``portfolio`` (component A only, a ``portfolio.PortfolioCapConfig``): adds the daily / regional / gross caps of
    ``sports.v2.portfolio`` to the admission (same climate date, other events' still-resting orders included) and
    checks them again on the realised positions after every event snapshot. ``None`` = unchanged behaviour."""
    sub = sub or {}
    comps = frozenset(components)
    acfg = amm_config(comps, cfg.amm, sub)
    tox = cfg.tox
    c_on = "C" in comps
    hours = (tuple(sub.get("hours", tox.hours)) if c_on else EX17)
    gating = c_on and tox.regime_gating and sub.get("gating", True)
    premium_on = c_on and tox.toxicity_premium and sub.get("premium", True)
    ex = ex_v2 if (c_on and sub.get("schedule", True)) else ex_m3
    raw_res = "A" not in comps
    lo_arr, hi_arr = ex["lo"].to_numpy(dtype="float64"), ex["hi"].to_numpy(dtype="float64")
    be, ae = ex["bid_end"].to_numpy(dtype="float64"), ex["ask_end"].to_numpy(dtype="float64")

    g = f[f["local_hour"].isin(hours)]
    g = g.sort_values(["climate_date", "as_of_ts", "event_ticker", "bracket_order"], kind="mergesort")
    wf = WalkForward(tox)
    held: dict = {}
    rest: dict = {}
    rows = []
    cur_date, gate, prem, table = None, {}, {}, None
    pending_wf: list = []
    for (d, ts, ev), e in g.groupby(["climate_date", "as_of_ts", "event_ticker"], sort=False):
        if d != cur_date:
            for args in pending_wf:
                wf.add(*args)
            pending_wf = []
            cur_date = d
            if c_on:
                gate, prem, table = wf.stats(d)
        idx = e.index.to_numpy()
        n = len(e)
        p = e[PCOL].to_numpy(dtype="float64")
        if not raw_res:
            p = p / p.sum()
        bb = np.rint(e["yes_bid"].to_numpy(dtype="float64") * 100).astype(int)
        ba = np.rint(e["yes_ask"].to_numpy(dtype="float64") * 100).astype(int)
        quotable = (e["two_sided"].fillna(False).to_numpy(dtype=bool) & e["quote_fresh"].fillna(False).to_numpy(dtype=bool)
                    & np.isfinite(p))
        hour = int(e["local_hour"].iloc[0])
        pos = held.get(ev) or amm.Position(n)
        premium = prem.get(hour, 0.0) if premium_on else 0.0
        if raw_res:
            qe = _quote_raw(p, bb, ba, e["yes_bid"].to_numpy(dtype="float64"), e["yes_ask"].to_numpy(dtype="float64"),
                            quotable, acfg, premium, table)
        else:
            qe = amm.quote_event(p, bb, ba, quotable, pos, acfg, premium, table)
        # portfolio: other events of the climate date, with their still-resting orders (windows overlap across
        # cities), bounded conservatively
        others = sum(amm.conservative_worst_case_cents(v, rest[k][1] if (k in rest and rest[k][0] > ts) else [])
                     for k, v in held.items() if k != ev and _same_date(k, ev))
        if sizer is not None and "A" in comps:
            chosen = sizer(qe["quotes"], p, pos, acfg, others, None)
        elif portfolio is not None and "A" in comps:
            from . import portfolio as pf

            region = pf.region_of(SERIES_STATION[guard.series_of(ev)], portfolio.regions)
            pothers = []
            for k, v in held.items():
                if k != ev and _same_date(k, ev):
                    rr = rest[k][1] if (k in rest and rest[k][0] > ts) else []
                    pothers.append((pf.region_of(SERIES_STATION[guard.series_of(k)], portfolio.regions),
                                    int(pf.event_wc(v, rr)), int(pf.event_gross(v, rr))))
            chosen = pf.select_orders(qe["quotes"], pos, acfg, region, pothers, portfolio, (), others, None)
        else:
            chosen = amm.select_orders(qe["quotes"], pos, acfg, others, None if "A" in comps else 10**12)
        rest[ev] = (ts + pd.Timedelta(minutes=cfg.window_min), [(q_.bracket, q_.side, z_, q_.price_cents)
                                                                for q_, z_ in chosen])
        pm = e["p_market"].to_numpy(dtype="float64")
        y = e["y"].to_numpy()
        mid0 = (bb + ba) / 200.0
        sid = e["snapshot_id"].to_numpy()
        new_pos = pos
        for qt, size in chosen:
            j = qt.bracket
            i = idx[j]
            px = qt.price_cents / 100.0
            if qt.side == 1:
                filled = bool(np.isfinite(lo_arr[i]) and lo_arr[i] < px - 1e-9)
                cost, payoff = px, float(y[j] == 1)
            else:
                filled = bool(np.isfinite(hi_arr[i]) and hi_arr[i] > px + 1e-9)
                cost, payoff = 1.0 - px, float(y[j] == 0)
            z = zone_of(pm[j])
            gated = bool(gating and gate.get((hour, z), False))
            mid_end = (be[i] + ae[i]) / 2.0
            mm = (mid_end - mid0[j]) if qt.side == 1 else (mid0[j] - mid_end)
            rows.append((sid[j], ev, d, ts, hour, j, qt.side, qt.price_cents, cost, payoff, filled, gated, z,
                         pm[j], qt.route, qt.queue, qt.edge, size, mm))
            pending_wf.append((d, hour, z, payoff - cost, filled, payoff - cost, qt.queue))
            if filled and not gated:
                new_pos = new_pos.add(j, qt.side, size, qt.price_cents)
        held[ev] = new_pos
        if "A" in comps:  # runtime check of the cap guarantee on the realised fills
            assert amm.worst_case_loss_cents(new_pos) <= acfg.max_event_loss_cents, (ev, ts)
        if portfolio is not None and "A" in comps:
            _assert_portfolio(held, ev, portfolio)
    cols = ["snapshot_id", "event_ticker", "climate_date", "as_of_ts", "local_hour", "bracket", "side", "price_cents",
            "cost", "payoff", "filled", "gated", "zone", "p_market_row", "route", "queue", "edge", "contracts",
            "mid_move_our_side"]
    out = pd.DataFrame(rows, columns=cols)
    out["net1"] = out["payoff"] - out["cost"]
    return out


def _assert_portfolio(held: dict, ev: str, pcfg) -> None:
    """Realised (held-only) daily / regional / gross totals of ``ev``'s climate date are within the caps."""
    from . import portfolio as pf

    tot, gross, reg = 0, 0, defaultdict(int)
    for k, v in held.items():
        if _same_date(k, ev):
            w = int(pf.event_wc(v, []))
            tot += w
            gross += int(pf.event_gross(v, []))
            reg[pf.region_of(SERIES_STATION[guard.series_of(k)], pcfg.regions)] += w
    assert pcfg.daily_wc_cents is None or tot <= pcfg.daily_wc_cents, (ev, tot)
    assert pcfg.date_gross_cents is None or gross <= pcfg.date_gross_cents, (ev, gross)
    assert pcfg.region_wc_cents is None or max(reg.values(), default=0) <= pcfg.region_wc_cents, (ev, dict(reg))


def _same_date(ev_a: str, ev_b: str) -> bool:
    return ev_a.rsplit("-", 1)[-1] == ev_b.rsplit("-", 1)[-1]


def _quote_raw(p, bb, ba, yb, ya, quotable, acfg: AMMConfig, premium: float, table) -> dict:
    """The M3 directional join-the-touch rule (component A off), optionally with the B skew / router."""
    n = len(p)
    r = np.asarray(p, dtype="float64")
    sig = (simplex.mispricing_signal(bb / 100.0, ba / 100.0, acfg.projection) if acfg.use_simplex_skew
           else np.zeros(n))
    center = r + acfg.simplex_kappa * sig if acfg.use_simplex_skew else r
    mid = (yb + ya) / 2.0
    thr = THETA + premium
    quotes = []
    for j in range(n):
        if not quotable[j]:
            continue
        b, a = yb[j], ya[j]
        if center[j] > mid[j] and center[j] - b >= thr - 1e-12:
            quotes.append(amm.Quote(j, 1, int(bb[j]), float(center[j]), float(center[j] - b), 0, "direct"))
        elif center[j] < mid[j] and a - center[j] >= thr - 1e-12:
            quotes.append(amm.Quote(j, -1, int(ba[j]), float(center[j]), float(a - center[j]), 0, "direct"))
    if acfg.use_router and all(quotable):
        h = np.zeros(n)
        quotes = amm.route_synthetic(quotes, center, h, bb, ba, acfg, table)
    quotes = [amm.Quote(**{**x.__dict__, "fill_prob": amm.fill_prob(x.queue, table)}) for x in quotes]
    quotes.sort(key=lambda x: (-(x.edge * x.fill_prob), x.bracket, x.side))
    return {"r": r, "center": center, "h": None, "signal": sig, "quotes": quotes}


# ---------------------------------------------------------------- statistics (paired moving-block bootstrap)
class BlockBoot:
    """Circular moving-block bootstrap over the ordered scored climate dates (paired: one index matrix)."""

    def __init__(self, dates, B: int = 2000, block: int = 7, seed: int = SEED):
        self.u = sorted({d for d in dates})
        self.pos = {d: i for i, d in enumerate(self.u)}
        D = len(self.u)
        rng = np.random.default_rng(seed)
        nb = int(math.ceil(D / block))
        starts = rng.integers(0, D, (B, nb))
        idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % D
        self.IDX = idx.reshape(B, -1)[:, :D]
        self.B, self.D, self.block = B, D, block

    def per_date(self, v, dates) -> np.ndarray:
        i = np.array([self.pos[d] for d in dates], dtype=int)
        return np.bincount(i, weights=np.asarray(v, dtype="float64"), minlength=self.D)

    def reps_sum(self, a: np.ndarray) -> np.ndarray:
        return a[self.IDX].sum(axis=1)


def _ci(est, reps) -> dict:
    reps = np.asarray(reps, dtype="float64")
    reps = reps[np.isfinite(reps)]
    return {"est": None if est is None else float(est), "lo": float(np.percentile(reps, 2.5)) if len(reps) else None,
            "hi": float(np.percentile(reps, 97.5)) if len(reps) else None}


def _sharpe_rows(X: np.ndarray) -> np.ndarray:
    sd = X.std(axis=1, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, X.mean(axis=1) / sd, 0.0)


def _psr0_rows(X: np.ndarray) -> np.ndarray:
    from scipy.stats import kurtosis, norm, skew

    sr = _sharpe_rows(X)
    T = X.shape[1]
    g3 = skew(X, axis=1, bias=False)
    g4 = kurtosis(X, axis=1, fisher=False, bias=False)
    den = np.sqrt(np.maximum(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return norm.cdf(sr * np.sqrt(T - 1) / den)


def _maxdd_rows(X: np.ndarray) -> np.ndarray:
    cum = np.cumsum(X, axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.zeros((X.shape[0], 1)), cum], axis=1), axis=1)[:, 1:]
    return (peak - cum).max(axis=1)


def strategy_arrays(orders: pd.DataFrame, bb: BlockBoot, event_wc: pd.Series | None = None) -> dict:
    """Per-date sums needed for every metric (counted orders only: gated shadow orders are excluded)."""
    o = orders[~orders["gated"]] if "gated" in orders.columns else orders
    fl = o[o["filled"]]
    C = fl["contracts"].to_numpy(dtype="float64")
    arr = {
        "pnl": bb.per_date(fl["net1"].to_numpy() * C, fl["climate_date"]),
        "fills": bb.per_date(np.ones(len(fl)), fl["climate_date"]),
        "contracts": bb.per_date(C, fl["climate_date"]),
        "posted": bb.per_date(np.ones(len(o)), o["climate_date"]),
        "edge_posted": bb.per_date(o["net1"].to_numpy(), o["climate_date"]),
        "edge_filled": bb.per_date(fl["net1"].to_numpy(), fl["climate_date"]),
    }
    if event_wc is not None and len(event_wc):
        wc = np.zeros(bb.D)
        for d, v in event_wc.items():
            if d in bb.pos:
                wc[bb.pos[d]] = max(wc[bb.pos[d]], v)
        arr["wc"] = wc
    return arr


def metrics(arr: dict, bb: BlockBoot) -> dict:
    """Point estimates and block-bootstrap CIs."""
    X = arr["pnl"][bb.IDX]
    R = {k: bb.reps_sum(v) for k, v in arr.items() if k != "wc"}
    est = {k: float(v.sum()) for k, v in arr.items() if k != "wc"}
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {
            "pnl": _ci(est["pnl"], R["pnl"]),
            "net_c_per_fill": _ci(100 * est["pnl"] / max(est["contracts"], 1), 100 * R["pnl"] / R["contracts"]),
            "fill_rate": _ci(est["fills"] / max(est["posted"], 1), R["fills"] / R["posted"]),
            "adverse_c_per_fill": _ci(100 * (est["edge_posted"] / max(est["posted"], 1) - est["edge_filled"] / max(est["fills"], 1)),
                                      100 * (R["edge_posted"] / R["posted"] - R["edge_filled"] / R["fills"])),
            "sharpe_daily": _ci(_sharpe_rows(arr["pnl"][None, :])[0], _sharpe_rows(X)),
            "psr0": _ci(_psr0_rows(arr["pnl"][None, :])[0], _psr0_rows(X)),
            "max_drawdown": _ci(_maxdd_rows(arr["pnl"][None, :])[0], _maxdd_rows(X)),
            "orders": int(est["posted"]), "fills": int(est["fills"]), "contracts": int(est["contracts"]),
        }
    if "wc" in arr:
        out["worst_event_loss"] = _ci(float(arr["wc"].max()), arr["wc"][bb.IDX].max(axis=1))
    return out


def paired(a: dict, b: dict, bb: BlockBoot) -> dict:
    """Challenger minus baseline, same block indices."""
    Xa, Xb = a["pnl"][bb.IDX], b["pnl"][bb.IDX]
    Ra = {k: bb.reps_sum(v) for k, v in a.items() if k != "wc"}
    Rb = {k: bb.reps_sum(v) for k, v in b.items() if k != "wc"}
    ea = {k: float(v.sum()) for k, v in a.items() if k != "wc"}
    eb = {k: float(v.sum()) for k, v in b.items() if k != "wc"}

    def ratio(e, n, d, scale=1.0):
        return scale * e[n] / max(e[d], 1)

    with np.errstate(invalid="ignore", divide="ignore"):
        out = {
            "pnl": _ci(ea["pnl"] - eb["pnl"], Ra["pnl"] - Rb["pnl"]),
            "net_c_per_fill": _ci(ratio(ea, "pnl", "contracts", 100) - ratio(eb, "pnl", "contracts", 100),
                                  100 * (Ra["pnl"] / Ra["contracts"] - Rb["pnl"] / Rb["contracts"])),
            "fill_rate": _ci(ratio(ea, "fills", "posted") - ratio(eb, "fills", "posted"),
                             Ra["fills"] / Ra["posted"] - Rb["fills"] / Rb["posted"]),
            "adverse_c_per_fill": _ci(
                100 * ((ea["edge_posted"] / ea["posted"] - ea["edge_filled"] / ea["fills"])
                       - (eb["edge_posted"] / eb["posted"] - eb["edge_filled"] / eb["fills"])),
                100 * ((Ra["edge_posted"] / Ra["posted"] - Ra["edge_filled"] / Ra["fills"])
                       - (Rb["edge_posted"] / Rb["posted"] - Rb["edge_filled"] / Rb["fills"]))),
            "sharpe_daily": _ci(_sharpe_rows(a["pnl"][None, :])[0] - _sharpe_rows(b["pnl"][None, :])[0],
                                _sharpe_rows(Xa) - _sharpe_rows(Xb)),
            "psr0": _ci(_psr0_rows(a["pnl"][None, :])[0] - _psr0_rows(b["pnl"][None, :])[0],
                        _psr0_rows(Xa) - _psr0_rows(Xb)),
            "max_drawdown": _ci(_maxdd_rows(a["pnl"][None, :])[0] - _maxdd_rows(b["pnl"][None, :])[0],
                                _maxdd_rows(Xa) - _maxdd_rows(Xb)),
        }
        if "wc" in a and "wc" in b:
            out["worst_event_loss"] = _ci(float(a["wc"].max() - b["wc"].max()),
                                          a["wc"][bb.IDX].max(axis=1) - b["wc"][bb.IDX].max(axis=1))
    out["p_pnl_le_0"] = float(np.mean((Ra["pnl"] - Rb["pnl"]) <= 0))
    return out


def event_worst_case(orders: pd.DataFrame) -> pd.Series:
    """Worst-case settlement loss ($) of each event's final held position; max per climate date."""
    o = orders[orders["filled"] & ~orders["gated"]]
    vals = {}
    for ev, g in o.groupby("event_ticker"):
        pos = amm.Position(6)
        for r in g.itertuples(index=False):
            pos = pos.add(int(r.bracket), int(r.side), int(r.contracts), int(r.price_cents))
        d = g["climate_date"].iloc[0]
        vals[d] = max(vals.get(d, 0.0), amm.worst_case_loss_cents(pos) / 100.0)
    return pd.Series(vals)


def zone_breakdown(orders: pd.DataFrame) -> list:
    rows = []
    o = orders[~orders["gated"]]
    for key, g in [("all", o)] + [(z, o[o["zone"] == z]) for z in ZONES] + \
                  [(f"{h:02d}:00", o[o["local_hour"] == h]) for h in (6, 10, 14, 17)] + \
                  [("YES side", o[o["side"] == 1]), ("NO side", o[o["side"] == -1]),
                   ("routed legs", o[o["route"] == "synthetic"])]:
        fl = g[g["filled"]]
        if not len(g):
            rows.append({"slice": key, "orders": 0})
            continue
        rows.append({"slice": key, "orders": int(len(g)), "fills": int(len(fl)),
                     "fill_rate": float(len(fl) / len(g)), "pnl": float(fl["net1"].sum()),
                     "net_c_per_fill": float(100 * fl["net1"].mean()) if len(fl) else None,
                     "adverse_c_per_fill": float(100 * (g["net1"].mean() - fl["net1"].mean())) if len(fl) else None,
                     "mid_move_filled_c": float(100 * np.nanmean(fl["mid_move_our_side"])) if len(fl) else None})
    return rows


def pull_diagnostic(f: pd.DataFrame, ex_m3: pd.DataFrame, ex_v2: pd.DataFrame, cfg: V2Config) -> dict:
    """The same M3 maker orders under the M3 pull set and under the v2 schedule: which fills the wider schedule
    removes, and what those removed fills earned (diagnostic, not a strategy)."""
    a = simulate(f, ex_m3, ex_v2, "", cfg)
    b = simulate(f, ex_v2, ex_v2, "", cfg)
    assert len(a) == len(b) and (a["snapshot_id"].to_numpy() == b["snapshot_id"].to_numpy()).all()
    lost = a["filled"].to_numpy() & ~b["filled"].to_numpy()
    kept = a["filled"].to_numpy() & b["filled"].to_numpy()
    gained = ~a["filled"].to_numpy() & b["filled"].to_numpy()
    out = {}
    for name, m in (("fills kept", kept), ("fills removed by the v2 schedule", lost), ("fills added", gained)):
        g = a[m]
        out[name] = {"n": int(m.sum()), "pnl": float(g["net1"].sum()),
                     "net_c_per_fill": float(100 * g["net1"].mean()) if m.any() else None,
                     "mid_move_c": float(100 * np.nanmean(g["mid_move_our_side"])) if m.any() else None}
    return out


# ---------------------------------------------------------------- driver
VARIANTS = [
    # name, components, sub-switches, description
    ("m3_maker_ex17", "", {}, "M3 simple trade-through maker ex-17:00 (reproduced baseline)"),
    ("A", "A", {}, "+ logit AMM + Jacobian inventory skew"),
    ("B", "B", {}, "+ simplex mispricing skew + synthetic router"),
    ("C", "C", {}, "+ toxicity schedule + markout regime gating"),
    ("AB", "AB", {}, "A + B"),
    ("AC", "AC", {}, "A + C"),
    ("BC", "BC", {}, "B + C"),
    ("v2_full", "ABC", {}, "Challenger v2 (A + B + C), primary"),
    ("ABC_noJacobian", "ABC", {"jacobian": False}, "v2 without the Jacobian inventory skew"),
    ("ABC_skew_only", "ABC", {"router": False}, "v2, B = mispricing skew only (no router)"),
    ("ABC_router_only", "ABC", {"skew": False}, "v2, B = router only (no skew)"),
    ("ABC_schedule_only", "ABC", {"gating": False, "premium": False, "hours": EX17},
     "v2, C = pull schedule only (no gating / premium; 17:00 excluded)"),
    ("ABC_ex17_gated", "ABC", {"hours": EX17}, "v2, C with gating and premium but 17:00 still excluded"),
]


# Rows whose rule changed when the exposure cap was corrected after the pre-registered run (resting orders had been
# counted as filled, so a hedging pair could be admitted and fill one-sided past the cap); re-scored, so counted again.
RESCORED_AFTER_CAP_FIX = ("A", "AB", "AC", "v2_full", "ABC_noJacobian", "ABC_skew_only", "ABC_router_only",
                          "ABC_schedule_only", "ABC_ex17_gated")


def run(out_path: Path, B: int = 2000, log=print, superseded: str | None = None) -> dict:
    t0 = time.time()
    cfg = V2Config()
    f, c1 = load_frames()
    speci, settle = load_event_windows()
    win = schedule.event_windows(speci, settle, cfg.tox)
    log(f"frames: {len(f)} market snapshots, {len(c1)} candles, {len(speci)} SPECI, {len(settle)} DSM/CLI")
    ex_m3 = fill_extremes(f, c1, None, None, cfg.window_min)
    ex_v2 = fill_extremes(f, c1, cfg.tox, win, cfg.window_min)
    log(f"fill windows: m3 pulled {ex_m3.attrs['pulled_candles']}, v2 pulled {ex_v2.attrs['pulled_candles']} "
        f"of {ex_v2.attrs['candles']} candles ({time.time() - t0:.0f}s)")
    bb = BlockBoot(sorted(set(f["climate_date"])), B=B)
    res: dict = {"variants": {}, "zones": {}, "meta": {}}
    arrays = {}
    for name, comps, sub, desc in VARIANTS:
        o = simulate(f, ex_m3, ex_v2, comps, cfg, sub)
        wc = event_worst_case(o)
        arrays[name] = strategy_arrays(o, bb, wc)
        m = metrics(arrays[name], bb)
        m.update({"components": comps, "sub": {k: (list(v) if isinstance(v, tuple) else v) for k, v in sub.items()},
                  "description": desc, "gated_shadow_orders": int(o["gated"].sum()),
                  "routed_orders": int((o["route"] == "synthetic").sum())})
        res["variants"][name] = m
        res["zones"][name] = zone_breakdown(o)
        log(f"{name:20s} pnl {m['pnl']['est']:8.2f} [{m['pnl']['lo']:.2f}, {m['pnl']['hi']:.2f}] fills {m['fills']} "
            f"/ {m['orders']} net {m['net_c_per_fill']['est']:.2f}c AS {m['adverse_c_per_fill']['est']:.2f}c "
            f"SR {m['sharpe_daily']['est']:.3f} ({time.time() - t0:.0f}s)")
    base = arrays["m3_maker_ex17"]
    res["paired_vs_m3_maker"] = {k: paired(arrays[k], base, bb) for k in arrays if k != "m3_maker_ex17"}
    # flat taker ex-17:00 reference (M3 rule, whole-cent taker fee)
    from sports.analysis import dev_stats as S
    from sports.backtest import m3_score

    sub_f = f[f["local_hour"].isin(EX17)].reset_index(drop=True)
    t, fee = S.trade_setup(sub_f)
    pv = sub_f[PCOL].to_numpy(dtype="float64")
    tr = S.decorate(m3_score.flat_trades(t, pv, THETA, fee), sub_f, pv)
    tr = tr.assign(gated=False, filled=True, climate_date=pd.to_datetime(tr["climate_date"]).dt.date)
    tarr = strategy_arrays(tr, bb)
    tarr["posted"] = tarr["fills"].copy()
    tarr["edge_posted"] = tarr["edge_filled"].copy()
    res["taker_ex17"] = metrics(tarr, bb)
    res["taker_ex17"]["trades"] = int(len(tr))
    res["paired_vs_taker"] = {"v2_full": paired(arrays["v2_full"], tarr, bb)}
    # deflated Sharpe at the cumulative N, under the two M3 variance readings: the M3 cross-trial variance of the
    # daily Sharpe (0.03803) and the null sampling variance 1 / (T - 1)
    from sports.backtest import dsr

    n_new = len(VARIANTS) - 1
    n_trials = TRIALS_BEFORE_V2 + n_new + len(RESCORED_AFTER_CAP_FIX)
    T = len(bb.u)
    for k in arrays:
        res["variants"][k]["dsr"] = {
            "cross_trial": dsr.deflated_sharpe(arrays[k]["pnl"], n_trials, M3_VAR_SR),
            "null": dsr.deflated_sharpe(arrays[k]["pnl"], n_trials, 1.0 / (T - 1))}
    res["diagnostics"] = {"pull_schedule_on_m3_orders": pull_diagnostic(f, ex_m3, ex_v2, cfg),
                          "hour_17": {k: next((r for r in res["zones"][k] if r["slice"] == "17:00"), None)
                                      for k in ("C", "AC", "BC", "v2_full")}}
    res["trials"] = {"before": TRIALS_BEFORE_V2, "new_strategy_rows": n_new,
                     "rows": [v[0] for v in VARIANTS[1:]], "rescored_after_cap_fix": list(RESCORED_AFTER_CAP_FIX),
                     "after": n_trials}
    if superseded is not None:
        old = json.loads(Path(superseded).read_text())
        res["superseded_cap_bug_run"] = {
            k: {"pnl": old["variants"][k]["pnl"]["est"], "fills": old["variants"][k]["fills"],
                "orders": old["variants"][k]["orders"], "sharpe_daily": old["variants"][k]["sharpe_daily"]["est"],
                "worst_event_loss": old["variants"][k]["worst_event_loss"]["est"]}
            for k in ("m3_maker_ex17",) + RESCORED_AFTER_CAP_FIX}
    res["meta"] = {
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "config": json.loads(json.dumps(dataclasses.asdict(cfg), default=list)),
        "dates": [str(min(bb.u)), str(max(bb.u))], "n_dates": bb.D, "B": B, "block": bb.block, "seed": SEED,
        "market_snapshots": int(len(f)), "event_snapshots": int(f.groupby(["event_ticker", "as_of_ts"]).ngroups),
        "speci": int(len(speci)), "dsm_cli": int(len(settle)), "pulled_candles_v2": ex_v2.attrs["pulled_candles"],
        "pulled_candles_m3": ex_m3.attrs["pulled_candles"], "candles": ex_v2.attrs["candles"],
        "seconds": round(time.time() - t0, 1)}
    out_path.write_text(json.dumps(res, indent=1, default=str) + "\n")
    log(f"done in {time.time() - t0:.0f}s -> {out_path}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/challenger-v2-dev.json")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--superseded", default=None, help="results JSON of the pre-fix run, summarised for disclosure")
    a = ap.parse_args()
    run(Path(a.out), a.B, superseded=a.superseded)


if __name__ == "__main__":
    main()
