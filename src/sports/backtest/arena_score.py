"""Milestone-2 two-bar scorecard for the arena (every model on the same out-of-sample snapshots).

Bar 1: ``scorecard.bar1`` (multi-bracket Brier, log-loss, RPS, debiased ECE;
date-clustered bootstrap CIs vs the market; by decision hour and city).

Bar 2, all money exact (integer units of 1/20,000 USD, i.e. half-centicents,
so a two-sided midpoint is exact; fees from ``fees.taker_fee``):

* ``flat``: the Milestone-1 rule and implementation (``scorecard.bar2``):
  1 contract, taker fill at the latest candle's ask / 1 - bid, whole-cent fee
  (centicent as sensitivity), thresholds 0.02 / 0.05 / 0.08 / 0.10.
* ``selective``: two-sided fresh quotes only, an optional spread cap, an
  optional decision-hour subset, flat or fractional-Kelly sizing capped per
  event snapshot. Two readings, both out of sample:
  - ``preregistered``: one configuration fixed before any result was seen
    (edge >= 0.05, spread <= $0.05, all hours, 0.25x Kelly, $1,000 notional
    bankroll, $50 cost cap per event snapshot), reported on the whole scored
    window and on the test half;
  - ``validation_selected``: the whole grid is scored on the first half of the
    scored dates (validation); the configuration with the highest validation
    net P&L (>= ``min_val_trades`` trades) is then reported on the second half
    (test) only.
* ``maker``: secondary diagnostic. Passive fill at the two-sided midpoint,
  zero fee, 1 contract; it ignores queue position and adverse selection.
"""

from __future__ import annotations

import datetime as dt
import itertools
from dataclasses import asdict, dataclass
from decimal import Decimal

import numpy as np
import pandas as pd

from sports.contracts import fees
from sports.contracts.schemas import AUTO_PASS_STATUSES
from sports.models.common import bracket_outcome

from . import scorecard

U = 20000  # money unit: 1/20,000 USD (half-centicent); every quote is a multiple of 2 units
THRESHOLDS = (0.02, 0.05, 0.08, 0.10)


@dataclass(frozen=True)
class SelectiveConfig:
    theta: float
    spread_cap: float | None
    hours: tuple[int, ...] | None
    sizing: str  # "flat" | "kelly"
    kelly_fraction: float = 0.25
    bankroll: int = 1000  # USD notional, not compounded
    event_cap: int = 50  # USD of cost per event snapshot (Kelly sizing)

    def label(self) -> str:
        cap = "none" if self.spread_cap is None else f"{self.spread_cap:.2f}"
        hrs = "all" if self.hours is None else "+".join(f"{h:02d}" for h in self.hours)
        sz = "1 contract" if self.sizing == "flat" else f"{self.kelly_fraction:g}x Kelly (cap ${self.event_cap}/event)"
        return f"edge>={self.theta:.2f}, spread<={cap}, hours {hrs}, {sz}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hours"] = None if self.hours is None else list(self.hours)
        return d


PREREGISTERED = SelectiveConfig(theta=0.05, spread_cap=0.05, hours=None, sizing="kelly")
GRID_HOURS = (None, (6, 10), (14, 17), (6,), (10,), (14,), (17,))
GRID = [SelectiveConfig(t, c, h, s) for t, c, h, s in
        itertools.product(THRESHOLDS, (None, 0.05, 0.03), GRID_HOURS, ("flat", "kelly"))]


# --------------------------------------------------------------------------
# evaluation frame
# --------------------------------------------------------------------------
def eval_frame(con, frame: pd.DataFrame, preds: pd.DataFrame, models: dict[str, str], start: dt.date, end: dt.date,
               max_quote_age_min: float) -> tuple[pd.DataFrame, dict]:
    """Common evaluation set: oracle auto-pass, label, market covered, every model predicted, one winner."""
    f = frame.merge(preds, on="snapshot_id", how="left")
    f = f[(f["climate_date"] >= start) & (f["climate_date"] <= end)].copy()
    labels = con.execute("""SELECT event_ticker, oracle_status, label_f, kalshi_settled_high FROM settlement_labels""").df()
    res = con.execute("SELECT ticker AS market_ticker, result FROM kalshi_markets").df()
    f = f.merge(labels, on="event_ticker", how="left").merge(res, on="market_ticker", how="left")
    f["y"] = bracket_outcome(f["label_f"], f["bracket_lo"], f["bracket_hi"])
    f["bracket_order"] = f["bracket_rank"]
    f["quote_fresh"] = (f["quote_age_min"].notna() & (f["quote_age_min"] <= max_quote_age_min)
                        & f["yes_bid_str"].notna() & f["yes_ask_str"].notna())
    g = f.groupby(["event_ticker", "as_of_ts"])
    ev = pd.DataFrame({
        "auto_pass": g["oracle_status"].first().isin(AUTO_PASS_STATUSES),
        "label": g["label_f"].first().notna(),
        "market": g["event_covered"].first().fillna(False).astype(bool),
        "one_y": g["y"].apply(lambda s: bool(s.notna().all() and s.sum() == 1)),
        "n_one_sided": g["event_n_one_sided"].first(),
    })
    for name, col in models.items():
        ev[f"has_{name}"] = g[col].apply(lambda s: bool(s.notna().all()))
    ev["common"] = ev[["auto_pass", "label", "market", "one_y"] + [f"has_{n}" for n in models]].all(axis=1)
    cov = {"event_snapshots_in_window": int(len(ev)), "oracle_auto_pass": int(ev["auto_pass"].sum()),
           "market_covered": int(ev["market"].sum())}
    for name in models:
        cov[f"predicted_{name}"] = int(ev[f"has_{name}"].sum())
    cov["common_evaluation_set"] = int(ev["common"].sum())
    cov["common_with_any_one_sided_bracket"] = int((ev["common"] & (ev["n_one_sided"] > 0)).sum())
    keep = ev.index[ev["common"]]
    f = f.set_index(["event_ticker", "as_of_ts"]).loc[keep].reset_index()
    cov["market_snapshots_in_common_set"] = int(len(f))
    cov["market_snapshots_two_sided_fresh"] = int((f["two_sided"].fillna(False) & f["quote_fresh"]).sum())
    cov["label_vs_kalshi_result_disagreements"] = int(((f["y"] == 1) != (f["result"] == "yes")).sum())
    cov["climate_dates"] = int(f["climate_date"].nunique())
    return f.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True), cov


# --------------------------------------------------------------------------
# exact trade economics
# --------------------------------------------------------------------------
def _u(s: str) -> int:
    v = Decimal(s) * U
    if v != v.to_integral_value():
        raise ValueError(f"{s} is not on the 1/{U} grid")
    return int(v)


class _FeeTable:
    def __init__(self, unit: Decimal):
        self.unit, self.cache = unit, {}

    def __call__(self, price_u: int, contracts: int) -> int:
        k = (price_u, contracts)
        if k not in self.cache:
            self.cache[k] = _u(str(fees.taker_fee(Decimal(price_u) / U, contracts, unit=self.unit)))
        return self.cache[k]


def trade_table(f: pd.DataFrame) -> pd.DataFrame:
    """Per market snapshot: exact quotes, outcome and filter columns (model independent)."""
    t = pd.DataFrame({
        "snapshot_id": f["snapshot_id"].to_numpy(), "climate_date": f["climate_date"].astype(str).to_numpy(),
        "eid": (f["event_ticker"].astype(str) + "@" + f["as_of_ts"].astype(str)).to_numpy(),
        "local_hour": f["local_hour"].astype(int).to_numpy(), "station_id": f["station_id"].to_numpy(),
        "y": f["y"].astype(int).to_numpy(), "fresh": f["quote_fresh"].to_numpy(dtype=bool),
    })
    has = f["yes_bid_str"].notna() & f["yes_ask_str"].notna()
    t["bid_u"] = [(_u(s) if h else -1) for s, h in zip(f["yes_bid_str"], has)]
    t["ask_u"] = [(_u(s) if h else -1) for s, h in zip(f["yes_ask_str"], has)]
    t["two_sided"] = t["fresh"] & (t["bid_u"] > 0) & (t["ask_u"] < U) & (t["ask_u"] >= 0)
    t["spread"] = (t["ask_u"] - t["bid_u"]) / U
    return t


def _choose(t: pd.DataFrame, p: np.ndarray, theta: float, price: str = "taker") -> tuple[np.ndarray, np.ndarray]:
    """(side, fill_u): side 1 = YES, -1 = NO, 0 = none. Milestone-1 rule: YES first, else NO."""
    bid, ask = t["bid_u"].to_numpy() / U, t["ask_u"].to_numpy() / U
    if price == "taker":
        yes_px, no_bid = ask, bid
        yes_ok = t["fresh"].to_numpy() & (t["ask_u"].to_numpy() < U) & (t["ask_u"].to_numpy() > 0)
        no_ok = t["fresh"].to_numpy() & (t["bid_u"].to_numpy() > 0) & (t["bid_u"].to_numpy() < U)
        yes_fill, no_fill = t["ask_u"].to_numpy(), U - t["bid_u"].to_numpy()
    else:  # maker at the midpoint
        mid_u = (t["bid_u"].to_numpy() + t["ask_u"].to_numpy()) // 2
        yes_px = no_bid = mid_u / U
        yes_ok = no_ok = t["two_sided"].to_numpy()
        yes_fill, no_fill = mid_u, U - mid_u
    pv = np.nan_to_num(p, nan=-9.0)
    yes = yes_ok & (pv - yes_px >= theta) & ~np.isnan(p)
    no = no_ok & ~yes & (no_bid - pv >= theta) & ~np.isnan(p)
    side = np.where(yes, 1, np.where(no, -1, 0))
    fill = np.where(yes, yes_fill, np.where(no, no_fill, 0))
    return side, fill


def _summ(tr: pd.DataFrame, dates: np.ndarray, B: int, seed: int) -> dict:
    if tr.empty:
        return {"n_trades": 0, "contracts": 0, "n_yes": 0, "n_no": 0, "win_rate": None, "cost": "0", "fees": "0",
                "gross_pnl": "0", "net_pnl": "0", "roi": None, "net_ci95": None}
    cost, fee, net = int(tr["cost_u"].sum()), int(tr["fee_u"].sum()), int(tr["net_u"].sum())
    by = tr.groupby("climate_date")["net_u"].sum()
    daily = np.array([by.get(d, 0) for d in dates], dtype="float64") / U
    rng = np.random.default_rng(seed)
    boots = np.array([daily[rng.integers(0, len(daily), len(daily))].sum() for _ in range(B)])
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if B > 0 else None
    dec = lambda x: str(Decimal(x) / U)  # noqa: E731
    return {"n_trades": int(len(tr)), "contracts": int(tr["contracts"].sum()), "n_yes": int((tr["side"] == 1).sum()),
            "n_no": int((tr["side"] == -1).sum()), "win_rate": float(tr["win"].mean()), "cost": dec(cost),
            "fees": dec(fee), "gross_pnl": dec(net + fee), "net_pnl": dec(net), "roi": float(net / cost) if cost else None,
            "net_ci95": ci}


def selective_trades(t: pd.DataFrame, p: np.ndarray, cfg: SelectiveConfig, fee: _FeeTable) -> pd.DataFrame:
    side, fill = _choose(t, p, cfg.theta)
    ok = (side != 0) & t["two_sided"].to_numpy()
    if cfg.spread_cap is not None:
        ok &= t["spread"].to_numpy() <= cfg.spread_cap + 1e-12
    if cfg.hours is not None:
        ok &= np.isin(t["local_hour"].to_numpy(), cfg.hours)
    idx = np.flatnonzero(ok)
    q = np.where(side[idx] == 1, p[idx], 1.0 - p[idx])
    fu = fill[idx]
    win = np.where(side[idx] == 1, t["y"].to_numpy()[idx] == 1, t["y"].to_numpy()[idx] == 0)
    if cfg.sizing == "flat":
        C = np.ones(len(idx), dtype=int)
    else:
        a = fu / U
        c_eff = a + float(fees.TAKER_FEE_RATE) * a * (1 - a)  # per-contract cost incl. the (unrounded) taker fee
        kel = np.clip((q - c_eff) / (1 - c_eff), 0.0, 1.0)
        C = np.floor(cfg.kelly_fraction * kel * cfg.bankroll / c_eff + 1e-9).astype(int)
        # per-event cost cap, largest edge first
        edge = q - a
        cap_u = cfg.event_cap * U
        eids = t["eid"].to_numpy()[idx]
        order = np.lexsort((-edge, eids))
        used: dict[str, int] = {}
        for k in order:
            if C[k] <= 0:
                continue
            room = cap_u - used.get(eids[k], 0)
            C[k] = min(C[k], room // fu[k])
            used[eids[k]] = used.get(eids[k], 0) + int(C[k]) * int(fu[k])
    keep = C > 0
    idx, fu, C, win, sd = idx[keep], fu[keep], C[keep], win[keep], side[idx][keep]
    fee_u = np.array([fee(int(x), int(c)) for x, c in zip(fu, C)], dtype=np.int64)
    cost_u = C.astype(np.int64) * fu.astype(np.int64)
    pay_u = np.where(win, C.astype(np.int64) * U, 0)
    return pd.DataFrame({"snapshot_id": t["snapshot_id"].to_numpy()[idx], "climate_date": t["climate_date"].to_numpy()[idx],
                         "local_hour": t["local_hour"].to_numpy()[idx], "side": sd, "contracts": C, "fill_u": fu,
                         "cost_u": cost_u, "fee_u": fee_u, "net_u": pay_u - cost_u - fee_u, "win": win})


def maker_trades(t: pd.DataFrame, p: np.ndarray, theta: float) -> pd.DataFrame:
    side, fill = _choose(t, p, theta, price="maker")
    idx = np.flatnonzero(side != 0)
    win = np.where(side[idx] == 1, t["y"].to_numpy()[idx] == 1, t["y"].to_numpy()[idx] == 0)
    fu = fill[idx].astype(np.int64)
    return pd.DataFrame({"snapshot_id": t["snapshot_id"].to_numpy()[idx], "climate_date": t["climate_date"].to_numpy()[idx],
                         "local_hour": t["local_hour"].to_numpy()[idx], "side": side[idx], "contracts": 1,
                         "fill_u": fu, "cost_u": fu, "fee_u": 0, "net_u": np.where(win, U, 0) - fu, "win": win})


def bar2(f: pd.DataFrame, models: dict[str, str], *, B: int = 2000, seed: int = 20261219,
         min_val_trades: int = 30) -> dict:
    t = trade_table(f)
    dates = np.array(sorted(t["climate_date"].unique()))
    half = len(dates) // 2
    val_dates, test_dates = dates[:half], dates[half:]
    is_val = np.isin(t["climate_date"].to_numpy(), val_dates)
    fee_c, out = _FeeTable(fees.CENT), {"split": {"validation": [str(val_dates[0]), str(val_dates[-1])],
                                                  "test": [str(test_dates[0]), str(test_dates[-1])],
                                                  "n_validation_dates": int(len(val_dates)),
                                                  "n_test_dates": int(len(test_dates))},
                                        "preregistered": PREREGISTERED.to_dict(), "grid_size": len(GRID),
                                        "models": {}}
    for name, col in models.items():
        p = f[col].to_numpy(dtype="float64")
        r: dict = {"flat": scorecard.bar2(f, col, THRESHOLDS, B=B, seed=seed)}
        r["maker_mid"] = {f"{th:.2f}": _summ(maker_trades(t, p, th), dates, B, seed) for th in THRESHOLDS}
        pre = selective_trades(t, p, PREREGISTERED, fee_c)
        r["preregistered"] = {"all": _summ(pre, dates, B, seed),
                              "test": _summ(pre[np.isin(pre["climate_date"], test_dates)], test_dates, B, seed)}
        best, rows = None, []
        tv, tt = t[is_val].reset_index(drop=True), t[~is_val].reset_index(drop=True)
        pv, pt = p[is_val], p[~is_val]
        for cfg in GRID:
            s = _summ(selective_trades(tv, pv, cfg, fee_c), val_dates, 0, seed)  # no CI needed for ranking
            rows.append((cfg, s))
            if s["n_trades"] >= min_val_trades and (best is None or Decimal(s["net_pnl"]) > Decimal(best[1]["net_pnl"])):
                best = (cfg, s)
        if best is not None:
            test_tr = selective_trades(tt, pt, best[0], fee_c)
            r["validation_selected"] = {"config": best[0].to_dict(), "label": best[0].label(),
                                        "validation": best[1], "test": _summ(test_tr, test_dates, B, seed)}
        else:
            r["validation_selected"] = None
        r["validation_grid_top5"] = [{"label": c.label(), "net_pnl": s["net_pnl"], "n_trades": s["n_trades"]}
                                     for c, s in sorted(rows, key=lambda x: -float(Decimal(x[1]["net_pnl"])))[:5]]
        r["validation_grid_positive"] = int(sum(1 for _, s in rows if s["n_trades"] >= min_val_trades
                                               and Decimal(s["net_pnl"]) > 0))
        out["models"][name] = r
    return out

