"""Statistics for the Milestone-3 development diagnosis (``m3_dev_diagnosis``).

Date-clustered bootstrap, slicing helpers, the Bar 1 slice tables, the taker P&L waterfall, calibration
fits, randomised PIT and fee-aware / maker rules. Nothing here opens a file or a store: callers pass
development frames that already went through ``m3_dev_diagnosis.assert_dev_dates``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sports.backtest import dsr
from sports.backtest.arena_score import U, _FeeTable, trade_table
from sports.contracts import fees

SEED = 20261219
EPS = 1e-4
TRADE_MODELS = ("hybrid_stack", "hurdle_bqn", "mlx_dist_net", "lgbm_residual", "catboost_residual")
LABEL = {"market": "Market microprice", "emos_plus": "EMOS+", "lgbm_residual": "LightGBM residual",
         "catboost_residual": "CatBoost residual", "mlx_dist_net": "MLX dist net",
         "hurdle_bqn": "Hurdle-BQN + ACI", "hybrid_stack": "Hybrid stack"}
PRICE_BUCKETS = ((0.0, 0.05, "<5c"), (0.05, 0.10, "5-10c"), (0.10, 0.25, "10-25c"), (0.25, 0.50, "25-50c"),
                 (0.50, 0.75, "50-75c"), (0.75, 0.90, "75-90c"), (0.90, 1.0001, ">90c"))
PRICE_ORDER = [b[2] for b in PRICE_BUCKETS]
ZONE_ORDER = ["tails <10c / >90c", "shoulders 10-20c / 80-90c", "middle 20-80c"]
EDGE_BUCKETS = ((0.02, 0.04, "0.02-0.04"), (0.04, 0.06, "0.04-0.06"), (0.06, 0.10, "0.06-0.10"), (0.10, 9.0, ">0.10"))
EDGE_ORDER = [b[2] for b in EDGE_BUCKETS]


def price_bucket(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float64")
    out = np.full(len(x), "", dtype=object)
    for lo, hi, lab in PRICE_BUCKETS:
        out[(x >= lo) & (x < hi)] = lab
    return out


def zone(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float64")
    dist = np.minimum(x, 1 - x)  # distance to the nearer bound
    out = np.full(len(x), "middle 20-80c", dtype=object)
    out[dist < 0.20] = "shoulders 10-20c / 80-90c"
    out[dist < 0.10] = "tails <10c / >90c"
    return out


def edge_bucket(e: np.ndarray) -> np.ndarray:
    e = np.asarray(e, dtype="float64")
    out = np.full(len(e), "<0.02", dtype=object)
    for lo, hi, lab in EDGE_BUCKETS:
        out[(e >= lo - 1e-12) & (e < hi - 1e-12)] = lab
    return out


class DateBoot:
    """Date-clustered bootstrap: climate dates resampled with replacement (rows of one date stay together).

    Every statistic uses the same B x D resampling-count matrix (common random numbers across slices)."""

    def __init__(self, dates, B: int = 2000, seed: int = SEED):
        self.u = np.array(sorted({str(d) for d in dates}))
        self.pos = {d: i for i, d in enumerate(self.u)}
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(self.u), (B, len(self.u)))
        self.W = np.stack([np.bincount(r, minlength=len(self.u)) for r in idx]).astype("float64")
        self.B = B

    def index(self, dates) -> np.ndarray:
        return np.array([self.pos[str(d)] for d in dates], dtype=int)

    def _sums(self, v, dates) -> tuple[np.ndarray, np.ndarray]:
        i = self.index(dates)
        S = np.bincount(i, weights=np.asarray(v, dtype="float64"), minlength=len(self.u))
        N = np.bincount(i, minlength=len(self.u)).astype("float64")
        return S, N

    def mean(self, v, dates) -> dict:
        v = np.asarray(v, dtype="float64")
        if len(v) == 0:
            return {"n": 0, "est": None, "lo": None, "hi": None, "n_dates": 0}
        S, N = self._sums(v, dates)
        num, den = self.W @ S, self.W @ N
        rep = num[den > 0] / den[den > 0]
        return {"n": int(len(v)), "est": float(S.sum() / N.sum()), "lo": float(np.percentile(rep, 2.5)),
                "hi": float(np.percentile(rep, 97.5)), "n_dates": int((N > 0).sum())}

    def total(self, v, dates) -> dict:
        v = np.asarray(v, dtype="float64")
        S, N = self._sums(v, dates)
        rep = self.W @ S
        return {"n": int(len(v)), "est": float(S.sum()), "lo": float(np.percentile(rep, 2.5)),
                "hi": float(np.percentile(rep, 97.5)), "n_dates": int((N > 0).sum())}

    def daily(self, v, dates) -> np.ndarray:
        """Per-date sums over every date of the universe (0 on dates without rows)."""
        return self._sums(v, dates)[0]


def logit(p) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype="float64"), EPS, 1 - EPS)
    return np.log(q / (1 - q))


def logistic_fit(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, iters: int = 25) -> np.ndarray:
    """Weighted logistic regression by Newton-Raphson (X holds the intercept column)."""
    w = np.ones(len(y)) if w is None else w
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(X @ beta)))
        g = X.T @ (w * (y - mu))
        H = (X * (w * mu * (1 - mu))[:, None]).T @ X + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def logistic_boot(X, y, dates, boot: DateBoot, B: int = 400) -> dict:
    est = logistic_fit(X, y)
    i = boot.index(dates)
    reps = np.array([logistic_fit(X, y, boot.W[b][i], iters=12) for b in range(min(B, boot.B))])
    return {"est": est.tolist(), "lo": np.percentile(reps, 2.5, axis=0).tolist(),
            "hi": np.percentile(reps, 97.5, axis=0).tolist(), "B": int(len(reps))}


# --------------------------------------------------------------------------
# Q1: where the Bar 1 edge lives
# --------------------------------------------------------------------------
def event_table(f: pd.DataFrame, models) -> pd.DataFrame:
    """One row per event snapshot: multi-bracket log-loss -ln max(p_win, 1e-4) per model (M3 Bar 1)."""
    key = f["event_ticker"].astype(str) + "@" + f["as_of_ts"].astype(str)
    g = f.assign(_k=key.to_numpy())
    out = g.groupby("_k", sort=True).agg(climate_date=("climate_date", "first"), station_id=("station_id", "first"),
                                         local_hour=("local_hour", "first"))
    for m in ("market",) + tuple(models):
        pw = (g[f"p_{m}"] * g["y"]).groupby(g["_k"]).sum()
        out[f"ll_{m}"] = -np.log(np.maximum(pw.reindex(out.index).to_numpy(), EPS))
    cd = pd.to_datetime(out["climate_date"])
    out["month"] = cd.dt.strftime("%Y-%m")
    mo, yr = cd.dt.month, cd.dt.year
    season = np.select([mo.isin([12, 1, 2]), mo.isin([3, 4, 5]), mo.isin([6, 7, 8])], ["DJF", "MAM", "JJA"], "SON")
    syear = np.where(mo == 12, yr + 1, yr)
    out["season"] = [f"{y} {s}" for s, y in zip(season, syear)]
    return out.reset_index(drop=True)


def bin_ll(p, y) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype="float64"), EPS, 1 - EPS)
    return -(y * np.log(q) + (1 - y) * np.log(1 - q))


def q1_bar1(f: pd.DataFrame, ev: pd.DataFrame, boot: DateBoot, model: str = "hybrid_stack") -> dict:
    res: dict = {"model": model}
    d = (ev[f"ll_{model}"] - ev["ll_market"]).to_numpy()
    res["overall_event"] = {**boot.mean(d, ev["climate_date"]), "market_ll": float(ev["ll_market"].mean()),
                            "model_ll": float(ev[f"ll_{model}"].mean())}
    for col, name in (("station_id", "city"), ("local_hour", "hour"), ("month", "month"), ("season", "season")):
        rows = []
        for k, g in ev.groupby(col, sort=True):
            dd = (g[f"ll_{model}"] - g["ll_market"]).to_numpy()
            rows.append({"slice": str(k), **boot.mean(dd, g["climate_date"]), "market_ll": float(g["ll_market"].mean()),
                         "share_of_gain": float(dd.sum() / d.sum())})
        res[name] = rows
    # bracket level: per-market binary log-loss (the multi-bracket score cannot be split by bracket attributes)
    y = f["y"].to_numpy(dtype="float64")
    pm = f["p_market"].to_numpy(dtype="float64")
    pmod = f[f"p_{model}"].to_numpy(dtype="float64")
    db = bin_ll(pmod, y) - bin_ll(pm, y)
    res["binary_overall"] = {**boot.mean(db, f["climate_date"]), "sum_per_event_snapshot": float(db.sum() / len(ev))}
    tail = (f["bracket_lo"].isna() | f["bracket_hi"].isna()).to_numpy()
    slices = {"price_bucket": (price_bucket(pm), PRICE_ORDER), "zone": (zone(pm), ZONE_ORDER),
              "bracket_type": (np.where(tail, "tail (open-ended)", "interior 2F"), ["tail (open-ended)", "interior 2F"]),
              "side": (np.where(pmod > pm, "model > market (YES side)", "model <= market (NO side)"),
                       ["model > market (YES side)", "model <= market (NO side)"])}
    for name, (lab, order) in slices.items():
        rows = []
        for k in order:
            mk = lab == k
            if not mk.any():
                continue
            rows.append({"slice": k, **boot.mean(db[mk], f["climate_date"][mk]),
                         "share_of_gain": float(db[mk].sum() / db.sum()), "mean_p_market": float(pm[mk].mean()),
                         "mean_abs_dev": float(np.abs(pmod[mk] - pm[mk]).mean()),
                         "realized_freq": float(y[mk].mean()), "mean_p_model": float(pmod[mk].mean())})
        res[name] = rows
    return res


# --------------------------------------------------------------------------
# Q2: taker trades, waterfall, buckets, calibration
# --------------------------------------------------------------------------
def trade_setup(f: pd.DataFrame) -> tuple[pd.DataFrame, _FeeTable]:
    return trade_table(f), _FeeTable(fees.CENT)


def decorate(tr: pd.DataFrame, f: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    """Per-trade decomposition columns (per contract)."""
    row = pd.Series(np.arange(len(f)), index=f["snapshot_id"].to_numpy())
    i = row.loc[tr["snapshot_id"].to_numpy()].to_numpy()
    yes = tr["side"].to_numpy() == 1
    pm = f["p_market"].to_numpy(dtype="float64")[i]
    mid = f["raw_mid"].to_numpy(dtype="float64")[i]
    C = tr["contracts"].to_numpy(dtype="float64")
    out = tr.copy()
    out["row"] = i
    out["q"] = np.where(yes, p[i], 1 - p[i])
    out["pm_side"] = np.where(yes, pm, 1 - pm)
    out["mid_side"] = np.where(yes, mid, 1 - mid)
    out["fill"] = tr["fill_u"].to_numpy() / U
    out["fee"] = tr["fee_u"].to_numpy() / U / C
    out["payoff"] = tr["win"].astype(float).to_numpy()
    out["net1"] = tr["net_u"].to_numpy() / U / C
    out["edge_fill"] = out["q"] - out["fill"]
    out["ev_net"] = out["q"] - out["fill"] - out["fee"]
    out["p_market_row"] = pm
    return out


def waterfall(tr: pd.DataFrame, boot: DateBoot) -> dict:
    d = tr["climate_date"]
    C = tr["contracts"].to_numpy(dtype="float64")
    comp = {
        "A": ("claimed edge vs microprice, sum C (q - p_mkt)", (tr["q"] - tr["pm_side"]) * C),
        "A-B": ("forecast error on the selected trades, sum C (q - payoff)", (tr["q"] - tr["payoff"]) * C),
        "B": ("realized edge vs microprice, sum C (payoff - p_mkt)", (tr["payoff"] - tr["pm_side"]) * C),
        "C": ("microprice normalisation, sum C (raw mid - p_mkt)", (tr["mid_side"] - tr["pm_side"]) * C),
        "D": ("half-spread, sum C (fill - raw mid)", (tr["fill"] - tr["mid_side"]) * C),
        "E": ("whole-cent taker fee", tr["fee"] * C),
        "net": ("net realized P&L = B - C - D - E", tr["net1"] * C),
        "pred": ("predicted net EV, sum C (q - fill - fee)", tr["ev_net"] * C),
    }
    n = float(C.sum())
    out = {"contracts": n, "trades": int(len(tr)), "lines": {}}
    for k, (lab, v) in comp.items():
        tot = boot.total(v.to_numpy(), d)
        out["lines"][k] = {"label": lab, **tot, "per_contract": tot["est"] / n if n else None}
    chk = comp["B"][1] - comp["C"][1] - comp["D"][1] - comp["E"][1] - comp["net"][1]
    out["identity_max_abs_error"] = float(np.abs(chk).max())
    return out


def strat_summary(tr: pd.DataFrame, boot: DateBoot) -> dict:
    if tr.empty:
        return {"n_trades": 0, "contracts": 0, "net": 0.0, "lo": None, "hi": None, "per_contract": None,
                "win_rate": None, "sharpe_daily": 0.0, "n_yes": 0, "n_no": 0, "fees": 0.0, "cost": 0.0, "daily": None}
    C = tr["contracts"].to_numpy(dtype="float64")
    v = tr["net1"].to_numpy() * C
    tot = boot.total(v, tr["climate_date"])
    daily = boot.daily(v, tr["climate_date"])
    return {"n_trades": int(len(tr)), "contracts": int(C.sum()), "net": tot["est"], "lo": tot["lo"], "hi": tot["hi"],
            "per_contract": tot["est"] / C.sum(), "win_rate": float(tr["win"].mean()),
            "sharpe_daily": dsr.sharpe(daily), "n_yes": int((tr["side"] == 1).sum()),
            "n_no": int((tr["side"] == -1).sum()), "fees": float((tr["fee"] * C).sum()),
            "cost": float((tr["fill"] * C).sum()), "daily": daily}


def bucket_rows(tr: pd.DataFrame, labels: np.ndarray, order: list[str], boot: DateBoot) -> list[dict]:
    rows = []
    for k in order:
        g = tr[labels == k]
        if g.empty:
            rows.append({"slice": k, "n_trades": 0})
            continue
        s = strat_summary(g, boot)
        s.pop("daily")
        pc = boot.mean(g["net1"].to_numpy(), g["climate_date"])
        rows.append({"slice": k, **s, "pc_lo": pc["lo"], "pc_hi": pc["hi"],
                     "pred_ev_net": float(g["ev_net"].mean()), "mean_q": float(g["q"].mean()),
                     "mean_fill": float(g["fill"].mean()), "mean_fee": float(g["fee"].mean()),
                     "mean_edge_fill": float(g["edge_fill"].mean()),
                     "realized_minus_predicted": float((g["net1"] - g["ev_net"]).mean())})
    return rows


def reliability(f: pd.DataFrame, col: str, boot: DateBoot) -> list[dict]:
    p = f[col].to_numpy(dtype="float64")
    y = f["y"].to_numpy(dtype="float64")
    pm = f["p_market"].to_numpy(dtype="float64")
    lab = price_bucket(p)
    rows = []
    for k in PRICE_ORDER:
        mk = lab == k
        if not mk.any():
            continue
        r = boot.mean(y[mk], f["climate_date"][mk])
        rows.append({"bin": k, "n": int(mk.sum()), "mean_pred": float(p[mk].mean()), "realized": r["est"],
                     "lo": r["lo"], "hi": r["hi"], "mean_p_market": float(pm[mk].mean())})
    return rows


def calibration_fits(f: pd.DataFrame, models, boot: DateBoot, B: int = 400) -> dict:
    """(a) slope / intercept of y ~ logit(p);  (b) y ~ logit(p_mkt) + (logit p - logit p_mkt).

    In (b) the last coefficient is the market-relative deviation slope: 1 = the model's departures from
    the market are the right size; > 1 = too small (over-shrunk toward the market); < 1 = too large."""
    y = f["y"].to_numpy(dtype="float64")
    d = f["climate_date"].to_numpy()
    pm = f["p_market"].to_numpy(dtype="float64")
    lm = logit(pm)
    zones = {"all": np.ones(len(f), dtype=bool), "middle 20-80c": (pm >= 0.2) & (pm <= 0.8),
             "tails <10c / >90c": (pm < 0.1) | (pm > 0.9)}
    out = {}
    for m in ("market",) + tuple(models):
        lp = logit(f[f"p_{m}"].to_numpy())
        r = {}
        for zn, zm in zones.items():
            r[f"slope|{zn}"] = logistic_boot(np.column_stack([np.ones(zm.sum()), lp[zm]]), y[zm], d[zm], boot, B)
            if m != "market":
                X2 = np.column_stack([np.ones(zm.sum()), lm[zm], lp[zm] - lm[zm]])
                r[f"dev|{zn}"] = logistic_boot(X2, y[zm], d[zm], boot, B)
        out[m] = r
    return out


def pit_table(f: pd.DataFrame, models, seed: int = SEED) -> dict:
    """Randomised PIT of the realised bracket under each model's discrete CDF (deciles; uniform = 0.10 each)."""
    g = f.sort_values(["event_ticker", "as_of_ts", "bracket_order"], kind="mergesort")
    codes = pd.factorize((g["event_ticker"].astype(str) + "@" + g["as_of_ts"].astype(str)).to_numpy(), sort=False)[0]
    win = g["y"].to_numpy() == 1
    u = np.random.default_rng(seed).random(int(win.sum()))
    out = {}
    for m in ("market",) + tuple(models):
        p = g[f"p_{m}"].to_numpy(dtype="float64")
        cum = pd.Series(p).groupby(codes).cumsum().to_numpy()
        pit = cum[win] - p[win] + u * p[win]
        h = np.histogram(pit, bins=10, range=(0, 1))[0] / len(pit)
        srt = np.sort(pit)
        ks = float(np.max(np.abs(srt - (np.arange(1, len(srt) + 1) - 0.5) / len(srt))))
        out[m] = {"deciles": h.tolist(), "ks": ks, "n": int(len(pit)), "var": float(pit.var()),
                  "outer_deciles": float(h[0] + h[-1])}
    return out


# --------------------------------------------------------------------------
# Q4: fee-aware taker rule and passive maker simulation
# --------------------------------------------------------------------------
def fee_aware_trades(t: pd.DataFrame, p: np.ndarray, thr: float, fee: _FeeTable,
                     price_band: tuple[float, float] | None = None) -> pd.DataFrame:
    """1 contract when q - fill - fee(fill) > thr (YES checked first, as in the M1-M3 rule).

    ``price_band`` (lo, hi) keeps only fills with lo <= fill <= hi."""
    from sports.backtest.m3_score import _trades_frame

    bid_u, ask_u = t["bid_u"].to_numpy(), t["ask_u"].to_numpy()
    fresh = t["fresh"].to_numpy()
    yes_ok = fresh & (ask_u > 0) & (ask_u < U) & ~np.isnan(p)
    no_ok = fresh & (bid_u > 0) & (bid_u < U) & ~np.isnan(p)
    fy = np.where(yes_ok, ask_u, 0)
    fn = np.where(no_ok, U - bid_u, 0)
    fee_y = np.array([fee(int(x), 1) if ok else 0 for x, ok in zip(fy, yes_ok)]) / U
    fee_n = np.array([fee(int(x), 1) if ok else 0 for x, ok in zip(fn, no_ok)]) / U
    pv = np.nan_to_num(p, nan=0.0)
    ev_y = pv - fy / U - fee_y
    ev_n = (1 - pv) - fn / U - fee_n
    if price_band is not None:
        lo, hi = price_band
        yes_ok &= (fy / U >= lo) & (fy / U <= hi)
        no_ok &= (fn / U >= lo) & (fn / U <= hi)
    yes = yes_ok & (ev_y > thr + 1e-12)
    no = no_ok & ~yes & (ev_n > thr + 1e-12)
    idx = np.flatnonzero(yes | no)
    side = np.where(yes[idx], 1, -1)
    fill = np.where(yes[idx], fy[idx], fn[idx])
    return _trades_frame(t, idx, side, fill, np.ones(len(idx), dtype=int), fee)


def maker_orders(f: pd.DataFrame, p: np.ndarray, theta: float) -> pd.DataFrame:
    """Directional passive orders at the touch, one contract per market snapshot.

    Two-sided fresh quotes only. Model above the raw mid: rest a YES bid at the best bid b when
    p - b >= theta. Model below: rest a NO bid at 1 - a (an offer to sell YES at the best ask a) when
    (1 - p) - (1 - a) >= theta."""
    ok = (f["two_sided"].fillna(False).to_numpy(dtype=bool) & f["quote_fresh"].fillna(False).to_numpy(dtype=bool)
          & ~np.isnan(p))
    b, a, mid = (f["yes_bid"].to_numpy(dtype="float64"), f["yes_ask"].to_numpy(dtype="float64"),
                 f["raw_mid"].to_numpy(dtype="float64"))
    yes = ok & (p > mid) & (p - b >= theta - 1e-12)
    no = ok & (p < mid) & (a - p >= theta - 1e-12)
    idx = np.flatnonzero(yes | no)
    side = np.where(yes[idx], 1, -1)
    post_yes_px = np.where(side == 1, b[idx], a[idx])  # YES price of the resting order
    cost = np.where(side == 1, b[idx], 1 - a[idx])
    y = f["y"].to_numpy()[idx]
    win = np.where(side == 1, y == 1, y == 0)
    return pd.DataFrame({"snapshot_id": f["snapshot_id"].to_numpy()[idx], "market_ticker": f["market_ticker"].to_numpy()[idx],
                         "as_of_ts": f["as_of_ts"].to_numpy()[idx], "climate_date": f["climate_date"].to_numpy()[idx],
                         "local_hour": f["local_hour"].to_numpy()[idx], "side": side, "post_yes_px": post_yes_px,
                         "fill": cost, "q": np.where(side == 1, p[idx], 1 - p[idx]), "win": win,
                         "payoff": win.astype(float), "mid0": mid[idx], "contracts": 1, "fee": 0.0})


def maker_fills(orders: pd.DataFrame, c1: pd.DataFrame, window_min: int = 60,
                cancel_minutes: tuple[int, ...] = (52, 53, 54, 55, 56)) -> pd.DataFrame:
    """Strict trade-through fills from 1-minute candles in (as_of, as_of + window].

    A YES bid at b fills only if a later 1-minute trade print is strictly below b (price_low < b); an
    offer to sell YES at a (our NO bid) fills only if a later print is strictly above a (price_high > a).
    Touching the price does not count. Candles ending at :52-:56 (trades during :51-:56, the METAR /
    ASOS release window) are ignored: the order is assumed cancelled then and re-posted at :56."""
    import duckdb

    con = duckdb.connect(":memory:")
    o = orders[["snapshot_id", "market_ticker", "as_of_ts", "side", "post_yes_px"]].copy()
    o["as_of_ts"] = pd.to_datetime(o["as_of_ts"])
    c = c1[["market_ticker", "end_period_ts", "price_low", "price_high", "bid_close", "ask_close", "volume"]].copy()
    c["end_period_ts"] = pd.to_datetime(c["end_period_ts"])
    con.register("o", o)
    con.register("c", c)
    cm = ", ".join(str(m) for m in cancel_minutes)
    r = con.execute(f"""
        SELECT o.snapshot_id,
               count(c.end_period_ts) AS n_candles,
               count(c.price_low) AS n_trade_minutes,
               min(c.price_low) FILTER (WHERE minute(c.end_period_ts) NOT IN ({cm})) AS lo,
               max(c.price_high) FILTER (WHERE minute(c.end_period_ts) NOT IN ({cm})) AS hi,
               min(c.price_low) AS lo_all, max(c.price_high) AS hi_all,
               min(c.end_period_ts) FILTER (WHERE minute(c.end_period_ts) NOT IN ({cm}) AND
                    ((o.side = 1 AND c.price_low < o.post_yes_px - 1e-9) OR
                     (o.side = -1 AND c.price_high > o.post_yes_px + 1e-9))) AS fill_ts,
               arg_max(c.bid_close, c.end_period_ts) AS bid_end, arg_max(c.ask_close, c.end_period_ts) AS ask_end
        FROM o LEFT JOIN c ON c.market_ticker = o.market_ticker AND c.end_period_ts > o.as_of_ts
                         AND c.end_period_ts <= o.as_of_ts + INTERVAL {int(window_min)} MINUTE
        GROUP BY o.snapshot_id""").df()
    con.close()
    out = orders.merge(r, on="snapshot_id", how="left")
    px = out["post_yes_px"].to_numpy()
    yes = out["side"].to_numpy() == 1
    lo, hi = out["lo"].to_numpy(dtype="float64"), out["hi"].to_numpy(dtype="float64")
    out["filled"] = np.where(yes, np.nan_to_num(lo, nan=9) < px - 1e-9, np.nan_to_num(hi, nan=-9) > px + 1e-9)
    out["touched"] = np.where(yes, np.nan_to_num(lo, nan=9) <= px + 1e-9, np.nan_to_num(hi, nan=-9) >= px - 1e-9)
    lo_a, hi_a = out["lo_all"].to_numpy(dtype="float64"), out["hi_all"].to_numpy(dtype="float64")
    out["filled_no_cancel"] = np.where(yes, np.nan_to_num(lo_a, nan=9) < px - 1e-9, np.nan_to_num(hi_a, nan=-9) > px + 1e-9)
    mid_end = (out["bid_end"].to_numpy(dtype="float64") + out["ask_end"].to_numpy(dtype="float64")) / 2
    out["mid_move_our_side"] = np.where(yes, mid_end - out["mid0"], out["mid0"] - mid_end)  # > 0 = moved our way
    out["net1"] = out["payoff"] - out["fill"]
    return out
