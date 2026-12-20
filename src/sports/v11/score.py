"""Challenger v1.1 development scorecard: Bar 1 slices, execution-aware Bar 2 rules, paired head-to-head.

Every frame passes ``guard.assert_frame_dates`` (climate dates <= 2026-08-20) and, for 1-minute candles,
``guard.assert_frame_ts`` (<= 2026-08-21 04:00 UTC) before any number is computed. CIs are date-clustered
bootstraps over the scored climate dates (``dev_stats.DateBoot``, B = 2,000; logistic fits B = 300),
with the same resampling matrix for every statistic so paired differences share their draws.

Rules (one contract unless stated; development-selected M3 stack threshold theta = 0.02):

* ``taker_all``   -- the M3 flat taker rule at every anchor (reference; whole-cent taker fee).
* ``taker_ex17``  -- the same rule without the 17:00 anchor (the development diagnosis's losing pocket).
* ``maker_ex17``  -- passive join-the-touch order (``dev_stats.maker_orders``), strict trade-through
                     fills on 1-minute candles within 60 min, prints during :51-:56 ignored (cancel window),
                     maker fee 0, held to settlement, no 17:00 anchor.
* ``kelly_m3``    -- the frozen M3 depth-capped multinomial Kelly with Baker-McHale shrink (reference).
* ``kelly_fixed`` -- the same Kelly without the Baker-McHale shrink (the stack is already pooled toward
                     the market and calibrated, so the second shrink is removed), no 17:00 anchor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sports.analysis import dev_stats as S
from sports.backtest import m3_score
from sports.backtest.arena3 import ENSEMBLE_SPREAD_MODELS, M3_PCOL
from sports.backtest.kelly import KellyConfig

from . import guard

THETA = 0.02
EX17 = (6, 10, 14)
MIDDLE = "middle 20-80c"
RULES = ("taker_all", "taker_ex17", "maker_ex17", "kelly_m3", "kelly_fixed")
KCFG = KellyConfig()


def check_eval(f: pd.DataFrame, name: str) -> pd.DataFrame:
    guard.assert_frame_dates(f, name=name)
    guard.assert_frame_stations(f, name=name)
    if pd.to_datetime(f["climate_date"]).min().date() < guard.SCORE_START:
        raise guard.DevGuardViolation(f"{name}: scored rows before {guard.SCORE_START}")
    out = f.copy()
    out["climate_date"] = pd.to_datetime(out["climate_date"]).dt.date
    out["as_of_ts"] = pd.to_datetime(out["as_of_ts"])
    return out.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)


def check_candles(c1: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    guard.assert_frame_ts(c1, "available_at_ts", "1-min candles")
    guard.assert_frame_ts(c1, "end_period_ts", "1-min candles")
    known = set(f["market_ticker"].unique())
    bad = set(c1["market_ticker"].unique()) - known
    c = c1[c1["market_ticker"].isin(known)].copy() if bad else c1.copy()
    c["end_period_ts"] = pd.to_datetime(c["end_period_ts"])
    return c


# --------------------------------------------------------------------------
# Bar 1
# --------------------------------------------------------------------------
def event_ll(f: pd.DataFrame, pcol: str) -> pd.Series:
    key = f["event_ticker"].astype(str) + "@" + f["as_of_ts"].astype(str)
    pw = (f[pcol] * f["y"]).groupby(key).sum()
    return -np.log(np.maximum(pw, S.EPS))


def bar1(f: pd.DataFrame, pcol: str, boot: S.DateBoot, B_fit: int = 300) -> dict:
    key = f["event_ticker"].astype(str) + "@" + f["as_of_ts"].astype(str)
    dates = f.groupby(key)["climate_date"].first()
    hour = f.groupby(key)["local_hour"].first()
    lm, lp = event_ll(f, "p_market"), event_ll(f, pcol)
    d = (lp - lm).reindex(dates.index)
    out = {"event": {**boot.mean(d.to_numpy(), dates.to_numpy()), "model_ll": float(lp.mean()),
                     "market_ll": float(lm.mean())}}
    out["event_by_hour"] = {int(h): boot.mean(d[hour == h].to_numpy(), dates[hour == h].to_numpy())
                            for h in sorted(hour.unique())}
    y = f["y"].to_numpy(dtype="float64")
    pm = f["p_market"].to_numpy(dtype="float64")
    p = f[pcol].to_numpy(dtype="float64")
    db = S.bin_ll(p, y) - S.bin_ll(pm, y)
    z = S.zone(pm)
    out["binary_all"] = boot.mean(db, f["climate_date"])
    for zn in S.ZONE_ORDER:
        m = z == zn
        out[f"binary|{zn}"] = {**boot.mean(db[m], f["climate_date"][m]), "share_of_gain": float(db[m].sum() / db.sum())}
    mid = z == MIDDLE
    lpm, lmk = S.logit(p), S.logit(pm)
    dd = f["climate_date"].to_numpy()
    for zn, m in (("all", np.ones(len(f), dtype=bool)), (MIDDLE, mid)):
        out[f"slope|{zn}"] = S.logistic_boot(np.column_stack([np.ones(m.sum()), lpm[m]]), y[m], dd[m], boot, B_fit)
        if pcol != "p_market":
            out[f"dev|{zn}"] = S.logistic_boot(np.column_stack([np.ones(m.sum()), lmk[m], lpm[m] - lmk[m]]), y[m],
                                               dd[m], boot, B_fit)
    return out


# --------------------------------------------------------------------------
# Bar 2
# --------------------------------------------------------------------------
def _sub(f: pd.DataFrame, hours) -> pd.DataFrame:
    return f if hours is None else f[f["local_hour"].astype(int).isin(hours)].reset_index(drop=True)


def ratio_ci(num: np.ndarray, den: np.ndarray, dates, boot: S.DateBoot) -> dict:
    """sum(num) / sum(den) with a date-clustered bootstrap CI (contract-weighted per-contract figures)."""
    i = boot.index(dates)
    a = np.bincount(i, weights=np.asarray(num, dtype="float64"), minlength=len(boot.u))
    b = np.bincount(i, weights=np.asarray(den, dtype="float64"), minlength=len(boot.u))
    na, nb = boot.W @ a, boot.W @ b
    rep = na[nb > 0] / nb[nb > 0]
    return {"est": float(a.sum() / b.sum()), "lo": float(np.percentile(rep, 2.5)), "hi": float(np.percentile(rep, 97.5))}


def _summ(tr: pd.DataFrame, boot: S.DateBoot) -> dict:
    s = S.strat_summary(tr, boot)
    daily = s.pop("daily")
    if len(tr):
        C = tr["contracts"].to_numpy(dtype="float64")
        g = ((tr["payoff"] - tr["pm_side"]) * C).to_numpy()
        s["gross_edge_per_contract"] = float(g.sum() / C.sum())
        s["gross_edge_ci"] = ratio_ci(g, C, tr["climate_date"], boot)
        s["pred_edge_per_contract"] = float(((tr["q"] - tr["pm_side"]) * C).sum() / C.sum())
        pc = ratio_ci(tr["net1"].to_numpy() * C, C, tr["climate_date"], boot)
        s["per_contract_ci"] = [pc["lo"], pc["hi"]]
    s["_daily"] = daily
    return s


def _with_zone(tr: pd.DataFrame, boot: S.DateBoot) -> dict:
    out = {"all": _summ(tr, boot)}
    if len(tr):
        z = S.zone(tr["p_market_row"].to_numpy())
        out["middle"] = _summ(tr[z == MIDDLE], boot)
    else:
        out["middle"] = _summ(tr, boot)
    return out


def taker(f: pd.DataFrame, pcol: str, boot: S.DateBoot, hours=None, theta: float = THETA) -> tuple[dict, pd.DataFrame]:
    sub = _sub(f, hours)
    t, fee = S.trade_setup(sub)
    p = sub[pcol].to_numpy(dtype="float64")
    tr = S.decorate(m3_score.flat_trades(t, p, theta, fee), sub, p)
    return _with_zone(tr, boot), tr


def kelly(f: pd.DataFrame, pcol: str, boot: S.DateBoot, shrink: bool, hours=None) -> tuple[dict, pd.DataFrame]:
    sub = _sub(f, hours)
    t, fee = S.trade_setup(sub)
    spread = [M3_PCOL[m] for m in ENSEMBLE_SPREAD_MODELS] if shrink else []
    p = sub[pcol].to_numpy(dtype="float64")
    ktr, kd = m3_score.kelly_trades(sub, t, pcol, spread, KCFG, fee)
    tr = S.decorate(ktr, sub, p)
    r = _with_zone(tr, boot)
    r["diag"] = kd
    return r, tr


def maker(f: pd.DataFrame, pcol: str, c1: pd.DataFrame, boot: S.DateBoot, hours=EX17, theta: float = THETA
          ) -> tuple[dict, pd.DataFrame]:
    sub = _sub(f, hours)
    p = sub[pcol].to_numpy(dtype="float64")
    o = S.maker_orders(sub, p, theta)
    mf = S.maker_fills(o, c1)
    row = pd.Series(np.arange(len(sub)), index=sub["snapshot_id"].to_numpy())
    mf["p_market_row"] = sub["p_market"].to_numpy(dtype="float64")[row.loc[mf["snapshot_id"]].to_numpy()]
    mf["pm_side"] = np.where(mf["side"] == 1, mf["p_market_row"], 1 - mf["p_market_row"])
    out = {}
    for zn, m in (("all", np.ones(len(mf), dtype=bool)), ("middle", S.zone(mf["p_market_row"].to_numpy()) == MIDDLE)):
        g = mf[m]
        filled = g[g["filled"]].copy()
        s = _summ(filled, boot)
        s.update({"orders": int(len(g)), "fills": int(len(filled)), "fill_rate": float(len(filled) / max(len(g), 1)),
                  "realized_edge_all_posted": float((g["payoff"] - g["fill"]).mean()) if len(g) else None,
                  "realized_edge_filled": float((filled["payoff"] - filled["fill"]).mean()) if len(filled) else None,
                  "mid_move_filled": float(np.nanmean(filled["mid_move_our_side"])) if len(filled) else None,
                  "mid_move_unfilled": float(np.nanmean(g.loc[~g["filled"], "mid_move_our_side"])) if (~g["filled"]).any() else None})
        if s["realized_edge_all_posted"] is not None and s["realized_edge_filled"] is not None:
            s["adverse_selection_per_fill"] = s["realized_edge_all_posted"] - s["realized_edge_filled"]
        out[zn] = s
    return out, mf[mf["filled"]].copy()


def score_model(f: pd.DataFrame, pcol: str, c1: pd.DataFrame, boot: S.DateBoot, rules=RULES, bar1_fit: int = 300
                ) -> tuple[dict, dict]:
    """Bar 1 + every Bar-2 rule for one probability column; returns (results, per-rule trade frames)."""
    res: dict = {"bar1": bar1(f, pcol, boot, bar1_fit)}
    trades: dict = {}
    if "taker_all" in rules:
        res["taker_all"], trades["taker_all"] = taker(f, pcol, boot)
    if "taker_ex17" in rules:
        res["taker_ex17"], trades["taker_ex17"] = taker(f, pcol, boot, EX17)
    if "maker_ex17" in rules:
        res["maker_ex17"], trades["maker_ex17"] = maker(f, pcol, c1, boot, EX17)
    if "kelly_m3" in rules:
        res["kelly_m3"], trades["kelly_m3"] = kelly(f, pcol, boot, shrink=True)
    if "kelly_fixed" in rules:
        res["kelly_fixed"], trades["kelly_fixed"] = kelly(f, pcol, boot, shrink=False, hours=EX17)
    return res, trades


def strip_daily(d):
    if isinstance(d, dict):
        return {k: strip_daily(v) for k, v in d.items() if k != "_daily"}
    return d


# --------------------------------------------------------------------------
# paired head-to-head (challenger minus baseline, same scored snapshots)
# --------------------------------------------------------------------------
def paired_ll(fa: pd.DataFrame, pa: str, fb: pd.DataFrame, pb: str, boot: S.DateBoot, middle_only: bool = False) -> dict:
    """Mean (challenger - baseline) log-loss on the events / market rows both frames score."""
    if middle_only:
        k = ["snapshot_id"]
        a = fa[k + ["climate_date", "y", "p_market", pa]].merge(fb[k + [pb]].rename(columns={pb: "_b"}), on=k)
        m = S.zone(a["p_market"].to_numpy()) == MIDDLE
        y = a["y"].to_numpy(dtype="float64")
        d = S.bin_ll(a[pa].to_numpy(), y) - S.bin_ll(a["_b"].to_numpy(), y)
        return {**boot.mean(d[m], a["climate_date"][m]), "n_rows": int(m.sum())}
    la, lb = event_ll(fa, pa), event_ll(fb, pb)
    key = fa["event_ticker"].astype(str) + "@" + fa["as_of_ts"].astype(str)
    dates = fa.groupby(key)["climate_date"].first()
    j = pd.concat([la.rename("a"), lb.rename("b")], axis=1, join="inner")
    return {**boot.mean((j["a"] - j["b"]).to_numpy(), dates.reindex(j.index).to_numpy()), "n_events": int(len(j))}


def paired_pnl(ta: pd.DataFrame, tb: pd.DataFrame, boot: S.DateBoot, middle_only: bool = False) -> dict:
    def sel(t):
        if t is None or t.empty:
            return np.zeros(0), np.zeros(0, dtype=object)
        if middle_only:
            t = t[S.zone(t["p_market_row"].to_numpy()) == MIDDLE]
        C = t["contracts"].to_numpy(dtype="float64")
        return t["net1"].to_numpy() * C, t["climate_date"].to_numpy()

    va, da = sel(ta)
    vb, db = sel(tb)
    return boot.total(np.concatenate([va, -vb]), np.concatenate([da, db]))
