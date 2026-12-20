"""Cross-city residual correlation, tail co-movement and the portfolio risk-cap evaluation (Component A).

Three residual families, all from free data:

1. **Model residuals (5 development cities)**: the frozen M3 development eval frame (``data/diagnosis/``). Per event
   and anchor, the randomised-PIT normal score of the settled high under the model's bracket distribution
   (``z = Phi^-1(P(T < label) + U * P(T = label bracket))``; U fixed at 0.5) and the point residual
   ``label - E_model[T]`` (bracket centres; open tails at their edge -/+ 1 F).
2. **Observed-temperature residuals (7 stations incl. PHL / LAX)**: NOAA NCEI GHCN-Daily TMAX of the settlement
   stations (a free NOAA service; the PHL / LAX research store is no longer on disk and no Kalshi data are needed).
   Persistence-forecast error ``T_d - T_{d-1}`` and the anomaly against a +-15-day day-of-year climatology.
3. **Realised P&L**: per-city daily P&L of the M3 + Component A development replay.

Correlations: Pearson and Spearman over common dates; tail co-movement: ``P(z_j beyond its q-quantile | z_i beyond its
q-quantile)`` for the upper (q = 0.9) and lower (q = 0.1) tails (0.10 under independence). The portfolio-cap grid
re-runs the Component A development replay with ``sports.v2.portfolio`` caps and reports P&L, Sharpe, max drawdown and
the worst day against the uncapped ($12 date cap only) baseline, with paired block-bootstrap CIs.

    SPORTS_DATA_DIR=<main>/data PYTHONPATH=src python -m sports.analysis.portfolio_risk_eval --out research/reports/regional_risk_dev.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from ..v2 import backtest as bt
from ..v2 import portfolio as pf
from ..v2.config import V2Config

GHCND = {"KNYC": "USW00094728", "KMDW": "USW00014819", "KMIA": "USW00012839", "KAUS": "USW00013904",
         "KDEN": "USW00003017", "KPHL": "USW00013739", "KLAX": "USW00023174"}
NCEI_URL = "https://www.ncei.noaa.gov/access/services/data/v1"
DEV_ORDER = ["KNYC", "KMDW", "KMIA", "KAUS", "KDEN"]
ALL_ORDER = ["KNYC", "KPHL", "KMDW", "KMIA", "KAUS", "KDEN", "KLAX"]

CAP_GRID = {
    "date_12": None,                                                          # legacy $12 date cap only (baseline)
    "daily_9": pf.PortfolioCapConfig(daily_wc_cents=900, region_wc_cents=None),
    "daily_6": pf.PortfolioCapConfig(daily_wc_cents=600, region_wc_cents=None),
    "region_3": pf.PortfolioCapConfig(daily_wc_cents=None, region_wc_cents=300),
    "region_4.5": pf.PortfolioCapConfig(daily_wc_cents=None, region_wc_cents=450),
    "gross_15": pf.PortfolioCapConfig(daily_wc_cents=None, region_wc_cents=None, date_gross_cents=1500),
    "daily_9+region_4.5": pf.PortfolioCapConfig(daily_wc_cents=900, region_wc_cents=450),
}


# ---------------------------------------------------------------- residual families
def bracket_centres(g: pd.DataFrame) -> np.ndarray:
    lo = pd.to_numeric(g["bracket_lo"], errors="coerce").to_numpy(dtype="float64")
    hi = pd.to_numeric(g["bracket_hi"], errors="coerce").to_numpy(dtype="float64")
    c = (lo + hi) / 2.0
    c = np.where(np.isnan(lo) & ~np.isnan(hi), hi - 1.0, c)
    c = np.where(np.isnan(hi) & ~np.isnan(lo), lo + 1.0, c)
    return c


def model_residuals(f: pd.DataFrame, pcol: str = bt.PCOL) -> pd.DataFrame:
    rows = []
    for (ev, ts), g in f.groupby(["event_ticker", "as_of_ts"], sort=False):
        g = g.sort_values("bracket_order")
        p = g[pcol].to_numpy(dtype="float64")
        y = g["y"].to_numpy(dtype="float64")
        if not np.isfinite(p).all() or p.sum() <= 0 or y.sum() != 1:
            continue
        p = p / p.sum()
        k = int(np.argmax(y))
        u = float(p[:k].sum() + 0.5 * p[k])
        u = min(max(u, 1e-6), 1 - 1e-6)
        c = bracket_centres(g)
        rows.append({"station_id": g["station_id"].iloc[0], "climate_date": g["climate_date"].iloc[0],
                     "local_hour": int(g["local_hour"].iloc[0]), "pit_z": float(norm.ppf(u)),
                     "resid_f": float(g["label_f"].iloc[0] - np.dot(p, c))})
    return pd.DataFrame(rows)


def fetch_ghcnd(cache: Path, start: str = "2010-01-01", end: str = "2026-12-18", session=None) -> pd.DataFrame:
    """GHCN-Daily TMAX (F) of the seven settlement stations; one cached CSV per station."""
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for st, gid in GHCND.items():
        p = cache / f"ghcnd_tmax_{st}_{start}_{end}.csv"
        if not p.exists():
            if session is None:
                import requests

                session = requests.Session()
                session.headers["User-Agent"] = "sports-weather-research/0.1"
            r = session.get(NCEI_URL, params={"dataset": "daily-summaries", "stations": gid, "dataTypes": "TMAX",
                                              "startDate": start, "endDate": end, "format": "csv",
                                              "units": "standard"}, timeout=120)
            r.raise_for_status()
            p.write_text(r.text)
            time.sleep(2.0)
        d = pd.read_csv(p)
        d = d.rename(columns={"DATE": "date", "TMAX": "tmax"})[["date", "tmax"]]
        d["station_id"] = st
        out.append(d)
    g = pd.concat(out, ignore_index=True)
    g["date"] = pd.to_datetime(g["date"]).dt.date
    g["tmax"] = pd.to_numeric(g["tmax"], errors="coerce")
    return g.dropna(subset=["tmax"])


def obs_residuals(g: pd.DataFrame) -> pd.DataFrame:
    """Persistence error and day-of-year anomaly (+-15-day window climatology over every year on file)."""
    w = g.pivot_table(index="date", columns="station_id", values="tmax")
    w.index = pd.to_datetime(w.index)
    w = w.asfreq("D")
    pers = w.diff()
    doy = w.index.day_of_year
    clim = pd.DataFrame(index=w.index, columns=w.columns, dtype="float64")
    for d in range(1, 367):
        win = ((doy - d) % 366 <= 15) | ((d - doy) % 366 <= 15)
        clim.loc[doy == d] = w[win].mean().to_numpy()
    anom = w - clim
    return pd.concat({"persistence": pers, "anomaly": anom}, axis=1)


# ---------------------------------------------------------------- dependence statistics
def tail_dep(a: np.ndarray, b: np.ndarray, q: float) -> float:
    if q >= 0.5:
        ia, ib = a >= np.quantile(a, q), b >= np.quantile(b, q)
    else:
        ia, ib = a <= np.quantile(a, q), b <= np.quantile(b, q)
    return float((ia & ib).sum() / max(ia.sum(), 1))


def dependence(wide: pd.DataFrame, order: list[str]) -> dict:
    cols = [c for c in order if c in wide.columns]
    out = {"n_common": int(wide[cols].dropna().shape[0]), "pairs": {}}
    pear = np.full((len(cols), len(cols)), np.nan)
    for i, j in itertools.combinations(range(len(cols)), 2):
        x = wide[[cols[i], cols[j]]].dropna()
        if len(x) < 30:
            continue
        a, b = x.iloc[:, 0].to_numpy(), x.iloc[:, 1].to_numpy()
        r = float(np.corrcoef(a, b)[0, 1])
        pear[i, j] = pear[j, i] = r
        out["pairs"][f"{cols[i]}-{cols[j]}"] = {
            "n": int(len(x)), "pearson": r, "spearman": float(spearmanr(a, b).statistic),
            "upper_tail_0.9": tail_dep(a, b, 0.9), "lower_tail_0.1": tail_dep(a, b, 0.1),
            "same_region": pf.region_of(cols[i]) == pf.region_of(cols[j])}
    out["matrix_order"] = cols
    out["pearson_matrix"] = [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in pear]
    within = [v["pearson"] for v in out["pairs"].values() if v["same_region"]]
    across = [v["pearson"] for v in out["pairs"].values() if not v["same_region"]]
    out["mean_within_region"] = float(np.mean(within)) if within else None
    out["mean_across_region"] = float(np.mean(across)) if across else None
    return out


# ---------------------------------------------------------------- P&L
def city_daily_pnl(o: pd.DataFrame) -> pd.DataFrame:
    fl = o[o["filled"] & ~o["gated"]].copy()
    fl["station_id"] = fl["event_ticker"].map(lambda t: bt.SERIES_STATION[bt.guard.series_of(t)])
    fl["pnl"] = fl["net1"] * fl["contracts"]
    return fl.pivot_table(index="climate_date", columns="station_id", values="pnl", aggfunc="sum").fillna(0.0)


def portfolio_peaks(o: pd.DataFrame) -> dict:
    """Realised held worst case summed per date (all events) and per region, max over dates (dollars)."""
    fl = o[o["filled"] & ~o["gated"]]
    per_ev = {}
    for ev, g in fl.groupby("event_ticker"):
        pos = bt.amm.Position(6)
        for r in g.itertuples(index=False):
            pos = pos.add(int(r.bracket), int(r.side), int(r.contracts), int(r.price_cents))
        per_ev[ev] = (g["climate_date"].iloc[0], pf.region_of(bt.SERIES_STATION[bt.guard.series_of(ev)]),
                      max(0, bt.amm.worst_case_loss_cents(pos)))
    day, reg = {}, {}
    for d, r, w in per_ev.values():
        day[d] = day.get(d, 0) + w
        reg[(d, r)] = reg.get((d, r), 0) + w
    return {"max_daily_held_wc": max(day.values(), default=0) / 100.0,
            "max_region_held_wc": max(reg.values(), default=0) / 100.0,
            "dates_daily_wc_over_6": int(sum(v > 600 for v in day.values()))}


def run(out_path: Path, cache: Path, B: int = 2000, log=print, fetch: bool = True) -> dict:
    t0 = time.time()
    cfg = V2Config()
    f, c1 = bt.load_frames()
    res: dict = {"meta": {}}

    # 1. model residuals (development, 5 cities)
    mr = model_residuals(f)
    res["model_residuals"] = {}
    for h in (6, 10, 14):
        x = mr[mr["local_hour"] == h]
        res["model_residuals"][f"h{h:02d}"] = {
            "pit_z": dependence(x.pivot_table(index="climate_date", columns="station_id", values="pit_z"), DEV_ORDER),
            "resid_f": dependence(x.pivot_table(index="climate_date", columns="station_id", values="resid_f"), DEV_ORDER)}
    log(f"model residuals: {len(mr)} event snapshots ({time.time() - t0:.0f}s)")

    # 2. observed-temperature residuals (7 stations, NOAA NCEI)
    if fetch:
        g = fetch_ghcnd(cache)
        r = obs_residuals(g)
        dev_lo, dev_hi = pd.Timestamp(min(f["climate_date"])), pd.Timestamp(max(f["climate_date"]))
        res["obs_residuals"] = {}
        for fam in ("persistence", "anomaly"):
            w = r[fam]
            res["obs_residuals"][f"{fam}_2010_2026"] = dependence(w, ALL_ORDER)
            res["obs_residuals"][f"{fam}_dev_window"] = dependence(w[(w.index >= dev_lo) & (w.index <= dev_hi)], ALL_ORDER)
            res["obs_residuals"][f"{fam}_summer_JJA"] = dependence(w[w.index.month.isin([6, 7, 8])], ALL_ORDER)
            res["obs_residuals"][f"{fam}_winter_DJF"] = dependence(w[w.index.month.isin([12, 1, 2])], ALL_ORDER)
        res["obs_residuals"]["rows"] = int(len(g))
        log(f"GHCN-Daily: {len(g)} station-days ({time.time() - t0:.0f}s)")

    # 3. P&L and the cap grid (Component A, M3 probabilities, M3 clock pulls)
    ex = bt.fill_extremes(f, c1, None, None, cfg.window_min)
    bb = bt.BlockBoot(sorted(set(f["climate_date"])), B=B)
    arrays, res["caps"] = {}, {}
    for name, pcfg in CAP_GRID.items():
        o = bt.simulate(f, ex, ex, {"A"}, cfg, portfolio=pcfg)
        wc = bt.event_worst_case(o)
        arrays[name] = bt.strategy_arrays(o, bb, wc)
        m = bt.metrics(arrays[name], bb)
        x = arrays[name]["pnl"]
        cum = np.cumsum(x)
        m["worst_day"] = float(x.min())
        m["max_drawdown_point"] = float((np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:] - cum).max())
        m["peaks"] = portfolio_peaks(o)
        m["config"] = None if pcfg is None else {"daily_wc_cents": pcfg.daily_wc_cents,
                                                 "region_wc_cents": pcfg.region_wc_cents,
                                                 "date_gross_cents": pcfg.date_gross_cents}
        res["caps"][name] = m
        if name == "date_12":
            cd = city_daily_pnl(o)
            res["pnl_dependence"] = dependence(cd, DEV_ORDER)
            res["pnl_dependence"]["worst_days"] = [
                {"date": str(d), "total": float(cd.loc[d].sum()), **{k: float(v) for k, v in cd.loc[d].items()}}
                for d in cd.sum(axis=1).nsmallest(5).index]
            res["pnl_dependence"]["days_ge2_cities_lose_1usd"] = int(((cd < -1.0).sum(axis=1) >= 2).sum())
            res["pnl_dependence"]["days_ge3_cities_lose_1usd"] = int(((cd < -1.0).sum(axis=1) >= 3).sum())
        log(f"{name:22s} pnl {m['pnl']['est']:8.2f} SR {m['sharpe_daily']['est']:.3f} DD {m['max_drawdown_point']:.2f} "
            f"worst day {m['worst_day']:.2f} fills {m['fills']} peaks {m['peaks']} ({time.time() - t0:.0f}s)")
    res["paired_vs_date_12"] = {k: bt.paired(arrays[k], arrays["date_12"], bb) for k in arrays if k != "date_12"}
    res["trials"] = {"before": None, "new_rows": len(CAP_GRID) - 1,
                     "note": "development screening rows; added to the cumulative count in the report"}
    res["meta"] = {"B": B, "seed": bt.SEED, "n_dates": bb.D, "dates": [str(min(bb.u)), str(max(bb.u))],
                   "seconds": round(time.time() - t0, 1), "regions": {k: list(v) for k, v in pf.REGIONS.items()}}
    out_path.write_text(json.dumps(res, indent=1, default=str) + "\n")
    log(f"done in {time.time() - t0:.0f}s -> {out_path}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("research/reports/regional_risk_dev.json"))
    ap.add_argument("--cache", type=Path, default=Path(os.environ.get("SPORTS_NCEI_CACHE", "data/cache/ncei")))
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args()
    run(a.out, a.cache, a.B, fetch=not a.no_fetch)


if __name__ == "__main__":
    main()
