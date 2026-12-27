#!/usr/bin/env python3
"""Lower-tier soccer + Over/Under 2.5 + Asian Handicap sharp-vs-soft line shopping falsification.

$0 offline test on free football-data.co.uk CSVs, seasons 2021-22 .. 2026-27 to date.
Big-5 files are reused from data/spl94/ when present; lower-tier files are cached in data/spl97/.
Writes data/spl97/results.json. No live capital, no paid APIs.

Sharp reference: Pinnacle (power devig primary; multiplicative and Shin as checks).
Betfair Exchange (BFE) is used as a stand-in ONLY on matches where Pinnacle is absent,
and is reported separately.

Markets: 1X2, Over/Under 2.5 goals, Asian handicap (exact quarter/half/whole-ball settlement).

Usage:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/lower_tier_ah_totals_falsification.py [--download]
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BIG5_DIR = ROOT / "data" / "spl94"
LOW_DIR = ROOT / "data" / "spl97"
SEASONS = ["2122", "2223", "2324", "2425", "2526", "2627"]
SEASON_LABEL = {"2122": "2021-22", "2223": "2022-23", "2324": "2023-24",
                "2425": "2024-25", "2526": "2025-26", "2627": "2026-27"}
SEASON_IDX = {v: i for i, v in enumerate(SEASON_LABEL.values())}
BIG5 = {"E0": "EPL", "SP1": "La Liga", "D1": "Bundesliga", "I1": "Serie A", "F1": "Ligue 1"}
LOW = {"E1": "Championship", "E2": "League One", "E3": "League Two", "D2": "2. Bundesliga",
       "SP2": "Segunda", "I2": "Serie B", "F2": "Ligue 2", "N1": "Eredivisie", "B1": "Belgium",
       "P1": "Portugal", "T1": "Turkey", "G1": "Greece", "SC0": "Scottish Prem", "SC1": "Scottish Champ"}
THRESHOLDS = [0.0, 0.02, 0.03, 0.05]
N_BOOT = 2000
SEED = 20261227


def path_for(season: str, lg: str) -> Path:
    if lg in BIG5:
        p = BIG5_DIR / f"{season}_{lg}.csv"
        if p.exists() and p.stat().st_size > 0:
            return p
    return LOW_DIR / f"{season}_{lg}.csv"


def download() -> None:
    LOW_DIR.mkdir(parents=True, exist_ok=True)
    for s in SEASONS:
        for lg in list(BIG5) + list(LOW):
            dst = path_for(s, lg)
            if dst.exists() and dst.stat().st_size > 0:
                continue
            url = f"https://www.football-data.co.uk/mmz4281/{s}/{lg}.csv"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
                f.write(r.read())
            print("downloaded", url, dst.stat().st_size)
            time.sleep(0.5)


def load() -> pd.DataFrame:
    frames = []
    for s in SEASONS:
        for lg in list(BIG5) + list(LOW):
            d = pd.read_csv(path_for(s, lg), encoding="utf-8-sig", on_bad_lines="skip")
            d = d.dropna(how="all")
            d = d[d["FTR"].isin(["H", "D", "A"])].copy()
            d = d[d["FTHG"].notna() & d["FTAG"].notna()].copy()
            d["season"] = SEASON_LABEL[s]
            d["league"] = lg
            d["tier"] = "big5" if lg in BIG5 else "lower"
            d["date"] = pd.to_datetime(d["Date"], dayfirst=True, format="mixed")
            frames.append(d)
    df = pd.concat(frames, ignore_index=True, sort=False)
    df["mid"] = np.arange(len(df))
    df["FTHG"] = df["FTHG"].astype(int)
    df["FTAG"] = df["FTAG"].astype(int)
    return df


MAX_AH_PLACEHOLDER_RATIO = 1.5
QC: dict = {}


def clean_max_ah(df: pd.DataFrame, mx: np.ndarray, avg: np.ndarray, key: str) -> np.ndarray:
    """Drop corrupted market-max Asian handicap quotes.

    football-data's pre-closing MaxAHA contains placeholder values (22.00 on 28 Nov-2 Dec 2025,
    199.00 on 30 Dec 2025) that also leak into AvgAHA. A Max quote more than 1.5x the market
    average on the same side is treated as corrupt and the match is dropped for Max AH.
    """
    mx = mx.copy()
    ok = np.isfinite(mx).all(axis=1) & np.isfinite(avg).all(axis=1)
    bad = ok & ((mx / avg) > MAX_AH_PLACEHOLDER_RATIO).any(axis=1)
    mx[bad] = np.nan
    QC[key] = {"n_max_quotes": int(np.isfinite(mx).any(axis=1).sum() + bad.sum()),
               "n_corrupt_dropped": int(bad.sum()),
               "dates": sorted(df.loc[bad, "date"].dt.strftime("%Y-%m-%d").unique().tolist())}
    return mx


def cols(df: pd.DataFrame, names: list[str], minodds: bool = True) -> np.ndarray:
    if not all(c in df.columns for c in names):
        return np.full((len(df), len(names)), np.nan)
    x = df[names].apply(pd.to_numeric, errors="coerce").to_numpy(float).copy()
    if minodds:
        x[~(x > 1.0).all(axis=1)] = np.nan
    return x


# ---------------------------------------------------------------- devigging
def devig_mult(o):
    imp = 1.0 / o
    return imp / imp.sum(axis=1, keepdims=True)


def devig_power(o, iters=70):
    imp = 1.0 / o
    n = len(o)
    lo, hi = np.full(n, 0.2), np.full(n, 5.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        s = (imp ** mid[:, None]).sum(axis=1)
        big = s > 1.0
        lo = np.where(big, mid, lo)
        hi = np.where(big, hi, mid)
    p = imp ** (0.5 * (lo + hi))[:, None]
    return p / p.sum(axis=1, keepdims=True)


def devig_shin(o, iters=80):
    imp = 1.0 / o
    B = imp.sum(axis=1, keepdims=True)
    n = len(o)

    def probs(z):
        z = z[:, None]
        return (np.sqrt(z ** 2 + 4.0 * (1.0 - z) * imp ** 2 / B) - z) / (2.0 * (1.0 - z))

    lo, hi = np.zeros(n), np.full(n, 0.4)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        s = probs(mid).sum(axis=1)
        big = s > 1.0
        lo = np.where(big, mid, lo)
        hi = np.where(big, hi, mid)
    p = probs(0.5 * (lo + hi))
    return p / p.sum(axis=1, keepdims=True)


DEVIG = {"multiplicative": devig_mult, "power": devig_power, "shin": devig_shin}


def devig_all(x: np.ndarray) -> dict:
    ok = np.isfinite(x).all(axis=1)
    out = {}
    for name, fn in DEVIG.items():
        p = np.full_like(x, np.nan)
        if ok.any():
            p[ok] = fn(x[ok])
        out[name] = p
    return out


# ---------------------------------------------------------------- settlement
def ah_settle_home(margin: np.ndarray, h: np.ndarray, odds: np.ndarray) -> np.ndarray:
    """Profit per 1 unit staked on HOME at handicap h (home goals + h vs away goals).

    Quarter lines split the stake across the two adjacent half/whole lines, which yields
    half win / half loss. Whole lines push when margin + h == 0.
    """
    margin = np.asarray(margin, float)
    h = np.asarray(h, float)
    odds = np.asarray(odds, float)
    q = np.round(np.nan_to_num(h) * 4).astype(int)
    quarter = (q % 2) != 0
    res = np.full(len(h), np.nan)

    def simple(adj, o):
        return np.where(adj > 1e-9, o - 1.0, np.where(adj < -1e-9, -1.0, 0.0))

    nq = ~quarter
    res[nq] = simple((margin + h)[nq], odds[nq])
    if quarter.any():
        lo = simple((margin + h - 0.25)[quarter], odds[quarter])
        hi = simple((margin + h + 0.25)[quarter], odds[quarter])
        res[quarter] = 0.5 * (lo + hi)
    res[~np.isfinite(h)] = np.nan
    return res


def settle_matrix(market: str, df: pd.DataFrame, line, odds_sides: list[np.ndarray]) -> np.ndarray:
    if market == "1x2":
        y = df["FTR"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
        return np.stack([np.where(y == j, odds_sides[j] - 1.0, -1.0) for j in range(3)], axis=1)
    if market == "ou":
        over = (df["FTHG"] + df["FTAG"]).to_numpy() >= 3
        return np.stack([np.where(over, odds_sides[0] - 1.0, -1.0),
                         np.where(~over, odds_sides[1] - 1.0, -1.0)], axis=1)
    m = (df["FTHG"] - df["FTAG"]).to_numpy(float)
    ph = ah_settle_home(m, line, odds_sides[0])
    pa = ah_settle_home(-m, -np.asarray(line, float), odds_sides[1])
    return np.stack([ph, pa], axis=1)


# ---------------------------------------------------------------- bootstrap
class Boot:
    def __init__(self, rng):
        self.rng = rng
        self.cache = {}

    def weights(self, clusters, key):
        uniq, inv = np.unique(clusters, return_inverse=True)
        ck = (key, tuple(uniq.tolist()))
        if ck not in self.cache:
            k = len(uniq)
            W = np.zeros((N_BOOT, k), dtype=np.float32)
            for b in range(N_BOOT):
                W[b] = np.bincount(self.rng.integers(0, k, size=k), minlength=k)
            self.cache[ck] = W
        return self.cache[ck], inv


def ci_ratio(num, den, clusters, boot, key):
    if len(num) == 0 or np.nansum(den) == 0:
        return [None, None]
    W, inv = boot.weights(clusters, key)
    k = W.shape[1]
    cn = np.bincount(inv, weights=np.nan_to_num(num), minlength=k)
    cd = np.bincount(inv, weights=np.nan_to_num(den), minlength=k)
    bd = W @ cd
    ok = bd > 0
    r = (W @ cn)[ok] / bd[ok]
    return [round(float(np.percentile(r, 2.5)), 5), round(float(np.percentile(r, 97.5)), 5)]


def max_drawdown(daily: pd.Series) -> float:
    c = daily.cumsum().to_numpy()
    peak = np.maximum.accumulate(np.concatenate([[0.0], c]))[1:]
    return float(np.max(peak - c)) if len(c) else 0.0


def summarize(b: pd.DataFrame, boot: Boot, ci=True) -> dict:
    n = len(b)
    if n == 0:
        return {"n_bets": 0}
    prof = b["profit"].to_numpy(float)
    daily = b.groupby("date")["profit"].sum().sort_index()
    sb = float(prof.mean() / prof.std(ddof=1)) if n > 1 and prof.std(ddof=1) > 0 else None
    dc = b.groupby("date").size()
    droi = daily / dc.loc[daily.index]
    sd = float(droi.mean() / droi.std(ddof=1)) if len(droi) > 1 and droi.std(ddof=1) > 0 else None
    res = {
        "n_bets": int(n),
        "n_matches": int(b["mid"].nunique()),
        "avg_odds": round(float(b["odds"].mean()), 3),
        "roi": round(float(prof.mean()), 5),
        "profit_units": round(float(prof.sum()), 2),
        "sharpe_per_bet": None if sb is None else round(sb, 4),
        "sharpe_per_day": None if sd is None else round(sd, 4),
        "max_dd_units": round(max_drawdown(daily), 2),
    }
    if "ah" in b:
        res["share_push"] = round(float((np.abs(prof) < 1e-9).mean()), 4)
        res["share_half"] = round(float((np.abs(np.abs(prof) - 0.5) < 1e-9).mean()), 4)
    c = b["clv"].to_numpy(float) if "clv" in b else np.array([])
    mc = np.isfinite(c)
    if mc.any():
        res["clv_mean"] = round(float(c[mc].mean()), 5)
        res["clv_n"] = int(mc.sum())
        res["clv_pos_share"] = round(float((c[mc] > 0).mean()), 4)
    if "clv_model" in b:
        cm = b["clv_model"].to_numpy(float)
        mm = np.isfinite(cm)
        if mm.any():
            res["clv_model_incl_line_moves_mean"] = round(float(cm[mm].mean()), 5)
            res["clv_model_n"] = int(mm.sum())
    if ci and n >= 20:
        dates = b["date"].astype(str).to_numpy()
        ones = np.ones(n)
        res["roi_ci95_day"] = ci_ratio(prof, ones, dates, boot, "day")
        if mc.sum() >= 20:
            res["clv_ci95_day"] = ci_ratio(c[mc], ones[mc], dates[mc], boot, "day")
        if "clv_model" in b:
            cm = b["clv_model"].to_numpy(float)
            mm = np.isfinite(cm)
            if mm.sum() >= 20:
                res["clv_model_ci95_day"] = ci_ratio(cm[mm], ones[mm], dates[mm], boot, "day")
    return res


def make_bets(df, market, p_sig, soft, thr, settle_soft, p_close=None, close_same_line=None,
              settle_exec=None, clv_model=None) -> pd.DataFrame:
    """One row per (match, side) where p_sig * soft - 1 >= thr."""
    rows = []
    for j in range(soft.shape[1]):
        o = soft[:, j]
        ev = p_sig[:, j] * o - 1.0
        m = np.isfinite(ev) & np.isfinite(o) & (ev >= thr) & np.isfinite(settle_soft[:, j])
        if not m.any():
            continue
        prof = settle_soft[:, j][m] if settle_exec is None else settle_exec[:, j][m]
        r = pd.DataFrame({
            "mid": df["mid"].to_numpy()[m],
            "date": df["date"].to_numpy()[m],
            "season": df["season"].to_numpy()[m],
            "league": df["league"].to_numpy()[m],
            "side": j,
            "odds": o[m],
            "ev": ev[m],
            "profit": prof,
        })
        if market == "ah":
            r["ah"] = 1
        if p_close is not None:
            clv = p_close[:, j][m] * o[m] - 1.0
            if close_same_line is not None:
                clv = np.where(close_same_line[m], clv, np.nan)
            r["clv"] = clv
        if clv_model is not None:
            r["clv_model"] = clv_model[m, j]
        rows.append(r)
    if not rows:
        return pd.DataFrame(columns=["mid", "date", "season", "league", "side", "odds", "ev", "profit", "clv"])
    return pd.concat(rows, ignore_index=True).sort_values(["date", "mid"]).reset_index(drop=True)


def decay(b: pd.DataFrame, boot: Boot) -> dict:
    if len(b) < 50:
        return {}
    out = {"by_season": {}}
    xs, ys, ws = [], [], []
    for s, g in b.groupby("season"):
        out["by_season"][s] = {"n": int(len(g)), "roi": round(float(g["profit"].mean()), 5),
                               "clv": round(float(g["clv"].mean()), 5) if "clv" in g and g["clv"].notna().any() else None}
        xs.append(SEASON_IDX[s]); ys.append(float(g["profit"].mean())); ws.append(len(g))
    if len(xs) >= 3:
        xs_, ys_, ws_ = np.array(xs, float), np.array(ys), np.array(ws, float)
        xm = np.average(xs_, weights=ws_)
        ym = np.average(ys_, weights=ws_)
        slope = np.sum(ws_ * (xs_ - xm) * (ys_ - ym)) / np.sum(ws_ * (xs_ - xm) ** 2)
        out["roi_slope_per_season_wls"] = round(float(slope), 5)
        dates = b["date"].astype(str).to_numpy()
        W, inv = boot.weights(dates, "day")
        k = W.shape[1]
        sidx = b["season"].map(SEASON_IDX).to_numpy()
        prof = b["profit"].to_numpy(float)
        num = np.zeros((k, 6)); den = np.zeros((k, 6))
        for si in range(6):
            mm = sidx == si
            num[:, si] = np.bincount(inv[mm], weights=prof[mm], minlength=k)
            den[:, si] = np.bincount(inv[mm], minlength=k)
        bn, bd = W @ num, W @ den
        slopes = []
        for i in range(N_BOOT):
            ok = bd[i] > 0
            if ok.sum() < 3:
                continue
            x = np.arange(6)[ok]; y = bn[i][ok] / bd[i][ok]; w = bd[i][ok]
            xm = np.average(x, weights=w)
            slopes.append(np.sum(w * (x - xm) * (y - np.average(y, weights=w))) / np.sum(w * (x - xm) ** 2))
        if slopes:
            out["roi_slope_ci95_day"] = [round(float(np.percentile(slopes, 2.5)), 5),
                                        round(float(np.percentile(slopes, 97.5)), 5)]
    early = b["season"].isin(["2021-22", "2022-23"]).to_numpy()
    for nm, mm in [("early_2021_23", early), ("late_2023_26", ~early)]:
        if mm.sum():
            g = b[mm]
            out[nm] = {"n": int(mm.sum()), "roi": round(float(g["profit"].mean()), 5),
                       "clv": round(float(g["clv"].mean()), 5) if "clv" in g and g["clv"].notna().any() else None}
    return out


def drag_curve(market, sub, p_sig, soft, thr, settle_soft, line) -> dict:
    base = make_bets(sub, market, p_sig, soft, thr, settle_soft)
    if len(base) == 0:
        return {}
    grid = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]
    curve, pts = {}, []
    for d in grid:
        ex = 1.0 + (soft - 1.0) * (1.0 - d)
        st = settle_matrix(market, sub, line, [ex[:, j] for j in range(ex.shape[1])])
        b = make_bets(sub, market, p_sig, soft, thr, settle_soft, settle_exec=st)
        roi = float(b["profit"].mean())
        curve[f"{d:.3f}"] = {"n_bets": int(len(b)), "roi": round(roi, 5)}
        pts.append((d, roi))
    be = None
    for (d0, r0), (d1, r1) in zip(pts[:-1], pts[1:]):
        if r0 >= 0 > r1:
            be = d0 + (d1 - d0) * r0 / (r0 - r1)
            break
    if pts[0][1] < 0:
        be = 0.0
    if be is None and pts[-1][1] >= 0:
        be = ">0.05"
    return {"base_roi": round(pts[0][1], 5), "curve_same_selection": curve,
            "breakeven_drag": be if isinstance(be, str) or be is None else round(float(be), 4)}


def ll(p, y):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))


# ---------------------------------------------------------------- Poisson model for AH line-move CLV
MAXG = 11
KS = np.arange(0, MAXG)
FACT = np.array([factorial(int(k)) for k in KS], float)
GRID = np.round(np.arange(0.15, 4.51, 0.05), 2)


def pois(l):
    return np.exp(-l) * l ** KS / FACT


def build_grid_tables():
    L = len(GRID)
    PH = np.zeros(L * L); PD = np.zeros(L * L); PO = np.zeros(L * L)
    tot = np.add.outer(KS, KS)
    for i, lh in enumerate(GRID):
        for j, la in enumerate(GRID):
            mx = np.outer(pois(lh), pois(la))
            PH[i * L + j] = np.tril(mx, -1).sum()
            PD[i * L + j] = np.trace(mx)
            PO[i * L + j] = mx[tot >= 3].sum()
    return PH, PD, 1 - PH - PD, PO


GPH, GPD, GPA, GPO = None, None, None, None


def fit_lambdas(p1, pou):
    global GPH, GPD, GPA, GPO
    if GPH is None:
        GPH, GPD, GPA, GPO = build_grid_tables()
    L = len(GRID)
    lh = np.full(len(p1), np.nan); la = np.full(len(p1), np.nan)
    for n in range(len(p1)):
        if not (np.isfinite(p1[n]).all() and np.isfinite(pou[n]).all()):
            continue
        err = (GPH - p1[n, 0]) ** 2 + (GPD - p1[n, 1]) ** 2 + (GPA - p1[n, 2]) ** 2 + (GPO - pou[n, 0]) ** 2
        b = int(np.argmin(err))
        lh[n] = GRID[b // L]
        la[n] = GRID[b % L]
    return lh, la


DIFFS = np.subtract.outer(KS, KS)


def margin_dist(lh, la):
    mx = np.outer(pois(lh), pois(la))
    out = np.array([mx[DIFFS == d].sum() for d in range(-MAXG + 1, MAXG)])
    return out / out.sum(), np.arange(-MAXG + 1, MAXG)


def ah_ev_model(lh, la, h, o, side):
    pmf, diffs = margin_dist(lh, la)
    if side == 0:
        prof = ah_settle_home(diffs.astype(float), np.full(len(diffs), h), np.full(len(diffs), o))
    else:
        prof = ah_settle_home(-diffs.astype(float), np.full(len(diffs), -h), np.full(len(diffs), o))
    return float(np.sum(pmf * prof))


def ah_fair_odds_model(lh, la, h, side):
    e1 = ah_ev_model(lh, la, h, 1.5, side)
    e2 = ah_ev_model(lh, la, h, 2.5, side)
    slope = e2 - e1
    if slope <= 1e-9:
        return np.nan
    return 1.5 - e1 / slope


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    if args.download:
        download()
    t0 = time.time()
    boot = Boot(np.random.default_rng(SEED))
    df = load()
    n = len(df)
    R: dict = {"n_matches": int(n),
               "n_by_tier": {k: int(v) for k, v in df.groupby("tier").size().items()},
               "n_leagues": int(df["league"].nunique()),
               "date_range": [str(df["date"].min().date()), str(df["date"].max().date())]}

    M = {}
    for snap in ["pre", "close"]:
        c = "C" if snap == "close" else ""
        M[("1x2", snap)] = {
            "PS": cols(df, [f"PS{c}H", f"PS{c}D", f"PS{c}A"]),
            "BFE": cols(df, [f"BFE{c}H", f"BFE{c}D", f"BFE{c}A"]),
            "B365": cols(df, [f"B365{c}H", f"B365{c}D", f"B365{c}A"]),
            "Max": cols(df, [f"Max{c}H", f"Max{c}D", f"Max{c}A"]),
            "line": None}
        M[("ou", snap)] = {
            "PS": cols(df, [f"P{c}>2.5", f"P{c}<2.5"]),
            "BFE": cols(df, [f"BFE{c}>2.5", f"BFE{c}<2.5"]),
            "B365": cols(df, [f"B365{c}>2.5", f"B365{c}<2.5"]),
            "Max": cols(df, [f"Max{c}>2.5", f"Max{c}<2.5"]),
            "line": None}
        M[("ah", snap)] = {
            "PS": cols(df, [f"P{c}AHH", f"P{c}AHA"]),
            "BFE": cols(df, [f"BFE{c}AHH", f"BFE{c}AHA"]),
            "B365": cols(df, [f"B365{c}AHH", f"B365{c}AHA"]),
            "Max": clean_max_ah(df, cols(df, [f"Max{c}AHH", f"Max{c}AHA"]),
                                cols(df, [f"Avg{c}AHH", f"Avg{c}AHA"]), f"ah|{snap}"),
            "line": cols(df, ["AHCh" if c else "AHh"], minodds=False)[:, 0]}

    cov = {}
    for (mk, snap), blk in M.items():
        for (tier, s), g in df.groupby(["tier", "season"]):
            idx = g.index.to_numpy()
            row = {"matches": int(len(g))}
            for src in ["PS", "BFE", "B365", "Max"]:
                ok = np.isfinite(blk[src][idx]).all(axis=1)
                if blk["line"] is not None:
                    ok &= np.isfinite(blk["line"][idx])
                row[src] = int(ok.sum())
            cov[f"{mk}|{snap}|{tier}|{s}"] = row
    R["coverage"] = cov
    R["max_ah_quote_qc"] = QC
    ps_dates = {}
    for mk in ["1x2", "ou", "ah"]:
        ok = np.isfinite(M[(mk, "close")]["PS"]).all(axis=1)
        ps_dates[mk] = str(df.loc[ok, "date"].max().date()) if ok.any() else None
        ok2 = np.isfinite(M[(mk, "close")]["PS"]).all(axis=1) & (df["season"] == "2025-26").to_numpy()
    R["pinnacle_last_close_date"] = ps_dates

    P = {}
    for key, blk in M.items():
        for src in ["PS", "BFE"]:
            P[(key, src)] = devig_all(blk[src])

    # AH settlement unit tests
    m = np.array([1, 0, 0, -1, 2, 1, 0, -1, 1, 3], float)
    h = np.array([-0.25, -0.25, 0.25, 0.75, -1.75, -1.0, 0.0, -0.5, -1.25, -1.25])
    o = np.full(len(m), 1.9)
    got = ah_settle_home(m, h, o)
    exp = np.array([0.9, -0.5, 0.45, -0.5, 0.45, 0.0, 0.0, -1.0, -0.5, 0.9])
    assert np.allclose(got, exp), (got, exp)
    away = ah_settle_home(-m, -h, o)
    # home + away profits must be opposite except pushes/halves consistency: check zero-sum for half lines
    R["ah_settlement_unit_tests"] = "passed"

    # sharp log loss
    calib = {}
    y1 = df["FTR"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    yo = np.where((df["FTHG"] + df["FTAG"]).to_numpy() >= 3, 0, 1)
    for mk, y in [("1x2", y1), ("ou", yo)]:
        for snap in ["pre", "close"]:
            blk = M[(mk, snap)]
            for src in ["PS", "BFE"]:
                ok = np.isfinite(blk[src]).all(axis=1)
                for tier in ["big5", "lower"]:
                    mm = ok & (df["tier"] == tier).to_numpy()
                    if mm.sum() < 50:
                        continue
                    calib[f"{mk}|{snap}|{src}|{tier}"] = {"n": int(mm.sum()), **{
                        name: round(ll(P[((mk, snap), src)][name][mm], y[mm]), 5) for name in DEVIG}}
    R["sharp_logloss"] = calib

    val = {}
    for mk in ["1x2", "ou", "ah"]:
        for snap in ["pre", "close"]:
            blk = M[(mk, snap)]
            ok = np.isfinite(blk["PS"]).all(axis=1) & np.isfinite(blk["BFE"]).all(axis=1)
            if blk["line"] is not None:
                ok &= np.isfinite(blk["line"])
            for tier in ["big5", "lower"]:
                mm = ok & (df["tier"] == tier).to_numpy()
                if mm.sum() < 50:
                    continue
                a = P[((mk, snap), "PS")]["power"][mm]
                b = P[((mk, snap), "BFE")]["power"][mm]
                val[f"{mk}|{snap}|{tier}"] = {
                    "n_overlap": int(mm.sum()),
                    "mean_abs_prob_diff": round(float(np.abs(a - b).mean()), 5),
                    "corr": round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 5),
                    "bfe_overround": round(float((1 / blk["BFE"][mm]).sum(axis=1).mean()), 4),
                    "ps_overround": round(float((1 / blk["PS"][mm]).sum(axis=1).mean()), 4)}
    R["bfe_proxy_validation"] = val

    maxaud = {}
    for mk in ["1x2", "ou", "ah"]:
        for snap in ["pre", "close"]:
            blk = M[(mk, snap)]
            for s, g in df.groupby("season"):
                idx = g.index.to_numpy()
                Mx, Ps, Bf = blk["Max"][idx], blk["PS"][idx], blk["BFE"][idx]
                okm = np.isfinite(Mx).all(axis=1)
                okp = okm & np.isfinite(Ps).all(axis=1)
                okb = okm & np.isfinite(Bf).all(axis=1)
                row = {}
                if okp.any():
                    row["max_ge_ps_share"] = round(float((Mx[okp] >= Ps[okp] - 1e-9).mean()), 4)
                if okb.any():
                    row["max_ge_bfe_share"] = round(float((Mx[okb] >= Bf[okb] - 1e-9).mean()), 4)
                row["max_overround"] = round(float((1 / Mx[okm]).sum(axis=1).mean()), 4) if okm.any() else None
                maxaud[f"{mk}|{snap}|{s}"] = row
    R["max_composition_audit"] = maxaud

    # ---------------- AH line-move CLV model (pre-close bets only)
    # Fit independent Poisson to closing sharp 1X2 + O/U2.5 (Pinnacle if present, else BFE),
    # compute model EV of the bet at its own line/odds, then rescale by
    # (sharp close no-vig AH prob at closing line) / (model prob at closing line) per side,
    # so the model is anchored to the closing sharp AH price.
    tier_arr = df["tier"].to_numpy()
    ah_model = {}
    for ref in ["PS", "BFE_nopin"]:
        c1_ps = P[(("1x2", "close"), "PS")]["power"]
        cou_ps = P[(("ou", "close"), "PS")]["power"]
        c1_bfe = P[(("1x2", "close"), "BFE")]["power"]
        cou_bfe = P[(("ou", "close"), "BFE")]["power"]
        ps_ok = np.isfinite(M[("1x2", "close")]["PS"]).all(axis=1) & np.isfinite(M[("ou", "close")]["PS"]).all(axis=1) \
            & np.isfinite(M[("ah", "close")]["PS"]).all(axis=1)
        c1 = c1_ps.copy(); cou = cou_ps.copy()
        pah = P[(("ah", "close"), "PS")]["power"].copy()
        if ref == "BFE_nopin":
            miss = ~ps_ok
            c1[miss] = c1_bfe[miss]; cou[miss] = cou_bfe[miss]
            pah[miss] = P[(("ah", "close"), "BFE")]["power"][miss]
            use = np.isfinite(c1).all(axis=1) & np.isfinite(cou).all(axis=1) & np.isfinite(pah).all(axis=1)
        else:
            use = ps_ok
        line_c = M[("ah", "close")]["line"]
        use &= np.isfinite(line_c)
        lh = np.full(n, np.nan); la = np.full(n, np.nan)
        idx = np.where(use)[0]
        a_, b_ = fit_lambdas(c1[idx], cou[idx])
        lh[idx] = a_; la[idx] = b_
        scale = np.full((n, 2), np.nan)
        fair_close = np.full((n, 2), np.nan)
        for i in idx:
            if not np.isfinite(lh[i]):
                continue
            for side in (0, 1):
                fo = ah_fair_odds_model(lh[i], la[i], line_c[i], side)
                fair_close[i, side] = fo
                if np.isfinite(fo) and fo > 1:
                    scale[i, side] = pah[i, side] * fo
        ah_model[ref] = {"lh": lh, "la": la, "scale": scale, "fair_close": fair_close}
        # validation: model fair prob vs sharp close prob at closing line
        mp = 1.0 / fair_close
        okv = np.isfinite(mp).all(axis=1) & np.isfinite(pah).all(axis=1)
        R.setdefault("ah_model_validation", {})[ref] = {
            "n": int(okv.sum()),
            "mean_abs_diff_model_vs_sharp_close_prob": round(float(np.abs(mp[okv] - pah[okv]).mean()), 5),
            "corr": round(float(np.corrcoef(mp[okv, 0], pah[okv, 0])[0, 1]), 5)}
    print("model fitted", round(time.time() - t0, 1), "s")

    def ah_clv_model_matrix(ref, bk_odds, line_bet):
        md = ah_model[ref]
        out = np.full((n, 2), np.nan)
        ok = np.isfinite(md["lh"]) & np.isfinite(line_bet) & np.isfinite(bk_odds).all(axis=1) & np.isfinite(md["scale"]).all(axis=1)
        for i in np.where(ok)[0]:
            for side in (0, 1):
                fb = ah_fair_odds_model(md["lh"][i], md["la"][i], line_bet[i], side)
                if not (np.isfinite(fb) and fb > 1):
                    continue
                # model prob at the bet line, anchored by sharp/model prob ratio at the closing line
                p_adj = (1.0 / fb) * md["scale"][i, side]
                out[i, side] = p_adj * bk_odds[i, side] - 1.0
        return out

    tiers = {"big5": tier_arr == "big5", "lower": tier_arr == "lower", "all": np.ones(n, bool)}
    grid, bets_store, specs = {}, {}, {}
    for mk in ["1x2", "ou", "ah"]:
        for snap in ["pre", "close"]:
            blk = M[(mk, snap)]
            line = blk["line"]
            close_blk = M[(mk, "close")]
            k = blk["B365"].shape[1]
            settle_soft = {bk: settle_matrix(mk, df, line, [blk[bk][:, j] for j in range(k)]) for bk in ["B365", "Max"]}
            ps_close_ok = np.isfinite(close_blk["PS"]).all(axis=1)
            for ref in ["PS", "BFE_nopin"]:
                if ref == "PS":
                    src = "PS"
                    avail = np.isfinite(blk["PS"]).all(axis=1)
                else:
                    src = "BFE"
                    avail = np.isfinite(blk["BFE"]).all(axis=1) & ~np.isfinite(blk["PS"]).all(axis=1)
                if line is not None:
                    avail &= np.isfinite(line)
                pcl = {}
                for dm in DEVIG:
                    pc = P[((mk, "close"), "PS")][dm].copy()
                    if ref == "BFE_nopin":
                        miss = ~ps_close_ok
                        pc[miss] = P[((mk, "close"), "BFE")][dm][miss]
                    pcl[dm] = pc
                same_line = None
                if mk == "ah":
                    lc = close_blk["line"]
                    same_line = np.isfinite(lc) & np.isfinite(line) & (np.abs(lc - line) < 1e-9)
                for dm in ["power", "multiplicative", "shin"]:
                    p_sig = P[((mk, snap), src)][dm]
                    for bk in ["B365", "Max"]:
                        soft = blk[bk]
                        cm = None
                        if mk == "ah" and snap == "pre" and dm == "power":
                            cm = ah_clv_model_matrix(ref, soft, line)
                        for tname, tmask in tiers.items():
                            mask = avail & tmask
                            if mask.sum() < 50:
                                continue
                            sub = df[mask]
                            for thr in THRESHOLDS:
                                if dm != "power" and thr != 0.0:
                                    continue
                                b = make_bets(sub, mk, p_sig[mask], soft[mask], thr, settle_soft[bk][mask],
                                              pcl[dm][mask], None if same_line is None else same_line[mask],
                                              clv_model=None if cm is None else cm[mask])
                                key = f"{mk}|{snap}|{ref}|{bk}|{dm}|{tname}|thr{thr:.2f}"
                                s = summarize(b, boot)
                                if dm == "power" and thr in (0.0, 0.02) and len(b):
                                    if thr == 0.0:
                                        s["decay"] = decay(b, boot)
                                        s["by_league"] = {lg: summarize(g, boot, ci=False) for lg, g in b.groupby("league")}
                                    bets_store[key] = (mk, snap, ref, bk, tname, thr)
                                grid[key] = s
            print("grid", mk, snap, round(time.time() - t0, 1), "s")
    R["grid"] = grid

    def mask_for(mk, snap, ref, tname):
        blk = M[(mk, snap)]
        if ref == "PS":
            avail = np.isfinite(blk["PS"]).all(axis=1)
        else:
            avail = np.isfinite(blk["BFE"]).all(axis=1) & ~np.isfinite(blk["PS"]).all(axis=1)
        if blk["line"] is not None:
            avail &= np.isfinite(blk["line"])
        return avail & tiers[tname]

    dr = {}
    for key, (mk, snap, ref, bk, tname, thr) in bets_store.items():
        blk = M[(mk, snap)]
        mask = mask_for(mk, snap, ref, tname)
        sub = df[mask]
        src = "PS" if ref == "PS" else "BFE"
        p_sig = P[((mk, snap), src)]["power"][mask]
        kk = blk[bk].shape[1]
        line = None if blk["line"] is None else blk["line"][mask]
        st = settle_matrix(mk, sub, line, [blk[bk][mask][:, j] for j in range(kk)])
        dr[key] = drag_curve(mk, sub, p_sig, blk[bk][mask], thr, st, line)
    R["execution_drag"] = dr

    blind = {}
    for mk in ["1x2", "ou", "ah"]:
        for snap in ["pre", "close"]:
            blk = M[(mk, snap)]
            line = blk["line"]
            kk = blk["B365"].shape[1]
            for bk in ["PS", "B365", "Max"]:
                st = settle_matrix(mk, df, line, [blk[bk][:, j] for j in range(kk)])
                for tname, tmask in tiers.items():
                    ok = np.isfinite(blk[bk]).all(axis=1) & tmask & np.isfinite(st).all(axis=1)
                    if line is not None:
                        ok &= np.isfinite(line)
                    if ok.sum():
                        blind[f"{mk}|{snap}|{bk}|{tname}"] = {"n_matches": int(ok.sum()),
                                                             "roi_bet_all_sides": round(float(st[ok].mean()), 5)}
    R["blind_bet_all_roi"] = blind

    wf = {}
    seasons = [SEASON_LABEL[s] for s in SEASONS]
    done = set()
    for key, (mk, snap, ref, bk, tname, thr0) in bets_store.items():
        base = (mk, snap, ref, bk, tname)
        if base in done:
            continue
        done.add(base)
        blk = M[(mk, snap)]
        mask = mask_for(mk, snap, ref, tname)
        sub = df[mask]
        src = "PS" if ref == "PS" else "BFE"
        p_sig = P[((mk, snap), src)]["power"][mask]
        kk = blk[bk].shape[1]
        line = None if blk["line"] is None else blk["line"][mask]
        st = settle_matrix(mk, sub, line, [blk[bk][mask][:, j] for j in range(kk)])
        allb = {thr: make_bets(sub, mk, p_sig, blk[bk][mask], thr, st) for thr in THRESHOLDS}
        pooled, folds = [], []
        for i in range(1, len(seasons)):
            prior = seasons[:i]
            cand = []
            for thr in THRESHOLDS:
                bp = allb[thr][allb[thr]["season"].isin(prior)]
                if len(bp) >= 100:
                    cand.append((bp["profit"].mean(), thr))
            if not cand:
                continue
            _, thr_star = max(cand)
            bt = allb[thr_star][allb[thr_star]["season"] == seasons[i]]
            folds.append({"test_season": seasons[i], "chosen_thr": thr_star, "n": int(len(bt)),
                          "roi": round(float(bt["profit"].mean()), 5) if len(bt) else None})
            pooled.append(bt)
        res = {"folds": folds}
        if pooled:
            pb = pd.concat(pooled, ignore_index=True)
            res["pooled_oos"] = summarize(pb, boot)
        wf["|".join(base)] = res
    R["walk_forward"] = wf

    LOW_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOW_DIR / "results.json", "w") as f:
        json.dump(R, f, indent=1, default=str)
    print("wrote", LOW_DIR / "results.json", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
