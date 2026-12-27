#!/usr/bin/env python3
"""Sharp-vs-soft sportsbook line shopping falsification (football-data.co.uk, Big 5 Europe).

$0 offline test. Reads cached CSVs from data/spl94/ (download with --download),
writes data/spl94/results.json. No live capital, no paid APIs.

Usage:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/sharp_soft_book_falsification.py [--download]
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "spl94"
SEASONS = ["2122", "2223", "2324", "2425", "2526", "2627"]
SEASON_LABEL = {"2122": "2021-22", "2223": "2022-23", "2324": "2023-24",
                "2425": "2024-25", "2526": "2025-26", "2627": "2026-27"}
LEAGUES = {"E0": "EPL", "SP1": "La Liga", "D1": "Bundesliga", "I1": "Serie A", "F1": "Ligue 1"}
THRESHOLDS = [0.0, 0.01, 0.02, 0.03, 0.05]
N_BOOT = 2000
SEED = 20261227
OUT = ["H", "D", "A"]


def download() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for s in SEASONS:
        for lg in LEAGUES:
            url = f"https://www.football-data.co.uk/mmz4281/{s}/{lg}.csv"
            dst = DATA / f"{s}_{lg}.csv"
            urllib.request.urlretrieve(url, dst)
            print("downloaded", url, dst.stat().st_size)


def load() -> pd.DataFrame:
    frames = []
    for s in SEASONS:
        for lg in LEAGUES:
            f = DATA / f"{s}_{lg}.csv"
            d = pd.read_csv(f, encoding="utf-8-sig")
            d = d.dropna(how="all")
            d = d[d["FTR"].isin(OUT)].copy()
            d["season"] = SEASON_LABEL[s]
            d["league"] = lg
            d["date"] = pd.to_datetime(d["Date"], dayfirst=True)
            frames.append(d.copy())
    df = pd.concat(frames, ignore_index=True, sort=False)
    df["mid"] = np.arange(len(df))
    return df


def odds_block(df: pd.DataFrame, prefix: str) -> np.ndarray:
    cols = [prefix + o for o in OUT]
    if not all(c in df.columns for c in cols):
        return np.full((len(df), 3), np.nan)
    x = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float).copy()
    bad = ~(x > 1.0).all(axis=1)
    x[bad] = np.nan
    return x


# ---------------------------------------------------------------- devigging
def devig_mult(o: np.ndarray) -> np.ndarray:
    imp = 1.0 / o
    return imp / imp.sum(axis=1, keepdims=True)


def devig_power(o: np.ndarray, iters: int = 80) -> np.ndarray:
    imp = 1.0 / o
    n = len(o)
    lo = np.full(n, 0.2)
    hi = np.full(n, 5.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        s = (imp ** mid[:, None]).sum(axis=1)
        too_big = s > 1.0
        lo = np.where(too_big, mid, lo)
        hi = np.where(too_big, hi, mid)
    k = 0.5 * (lo + hi)
    p = imp ** k[:, None]
    return p / p.sum(axis=1, keepdims=True)


def devig_shin(o: np.ndarray, iters: int = 100) -> np.ndarray:
    imp = 1.0 / o
    B = imp.sum(axis=1, keepdims=True)
    n = len(o)

    def probs(z):
        z = z[:, None]
        return (np.sqrt(z ** 2 + 4.0 * (1.0 - z) * imp ** 2 / B) - z) / (2.0 * (1.0 - z))

    lo = np.zeros(n)
    hi = np.full(n, 0.4)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        s = probs(mid).sum(axis=1)
        too_big = s > 1.0
        lo = np.where(too_big, mid, lo)
        hi = np.where(too_big, hi, mid)
    p = probs(0.5 * (lo + hi))
    return p / p.sum(axis=1, keepdims=True)


DEVIG = {"multiplicative": devig_mult, "power": devig_power, "shin": devig_shin}


def outcome_index(ftr: pd.Series) -> np.ndarray:
    return ftr.map({"H": 0, "D": 1, "A": 2}).to_numpy()


def logloss(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    oh = np.eye(3)[y]
    return float(np.mean(((p - oh) ** 2).sum(axis=1)))


def calib_table(p: np.ndarray, y: np.ndarray) -> list[dict]:
    oh = np.eye(3)[y]
    pp = p.ravel()
    yy = oh.ravel()
    bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
    rows = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (pp >= a) & (pp < b)
        if m.sum() == 0:
            continue
        rows.append({"bin": f"{a:.1f}-{min(b, 1):.1f}", "n": int(m.sum()),
                     "pred": round(float(pp[m].mean()), 4),
                     "obs": round(float(yy[m].mean()), 4),
                     "gap": round(float(yy[m].mean() - pp[m].mean()), 4)})
    return rows


def ece(p: np.ndarray, y: np.ndarray) -> float:
    t = calib_table(p, y)
    n = sum(r["n"] for r in t)
    return float(sum(r["n"] * abs(r["gap"]) for r in t) / n)


# ---------------------------------------------------------------- bootstrap
class Boot:
    """Cluster bootstrap. Weight matrices cached per (cluster key, cluster set)."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.cache: dict = {}

    def weights(self, clusters: np.ndarray, key: str):
        uniq, inv = np.unique(clusters, return_inverse=True)
        ck = (key, tuple(uniq.tolist()))
        if ck not in self.cache:
            k = len(uniq)
            idx = self.rng.integers(0, k, size=(N_BOOT, k))
            W = np.zeros((N_BOOT, k))
            for b in range(N_BOOT):
                W[b] = np.bincount(idx[b], minlength=k)
            self.cache[ck] = W
        return self.cache[ck], inv


def ci_ratio(num: np.ndarray, den: np.ndarray, clusters: np.ndarray, boot: Boot, key: str):
    if len(num) == 0 or den.sum() == 0:
        return [None, None]
    W, inv = boot.weights(clusters, key)
    k = W.shape[1]
    cn = np.bincount(inv, weights=num, minlength=k)
    cd = np.bincount(inv, weights=den, minlength=k)
    bn = W @ cn
    bd = W @ cd
    ok = bd > 0
    r = bn[ok] / bd[ok]
    return [round(float(np.percentile(r, 2.5)), 5), round(float(np.percentile(r, 97.5)), 5)]


def max_drawdown(profit_by_date: pd.Series) -> float:
    c = profit_by_date.cumsum().to_numpy()
    peak = np.maximum.accumulate(np.concatenate([[0.0], c]))[1:]
    return float(np.max(peak - c)) if len(c) else 0.0


def summarize(bets: pd.DataFrame, boot: Boot, with_ci: bool = True) -> dict:
    n = len(bets)
    if n == 0:
        return {"n_bets": 0}
    prof = bets["profit"].to_numpy(float).copy()
    roi = prof.sum() / n
    daily = bets.groupby("date")["profit"].sum().sort_index()
    dcount = bets.groupby("date").size()
    droi = (daily / dcount.loc[daily.index])
    sharpe_bet = float(prof.mean() / prof.std(ddof=1)) if n > 1 and prof.std(ddof=1) > 0 else None
    sharpe_day = float(droi.mean() / droi.std(ddof=1)) if len(droi) > 1 and droi.std(ddof=1) > 0 else None
    res = {
        "n_bets": int(n),
        "n_matches": int(bets["mid"].nunique()),
        "hit_rate": round(float((prof > 0).mean()), 4),
        "avg_odds": round(float(bets["odds"].mean()), 3),
        "roi": round(float(roi), 5),
        "profit_units": round(float(prof.sum()), 2),
        "sharpe_per_bet": None if sharpe_bet is None else round(sharpe_bet, 4),
        "sharpe_per_day": None if sharpe_day is None else round(sharpe_day, 4),
        "max_dd_units": round(max_drawdown(daily), 2),
        "betting_days": int(len(daily)),
    }
    if "ev" in bets.columns:
        res["ev_mean"] = round(float(bets["ev"].mean()), 5)
    if "clv" in bets.columns and bets["clv"].notna().any():
        c = bets["clv"].dropna()
        res["clv_mean"] = round(float(c.mean()), 5)
        res["clv_pos_share"] = round(float((c > 0).mean()), 4)
    if with_ci and n >= 20:
        dates = bets["date"].astype(str).to_numpy()
        ones = np.ones(n)
        res["roi_ci95_day"] = ci_ratio(prof, ones, dates, boot, "day")
        res["roi_ci95_season"] = ci_ratio(prof, ones, bets["season"].to_numpy(), boot, "season")
        if "clv" in bets.columns and bets["clv"].notna().sum() >= 20:
            m = bets["clv"].notna().to_numpy()
            res["clv_ci95_day"] = ci_ratio(bets["clv"].to_numpy(float)[m], ones[m], dates[m], boot, "day")
    return res


def make_bets(df: pd.DataFrame, p_sig: np.ndarray, soft: np.ndarray, thr: float,
              p_close: np.ndarray | None, exec_odds: np.ndarray | None = None,
              select_on_exec: bool = False) -> pd.DataFrame:
    """Long-format bets: one row per (match, outcome) with EV >= thr."""
    y = outcome_index(df["FTR"])
    rows = []
    for j in range(3):
        o = soft[:, j]
        ev = p_sig[:, j] * o - 1.0
        if exec_odds is not None and select_on_exec:
            ev_sel = p_sig[:, j] * exec_odds[:, j] - 1.0
        else:
            ev_sel = ev
        m = np.isfinite(ev_sel) & np.isfinite(p_sig[:, j]) & np.isfinite(o) & (ev_sel >= thr)
        if not m.any():
            continue
        settle = o if exec_odds is None else exec_odds[:, j]
        win = y[m] == j
        prof = np.where(win, settle[m] - 1.0, -1.0)
        r = pd.DataFrame({
            "mid": df["mid"].to_numpy()[m],
            "date": df["date"].to_numpy()[m],
            "season": df["season"].to_numpy()[m],
            "league": df["league"].to_numpy()[m],
            "outcome": OUT[j],
            "odds": o[m],
            "settle_odds": settle[m],
            "p": p_sig[:, j][m],
            "ev": ev[m],
            "profit": prof,
        })
        if p_close is not None:
            r["clv"] = p_close[:, j][m] * o[m] - 1.0
        rows.append(r)
    if not rows:
        return pd.DataFrame(columns=["mid", "date", "season", "league", "outcome", "odds", "profit", "ev"])
    return pd.concat(rows, ignore_index=True).sort_values(["date", "mid"]).reset_index(drop=True)


def kelly_sim(bets: pd.DataFrame, frac: float = 0.25, bank0: float = 1000.0) -> dict:
    if len(bets) == 0:
        return {}
    b = bets.sort_values(["date", "mid"]).copy()
    b["f"] = frac * np.clip(b["ev"], 0, None) / (b["odds"] - 1.0)
    bank = bank0
    peak = bank0
    mdd = 0.0
    stakes = []
    for _, g in b.groupby("date", sort=True):
        start = bank
        day_pl = 0.0
        for _, r in g.iterrows():
            st = start * r["f"]
            stakes.append(st)
            day_pl += st * r["profit"]
        bank += day_pl
        peak = max(peak, bank)
        mdd = max(mdd, (peak - bank) / peak if peak > 0 else 0)
        if bank <= 0:
            break
    st = np.array(stakes)
    turn = st.sum()
    return {
        "bank0": bank0,
        "final_bank": round(float(bank), 2),
        "growth": round(float(bank / bank0 - 1), 4),
        "turnover": round(float(turn), 2),
        "roi_on_turnover": round(float((bank - bank0) / turn), 5) if turn > 0 else None,
        "median_stake": round(float(np.median(st)), 2),
        "mean_stake": round(float(st.mean()), 2),
        "max_stake": round(float(st.max()), 2),
        "max_dd_frac": round(float(mdd), 4),
        "mean_quarter_kelly_frac": round(float(b["f"].mean()), 5),
    }


KEEP = ("n_bets", "roi", "roi_ci95_day", "clv_mean", "profit_units")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    if args.download:
        download()
    rng = np.random.default_rng(SEED)
    boot = Boot(rng)
    df = load()
    R: dict = {"n_rows_total": int(len(df))}

    blocks = {k: odds_block(df, k) for k in
              ["PS", "PSC", "BFE", "BFEC", "B365", "B365C", "WH", "WHC", "Max", "MaxC", "Avg", "AvgC"]}
    cov = {}
    for s, g in df.groupby("season"):
        idx = g.index.to_numpy()
        cov[s] = {"matches": int(len(g))}
        for k, x in blocks.items():
            cov[s][k] = int(np.isfinite(x[idx]).all(axis=1).sum())
    R["coverage"] = cov
    R["date_range"] = [str(df["date"].min().date()), str(df["date"].max().date())]

    # ---------------------------------------------------------- devig comparison
    y = outcome_index(df["FTR"])
    devig_res = {}
    probs: dict = {}
    for src in ["PS", "PSC", "BFE", "BFEC"]:
        x = blocks[src]
        ok = np.isfinite(x).all(axis=1)
        probs[src] = {}
        devig_res[src] = {"n": int(ok.sum()),
                          "overround_mean": round(float((1 / x[ok]).sum(axis=1).mean()), 5) if ok.any() else None}
        for name, fn in DEVIG.items():
            p = np.full_like(x, np.nan)
            if ok.any():
                p[ok] = fn(x[ok])
            probs[src][name] = p
            if ok.any():
                devig_res[src][name] = {
                    "logloss": round(logloss(p[ok], y[ok]), 5),
                    "brier": round(brier(p[ok], y[ok]), 5),
                    "ece": round(ece(p[ok], y[ok]), 5),
                }
    for src in ["PS", "PSC"]:
        ok = np.isfinite(blocks[src]).all(axis=1)
        base = probs[src]["multiplicative"]
        for name in ["power", "shin"]:
            p = probs[src][name]
            d = (-np.log(p[ok, y[ok]])) - (-np.log(base[ok, y[ok]]))
            dates = df["date"].astype(str).to_numpy()[ok]
            devig_res[src][name]["dll_vs_mult"] = round(float(d.mean()), 6)
            devig_res[src][name]["dll_vs_mult_ci95_day"] = ci_ratio(d, np.ones(len(d)), dates, boot, "day")
    best = min(["multiplicative", "power", "shin"], key=lambda m: devig_res["PSC"][m]["logloss"])
    R["devig"] = devig_res
    R["devig_selected"] = best
    okc = np.isfinite(blocks["PSC"]).all(axis=1)
    oko = np.isfinite(blocks["PS"]).all(axis=1)
    R["calibration_pinnacle_close"] = {m: calib_table(probs["PSC"][m][okc], y[okc]) for m in DEVIG}
    R["calibration_pinnacle_open"] = {best: calib_table(probs["PS"][best][oko], y[oko])}

    base_roi = {}
    for k in ["PS", "PSC", "B365", "B365C", "WH", "WHC", "Max", "MaxC", "Avg", "AvgC", "BFE", "BFEC"]:
        x = blocks[k]
        ok = np.isfinite(x).all(axis=1)
        if not ok.any():
            continue
        prof = np.where(np.arange(3)[None, :] == y[ok][:, None], x[ok] - 1, -1.0)
        base_roi[k] = {"n_matches": int(ok.sum()), "roi_bet_all_outcomes": round(float(prof.mean()), 5)}
    R["blind_bet_all_roi"] = base_roi

    # ---------------------------------------------------------- Max composition audit
    maxaud = {}
    for s, g in df.groupby("season"):
        idx = g.index.to_numpy()
        row = {}
        for mx, ps, bfe, b365 in [("Max", "PS", "BFE", "B365"), ("MaxC", "PSC", "BFEC", "B365C")]:
            M, P, E, B = blocks[mx][idx], blocks[ps][idx], blocks[bfe][idx], blocks[b365][idx]
            okm = np.isfinite(M).all(axis=1)
            okp = np.isfinite(P).all(axis=1) & okm
            if okp.any():
                row[f"{mx}_ge_pinnacle_share"] = round(float((M[okp] >= P[okp] - 1e-9).mean()), 4)
                row[f"{mx}_eq_pinnacle_share"] = round(float((np.abs(M[okp] - P[okp]) < 1e-9).mean()), 4)
            oke = np.isfinite(E).all(axis=1) & okm
            if oke.any():
                row[f"{mx}_ge_betfair_exch_share"] = round(float((M[oke] >= E[oke] - 1e-9).mean()), 4)
            okb = np.isfinite(B).all(axis=1) & okm
            row[f"{mx}_eq_b365_share"] = round(float((np.abs(M[okb] - B[okb]) < 1e-9).mean()), 4)
            row[f"{mx}_overround"] = round(float((1 / M[okm]).sum(axis=1).mean()), 4)
        maxaud[s] = row
    R["max_composition_audit"] = maxaud

    # ---------------------------------------------------------- grids
    def run_grid(sig_src, timing_soft, close_src, label, devig_methods=("selected",), mask=None) -> dict:
        out = {}
        for dm in devig_methods:
            mname = best if dm == "selected" else dm
            p_sig_all = probs[sig_src][mname]
            p_close_all = probs[close_src][mname] if close_src else None
            for book, col in timing_soft.items():
                soft = blocks[col]
                key = f"{label}|{book}|{mname}"
                out[key] = {}
                sub = df if mask is None else df[mask]
                ps_ = p_sig_all if mask is None else p_sig_all[mask]
                so = soft if mask is None else soft[mask]
                pc = None if p_close_all is None else (p_close_all if mask is None else p_close_all[mask])
                for thr in THRESHOLDS:
                    bets = make_bets(sub, ps_, so, thr, pc)
                    s = summarize(bets, boot)
                    if len(bets):
                        s["by_season"] = {ss: summarize(gb, boot) for ss, gb in bets.groupby("season")}
                        s["by_league"] = {ll: summarize(gb, boot) for ll, gb in bets.groupby("league")}
                        s["by_outcome"] = {oo: summarize(gb, boot, with_ci=False) for oo, gb in bets.groupby("outcome")}
                        ob = pd.cut(bets["odds"], [1, 1.5, 2, 3, 5, 100])
                        s["by_odds"] = {str(kk): summarize(gb, boot, with_ci=False)
                                        for kk, gb in bets.groupby(ob, observed=True)}
                    out[key][f"{thr:.2f}"] = s
        return out

    R["test1_open"] = run_grid("PS", {"B365": "B365", "WH": "WH", "Max": "Max", "Avg": "Avg"}, "PSC", "openPS",
                               devig_methods=("multiplicative", "power", "shin"))
    R["test2_close"] = run_grid("PSC", {"B365C": "B365C", "WHC": "WHC", "MaxC": "MaxC", "AvgC": "AvgC"}, "PSC", "closePSC",
                                devig_methods=("multiplicative", "power", "shin"))

    overlap = np.isfinite(blocks["PSC"]).all(axis=1) & np.isfinite(blocks["BFEC"]).all(axis=1) \
        & np.isfinite(blocks["PS"]).all(axis=1) & np.isfinite(blocks["BFE"]).all(axis=1)
    if overlap.any():
        yy = y[overlap]
        R["bfe_proxy_validation"] = {
            "n_overlap": int(overlap.sum()),
            "logloss_pinnacle_close": round(logloss(probs["PSC"][best][overlap], yy), 5),
            "logloss_bfe_close": round(logloss(probs["BFEC"][best][overlap], yy), 5),
            "logloss_pinnacle_open": round(logloss(probs["PS"][best][overlap], yy), 5),
            "logloss_bfe_open": round(logloss(probs["BFE"][best][overlap], yy), 5),
            "mean_abs_prob_diff_close": round(float(np.abs(probs["PSC"][best][overlap] - probs["BFEC"][best][overlap]).mean()), 5),
            "corr_close": round(float(np.corrcoef(probs["PSC"][best][overlap].ravel(), probs["BFEC"][best][overlap].ravel())[0, 1]), 5),
        }
    no_pin_close = ~np.isfinite(blocks["PSC"]).all(axis=1)
    no_pin_open = ~np.isfinite(blocks["PS"]).all(axis=1)
    R["n_no_pinnacle_open"] = int(no_pin_open.sum())
    R["bfe_proxy_post_pinnacle_open"] = run_grid("BFE", {"B365": "B365", "Max": "Max", "Avg": "Avg"}, "BFEC",
                                                 "openBFE_noPin", mask=no_pin_open)
    R["bfe_proxy_post_pinnacle_close"] = run_grid("BFEC", {"B365C": "B365C", "MaxC": "MaxC", "AvgC": "AvgC"}, "BFEC",
                                                  "closeBFE_noPin", mask=no_pin_close)
    R["bfe_proxy_all_open"] = run_grid("BFE", {"B365": "B365", "Max": "Max"}, "BFEC", "openBFE_all")
    R["bfe_proxy_all_close"] = run_grid("BFEC", {"B365C": "B365C", "MaxC": "MaxC"}, "BFEC", "closeBFE_all")

    # ---------------------------------------------------------- walk-forward threshold selection
    def walk_forward(sig_src, soft_col, close_src):
        p_sig = probs[sig_src][best]
        soft = blocks[soft_col]
        pc = probs[close_src][best] if close_src else None
        allb = {thr: make_bets(df, p_sig, soft, thr, pc) for thr in THRESHOLDS}
        seasons = [SEASON_LABEL[s] for s in SEASONS]
        rows = []
        pooled = []
        for i in range(1, len(seasons)):
            prior = seasons[:i]
            cand = []
            for thr in THRESHOLDS:
                b = allb[thr]
                bp = b[b["season"].isin(prior)]
                if len(bp) >= 100:
                    cand.append((bp["profit"].mean(), thr))
            if not cand:
                continue
            best_prior, thr_star = max(cand)
            b = allb[thr_star]
            bt = b[b["season"] == seasons[i]]
            s = summarize(bt, boot)
            rows.append({"test_season": seasons[i], "chosen_thr": thr_star,
                         "prior_roi": round(float(best_prior), 5),
                         **{k: v for k, v in s.items() if k in KEEP}})
            pooled.append(bt)
        res = {"folds": rows}
        if pooled:
            pb = pd.concat(pooled, ignore_index=True)
            res["pooled_oos"] = summarize(pb, boot)
        return res

    R["walk_forward"] = {
        "open_B365": walk_forward("PS", "B365", "PSC"),
        "open_WH": walk_forward("PS", "WH", "PSC"),
        "open_Max": walk_forward("PS", "Max", "PSC"),
        "close_B365C": walk_forward("PSC", "B365C", "PSC"),
        "close_MaxC": walk_forward("PSC", "MaxC", "PSC"),
    }

    # ---------------------------------------------------------- Test 3: execution drag
    drag = {}
    for label, sig_src, books, close_src in [
        ("open", "PS", {"B365": "B365", "WH": "WH", "Max": "Max"}, "PSC"),
        ("close", "PSC", {"B365C": "B365C", "MaxC": "MaxC"}, "PSC"),
    ]:
        p_sig = probs[sig_src][best]
        pc = probs[close_src][best]
        for book, col in books.items():
            soft = blocks[col]
            for thr in [0.0, 0.02, 0.03, 0.05]:
                base_bets = make_bets(df, p_sig, soft, thr, pc)
                if len(base_bets) == 0:
                    continue
                key = f"{label}|{book}|thr{thr:.2f}"
                drag[key] = {}
                grid = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05]
                curve = []
                for d in grid:
                    ex = soft * (1.0 - d)
                    b_same = make_bets(df, p_sig, soft, thr, pc, exec_odds=ex, select_on_exec=False)
                    b_re = make_bets(df, p_sig, soft, thr, pc, exec_odds=ex, select_on_exec=True)
                    sa = summarize(b_same, boot, with_ci=(d in (0.0, 0.01, 0.02, 0.03)))
                    sb = summarize(b_re, boot, with_ci=False)
                    drag[key][f"{d:.3f}"] = {
                        "same_selection": {k: sa.get(k) for k in ("n_bets", "roi", "roi_ci95_day", "profit_units")},
                        "reselected": {k: sb.get(k) for k in ("n_bets", "roi", "profit_units")},
                    }
                    curve.append((d, sa["roi"]))
                be = None
                for (d0, r0), (d1, r1) in zip(curve[:-1], curve[1:]):
                    if r0 >= 0 > r1:
                        be = d0 + (d1 - d0) * r0 / (r0 - r1)
                        break
                if curve[0][1] < 0:
                    be = 0.0
                drag[key]["breakeven_drag_same_selection"] = None if be is None else round(float(be), 4)
                drag[key]["base_roi"] = curve[0][1]
    R["test3_execution_drag"] = drag

    # ---------------------------------------------------------- Test 4: practicality
    prac = {}
    for label, sig_src, col, close_src in [
        ("open_B365", "PS", "B365", "PSC"), ("open_WH", "PS", "WH", "PSC"), ("open_Max", "PS", "Max", "PSC"),
        ("close_B365C", "PSC", "B365C", "PSC"), ("close_MaxC", "PSC", "MaxC", "PSC"),
    ]:
        p_sig = probs[sig_src][best]
        for thr in [0.0, 0.02, 0.03, 0.05]:
            bets = make_bets(df, p_sig, blocks[col], thr, probs[close_src][best])
            if len(bets) == 0:
                continue
            nseas = bets["season"].nunique()
            per_season = bets.groupby("season").agg(n=("profit", "size"), profit=("profit", "sum"))
            span_weeks = (bets["date"].max() - bets["date"].min()).days / 7 + 1
            prac[f"{label}|thr{thr:.2f}"] = {
                "n_bets": int(len(bets)),
                "seasons_covered": int(nseas),
                "bets_per_season_avg": round(float(len(bets) / nseas), 1),
                "bets_per_week_avg": round(float(len(bets) / span_weeks), 2),
                "flat_roi": round(float(bets["profit"].mean()), 5),
                "flat_profit_units_per_season": round(float(bets["profit"].sum() / nseas), 2),
                "flat_profit_usd_per_season": {f"stake_{st}": round(float(st * bets["profit"].sum() / nseas), 2) for st in (10, 50, 100)},
                "per_season": {s: {"n": int(r["n"]), "profit_units": round(float(r["profit"]), 2)} for s, r in per_season.iterrows()},
                "quarter_kelly_1000": kelly_sim(bets, 0.25, 1000.0),
            }
    R["test4_practicality"] = prac

    # ---------------------------------------------------------- decay trend
    decay = {}
    for label, sig_src, col in [("open_B365", "PS", "B365"), ("open_Max", "PS", "Max"), ("open_WH", "PS", "WH"),
                                ("close_B365C", "PSC", "B365C"), ("close_MaxC", "PSC", "MaxC")]:
        p_sig = probs[sig_src][best]
        for thr in [0.0, 0.02]:
            bets = make_bets(df, p_sig, blocks[col], thr, None)
            if len(bets) == 0:
                continue
            order = {SEASON_LABEL[s]: i for i, s in enumerate(SEASONS)}
            xs = bets["season"].map(order).to_numpy(float).copy()
            pf = bets["profit"].to_numpy(float).copy()
            xm = xs - xs.mean()
            slope = float((xm * (pf - pf.mean())).sum() / (xm ** 2).sum())
            dates = bets["date"].astype(str).to_numpy()
            W, inv = boot.weights(dates, "day")
            k = W.shape[1]
            a = np.bincount(inv, weights=xm * pf, minlength=k)
            b_ = np.bincount(inv, weights=xm, minlength=k)
            c = np.bincount(inv, weights=xm ** 2, minlength=k)
            n_c = np.bincount(inv, weights=np.ones(len(xs)), minlength=k)
            pf_c = np.bincount(inv, weights=pf, minlength=k)
            slopes = []
            for r_ in range(N_BOOT):
                w = W[r_]
                N = w @ n_c
                mx = (w @ b_) / N
                mp = (w @ pf_c) / N
                num = (w @ a) - N * mx * mp
                den = (w @ c) - N * mx ** 2
                slopes.append(num / den if den > 0 else np.nan)
            slopes = np.array(slopes)
            decay[f"{label}|thr{thr:.2f}"] = {
                "season_roi": {s: round(float(g["profit"].mean()), 5) for s, g in bets.groupby("season")},
                "season_n": {s: int(len(g)) for s, g in bets.groupby("season")},
                "slope_roi_per_season": round(slope, 5),
                "slope_ci95_day": [round(float(np.nanpercentile(slopes, 2.5)), 5),
                                   round(float(np.nanpercentile(slopes, 97.5)), 5)],
            }
    R["decay_trend"] = decay

    # ---------------------------------------------------------- robustness: realized ROI vs CLV-implied expectation, longshots, early vs late
    robust = {}
    for dm in ["multiplicative", "power", "shin"]:
        for label, sig_src, books, cl in [("open", "PS", ["B365", "WH", "Max"], "PSC"),
                                          ("close", "PSC", ["B365C", "WHC", "MaxC"], "PSC")]:
            p_sig = probs[sig_src][dm]
            p_cl = probs[cl][dm]
            for bk in books:
                for thr in [0.0, 0.02]:
                    bets = make_bets(df, p_sig, blocks[bk], thr, p_cl)
                    if len(bets) == 0:
                        continue
                    prof = bets["profit"].to_numpy(float)
                    clv = bets["clv"].to_numpy(float)
                    dates = bets["date"].astype(str).to_numpy()
                    ls = (bets["odds"] > 5).to_numpy()
                    fav = (bets["odds"] <= 3).to_numpy()
                    d = prof - clv
                    early = bets["season"].isin(["2021-22", "2022-23"]).to_numpy()
                    row = {
                        "n": int(len(bets)),
                        "roi": round(float(prof.mean()), 5),
                        "clv": round(float(np.nanmean(clv)), 5),
                        "roi_minus_clv": round(float(np.nanmean(d)), 5),
                        "roi_minus_clv_ci95_day": ci_ratio(d, np.ones(len(d)), dates, boot, "day"),
                        "clv_expected_wins": round(float(np.nansum((clv + 1) / bets["odds"].to_numpy(float))), 1),
                        "actual_wins": int((prof > 0).sum()),
                        "longshot_odds_gt5": {"n": int(ls.sum()),
                                              "roi": round(float(prof[ls].mean()), 5) if ls.any() else None,
                                              "clv": round(float(np.nanmean(clv[ls])), 5) if ls.any() else None},
                        "fav_odds_le3": {"n": int(fav.sum()),
                                         "roi": round(float(prof[fav].mean()), 5) if fav.any() else None,
                                         "clv": round(float(np.nanmean(clv[fav])), 5) if fav.any() else None},
                    }
                    for nm, m in [("early_2021_23", early), ("late_2023_26", ~early)]:
                        if m.sum():
                            row[nm] = {"n": int(m.sum()), "roi": round(float(prof[m].mean()), 5),
                                       "roi_ci95_day": ci_ratio(prof[m], np.ones(int(m.sum())), dates[m], boot, "day"),
                                       "clv": round(float(np.nanmean(clv[m])), 5)}
                    robust[f"{label}|{bk}|{dm}|thr{thr:.2f}"] = row
    R["robustness_roi_vs_clv"] = robust

    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / "results.json", "w") as f:
        json.dump(R, f, indent=1, default=str)
    print("wrote", DATA / "results.json", "devig_selected", best)


if __name__ == "__main__":
    main()
