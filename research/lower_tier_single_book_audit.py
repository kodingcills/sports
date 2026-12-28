#!/usr/bin/env python3
"""Single-book decomposition of lower-tier soccer market-max line shopping (follow-up to 28c41d2).

$0 offline audit on the 84 cached football-data.co.uk lower-tier CSVs in data/spl97/.
No downloads, no live capital, no paid APIs. Writes data/spl100/results.json (gitignored).

Question: is the lower-tier market-max (Max) edge an executable single-book or 2-3 book edge,
or a non-executable multi-book / outlier-panel artifact?

Sharp reference: Pinnacle, power devig (multiplicative and Shin as checks), same snapshot.
Bet rule: bet side j at the book's price if p_sharp_j * odds_j - 1 >= 0. Flat 1-unit stakes.
Uncertainty: match-day clustered bootstrap, 2,000 resamples.

Usage:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/lower_tier_single_book_audit.py
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOW_DIR = ROOT / "data" / "spl97"
OUT_DIR = ROOT / "data" / "spl100"

spec = importlib.util.spec_from_file_location(
    "lt", ROOT / "research" / "lower_tier_ah_totals_falsification.py")
lt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lt)

SEASONS = ["2122", "2223", "2324", "2425", "2526", "2627"]
SEASON_LABEL = {"2122": "2021-22", "2223": "2022-23", "2324": "2023-24",
                "2425": "2024-25", "2526": "2025-26", "2627": "2026-27"}
EARLY = ["2021-22", "2022-23"]
LATE = ["2024-25", "2025-26", "2026-27"]
LOW = lt.LOW

BOOK_NAMES = {
    "B365": "Bet365", "BW": "Bet&Win", "IW": "Interwetten", "PS": "Pinnacle",
    "WH": "William Hill", "VC": "VC Bet (now BetVictor)", "BF": "Betfair Sportsbook",
    "1XB": "1xBet", "BFD": "Betfred", "BMGM": "BetMGM", "BV": "BetVictor",
    "CL": "Coral", "LB": "Ladbrokes", "PP": "Paddy Power",
    "SKB": "SKB (not in football-data notes; likely Sky Bet)",
    "BFE": "Betfair Exchange", "Max": "Market maximum", "Avg": "Market average",
}
BOOKS_1X2 = ["B365", "BW", "IW", "PS", "WH", "VC", "BF", "1XB", "BFD", "BMGM", "BV",
             "CL", "LB", "PP", "SKB", "BFE", "Max", "Avg"]
SOFT = [b for b in BOOKS_1X2 if b not in ("PS", "BFE", "Max", "Avg")]

PORTFOLIOS = {
    "P2_B365_BW": ["B365", "BW"],
    "P3_B365_BW_WH": ["B365", "BW", "WH"],
    "P3_B365_BW_VC": ["B365", "BW", "VC"],
    "P3_B365_BW_BV": ["B365", "BW", "BV"],
    "P3_B365_BFD_BV": ["B365", "BFD", "BV"],
    "P3_B365_BW_BFD": ["B365", "BW", "BFD"],
    "ALL_NAMED_SOFT": SOFT,
}


def load() -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(str(LOW_DIR / "*.csv"))):
        s, lg = os.path.basename(f)[:-4].split("_")
        if lg not in LOW:
            continue
        d = pd.read_csv(f, encoding="utf-8-sig", on_bad_lines="skip").dropna(how="all")
        d = d[d["FTR"].isin(["H", "D", "A"]) & d["FTHG"].notna() & d["FTAG"].notna()].copy()
        d["season"] = SEASON_LABEL[s]
        d["league"] = lg
        d["date"] = pd.to_datetime(d["Date"], dayfirst=True, format="mixed")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True, sort=False).copy()
    df["mid"] = np.arange(len(df))
    df["FTHG"] = df["FTHG"].astype(int)
    df["FTAG"] = df["FTAG"].astype(int)
    return df


def get1x2(df, b, snap):
    c = "C" if snap == "close" else ""
    return lt.cols(df, [f"{b}{c}H", f"{b}{c}D", f"{b}{c}A"])


def get_ou(df, b, snap):
    c = "C" if snap == "close" else ""
    return lt.cols(df, [f"{b}{c}>2.5", f"{b}{c}<2.5"])


def get_ah(df, b, snap):
    c = "C" if snap == "close" else ""
    return lt.cols(df, [f"{b}{c}AHH", f"{b}{c}AHA"])


def nanmax_stack(arrs):
    st = np.stack(arrs, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmax(st, axis=0)


def inventory(df) -> dict:
    inv = {}
    for mk in ["1x2", "ou", "ah"]:
        books = BOOKS_1X2 if mk == "1x2" else ["B365", "P", "BFE", "Max", "Avg"]
        getter = {"1x2": get1x2, "ou": get_ou, "ah": get_ah}[mk]
        for b in books:
            for snap in ["pre", "close"]:
                x = getter(df, b, snap)
                ok = np.isfinite(x).all(axis=1)
                if not ok.any():
                    continue
                cov = {}
                for se, g in df.groupby("season"):
                    m = ok[g.index.to_numpy()]
                    if m.any():
                        dd = g.loc[m, "date"]
                        cov[se] = {"n": int(m.sum()), "of": int(len(g)),
                                   "first": str(dd.min().date()), "last": str(dd.max().date())}
                over = (1.0 / x[ok]).sum(axis=1)
                inv[f"{mk}|{snap}|{b}"] = {
                    "name": BOOK_NAMES.get(b, "Pinnacle" if b == "P" else b),
                    "n_total": int(ok.sum()),
                    "first": str(df.loc[ok, "date"].min().date()),
                    "last": str(df.loc[ok, "date"].max().date()),
                    "mean_overround": round(float(over.mean()), 4),
                    "by_season": cov,
                }
    return inv


def split_stats(b: pd.DataFrame, boot) -> dict:
    out = {}
    for nm, ss in [("early_2021_23", EARLY), ("mid_2023_24", ["2023-24"]), ("late_2024_26", LATE)]:
        g = b[b["season"].isin(ss)]
        if len(g) == 0:
            out[nm] = {"n_bets": 0}
            continue
        r = {"n_bets": int(len(g)), "roi": round(float(g["profit"].mean()), 5)}
        if len(g) >= 20:
            r["roi_ci95_day"] = lt.ci_ratio(g["profit"].to_numpy(float), np.ones(len(g)),
                                           g["date"].astype(str).to_numpy(), boot, "day")
        if "clv" in g and g["clv"].notna().any():
            r["clv"] = round(float(g["clv"].mean()), 5)
        out[nm] = r
    by = {}
    for se, g in b.groupby("season"):
        by[se] = {"n_bets": int(len(g)), "roi": round(float(g["profit"].mean()), 5),
                  "clv": round(float(g["clv"].mean()), 5) if "clv" in g and g["clv"].notna().any() else None}
    out["by_season"] = by
    return out


def drag(market, sub, p_sig, price, settle, line) -> dict:
    res = {}
    for d in [0.0, 0.005, 0.01, 0.02]:
        ex = 1.0 + (price - 1.0) * (1.0 - d)
        st = lt.settle_matrix(market, sub, line, [ex[:, j] for j in range(ex.shape[1])])
        bb = lt.make_bets(sub, market, p_sig, price, 0.0, settle, settle_exec=st)
        res[f"{d:.3f}"] = round(float(bb["profit"].mean()), 5) if len(bb) else None
    be = None
    if res["0.000"] is not None and res["0.000"] > 0:
        prev = (0.0, res["0.000"])
        for d in np.arange(0.0025, 0.2001, 0.0025):
            ex = 1.0 + (price - 1.0) * (1.0 - d)
            st = lt.settle_matrix(market, sub, line, [ex[:, j] for j in range(ex.shape[1])])
            bb = lt.make_bets(sub, market, p_sig, price, 0.0, settle, settle_exec=st)
            r = float(bb["profit"].mean())
            if r <= 0:
                be = prev[0] + (d - prev[0]) * prev[1] / (prev[1] - r)
                break
            prev = (d, r)
        if be is None:
            be = ">0.20"
    elif res["0.000"] is not None:
        be = 0.0
    res["breakeven_drag"] = be if isinstance(be, str) or be is None else round(float(be), 4)
    return res


def score(df, market, snap, price, p_sig, p_close, settle, line, boot, mask,
          close_same_line=None, alt_probs=None) -> dict:
    sub = df[mask]
    pr = price[mask]
    ps = p_sig[mask]
    pc = None if p_close is None else p_close[mask]
    st = settle[mask]
    csl = None if close_same_line is None else close_same_line[mask]
    ln = None if line is None else line[mask]
    b = lt.make_bets(sub, market, ps, pr, 0.0, st, p_close=pc, close_same_line=csl)
    res = lt.summarize(b, boot)
    res["n_matches_priced_with_pinnacle_ref"] = int((np.isfinite(price).all(axis=1) & mask).sum())
    if len(b) == 0:
        return res
    res.update(split_stats(b, boot))
    res["drag"] = drag(market, sub, ps, pr, st, ln)
    if alt_probs is not None:
        res["devig_sensitivity"] = {}
        for nm, pa in alt_probs.items():
            bb = lt.make_bets(sub, market, pa[mask], pr, 0.0, st)
            res["devig_sensitivity"][nm] = {
                "n_bets": int(len(bb)),
                "roi": round(float(bb["profit"].mean()), 5) if len(bb) else None,
                "roi_ci95_day": lt.ci_ratio(bb["profit"].to_numpy(float), np.ones(len(bb)),
                                           bb["date"].astype(str).to_numpy(), boot, "day")
                if len(bb) >= 20 else None,
            }
    return res


def max_source(df, mx, named: dict) -> dict:
    ok = np.isfinite(mx).all(axis=1)
    names = [k for k, v in named.items() if np.isfinite(v).any()]
    st = np.stack([named[k] for k in names], axis=0)
    nmax = nanmax_stack([named[k] for k in names])
    has_named = np.isfinite(nmax).all(axis=1)
    out = {}
    for se in ["ALL"] + [SEASON_LABEL[s] for s in SEASONS]:
        m = ok & has_named
        if se != "ALL":
            m &= (df["season"] == se).to_numpy()
        if not m.any():
            continue
        M = mx[m]
        N = nmax[m]
        above = M > N + 1e-9
        below = M < N - 1e-9
        ties = {names[i]: float((np.abs(st[i][m] - M) < 1e-9).mean()) for i in range(len(names))}
        eq = np.stack([np.abs(st[i][m] - M) < 1e-9 for i in range(len(names))], axis=0)
        uniq = {nm: float((eq[i] & (eq.sum(axis=0) == 1)).mean()) for i, nm in enumerate(names)}
        gap = (M / N - 1.0)
        out[se] = {
            "n_outcomes": int(M.size),
            "share_max_above_all_named": round(float(above.mean()), 4),
            "share_max_below_named_max": round(float(below.mean()), 4),
            "share_max_equals_named_max": round(float((np.abs(M - N) < 1e-9).mean()), 4),
            "mean_pct_max_over_named_max_when_above": round(float(gap[above].mean()), 4) if above.any() else None,
            "share_max_ties_book": {k: round(v, 4) for k, v in ties.items()},
            "share_unique_supplier": {k: round(v, 4) for k, v in uniq.items()},
        }
    return out


def decompose_max_bets(b, mx, named_max, settle, alt_price, boot, alt_label):
    side = b["side"].to_numpy()
    mid = b["mid"].to_numpy()
    above = mx[mid, side] > named_max[mid, side] + 1e-9
    ap = alt_price[mid, side]
    s0 = settle[mid, side]
    o0 = mx[mid, side]
    # rescale winning / half-winning returns from the Max price to the alternative price
    with np.errstate(invalid="ignore", divide="ignore"):
        prof_alt = np.where(s0 > 0, s0 * (ap - 1.0) / (o0 - 1.0), s0)
    dec = {}
    for nm, mm in [("max_above_all_named", above), ("max_not_above_named", ~above)]:
        g = b[mm]
        d = {"n_bets": int(mm.sum()), "share": round(float(mm.mean()), 4)}
        if mm.sum():
            d["roi_at_max"] = round(float(g["profit"].mean()), 5)
            if len(g) >= 20:
                d["roi_ci95_day"] = lt.ci_ratio(g["profit"].to_numpy(float), np.ones(len(g)),
                                               g["date"].astype(str).to_numpy(), boot, "day")
            okp = np.isfinite(prof_alt[mm])
            d[f"roi_same_selections_at_{alt_label}"] = round(float(np.nanmean(prof_alt[mm])), 5) if okp.any() else None
            d[f"n_priced_at_{alt_label}"] = int(okp.sum())
            if "clv" in g and g["clv"].notna().any():
                d["clv_at_max"] = round(float(g["clv"].mean()), 5)
        dec[nm] = d
    dec["total_profit_units_max"] = round(float(b["profit"].sum()), 2)
    dec["profit_units_where_max_above_named"] = round(float(b.loc[above, "profit"].sum()), 2)
    dec["profit_units_where_max_not_above_named"] = round(float(b.loc[~above, "profit"].sum()), 2)
    return dec


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    boot = lt.Boot(np.random.default_rng(lt.SEED))
    df = load()
    R = {"n_matches": int(len(df)), "n_leagues": int(df["league"].nunique()),
         "date_range": [str(df["date"].min().date()), str(df["date"].max().date())],
         "n_by_season": {k: int(v) for k, v in df.groupby("season").size().items()}}
    R["inventory"] = inventory(df)

    res1, src1 = {}, {}
    for snap in ["pre", "close"]:
        probs = lt.devig_all(get1x2(df, "PS", snap))
        p_sig = probs["power"]
        ps_close = lt.devig_all(get1x2(df, "PS", "close"))["power"]
        mask = np.isfinite(p_sig).all(axis=1)
        prices = {b: get1x2(df, b, snap) for b in BOOKS_1X2}
        for name in BOOKS_1X2 + list(PORTFOLIOS):
            price = nanmax_stack([prices[b] for b in PORTFOLIOS[name]]) if name in PORTFOLIOS else prices[name]
            if not np.isfinite(price).any():
                continue
            st = lt.settle_matrix("1x2", df, None, [price[:, j] for j in range(3)])
            alt = {k: probs[k] for k in ("multiplicative", "shin")} if (name == "Max" or name in PORTFOLIOS) else None
            r = score(df, "1x2", snap, price, p_sig, ps_close, st, None, boot, mask, alt_probs=alt)
            res1[f"{snap}|{name}"] = r
            print(snap, name, r.get("n_bets"), r.get("roi"), r.get("roi_ci95_day"), r.get("clv_mean"), flush=True)
        src1[f"{snap}|soft_only"] = max_source(df, prices["Max"], {b: prices[b] for b in SOFT})
        src1[f"{snap}|soft_plus_ps_bfe"] = max_source(df, prices["Max"], {b: prices[b] for b in SOFT + ["PS", "BFE"]})
        mx = prices["Max"]
        nsoft = nanmax_stack([prices[b] for b in SOFT])
        nall = nanmax_stack([prices[b] for b in SOFT + ["PS", "BFE"]])
        st = lt.settle_matrix("1x2", df, None, [mx[:, j] for j in range(3)])
        b = lt.make_bets(df[mask], "1x2", p_sig[mask], mx[mask], 0.0, st[mask], p_close=ps_close[mask])
        if len(b):
            src1[f"{snap}|max_bets_vs_named_soft"] = decompose_max_bets(b, mx, nsoft, st, nsoft, boot, "best_named_soft")
            src1[f"{snap}|max_bets_vs_named_incl_ps_bfe"] = decompose_max_bets(b, mx, nall, st, nsoft, boot, "best_named_soft")
    R["x1x2"] = res1
    R["x1x2_max_source"] = src1

    res2, src2 = {}, {}
    for mk in ["ou", "ah"]:
        for snap in ["pre", "close"]:
            getter = get_ou if mk == "ou" else get_ah
            probs = lt.devig_all(getter(df, "P", snap))
            p_sig = probs["power"]
            p_close = lt.devig_all(getter(df, "P", "close"))["power"]
            mask = np.isfinite(p_sig).all(axis=1)
            prices = {b: getter(df, b, snap) for b in ["B365", "P", "BFE", "Max", "Avg"]}
            line, csl = None, None
            if mk == "ah":
                prices["Max"] = lt.clean_max_ah(df, prices["Max"], getter(df, "Avg", snap), f"ah|{snap}")
                line = lt.cols(df, ["AHCh" if snap == "close" else "AHh"], minodds=False)[:, 0]
                if snap == "pre":
                    lc = lt.cols(df, ["AHCh"], minodds=False)[:, 0]
                    csl = np.isfinite(line) & np.isfinite(lc) & (np.abs(line - lc) < 1e-9)
            k = prices["B365"].shape[1]
            for name in ["B365", "P", "BFE", "Max", "Avg"]:
                price = prices[name]
                if not np.isfinite(price).any():
                    continue
                st = lt.settle_matrix(mk, df, line, [price[:, j] for j in range(k)])
                r = score(df, mk, snap, price, p_sig, p_close, st, line, boot, mask, close_same_line=csl)
                res2[f"{mk}|{snap}|{name}"] = r
                print(mk, snap, name, r.get("n_bets"), r.get("roi"), r.get("roi_ci95_day"), r.get("clv_mean"), flush=True)
            src2[f"{mk}|{snap}"] = max_source(df, prices["Max"], {b: prices[b] for b in ["B365", "P", "BFE"]})
            mx = prices["Max"]
            named_max = nanmax_stack([prices[b] for b in ["B365", "P", "BFE"]])
            st = lt.settle_matrix(mk, df, line, [mx[:, j] for j in range(k)])
            b = lt.make_bets(df[mask], mk, p_sig[mask], mx[mask], 0.0, st[mask], p_close=p_close[mask],
                             close_same_line=None if csl is None else csl[mask])
            if len(b):
                src2[f"{mk}|{snap}|max_bets_decomposition"] = decompose_max_bets(
                    b, mx, named_max, st, prices["B365"], boot, "b365")
    # Post-Pinnacle diagnostic (Jan 2026 onward): Pinnacle is absent, so the Betfair Exchange
    # at the SAME snapshot is used as a weak sharp stand-in (pre-closing BFE on lower tiers is
    # thin and wide, so the pre-closing stand-in is weak evidence), only on matches without Pinnacle. 1X2 only.
    bfe = {}
    ps_any = np.isfinite(get1x2(df, "PS", "close")).all(axis=1)
    for snap in ["pre", "close"]:
        ref = lt.devig_all(get1x2(df, "BFE", snap))["power"]
        mask = np.isfinite(ref).all(axis=1) & ~ps_any
        prices = {b: get1x2(df, b, snap) for b in BOOKS_1X2}
        for name in ["B365", "BW", "BFD", "BV", "PP", "SKB", "Max", "ALL_NAMED_SOFT"]:
            price = nanmax_stack([prices[b] for b in SOFT]) if name == "ALL_NAMED_SOFT" else prices[name]
            st = lt.settle_matrix("1x2", df, None, [price[:, j] for j in range(3)])
            b = lt.make_bets(df[mask], "1x2", ref[mask], price[mask], 0.0, st[mask])
            bfe[f"{snap}|{name}"] = lt.summarize(b, boot)
            print("bfe", snap, name, bfe[f"{snap}|{name}"].get("n_bets"), bfe[f"{snap}|{name}"].get("roi"), flush=True)
    R["x1x2_post_pinnacle_bfe_same_snapshot_standin"] = bfe

    R["ou_ah"] = res2
    R["ou_ah_max_source"] = src2
    R["ah_max_qc"] = lt.QC
    R["runtime_s"] = round(time.time() - t0, 1)
    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(R, f, indent=1, default=str)
    print("wrote", OUT_DIR / "results.json", R["runtime_s"], "s")


if __name__ == "__main__":
    main()
