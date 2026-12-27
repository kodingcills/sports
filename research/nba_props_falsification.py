#!/usr/bin/env python3
"""
Offline $0 falsification of Kalshi 0c-maker NBA player props:
KXNBAPTS (points), KXNBAREB (rebounds), KXNBAAST (assists).

Reads cached local data under data/spl90/ and data/post_kxhigh_pivot/.
Writes structured summary to data/spl90/results.json.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import math
import re
import unicodedata
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import optimize, stats

REPO = Path("/Users/tofuinparis/Projects/sports")
DATA_DIR = REPO / "data" / "spl90"
PIVOT_DIR = REPO / "data" / "post_kxhigh_pivot"
SERIES_LIST = ["KXNBAPTS", "KXNBAREB", "KXNBAAST"]
STAT_COL = {"KXNBAPTS": "pts", "KXNBAREB": "reb", "KXNBAAST": "ast"}
K2E = {"GSW": "GS", "NOP": "NO", "NYK": "NY", "SAS": "SA", "UTA": "UTAH", "WAS": "WSH", "CHO": "CHA", "BRK": "BKN"}
EPS = 1e-4


def fnum(v, default=np.nan):
    if v is None or v == "":
        return default
    try:
        return float(v)
    except Exception:
        return default


def taker_fee(p: np.ndarray | float) -> np.ndarray | float:
    """Kalshi quadratic taker fee: 0.07 * p * (1 - p)."""
    return 0.07 * p * (1.0 - p)


def clip_p(p: np.ndarray | float) -> np.ndarray | float:
    return np.clip(p, EPS, 1.0 - EPS)


def logit(p: np.ndarray | float) -> np.ndarray | float:
    pc = clip_p(p)
    return np.log(pc / (1.0 - pc))


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def log_loss_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = clip_p(p)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def cluster_bootstrap_mean(values: np.ndarray, clusters: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    """Game-cluster bootstrap for mean and 95% CI."""
    mask = np.isfinite(values)
    v = np.asarray(values[mask], dtype=float)
    c = np.asarray(clusters[mask])
    n = len(v)
    if n == 0:
        return {"n": 0, "n_clusters": 0, "mean": None, "ci_lo": None, "ci_hi": None}
    uniq, inv = np.unique(c, return_inverse=True)
    nc = len(uniq)
    csum = np.bincount(inv, weights=v, minlength=nc)
    ccnt = np.bincount(inv, minlength=nc)
    pt = float(csum.sum() / ccnt.sum())
    if nc < 2:
        return {"n": int(n), "n_clusters": int(nc), "mean": pt, "ci_lo": pt, "ci_hi": pt}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nc, size=(n_boot, nc))
    bsum = csum[idx].sum(axis=1)
    bcnt = ccnt[idx].sum(axis=1)
    bmean = bsum / np.maximum(bcnt, 1)
    lo, hi = np.quantile(bmean, [0.025, 0.975])
    return {"n": int(n), "n_clusters": int(nc), "mean": pt, "ci_lo": float(lo), "ci_hi": float(hi)}


def norm_name(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    toks = [t for t in s.split() if t not in {"jr", "sr", "ii", "iii", "iv", "v"}]
    return " ".join(toks)


def audit_capacity() -> dict:
    """Quantify pregame touch dollar capacity and spreads from cached open snapshots."""
    out = {}
    for s in SERIES_LIST:
        p = PIVOT_DIR / f"open_{s}.json.gz"
        if not p.exists():
            out[s] = {"error": "snapshot missing"}
            continue
        ms = json.loads(gzip.decompress(p.read_bytes())).get("markets", [])
        rows = []
        for m in ms:
            bid = fnum(m.get("yes_bid_dollars"))
            ask = fnum(m.get("yes_ask_dollars"))
            bsz = fnum(m.get("yes_bid_size_fp"), 0.0)
            asz = fnum(m.get("yes_ask_size_fp"), 0.0)
            vol = fnum(m.get("volume_fp"), 0.0)
            if np.isfinite(bid) and np.isfinite(ask) and bid > 0 and ask < 1 and ask >= bid:
                mid = 0.5 * (bid + ask)
                spr = ask - bid
                rows.append({
                    "event_ticker": m.get("event_ticker"),
                    "bid": bid, "ask": ask, "mid": mid, "spread": spr,
                    "bid_sz": bsz, "ask_sz": asz,
                    "bid_dollars": bid * bsz,
                    "ask_no_dollars": (1.0 - ask) * asz,
                    "ask_yes_dollars": ask * asz,
                    "vol": vol,
                })
        df = pd.DataFrame(rows)
        cont = df[(df["mid"] >= 0.10) & (df["mid"] <= 0.90)]
        out[s] = {
            "open_markets": int(len(ms)),
            "open_events": int(len({m.get("event_ticker") for m in ms})),
            "contested_markets": int(len(cont)),
            "median_spread_c": float(100 * cont["spread"].median()),
            "share_spread_ge_2c": float((cont["spread"] >= 0.0199).mean()),
            "share_spread_ge_3c": float((cont["spread"] >= 0.0299).mean()),
            "bid_touch_contracts_q": {k: float(v) for k, v in cont["bid_sz"].quantile([0.25, 0.5, 0.75, 0.9]).items()},
            "ask_touch_contracts_q": {k: float(v) for k, v in cont["ask_sz"].quantile([0.25, 0.5, 0.75, 0.9]).items()},
            "bid_touch_dollars_q": {k: float(v) for k, v in cont["bid_dollars"].quantile([0.25, 0.5, 0.75, 0.9]).items()},
            "ask_no_touch_dollars_q": {k: float(v) for k, v in cont["ask_no_dollars"].quantile([0.25, 0.5, 0.75, 0.9]).items()},
            "ask_yes_touch_dollars_q": {k: float(v) for k, v in cont["ask_yes_dollars"].quantile([0.25, 0.5, 0.75, 0.9]).items()},
        }
    return out


def extract_quotes_and_paths(mdf: pd.DataFrame, candles: dict) -> pd.DataFrame:
    """Extract T-2h and T-30m quotes plus adverse-selection cross-through fill flags."""
    recs = []
    for r in mdf.itertuples(index=False):
        cs = candles.get(r.ticker)
        if not cs:
            continue
        tip_ts = int(dt.datetime.fromisoformat(r.tipoff_utc.replace("Z", "+00:00")).timestamp())
        # Sort candles by end_period_ts
        cs = sorted(cs, key=lambda c: c.get("end_period_ts", 0))
        # Extract minute-level arrays
        ts_arr, b_close, a_close, b_hi, a_lo, p_lo, p_hi, vol_arr = [], [], [], [], [], [], [], []
        for c in cs:
            t = int(c.get("end_period_ts", 0))
            if t >= tip_ts:
                continue
            yb = c.get("yes_bid") or {}
            ya = c.get("yes_ask") or {}
            pr = c.get("price") or {}
            bc = fnum(yb.get("close_dollars"))
            ac = fnum(ya.get("close_dollars"))
            bh = fnum(yb.get("high_dollars"))
            al = fnum(ya.get("low_dollars"))
            pl = fnum(pr.get("low_dollars"))
            ph = fnum(pr.get("high_dollars"))
            vl = fnum(c.get("volume_fp"), 0.0)
            ts_arr.append(t)
            b_close.append(bc); a_close.append(ac)
            b_hi.append(bh); a_lo.append(al)
            p_lo.append(pl); p_hi.append(ph)
            vol_arr.append(vl)
        if not ts_arr:
            continue
        ts_arr = np.array(ts_arr)
        b_close = np.array(b_close); a_close = np.array(a_close)
        b_hi = np.array(b_hi); a_lo = np.array(a_lo)
        p_lo = np.array(p_lo); p_hi = np.array(p_hi)
        vol_arr = np.array(vol_arr)

        def snap_and_fills(lead_sec: int):
            target = tip_ts - lead_sec
            # Last valid two-sided quote at or before target
            valid = (ts_arr <= target) & np.isfinite(b_close) & np.isfinite(a_close) & (b_close >= 0) & (a_close <= 1) & (a_close >= b_close) & ((a_close - b_close) <= 0.30)
            idxs = np.where(valid)[0]
            if len(idxs) == 0:
                return None
            i0 = int(idxs[-1])
            t0 = int(ts_arr[i0])
            # Require quote not stale by more than 45 min before target
            if target - t0 > 2700:
                return None
            bid = float(b_close[i0])
            ask = float(a_close[i0])
            mid = 0.5 * (bid + ask)
            spr = ask - bid
            # Future candles strictly after t0 and before tip_ts
            fut = ts_arr > t0
            if not np.any(fut):
                return {
                    "bid": bid, "ask": ask, "mid": mid, "spread": spr, "quote_ts": t0,
                    "fill_yes_touch": False, "fill_yes_strict": False,
                    "fill_no_touch": False, "fill_no_strict": False,
                    "fut_vol": 0.0, "end_mid": mid,
                }
            f_alo = a_lo[fut]; f_bhi = b_hi[fut]
            f_plo = p_lo[fut]; f_phi = p_hi[fut]; f_vol = vol_arr[fut]
            has_trd = (f_vol > 0) & np.isfinite(f_plo) & np.isfinite(f_phi)
            # Resting YES bid at `bid`: fills if ask touches/crosses <= bid OR trade prints <= bid
            fill_yes_touch = bool(np.any(np.isfinite(f_alo) & (f_alo <= bid + 1e-9)) or np.any(has_trd & (f_plo <= bid + 1e-9)))
            fill_yes_strict = bool(np.any(np.isfinite(f_alo) & (f_alo < bid - 1e-9)) or np.any(has_trd & (f_plo < bid - 1e-9)))
            # Resting NO bid (selling YES at `ask`): fills if bid touches/crosses >= ask OR trade prints >= ask
            fill_no_touch = bool(np.any(np.isfinite(f_bhi) & (f_bhi >= ask - 1e-9)) or np.any(has_trd & (f_phi >= ask - 1e-9)))
            fill_no_strict = bool(np.any(np.isfinite(f_bhi) & (f_bhi > ask + 1e-9)) or np.any(has_trd & (f_phi > ask + 1e-9)))
            # Last valid mid before tipoff
            ev = np.isfinite(b_close) & np.isfinite(a_close) & (a_close >= b_close) & ((a_close - b_close) <= 0.30)
            end_mid = float(0.5 * (b_close[ev][-1] + a_close[ev][-1])) if np.any(ev) else mid
            return {
                "bid": bid, "ask": ask, "mid": mid, "spread": spr, "quote_ts": t0,
                "fill_yes_touch": fill_yes_touch, "fill_yes_strict": fill_yes_strict,
                "fill_no_touch": fill_no_touch, "fill_no_strict": fill_no_strict,
                "fut_vol": float(np.nansum(f_vol)), "end_mid": end_mid,
            }

        s2h = snap_and_fills(7200)
        s30 = snap_and_fills(1800)
        rec = {
            "series": r.series, "ticker": r.ticker, "event_ticker": r.event_ticker,
            "espn_event_id": r.espn_event_id, "game_date_et": r.game_date_et,
            "tipoff_utc": r.tipoff_utc, "home_abbr": r.home_abbr, "away_abbr": r.away_abbr,
            "over_under": r.over_under, "spread_vegas": r.spread,
            "title": r.title, "floor_strike": float(r.floor_strike),
            "threshold_int": int(math.ceil(float(r.floor_strike))),
            "result": r.result,
            "is_binary": r.result in ("yes", "no"),
            "y_bin": (1.0 if r.result == "yes" else (0.0 if r.result == "no" else np.nan)),
            "y_payoff": fnum(r.settlement_value_dollars, 1.0 if r.result == "yes" else 0.0),
            "volume_fp": float(r.volume_fp),
        }
        for tag, snap in [("2h", s2h), ("30m", s30)]:
            if snap is not None:
                for k, v in snap.items():
                    rec[f"{k}_{tag}"] = v
        recs.append(rec)
    return pd.DataFrame(recs)


def match_players(panel: pd.DataFrame, ldf: pd.DataFrame) -> pd.DataFrame:
    """Match Kalshi prop titles/tickers to ESPN athlete_id."""
    # Build ESPN lookup: (team_abbr, norm_name) -> athlete_id, and global norm_name -> athlete_id
    pl = ldf[["athlete_id", "player_name", "team_abbr"]].drop_duplicates()
    pl["nname"] = pl["player_name"].map(norm_name)
    by_team = {(r.team_abbr, r.nname): r.athlete_id for r in pl.itertuples(index=False)}
    by_global = {r.nname: r.athlete_id for r in pl.itertuples(index=False)}
    # Also (team_abbr, first_initial + last_token) for abbreviated names
    by_fi_last = {}
    for r in pl.itertuples(index=False):
        toks = r.nname.split()
        if len(toks) >= 2:
            key = (r.team_abbr, toks[0][0], toks[-1])
            by_fi_last[key] = r.athlete_id

    aids, teams, pnames = [], [], []
    unmatched = set()
    for r in panel.itertuples(index=False):
        # Title format: "Brook Lopez: 25+ points"
        pname = str(r.title).split(":")[0].strip()
        # Team from ticker middle part: KXNBAPTS-26DEC26MEMLAC-LACBLOPEZ11-25 -> LAC
        mid_tok = str(r.ticker).split("-")[2]
        t_raw = mid_tok[:3]
        tabbr = K2E.get(t_raw, t_raw)
        nn = norm_name(pname)
        aid = by_team.get((tabbr, nn)) or by_global.get(nn)
        if aid is None:
            toks = nn.split()
            if len(toks) >= 2:
                aid = by_fi_last.get((tabbr, toks[0][0], toks[-1]))
        if aid is None:
            unmatched.add((tabbr, pname))
        aids.append(aid)
        teams.append(tabbr)
        pnames.append(pname)
    panel = panel.copy()
    panel["athlete_id"] = aids
    panel["player_team"] = teams
    panel["player_name_k"] = pnames
    # Attach actual ESPN game DNP flag for this event
    ev_dnp = ldf.set_index(["espn_event_id", "athlete_id"])[["dnp", "dnp_reason", "min", "pts", "reb", "ast"]].to_dict("index")
    dnp_flags, act_min = [], []
    for r in panel.itertuples(index=False):
        info = ev_dnp.get((r.espn_event_id, r.athlete_id))
        dnp_flags.append(bool(info["dnp"]) if info else False)
        act_min.append(float(info["min"]) if info else np.nan)
    panel["espn_dnp"] = dnp_flags
    panel["actual_min"] = act_min
    print(f"[MATCH] Players matched: {panel.athlete_id.notna().sum()} / {len(panel)} ({100*panel.athlete_id.notna().mean():.2f}%), unique unmatched={len(unmatched)}")
    if unmatched:
        print("  unmatched sample:", sorted(unmatched)[:10])
    return panel


def build_causal_player_features(ldf: pd.DataFrame, gdf: pd.DataFrame) -> pd.DataFrame:
    """
    Strictly causal pre-game features for every ESPN player-game row.
    Uses ONLY games with game_date_et < target game_date_et (zero same-day or future leakage).
    """
    g = gdf[["espn_event_id", "game_date_et", "home_abbr", "away_abbr", "home_score", "away_score", "over_under", "spread"]].copy()
    # Team-level game totals (strictly causal prior opponent stats)
    team_game = ldf[~ldf["dnp"]].groupby(["espn_event_id", "game_date_et", "team_abbr", "opp_abbr"], as_index=False)[["pts", "reb", "ast", "min"]].sum()
    team_game = team_game.sort_values(["game_date_et", "espn_event_id"])
    # Opponent allowed stats: for each (opp_abbr, date), expanding mean of prior games
    opp_by_date = team_game.groupby(["opp_abbr", "game_date_et"], as_index=False)[["pts", "reb", "ast"]].mean().sort_values(["opp_abbr", "game_date_et"])
    for col in ["pts", "reb", "ast"]:
        opp_by_date[f"opp_allow_{col}"] = opp_by_date.groupby("opp_abbr")[col].transform(lambda s: s.shift(1).expanding().mean())
    # League average prior allowed
    lg_by_date = team_game.groupby("game_date_et", as_index=False)[["pts", "reb", "ast"]].mean().sort_values("game_date_et")
    for col in ["pts", "reb", "ast"]:
        lg_by_date[f"lg_team_{col}"] = lg_by_date[col].shift(1).expanding().mean()

    # Player-level strictly causal history (shifted by 1 game, grouped by date to guarantee strict date < target)
    df = ldf.merge(g[["espn_event_id", "over_under", "spread"]], on="espn_event_id", how="left")
    df = df.sort_values(["athlete_id", "game_date_et", "tipoff_utc"]).reset_index(drop=True)

    # Compute player features on PLAYED games strictly before target date
    # Also track B2B (played yesterday) and recent DNP rate
    feat_rows = []
    for aid, grp in df.groupby("athlete_id", sort=False):
        grp = grp.sort_values("game_date_et")
        dates = grp["game_date_et"].tolist()
        dnps = grp["dnp"].tolist()
        mins = grp["min"].tolist()
        pts = grp["pts"].tolist()
        rebs = grp["reb"].tolist()
        asts = grp["ast"].tolist()
        fgas = grp["fga"].tolist()
        ftas = grp["fta"].tolist()
        tpas = grp["tpa"].tolist()
        starts = grp["starter"].tolist()
        eids = grp["espn_event_id"].tolist()

        p_min, p_pts, p_reb, p_ast, p_fga, p_fta, p_tpa, p_st = [], [], [], [], [], [], [], []
        all_dnp_hist = []
        last_played_date = None
        for i in range(len(grp)):
            d_cur = dates[i]
            d_dt = dt.date(int(d_cur[:4]), int(d_cur[4:6]), int(d_cur[6:8]))
            n_gp = len(p_min)
            b2b = 1.0 if (last_played_date is not None and (d_dt - last_played_date).days == 1) else 0.0
            days_rest = float(min(7, (d_dt - last_played_date).days)) if last_played_date is not None else 3.0
            dnp_rate_5 = float(np.mean(all_dnp_hist[-5:])) if all_dnp_hist else 0.0
            if n_gp > 0:
                a_min = np.array(p_min)
                min_mean = float(a_min.mean())
                min_std = float(a_min.std(ddof=1)) if n_gp > 1 else 5.0
                min_l5 = float(a_min[-5:].mean())
                min_l10 = float(a_min[-10:].mean())
                st_rate = float(np.mean(p_st))
                st_l5 = float(np.mean(p_st[-5:]))
                tot_min = float(a_min.sum())
                rec = {
                    "espn_event_id": eids[i], "athlete_id": aid, "prior_gp": n_gp,
                    "min_mean": min_mean, "min_std": min_std, "min_l5": min_l5, "min_l10": min_l10,
                    "st_rate": st_rate, "st_l5": st_l5, "b2b": b2b, "days_rest": days_rest, "dnp_rate_5": dnp_rate_5,
                    "fga_pm": float((sum(p_fga) + 2.0 * 0.35) / (tot_min + 2.0)),
                    "fta_pm": float((sum(p_fta) + 2.0 * 0.10) / (tot_min + 2.0)),
                    "tpa_pm": float((sum(p_tpa) + 2.0 * 0.14) / (tot_min + 2.0)),
                }
                for nm, arr, prior_r in [("pts", p_pts, 0.45), ("reb", p_reb, 0.18), ("ast", p_ast, 0.11)]:
                    a = np.array(arr)
                    rec[f"{nm}_mean"] = float(a.mean())
                    rec[f"{nm}_var"] = float(a.var(ddof=1)) if n_gp > 1 else float(max(a.mean() * 1.2, 1.0))
                    rec[f"{nm}_l5"] = float(a[-5:].mean())
                    rec[f"{nm}_l10"] = float(a[-10:].mean())
                    rec[f"{nm}_pm"] = float((a.sum() + 30.0 * prior_r) / (tot_min + 30.0))
                    m5 = max(float(a_min[-5:].sum()), 1.0)
                    rec[f"{nm}_pm_l5"] = float((a[-5:].sum() + 20.0 * prior_r) / (m5 + 20.0))
            else:
                rec = {
                    "espn_event_id": eids[i], "athlete_id": aid, "prior_gp": 0,
                    "min_mean": 15.0, "min_std": 6.0, "min_l5": 15.0, "min_l10": 15.0,
                    "st_rate": 0.2, "st_l5": 0.2, "b2b": b2b, "days_rest": days_rest, "dnp_rate_5": dnp_rate_5,
                    "fga_pm": 0.35, "fta_pm": 0.10, "tpa_pm": 0.14,
                }
                for nm, prior_r in [("pts", 0.45), ("reb", 0.18), ("ast", 0.11)]:
                    rec[f"{nm}_mean"] = 15.0 * prior_r
                    rec[f"{nm}_var"] = 15.0 * prior_r * 1.5
                    rec[f"{nm}_l5"] = 15.0 * prior_r
                    rec[f"{nm}_l10"] = 15.0 * prior_r
                    rec[f"{nm}_pm"] = prior_r
                    rec[f"{nm}_pm_l5"] = prior_r
            feat_rows.append(rec)
            # Update strictly AFTER recording features for game i
            all_dnp_hist.append(1.0 if dnps[i] else 0.0)
            if not dnps[i] and mins[i] > 0:
                p_min.append(mins[i]); p_pts.append(pts[i]); p_reb.append(rebs[i]); p_ast.append(asts[i])
                p_fga.append(fgas[i]); p_fta.append(ftas[i]); p_tpa.append(tpas[i])
                p_st.append(1.0 if starts[i] else 0.0)
                last_played_date = d_dt

    fdf = pd.DataFrame(feat_rows)
    full = df.merge(fdf, on=["espn_event_id", "athlete_id"], how="left")
    full = full.merge(opp_by_date[["opp_abbr", "game_date_et", "opp_allow_pts", "opp_allow_reb", "opp_allow_ast"]], on=["opp_abbr", "game_date_et"], how="left")
    full = full.merge(lg_by_date[["game_date_et", "lg_team_pts", "lg_team_reb", "lg_team_ast"]], on="game_date_et", how="left")
    for col in ["pts", "reb", "ast"]:
        full[f"opp_fac_{col}"] = (full[f"opp_allow_{col}"] / full[f"lg_team_{col}"]).fillna(1.0).clip(0.85, 1.15)
    full["ou_fac"] = (pd.to_numeric(full["over_under"], errors="coerce").fillna(228.0) / 228.0).clip(0.88, 1.12)
    full["abs_spread"] = pd.to_numeric(full["spread"], errors="coerce").abs().fillna(5.0)
    full["is_home_f"] = full["is_home"].astype(float)
    return full


def negbin_tail_prob(mu: np.ndarray, var: np.ndarray, k: np.ndarray) -> np.ndarray:
    """P(X >= k) under Negative Binomial (falling back to Poisson if var <= mu)."""
    mu = np.maximum(mu, 0.05)
    var = np.maximum(var, mu * 1.02)
    p_nb = np.clip(mu / var, 1e-4, 0.9999)
    r_nb = np.maximum(mu * p_nb / (1.0 - p_nb), 0.1)
    # sf(k - 1) = P(X > k - 1) = P(X >= k)
    return clip_p(stats.nbinom.sf(k - 1, r_nb, p_nb))


def run_walkforward_models(panel: pd.DataFrame, espn_feats: pd.DataFrame) -> pd.DataFrame:
    """
    Compute strictly causal walk-forward predictions for:
      1. p_negbin: parametric causal minutes x shrunk-rate Negative Binomial model
      2. p_lgbm: walk-forward LightGBM trained strictly on prior ESPN games (date < D)
      3. p_blend_2h / p_blend_30m: walk-forward logistic blend of Kalshi logit + causal models
    """
    # Merge causal features onto panel
    fcols = [
        "prior_gp", "min_mean", "min_std", "min_l5", "min_l10", "st_rate", "st_l5",
        "b2b", "days_rest", "dnp_rate_5", "fga_pm", "fta_pm", "tpa_pm",
        "pts_mean", "pts_var", "pts_l5", "pts_l10", "pts_pm", "pts_pm_l5",
        "reb_mean", "reb_var", "reb_l5", "reb_l10", "reb_pm", "reb_pm_l5",
        "ast_mean", "ast_var", "ast_l5", "ast_l10", "ast_pm", "ast_pm_l5",
        "opp_fac_pts", "opp_fac_reb", "opp_fac_ast", "ou_fac", "abs_spread", "is_home_f",
    ]
    # Note: for players who DNPed in ESPN or weren't in boxscore, fall back to their latest prior row
    ef_key = espn_feats[["espn_event_id", "athlete_id"] + fcols].drop_duplicates(["espn_event_id", "athlete_id"])
    df = panel.merge(ef_key, on=["espn_event_id", "athlete_id"], how="left")

    # 1. Parametric Causal Negative Binomial
    p_nb = np.full(len(df), np.nan)
    for s, col in STAT_COL.items():
        m = (df["series"] == s) & df["min_mean"].notna()
        sub = df.loc[m]
        # Expected minutes: blend of L5, L10, season with mild B2B & blowout adjustment
        e_min = (0.45 * sub["min_l5"] + 0.35 * sub["min_l10"] + 0.20 * sub["min_mean"]) * (1.0 - 0.02 * sub["b2b"] - 0.003 * np.maximum(sub["abs_spread"] - 8.0, 0.0))
        e_rate = 0.45 * sub[f"{col}_pm_l5"] + 0.55 * sub[f"{col}_pm"]
        adj = sub[f"opp_fac_{col}"] * (sub["ou_fac"] if col == "pts" else (0.5 + 0.5 * sub["ou_fac"]))
        mu = e_min * e_rate * adj
        # Overdispersion from causal variance / mean ratio shrunk toward 1.35
        disp = np.clip((sub[f"{col}_var"] / np.maximum(sub[f"{col}_mean"], 0.5)), 1.05, 4.0)
        disp_shrunk = (sub["prior_gp"] * disp + 8.0 * 1.35) / (sub["prior_gp"] + 8.0)
        var = mu * disp_shrunk
        p_nb[m.values] = negbin_tail_prob(mu.values, var.values, sub["threshold_int"].values)
    df["p_negbin"] = p_nb

    # 2. Walk-Forward LightGBM trained strictly on prior ESPN played games (date < test_date)
    played_espn = espn_feats[(~espn_feats["dnp"]) & (espn_feats["min"] > 0) & (espn_feats["prior_gp"] >= 3)].copy()
    test_dates = sorted(df["game_date_et"].unique())
    p_lgbm = np.full(len(df), np.nan)

    for s, col in STAT_COL.items():
        s_fcols = [
            "prior_gp", "min_mean", "min_std", "min_l5", "min_l10", "st_rate", "st_l5",
            "b2b", "days_rest", "dnp_rate_5", "fga_pm", "fta_pm", "tpa_pm",
            f"{col}_mean", f"{col}_var", f"{col}_l5", f"{col}_l10", f"{col}_pm", f"{col}_pm_l5",
            f"opp_fac_{col}", "ou_fac", "abs_spread", "is_home_f", "threshold_int", "p_nb_feat",
        ]
        # Relevant Kalshi thresholds for this series
        thrs = sorted(df.loc[df["series"] == s, "threshold_int"].unique().tolist())
        # Precompute negbin feature on played_espn for each threshold
        for td in test_dates:
            test_mask = (df["series"] == s) & (df["game_date_et"] == td) & df["p_negbin"].notna()
            if not test_mask.any():
                continue
            tr_base = played_espn[played_espn["game_date_et"] < td]
            if len(tr_base) < 200:
                continue
            # Build (player_game, threshold) training pairs for plausible thresholds near player mean
            tr_chunks = []
            e_min_tr = (0.45 * tr_base["min_l5"] + 0.35 * tr_base["min_l10"] + 0.20 * tr_base["min_mean"])
            e_rate_tr = 0.45 * tr_base[f"{col}_pm_l5"] + 0.55 * tr_base[f"{col}_pm"]
            mu_tr = e_min_tr * e_rate_tr * tr_base[f"opp_fac_{col}"]
            disp_tr = np.clip((tr_base[f"{col}_var"] / np.maximum(tr_base[f"{col}_mean"], 0.5)), 1.05, 4.0)
            disp_s = (tr_base["prior_gp"] * disp_tr + 8.0 * 1.35) / (tr_base["prior_gp"] + 8.0)
            var_tr = mu_tr * disp_s
            for k in thrs:
                # Keep thresholds where player has non-trivial probability (avoids 99% trivial zeros)
                p_k = negbin_tail_prob(mu_tr.values, var_tr.values, np.full(len(tr_base), k))
                keep = (p_k >= 0.01) & (p_k <= 0.99)
                if keep.sum() < 20:
                    continue
                ch = tr_base.loc[keep, s_fcols[:-2]].copy()
                ch["threshold_int"] = k
                ch["p_nb_feat"] = p_k[keep]
                ch["y_k"] = (tr_base.loc[keep, col].values >= k).astype(float)
                tr_chunks.append(ch)
            if not tr_chunks:
                continue
            tr_df = pd.concat(tr_chunks, ignore_index=True)
            X_tr = tr_df[s_fcols].values
            y_tr = tr_df["y_k"].values
            dtrain = lgb.Dataset(X_tr, label=y_tr, free_raw_data=True)
            params = {
                "objective": "binary", "metric": "binary_logloss",
                "learning_rate": 0.04, "num_leaves": 15, "min_data_in_leaf": 80,
                "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.8,
                "lambda_l1": 1.0, "lambda_l2": 5.0, "seed": 42, "num_threads": 1, "verbose": -1,
            }
            booster = lgb.train(params, dtrain, num_boost_round=120)
            te_df = df.loc[test_mask, s_fcols[:-1]].copy()
            te_df["p_nb_feat"] = df.loc[test_mask, "p_negbin"].values
            p_lgbm[test_mask.values] = clip_p(booster.predict(te_df[s_fcols].values))
    df["p_lgbm"] = p_lgbm

    # 3. Walk-Forward Blend (Kalshi logit + causal model logit), strictly expanding by date
    for tag in ["2h", "30m"]:
        p_blend = np.full(len(df), np.nan)
        mid_col = f"mid_{tag}"
        for td in test_dates:
            te_m = (df["game_date_et"] == td) & df["is_binary"] & df[mid_col].notna() & df["p_lgbm"].notna()
            tr_m = (df["game_date_et"] < td) & df["is_binary"] & df[mid_col].notna() & df["p_lgbm"].notna()
            if not te_m.any() or tr_m.sum() < 150:
                continue
            X_tr = np.column_stack([np.ones(tr_m.sum()), logit(df.loc[tr_m, mid_col].values), logit(df.loc[tr_m, "p_lgbm"].values) - logit(df.loc[tr_m, mid_col].values)])
            y_tr = df.loc[tr_m, "y_bin"].values
            # L2-regularized logistic regression
            def obj(w):
                pr = sigmoid(X_tr @ w)
                return float(np.mean(log_loss_vec(y_tr, pr)) + 0.01 * np.sum(w[1:] ** 2))
            res = optimize.minimize(obj, np.array([0.0, 1.0, 0.0]), method="BFGS")
            w = res.x
            X_te = np.column_stack([np.ones(te_m.sum()), logit(df.loc[te_m, mid_col].values), logit(df.loc[te_m, "p_lgbm"].values) - logit(df.loc[te_m, mid_col].values)])
            p_blend[te_m.values] = clip_p(sigmoid(X_te @ w))
        df[f"p_blend_{tag}"] = p_blend
    return df


def eval_calibration(df: pd.DataFrame, tag: str) -> dict:
    sub = df[df["is_binary"] & df[f"mid_{tag}"].notna()].copy()
    y = sub["y_bin"].values
    p = sub[f"mid_{tag}"].values
    c = sub["espn_event_id"].values
    # Logistic calibration slope & intercept
    X = np.column_stack([np.ones(len(p)), logit(p)])
    res = optimize.minimize(lambda w: float(np.mean(log_loss_vec(y, sigmoid(X @ w)))), np.array([0.0, 1.0]), method="BFGS")
    # Buckets
    edges = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.01]
    buckets = []
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum() == 0:
            continue
        diff = y[m] - p[m]
        bs = cluster_bootstrap_mean(diff, c[m])
        ece += (m.sum() / len(p)) * abs(float(diff.mean()))
        buckets.append({
            "bin": f"[{lo:.2f},{min(hi,1.0):.2f})",
            "n": int(m.sum()), "mean_p": float(p[m].mean()), "mean_y": float(y[m].mean()),
            "bias_c": float(100 * diff.mean()), "ci_lo_c": float(100 * bs["ci_lo"]), "ci_hi_c": float(100 * bs["ci_hi"]),
        })
    # Favorite-Longshot Bias summary
    flb = {}
    for name, m in [("longshots_le25", p <= 0.25), ("mid_25_75", (p > 0.25) & (p < 0.75)), ("favorites_ge75", p >= 0.75)]:
        bs = cluster_bootstrap_mean(y[m] - p[m], c[m])
        flb[name] = {
            "n": bs["n"], "mean_p": float(p[m].mean()) if m.any() else None, "mean_y": float(y[m].mean()) if m.any() else None,
            "bias_c": float(100 * bs["mean"]) if bs["mean"] is not None else None,
            "ci_lo_c": float(100 * bs["ci_lo"]) if bs["ci_lo"] is not None else None,
            "ci_hi_c": float(100 * bs["ci_hi"]) if bs["ci_hi"] is not None else None,
        }
    return {
        "n": int(len(sub)), "n_games": int(sub["espn_event_id"].nunique()),
        "log_loss": float(log_loss_vec(y, p).mean()),
        "brier": float(np.mean((y - p) ** 2)),
        "ece": float(ece),
        "cal_intercept": float(res.x[0]), "cal_slope": float(res.x[1]),
        "flb": flb, "buckets": buckets,
    }


def eval_execution_strategies(df: pd.DataFrame, tag: str, include_scalar: bool = True) -> dict:
    """Evaluate Taker, Naive 0c-Maker, and Adverse-Selection-Discounted 0c-Maker EV."""
    base = df[df[f"mid_{tag}"].notna()].copy() if include_scalar else df[df["is_binary"] & df[f"mid_{tag}"].notna()].copy()
    y = base["y_payoff"].values if include_scalar else base["y_bin"].values
    bid = base[f"bid_{tag}"].values
    ask = base[f"ask_{tag}"].values
    mid = base[f"mid_{tag}"].values
    fy_t = base[f"fill_yes_touch_{tag}"].values.astype(bool)
    fy_s = base[f"fill_yes_strict_{tag}"].values.astype(bool)
    fn_t = base[f"fill_no_touch_{tag}"].values.astype(bool)
    fn_s = base[f"fill_no_strict_{tag}"].values.astype(bool)
    cl = base["espn_event_id"].values

    def score_side(mask, side: str):
        if mask.sum() == 0:
            return {"n": 0}
        if side == "YES":
            tk_pnl = y[mask] - ask[mask] - taker_fee(ask[mask])
            nm_pnl = y[mask] - bid[mask]
            ft = fy_t[mask]; fs = fy_s[mask]
        else:
            tk_pnl = bid[mask] - y[mask] - taker_fee(1.0 - bid[mask])
            nm_pnl = ask[mask] - y[mask]
            ft = fn_t[mask]; fs = fn_s[mask]
        c_m = cl[mask]
        b_tk = cluster_bootstrap_mean(tk_pnl, c_m)
        b_nm = cluster_bootstrap_mean(nm_pnl, c_m)
        b_at = cluster_bootstrap_mean(nm_pnl[ft], c_m[ft]) if ft.any() else {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None}
        b_as = cluster_bootstrap_mean(nm_pnl[fs], c_m[fs]) if fs.any() else {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None}
        # Unconditional EV per posted quote (0 on unfilled)
        uncond_t = np.where(ft, nm_pnl, 0.0)
        b_ut = cluster_bootstrap_mean(uncond_t, c_m)
        adv_sel_c = (100 * (b_at["mean"] - b_nm["mean"])) if (b_at["mean"] is not None and b_nm["mean"] is not None) else None
        return {
            "n": int(mask.sum()),
            "taker_c": round(100 * b_tk["mean"], 3), "taker_ci": [round(100 * b_tk["ci_lo"], 3), round(100 * b_tk["ci_hi"], 3)],
            "naive_maker_c": round(100 * b_nm["mean"], 3), "naive_maker_ci": [round(100 * b_nm["ci_lo"], 3), round(100 * b_nm["ci_hi"], 3)],
            "fill_rate_touch": round(float(ft.mean()), 4),
            "as_maker_touch_c": round(100 * b_at["mean"], 3) if b_at["mean"] is not None else None,
            "as_maker_touch_ci": [round(100 * b_at["ci_lo"], 3), round(100 * b_at["ci_hi"], 3)] if b_at["mean"] is not None else None,
            "uncond_as_maker_c": round(100 * b_ut["mean"], 3), "uncond_as_maker_ci": [round(100 * b_ut["ci_lo"], 3), round(100 * b_ut["ci_hi"], 3)],
            "fill_rate_strict": round(float(fs.mean()), 4),
            "as_maker_strict_c": round(100 * b_as["mean"], 3) if b_as["mean"] is not None else None,
            "as_maker_strict_ci": [round(100 * b_as["ci_lo"], 3), round(100 * b_as["ci_hi"], 3)] if b_as["mean"] is not None else None,
            "adverse_selection_drag_c": round(adv_sel_c, 3) if adv_sel_c is not None else None,
        }

    contested = (mid >= 0.10) & (mid <= 0.90)
    res = {
        "blind_yes_contested": score_side(contested, "YES"),
        "blind_no_contested": score_side(contested, "NO"),
        "flb_fade_longshots_le25_NO": score_side((mid >= 0.03) & (mid <= 0.25), "NO"),
        "flb_buy_favorites_ge75_YES": score_side((mid >= 0.75) & (mid <= 0.97), "YES"),
    }

    # Lineup/injury scratch adverse selection audit
    is_scalar = (base["result"] == "scalar").values
    is_dnp = base["espn_dnp"].values.astype(bool)
    d_mid = base[f"end_mid_{tag}"].values - mid
    drop10 = d_mid <= -0.10
    jump10 = d_mid >= 0.10
    res["scratch_adverse_selection"] = {
        "n_total": int(len(base)),
        "n_scalar": int(is_scalar.sum()), "scalar_rate": round(float(is_scalar.mean()), 4),
        "n_espn_dnp": int(is_dnp.sum()), "dnp_rate": round(float(is_dnp.mean()), 4),
        "yes_bid_fill_rate_all_contested": round(float(fy_t[contested].mean()), 4),
        "yes_bid_fill_rate_on_scalar": round(float(fy_t[is_scalar].mean()), 4) if is_scalar.any() else None,
        "yes_bid_fill_rate_on_dnp": round(float(fy_t[is_dnp].mean()), 4) if is_dnp.any() else None,
        "yes_bid_fill_rate_on_drop10c": round(float(fy_t[drop10].mean()), 4) if drop10.any() else None,
        "yes_bid_pnl_on_drop10c_filled_c": round(float(100 * (y[drop10 & fy_t] - bid[drop10 & fy_t]).mean()), 2) if (drop10 & fy_t).any() else None,
        "yes_bid_pnl_on_scalar_filled_c": round(float(100 * (y[is_scalar & fy_t] - bid[is_scalar & fy_t]).mean()), 2) if (is_scalar & fy_t).any() else None,
        "no_bid_fill_rate_on_jump10c": round(float(fn_t[jump10].mean()), 4) if jump10.any() else None,
        "no_bid_pnl_on_jump10c_filled_c": round(float(100 * (ask[jump10 & fn_t] - y[jump10 & fn_t]).mean()), 2) if (jump10 & fn_t).any() else None,
        "mean_dmid_yes_filled_c": round(float(100 * d_mid[contested & fy_t].mean()), 3) if (contested & fy_t).any() else None,
        "mean_dmid_yes_unfilled_c": round(float(100 * d_mid[contested & (~fy_t)].mean()), 3) if (contested & (~fy_t)).any() else None,
        "mean_dmid_no_filled_c": round(float(100 * d_mid[contested & fn_t].mean()), 3) if (contested & fn_t).any() else None,
        "mean_dmid_no_unfilled_c": round(float(100 * d_mid[contested & (~fn_t)].mean()), 3) if (contested & (~fn_t)).any() else None,
    }
    return res


def eval_causal_models(df: pd.DataFrame, tag: str) -> dict:
    """Compare walk-forward causal models vs Kalshi pregame midpoint."""
    mid_col = f"mid_{tag}"
    out = {}
    for mname, pcol in [("negbin", "p_negbin"), ("lgbm", "p_lgbm"), ("blend", f"p_blend_{tag}")]:
        sub = df[df["is_binary"] & df[mid_col].notna() & df[pcol].notna()].copy()
        if len(sub) == 0:
            out[mname] = {"n": 0}
            continue
        y = sub["y_bin"].values
        pk = sub[mid_col].values
        pm = sub[pcol].values
        cl = sub["espn_event_id"].values
        ll_k = log_loss_vec(y, pk)
        ll_m = log_loss_vec(y, pm)
        dll = ll_m - ll_k  # negative = model beats Kalshi
        bs = cluster_bootstrap_mean(dll, cl)
        # Per-series breakdown
        by_s = {}
        for s in SERIES_LIST:
            sm = (sub["series"] == s).values
            if sm.sum() == 0: continue
            sbs = cluster_bootstrap_mean(dll[sm], cl[sm])
            by_s[s] = {
                "n": int(sm.sum()), "ll_kalshi": round(float(ll_k[sm].mean()), 5), "ll_model": round(float(ll_m[sm].mean()), 5),
                "delta_ll": round(float(sbs["mean"]), 5), "ci": [round(float(sbs["ci_lo"]), 5), round(float(sbs["ci_hi"]), 5)],
            }
        # Trading EV on model edge >= 3c, 5c, 8c (using all settlements including scalar for realistic execution)
        sub_all = df[df[mid_col].notna() & df[pcol].notna()].copy()
        ya = sub_all["y_payoff"].values
        bid = sub_all[f"bid_{tag}"].values
        ask = sub_all[f"ask_{tag}"].values
        pka = sub_all[mid_col].values
        pma = sub_all[pcol].values
        fyt = sub_all[f"fill_yes_touch_{tag}"].values.astype(bool)
        fnt = sub_all[f"fill_no_touch_{tag}"].values.astype(bool)
        cla = sub_all["espn_event_id"].values
        trades = {}
        for thr in [0.03, 0.05, 0.08]:
            buy_yes = (pma - pka) >= thr
            buy_no = (pka - pma) >= thr
            act = buy_yes | buy_no
            if act.sum() == 0:
                trades[f"edge_{int(thr*100)}c"] = {"n": 0}
                continue
            tk_pnl = np.where(buy_yes[act], ya[act] - ask[act] - taker_fee(ask[act]), bid[act] - ya[act] - taker_fee(1.0 - bid[act]))
            nm_pnl = np.where(buy_yes[act], ya[act] - bid[act], ask[act] - ya[act])
            filled = np.where(buy_yes[act], fyt[act], fnt[act])
            c_a = cla[act]
            bt = cluster_bootstrap_mean(tk_pnl, c_a)
            bn = cluster_bootstrap_mean(nm_pnl, c_a)
            ba = cluster_bootstrap_mean(nm_pnl[filled], c_a[filled]) if filled.any() else {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None}
            bu = cluster_bootstrap_mean(np.where(filled, nm_pnl, 0.0), c_a)
            trades[f"edge_{int(thr*100)}c"] = {
                "n": int(act.sum()), "n_yes": int(buy_yes.sum()), "n_no": int(buy_no.sum()),
                "taker_c": round(100 * bt["mean"], 3), "taker_ci": [round(100 * bt["ci_lo"], 3), round(100 * bt["ci_hi"], 3)],
                "naive_maker_c": round(100 * bn["mean"], 3), "naive_maker_ci": [round(100 * bn["ci_lo"], 3), round(100 * bn["ci_hi"], 3)],
                "fill_rate": round(float(filled.mean()), 4),
                "as_maker_filled_c": round(100 * ba["mean"], 3) if ba["mean"] is not None else None,
                "as_maker_filled_ci": [round(100 * ba["ci_lo"], 3), round(100 * ba["ci_hi"], 3)] if ba["mean"] is not None else None,
                "as_maker_uncond_c": round(100 * bu["mean"], 3), "as_maker_uncond_ci": [round(100 * bu["ci_lo"], 3), round(100 * bu["ci_hi"], 3)],
            }
        out[mname] = {
            "n": int(len(sub)), "n_games": int(sub["espn_event_id"].nunique()),
            "ll_kalshi": round(float(ll_k.mean()), 5), "ll_model": round(float(ll_m.mean()), 5),
            "delta_ll": round(float(bs["mean"]), 5),
            "delta_ll_ci": [round(float(bs["ci_lo"]), 5), round(float(bs["ci_hi"]), 5)],
            "by_series": by_s, "trades": trades,
        }
    return out


def main():
    mdf = pd.read_parquet(DATA_DIR / "settled_markets_matched.parquet")
    gdf = pd.read_parquet(DATA_DIR / "espn_games.parquet")
    ldf = pd.read_parquet(DATA_DIR / "espn_player_logs.parquet")
    candles = json.loads(gzip.decompress((DATA_DIR / "candles_1m.json.gz").read_bytes()))

    # REST log audit
    log_rows = [json.loads(l) for l in open(DATA_DIR / "request_log.jsonl")]
    n_429 = sum(1 for r in log_rows if r["status"] == 429)
    ts_l = [r["start_unix"] for r in log_rows]
    min_gap = min(ts_l[i] - ts_l[i - 1] for i in range(1, len(ts_l))) if len(ts_l) > 1 else None

    # Dataset summary
    dataset_summary = {
        "total_settled_pulled": int(len(mdf)),
        "by_series_pulled": {
            s: {
                "markets": int((mdf["series"] == s).sum()),
                "games": int(mdf.loc[mdf["series"] == s, "espn_event_id"].nunique()),
                "date_min": str(mdf.loc[mdf["series"] == s, "game_date_et"].min()),
                "date_max": str(mdf.loc[mdf["series"] == s, "game_date_et"].max()),
                "median_settled_vol": float(mdf.loc[mdf["series"] == s, "volume_fp"].median()),
                "scalar_count": int(((mdf["series"] == s) & (mdf["result"] == "scalar")).sum()),
                "scalar_rate": round(float((mdf.loc[mdf["series"] == s, "result"] == "scalar").mean()), 4),
            }
            for s in SERIES_LIST
        },
        "espn_games_total": int(len(gdf)),
        "espn_date_range": [str(gdf["game_date_et"].min()), str(gdf["game_date_et"].max())],
        "espn_player_rows": int(len(ldf)),
        "rest_calls": int(len(log_rows)),
        "rest_429s": int(n_429),
        "rest_min_gap_s": round(float(min_gap), 3) if min_gap is not None else None,
    }

    # Extract panel for sampled games
    sub_m = mdf[mdf["ticker"].isin(candles.keys())].copy()
    panel = extract_quotes_and_paths(sub_m, candles)
    panel = match_players(panel, ldf)

    # Build strictly causal features & walk-forward models
    espn_feats = build_causal_player_features(ldf, gdf)
    panel = run_walkforward_models(panel, espn_feats)
    panel.to_parquet(DATA_DIR / "eval_panel.parquet", index=False)

    results = {
        "dataset": dataset_summary,
        "sampled_panel": {
            "games": int(panel["espn_event_id"].nunique()),
            "dates": int(panel["game_date_et"].nunique()),
            "date_range": [str(panel["game_date_et"].min()), str(panel["game_date_et"].max())],
            "markets_with_candles": int(len(panel)),
            "markets_with_2h_quote": int(panel["mid_2h"].notna().sum()),
            "markets_with_30m_quote": int(panel["mid_30m"].notna().sum()),
            "player_match_rate": round(float(panel["athlete_id"].notna().mean()), 4),
        },
        "capacity": audit_capacity(),
        "calibration_2h": eval_calibration(panel, "2h"),
        "calibration_30m": eval_calibration(panel, "30m"),
        "calibration_by_series_30m": {s: eval_calibration(panel[panel["series"] == s], "30m") for s in SERIES_LIST},
        "execution_2h": eval_execution_strategies(panel, "2h", include_scalar=True),
        "execution_30m": eval_execution_strategies(panel, "30m", include_scalar=True),
        "execution_30m_by_series": {s: eval_execution_strategies(panel[panel["series"] == s], "30m", include_scalar=True) for s in SERIES_LIST},
        "models_2h": eval_causal_models(panel, "2h"),
        "models_30m": eval_causal_models(panel, "30m"),
    }

    (DATA_DIR / "results.json").write_text(json.dumps(results, indent=2))
    print("\n=== SUMMARY ===")
    print("Panel:", results["sampled_panel"])
    for tag in ["2h", "30m"]:
        cal = results[f"calibration_{tag}"]
        print(f"\n--- Calibration T-{tag} (N={cal['n']}, games={cal['n_games']}) ---")
        print(f"  LL={cal['log_loss']:.5f}, Brier={cal['brier']:.5f}, ECE={cal['ece']:.4f}, slope={cal['cal_slope']:.3f}, intercept={cal['cal_intercept']:.3f}")
        for k, v in cal["flb"].items():
            print(f"  FLB {k}: n={v['n']} mean_p={v['mean_p']:.3f} mean_y={v['mean_y']:.3f} bias={v['bias_c']:+.2f}c [{v['ci_lo_c']:+.2f}, {v['ci_hi_c']:+.2f}]")
        ex = results[f"execution_{tag}"]
        print(f"--- Execution T-{tag} ---")
        for k in ["blind_yes_contested", "blind_no_contested", "flb_fade_longshots_le25_NO", "flb_buy_favorites_ge75_YES"]:
            v = ex[k]
            print(f"  {k} (n={v['n']}): taker={v['taker_c']:+.2f}c {v['taker_ci']} | naive_mk={v['naive_maker_c']:+.2f}c | AS_mk(touch, fill={v['fill_rate_touch']:.1%})={v['as_maker_touch_c']}c {v['as_maker_touch_ci']} | AS_drag={v['adverse_selection_drag_c']}c")
        print("  Scratch/AS:", ex["scratch_adverse_selection"])
        md = results[f"models_{tag}"]
        print(f"--- Causal Models T-{tag} ---")
        for mname, mv in md.items():
            if mv.get("n", 0) == 0: continue
            print(f"  {mname} (n={mv['n']}): LL_k={mv['ll_kalshi']:.5f} LL_m={mv['ll_model']:.5f} dLL={mv['delta_ll']:+.5f} {mv['delta_ll_ci']}")
            for tk, tv in mv["trades"].items():
                if tv.get("n", 0) == 0: continue
                print(f"    {tk} (n={tv['n']}): taker={tv['taker_c']:+.2f}c {tv['taker_ci']} | naive={tv['naive_maker_c']:+.2f}c | AS_filled(fill={tv['fill_rate']:.1%})={tv['as_maker_filled_c']}c {tv['as_maker_filled_ci']}")


if __name__ == "__main__":
    main()