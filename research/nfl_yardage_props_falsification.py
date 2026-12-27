#!/usr/bin/env python3
"""Offline falsification of Kalshi 0c-maker NFL yardage & reception props:
KXNFLRECYDS, KXNFLREC, KXNFLRSHYDS.

Tests:
  1. Settled 2026 universe inventory & settlement rules (including scalar DNP/inactive).
  2. Pregame calibration & taker EV net of 0.07*p*(1-p) at T-2h and T-30m.
  3. Passive 0c-maker EV: naive touch upper bound vs adverse-selection-discounted
     (touch-or-cross & strict cross-through candle paths), post-fill markout,
     filled vs unfilled PnL gap, and injury/inactive/lineup-news pick-off.
  4. Strictly causal walk-forward nflverse model vs Kalshi midpoint (Delta-LL + 95% CI,
     taker & maker net EV).

All CIs are game-cluster bootstrap (1,000 resamples over unique NFL games).
"""
import gzip
import json
import math
import re
import datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit as sp_logit

REPO = Path("/Users/tofuinparis/Projects/sports")
D = REPO / "data" / "spl89"
PP = REPO / "data" / "player_props"
SERIES = ["KXNFLRECYDS", "KXNFLREC", "KXNFLRSHYDS"]
STAT_COL = {
    "KXNFLRECYDS": "receiving_yards",
    "KXNFLREC": "receptions",
    "KXNFLRSHYDS": "rushing_yards",
}
MON = {"JAN":1,"FEB":2,"MAR":3,"APR":4,"MAY":5,"JUN":6,"JUL":7,"AUG":8,"SEP":9,"OCT":10,"NOV":11,"DEC":12}
TEAM_MAP = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}
U = dt.timezone.utc
RNG = np.random.default_rng(20261227)
NBOOT = 1000


def norm_name(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]+", "", str(s).lower())
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def clip_p(p, eps=1e-4):
    return np.clip(np.asarray(p, float), eps, 1.0 - eps)


def safe_logit(p):
    return sp_logit(clip_p(p, 1e-3))


def taker_fee(p):
    p = np.asarray(p, float)
    return 0.07 * p * (1.0 - p)


def log_loss_rows(y, p):
    p = clip_p(p, 1e-4)
    y = np.asarray(y, float)
    return y * np.log(p) + (1.0 - y) * np.log(1.0 - p)


def cluster_boot_ci(vals, clusters, stat=np.mean, nboot=NBOOT):
    v = np.asarray(vals, float)
    cl = np.asarray(clusters)
    mask = np.isfinite(v)
    v, cl = v[mask], cl[mask]
    if len(v) == 0:
        return (np.nan, np.nan)
    uniq = np.unique(cl)
    if len(uniq) < 2:
        m = float(stat(v))
        return (m, m)
    idx = [np.where(cl == c)[0] for c in uniq]
    boots = np.empty(nboot, float)
    k = len(uniq)
    for i in range(nboot):
        pick = RNG.integers(0, k, size=k)
        ii = np.concatenate([idx[j] for j in pick])
        boots[i] = stat(v[ii])
    return (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def fit_l2_logreg(X, y, l2=5.0):
    """Standardized L2-regularized logistic regression via L-BFGS."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = np.nan_to_num((X - mu) / sd, nan=0.0)
    n, d = Xs.shape

    def obj_grad(w):
        b, coef = w[0], w[1:]
        z = b + Xs @ coef
        p = expit(z)
        # negative log-likelihood + L2 penalty on coef
        loss = -np.mean(y * np.log(clip_p(p, 1e-7)) + (1.0 - y) * np.log(clip_p(1.0 - p, 1e-7)))
        loss += 0.5 * (l2 / n) * np.sum(coef ** 2)
        diff = (p - y) / n
        gb = np.sum(diff)
        gc = Xs.T @ diff + (l2 / n) * coef
        return loss, np.concatenate([[gb], gc])

    res = minimize(obj_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    return res.x, mu, sd


def pred_l2_logreg(model, X):
    w, mu, sd = model
    Xs = np.nan_to_num((np.asarray(X, float) - mu) / sd, nan=0.0)
    return expit(w[0] + Xs @ w[1:])


# ------------------------------------------------------------------ 1. Load data
def load_games():
    g = pd.read_csv(PP / "games.csv")
    g = g[g.season.isin([2025, 2026])].copy()
    g["kick"] = [
        dt.datetime.fromisoformat(f"{r.gameday} {r.gametime}")
        .replace(tzinfo=ZoneInfo("America/New_York"))
        .astimezone(U)
        for r in g.itertuples()
    ]
    # Vegas pregame implied team totals:
    # In nflverse games.csv, spread_line > 0 means home is favored by spread_line
    # home_imp = (total_line + spread_line) / 2, away_imp = (total_line - spread_line) / 2
    g["home_imp"] = (g["total_line"] + g["spread_line"]) / 2.0
    g["away_imp"] = (g["total_line"] - g["spread_line"]) / 2.0
    return g


def load_settled_universe(g26):
    inv = {}
    rows = []
    for s in SERIES:
        ser = json.loads((D / f"series_{s}.json").read_text()).get("series", {})
        live_d = json.loads(gzip.decompress((D / f"settled_live_{s}.json.gz").read_bytes()))
        hist_d = json.loads(gzip.decompress((D / f"settled_hist_{s}.json.gz").read_bytes()))
        ldf = pd.DataFrame(live_d["markets"]).drop_duplicates("ticker")
        ldf["series"] = s
        ldf["vol"] = pd.to_numeric(ldf.get("volume_fp", 0), errors="coerce").fillna(0.0)
        hdf = pd.DataFrame(hist_d["markets"]).drop_duplicates("ticker")
        hdf["vol"] = pd.to_numeric(hdf.get("volume_fp", 0), errors="coerce").fillna(0.0)

        def edates(df):
            ds = []
            for e in df.event_ticker:
                s2 = e.split("-")[1]
                ds.append(dt.date(2000 + int(s2[:2]), MON[s2[2:5]], int(s2[5:7])))
            return pd.Series(ds)

        ld, hd = edates(ldf), edates(hdf)
        inv[s] = {
            "fee_type": ser.get("fee_type"),
            "fee_multiplier": ser.get("fee_multiplier"),
            "live_markets": int(len(ldf)),
            "live_truncated": bool(live_d.get("truncated")),
            "live_events": int(ldf.event_ticker.nunique()),
            "live_date_range": [str(ld.min()), str(ld.max())],
            "live_results": ldf["result"].value_counts(dropna=False).to_dict(),
            "live_total_volume": float(ldf["vol"].sum()),
            "live_vol_gt0_share": float((ldf["vol"] > 0).mean()),
            "hist_probed_markets": int(len(hdf)),
            "hist_truncated": bool(hist_d.get("truncated")),
            "hist_date_range": [str(hd.min()), str(hd.max())],
        }
        rows.append(ldf)
    df = pd.concat(rows, ignore_index=True)

    # Match events to 2026 games.csv
    ev_map = {}
    for e in df.event_ticker.unique():
        s2 = e.split("-")[1]
        ed = dt.date(2000 + int(s2[:2]), MON[s2[2:5]], int(s2[5:7]))
        t = s2[7:]
        found = None
        for i in range(2, len(t) - 1):
            x, y = TEAM_MAP.get(t[:i], t[:i]), TEAM_MAP.get(t[i:], t[i:])
            for dd in (ed, ed - dt.timedelta(days=1)):
                m = g26[
                    (g26.gameday == str(dd))
                    & (
                        ((g26.away_team == x) & (g26.home_team == y))
                        | ((g26.away_team == y) & (g26.home_team == x))
                    )
                ]
                if len(m) == 1:
                    found = m.iloc[0]
                    break
            if found is not None:
                break
        if found is not None:
            ev_map[e] = {
                "game_id": found.game_id,
                "week": int(found.week),
                "gameday": str(found.gameday),
                "kick_ts": int(found.kick.timestamp()),
                "kick_utc": found.kick.isoformat(),
                "away": found.away_team,
                "home": found.home_team,
                "away_imp": float(found.away_imp) if pd.notna(found.away_imp) else np.nan,
                "home_imp": float(found.home_imp) if pd.notna(found.home_imp) else np.nan,
            }
    meta = df.event_ticker.map(ev_map)
    for k in ["game_id", "week", "gameday", "kick_ts", "kick_utc", "away", "home", "away_imp", "home_imp"]:
        df[k] = meta.map(lambda d: d[k] if isinstance(d, dict) else None)
    df = df[df.game_id.notna()].copy()

    # Parse threshold & player name & player team
    df["thr"] = pd.to_numeric(df.ticker.str.rsplit("-", n=1).str[-1], errors="coerce")
    df["player_raw"] = df["title"].str.split(":").str[0].str.strip()
    df["player_norm"] = df["player_raw"].map(norm_name)

    def extract_pteam(r):
        # ticker part 2 starts with team code e.g. ATLCBLAIR19 or TBEEGBUKA2
        seg = r.ticker.split("-")[2]
        for code in [r.away, r.home]:
            if seg.startswith(code):
                return code
        # check reverse TEAM_MAP
        for k, v in TEAM_MAP.items():
            if v in (r.away, r.home) and seg.startswith(k):
                return v
        return None

    df["pteam"] = [extract_pteam(r) for r in df.itertuples()]
    df["opp"] = np.where(df["pteam"] == df["home"], df["away"], np.where(df["pteam"] == df["away"], df["home"], None))
    df["imp"] = np.where(df["pteam"] == df["home"], df["home_imp"], np.where(df["pteam"] == df["away"], df["away_imp"], np.nan))

    # Settlement payoff: yes=1.0, no=0.0, scalar=settlement_value_dollars
    sv = pd.to_numeric(df.get("settlement_value_dollars", np.nan), errors="coerce")
    df["y_payoff"] = np.where(df["result"] == "yes", 1.0, np.where(df["result"] == "no", 0.0, sv))
    df["is_binary"] = df["result"].isin(["yes", "no"])
    df["is_scalar"] = df["result"] == "scalar"
    return df, inv


# ------------------------------------------------------------------ 2. Extract candle quotes & paths
def build_candle_panel(all_df):
    candles = json.loads(gzip.decompress((D / "candles_panel.json.gz").read_bytes()))
    panel = all_df[all_df.ticker.isin(candles.keys())].copy().reset_index(drop=True)

    def fval(d, k):
        if not isinstance(d, dict):
            return np.nan
        v = d.get(k)
        return float(v) if v is not None else np.nan

    rec = []
    for r in panel.itertuples():
        cs = candles.get(r.ticker) or []
        cs = sorted(cs, key=lambda x: x["end_period_ts"])
        kick = int(r.kick_ts)
        row = {"ticker": r.ticker, "n_candles": len(cs)}

        # Extract quotes at T-2h, T-30m, and closing pre-kickoff (latest candle <= kick)
        def get_quote_at(t_target):
            best = None
            for c in cs:
                if c["end_period_ts"] <= t_target:
                    best = c
            if best is None:
                return (np.nan, np.nan, np.nan, np.nan)
            b = fval(best.get("yes_bid"), "close_dollars")
            a = fval(best.get("yes_ask"), "close_dollars")
            age = (t_target - best["end_period_ts"]) / 3600.0
            return (b, a, (b + a) / 2.0 if np.isfinite(b) and np.isfinite(a) else np.nan, age, best["end_period_ts"])

        for h, lab in [(2.0, "2h"), (0.5, "30m"), (0.0, "close")]:
            q = get_quote_at(kick - int(h * 3600))
            if len(q) == 4:
                b, a, m, age, ts = np.nan, np.nan, np.nan, np.nan, np.nan
            else:
                b, a, m, age, ts = q
            row[f"bid_{lab}"] = b
            row[f"ask_{lab}"] = a
            row[f"mid_{lab}"] = m
            row[f"spread_{lab}"] = a - b if np.isfinite(a) and np.isfinite(b) else np.nan
            row[f"age_{lab}"] = age
            row[f"ts_{lab}"] = ts

        # Subsequent pre-kickoff path from T-2h (and T-30m) up to kick_ts (inclusive of candle ending at kick_ts)
        for lab in ("2h", "30m"):
            q_ts = row[f"ts_{lab}"]
            q_bid = row[f"bid_{lab}"]
            q_ask = row[f"ask_{lab}"]
            sub = [c for c in cs if np.isfinite(q_ts) and q_ts < c["end_period_ts"] <= kick]
            row[f"n_post_{lab}"] = len(sub)
            if not sub or not (np.isfinite(q_bid) and np.isfinite(q_ask)):
                for fld in ["fill_yes_tc", "fill_no_tc", "fill_yes_sc", "fill_no_sc", "post_vol"]:
                    row[f"{fld}_{lab}"] = np.nan
                continue

            post_vol = 0.0
            fy_tc = fn_tc = fy_sc = fn_sc = False
            for c in sub:
                vol = float(c.get("volume_fp") or 0.0)
                post_vol += vol
                p_low = fval(c.get("price"), "low_dollars")
                p_high = fval(c.get("price"), "high_dollars")
                b_low = fval(c.get("yes_bid"), "low_dollars")
                b_high = fval(c.get("yes_bid"), "high_dollars")
                a_low = fval(c.get("yes_ask"), "low_dollars")
                a_high = fval(c.get("yes_ask"), "high_dollars")

                # Resting YES bid at q_bid:
                # Touch-or-cross: trade at <= q_bid (with vol>0) OR ask <= q_bid OR bid dropped strictly below q_bid
                if (vol > 0 and np.isfinite(p_low) and p_low <= q_bid + 1e-9) or (np.isfinite(a_low) and a_low <= q_bid + 1e-9) or (np.isfinite(b_low) and b_low < q_bid - 1e-9):
                    fy_tc = True
                # Strict cross-through: trade strictly below q_bid (with vol>0) OR ask <= q_bid OR bid strictly below q_bid
                if (vol > 0 and np.isfinite(p_low) and p_low < q_bid - 1e-9) or (np.isfinite(a_low) and a_low <= q_bid + 1e-9) or (np.isfinite(b_low) and b_low < q_bid - 1e-9):
                    fy_sc = True

                # Resting NO bid (selling YES at q_ask):
                if (vol > 0 and np.isfinite(p_high) and p_high >= q_ask - 1e-9) or (np.isfinite(b_high) and b_high >= q_ask - 1e-9) or (np.isfinite(a_high) and a_high > q_ask + 1e-9):
                    fn_tc = True
                if (vol > 0 and np.isfinite(p_high) and p_high > q_ask + 1e-9) or (np.isfinite(b_high) and b_high >= q_ask - 1e-9) or (np.isfinite(a_high) and a_high > q_ask + 1e-9):
                    fn_sc = True

            row[f"fill_yes_tc_{lab}"] = float(fy_tc)
            row[f"fill_no_tc_{lab}"] = float(fn_tc)
            row[f"fill_yes_sc_{lab}"] = float(fy_sc)
            row[f"fill_no_sc_{lab}"] = float(fn_sc)
            row[f"post_vol_{lab}"] = post_vol

        rec.append(row)

    qdf = pd.DataFrame(rec)
    panel = panel.merge(qdf, on="ticker", how="left")
    for lab in ("2h", "30m"):
        panel[f"valid_{lab}"] = (
            panel[f"bid_{lab}"].notna()
            & panel[f"ask_{lab}"].notna()
            & (panel[f"bid_{lab}"] > 0.0)
            & (panel[f"ask_{lab}"] < 1.0)
            & (panel[f"ask_{lab}"] >= panel[f"bid_{lab}"])
            & (panel[f"age_{lab}"] <= 12.0)
            & panel["y_payoff"].notna()
        )
    return panel


# ------------------------------------------------------------------ 3. Calibration & Taker EV
def analyze_calibration_and_taker(panel):
    out = {}
    bins = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0001]
    labels = ["0-10c", "10-25c", "25-50c", "50-75c", "75-90c", "90-100c"]

    for lab in ("2h", "30m"):
        v = panel[panel[f"valid_{lab}"]].copy()
        v["bucket"] = pd.cut(v[f"mid_{lab}"], bins=bins, labels=labels, right=False)
        v["bias"] = v["y_payoff"] - v[f"mid_{lab}"]
        v["taker_yes"] = v["y_payoff"] - v[f"ask_{lab}"] - taker_fee(v[f"ask_{lab}"])
        no_px = 1.0 - v[f"bid_{lab}"]
        v["taker_no"] = (1.0 - v["y_payoff"]) - no_px - taker_fee(no_px)

        by_bucket = []
        for b in labels:
            sub = v[v["bucket"] == b]
            if not len(sub):
                continue
            b_lo, b_hi = cluster_boot_ci(sub["bias"], sub["game_id"])
            ty_lo, ty_hi = cluster_boot_ci(sub["taker_yes"], sub["game_id"])
            tn_lo, tn_hi = cluster_boot_ci(sub["taker_no"], sub["game_id"])
            by_bucket.append({
                "bucket": b,
                "n": int(len(sub)),
                "mean_mid": float(sub[f"mid_{lab}"].mean()),
                "mean_y": float(sub["y_payoff"].mean()),
                "mean_spread": float(sub[f"spread_{lab}"].mean()),
                "bias": float(sub["bias"].mean()),
                "bias_ci": [b_lo, b_hi],
                "taker_yes_ev": float(sub["taker_yes"].mean()),
                "taker_yes_ci": [ty_lo, ty_hi],
                "taker_no_ev": float(sub["taker_no"].mean()),
                "taker_no_ci": [tn_lo, tn_hi],
            })

        by_series = {}
        for s in SERIES:
            sub = v[v["series"] == s]
            b_lo, b_hi = cluster_boot_ci(sub["bias"], sub["game_id"])
            ty_lo, ty_hi = cluster_boot_ci(sub["taker_yes"], sub["game_id"])
            tn_lo, tn_hi = cluster_boot_ci(sub["taker_no"], sub["game_id"])
            # Longshot (<25c) vs Favorite (>75c) FLB check
            ls = sub[sub[f"mid_{lab}"] < 0.25]
            fv = sub[sub[f"mid_{lab}"] > 0.75]
            ls_ci = cluster_boot_ci(ls["bias"], ls["game_id"]) if len(ls) else (np.nan, np.nan)
            fv_ci = cluster_boot_ci(fv["bias"], fv["game_id"]) if len(fv) else (np.nan, np.nan)
            by_series[s] = {
                "n": int(len(sub)),
                "mean_mid": float(sub[f"mid_{lab}"].mean()),
                "mean_y": float(sub["y_payoff"].mean()),
                "mean_spread": float(sub[f"spread_{lab}"].mean()),
                "bias": float(sub["bias"].mean()),
                "bias_ci": [b_lo, b_hi],
                "taker_yes_ev": float(sub["taker_yes"].mean()),
                "taker_yes_ci": [ty_lo, ty_hi],
                "taker_no_ev": float(sub["taker_no"].mean()),
                "taker_no_ci": [tn_lo, tn_hi],
                "longshot_lt25_bias": float(ls["bias"].mean()) if len(ls) else np.nan,
                "longshot_lt25_ci": list(ls_ci),
                "longshot_lt25_taker_no_ev": float(ls["taker_no"].mean()) if len(ls) else np.nan,
                "longshot_lt25_taker_no_ci": list(cluster_boot_ci(ls["taker_no"], ls["game_id"])) if len(ls) else [np.nan, np.nan],
                "fav_gt75_bias": float(fv["bias"].mean()) if len(fv) else np.nan,
                "fav_gt75_ci": list(fv_ci),
            }

        # Threshold buckets per series
        thr_bins = {
            "KXNFLRECYDS": [(0, 16, "5-15"), (16, 36, "20-35"), (36, 56, "40-55"), (56, 86, "60-85"), (86, 999, "90+")],
            "KXNFLREC": [(0, 2.5, "1-2"), (2.5, 4.5, "3-4"), (4.5, 6.5, "5-6"), (6.5, 99, "7+")],
            "KXNFLRSHYDS": [(0, 16, "5-15"), (16, 36, "20-35"), (36, 56, "40-55"), (56, 999, "60+")],
        }
        by_thr = {}
        for s in SERIES:
            sub = v[v["series"] == s]
            rows = []
            for lo, hi, tlab in thr_bins[s]:
                ts = sub[(sub["thr"] >= lo) & (sub["thr"] < hi)]
                if not len(ts):
                    continue
                rows.append({
                    "thr_band": tlab,
                    "n": int(len(ts)),
                    "mean_mid": float(ts[f"mid_{lab}"].mean()),
                    "mean_y": float(ts["y_payoff"].mean()),
                    "bias": float(ts["bias"].mean()),
                    "bias_ci": list(cluster_boot_ci(ts["bias"], ts["game_id"])),
                    "taker_yes_ev": float(ts["taker_yes"].mean()),
                    "taker_no_ev": float(ts["taker_no"].mean()),
                })
            by_thr[s] = rows

        out[lab] = {
            "n_valid": int(len(v)),
            "n_games": int(v["game_id"].nunique()),
            "by_bucket": by_bucket,
            "by_series": by_series,
            "by_threshold": by_thr,
        }
    return out


# ------------------------------------------------------------------ 4. Passive 0c-Maker & Adverse Selection
def maker_stats_slice(sub, lab):
    if not len(sub):
        return {}
    bid = sub[f"bid_{lab}"].values
    ask = sub[f"ask_{lab}"].values
    y = sub["y_payoff"].values
    mclose = sub["mid_close"].values
    cl = sub["game_id"].values

    naive_yes = y - bid
    naive_no = ask - y
    naive_both = 0.5 * (naive_yes + naive_no)

    res = {
        "n": int(len(sub)),
        "mean_spread": float(np.mean(ask - bid)),
        "naive_yes_ev": float(np.mean(naive_yes)),
        "naive_yes_ci": list(cluster_boot_ci(naive_yes, cl)),
        "naive_no_ev": float(np.mean(naive_no)),
        "naive_no_ci": list(cluster_boot_ci(naive_no, cl)),
        "naive_2sided_ev": float(np.mean(naive_both)),
        "naive_2sided_ci": list(cluster_boot_ci(naive_both, cl)),
    }

    for mode, tag in [("tc", "touch_or_cross"), ("sc", "strict_cross")]:
        fy = sub[f"fill_yes_{mode}_{lab}"].values
        fn = sub[f"fill_no_{mode}_{lab}"].values
        has_path = np.isfinite(fy) & np.isfinite(fn)
        if not has_path.any():
            continue
        fy_m = fy[has_path] == 1.0
        fn_m = fn[has_path] == 1.0
        ny = naive_yes[has_path]
        nn = naive_no[has_path]
        cl_p = cl[has_path]
        mc = mclose[has_path]
        b_p = bid[has_path]
        a_p = ask[has_path]

        # Unconditional PnL per quoted contract (0 if unfilled)
        u_yes = np.where(fy_m, ny, 0.0)
        u_no = np.where(fn_m, nn, 0.0)
        u_both = 0.5 * (u_yes + u_no)

        # Markout on filled quotes:
        # (a) fill-to-close markout (includes half-spread): mid_close - fill_px
        # (b) mid-to-mid adverse drift (pure price move against maker): mid_close - mid_quote (YES), mid_quote - mid_close (NO)
        mq = 0.5 * (b_p + a_p)
        mk_yes = (mc - b_p)[fy_m]
        mk_no = (a_p - mc)[fn_m]
        drift_yes = (mc - mq)[fy_m]
        drift_no = (mq - mc)[fn_m]

        res[tag] = {
            "n_with_path": int(has_path.sum()),
            "yes_fill_rate": float(fy_m.mean()),
            "no_fill_rate": float(fn_m.mean()),
            "yes_filled_pnl": float(ny[fy_m].mean()) if fy_m.any() else np.nan,
            "yes_filled_ci": list(cluster_boot_ci(ny[fy_m], cl_p[fy_m])) if fy_m.any() else [np.nan, np.nan],
            "yes_unfilled_pnl": float(ny[~fy_m].mean()) if (~fy_m).any() else np.nan,
            "yes_filled_markout": float(np.nanmean(mk_yes)) if len(mk_yes) else np.nan,
            "yes_filled_mid_drift": float(np.nanmean(drift_yes)) if len(drift_yes) else np.nan,
            "no_filled_pnl": float(nn[fn_m].mean()) if fn_m.any() else np.nan,
            "no_filled_ci": list(cluster_boot_ci(nn[fn_m], cl_p[fn_m])) if fn_m.any() else [np.nan, np.nan],
            "no_unfilled_pnl": float(nn[~fn_m].mean()) if (~fn_m).any() else np.nan,
            "no_filled_markout": float(np.nanmean(mk_no)) if len(mk_no) else np.nan,
            "no_filled_mid_drift": float(np.nanmean(drift_no)) if len(drift_no) else np.nan,
            "uncond_yes_ev": float(u_yes.mean()),
            "uncond_yes_ci": list(cluster_boot_ci(u_yes, cl_p)),
            "uncond_no_ev": float(u_no.mean()),
            "uncond_no_ci": list(cluster_boot_ci(u_no, cl_p)),
            "uncond_2sided_ev": float(u_both.mean()),
            "uncond_2sided_ci": list(cluster_boot_ci(u_both, cl_p)),
        }
    return res


def analyze_passive_maker(panel):
    out = {}
    bins = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0001]
    labels = ["0-10c", "10-25c", "25-50c", "50-75c", "75-90c", "90-100c"]

    for lab in ("2h", "30m"):
        v = panel[panel[f"valid_{lab}"]].copy()
        v["bucket"] = pd.cut(v[f"mid_{lab}"], bins=bins, labels=labels, right=False)
        v["abs_move"] = (v["mid_close"] - v[f"mid_{lab}"]).abs()

        res = {
            "pooled": maker_stats_slice(v, lab),
            "by_series": {s: maker_stats_slice(v[v["series"] == s], lab) for s in SERIES},
            "by_bucket": {b: maker_stats_slice(v[v["bucket"] == b], lab) for b in labels},
            # Explicit injury / inactive / lineup-news pick-off splits:
            "pickoff_scalar_vs_binary": {
                "scalar_dnp": maker_stats_slice(v[v["is_scalar"]], lab),
                "binary_active": maker_stats_slice(v[v["is_binary"]], lab),
            },
            "pickoff_news_jump_8c": {
                "jump_ge_8c": maker_stats_slice(v[v["abs_move"] >= 0.08], lab),
                "quiet_lt_8c": maker_stats_slice(v[v["abs_move"] < 0.08], lab),
            },
            "pickoff_news_jump_5c": {
                "jump_ge_5c": maker_stats_slice(v[v["abs_move"] >= 0.05], lab),
                "quiet_lt_5c": maker_stats_slice(v[v["abs_move"] < 0.05], lab),
            },
        }
        out[lab] = res
    return out


# ------------------------------------------------------------------ 5. Causal Walk-Forward nflverse Model
def load_nflverse_stats(g):
    s25 = pd.read_parquet(PP / "stats_player_week_2025.parquet")
    s26 = pd.read_parquet(PP / "stats_player_week_2026.parquet")
    s = pd.concat([s25, s26], ignore_index=True)
    # Regular season + playoffs in 2025; regular season in 2026
    s["t"] = np.where(s["season"] == 2025, s["week"] - 30, s["week"])  # strictly ordered time index; all 2025 < all 2026
    s["nn"] = s["player_display_name"].map(norm_name)
    s["team_c"] = s["team"].replace(TEAM_MAP)
    s["opp_c"] = s["opponent_team"].replace(TEAM_MAP)
    for col in ["receiving_yards", "receptions", "rushing_yards", "targets", "carries", "target_share", "air_yards_share"]:
        if col in s.columns:
            s[col] = pd.to_numeric(s[col], errors="coerce").fillna(0.0)
        else:
            s[col] = 0.0

    # Attach Vegas implied team points per (season, week, team_c)
    gh = g[["season", "week", "home_team", "home_imp"]].rename(columns={"home_team": "team_c", "home_imp": "imp"})
    ga = g[["season", "week", "away_team", "away_imp"]].rename(columns={"away_team": "team_c", "away_imp": "imp"})
    timp = pd.concat([gh, ga], ignore_index=True)
    timp["team_c"] = timp["team_c"].replace(TEAM_MAP)
    s = s.merge(timp, on=["season", "week", "team_c"], how="left")

    # Opponent allowed totals per (season, week, opp_c)
    opp_tot = s.groupby(["season", "week", "t", "opp_c"], as_index=False)[
        ["receiving_yards", "receptions", "rushing_yards"]
    ].sum().rename(columns={
        "opp_c": "def_team",
        "receiving_yards": "opp_recyds",
        "receptions": "opp_rec",
        "rushing_yards": "opp_rshyds",
    })
    return s, opp_tot


def build_causal_player_features(panel, s, opp_tot):
    """Build strictly causal nflverse features for every panel market (only t < week)."""
    # Pre-index stats by normalized name and opponent defense by team
    s_by_nn = {k: grp.sort_values("t") for k, grp in s.groupby("nn")}
    opp_by_team = {k: grp.sort_values("t") for k, grp in opp_tot.groupby("def_team")}
    pos_mode = s.groupby("nn")["position"].agg(lambda x: x.mode().iloc[0] if len(x.mode()) else "UNK").to_dict()

    # Global prior means/stds per series for shrinkage
    priors = {
        "KXNFLRECYDS": (28.0, 26.0),
        "KXNFLREC": (2.6, 2.2),
        "KXNFLRSHYDS": (32.0, 30.0),
    }

    rows = []
    matched = 0
    for r in panel.itertuples():
        w = int(r.week)
        ser = r.series
        col = STAT_COL[ser]
        p_mu, p_sd = priors[ser]
        thr = float(r.thr)

        cand = s_by_nn.get(r.player_norm)
        hist = cand[cand["t"] < w] if cand is not None else pd.DataFrame()
        if len(hist) and hist["player_id"].nunique() > 1 and r.pteam:
            h2 = hist[hist["team_c"] == r.pteam]
            if len(h2):
                hist = h2

        has_hist = len(hist) > 0
        if has_hist:
            matched += 1
        h26 = hist[hist["season"] == 2026] if has_hist else hist
        h25 = hist[hist["season"] == 2025] if has_hist else hist

        g26 = len(h26)
        g25 = len(h25)
        vals_all = hist[col].values if has_hist else np.array([], float)
        vals_26 = h26[col].values if g26 else np.array([], float)
        vals_last4 = vals_all[-4:] if len(vals_all) else np.array([], float)

        # Empirical shrunk mean, std, and exceedance rate
        # Weight 2026 more heavily than 2025
        sum_w = g26 + 0.4 * g25
        w_sum = (vals_26.sum() if g26 else 0.0) + 0.4 * (h25[col].sum() if g25 else 0.0)
        shrunk_mean = (w_sum + 3.0 * p_mu) / (sum_w + 3.0)
        shrunk_sd = float(np.std(vals_all)) if len(vals_all) >= 4 else p_sd
        shrunk_sd = 0.65 * shrunk_sd + 0.35 * p_sd

        hits_all = (vals_all >= thr).astype(float) if len(vals_all) else np.array([], float)
        hits_26 = (vals_26 >= thr).astype(float) if g26 else np.array([], float)
        # Normal-approximation prior probability for shrinkage
        z_prior = (shrunk_mean - thr) / max(shrunk_sd, 1.0)
        p_norm = float(expit(1.7 * z_prior))
        emp_rate = (hits_26.sum() + 0.4 * (hits_all[:g25].sum() if g25 else 0.0) + 4.0 * p_norm) / (sum_w + 4.0)

        # Usage features (last 6 games)
        last6 = hist.tail(6) if has_hist else hist
        tgt6 = float(last6["targets"].mean()) if len(last6) else 0.0
        car6 = float(last6["carries"].mean()) if len(last6) else 0.0
        tsh6 = float(last6["target_share"].mean()) if len(last6) else 0.0
        mean4 = float(vals_last4.mean()) if len(vals_last4) else shrunk_mean

        # Opponent allowed in prior 8 games
        odf = opp_by_team.get(r.opp)
        if odf is not None:
            oh = odf[odf["t"] < w].tail(8)
            opp_col = {"KXNFLRECYDS": "opp_recyds", "KXNFLREC": "opp_rec", "KXNFLRSHYDS": "opp_rshyds"}[ser]
            opp_allow = float(oh[opp_col].mean()) if len(oh) else np.nan
        else:
            opp_allow = np.nan

        pos = pos_mode.get(r.player_norm, "UNK")
        rows.append({
            "ticker": r.ticker,
            "has_hist": int(has_hist),
            "g26": g26,
            "g25": g25,
            "shrunk_mean": shrunk_mean,
            "shrunk_sd": shrunk_sd,
            "z_score": (shrunk_mean - thr) / max(shrunk_sd, 1.0),
            "emp_rate": emp_rate,
            "mean4": mean4,
            "z_last4": (mean4 - thr) / max(shrunk_sd, 1.0),
            "tgt6": tgt6,
            "car6": car6,
            "tsh6": tsh6,
            "opp_allow": opp_allow,
            "pos": pos,
        })

    fdf = pd.DataFrame(rows)
    return panel.merge(fdf, on="ticker", how="left"), matched / max(len(panel), 1)


def build_nflverse_train_table(s, opp_tot, series):
    """Build strictly causal player-week-threshold training rows from nflverse 2025 + 2026
    so the pure stats model can be trained purely on historical NFL outcomes (zero Kalshi leakage)."""
    col = STAT_COL[series]
    priors = {"KXNFLRECYDS": (28.0, 26.0), "KXNFLREC": (2.6, 2.2), "KXNFLRSHYDS": (32.0, 30.0)}
    p_mu, p_sd = priors[series]
    thrs = {
        "KXNFLRECYDS": [10, 20, 25, 30, 40, 50, 60, 70, 80],
        "KXNFLREC": [2, 3, 4, 5, 6, 7, 8],
        "KXNFLRSHYDS": [10, 20, 25, 30, 40, 50, 60, 70, 80],
    }[series]
    pos_keep = {"KXNFLRECYDS": ["WR", "TE", "RB"], "KXNFLREC": ["WR", "TE", "RB"], "KXNFLRSHYDS": ["RB", "QB", "WR"]}[series]

    sub = s[s["position"].isin(pos_keep)].copy().sort_values(["player_id", "t"])
    opp_by_team = {k: grp.sort_values("t") for k, grp in opp_tot.groupby("def_team")}
    opp_col = {"KXNFLRECYDS": "opp_recyds", "KXNFLREC": "opp_rec", "KXNFLRSHYDS": "opp_rshyds"}[series]

    rows = []
    for pid, grp in sub.groupby("player_id"):
        grp = grp.sort_values("t")
        vals = grp[col].values
        seasons = grp["season"].values
        weeks = grp["week"].values
        ts = grp["t"].values
        tgts = grp["targets"].values
        cars = grp["carries"].values
        tshs = grp["target_share"].values
        imps = grp["imp"].values
        opps = grp["opp_c"].values
        pos = grp["position"].iloc[0]

        for i in range(1, len(grp)):
            # Only train on rows with at least 1 prior game; skip if player has 0 usage in this stat category
            if seasons[i] == 2025 and weeks[i] < 4:
                continue
            h_vals = vals[:i]
            h_s = seasons[:i]
            if h_vals.sum() == 0 and series == "KXNFLRSHYDS" and pos != "RB":
                continue
            cur_s = seasons[i]
            if cur_s == 2026:
                v26 = h_vals[h_s == 2026]
                v25 = h_vals[h_s == 2025]
            else:
                v26 = h_vals[h_s == 2025]
                v25 = np.array([], float)
            g26, g25 = len(v26), len(v25)
            sum_w = g26 + 0.4 * g25
            w_sum = v26.sum() + 0.4 * v25.sum()
            shrunk_mean = (w_sum + 3.0 * p_mu) / (sum_w + 3.0)
            shrunk_sd = float(np.std(h_vals)) if len(h_vals) >= 4 else p_sd
            shrunk_sd = 0.65 * shrunk_sd + 0.35 * p_sd
            mean4 = float(h_vals[-4:].mean())
            tgt6 = float(tgts[max(0, i-6):i].mean())
            car6 = float(cars[max(0, i-6):i].mean())
            tsh6 = float(tshs[max(0, i-6):i].mean())
            imp = float(imps[i]) if np.isfinite(imps[i]) else 22.0

            odf = opp_by_team.get(opps[i])
            if odf is not None:
                oh = odf[odf["t"] < ts[i]].tail(8)
                opp_allow = float(oh[opp_col].mean()) if len(oh) else np.nan
            else:
                opp_allow = np.nan

            y_actual = vals[i]
            for thr in thrs:
                z = (shrunk_mean - thr) / max(shrunk_sd, 1.0)
                p_norm = float(expit(1.7 * z))
                h26_hit = (v26 >= thr).sum() if g26 else 0.0
                h25_hit = (v25 >= thr).sum() if g25 else 0.0
                emp_rate = (h26_hit + 0.4 * h25_hit + 4.0 * p_norm) / (sum_w + 4.0)
                rows.append({
                    "t": int(ts[i]),
                    "season": int(cur_s),
                    "week": int(weeks[i]),
                    "y": float(y_actual >= thr),
                    "thr": float(thr),
                    "has_hist": 1,
                    "g26": g26,
                    "g25": g25,
                    "shrunk_mean": shrunk_mean,
                    "shrunk_sd": shrunk_sd,
                    "z_score": z,
                    "emp_rate": emp_rate,
                    "mean4": mean4,
                    "z_last4": (mean4 - thr) / max(shrunk_sd, 1.0),
                    "tgt6": tgt6,
                    "car6": car6,
                    "tsh6": tsh6,
                    "imp": imp,
                    "opp_allow": opp_allow,
                    "pos": pos,
                })
    return pd.DataFrame(rows)


def stats_design(df, include_kalshi_mid=False, mid_col="mid_2h"):
    cols = [
        df["z_score"].values,
        df["z_last4"].values,
        safe_logit(df["emp_rate"].values),
        np.log1p(np.maximum(df["thr"].values, 0.0)),
        np.log1p(np.maximum(df["shrunk_mean"].values, 0.0)),
        np.log1p(np.maximum(df["tgt6"].values, 0.0)),
        np.log1p(np.maximum(df["car6"].values, 0.0)),
        df["tsh6"].fillna(0.0).values,
        df["imp"].fillna(22.0).values,
        df["opp_allow"].fillna(df["opp_allow"].mean() if df["opp_allow"].notna().any() else 200.0).values,
        np.log1p(df["g26"].values),
        df["has_hist"].values,
        (df["pos"] == "WR").astype(float).values,
        (df["pos"] == "RB").astype(float).values,
        (df["pos"] == "TE").astype(float).values,
    ]
    if include_kalshi_mid:
        cols.insert(0, safe_logit(df[mid_col].values))
    return np.column_stack(cols)


def eval_model_trading(sub, p_col, lab, edge_thresholds=(0.03, 0.05, 0.08)):
    out = {}
    y = sub["y_payoff"].values
    bid = sub[f"bid_{lab}"].values
    ask = sub[f"ask_{lab}"].values
    p = sub[p_col].values
    cl = sub["game_id"].values
    fy_tc = sub[f"fill_yes_tc_{lab}"].values
    fn_tc = sub[f"fill_no_tc_{lab}"].values
    fy_sc = sub[f"fill_yes_sc_{lab}"].values
    fn_sc = sub[f"fill_no_sc_{lab}"].values

    for eth in edge_thresholds:
        # Taker: buy YES if p - ask - fee(ask) >= eth; buy NO if (1-p) - (1-bid) - fee(1-bid) >= eth
        e_yes_t = p - ask - taker_fee(ask)
        e_no_t = (bid - p) - taker_fee(1.0 - bid)
        m_yt = e_yes_t >= eth
        m_nt = (e_no_t >= eth) & (~m_yt)
        m_t = m_yt | m_nt
        if m_t.any():
            pnl_t = np.where(m_yt[m_t], y[m_t] - ask[m_t] - taker_fee(ask[m_t]), (bid[m_t] - y[m_t]) - taker_fee(1.0 - bid[m_t]))
            t_ev = float(pnl_t.mean())
            t_ci = list(cluster_boot_ci(pnl_t, cl[m_t]))
        else:
            t_ev, t_ci = np.nan, [np.nan, np.nan]

        # Passive 0c-maker: quote YES bid if p - bid >= eth; quote NO bid (sell YES at ask) if ask - p >= eth
        e_yes_m = p - bid
        e_no_m = ask - p
        m_ym = e_yes_m >= eth
        m_nm = (e_no_m >= eth) & (~m_ym)
        m_m = m_ym | m_nm
        if m_m.any():
            naive_pnl = np.where(m_ym[m_m], y[m_m] - bid[m_m], ask[m_m] - y[m_m])
            nm_ev = float(naive_pnl.mean())
            nm_ci = list(cluster_boot_ci(naive_pnl, cl[m_m]))

            # Adverse-selection-discounted (touch-or-cross & strict cross)
            has_p = np.isfinite(fy_tc[m_m]) & np.isfinite(fn_tc[m_m])
            if has_p.any():
                is_y = m_ym[m_m][has_p]
                f_tc = np.where(is_y, fy_tc[m_m][has_p] == 1.0, fn_tc[m_m][has_p] == 1.0)
                f_sc = np.where(is_y, fy_sc[m_m][has_p] == 1.0, fn_sc[m_m][has_p] == 1.0)
                npnl_p = naive_pnl[has_p]
                cl_p = cl[m_m][has_p]

                tc_filled = float(npnl_p[f_tc].mean()) if f_tc.any() else np.nan
                tc_filled_ci = list(cluster_boot_ci(npnl_p[f_tc], cl_p[f_tc])) if f_tc.any() else [np.nan, np.nan]
                tc_uncond = np.where(f_tc, npnl_p, 0.0)
                sc_filled = float(npnl_p[f_sc].mean()) if f_sc.any() else np.nan
                sc_filled_ci = list(cluster_boot_ci(npnl_p[f_sc], cl_p[f_sc])) if f_sc.any() else [np.nan, np.nan]
                sc_uncond = np.where(f_sc, npnl_p, 0.0)
                as_info = {
                    "n_quoted": int(has_p.sum()),
                    "tc_fill_rate": float(f_tc.mean()),
                    "tc_filled_ev": tc_filled,
                    "tc_filled_ci": tc_filled_ci,
                    "tc_uncond_ev": float(tc_uncond.mean()),
                    "tc_uncond_ci": list(cluster_boot_ci(tc_uncond, cl_p)),
                    "sc_fill_rate": float(f_sc.mean()),
                    "sc_filled_ev": sc_filled,
                    "sc_filled_ci": sc_filled_ci,
                    "sc_uncond_ev": float(sc_uncond.mean()),
                    "sc_uncond_ci": list(cluster_boot_ci(sc_uncond, cl_p)),
                }
            else:
                as_info = {}
        else:
            nm_ev, nm_ci, as_info = np.nan, [np.nan, np.nan], {}

        out[f"edge_{int(eth*100)}c"] = {
            "n_taker": int(m_t.sum()),
            "taker_ev": t_ev,
            "taker_ci": t_ci,
            "n_maker": int(m_m.sum()),
            "maker_naive_ev": nm_ev,
            "maker_naive_ci": nm_ci,
            "maker_as": as_info,
        }
    return out


def analyze_nflverse_models(panel, g):
    s, opp_tot = load_nflverse_stats(g)
    panel, match_rate = build_causal_player_features(panel, s, opp_tot)

    # 1) Pure nflverse walk-forward model (trained ONLY on nflverse outcomes with t < test week)
    panel["p_stats"] = np.nan
    for ser in SERIES:
        tr = build_nflverse_train_table(s, opp_tot, ser)
        for wk in sorted(panel["week"].unique()):
            tr_w = tr[tr["t"] < wk]
            te_mask = (panel["series"] == ser) & (panel["week"] == wk)
            if not te_mask.any() or len(tr_w) < 50:
                continue
            model = fit_l2_logreg(stats_design(tr_w, False), tr_w["y"].values, l2=10.0)
            panel.loc[te_mask, "p_stats"] = pred_l2_logreg(model, stats_design(panel.loc[te_mask], False))

    # 2) Walk-forward blended model: Kalshi logit(mid) + nflverse features, trained ONLY on Kalshi binary markets with week < wk
    # Evaluated on weeks >= 11 (so >=2 prior Kalshi weeks in training set)
    for lab in ("2h", "30m"):
        panel[f"p_blend_{lab}"] = np.nan
        for ser in SERIES:
            ser_v = panel[(panel["series"] == ser) & panel[f"valid_{lab}"] & panel["is_binary"]]
            for wk in sorted(ser_v["week"].unique()):
                if wk < 11:
                    continue
                tr_k = ser_v[ser_v["week"] < wk]
                te_mask = (panel["series"] == ser) & (panel["week"] == wk) & panel[f"valid_{lab}"]
                if len(tr_k) < 100 or not te_mask.any():
                    continue
                model = fit_l2_logreg(stats_design(tr_k, True, f"mid_{lab}"), tr_k["y_payoff"].values, l2=25.0)
                panel.loc[te_mask, f"p_blend_{lab}"] = pred_l2_logreg(model, stats_design(panel.loc[te_mask], True, f"mid_{lab}"))

    res = {"player_match_rate": float(match_rate)}
    for lab in ("2h", "30m"):
        # Pure stats evaluation on binary settled markets (Weeks 9-16)
        v_bin = panel[panel[f"valid_{lab}"] & panel["is_binary"] & panel["p_stats"].notna()].copy()
        ll_k = log_loss_rows(v_bin["y_payoff"], v_bin[f"mid_{lab}"])
        ll_s = log_loss_rows(v_bin["y_payoff"], v_bin["p_stats"])
        dll_s = ll_s - ll_k

        # Blended evaluation on binary settled markets (Weeks 11-16)
        v_bl = panel[panel[f"valid_{lab}"] & panel["is_binary"] & panel[f"p_blend_{lab}"].notna()].copy()
        ll_kb = log_loss_rows(v_bl["y_payoff"], v_bl[f"mid_{lab}"])
        ll_b = log_loss_rows(v_bl["y_payoff"], v_bl[f"p_blend_{lab}"])
        dll_b = ll_b - ll_kb

        per_ser_stats = {}
        per_ser_blend = {}
        for ser in SERIES:
            ms = v_bin["series"] == ser
            if ms.any():
                per_ser_stats[ser] = {
                    "n": int(ms.sum()),
                    "ll_kalshi": float(ll_k[ms].mean()),
                    "ll_stats": float(ll_s[ms].mean()),
                    "delta_ll": float(dll_s[ms].mean()),
                    "delta_ll_ci": list(cluster_boot_ci(dll_s[ms], v_bin.loc[ms, "game_id"])),
                }
            mb = v_bl["series"] == ser
            if mb.any():
                per_ser_blend[ser] = {
                    "n": int(mb.sum()),
                    "ll_kalshi": float(ll_kb[mb].mean()),
                    "ll_blend": float(ll_b[mb].mean()),
                    "delta_ll": float(dll_b[mb].mean()),
                    "delta_ll_ci": list(cluster_boot_ci(dll_b[mb], v_bl.loc[mb, "game_id"])),
                }

        # Trading eval on ALL valid markets (including scalar payoff) so PnL is realistic!
        v_all_s = panel[panel[f"valid_{lab}"] & panel["p_stats"].notna()].copy()
        v_all_b = panel[panel[f"valid_{lab}"] & panel[f"p_blend_{lab}"].notna()].copy()

        res[lab] = {
            "pure_stats": {
                "n_binary": int(len(v_bin)),
                "ll_kalshi": float(ll_k.mean()),
                "ll_stats": float(ll_s.mean()),
                "delta_ll": float(dll_s.mean()),
                "delta_ll_ci": list(cluster_boot_ci(dll_s, v_bin["game_id"])),
                "by_series": per_ser_stats,
                "trading": eval_model_trading(v_all_s, "p_stats", lab),
            },
            "blend_wk11_16": {
                "n_binary": int(len(v_bl)),
                "ll_kalshi": float(ll_kb.mean()),
                "ll_blend": float(ll_b.mean()),
                "delta_ll": float(dll_b.mean()),
                "delta_ll_ci": list(cluster_boot_ci(dll_b, v_bl["game_id"])),
                "by_series": per_ser_blend,
                "trading": eval_model_trading(v_all_b, f"p_blend_{lab}", lab),
            },
        }
    return res, panel


def main():
    g = load_games()
    g26 = g[g["season"] == 2026].copy()
    all_df, inv = load_settled_universe(g26)
    panel = build_candle_panel(all_df)

    # REST call log summary
    rest_calls, rest_429s = 0, 0
    if (D / "request_log.jsonl").exists():
        for line in (D / "request_log.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            rest_calls += 1
            if json.loads(line).get("status") == 429:
                rest_429s += 1

    cal_taker = analyze_calibration_and_taker(panel)
    maker = analyze_passive_maker(panel)
    nflv, panel = analyze_nflverse_models(panel, g)

    results = {
        "meta": {
            "rest_calls": rest_calls,
            "rest_429s": rest_429s,
            "universe_live_markets": int(len(all_df)),
            "universe_live_games": int(all_df["game_id"].nunique()),
            "universe_weeks": sorted(int(x) for x in all_df["week"].unique()),
            "universe_date_range": [str(all_df["gameday"].min()), str(all_df["gameday"].max())],
            "panel_markets": int(len(panel)),
            "panel_games": int(panel["game_id"].nunique()),
            "panel_weeks": sorted(int(x) for x in panel["week"].unique()),
            "panel_date_range": [str(panel["gameday"].min()), str(panel["gameday"].max())],
            "panel_by_series": panel["series"].value_counts().to_dict(),
            "panel_results": panel["result"].value_counts().to_dict(),
        },
        "inventory": inv,
        "calibration_and_taker": cal_taker,
        "passive_maker": maker,
        "nflverse_models": nflv,
    }
    (D / "results.json").write_text(json.dumps(results, indent=2))
    print("Wrote", D / "results.json")

    # Compact console summary
    m = results["meta"]
    print(f"Universe: {m['universe_live_markets']} markets, {m['universe_live_games']} games, weeks {m['universe_weeks']}, dates {m['universe_date_range']}")
    print(f"Panel:    {m['panel_markets']} markets, {m['panel_games']} games, series={m['panel_by_series']}, results={m['panel_results']}")
    print(f"REST:     {rest_calls} calls, {rest_429s} 429s")

    for lab in ("2h", "30m"):
        print(f"\n=== T-{lab} CALIBRATION & TAKER (N={cal_taker[lab]['n_valid']}) ===")
        for b in cal_taker[lab]["by_bucket"]:
            print(f"  {b['bucket']:7s} n={b['n']:4d} mid={b['mean_mid']:.3f} y={b['mean_y']:.3f} spr={b['mean_spread']:.3f} "
                  f"bias={b['bias']:+.4f} [{b['bias_ci'][0]:+.4f},{b['bias_ci'][1]:+.4f}] "
                  f"takY={b['taker_yes_ev']:+.4f} takN={b['taker_no_ev']:+.4f}")

        pm = maker[lab]["pooled"]
        tc = pm["touch_or_cross"]
        sc = pm["strict_cross"]
        print(f"\n=== T-{lab} PASSIVE 0c-MAKER POOLED (N={pm['n']}, spr={pm['mean_spread']:.4f}) ===")
        print(f"  Naive 2-sided:  {pm['naive_2sided_ev']:+.4f} [{pm['naive_2sided_ci'][0]:+.4f},{pm['naive_2sided_ci'][1]:+.4f}] "
              f"(YES={pm['naive_yes_ev']:+.4f}, NO={pm['naive_no_ev']:+.4f})")
        print(f"  Touch/Cross:    fillY={tc['yes_fill_rate']:.1%} fillN={tc['no_fill_rate']:.1%} | "
              f"filledY={tc['yes_filled_pnl']:+.4f} (mk={tc['yes_filled_markout']:+.4f}, unfill={tc['yes_unfilled_pnl']:+.4f}) | "
              f"filledN={tc['no_filled_pnl']:+.4f} (mk={tc['no_filled_markout']:+.4f}, unfill={tc['no_unfilled_pnl']:+.4f}) | "
              f"uncond2={tc['uncond_2sided_ev']:+.4f} [{tc['uncond_2sided_ci'][0]:+.4f},{tc['uncond_2sided_ci'][1]:+.4f}]")
        print(f"  Strict Cross:   fillY={sc['yes_fill_rate']:.1%} fillN={sc['no_fill_rate']:.1%} | "
              f"filledY={sc['yes_filled_pnl']:+.4f} (mk={sc['yes_filled_markout']:+.4f}) | "
              f"filledN={sc['no_filled_pnl']:+.4f} (mk={sc['no_filled_markout']:+.4f}) | "
              f"uncond2={sc['uncond_2sided_ev']:+.4f} [{sc['uncond_2sided_ci'][0]:+.4f},{sc['uncond_2sided_ci'][1]:+.4f}]")

        for k, d in maker[lab]["pickoff_scalar_vs_binary"].items():
            if "touch_or_cross" in d:
                t = d["touch_or_cross"]
                print(f"  [{k:13s}] n={d['n']:4d} naive2={d['naive_2sided_ev']:+.4f} "
                      f"tc_fillY={t['yes_fill_rate']:.1%} tc_fillN={t['no_fill_rate']:.1%} "
                      f"tc_filledY={t['yes_filled_pnl']:+.4f} tc_filledN={t['no_filled_pnl']:+.4f} "
                      f"tc_uncond2={t['uncond_2sided_ev']:+.4f}")
        for k, d in maker[lab]["pickoff_news_jump_8c"].items():
            if "touch_or_cross" in d:
                t = d["touch_or_cross"]
                print(f"  [{k:13s}] n={d['n']:4d} naive2={d['naive_2sided_ev']:+.4f} "
                      f"tc_fillY={t['yes_fill_rate']:.1%} tc_fillN={t['no_fill_rate']:.1%} "
                      f"tc_filledY={t['yes_filled_pnl']:+.4f} tc_filledN={t['no_filled_pnl']:+.4f} "
                      f"tc_uncond2={t['uncond_2sided_ev']:+.4f}")

        ps = nflv[lab]["pure_stats"]
        bl = nflv[lab]["blend_wk11_16"]
        print(f"\n=== T-{lab} NFLVERSE MODELS (match={nflv['player_match_rate']:.1%}) ===")
        print(f"  Pure stats (Wk9-16, n={ps['n_binary']}): LL_k={ps['ll_kalshi']:.4f} LL_s={ps['ll_stats']:.4f} "
              f"dLL={ps['delta_ll']:+.4f} [{ps['delta_ll_ci'][0]:+.4f},{ps['delta_ll_ci'][1]:+.4f}]")
        print(f"  Blend (Wk11-16, n={bl['n_binary']}):    LL_k={bl['ll_kalshi']:.4f} LL_b={bl['ll_blend']:.4f} "
              f"dLL={bl['delta_ll']:+.4f} [{bl['delta_ll_ci'][0]:+.4f},{bl['delta_ll_ci'][1]:+.4f}]")
        for mname, mobj in [("pure_stats", ps), ("blend", bl)]:
            for ek in ("edge_3c", "edge_5c", "edge_8c"):
                tr = mobj["trading"][ek]
                ma = tr["maker_as"]
                tc_u = ma.get("tc_uncond_ev", np.nan)
                tc_f = ma.get("tc_filled_ev", np.nan)
                print(f"    {mname:10s} {ek}: tak_n={tr['n_taker']:4d} tak_ev={tr['taker_ev']:+.4f} | "
                      f"mak_n={tr['n_maker']:4d} naive={tr['maker_naive_ev']:+.4f} tc_fill={tc_f:+.4f} tc_uncond={tc_u:+.4f}")


if __name__ == "__main__":
    main()

