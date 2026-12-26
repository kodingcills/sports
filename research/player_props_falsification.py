#!/usr/bin/env python3
"""0c-maker player props: market-structure audit + strictly causal fair-value falsification.

Part A: live/settled microstructure of KXNFLTD (anytime TD) and KXNBAPTS from cached public
        Kalshi REST responses in data/player_props/ (series metadata, open markets, orderbooks).
Part B: settled 2026 KXNFLTD 1+ (anytime TD) contracts, Nov 5 - Dec 25, hourly candles strictly
        before nflverse kickoff (T-2h, T-30m); walk-forward models from free nflverse player
        weekly stats (2025 + 2026 weeks < w) and pregame Vegas lines (games.csv).

Offline only: reads cached files, makes no network calls. $0 capital.
Usage: .venv/bin/python research/player_props_falsification.py
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "player_props"
RNG = np.random.default_rng(20261225)
NBOOT = 2000
TEAM_FIX = {"LA": "LAR", "JAX": "JAC"}  # nflverse -> Kalshi codes


def L(name):
    b = (D / name).read_bytes()
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    return json.loads(b)


def norm(x):
    x = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower()
    x = re.sub(r"[^a-z ]", "", x)
    x = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", x)
    return " ".join(x.split())


def fee(p):
    return 0.07 * p * (1 - p)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_logit(X, y, l2=1.0, offset=None):
    """Ridge logistic regression (unpenalised intercept) by Newton-Raphson."""
    X = np.column_stack([np.ones(len(X)), X])
    n, k = X.shape
    w = np.zeros(k)
    off = np.zeros(n) if offset is None else offset
    pen = np.full(k, l2)
    pen[0] = 0.0
    for _ in range(100):
        p = sigmoid(X @ w + off)
        g = X.T @ (p - y) + pen * w
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-9:
            break
    return w


def pred_logit(w, X, offset=None):
    X = np.column_stack([np.ones(len(X)), X])
    z = X @ w + (0 if offset is None else offset)
    return sigmoid(z)


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# ----------------------------------------------------------------------------- Part A
def book_stats(markets):
    df = pd.DataFrame(markets)
    for c in ["yes_bid_dollars", "yes_ask_dollars", "yes_bid_size_fp", "yes_ask_size_fp", "volume_fp", "open_interest_fp"]:
        df[c] = df[c].astype(float)
    df["thr"] = df.ticker.str.rsplit("-", n=1).str[-1]
    df["spread"] = df.yes_ask_dollars - df.yes_bid_dollars
    df["mid"] = (df.yes_ask_dollars + df.yes_bid_dollars) / 2
    df["two"] = (df.yes_bid_dollars > 0) & (df.yes_ask_dollars < 1)
    df["contested"] = df.two & (df.mid >= 0.10) & (df.mid <= 0.90)
    return df


def depth_within(ob, cents=0.02):
    """Dollar depth within `cents` of touch on each side. yes_dollars = YES bids; no_dollars = NO bids."""
    ob = ob["orderbook_fp"]
    yes = [(float(p), float(s)) for p, s in (ob.get("yes_dollars") or [])]
    no = [(float(p), float(s)) for p, s in (ob.get("no_dollars") or [])]
    out = {}
    if yes:
        bb = max(p for p, _ in yes)
        out["best_yes_bid"] = bb
        out["bid_contracts_within_2c"] = sum(s for p, s in yes if p >= bb - cents - 1e-9)
        out["bid_dollars_within_2c"] = sum(s * p for p, s in yes if p >= bb - cents - 1e-9)
    if no:
        bn = max(p for p, _ in no)
        out["best_yes_ask"] = round(1 - bn, 4)
        # YES asks within 2c of best ask == NO bids within 2c of best NO bid
        out["ask_contracts_within_2c"] = sum(s for p, s in no if p >= bn - cents - 1e-9)
        out["ask_dollars_within_2c_no_side"] = sum(s * p for p, s in no if p >= bn - cents - 1e-9)
    return out


def part_a():
    res = {}
    for s in ["KXNFLTD", "KXNBAPTS"]:
        ser = json.load(open(D / f"series_{s}.json"))["series"]
        res[s] = {"fee_type": ser.get("fee_type"), "fee_multiplier": ser.get("fee_multiplier"),
                  "settlement_sources": [x["name"] for x in ser.get("settlement_sources", [])]}
        op = book_stats(L(f"open_{s}.json.gz")["markets"])
        res[s]["rules_primary_sample"] = op.rules_primary.iloc[0]
        res[s]["rules_secondary_sample"] = op.rules_secondary.iloc[0].split("\n\n")[0]
        live = {"open_markets": len(op), "open_events": int(op.event_ticker.nunique()),
                "median_volume_per_contract": float(op.volume_fp.median()),
                "zero_volume_share": float((op.volume_fp == 0).mean()),
                "total_volume": float(op.volume_fp.sum())}
        by = {}
        groups = op.groupby("thr") if s == "KXNFLTD" else [(k, g) for k, g in op.groupby("thr")]
        for thr, g in groups:
            two, con = g[g.two], g[g.contested]
            by[str(thr)] = {
                "n": len(g), "two_sided": len(two),
                "median_spread_two_sided": float(two.spread.median()) if len(two) else None,
                "contested": len(con),
                "median_spread_contested": float(con.spread.median()) if len(con) else None,
                "share_contested_spread_ge_5c": float((con.spread >= 0.05).mean()) if len(con) else None,
                "median_yes_bid_size_contested": float(con.yes_bid_size_fp.median()) if len(con) else None,
                "median_yes_ask_size_contested": float(con.yes_ask_size_fp.median()) if len(con) else None,
                "median_bid_dollars_touch_contested": float((con.yes_bid_size_fp * con.yes_bid_dollars).median()) if len(con) else None,
                "median_volume": float(g.volume_fp.median()),
            }
        live["by_threshold"] = by
        live["contested_per_event"] = {k: float(v) for k, v in op.groupby("event_ticker").contested.sum().describe()[["min", "50%", "max"]].items()}
        res[s]["live"] = live
    # settled listings (recent pages)
    st = []
    for i in range(5):
        st += L(f"settled_KXNFLTD_p{i}.json.gz")["markets"]
    st = pd.DataFrame(st).drop_duplicates("ticker")
    st["thr"] = st.ticker.str.rsplit("-", n=1).str[-1]
    st["volume_fp"] = st.volume_fp.astype(float)
    a1 = st[st.thr == "1"]
    res["KXNFLTD"]["settled_listing"] = {
        "markets_all_thresholds": len(st), "events": int(st.event_ticker.nunique()),
        "anytime_1plus_contracts": len(a1), "anytime_events": int(a1.event_ticker.nunique()),
        "anytime_result_counts": a1.result.value_counts().to_dict(),
        "anytime_median_volume": float(a1.volume_fp.median()),
        "anytime_p25_volume": float(a1.volume_fp.quantile(0.25)),
        "anytime_total_volume": float(a1.volume_fp.sum()),
        "close_range": [st.close_time.min(), st.close_time.max()],
    }
    nb = []
    for i in range(2):
        nb += L(f"settled_KXNBAPTS_p{i}.json.gz")["markets"]
    nb = pd.DataFrame(nb).drop_duplicates("ticker")
    nb["volume_fp"] = nb.volume_fp.astype(float)
    res["KXNBAPTS"]["settled_listing"] = {
        "markets": len(nb), "events": int(nb.event_ticker.nunique()),
        "result_counts": nb.result.value_counts().to_dict(),
        "median_volume": float(nb.volume_fp.median()),
        "close_range": [nb.close_time.min(), nb.close_time.max()],
    }
    res["orderbook_samples"] = {
        "KXNFLTD-26DEC27ARINO-NOTETIENNE3-1": depth_within(json.load(open(D / "ob_nfl.json"))),
        "KXNBAPTS-26DEC25OKCMIN-MINDDIVINCENZO0-15": depth_within(json.load(open(D / "ob_nba.json"))),
    }
    return res


# ----------------------------------------------------------------------------- Part B data
def load_stats():
    s25 = pd.read_parquet(D / "stats_player_week_2025.parquet")
    s26 = pd.read_parquet(D / "stats_player_week_2026.parquet")
    s = pd.concat([s25.assign(season=2025), s26.assign(season=2026)], ignore_index=True)
    for c in ["rushing_tds", "receiving_tds", "special_teams_tds", "carries", "targets", "receptions", "rushing_yards", "receiving_yards"]:
        s[c] = s[c].fillna(0)
    s["td"] = ((s.rushing_tds + s.receiving_tds + s.special_teams_tds) >= 1).astype(int)
    s["nn"] = s.player_display_name.map(norm)
    s["tcode"] = s.team.replace(TEAM_FIX)
    s["ocode"] = s.opponent_team.replace(TEAM_FIX)
    # continuous time index: 2025 season weeks offset by -20 so all 2025 < 2026 week 1
    s["t"] = np.where(s.season == 2025, s.week - 25, s.week)
    return s


def load_games():
    g = pd.read_csv(D / "games.csv")
    g = g[g.season.isin([2025, 2026])].copy()
    g["imp_home"] = g.total_line / 2 + g.spread_line / 2
    g["imp_away"] = g.total_line / 2 - g.spread_line / 2
    return g


def team_game_table(s, g):
    """One row per team-game with implied points and TDs scored/allowed (offense)."""
    rows = []
    for r in g.itertuples():
        rows.append({"game_id": r.game_id, "season": r.season, "week": r.week, "team": r.home_team, "opp": r.away_team,
                     "imp": r.imp_home, "played": pd.notna(r.home_score)})
        rows.append({"game_id": r.game_id, "season": r.season, "week": r.week, "team": r.away_team, "opp": r.home_team,
                     "imp": r.imp_away, "played": pd.notna(r.home_score)})
    tg = pd.DataFrame(rows)
    tds = s.groupby(["game_id", "team"]).td.sum().rename("players_scoring").reset_index()
    tg = tg.merge(tds, on=["game_id", "team"], how="left")
    tg["t"] = np.where(tg.season == 2025, tg.week - 25, tg.week)
    return tg


def build_panel():
    ms = []
    for i in range(5):
        ms += L(f"settled_KXNFLTD_p{i}.json.gz")["markets"]
    df = pd.DataFrame(ms).drop_duplicates("ticker")
    df["thr"] = df.ticker.str.rsplit("-", n=1).str[-1]
    a = df[df.thr == "1"].copy()
    plan = {p["event"]: p for p in json.load(open(D / "plan.json"))}
    a["game_id"] = a.event_ticker.map(lambda e: plan[e]["game_id"])
    a["week"] = a.event_ticker.map(lambda e: plan[e]["week"])
    a["scored"] = a.event_ticker.map(lambda e: plan[e]["scored"])
    a["kick"] = a.event_ticker.map(lambda e: dt.datetime.fromisoformat(plan[e]["kickoff_utc"]).timestamp())
    a["name"] = a.yes_sub_title.str.replace(r": 1\+$", "", regex=True)
    a["dst"] = a.name.str.contains("D/ST")
    a["nn"] = a.name.map(norm)
    a["seg"] = a.ticker.str.split("-").str[2]

    def pteam(r):
        p = plan[r.event_ticker]
        c = [t for t in (p["away"], p["home"]) if r.seg.startswith(TEAM_FIX.get(t, t))]
        return c[0] if len(c) == 1 else None
    a["pteam"] = a.apply(pteam, axis=1)
    a["opp"] = a.apply(lambda r: plan[r.event_ticker]["home"] if r.pteam == plan[r.event_ticker]["away"] else plan[r.event_ticker]["away"], axis=1)
    a["volume"] = a.volume_fp.astype(float)
    c = L("candles_KXNFLTD_1plus.json.gz")

    def quote(tk, t):
        best = None
        for x in c.get(tk) or []:
            if x["end_period_ts"] <= t:
                best = x
        if best is None:
            return (np.nan, np.nan, np.nan)
        b, k = best["yes_bid"].get("close_dollars"), best["yes_ask"].get("close_dollars")
        return (float(b) if b is not None else np.nan, float(k) if k is not None else np.nan, (t - best["end_period_ts"]) / 3600)

    for h, lab in [(2, "2h"), (0.5, "30m")]:
        q = [quote(t, k - h * 3600) for t, k in zip(a.ticker, a.kick)]
        a["bid_" + lab] = [x[0] for x in q]
        a["ask_" + lab] = [x[1] for x in q]
        a["age_" + lab] = [x[2] for x in q]
        a["mid_" + lab] = (a["bid_" + lab] + a["ask_" + lab]) / 2
    return a


def add_features(a, s, tg):
    """Strictly causal features: only stat rows with t < current 2026 week."""
    out = []
    pos_mode = s.groupby("nn").position.agg(lambda x: x.mode().iloc[0]).to_dict()
    for r in a.itertuples():
        w = r.week
        hist = s[(s.nn == r.nn) & (s.t < w)]
        # disambiguate duplicate names by team code when possible
        if hist.player_id.nunique() > 1:
            h2 = hist[hist.tcode == r.pteam]
            if len(h2):
                hist = h2
        h26 = hist[hist.season == 2026]
        h25 = hist[hist.season == 2025]
        f = {"ticker": r.ticker}
        f["g26"] = len(h26)
        f["td26"] = h26.td.sum()
        f["g25"] = len(h25)
        f["td25"] = h25.td.sum()
        last = hist.sort_values("t").tail(4)
        f["td_last4"] = last.td.mean() if len(last) else np.nan
        f["carries_pg"] = hist.carries.tail(6).mean() if len(hist) else np.nan
        f["targets_pg"] = hist.targets.tail(6).mean() if len(hist) else np.nan
        f["touches_pg"] = (hist.carries + hist.targets).tail(6).mean() if len(hist) else np.nan
        f["pos"] = pos_mode.get(r.nn, "UNK")
        # team implied points (pregame Vegas) and opponent TDs allowed
        trow = tg[(tg.game_id == r.game_id) & (tg.team == r.pteam)]
        f["imp"] = float(trow.imp.iloc[0]) if len(trow) else np.nan
        opp_hist = tg[(tg.opp == r.opp) & (tg.t < w) & tg.played]
        f["opp_td_allowed"] = opp_hist.players_scoring.tail(8).mean() if len(opp_hist) else np.nan
        team_hist = tg[(tg.team == r.pteam) & (tg.t < w) & tg.played]
        f["team_td_scored"] = team_hist.players_scoring.tail(8).mean() if len(team_hist) else np.nan
        out.append(f)
    return a.merge(pd.DataFrame(out), on="ticker", how="left")


def nflverse_training_rows(s, tg):
    """Player-game rows from nflverse with causal features, for pre-training the stats model."""
    s = s[s.position.isin(["QB", "RB", "WR", "TE", "FB"])].copy()
    rows = []
    for r in s.itertuples():
        hist = s[(s.player_id == r.player_id) & (s.t < r.t)]
        h26 = hist[hist.season == 2026] if r.season == 2026 else hist.iloc[0:0]
        h25 = hist[hist.season == 2025]
        last = hist.sort_values("t").tail(4)
        trow = tg[(tg.game_id == r.game_id) & (tg.team == r.team)]
        opp_hist = tg[(tg.opp == r.opponent_team) & (tg.t < r.t) & tg.played]
        team_hist = tg[(tg.team == r.team) & (tg.t < r.t) & tg.played]
        rows.append({
            "season": r.season, "week": r.week, "t": r.t, "y": r.td,
            "g26": len(h26), "td26": h26.td.sum(), "g25": len(h25), "td25": h25.td.sum(),
            "td_last4": last.td.mean() if len(last) else np.nan,
            "carries_pg": hist.carries.tail(6).mean() if len(hist) else np.nan,
            "targets_pg": hist.targets.tail(6).mean() if len(hist) else np.nan,
            "touches_pg": (hist.carries + hist.targets).tail(6).mean() if len(hist) else np.nan,
            "pos": r.position,
            "imp": float(trow.imp.iloc[0]) if len(trow) else np.nan,
            "opp_td_allowed": opp_hist.players_scoring.tail(8).mean() if len(opp_hist) else np.nan,
            "team_td_scored": team_hist.players_scoring.tail(8).mean() if len(team_hist) else np.nan,
        })
    return pd.DataFrame(rows)


POS = ["RB", "WR", "TE", "QB"]


def design(df, kind):
    """kind: 'team' (zero player stats), 'stats' (player stats + team), 'stats_only'."""
    cols = []
    imp = df.imp.fillna(df.imp.mean() if df.imp.notna().any() else 22.0).values
    if kind in ("team", "stats"):
        cols += [imp, df.opp_td_allowed.fillna(df.opp_td_allowed.mean()).values,
                 df.team_td_scored.fillna(df.team_td_scored.mean()).values]
    if kind in ("stats", "stats_only"):
        g26 = df.g26.values.astype(float)
        r26 = (df.td26.values + 1.0) / (g26 + 4.0)  # shrunk current-season TD rate
        g25 = df.g25.values.astype(float)
        r25 = (df.td25.values + 1.0) / (g25 + 4.0)
        cols += [logit(r26), logit(r25), np.log1p(g26), np.log1p(g25),
                 df.td_last4.fillna(0.2).values, np.log1p(df.carries_pg.fillna(0).values),
                 np.log1p(df.targets_pg.fillna(0).values), (df.g26.values == 0).astype(float)]
        for p in POS:
            cols.append((df.pos == p).astype(float).values)
    return np.column_stack(cols)


# ----------------------------------------------------------------------------- scoring
def cluster_boot(values_by_row, clusters, stat=np.mean):
    cl = pd.Series(clusters).values
    uniq = np.unique(cl)
    idx = {c: np.where(cl == c)[0] for c in uniq}
    v = np.asarray(values_by_row, float)
    boots = []
    for _ in range(NBOOT):
        pick = RNG.choice(uniq, len(uniq), replace=True)
        ii = np.concatenate([idx[c] for c in pick])
        boots.append(stat(v[ii]))
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def trade_pnl(y, bid, ask, p, thresh, mode):
    """Returns per-contract PnL list for trades triggered by model prob p.
    mode 'taker': buy YES at ask, buy NO at 1-bid, pay 0.07*q*(1-q).
    mode 'maker': optimistic 0-fee fill at own quote: buy YES at bid, sell YES at ask."""
    pnl, side = [], []
    for yy, b, k, pp in zip(y, bid, ask, p):
        if mode == "taker":
            ey = pp - k - fee(k)
            en = (1 - pp) - (1 - b) - fee(1 - b)
            if ey >= thresh and ey >= en:
                pnl.append(yy - k - fee(k)); side.append("YES")
            elif en >= thresh:
                pnl.append((1 - yy) - (1 - b) - fee(1 - b)); side.append("NO")
        else:
            ey = pp - b
            en = k - pp
            if ey >= thresh and ey >= en:
                pnl.append(yy - b); side.append("YES")
            elif en >= thresh:
                pnl.append(k - yy); side.append("NO")
    return np.array(pnl), side


def main():
    results = {"part_a": part_a()}
    a = build_panel()
    s = load_stats()
    g = load_games()
    tg = team_game_table(s, g)
    a = a[~a.dst].copy()
    a = add_features(a, s, tg)
    train_nv = nflverse_training_rows(s, tg)
    a["y"] = np.where(a.result == "yes", 1.0, np.where(a.result == "no", 0.0, np.nan))

    B = {"universe": {"anytime_nonDST_contracts": len(a), "events": int(a.event_ticker.nunique()),
                      "scalar_fair_price_settlements": int((a.result == "scalar").sum()),
                      "weeks": sorted(int(w) for w in a.week.unique())}}
    for lab in ["2h", "30m"]:
        two = (a["bid_" + lab] > 0) & (a["ask_" + lab] < 1) & (a["age_" + lab] <= 3)
        con = two & (a["mid_" + lab] >= 0.10) & (a["mid_" + lab] <= 0.90)
        B[f"coverage_{lab}"] = {"two_sided_fresh": int(two.sum()), "contested": int(con.sum()),
                               "contested_binary": int((con & a.y.notna()).sum()),
                               "contested_scalar": int((con & a.y.isna()).sum()),
                               "median_spread_contested": float((a["ask_" + lab] - a["bid_" + lab])[con].median()),
                               "share_spread_ge_5c": float(((a["ask_" + lab] - a["bid_" + lab])[con] >= 0.05).mean())}
    # primary snapshot T-30m; T-2h as robustness
    for lab in ["30m", "2h"]:
        two = (a["bid_" + lab] > 0) & (a["ask_" + lab] < 1) & (a["age_" + lab] <= 3)
        con = two & (a["mid_" + lab] >= 0.10) & (a["mid_" + lab] <= 0.90) & a.scored
        panel = a[con].copy()
        panel["mid"] = panel["mid_" + lab]
        panel["bid"] = panel["bid_" + lab]
        panel["ask"] = panel["ask_" + lab]
        # walk-forward predictions for every contested contract with binary result, weeks >= 11
        preds = {k: np.full(len(panel), np.nan) for k in ["team", "stats_nv", "stats_listed", "recal", "blend", "blend_team"]}
        panel = panel.reset_index(drop=True)
        coefs = {}
        for w in sorted(panel.week.unique()):
            te = (panel.week == w).values
            # stats model pretrained on nflverse player-games strictly before week w (2025 + 2026)
            tr = train_nv[train_nv.t < w]
            wgt = fit_logit(design(tr, "stats"), tr.y.values, l2=2.0)
            preds["stats_nv"][te] = pred_logit(wgt, design(panel[te], "stats"))
            # listed-contract training (binary outcomes, prior weeks, all two-sided listed rows regardless of contested)
            prior = a[(a.week < w) & a.y.notna() & (a["bid_" + lab] > 0) & (a["ask_" + lab] < 1)].copy()
            prior["mid"] = prior["mid_" + lab]
            if w < 11 or len(prior) < 100:
                continue
            wt = fit_logit(design(prior, "team"), prior.y.values, l2=2.0)
            preds["team"][te] = pred_logit(wt, design(panel[te], "team"))
            wl = fit_logit(design(prior, "stats"), prior.y.values, l2=2.0)
            preds["stats_listed"][te] = pred_logit(wl, design(panel[te], "stats"))
            wr = fit_logit(logit(prior.mid.values)[:, None], prior.y.values, l2=0.0)
            preds["recal"][te] = pred_logit(wr, logit(panel.mid.values[te])[:, None])
            wb = fit_logit(design(prior, "stats"), prior.y.values, l2=2.0, offset=logit(prior.mid.values))
            preds["blend"][te] = pred_logit(wb, design(panel[te], "stats"), offset=logit(panel.mid.values[te]))
            wbt = fit_logit(design(prior, "team"), prior.y.values, l2=2.0, offset=logit(prior.mid.values))
            preds["blend_team"][te] = pred_logit(wbt, design(panel[te], "team"), offset=logit(panel.mid.values[te]))
            coefs[int(w)] = {"recal_intercept_slope": wr.tolist(), "blend_stats": wb.tolist(), "prior_listed_n": len(prior)}
        for k, v in preds.items():
            panel["p_" + k] = v
        ev = panel[panel.y.notna() & panel.p_team.notna()].copy()
        y = ev.y.values
        out = {"n": len(ev), "games": int(ev.game_id.nunique()), "weeks": sorted(int(x) for x in ev.week.unique()),
               "base_rate_yes": float(y.mean()), "mean_mid": float(ev.mid.mean()),
               "median_spread": float((ev.ask - ev.bid).median()),
               "models": {}, "coefs": coefs}
        base_ll = ll(y, ev.mid.values)
        out["market_mid_logloss"] = float(base_ll.mean())
        out["market_mid_brier"] = float(np.mean((ev.mid.values - y) ** 2))
        for k in preds:
            p = ev["p_" + k].values
            d = ll(y, p) - base_ll
            db = (p - y) ** 2 - (ev.mid.values - y) ** 2
            m = {"logloss": float(ll(y, p).mean()), "dll_vs_mid": float(d.mean()),
                 "dll_ci_game": cluster_boot(d, ev.game_id.values),
                 "dll_ci_week": cluster_boot(d, ev.week.values),
                 "brier": float(np.mean((p - y) ** 2)), "dbrier_vs_mid": float(db.mean()),
                 "dbrier_ci_game": cluster_boot(db, ev.game_id.values)}
            if k in ("blend", "blend_team"):
                dr = ll(y, p) - ll(y, ev.p_recal.values)
                m["dll_vs_recal"] = float(dr.mean())
                m["dll_vs_recal_ci_game"] = cluster_boot(dr, ev.game_id.values)
            if k == "stats_nv":
                dt_ = ll(y, p) - ll(y, ev.p_team.values)
                m["dll_vs_team_only"] = float(dt_.mean())
                m["dll_vs_team_only_ci_game"] = cluster_boot(dt_, ev.game_id.values)
            # trading
            m["trades"] = {}
            for mode in ["taker", "maker"]:
                for th in [0.0, 0.02, 0.05]:
                    pnl, side = trade_pnl(y, ev.bid.values, ev.ask.values, p, th, mode)
                    key = f"{mode}_edge>={int(th*100)}c"
                    if len(pnl) == 0:
                        m["trades"][key] = {"n": 0}
                        continue
                    # bootstrap by game: recompute trade selection membership per row
                    rowpnl = np.zeros(len(ev)); mask = np.zeros(len(ev), bool)
                    j = 0
                    for i, (yy, b, kk, pp) in enumerate(zip(y, ev.bid.values, ev.ask.values, p)):
                        if mode == "taker":
                            ey = pp - kk - fee(kk); en = (1 - pp) - (1 - b) - fee(1 - b)
                        else:
                            ey = pp - b; en = kk - pp
                        if ey >= th and ey >= en:
                            rowpnl[i] = yy - (kk if mode == "taker" else b) - (fee(kk) if mode == "taker" else 0); mask[i] = True
                        elif en >= th:
                            rowpnl[i] = (1 - yy) - ((1 - b) if mode == "taker" else (1 - kk)) - (fee(1 - b) if mode == "taker" else 0); mask[i] = True
                    games = ev.game_id.values
                    uniq = np.unique(games)
                    boots = []
                    for _ in range(NBOOT):
                        pick = RNG.choice(uniq, len(uniq), replace=True)
                        ii = np.concatenate([np.where(games == c)[0] for c in pick])
                        mm = mask[ii]
                        boots.append(rowpnl[ii][mm].mean() if mm.any() else np.nan)
                    boots = np.array(boots)
                    m["trades"][key] = {"n": int(len(pnl)), "mean_pnl_c": float(100 * pnl.mean()),
                                        "ci_c": [float(100 * np.nanpercentile(boots, 2.5)), float(100 * np.nanpercentile(boots, 97.5))],
                                        "total_pnl_$_per_contract_sum": float(pnl.sum()),
                                        "yes_trades": side.count("YES"), "no_trades": side.count("NO"),
                                        "hit_rate": float(np.mean(pnl > 0))}
            out["models"][k] = m
        # naive baselines
        blind_yes = y - ev.ask.values - fee(ev.ask.values)
        blind_no = (1 - y) - (1 - ev.bid.values) - fee(1 - ev.bid.values)
        out["blind_taker_yes_c"] = float(100 * blind_yes.mean())
        out["blind_taker_no_c"] = float(100 * blind_no.mean())
        mk_yes = y - ev.bid.values
        mk_no = ev.ask.values - y
        out["blind_maker_yes_at_bid_c"] = float(100 * mk_yes.mean())
        out["blind_maker_sell_yes_at_ask_c"] = float(100 * mk_no.mean())
        # calibration of market mid
        bins = pd.cut(ev.mid, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        out["mid_calibration"] = {str(k): {"n": int(len(v)), "mean_mid": float(v.mid.mean()), "yes_rate": float(v.y.mean())}
                                  for k, v in ev.groupby(bins, observed=True)}
        out["by_week_dll_blend_vs_mid"] = {int(w): float((ll(v.y.values, v.p_blend.values) - ll(v.y.values, v.mid.values)).mean())
                                           for w, v in ev.groupby("week")}
        B[f"eval_{lab}"] = out
        ev.to_csv(D / f"eval_panel_{lab}.csv", index=False)
    results["part_b"] = B
    (D / "results.json").write_text(json.dumps(results, indent=1, default=str))
    print(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
