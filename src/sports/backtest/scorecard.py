"""Two-bar, domain-agnostic scorecard.

Unit of evaluation: an *event snapshot* (one event, one decision time) with
its K bracket probabilities p_1..p_K (sum 1) and one-hot outcome y.

Bar 1 (calibration / proper scores; lower is better)
    multi-bracket Brier  sum_i (p_i - y_i)^2                    per event snapshot
    log-loss             -ln max(p_win, eps)                     per event snapshot
    CRPS (RPS)           sum_k (F_k - O_k)^2 over the K-1 interior bracket edges
                         (F, O cumulative over brackets in ascending order)
    debiased ECE         equal-mass binning of the per-market (p_i, y_i) pairs;
                         ECE^2_debiased = sum_b w_b [(ybar_b - pbar_b)^2
                         - ybar_b (1 - ybar_b) / (n_b - 1)]  (Kumar et al. 2019),
                         reported as sign(x) sqrt(|x|)
    CIs: date-clustered bootstrap (climate dates resampled with replacement)
    of the mean (EMOS - Market) difference, percentile 95%.

Bar 2 (spread-crossing P&L, taker only, held to settlement)
    For every market snapshot: buy YES at yes_ask if p - yes_ask >= thr,
    else buy NO at 1 - yes_bid if yes_bid - p >= thr. One contract per
    signal. Fee = ``fees.taker_fee`` (whole cent by default; centicent as a
    sensitivity). All money in Decimal.
"""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd

from sports.contracts import fees

DEFAULT_EPS = 1e-4
DEFAULT_ECE_BINS = 15


# --------------------------------------------------------------------------
# Bar 1 metrics
# --------------------------------------------------------------------------
def event_scores(p: np.ndarray, y: np.ndarray, eps: float = DEFAULT_EPS) -> dict[str, float]:
    """Scores for one event snapshot; ``p``, ``y`` ordered by ascending bracket."""
    p = np.asarray(p, dtype="float64")
    y = np.asarray(y, dtype="float64")
    if y.sum() != 1:
        raise ValueError("exactly one bracket must resolve YES")
    brier = float(np.sum((p - y) ** 2))
    pw = float(np.sum(p * y))
    ll = float(-np.log(max(pw, eps)))
    F, O = np.cumsum(p)[:-1], np.cumsum(y)[:-1]
    rps = float(np.sum((F - O) ** 2))
    return {"brier": brier, "log_loss": ll, "crps": rps}


def debiased_ece(p: np.ndarray, y: np.ndarray, n_bins: int = DEFAULT_ECE_BINS) -> dict[str, float]:
    p = np.asarray(p, dtype="float64")
    y = np.asarray(y, dtype="float64")
    n = len(p)
    if n == 0:
        return {"ece_debiased": float("nan"), "ece_sq_debiased": float("nan"), "ece_l1": float("nan")}
    order = np.argsort(p, kind="mergesort")
    bins = np.array_split(order, min(n_bins, n))
    sq, l1 = 0.0, 0.0
    for b in bins:
        nb = len(b)
        if nb == 0:
            continue
        pb, yb = p[b].mean(), y[b].mean()
        w = nb / n
        l1 += w * abs(yb - pb)
        corr = yb * (1 - yb) / (nb - 1) if nb > 1 else 0.0
        sq += w * ((yb - pb) ** 2 - corr)
    return {"ece_debiased": float(np.sign(sq) * np.sqrt(abs(sq))), "ece_sq_debiased": float(sq), "ece_l1": float(l1)}


def score_events(frame: pd.DataFrame, pcol: str, eps: float = DEFAULT_EPS) -> pd.DataFrame:
    """Per-event-snapshot scores of probability column ``pcol``."""
    rows = []
    for (e, t), g in frame.groupby(["event_ticker", "as_of_ts"], sort=True):
        g = g.sort_values("bracket_order", kind="mergesort")
        s = event_scores(g[pcol].to_numpy(), g["y"].to_numpy(), eps)
        rows.append({"event_ticker": e, "as_of_ts": t, **s})
    return pd.DataFrame(rows)


def _bootstrap_idx(dates: np.ndarray, B: int, seed: int) -> list[np.ndarray]:
    uniq = np.unique(dates)
    by = {d: np.flatnonzero(dates == d) for d in uniq}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        out.append(np.concatenate([by[uniq[i]] for i in pick]))
    return out


def bar1(frame: pd.DataFrame, models: dict[str, str], *, baseline: str, eps: float = DEFAULT_EPS,
         n_bins: int = DEFAULT_ECE_BINS, B: int = 2000, seed: int = 20261219) -> dict:
    """Bar 1 over the common evaluation set. ``models`` maps name -> probability column."""
    ev = None
    for name, col in models.items():
        s = score_events(frame, col, eps).rename(columns={k: f"{k}__{name}" for k in ("brier", "log_loss", "crps")})
        ev = s if ev is None else ev.merge(s, on=["event_ticker", "as_of_ts"])
    meta = frame.drop_duplicates(["event_ticker", "as_of_ts"])[
        ["event_ticker", "as_of_ts", "climate_date", "local_hour", "station_id"]]
    ev = ev.merge(meta, on=["event_ticker", "as_of_ts"]).sort_values(["event_ticker", "as_of_ts"]).reset_index(drop=True)
    mk = frame.sort_values(["event_ticker", "as_of_ts", "bracket_order"]).reset_index(drop=True)

    def summarize(evs: pd.DataFrame, mks: pd.DataFrame) -> dict:
        out = {"n_event_snapshots": int(len(evs)), "n_market_snapshots": int(len(mks)),
               "n_dates": int(evs["climate_date"].nunique())}
        for name, col in models.items():
            out[name] = {k: float(evs[f"{k}__{name}"].mean()) for k in ("brier", "log_loss", "crps")}
            out[name].update(debiased_ece(mks[col].to_numpy(), mks["y"].to_numpy(), n_bins))
        return out

    res = {"overall": summarize(ev, mk)}
    # date-clustered bootstrap of (model - baseline)
    ev_dates = ev["climate_date"].astype(str).to_numpy()
    mk_dates = mk["climate_date"].astype(str).to_numpy()
    idx_ev = _bootstrap_idx(ev_dates, B, seed)
    rng_dates = np.unique(ev_dates)
    # reuse the same date draws for market-level pairs (same seed, same date ordering)
    by_mk = {d: np.flatnonzero(mk_dates == d) for d in rng_dates}
    rng = np.random.default_rng(seed)
    idx_mk = []
    for _ in range(B):
        pick = rng.integers(0, len(rng_dates), len(rng_dates))
        idx_mk.append(np.concatenate([by_mk[rng_dates[i]] for i in pick]))
    cis = {}
    for name, col in models.items():
        if name == baseline:
            continue
        d = {}
        for k in ("brier", "log_loss", "crps"):
            diff = (ev[f"{k}__{name}"] - ev[f"{k}__{baseline}"]).to_numpy()
            boots = np.array([diff[i].mean() for i in idx_ev])
            d[k] = {"diff": float(diff.mean()), "ci95": [float(np.percentile(boots, 2.5)),
                                                         float(np.percentile(boots, 97.5))]}
        pm, pb, yy = mk[col].to_numpy(), mk[models[baseline]].to_numpy(), mk["y"].to_numpy()
        e_m = debiased_ece(pm, yy, n_bins)["ece_debiased"]
        e_b = debiased_ece(pb, yy, n_bins)["ece_debiased"]
        boots = np.array([debiased_ece(pm[i], yy[i], n_bins)["ece_debiased"]
                          - debiased_ece(pb[i], yy[i], n_bins)["ece_debiased"] for i in idx_mk])
        d["ece_debiased"] = {"diff": float(e_m - e_b), "ci95": [float(np.percentile(boots, 2.5)),
                                                                float(np.percentile(boots, 97.5))]}
        cis[f"{name}-{baseline}"] = d
    res["bootstrap"] = {"B": B, "seed": seed, "cluster": "climate_date", "diffs": cis}

    def breakdown(col: str) -> dict:
        out = {}
        for key in sorted(ev[col].unique()):
            evs, mks = ev[ev[col] == key], mk[mk[col] == key]
            s = summarize(evs, mks)
            sub_idx = _bootstrap_idx(evs["climate_date"].astype(str).to_numpy(), min(B, 1000), seed)
            for name in models:
                if name == baseline:
                    continue
                s[f"{name}-{baseline}"] = {}
                for k in ("brier", "log_loss", "crps"):
                    diff = (evs[f"{k}__{name}"] - evs[f"{k}__{baseline}"]).to_numpy()
                    boots = np.array([diff[i].mean() for i in sub_idx])
                    s[f"{name}-{baseline}"][k] = {"diff": float(diff.mean()),
                                                  "ci95": [float(np.percentile(boots, 2.5)),
                                                           float(np.percentile(boots, 97.5))]}
            out[str(key)] = s
        return out

    res["by_local_hour"] = breakdown("local_hour")
    res["by_station"] = breakdown("station_id")
    return res


# --------------------------------------------------------------------------
# Bar 2
# --------------------------------------------------------------------------
def simulate_trades(frame: pd.DataFrame, pcol: str, threshold: float, *, contracts: int = 1,
                    unit: Decimal = fees.DEFAULT_FEE_UNIT) -> pd.DataFrame:
    """One row per filled trade (Decimal money columns)."""
    rows = []
    thr = Decimal(str(threshold))
    for r in frame.itertuples(index=False):
        if not isinstance(r.yes_bid_str, str) or not isinstance(r.yes_ask_str, str):
            continue
        if not r.quote_fresh:
            continue
        p = Decimal(repr(float(getattr(r, pcol))))
        bid, ask = Decimal(r.yes_bid_str), Decimal(r.yes_ask_str)
        side = None
        if ask < 1 and p - ask >= thr:
            side = "yes"
        elif bid > 0 and bid - p >= thr:
            side = "no"
        if side is None:
            continue
        t = fees.taker_round_trip_to_settlement(side, bid, ask, contracts, bool(r.y == 1), unit=unit)
        if t is None:
            continue
        rows.append({"snapshot_id": r.snapshot_id, "climate_date": r.climate_date, "side": side,
                     "fill": t.fill_price, "cost": t.cost, "fee": t.fee, "payout": t.payout, "net": t.net,
                     "win": t.payout > 0, "local_hour": r.local_hour, "station_id": r.station_id})
    return pd.DataFrame(rows, columns=["snapshot_id", "climate_date", "side", "fill", "cost", "fee", "payout",
                                       "net", "win", "local_hour", "station_id"])


def _pnl_summary(tr: pd.DataFrame) -> dict:
    if tr.empty:
        z = Decimal(0)
        return {"n_trades": 0, "n_yes": 0, "n_no": 0, "win_rate": None, "gross_pnl": str(z), "fees": str(z),
                "net_pnl": str(z), "cost": str(z), "roi": None}
    cost = sum(tr["cost"], Decimal(0))
    fee = sum(tr["fee"], Decimal(0))
    gross = sum(tr["payout"], Decimal(0)) - cost
    net = sum(tr["net"], Decimal(0))
    return {"n_trades": int(len(tr)), "n_yes": int((tr["side"] == "yes").sum()), "n_no": int((tr["side"] == "no").sum()),
            "win_rate": float(tr["win"].mean()), "gross_pnl": str(gross), "fees": str(fee), "net_pnl": str(net),
            "cost": str(cost), "roi": float(net / cost) if cost else None}


def bar2(frame: pd.DataFrame, pcol: str, thresholds=(0.02, 0.05, 0.08), *, contracts: int = 1,
         B: int = 2000, seed: int = 20261219) -> dict:
    out = {}
    for thr in thresholds:
        res = {}
        for label, unit in (("whole_cent", fees.CENT), ("centicent", fees.CENTICENT)):
            tr = simulate_trades(frame, pcol, thr, contracts=contracts, unit=unit)
            s = _pnl_summary(tr)
            if not tr.empty:
                net_by_date = tr.groupby(tr["climate_date"].astype(str))["net"].apply(
                    lambda x: float(sum(x, Decimal(0))))
                dates = np.array(sorted(frame["climate_date"].astype(str).unique()))
                daily = np.array([net_by_date.get(d, 0.0) for d in dates])
                rng = np.random.default_rng(seed)
                boots = np.array([daily[rng.integers(0, len(daily), len(daily))].sum() for _ in range(B)])
                s["net_pnl_ci95_date_bootstrap"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
                if label == "whole_cent":
                    s["by_local_hour"] = {str(h): _pnl_summary(g) for h, g in tr.groupby("local_hour")}
            res[label] = s
        out[f"{thr:.2f}"] = res
    return out
