"""Walk-forward backtest: market microprice (rung 1) vs EMOS (rung 2).

Folds (expanding window, one per evaluation climate date E):

* training rows: event-snapshots with ``climate_date < E - embargo`` (with the
  1-day embargo: ``climate_date <= E - 2``); enforced by ``assert_embargo``;
* training labels: the first non-preliminary CLI MAXIMUM for that station and
  date whose ``available_at_ts <= train_as_of = E 00:00 UTC`` (a point-in-time
  read of ``cli_reports``; every decision time on E is later than that);
* standardisation, sigma fill and every fitted value use training rows only;
  the model is refit for every E (daily).

Market microprice: mid of the latest closed 60-min candle at as_of_ts
(``available_at_ts = end_period_ts <= as_of_ts``), renormalised across the
event's brackets. A side quoted at the bound (bid 0 / ask 1) is empty; a
bracket with one empty side uses the midpoint between the quoted side and
the empty bound (bid 0 & ask a -> a/2; bid b & ask 1 -> (b+1)/2). An event
snapshot is covered only if every bracket has a candle no older than
``max_quote_age_min`` and at least one non-empty side.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from dataclasses import asdict, dataclass, field

import duckdb
import numpy as np
import pandas as pd

from sports.contracts.leakage import frame_digest
from sports.ingest.snapshots import DECISION_LOCAL_HOURS, FEATURE_COLUMNS, snapshot_features
from sports.models.emos import EmosConfig, bracket_probs_for_event, fit_emos

UTC = dt.timezone.utc


class EmbargoViolation(AssertionError):
    """A training row is not strictly older than the embargo boundary."""


@dataclass(frozen=True)
class FoldSpec:
    warmup_start: dt.date = dt.date(2026, 9, 20)
    eval_start: dt.date = dt.date(2026, 10, 20)
    eval_end: dt.date = dt.date(2026, 12, 18)
    embargo_days: int = 1
    retrain: str = "daily"
    train_as_of: str = "eval_date 00:00 UTC"
    decision_local_hours: tuple[int, ...] = DECISION_LOCAL_HOURS

    def eval_dates(self) -> list[dt.date]:
        n = (self.eval_end - self.eval_start).days + 1
        return [self.eval_start + dt.timedelta(days=i) for i in range(n)]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["decision_local_hours"] = list(self.decision_local_hours)
        return {k: (v.isoformat() if isinstance(v, dt.date) else v) for k, v in d.items()}


@dataclass(frozen=True)
class MarketConfig:
    max_quote_age_min: float = 180.0
    one_sided: str = "midpoint_to_empty_bound"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BacktestConfig:
    folds: FoldSpec = field(default_factory=FoldSpec)
    emos: EmosConfig = field(default_factory=EmosConfig)
    market: MarketConfig = field(default_factory=MarketConfig)


def assert_embargo(train_dates: pd.Series, eval_date: dt.date, embargo_days: int) -> None:
    if len(train_dates) == 0:
        return
    boundary = eval_date - dt.timedelta(days=embargo_days)
    latest = pd.Timestamp(train_dates.max()).date()
    if not latest < boundary:
        raise EmbargoViolation(f"training climate_date {latest} is not < {boundary} for eval date {eval_date}")


def training_labels(con: duckdb.DuckDBPyConnection, train_as_of: dt.datetime) -> pd.DataFrame:
    """First non-preliminary numeric CLI max per (station, date), known at ``train_as_of``."""
    t = train_as_of.astimezone(UTC).replace(tzinfo=None)
    return con.execute("""
        SELECT station_id, summary_date AS climate_date, maximum_f AS label_f
        FROM cli_reports
        WHERE available_at_ts <= ? AND NOT is_preliminary AND maximum_f IS NOT NULL
        QUALIFY row_number() OVER (PARTITION BY station_id, summary_date
                                   ORDER BY issued_at_ts, raw_text_sha256) = 1""", [t]).df()


def event_level(feats: pd.DataFrame) -> pd.DataFrame:
    ev = feats.drop_duplicates(["event_ticker", "as_of_ts"])[
        ["event_ticker", "station_id", "climate_date", "as_of_ts"] + FEATURE_COLUMNS].copy()
    ev["climate_date"] = pd.to_datetime(ev["climate_date"]).dt.date
    return ev.sort_values(["event_ticker", "as_of_ts"], kind="mergesort").reset_index(drop=True)


def market_baseline(feats: pd.DataFrame, cfg: MarketConfig) -> pd.DataFrame:
    """Per-market normalised microprice + per-event coverage flags."""
    f = feats[["snapshot_id", "event_ticker", "as_of_ts", "yes_bid", "yes_ask", "quote_age_min"]].copy()
    b, a = f["yes_bid"], f["yes_ask"]
    fresh = f["quote_age_min"].notna() & (f["quote_age_min"] <= cfg.max_quote_age_min)
    bid_ok, ask_ok = b > 0, a < 1
    mid = np.where(bid_ok & ask_ok, (b + a) / 2,
                   np.where(~bid_ok & ask_ok, a / 2, np.where(bid_ok & ~ask_ok, (b + 1) / 2, np.nan)))
    f["raw_mid"] = np.where(fresh, mid, np.nan)
    f["two_sided"] = fresh & bid_ok & ask_ok
    g = f.groupby(["event_ticker", "as_of_ts"], sort=False)
    f["event_covered"] = g["raw_mid"].transform(lambda s: bool(s.notna().all()))
    f["event_n_one_sided"] = g["two_sided"].transform(lambda s: int((~s).sum()))
    tot = g["raw_mid"].transform("sum")
    f["p_market"] = np.where(f["event_covered"], f["raw_mid"] / tot, np.nan)
    return f


def emos_walk_forward(con: duckdb.DuckDBPyConnection, feats: pd.DataFrame, cfg: BacktestConfig,
                      eval_dates: list[dt.date] | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Per-market EMOS P(YES) for every snapshot on the evaluation dates."""
    ev = event_level(feats)
    eval_dates = eval_dates if eval_dates is not None else cfg.folds.eval_dates()
    mk = feats[["snapshot_id", "event_ticker", "as_of_ts", "bracket_lo", "bracket_hi"]]
    groups = {k: g.sort_values("snapshot_id", kind="mergesort")
              for k, g in mk.groupby(["event_ticker", "as_of_ts"], sort=True)}
    out, folds = [], []
    for E in eval_dates:
        test = ev[ev["climate_date"] == E]
        if test.empty:
            continue
        t_train = dt.datetime.combine(E, dt.time(0), tzinfo=UTC)
        boundary = E - dt.timedelta(days=cfg.folds.embargo_days)
        lab = training_labels(con, t_train)
        lab["climate_date"] = pd.to_datetime(lab["climate_date"]).dt.date
        train = ev[ev["climate_date"] < boundary].merge(lab, on=["station_id", "climate_date"], how="inner")
        assert_embargo(train["climate_date"], E, cfg.folds.embargo_days)
        model = fit_emos(train, train["label_f"].to_numpy(dtype="float64"), cfg.emos)
        params = model.predict_params(test)
        tp = pd.concat([test[["event_ticker", "as_of_ts", "running_max_f"]], params], axis=1)
        for r in tp.itertuples(index=False):
            if not np.isfinite(r.mu_f):
                continue
            rows = groups[(r.event_ticker, r.as_of_ts)]
            lo = [None if pd.isna(v) else int(v) for v in rows["bracket_lo"]]
            hi = [None if pd.isna(v) else int(v) for v in rows["bracket_hi"]]
            try:
                p = bracket_probs_for_event(r.mu_f, r.sigma_f, r.p_already_set, r.running_max_f, lo, hi)
                p0 = bracket_probs_for_event(r.mu_f, r.sigma_f, 0.0, r.running_max_f, lo, hi)  # SPEC 6 ablation
            except ValueError:
                continue  # non-contiguous grid: not predicted, counted in coverage
            for sid, pv, pv0 in zip(rows["snapshot_id"], p, p0):
                out.append((sid, float(min(max(pv, 0.0), 1.0)), float(min(max(pv0, 0.0), 1.0)), float(r.mu_f),
                            float(r.sigma_f), float(r.p_already_set)))
        folds.append({"eval_date": E.isoformat(), "train_rows": model.n_train,
                      "train_max_climate_date": str(train["climate_date"].max()), "converged": model.converged,
                      "nll_per_row": model.nll, "labels_below_running_max": model.n_label_below_running_max})
    preds = pd.DataFrame(out, columns=["snapshot_id", "p_emos", "p_emos_p0", "mu_f", "sigma_f", "p_already_set"])
    return preds.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True), folds


def run_backtest(con: duckdb.DuckDBPyConnection, cfg: BacktestConfig) -> dict:
    feats = snapshot_features(con)
    feats["climate_date"] = pd.to_datetime(feats["climate_date"]).dt.date
    in_eval = (feats["climate_date"] >= cfg.folds.eval_start) & (feats["climate_date"] <= cfg.folds.eval_end)
    mkt = market_baseline(feats, cfg.market)
    emos, folds = emos_walk_forward(con, feats, cfg)
    labels = con.execute("""SELECT event_ticker, oracle_status, label_f, winning_market, kalshi_settled_high
                            FROM settlement_labels""").df()
    results = con.execute("SELECT ticker AS market_ticker, result FROM kalshi_markets").df()
    frame = (feats[in_eval]
             .merge(mkt[["snapshot_id", "p_market", "raw_mid", "two_sided", "event_covered", "event_n_one_sided"]],
                    on="snapshot_id", how="left")
             .merge(emos, on="snapshot_id", how="left")
             .merge(labels, on="event_ticker", how="left")
             .merge(results, on="market_ticker", how="left"))
    frame = frame.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)
    return {"frame": frame, "folds": folds, "features": feats}


def predictions_digest(con: duckdb.DuckDBPyConnection, cfg: BacktestConfig, eval_dates: list[dt.date]) -> pd.DataFrame:
    """Features + market baseline + EMOS predictions as one frame (for the leakage proof)."""
    feats = snapshot_features(con)
    feats["climate_date"] = pd.to_datetime(feats["climate_date"]).dt.date
    mkt = market_baseline(feats, cfg.market)[["snapshot_id", "p_market"]]
    emos, _ = emos_walk_forward(con, feats, cfg, eval_dates)
    out = feats.merge(mkt, on="snapshot_id", how="left").merge(emos, on="snapshot_id", how="left")
    return out.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)


def dataset_sha256(con: duckdb.DuckDBPyConnection) -> str:
    """Content hash of every source/derived input table (not model outputs or run logs)."""
    h = hashlib.sha256()
    for t in ("asos_observations", "cli_reports", "decision_snapshots", "dsm_reports", "kalshi_candles",
              "kalshi_markets", "nwp_point_forecasts", "nwp_publish_lags", "settlement_exceptions",
              "settlement_labels"):
        df = con.execute(f"SELECT * FROM {t} ORDER BY ALL").df()
        h.update(f"{t}\x1f{frame_digest(df)}\n".encode())
    return h.hexdigest()
