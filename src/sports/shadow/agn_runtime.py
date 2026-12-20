"""City-agnostic M3 hybrid stack (Challenger v1.2 step ``d1_m3_agn``) for the live Component A challenger shadow.

Training (offline, once; development data only) lives in ``agn_train`` so the live daemon's import closure never
contains research ingest code::

    SPORTS_DATA_DIR=<main checkout>/data python -m sports.shadow.agn_train train \\
        --frame <v1.2 frame_fixed25m.parquet> --oof-check <v1.2 steps/d1_m3_agn.parquet>

It opens ``data/sports.duckdb`` **read-only** through ``v12.run.filtered_dev_store`` (nothing available after
2026-08-21 04:00 UTC, no climate date after 2026-08-20) and reproduces the ``d1_m3_agn`` walk-forward
(``v11.run.arena_config("m3+agn", agnostic=True)``: feature set and Hurdle-BQN set ``m3+agn``, EMOS+ without city
intercepts, every other M3 hyperparameter frozen) on the cached v1.2 development frame (M3 + v1.1 columns; the
v1.2 LAMP / IFS columns are dropped from the artifact and are never model inputs). Exactly as
``stack_runtime.train_artifact`` does for M3, the stack weights are fitted on the out-of-fold rows before the
first holdout block W = 2026-08-21 with labels known at W, the hurdle head's ACI temperature is replayed up to W,
and the base-model training rows are the development rows ``climate_date < W - 1 day``. The out-of-fold base and
stack predictions are compared with the published ``d1_m3_agn`` step (bit-identical expected).

Artifact (``<data root>/shadow_l2_m3_compA/model/``, git-ignored): ``train.parquet``, ``stack.pkl``,
``manifest.json``.

Live inference (``AgnPredictor`` / ``LiveAgnStack``): base models refitted once from ``train.parquet`` at start
(deterministic seeds). Per (event, anchor) ``build_agn_live_frame`` fills an in-memory store from the same
collectors as the research ingest and the M4 live path, plus what the city-agnostic station descriptors read
(``v11.features.station_raw``): 30 days of final NWS CLI reports (``iem.cli_rows``), 30 days of hourly METAR
T-groups and the NBM 00Z day-0 TMAX forecasts of the 30 previous days. Completed-day history (METAR before D-1,
NBM runs) is cached under ``shadow_l2_m3_compA/history/`` and reused across anchors; everything else is fetched
per anchor. The feature rows are ``arena3.load_features3`` + ``v11.features.build_v11_raw`` / ``derive`` (the
development-date guard of ``add_v11_features`` is a research guard and is the only step not applied); every
source row is filtered on ``available_at_ts <= as_of`` by the feature code.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import shutil
import threading
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .compa_config import assert_challenger_path, data_root
from .stack_live import Prediction
from .stack_runtime import STACK_COLS, LiveStack

log = logging.getLogger("sports.shadow.agn")
UTC = dt.timezone.utc
HISTORY_DAYS = 30  # v11.features.ROLL_DAYS
DEV_STATION_SERIES = ("KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA", "KXHIGHAUS", "KXHIGHDEN")


def agn_config(workers: int = 1):
    from sports.v11.run import arena_config

    return arena_config("m3+agn", True, workers=workers)  # the d1_m3_agn step (sha c2ff85ce...)


# --------------------------------------------------------------------------
# completed-day history for the city-agnostic station descriptors
# --------------------------------------------------------------------------
class StationHistory:
    """Persistent cache of completed-day inputs (hourly METAR before D-1, NBM 00Z day-0 TMAX runs).

    Each cache file is keyed by its request (station + date range, or forecast file), so a day's window is
    fetched once and reused by every later anchor; ``prune`` drops files untouched for ``keep_days``."""

    def __init__(self, root: Path, research_grid_cache: Path | None = None, iem_rps: float = 0.2):
        from sports.ingest.cities import resolve_cities

        from .live_features import _client

        self.root = assert_challenger_path(Path(root) / "x").parent
        (self.root / "nwp").mkdir(parents=True, exist_ok=True)
        grid_src = research_grid_cache or data_root() / "cache" / "nwp"
        for g in Path(grid_src).glob("grid_*.json"):  # identical nearest-point indices to the backtest
            if not (self.root / "nwp" / g.name).exists():
                shutil.copyfile(g, self.root / "nwp" / g.name)
        self.iem = _client(self.root, iem_rps, pool=2)
        self.nwp = _client(self.root, 20.0, pool=8)
        self.cities = resolve_cities(list(DEV_STATION_SERIES))
        self._lock = threading.Lock()

    def metar(self, city, D: dt.date) -> list:
        from sports.ingest import iem

        lo, hi = D - dt.timedelta(days=HISTORY_DAYS + 2), D - dt.timedelta(days=1)
        rows, _ = iem.asos_rows_chunked(city, "METAR", iem.asos_csv_chunks(self.iem, city, "METAR", lo, hi))
        return rows

    def nbm(self, D: dt.date) -> tuple[list, dict]:
        """NBM core 00Z f024 TMAX (and its ensemble spread, the same file as the research ingest) for every
        development station and every init date D-30 .. D-1."""
        from sports.ingest import noaa

        grid = noaa.GridIndex(self.cities, self.nwp.cache_path("nwp"))
        stations = [c.station_id for c in self.cities]
        rows, stats = [], {"ok": 0, "missing": 0}
        with self._lock:
            for k in range(HISTORY_DAYS, 0, -1):
                d = D - dt.timedelta(days=k)
                spec = [s for s in noaa.nbm_specs(d) if s.init_ts.date() == d and s.init_ts.hour == 0][0]
                x = noaa.extract_message(self.nwp, spec, grid, stations)
                if x is None:
                    stats["missing"] += 1
                    continue
                stats["ok"] += 1
                rows += noaa.rows_from_message(spec, x, stations)
        return rows, stats

    def prune(self, keep_days: int = 45) -> int:
        cut = time.time() - keep_days * 86400
        n = 0
        for p in self.root.rglob("*"):
            if p.is_file() and not p.name.startswith("grid_") and p.stat().st_mtime < cut:
                p.unlink(missing_ok=True)
                n += 1
        return n


# --------------------------------------------------------------------------
# live store + feature frame
# --------------------------------------------------------------------------
def build_agn_live_store(series: str, event_ticker: str, climate_date: dt.date, as_of: dt.datetime, *,
                         cache: Path, history: StationHistory, tier: str = "live", iem_rps: float = 0.2,
                         grid_cache: Path | None = None) -> tuple[duckdb.DuckDBPyConnection, dict]:
    """The M4 live store (``live_features.build_live_store``: same collectors, windows and clients) plus the
    station-history inputs of the city-agnostic descriptors."""
    from sports.contracts.schemas import create_tables
    from sports.ingest import iem, kalshi, kalshi_minute, mos, noaa, snapshots
    from sports.ingest.cities import resolve_cities
    from sports.ingest.store import bulk_insert

    from .live_features import _client, list_event_markets

    t0 = time.time()
    city = resolve_cities([series])[0]
    cache = assert_challenger_path(Path(cache) / "x").parent
    (cache / "nwp").mkdir(parents=True, exist_ok=True)
    for g in Path(grid_cache or data_root() / "cache" / "nwp").glob("grid_*.json"):
        if not (cache / "nwp" / g.name).exists():
            shutil.copyfile(g, cache / "nwp" / g.name)
    # Kalshi 1.0 req/s (the baseline builder uses 1.5): the two daemons share one IP and the baseline comes first
    kc, ic, nc = _client(cache, 1.0), _client(cache, iem_rps, pool=2), _client(cache, 60.0, pool=24)
    D = climate_date
    meta: dict = {"series": series, "event": event_ticker, "as_of": as_of.isoformat(), "tier": tier}

    markets = list_event_markets(kc, event_ticker, tier)
    if not markets:
        raise RuntimeError(f"no {tier} markets listed for {event_ticker}")
    rows_m = [kalshi.market_row(m, tier) for m in markets]
    tiers = {m["ticker"]: {tier} for m in markets}
    c60, _ = kalshi.collect_candles(kc, markets, tiers, workers=2)
    c1, s1 = kalshi_minute.collect_minute_candles(kc, [(m["ticker"], series, D, tier) for m in markets], workers=2)
    meta["kalshi"] = {"markets": len(rows_m), "candles_60m": len(c60), "candles_1m": len(c1), "s1": s1}

    obs: dict = {}
    for kind in ("METAR", "SPECI", "HFMETAR"):
        if kind == "HFMETAR" and city.station_id == "KNYC":
            continue
        r, _ = iem.asos_rows_chunked(city, kind, iem.asos_csv_chunks(ic, city, kind, D - dt.timedelta(days=1),
                                                                      D + dt.timedelta(days=2)))
        for x in r:
            obs[(x.station_id, x.obs_ts, x.report_kind)] = x
    hist_metar = history.metar(city, D)
    n_hist = 0
    for x in hist_metar:  # completed days before D-1 (the per-anchor window wins on any overlap)
        k = (x.station_id, x.obs_ts, x.report_kind)
        if k not in obs:
            obs[k] = x
            n_hist += 1
    dsm, _ = iem.dsm_rows(city, iem.afos_products(ic, city.dsm_pil, D - dt.timedelta(days=2), D + dt.timedelta(days=9)))
    cli, cst = iem.cli_rows(city, iem.afos_products(ic, city.cli_pil, D - dt.timedelta(days=HISTORY_DAYS + 2),
                                                    D + dt.timedelta(days=1)))
    nwp, nst = noaa.collect_nwp(nc, [city], [D], workers=16)
    aig, _ = noaa.collect_nwp(nc, [city], [D], workers=8, sources=("AIGFS",))
    gui, _ = mos.collect_guidance(ic, [city], D, D)
    nbm_hist, hst = history.nbm(D)
    nbm_hist = [r for r in nbm_hist if r.station_id == city.station_id]
    meta["obs"], meta["obs_history"], meta["dsm"], meta["cli"] = len(obs), n_hist, len(dsm), len(cli)
    meta["nwp"] = {"rows": len(nwp), "ok": nst.get("messages_ok"), "missing": nst.get("messages_missing"),
                   "aigfs_rows": len(aig), "guidance_rows": len(gui), "nbm_history_rows": len(nbm_hist),
                   "nbm_history": hst}

    con = duckdb.connect(":memory:")
    create_tables(con)
    bulk_insert(con, "kalshi_markets", rows_m)
    bulk_insert(con, "kalshi_candles", c60 + c1)
    bulk_insert(con, "asos_observations", [obs[k] for k in sorted(obs)])
    bulk_insert(con, "dsm_reports", dsm)
    bulk_insert(con, "cli_reports", cli)
    seen, nw = set(), []
    for r in nwp + aig + gui + nbm_hist:  # the NBM history never overlaps the day's runs; dedupe defensively
        k = (r.source, r.member, r.station_id, r.init_ts, r.fxx, r.var, r.quantile)
        if k not in seen:
            seen.add(k)
            nw.append(r)
    bulk_insert(con, "nwp_point_forecasts", nw)
    a = as_of.astimezone(UTC)
    spine = pd.DataFrame([(snapshots.snapshot_id(event_ticker, a, m.ticker), m.ticker, event_ticker, city.station_id, D,
                           a.replace(tzinfo=None)) for m in rows_m],
                         columns=["snapshot_id", "market_ticker", "event_ticker", "station_id", "climate_date", "as_of_ts"])
    snapshots.write_decision_snapshots(con, spine)
    meta["store_seconds"] = round(time.time() - t0, 1)
    return con, meta


def agn_features(con: duckdb.DuckDBPyConnection, cfg) -> pd.DataFrame:
    """``load_features3`` + every v1.1 column (``build_v11_raw`` / ``derive``), as ``add_v11_features`` without its
    development-date guard (the station guard is kept)."""
    from sports.backtest.arena3 import load_features3
    from sports.v11 import guard as g11
    from sports.v11.features import build_v11_raw, derive

    f = load_features3(con, cfg)
    if f.empty:
        return f
    g11.assert_frame_stations(f, name="live agn frame")
    raw = build_v11_raw(con, "decision_snapshots")
    out = derive(f, raw)
    return out.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)


def build_agn_live_frame(series: str, event_ticker: str, climate_date: dt.date, as_of: dt.datetime, *, cfg,
                         cache: Path, history: StationHistory, tier: str = "live", iem_rps: float = 0.2
                         ) -> tuple[pd.DataFrame | None, dict]:
    con, meta = build_agn_live_store(series, event_ticker, climate_date, as_of, cache=cache, history=history,
                                     tier=tier, iem_rps=iem_rps)
    try:
        f = agn_features(con, cfg)
    finally:
        con.close()
    meta["rows"] = int(len(f))
    if f.empty:
        meta["reason"] = "feature builder returned no rows"
        return None, meta
    return f, meta


# --------------------------------------------------------------------------
# live inference
# --------------------------------------------------------------------------
class LiveAgnStack(LiveStack):
    """``stack_runtime.LiveStack`` with the d1_m3_agn configuration and the city-agnostic live frame."""

    def __init__(self, model_dir: Path, manifest: dict, *, cache_root: Path, history: StationHistory,
                 iem_rps: float = 0.2, fit_now: bool = False):
        self.cache_root, self.history, self.iem_rps = Path(cache_root), history, iem_rps
        super().__init__(model_dir, manifest, fit_now=fit_now)

    def _fit(self) -> None:
        try:
            from sports.backtest.arena import KEY
            from sports.models.emos_plus import fit_emos_plus
            from sports.models.gbm import CatBoostResidual, LgbmResidual
            from sports.models.hurdle_bqn import HurdleBqn
            from sports.models.mlx_net import MlxDistNet

            t0 = time.time()
            cfg = agn_config(workers=1)
            self.cfg = cfg
            train = pd.read_parquet(self.dir / "train.parquet")
            train["climate_date"] = pd.to_datetime(train["climate_date"]).dt.date
            ev_tr = train.drop_duplicates(KEY)
            models = {"emos_plus": fit_emos_plus(ev_tr, ev_tr["label_f"].to_numpy(dtype="float64"), cfg.emos)}
            trm = train[train["p_market"].notna()]
            for name, cls, kw in (("lgbm_residual", LgbmResidual, cfg.gbm), ("catboost_residual", CatBoostResidual, cfg.gbm),
                                  ("mlx_dist_net", MlxDistNet, cfg.mlx), ("hurdle_bqn", HurdleBqn, cfg.hurdle)):
                models[name] = cls(kw).fit(trm)
                log.info("frozen agn base model %s fitted (%.0fs)", name, time.time() - t0)
            self.models = models
            self.fit_seconds = round(time.time() - t0, 1)
        except Exception as e:  # noqa: BLE001
            self.fit_error = f"{type(e).__name__}: {e}"
            log.exception("frozen agn base-model fit failed")
        finally:
            self.ready.set()

    def anchor_cache(self, event_ticker: str, as_of: dt.datetime) -> Path:
        return assert_challenger_path(self.cache_root / f"{as_of.astimezone(UTC):%Y%m%dT%H%MZ}" / event_ticker / "x").parent

    def predict(self, series: str, event_ticker: str, climate_date: dt.date, as_of: dt.datetime, markets: list[dict]):
        t0 = time.time()
        self.warm()
        if self.models is None:
            return Prediction(None, f"model_unavailable: base models not fitted ({self.fit_error or 'still fitting'})")
        frame, meta = build_agn_live_frame(series, event_ticker, climate_date, as_of, cfg=self.cfg,
                                           cache=self.anchor_cache(event_ticker, as_of), history=self.history,
                                           iem_rps=self.iem_rps)
        if frame is None or frame.empty:
            return Prediction(None, f"no_features: {meta.get('reason', 'empty frame')}", meta)
        p = self.predict_frame(frame)
        probs = {t: float(x) for t, x in zip(frame["market_ticker"], p)}
        want = {m["ticker"] for m in markets}
        meta["seconds"] = round(time.time() - t0, 1)
        meta["base"] = {r.market_ticker: {c: (None if pd.isna(getattr(r, c)) else round(float(getattr(r, c)), 6))
                                          for c in STACK_COLS} for r in self.last_base.itertuples(index=False)}
        stn = [c for c in ("stn_tmax_mean_30d", "stn_nbm_bias_30d", "stn_dtr_30d", "stn_peak_hour_30d") if c in frame]
        meta["stn"] = {c: (None if pd.isna(frame[c].iloc[0]) else round(float(frame[c].iloc[0]), 4)) for c in stn}
        if set(probs) != want or any(not np.isfinite(v) for v in probs.values()):
            missing = sorted(want - set(probs)) + sorted(t for t, v in probs.items() if not np.isfinite(v))
            return Prediction(None, f"model_incomplete: no stack probability for {missing[:6]}", meta)
        return Prediction(probs, "ready", meta)


class AgnPredictor:
    """The daemon's predictor slot: artifact checks (as ``stack_live.FrozenStackPredictor``), an optional start delay
    after the anchor (so this daemon's weather requests do not land on the same seconds as the baseline's), and
    ``model_unavailable`` statuses instead of exceptions."""

    name = "m3_agn_hybrid_stack"

    def __init__(self, model_dir: str | Path, model_config_sha256: str, dev_end: dt.date, *, cache_root: Path,
                 history_root: Path, delay_seconds: float = 0.0, iem_rps: float = 0.2, sleep=time.sleep,
                 clock=None):
        self.model_dir = Path(model_dir)
        self.model_config_sha256, self.dev_end = model_config_sha256, dev_end
        self.cache_root, self.history_root = Path(cache_root), Path(history_root)
        self.delay, self.iem_rps, self.sleep = delay_seconds, iem_rps, sleep
        self.clock = clock or (lambda: dt.datetime.now(UTC))
        self._impl: LiveAgnStack | None = None
        self.history: StationHistory | None = None
        self._status = self._load()

    def _load(self) -> str:
        man = self.model_dir / "manifest.json"
        if not man.exists():
            return f"model_unavailable: no frozen m3+agn artifact at {man}"
        try:
            m = json.loads(man.read_text())
        except ValueError as e:
            return f"model_unavailable: unreadable manifest ({e})"
        if m.get("model_config_sha256") != self.model_config_sha256 or m.get("step") != "d1_m3_agn":
            return "model_unavailable: artifact is not the pre-registered d1_m3_agn configuration"
        try:
            if dt.date.fromisoformat(m["train_end"]) > self.dev_end:
                return "model_unavailable: artifact trained past the development end"
        except (KeyError, ValueError):
            return "model_unavailable: artifact has no valid train_end"
        try:
            self.history = StationHistory(self.history_root, iem_rps=self.iem_rps)
            self._impl = LiveAgnStack(self.model_dir, m, cache_root=self.cache_root, history=self.history,
                                      iem_rps=self.iem_rps)
        except Exception as e:  # noqa: BLE001 - reported as a status, never crashes the recorder
            return f"model_unavailable: artifact failed to load ({type(e).__name__}: {e})"
        return "ready"

    def status(self) -> str:
        impl = self._impl
        if impl is None or self._status != "ready":
            return self._status
        if not impl.ready.is_set():
            return "loading: fitting the frozen base models"
        if impl.models is None:
            return f"model_unavailable: base-model fit failed ({impl.fit_error})"
        return "ready"

    def warm(self) -> None:
        if self._impl is not None:
            self._impl.warm()

    def predict(self, series: str, event_ticker: str, climate_date: dt.date, as_of: dt.datetime,
                markets: list[dict]) -> Prediction:
        if self._impl is None:
            return Prediction(None, self._status)
        wait = self.delay - (self.clock() - as_of).total_seconds()
        if wait > 0:
            self.sleep(wait)
        return self._impl.predict(series, event_ticker, climate_date, as_of, markets)

    def prune(self, keep_days: int = 2, now: dt.datetime | None = None) -> int:
        """Per-anchor caches older than ``keep_days`` and history files untouched for 45 days."""
        now = now or dt.datetime.now(UTC)
        n = 0
        if self.cache_root.exists():
            for p in self.cache_root.iterdir():
                try:
                    ts = dt.datetime.strptime(p.name, "%Y%m%dT%H%MZ").replace(tzinfo=UTC)
                except ValueError:
                    continue
                if now - ts > dt.timedelta(days=keep_days):
                    shutil.rmtree(assert_challenger_path(p / "x").parent, ignore_errors=True)
                    n += 1
        if self.history is not None:
            n += self.history.prune()
        return n
