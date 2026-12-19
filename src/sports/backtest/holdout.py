"""Frozen holdout (Milestone 3, SPEC 12.1): development can never see it; it is scored exactly once.

* Holdout window: climate dates ``2026-08-21 .. 2026-12-18`` (the last 120 days), 5 core cities.
* Development / validation: climate dates ``<= 2026-08-20``. Every feature, model, hyperparameter,
  ensemble weight and trading threshold of Milestone 3 is chosen there.

Enforcement in code:

1. ``make_dev_store`` builds the only store the development runner opens: an in-memory copy with every
   point-in-time row available after ``DEV_DATA_CUTOFF`` deleted (2026-08-21 04:00 UTC, before the
   2026-08-21 LST day starts at any station; KNYC starts first at 05:00 UTC), and every market, candle,
   label, exception and decision snapshot of a climate date after ``DEV_END`` deleted. ``assert_dev_store``
   re-checks this, and ``assert_dev_frame`` refuses any frame with a holdout date.
2. ``HoldoutLedger``: the official evaluator records the holdout scoring in ``data/holdout_ledger.json``
   the moment the first holdout metric is computed, and refuses to start when an entry exists. Each
   entry records the git commit, the frozen-config hash and the result hash.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import duckdb
import pandas as pd

from sports.contracts import leakage
from sports.contracts.schemas import POINT_IN_TIME_TABLES

UTC = dt.timezone.utc
DEV_END = dt.date(2026, 8, 20)
HOLDOUT_START = dt.date(2026, 8, 21)
HOLDOUT_END = dt.date(2026, 12, 18)
HOLDOUT_DAYS = (HOLDOUT_END - HOLDOUT_START).days + 1  # 120
DEV_DATA_CUTOFF = dt.datetime(2026, 8, 21, 4, 0, tzinfo=UTC)
CLIMATE_DATED = {"kalshi_markets": "climate_date", "settlement_labels": "climate_date",
                 "settlement_exceptions": "climate_date", "decision_snapshots": "climate_date"}


class HoldoutViolation(AssertionError):
    """Development code touched a holdout date, or the holdout was already scored."""


def make_dev_store(con: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyConnection:
    """In-memory development store: nothing after DEV_END / DEV_DATA_CUTOFF survives."""
    dev = leakage._clone(con)
    dev.execute("SET threads = 8")
    cut = DEV_DATA_CUTOFF.replace(tzinfo=None)
    for t in POINT_IN_TIME_TABLES:
        dev.execute(f"DELETE FROM {t} WHERE available_at_ts > ?", [cut])
    for t, col in CLIMATE_DATED.items():
        cols = {r[0] for r in dev.execute(f"DESCRIBE {t}").fetchall()}
        if col in cols:
            dev.execute(f"DELETE FROM {t} WHERE {col} > ?", [DEV_END])
    dev.execute("DELETE FROM kalshi_candles WHERE market_ticker NOT IN (SELECT ticker FROM kalshi_markets)")
    for t in ("model_predictions", "scorecard_runs"):
        dev.execute(f"DELETE FROM {t}")
    assert_dev_store(dev)
    return dev


def assert_dev_store(con: duckdb.DuckDBPyConnection) -> dict:
    cut = DEV_DATA_CUTOFF.replace(tzinfo=None)
    out = {}
    for t in POINT_IN_TIME_TABLES:
        mx = con.execute(f"SELECT max(available_at_ts) FROM {t}").fetchone()[0]
        if mx is not None and mx > cut:
            raise HoldoutViolation(f"{t} holds a row available at {mx} > {cut}")
        out[t] = str(mx)
    for t, col in CLIMATE_DATED.items():
        mx = con.execute(f"SELECT max({col}) FROM {t}").fetchone()[0]
        if mx is not None and mx > DEV_END:
            raise HoldoutViolation(f"{t} holds climate date {mx} > {DEV_END}")
        out[t] = str(mx)
    return out


def assert_dev_frame(frame: pd.DataFrame) -> None:
    d = pd.to_datetime(frame["climate_date"]).dt.date
    if len(d) and d.max() > DEV_END:
        raise HoldoutViolation(f"development frame holds climate date {d.max()} > {DEV_END}")


class HoldoutLedger:
    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)

    def entries(self) -> list[dict]:
        return json.loads(self.path.read_text()) if self.path.exists() else []

    def assert_unscored(self) -> None:
        e = self.entries()
        if e:
            raise HoldoutViolation(f"the frozen holdout was already scored ({e[0].get('git_sha')} at "
                                   f"{e[0].get('scored_at')}); it may be scored exactly once")

    def record(self, entry: dict) -> None:
        self.assert_unscored()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps([entry], indent=1, sort_keys=True, default=str) + "\n")

    def finalize(self, **kw) -> None:
        e = self.entries()
        if not e:
            raise HoldoutViolation("no ledger entry to finalize")
        e[0].update(kw)
        self.path.write_text(json.dumps(e, indent=1, sort_keys=True, default=str) + "\n")
