"""Point-in-time guards: as-of feature joins, future-perturbation proof, run provenance.

1. ``latest_available`` / ``build_feature_matrix``: every source row a
   feature reads must satisfy ``available_at_ts <= as_of_ts`` of the decision
   snapshot. Timestamps of the event itself (obs_ts, init_ts, valid_ts) are
   never used as the availability test.
2. ``assert_future_perturbation_invariant``: copies the database, rewrites
   every column except ``available_at_ts`` of every row with
   ``available_at_ts > as_of_ts`` to random values (keys and timestamps
   included, so corrupted rows can collide with real keys), optionally
   deletes those rows, and requires the feature matrix to be bit-for-bit
   identical. A query that reads the future fails this check.
3. ``compute_run_provenance``: hashes (git sha, dataset, fold spec, config)
   into the run id and refuses to run on a dirty working tree.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd

from .schemas import POINT_IN_TIME_TABLES, V1_NWP_SOURCES

__all__ = [
    "DirtyWorkingTreeError",
    "FutureLeakageError",
    "PerturbationReport",
    "RunProvenance",
    "assert_future_perturbation_invariant",
    "build_feature_matrix",
    "canonical_json",
    "compute_run_provenance",
    "frame_digest",
    "hash_dataset",
    "latest_available",
]


class FutureLeakageError(AssertionError):
    """A feature changed when only rows unavailable at as_of_ts were changed."""


class DirtyWorkingTreeError(RuntimeError):
    """The git working tree has uncommitted or untracked changes."""


def _naive_utc(ts: dt.datetime) -> dt.datetime:
    if ts.tzinfo is None or ts.utcoffset() != dt.timedelta(0):
        raise ValueError("as_of_ts must be timezone-aware UTC")
    return ts.replace(tzinfo=None)


# --------------------------------------------------------------------------
# As-of joins
# --------------------------------------------------------------------------
def latest_available(
    con: duckdb.DuckDBPyConnection,
    left: str,
    table: str,
    *,
    on: Mapping[str, str],
    order_by: Sequence[str],
    select: Sequence[str],
    where: str = "TRUE",
) -> str:
    """SQL for the latest row of ``table`` known at each left row's as_of_ts.

    ``left`` is a relation with ``snapshot_id`` and ``as_of_ts``; ``on`` maps
    left columns to table columns; ``order_by`` breaks ties deterministically
    (descending = most recent first). The availability filter
    ``r.available_at_ts <= l.as_of_ts`` is always applied and cannot be
    switched off. Returns SQL text (one row per snapshot that has a match).
    """
    cols = {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}
    if "available_at_ts" not in cols:
        raise ValueError(f"{table} has no available_at_ts column; it is not a point-in-time source")
    join = " AND ".join(f"l.{a} = r.{b}" for a, b in on.items()) or "TRUE"
    order = ", ".join(f"r.{c} DESC" for c in order_by)
    sel = ", ".join(f"r.{c} AS {c}" for c in select)
    return f"""
        SELECT l.snapshot_id, {sel}
        FROM ({left}) l JOIN {table} r
          ON {join} AND r.available_at_ts <= l.as_of_ts AND ({where})
        QUALIFY row_number() OVER (PARTITION BY l.snapshot_id ORDER BY {order}) = 1"""


_SNAPSHOT_SQL = """
    SELECT s.snapshot_id, s.market_ticker, s.station_id, s.climate_date, s.as_of_ts,
           CAST(s.climate_date AS TIMESTAMP) - to_hours(st.lst_utc_offset_h) AS day_start_ts,
           CAST(s.climate_date AS TIMESTAMP) + INTERVAL 1 DAY - to_hours(st.lst_utc_offset_h) AS day_end_ts
    FROM decision_snapshots s JOIN _station_offsets st USING (station_id)"""


def build_feature_matrix(
    con: duckdb.DuckDBPyConnection,
    station_offsets: Mapping[str, int],
    *,
    nwp_var: str = "TMP",
    nwp_level: str = "2 m above ground",
    candle_interval_min: int = 60,
) -> pd.DataFrame:
    """Point-in-time features for every row of ``decision_snapshots``.

    Columns (one row per snapshot, sorted by snapshot_id):
      obs_running_max_tenth_c  max 0.1 C T-group since the LST day start
      obs_n_reports            number of T-group reports used
      cli_latest_max_f / cli_latest_is_preliminary / cli_n_versions
      yes_bid_close / yes_ask_close of the latest closed candle
      nwp_<SOURCE>_max         member-mean of the max of ``nwp_var`` over the
                               LST day's valid hours, from the latest available
                               init that covers any hour of that day
      nwp_<SOURCE>_init_ts     that init time
    Every source is read through ``available_at_ts <= as_of_ts``.
    """
    con.execute("CREATE OR REPLACE TEMP TABLE _station_offsets (station_id VARCHAR, lst_utc_offset_h INTEGER)")
    con.executemany("INSERT INTO _station_offsets VALUES (?, ?)", list(station_offsets.items()))
    snaps = _SNAPSHOT_SQL

    obs = f"""
        SELECT l.snapshot_id, max(r.tgroup_tenth_c) AS obs_running_max_tenth_c,
               count(r.tgroup_tenth_c) AS obs_n_reports
        FROM ({snaps}) l JOIN asos_observations r
          ON r.station_id = l.station_id
         AND r.available_at_ts <= l.as_of_ts
         AND r.obs_ts >= l.day_start_ts AND r.obs_ts < l.day_end_ts
         AND r.precision = 'TENTH_C'
        GROUP BY l.snapshot_id"""

    cli_latest = latest_available(
        con, snaps, "cli_reports",
        on={"station_id": "station_id", "climate_date": "summary_date"},
        order_by=["issued_at_ts", "raw_text_sha256"],
        select=["maximum_f", "is_preliminary"],
    )
    cli_count = """
        SELECT l.snapshot_id, count(*) AS cli_n_versions
        FROM ({snaps}) l JOIN cli_reports r
          ON r.station_id = l.station_id AND r.summary_date = l.climate_date
         AND r.available_at_ts <= l.as_of_ts
        GROUP BY l.snapshot_id""".format(snaps=snaps)
    candle = latest_available(
        con, snaps, "kalshi_candles",
        on={"market_ticker": "market_ticker"},
        order_by=["end_period_ts"],
        select=["yes_bid_close", "yes_ask_close"],
        where=f"r.period_interval_min = {int(candle_interval_min)}",
    )
    nwp = f"""
        WITH avail AS (
            SELECT l.snapshot_id, l.day_start_ts, l.day_end_ts, r.*
            FROM ({snaps}) l JOIN nwp_point_forecasts r
              ON r.station_id = l.station_id AND r.available_at_ts <= l.as_of_ts
             AND r.var = $var AND r.level = $level AND r.quantile IS NULL
             AND r.valid_ts >= l.day_start_ts AND r.valid_ts < l.day_end_ts
        ), latest AS (
            SELECT snapshot_id, source, max(init_ts) AS init_ts FROM avail GROUP BY ALL
        ), per_member AS (
            SELECT a.snapshot_id, a.source, a.member, a.init_ts, max(a.value) AS day_max
            FROM avail a JOIN latest USING (snapshot_id, source, init_ts)
            GROUP BY ALL
        )
        SELECT snapshot_id, source, member, init_ts, day_max
        FROM per_member ORDER BY snapshot_id, source, member"""

    base = con.execute(f"SELECT snapshot_id FROM ({snaps}) ORDER BY snapshot_id").df()
    out = base
    for sql, rename in (
        (obs, {}),
        (cli_latest, {"maximum_f": "cli_latest_max_f", "is_preliminary": "cli_latest_is_preliminary"}),
        (cli_count, {}),
        (candle, {}),
    ):
        part = con.execute(sql).df().rename(columns=rename)
        out = out.merge(part, on="snapshot_id", how="left")
    # member mean computed in a fixed (sorted) order so the float sum is reproducible
    pm = con.execute(nwp, {"var": nwp_var, "level": nwp_level}).df()
    nw = (
        pm.groupby(["snapshot_id", "source"], sort=True)
        .agg(init_ts=("init_ts", "first"), member_mean_max=("day_max", "mean"))
        .reset_index()
    )
    for src in V1_NWP_SOURCES:
        sub = nw[nw["source"] == src][["snapshot_id", "member_mean_max", "init_ts"]]
        sub = sub.rename(columns={"member_mean_max": f"nwp_{src}_max", "init_ts": f"nwp_{src}_init_ts"})
        out = out.merge(sub, on="snapshot_id", how="left")
    con.execute("DROP TABLE _station_offsets")
    return out.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)


# --------------------------------------------------------------------------
# Bit-for-bit comparison
# --------------------------------------------------------------------------
def frame_digest(df: pd.DataFrame) -> str:
    """SHA-256 over column names, dtypes and raw value bytes (NaN payloads and -0.0 count)."""
    h = hashlib.sha256()
    for name in df.columns:
        col = df[name]
        h.update(f"{name}\x1f{col.dtype}\x1e".encode())
        arr = col.to_numpy()
        if arr.dtype.kind in "biufcmM":
            h.update(np.ascontiguousarray(arr).tobytes())
        else:
            h.update("\x1f".join(repr(v) for v in arr).encode())
        h.update(b"\x1d")
    h.update(f"rows={len(df)}".encode())
    return h.hexdigest()


# --------------------------------------------------------------------------
# Future-perturbation verifier
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PerturbationReport:
    as_of_ts: dt.datetime
    baseline_digest: str
    trials: int
    future_rows: dict[str, int] = field(default_factory=dict)
    past_rows: dict[str, int] = field(default_factory=dict)


def _clone(src: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyConnection:
    dst = duckdb.connect(":memory:")
    dst.execute("SET threads = 1")  # deterministic random() under setseed
    tables = [r[0] for r in src.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' "
        "AND table_type = 'BASE TABLE' ORDER BY table_name").fetchall()]
    for t in tables:
        arrow = src.sql(f"SELECT * FROM {t}").to_arrow_table()
        dst.register("_src", arrow)
        dst.execute(f"CREATE TABLE {t} AS SELECT * FROM _src")
        dst.unregister("_src")
    return dst


def _sql_literal(v: Any) -> str:
    if v is None:
        return "NULL"
    return "'" + str(v).replace("'", "''") + "'"


def _random_expr(con, table: str, col: str, typ: str) -> str:
    t = typ.upper()
    if t in ("BOOLEAN",):
        return "random() < 0.5"
    if t in ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT"):
        return f"CAST(floor(random() * 2001) - 1000 AS {t})"
    if t in ("DOUBLE", "FLOAT", "REAL"):
        return "random() * 400.0 - 100.0"
    if t.startswith("DECIMAL"):
        return f"CAST(round(random(), 4) AS {t})"
    if t in ("TIMESTAMP", "DATE"):
        lo, hi = con.execute(f"SELECT min({col}), max({col}) FROM {table}").fetchone()
        if lo is None:
            return col
        lo_ts = pd.Timestamp(lo) - pd.Timedelta(days=2)
        span_us = int((pd.Timestamp(hi) - lo_ts).total_seconds() * 1e6) + 4 * 86_400_000_000
        expr = f"TIMESTAMP '{lo_ts.isoformat(sep=' ')}' + to_microseconds(CAST(random() * {span_us} AS BIGINT))"
        return expr if t == "TIMESTAMP" else f"CAST({expr} AS DATE)"
    if t == "VARCHAR":
        vals = [r[0] for r in con.execute(
            f"SELECT DISTINCT {col} FROM {table} WHERE {col} IS NOT NULL ORDER BY 1 LIMIT 64").fetchall()]
        pool = "[" + ", ".join(_sql_literal(v) for v in vals + ["~perturbed~"]) + "]"
        return f"list_element({pool}, CAST(1 + floor(random() * {len(vals) + 1}) AS INTEGER))"
    raise TypeError(f"no perturbation rule for {table}.{col} of type {typ}")


def _perturb(con: duckdb.DuckDBPyConnection, tables: Iterable[str], as_of: dt.datetime, seed: float, mode: str):
    con.execute(f"SELECT setseed({seed})")
    counts: dict[str, int] = {}
    for t in tables:
        n = con.execute(f"SELECT count(*) FROM {t} WHERE available_at_ts > ?", [as_of]).fetchone()[0]
        counts[t] = n
        if n == 0:
            continue
        if mode == "delete":
            con.execute(f"DELETE FROM {t} WHERE available_at_ts > ?", [as_of])
            continue
        cols = con.execute(f"DESCRIBE {t}").fetchall()
        sets = ", ".join(
            f"{c} = {_random_expr(con, t, c, typ)}" for c, typ, *_ in cols if c != "available_at_ts"
        )
        con.execute(f"UPDATE {t} SET {sets} WHERE available_at_ts > ?", [as_of])
    return counts


def assert_future_perturbation_invariant(
    con: duckdb.DuckDBPyConnection,
    features_fn: Callable[[duckdb.DuckDBPyConnection], pd.DataFrame],
    as_of_ts: dt.datetime,
    *,
    tables: Sequence[str] = POINT_IN_TIME_TABLES,
    trials: int = 3,
    seed: int = 0,
    require_future_rows: bool = True,
) -> PerturbationReport:
    """Prove ``features_fn`` ignores every row with available_at_ts > as_of_ts.

    ``features_fn(con)`` must only produce features for snapshots whose
    as_of_ts <= ``as_of_ts`` (otherwise rows legitimately visible to a later
    snapshot get corrupted). Each trial clones ``con``; trials alternate
    between randomising future rows in place and deleting them. Raises
    ``FutureLeakageError`` on any difference, and (by default) refuses a
    vacuous run in which no future rows exist.
    """
    as_of = _naive_utc(as_of_ts)
    snap_max = con.execute("SELECT max(as_of_ts) FROM decision_snapshots").fetchone()[0]
    if snap_max is not None and snap_max > as_of:
        raise ValueError("decision_snapshots contains snapshots after as_of_ts; filter them first")
    baseline = frame_digest(features_fn(con))
    clone_digest = frame_digest(features_fn(_clone(con)))
    if clone_digest != baseline:
        raise RuntimeError("database clone is not faithful (types changed); verifier cannot run")
    future: dict[str, int] = {}
    for i in range(trials):
        pcon = _clone(con)
        mode = "delete" if i % 2 == 1 else "randomize"
        rng = np.random.default_rng([seed, i])
        future = _perturb(pcon, tables, as_of, float(rng.uniform(-1.0, 1.0)), mode)
        got = frame_digest(features_fn(pcon))
        if got != baseline:
            raise FutureLeakageError(
                f"features changed after {mode} of rows with available_at_ts > {as_of_ts.isoformat()} "
                f"(trial {i}, rows touched {future})"
            )
    if require_future_rows and sum(future.values()) == 0:
        raise ValueError("vacuous check: no rows with available_at_ts > as_of_ts in the given tables")
    past = {
        t: con.execute(f"SELECT count(*) FROM {t} WHERE available_at_ts <= ?", [as_of]).fetchone()[0]
        for t in tables
    }
    return PerturbationReport(as_of_ts, baseline, trials, future, past)


# --------------------------------------------------------------------------
# Run provenance
# --------------------------------------------------------------------------
def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=str)


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def hash_dataset(root: str | os.PathLike) -> str:
    """SHA-256 over (relative path, size, content hash) of every file under root."""
    root = Path(root)
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"no files under {root}")
    h = hashlib.sha256()
    for p in files:
        rel = p.name if root.is_file() else p.relative_to(root).as_posix()
        fh = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                fh.update(chunk)
        h.update(f"{rel}\x1f{p.stat().st_size}\x1f{fh.hexdigest()}\n".encode())
    return h.hexdigest()


@dataclass(frozen=True)
class RunProvenance:
    run_id: str
    git_sha: str
    dataset_sha256: str
    fold_spec_sha256: str
    config_sha256: str


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return r.stdout


def compute_run_provenance(
    repo_dir: str | os.PathLike,
    *,
    dataset_sha256: str,
    fold_spec: Mapping[str, Any],
    config: Mapping[str, Any],
) -> RunProvenance:
    """Immutable run identity. Refuses when the working tree is not clean.

    Clean means ``git status --porcelain --untracked-files=all`` is empty:
    no staged, unstaged or untracked (non-ignored) files. The run id is the
    SHA-256 of the canonical JSON of the four component hashes.
    """
    repo = Path(repo_dir)
    dirty = _git(repo, "status", "--porcelain=v1", "--untracked-files=all").splitlines()
    if dirty:
        raise DirtyWorkingTreeError(
            f"refusing to compute provenance: {len(dirty)} uncommitted change(s), e.g. {dirty[:3]}"
        )
    sha = _git(repo, "rev-parse", "HEAD").strip()
    if len(dataset_sha256) != 64 or any(c not in "0123456789abcdef" for c in dataset_sha256):
        raise ValueError("dataset_sha256 must be a lowercase hex SHA-256")
    fold_h = _sha256(canonical_json(fold_spec).encode())
    cfg_h = _sha256(canonical_json(config).encode())
    run_id = _sha256(canonical_json(
        {"git_sha": sha, "dataset_sha256": dataset_sha256, "fold_spec_sha256": fold_h, "config_sha256": cfg_h}
    ).encode())
    return RunProvenance(run_id, sha, dataset_sha256, fold_h, cfg_h)
