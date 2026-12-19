"""Bulk, validated writes into the DuckDB store.

Rows are Pydantic models from ``sports.contracts.schemas`` (validated on
construction). They are written through Arrow in one statement per table;
DECIMAL columns travel as exact strings and are cast by DuckDB, so no money
value ever passes through a float.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Sequence

import duckdb
import pyarrow as pa

from sports.contracts.schemas import TABLES


def _arrow_type(duck: str) -> pa.DataType:
    t = duck.upper()
    if t.startswith("DECIMAL") or t == "VARCHAR":
        return pa.string()
    return {
        "INTEGER": pa.int32(), "BIGINT": pa.int64(), "DOUBLE": pa.float64(), "BOOLEAN": pa.bool_(),
        "TIMESTAMP": pa.timestamp("us"), "DATE": pa.date32(),
    }[t]


def bulk_insert(con: duckdb.DuckDBPyConnection, table: str, rows: Sequence) -> int:
    model = TABLES[table]
    if model is None:
        raise ValueError(f"{table} is not a model-backed table")
    if not all(type(r) is model for r in rows):
        raise TypeError(f"{table} takes {model.__name__} rows only")
    if not rows:
        return 0
    desc = con.execute(f"DESCRIBE {table}").fetchall()
    names = [d[0] for d in desc]
    types = [d[1] for d in desc]
    cols = list(zip(*[r.to_row() for r in rows]))
    arrays = []
    for name, typ, col in zip(names, types, cols):
        if typ.upper().startswith("DECIMAL"):
            col = [None if v is None else format(Decimal(v), "f") for v in col]
        arrays.append(pa.array(col, type=_arrow_type(typ)))
    tbl = pa.Table.from_arrays(arrays, names=names)
    con.register("_bulk", tbl)
    sel = ", ".join(f"CAST({n} AS {t})" for n, t in zip(names, types))
    con.execute(f"INSERT INTO {table} SELECT {sel} FROM _bulk")
    con.unregister("_bulk")
    return len(rows)


def set_meta(con: duckdb.DuckDBPyConnection, key: str, value: str) -> None:
    con.execute("INSERT OR REPLACE INTO ingest_meta VALUES (?, ?)", [key, value])
