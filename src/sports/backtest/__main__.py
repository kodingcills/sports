"""CLI: python -m sports.backtest --db data/sports.duckdb [--allow-dirty] [--report PATH] [--json PATH]"""

from __future__ import annotations

import argparse
import datetime as dt
import sys

from .run import LEAKAGE_CUTOFF, run


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sports.backtest")
    p.add_argument("--db", default="data/sports.duckdb")
    p.add_argument("--allow-dirty", action="store_true", help="run on a dirty working tree (recorded in config)")
    p.add_argument("--report", default=None, help="write the markdown scorecard here")
    p.add_argument("--json", default=None, help="write the full results JSON here")
    p.add_argument("--leakage-cutoff", default=LEAKAGE_CUTOFF.isoformat(), type=dt.datetime.fromisoformat)
    p.add_argument("--bootstrap", type=int, default=2000)
    a = p.parse_args(argv)
    return run(a.db, allow_dirty=a.allow_dirty, report=a.report, json_out=a.json,
               leakage_cutoff=a.leakage_cutoff, B=a.bootstrap)


if __name__ == "__main__":
    sys.exit(main())
