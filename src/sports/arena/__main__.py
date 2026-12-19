"""CLI: python -m sports.arena --db data/sports.duckdb [--allow-dirty] [--report PATH] [--json PATH]"""

from __future__ import annotations

import argparse
import datetime as dt
import sys


def main(argv: list[str] | None = None) -> int:
    from sports.backtest.arena_run import run

    p = argparse.ArgumentParser(prog="python -m sports.arena")
    p.add_argument("--db", default="data/sports.duckdb")
    p.add_argument("--allow-dirty", action="store_true", help="run on a dirty working tree (recorded in config)")
    p.add_argument("--report", default=None, help="write the markdown scorecard here")
    p.add_argument("--json", default=None, help="write the full results JSON here")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--workers", type=int, default=3, help="parallel walk-forward block processes")
    p.add_argument("--leakage-cutoff", default=None, type=dt.datetime.fromisoformat,
                   help="default: stack start + 10 days, 23:00 UTC")
    p.add_argument("--skip-leakage", action="store_true", help="development only: G1 is then recorded as failed")
    a = p.parse_args(argv)
    cut = a.leakage_cutoff
    if cut is not None and cut.tzinfo is None:
        cut = cut.replace(tzinfo=dt.timezone.utc)
    return run(a.db, allow_dirty=a.allow_dirty, report=a.report, json_out=a.json, B=a.bootstrap, workers=a.workers,
               leakage_cutoff=cut, skip_leakage=a.skip_leakage, log=lambda *x: print(*x, flush=True))


if __name__ == "__main__":
    sys.exit(main())
