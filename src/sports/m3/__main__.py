"""CLI: python -m sports.m3 {dev,holdout} --db data/sports.duckdb ...

dev      development / validation on climate dates <= 2026-08-20 only (writes the frozen configuration)
holdout  the official evaluation of 2026-08-21..2026-12-18, exactly once, on a clean tree
render   re-render the markdown report from a holdout results JSON (never re-scores anything)
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    from sports.backtest import m3_run

    p = argparse.ArgumentParser(prog="python -m sports.m3", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev")
    d.add_argument("--db", default="data/sports.duckdb")
    d.add_argument("--json", default="data/m3_dev.json")
    d.add_argument("--frozen", default=str(m3_run.FROZEN_DEFAULT))
    d.add_argument("--bootstrap", type=int, default=1000)
    d.add_argument("--workers", type=int, default=4)
    h = sub.add_parser("holdout")
    h.add_argument("--db", default="data/sports.duckdb")
    h.add_argument("--frozen", default=str(m3_run.FROZEN_DEFAULT))
    h.add_argument("--report", default=None)
    h.add_argument("--json", default="data/m3_holdout.json")
    h.add_argument("--dev-json", default="data/m3_dev.json")
    h.add_argument("--ledger", default="data/holdout_ledger.json")
    h.add_argument("--bootstrap", type=int, default=2000)
    h.add_argument("--workers", type=int, default=4)
    r = sub.add_parser("render")
    r.add_argument("--json", default="data/m3_holdout.json")
    r.add_argument("--report", required=True)
    a = p.parse_args(argv)
    if a.cmd == "render":
        import json
        from pathlib import Path

        from sports.backtest.m3_report import render

        Path(a.report).write_text(render(json.loads(Path(a.json).read_text())))
        return 0
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    if a.cmd == "dev":
        m3_run.run_dev(a.db, json_out=a.json, frozen_out=a.frozen, B=a.bootstrap, workers=a.workers, log=log)
        return 0
    return m3_run.run_holdout(a.db, frozen_path=a.frozen, report=a.report, json_out=a.json, ledger_path=a.ledger,
                              dev_json=a.dev_json, B=a.bootstrap, workers=a.workers, log=log)


if __name__ == "__main__":
    sys.exit(main())
