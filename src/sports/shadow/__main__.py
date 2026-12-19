"""CLI: python -m sports.shadow [--db data/shadow.duckdb] [--once | --interval 60 --max-cycles N]

Hard read-only paper trading: records live Kalshi L2 books, IEM observations with first-seen times,
guidance arrivals, model predictions and simulated taker / maker fills. It never places an order.
Optional authenticated WebSocket: set KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH (and install the
optional ``websockets`` and ``cryptography`` packages); otherwise public REST L2 polling is used.
"""

from __future__ import annotations

import argparse
import logging
import sys

from .daemon import DEFAULT_SERIES, run


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sports.shadow", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default="data/shadow.duckdb")
    p.add_argument("--once", action="store_true", help="run one cycle and exit")
    p.add_argument("--interval", type=float, default=60.0, help="seconds between cycles")
    p.add_argument("--max-cycles", type=int, default=None)
    p.add_argument("--series", nargs="+", default=list(DEFAULT_SERIES))
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return run(a.db, once=a.once, interval=a.interval, max_cycles=a.max_cycles, series=tuple(a.series))


if __name__ == "__main__":
    sys.exit(main())
