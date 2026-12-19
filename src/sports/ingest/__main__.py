"""CLI: python -m sports.ingest --cities NY CHI MIA AUS DEN --start-date ... --end-date ... --db ..."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys

from .cities import M1_CITY_KEYS, resolve_cities
from .pipeline import run_ingest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sports.ingest", description=__doc__)
    p.add_argument("--cities", nargs="+", default=list(M1_CITY_KEYS),
                   help="city keys (NY CHI MIA AUS DEN), series, stations or CLI PILs")
    p.add_argument("--start-date", required=True, type=dt.date.fromisoformat)
    p.add_argument("--end-date", required=True, type=dt.date.fromisoformat)
    p.add_argument("--db", default="data/sports.duckdb")
    p.add_argument("--cache-dir", default=None, help="default: <db dir>/cache")
    p.add_argument("--refresh", action="store_true", help="ignore cached responses and refetch")
    p.add_argument("--skip-nwp", action="store_true")
    p.add_argument("--summary-json", default=None, help="write the ingest summary here")
    a = p.parse_args(argv)
    if a.end_date < a.start_date:
        p.error("--end-date is before --start-date")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    summary = run_ingest(resolve_cities(a.cities), a.start_date, a.end_date, a.db,
                         cache_dir=a.cache_dir, refresh=a.refresh, skip_nwp=a.skip_nwp)
    text = json.dumps(summary, indent=1, sort_keys=True, default=str)
    if a.summary_json:
        with open(a.summary_json, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
