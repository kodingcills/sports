"""Read-only WS book-feed PAPER runner for the frozen d0_00z_rev (h5_stack) champion.

PAPER ONLY. paper_only=True is hard-enforced; this module has no order-entry code and never imports one.

Flow at each station-local anchor (06h and 10h, station local clock):
  1. L2 books: read the ws_recorder raw tape (data/ws_l2_tape/<ET date>/raw_events.jsonl[.gz]) READ-ONLY and
     rebuild every book up to the anchor instant (snapshots + deltas, sequence-gap invalidation, reconnect
     resets). The recorder process is never touched.
  2. Features: d0_rev_features (M3 base rows from a point-in-time store + WeatherNext 3 d0 00Z / d-1 17Z).
  3. Model: d0_rev_model.predict_frozen_d0_rev -> p_h5_stack.
  4. Policy: d0_rev_taker.D0RevPaperEngine (edge-tiered IOC sweep of the displayed WS depth, paper fills).
  5. Structured decisions appended to a JSONL ledger.

Arrival gate (HOLDOUT_PREREG section 3): a station-day whose d0 00Z observed arrival is after the anchor, or
unknown, is skipped (no d-1 substitution).

Modes:
  --dry-run / --replay : offline. Features come from --features-parquet or from historical research stores
                         (--stores), WeatherNext from local parquet files, books from --tape files. No
                         BigQuery, no network, no daemon.
  --live-paper         : refused unless --enable-live-paper is also given; collects live inputs with GET-only
                         collectors and reads the recorder tape read-only. Still paper only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

from . import d0_rev_features as F
from .d0_rev_taker import (D0RevPaperEngine, LiveExecutionRefused, TakerPolicyConfig, WSL2Book,
                           load_policy_config)

UTC = dt.timezone.utc
MAIN_DATA = Path("/Users/tofuinparis/Projects/sports/data")
DEFAULT_ARTIFACT = MAIN_DATA / "frozen_d0_00z_rev_model"
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "d0_00z_rev_taker_paper.json"
DEV_END = dt.date(2026, 12, 18)

RESEARCH_STORES = {
    "dev5": Path("/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146/data/placetime/dev5/sports.duckdb"),
    "p13": Path("/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146/data/placetime/p13/sports.duckdb"),
    "phllax": Path("/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146/data/placetime/phllax/sports.duckdb"),
    "oos17": Path("/Users/tofuinparis/.t3/worktrees/sports/spatial-oos-17-cities-8a784f356ea3f0ee/data/spatial_oos17/sports_oos17.duckdb"),
}


# ---------------------------------------------------------------------------------------------------
# WS tape -> books (read-only)
# ---------------------------------------------------------------------------------------------------

def _open_text(path: Path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path, "rt")


def iter_tape(paths: Iterable[Path]) -> Iterator[dict]:
    """Yield recorder raw-tape lines ({recv_ts_ns, dir, msg}); tolerates a truncated trailing line."""
    for p in paths:
        with _open_text(Path(p)) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def _levels(msg: dict, fp_key: str, c_key: str) -> list[tuple[float, float]]:
    lv = msg.get(fp_key)
    if lv is None:
        lv = msg.get(fp_key.replace("_fp", ""))
    if lv is None and msg.get(c_key):
        return [(float(p) / 100.0, float(q)) for p, q in msg[c_key]]
    return [(float(p), float(q)) for p, q in (lv or [])]


@dataclass
class TapeBookState:
    """Books rebuilt from the recorder tape, mirroring ws_recorder.Book semantics."""
    books: dict[str, WSL2Book] = field(default_factory=dict)
    book_sids: set = field(default_factory=set)
    last_seq: dict = field(default_factory=dict)
    subscribed: set = field(default_factory=set)
    awaiting: set = field(default_factory=set)
    seq_gaps: int = 0
    connections: int = 0
    last_recv_ns: int | None = None
    n_lines: int = 0

    def apply(self, rec: dict) -> None:
        self.n_lines += 1
        if rec.get("recv_ts_ns") is not None:
            self.last_recv_ns = int(rec["recv_ts_ns"])
        d = rec.get("msg")
        if not isinstance(d, dict):
            return
        if rec.get("dir", "in") == "out":
            if d.get("cmd") == "subscribe":
                chans = (d.get("params") or {}).get("channels") or []
                if "orderbook_delta" in chans:  # new connection: recorder clears all books
                    self.books.clear()
                    self.last_seq.clear()
                    self.book_sids.clear()
                    self.awaiting.clear()
                    self.subscribed = set()
                    self.connections += 1
            return
        t = d.get("type")
        sid, seq = d.get("sid"), d.get("seq")
        if t == "subscribed":
            msg = d.get("msg") or {}
            if msg.get("channel") == "orderbook_delta":
                self.book_sids.add(msg.get("sid"))
            return
        if t == "ok" and sid is not None and isinstance(d.get("msg"), dict) and "market_tickers" in d["msg"]:
            self.subscribed = set(d["msg"].get("market_tickers") or [])
        gap = False
        if seq is not None and sid is not None:
            prev = self.last_seq.get(sid)
            if prev is not None and seq != prev + 1:
                self.seq_gaps += 1
                gap = True
            self.last_seq[sid] = seq
        if gap and sid in self.book_sids:
            targets = self.subscribed or set(self.books)
            self.awaiting |= set(targets)
            for tk in targets:
                if tk in self.books:
                    self.books[tk].valid = False
        if t == "orderbook_snapshot":
            msg = d.get("msg") or {}
            tk = msg.get("market_ticker")
            if not tk:
                return
            b = WSL2Book.from_ws(tk, _levels(msg, "yes_dollars_fp", "yes"), _levels(msg, "no_dollars_fp", "no"))
            self.books[tk] = b
            self.awaiting.discard(tk)
        elif t == "orderbook_delta":
            msg = d.get("msg") or {}
            tk = msg.get("market_ticker")
            b = self.books.get(tk)
            if tk in self.awaiting or b is None or not b.valid:
                return
            if "price_dollars" in msg:
                price = float(msg["price_dollars"])
            else:
                price = float(msg.get("price", 0)) / 100.0
            delta = float(msg.get("delta_fp", msg.get("delta", 0)))
            b.apply_delta("yes" if msg.get("side") == "yes" else "no", price, delta)

    def snapshot_books(self) -> dict[str, WSL2Book]:
        return {tk: WSL2Book(tk, dict(b.yes_bids), dict(b.no_bids), b.valid) for tk, b in self.books.items()}


class TapeReplayer:
    """Streams tape lines in time order; books_at(t) returns books as of the last line with recv <= t."""

    def __init__(self, paths: Iterable[Path]):
        self._it = iter_tape(paths)
        self.state = TapeBookState()
        self._next: dict | None = next(self._it, None)

    def advance_to(self, ts_utc: dt.datetime) -> None:
        cutoff = int(ts_utc.timestamp() * 1e9)
        while self._next is not None and int(self._next.get("recv_ts_ns", 0)) <= cutoff:
            self.state.apply(self._next)
            self._next = next(self._it, None)

    def books_at(self, ts_utc: dt.datetime) -> dict[str, WSL2Book]:
        self.advance_to(ts_utc)
        return self.state.snapshot_books()


# ---------------------------------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------------------------------

def _as_utc(ts) -> dt.datetime:
    t = pd.Timestamp(ts)
    t = t.tz_localize(UTC) if t.tzinfo is None else t.tz_convert(UTC)
    return t.to_pydatetime()


def _jsonable(v):
    if isinstance(v, (np.floating,)):
        v = float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, (dt.date, dt.datetime, pd.Timestamp)):
        return str(v)
    return v


class PaperRunner:
    def __init__(self, cfg: TakerPolicyConfig, *, artifact_dir: Path = DEFAULT_ARTIFACT, paper_only: bool = True,
                 bundle: dict | None = None):
        if paper_only is not True or cfg.paper_only is not True:
            raise LiveExecutionRefused("d0_00z_rev paper runner is paper-only")
        self.cfg = cfg.validate()
        self.paper_only = True
        self.engine = D0RevPaperEngine(cfg, paper_only=True)
        self.artifact_dir = Path(artifact_dir)
        self._bundle = bundle

    @property
    def bundle(self) -> dict:
        if self._bundle is None:
            from .d0_rev_model import load_frozen_d0_rev
            self._bundle = load_frozen_d0_rev(self.artifact_dir)
        return self._bundle

    def submit_live(self, *a, **k):
        raise LiveExecutionRefused("live order submission is not implemented; paper_only=True is enforced")

    def run(self, features: pd.DataFrame, tape: TapeReplayer | None, *, arrivals: dict | None = None,
            ledger_path: Path | None = None, mode: str = "dry_run", audit: dict | None = None) -> list[dict]:
        from .d0_rev_model import predict_frozen_d0_rev

        F.check_model_inputs(features)
        feats = features[features["local_hour"].isin(self.cfg.entry_hours)].copy()
        feats = feats.sort_values(["as_of_ts", "station_id", "event_ticker", "bracket_rank"],
                                  kind="mergesort").reset_index(drop=True)
        ledger: list[dict] = []
        if feats.empty:
            return ledger
        preds = predict_frozen_d0_rev(feats, bundle=self.bundle)
        feats["p_model"] = preds["p_h5_stack"].to_numpy()
        anchors = sorted({_as_utc(t) for t in feats["as_of_ts"]})
        books_by_anchor: dict[dt.datetime, dict[str, WSL2Book]] = {}
        for a in anchors:
            books_by_anchor[a] = tape.books_at(a) if tape is not None else {}
        for a in anchors:
            blk = feats[feats["as_of_ts"].map(_as_utc) == a]
            for r in blk.itertuples(index=False):
                stn, cdate = str(r.station_id), str(r.climate_date)
                rec = {"mode": mode, "paper_only": True, "climate_date": cdate, "station_id": stn,
                       "event_ticker": str(r.event_ticker), "market_ticker": str(r.market_ticker),
                       "as_of_utc": a.isoformat(), "local_hour": int(r.local_hour),
                       "p_model": _jsonable(float(r.p_model)), "feature_yes_bid": _jsonable(r.yes_bid),
                       "feature_yes_ask": _jsonable(r.yes_ask), "feature_p_market": _jsonable(r.p_market)}
                key = f"{stn}@{cdate}"
                if arrivals is not None:
                    arr = arrivals.get(key)
                    if arr is None or _as_utc(arr) > a:
                        rec.update(decision="skip", reason="d0_00z_not_observed_by_anchor",
                                   d0_arrival_utc=None if arr is None else str(arr))
                        ledger.append(rec)
                        continue
                book = books_by_anchor[a].get(str(r.market_ticker))
                if book is None:
                    rec.update(decision="skip", reason="no_ws_book")
                    ledger.append(rec)
                    continue
                rec.update(ws_yes_bid=_jsonable(book.best_yes_bid()), ws_yes_ask=_jsonable(book.best_yes_ask()),
                           ws_book_valid=bool(book.valid))
                if not np.isfinite(float(r.p_model)):
                    rec.update(decision="skip", reason="model_prob_missing")
                    ledger.append(rec)
                    continue
                order, reason = self.engine.on_signal(str(r.market_ticker), stn, cdate, int(r.local_hour),
                                                      float(r.p_model), book)
                if order is None:
                    rec.update(decision="no_trade", reason=reason)
                else:
                    rec.update(decision="paper_order", reason=reason, side=order.side, requested=order.requested,
                               filled=order.filled, vwap=_jsonable(order.vwap),
                               fee_per_contract=_jsonable(order.fee_per_contract),
                               stake_usd=_jsonable(order.stake_usd), limit_price=_jsonable(order.limit_price),
                               tier_nmax=order.tier_nmax, levels=[[p, q] for p, q in order.levels],
                               time_in_force=order.time_in_force)
                ledger.append(rec)
        if ledger_path is not None:
            ledger_path = Path(ledger_path)
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with open(ledger_path, "a") as fh:
                if audit is not None:
                    fh.write(json.dumps({"mode": mode, "paper_only": True, "record": "feature_audit", **audit},
                                        default=str) + "\n")
                for rec in ledger:
                    fh.write(json.dumps(rec, default=str) + "\n")
        return ledger


# ---------------------------------------------------------------------------------------------------
# Offline inputs
# ---------------------------------------------------------------------------------------------------

def load_features_from_stores(stores: dict[str, Path], climate_date: dt.date, d0_path: Path, dm1_path: Path,
                              local_hours=(6, 10)) -> tuple[pd.DataFrame, dict]:
    import duckdb

    parts, audits = [], {}
    d0 = pd.read_parquet(d0_path)
    dm1 = pd.read_parquet(dm1_path)
    for name, p in stores.items():
        con = duckdb.connect(str(p), read_only=True)
        try:
            base = F.build_base_rows(con)
        finally:
            con.close()
        base = base[(base["climate_date"] == climate_date) & base["local_hour"].isin(list(local_hours))]
        if len(base):
            parts.append(base)
        audits[name] = int(len(base))
    if not parts:
        return pd.DataFrame(), {"stores": audits}
    base = pd.concat(parts, ignore_index=True)
    out, audit = F.attach_wn3(base, d0, dm1)
    out = F.finalize_rows(out)
    audit["stores"] = audits
    audit["rows"] = int(len(out))
    return out, audit


def arrivals_from_backfill(d0_path: Path, climate_date: dt.date) -> dict:
    """Historical d0 00Z availability stamps from the local backfill (offline replay only)."""
    w = pd.read_parquet(d0_path)
    w["climate_date"] = pd.to_datetime(w["climate_date"]).dt.date
    w = w[w["climate_date"] == climate_date]
    return {f"{s}@{climate_date.isoformat()}": pd.Timestamp(a).isoformat()
            for s, a in zip(w["station_id"], w["wn3_available_utc"]) if pd.notna(a)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", "--replay", dest="dry_run", action="store_true")
    mode.add_argument("--live-paper", action="store_true")
    ap.add_argument("--enable-live-paper", action="store_true")
    ap.add_argument("--climate-date", required=True)
    ap.add_argument("--features-parquet", type=Path)
    ap.add_argument("--stores", default="dev5,p13,phllax,oos17")
    ap.add_argument("--wn3-d0", type=Path, default=MAIN_DATA / "wn3_24stn_d0_00z.parquet")
    ap.add_argument("--wn3-dm1", type=Path, default=MAIN_DATA / "wn3_24stn_d1.parquet")
    ap.add_argument("--tape", nargs="*", type=Path, default=[])
    ap.add_argument("--arrivals-json", type=Path, help="optional {station@date: observed arrival utc}")
    ap.add_argument("--no-arrival-gate", action="store_true")
    ap.add_argument("--ledger", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    ap.add_argument("--hour-mode", choices=["06h_10h", "06h_only"])
    ap.add_argument("--allow-holdout-dates", action="store_true",
                    help="dry-run only: permit climate dates after 2026-12-18 (not for model evaluation)")
    a = ap.parse_args(argv)

    cdate = dt.date.fromisoformat(a.climate_date)
    if a.live_paper:
        if not a.enable_live_paper:
            print("live-paper mode is disabled: pass --enable-live-paper after Gate 1 + holdout clear",
                  file=sys.stderr)
            return 2
        print("live-paper mode is not wired to a scheduler yet; use --dry-run", file=sys.stderr)
        return 2
    if cdate > DEV_END and not a.allow_holdout_dates:
        print(f"refusing climate_date {cdate} > {DEV_END} (locked holdout guard)", file=sys.stderr)
        return 2

    cfg = load_policy_config(a.config)
    if a.hour_mode:
        cfg = TakerPolicyConfig(**{**cfg.__dict__, "hour_mode": a.hour_mode}).validate()
    if a.features_parquet:
        feats = pd.read_parquet(a.features_parquet)
        feats["climate_date"] = pd.to_datetime(feats["climate_date"]).dt.date
        feats = feats[feats["climate_date"] == cdate]
        audit = {"source": str(a.features_parquet), "rows": int(len(feats))}
    else:
        stores = {k: RESEARCH_STORES[k] for k in a.stores.split(",") if k}
        feats, audit = load_features_from_stores(stores, cdate, a.wn3_d0, a.wn3_dm1)
    if feats.empty:
        print(json.dumps({"error": "no feature rows", "audit": audit}, default=str))
        return 1
    if pd.to_datetime(pd.Series(list(feats["climate_date"]))).dt.date.max() > DEV_END and not a.allow_holdout_dates:
        print("refusing features past the locked holdout guard", file=sys.stderr)
        return 2
    arrivals = None
    if not a.no_arrival_gate:
        arrivals = (json.loads(a.arrivals_json.read_text()) if a.arrivals_json
                    else arrivals_from_backfill(a.wn3_d0, cdate))
    tape = TapeReplayer(a.tape) if a.tape else None
    runner = PaperRunner(cfg, artifact_dir=a.artifact, paper_only=True)
    ledger = runner.run(feats, tape, arrivals=arrivals, ledger_path=a.ledger, mode="dry_run", audit=audit)
    summary = pd.Series([r["decision"] + ":" + r["reason"] for r in ledger]).value_counts().to_dict()
    orders = [r for r in ledger if r["decision"] == "paper_order"]
    print(json.dumps({"climate_date": cdate.isoformat(), "rows": len(ledger), "decisions": summary,
                      "paper_orders": len(orders),
                      "paper_stake_usd": round(sum(float(o["stake_usd"]) for o in orders), 2),
                      "paper_contracts_filled": int(sum(int(o["filled"]) for o in orders)),
                      "tape_lines": None if tape is None else tape.state.n_lines,
                      "tape_seq_gaps": None if tape is None else tape.state.seq_gaps,
                      "ledger": str(a.ledger), "feature_audit": audit}, default=str, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
