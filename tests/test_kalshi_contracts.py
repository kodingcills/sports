"""Fee model, candle normalisation, ticker parsing, DDL + models, oracle gate, provenance.

Expected values come from the committed probe evidence under research/spikes/.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import re
import subprocess
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from sports.contracts import fees, oracle, schemas
from sports.contracts.leakage import (
    DirtyWorkingTreeError,
    compute_run_provenance,
    hash_dataset,
)
from sports.contracts.schemas import (
    AsosObservation,
    CliReport,
    KalshiCandle,
    KalshiMarket,
    NwpPointForecast,
    SettlementException,
    create_tables,
    insert_rows,
)

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "research/spikes/probe-1-kalshi/evidence"
P2 = ROOT / "research/spikes/probe-2-weather-archive/evidence"
UTC = dt.timezone.utc
SETTINGS = settings(max_examples=200, derandomize=True, deadline=None, database=None)


def utc(*a) -> dt.datetime:
    return dt.datetime(*a, tzinfo=UTC)


# --------------------------------------------------------------------------
# Fees
# --------------------------------------------------------------------------
def _schedule_table() -> list[tuple[Decimal, Decimal, Decimal, Decimal]]:
    text = (P1 / "kalshi-fee-schedule.txt").read_text()
    rows = []
    for line in text.splitlines():
        if line.startswith("Price of 1 contract Fee for 1 contract"):
            nums = [Decimal(x) for x in re.findall(r"\$(\d+\.\d{2})", line)]
            rows += [tuple(nums[i : i + 4]) for i in range(0, len(nums), 4)]
    return rows


def test_fee_schedule_table_is_reproduced_with_whole_cent_rounding():
    table = _schedule_table()
    assert len(table) == 21  # $0.01, $0.05 ... $0.95, $0.99
    for price, fee1, cost100, fee100 in table:
        assert cost100 == 100 * price
        assert fees.taker_fee(price, 1, unit=fees.CENT) == fee1
        assert fees.taker_fee(price, 100, unit=fees.CENT) == fee100


def test_default_unit_is_whole_cent_and_centicent_stays_explicit():
    # SPEC 4.5 (decided): default = whole cent, the schedule's example table.
    assert fees.DEFAULT_FEE_UNIT == fees.CENT
    assert fees.taker_fee(Decimal("0.50"), 1) == Decimal("0.02")
    assert fees.taker_fee(Decimal("0.01"), 1) == Decimal("0.01")  # 0.000693 rounded up to a cent
    assert fees.taker_fee(Decimal("0.05"), 100) == Decimal("0.34")
    assert fees.taker_fee("0.5", 100) == Decimal("1.75")
    # formula text: "rounds up such that the fee + positionCost is rounded to a centicent"
    assert fees.taker_fee(Decimal("0.50"), 1, unit=fees.CENTICENT) == Decimal("0.0175")
    assert fees.taker_fee(Decimal("0.01"), 1, unit=fees.CENTICENT) == Decimal("0.0007")
    assert fees.taker_fee(Decimal("0.05"), 100, unit=fees.CENTICENT) == Decimal("0.3325")
    # the whole-cent default never charges less than the centicent reading
    for c in range(0, 101):
        price = Decimal(c) / 100
        for n in (1, 7, 100):
            assert fees.taker_fee(price, n) >= fees.taker_fee(price, n, unit=fees.CENTICENT)


def test_fee_edges_and_zero_fees():
    for p in ("0", "1", "0.0000", "1.0000"):
        assert fees.taker_fee(p, 10) == 0
    assert fees.taker_fee("0.37", 0) == 0
    assert fees.maker_fee("0.50", 100) == 0  # maker multiplier default 0
    assert fees.maker_fee("0.50", 100, multiplier=1) == Decimal("0.44")
    assert fees.maker_fee("0.50", 100, multiplier=1, unit=fees.CENTICENT) == Decimal("0.4375")
    assert fees.SETTLEMENT_FEE == 0
    with pytest.raises(TypeError):
        fees.taker_fee(0.5, 1)  # floats refused
    for bad in ("-0.01", "1.01"):
        with pytest.raises(ValueError):
            fees.taker_fee(bad, 1)
    with pytest.raises(ValueError):
        fees.taker_fee("0.5", -1)


def test_every_high_series_is_quadratic_multiplier_one():
    ev = json.loads((P1 / "fee_evidence.json").read_text())
    assert ev["fee_changes_for_high_temp_series"] == []
    for series, f in ev["series_fee_fields"].items():
        assert f == {"fee_type": "quadratic", "fee_multiplier": 1}, series
        assert Decimal(f["fee_multiplier"]) == fees.TAKER_MULTIPLIER_WEATHER


@SETTINGS
@given(
    st.integers(0, 100).map(lambda c: Decimal(c) / 100),
    st.integers(1, 5000),
    st.sampled_from([fees.CENTICENT, fees.CENT]),
)
def test_fee_is_minimal_round_up_and_symmetric(price, contracts, unit):
    raw = Decimal("0.07") * contracts * price * (1 - price)
    fee = fees.taker_fee(price, contracts, unit=unit)
    assert fee >= raw and fee - raw < unit
    assert (fee / unit) == (fee / unit).to_integral_value()
    assert fee == fees.taker_fee(1 - price, contracts, unit=unit)
    assert fees.taker_fee(price, contracts + 1, unit=unit) >= fee


def test_spread_crossing_pnl():
    t = fees.taker_round_trip_to_settlement("yes", "0.30", "0.31", 10, outcome_yes=True)
    assert t.fill_price == Decimal("0.31") and t.cost == Decimal("3.10")
    assert t.fee == fees.taker_fee("0.31", 10) == Decimal("0.15")  # whole-cent default
    assert t.net == Decimal("10") - Decimal("3.10") - Decimal("0.15")
    tc = fees.taker_round_trip_to_settlement("yes", "0.30", "0.31", 10, outcome_yes=True, unit=fees.CENTICENT)
    assert tc.fee == Decimal("0.1498") and tc.net == Decimal("10") - Decimal("3.10") - Decimal("0.1498")
    n = fees.taker_round_trip_to_settlement("no", "0.30", "0.31", 10, outcome_yes=True)
    assert n.fill_price == Decimal("0.70") and n.payout == 0 and n.net == -(Decimal("7.00") + n.fee)
    # empty book side (candles carry yes_ask 1.0000 / yes_bid 0.0000)
    assert fees.taker_round_trip_to_settlement("yes", "0.00", "1.00", 1, outcome_yes=True) is None
    assert fees.taker_round_trip_to_settlement("no", "0.00", "1.00", 1, outcome_yes=False) is None
    with pytest.raises(ValueError, match="crossed"):
        fees.taker_round_trip_to_settlement("yes", "0.40", "0.39", 1, outcome_yes=True)


@SETTINGS
@given(st.integers(1, 98), st.integers(1, 98), st.booleans(), st.integers(1, 50))
def test_yes_and_no_legs_never_both_profit(bid_c, width_c, outcome, c):
    bid = Decimal(bid_c) / 100
    ask = min(bid + Decimal(width_c) / 100, Decimal("0.99"))
    y = fees.taker_round_trip_to_settlement("yes", bid, ask, c, outcome_yes=outcome)
    n = fees.taker_round_trip_to_settlement("no", bid, ask, c, outcome_yes=outcome)
    # buying both sides costs (ask - bid) + 1 per contract plus fees and pays exactly 1
    assert y.net + n.net == -(c * (ask - bid)) - y.fee - n.fee
    assert y.net + n.net <= 0


# --------------------------------------------------------------------------
# Candles
# --------------------------------------------------------------------------
CANDLE_FILES = sorted(P1.glob("candlesticks_*_*.json"))


def _load_candles(path: Path):
    tier = "historical" if "_historical_" in path.name else "live"
    ticker = re.match(r"candlesticks_(?:historical|live)_(.+)_(\d+)m\.json", path.name)
    body = json.loads(path.read_text())["response"]
    assert body["ticker"] == ticker.group(1)
    return tier, ticker.group(1), int(ticker.group(2)), body["candlesticks"]


@pytest.mark.parametrize("path", CANDLE_FILES, ids=lambda p: p.name)
def test_evidence_candles_normalize_and_load(path):
    tier, ticker, interval, raw = _load_candles(path)
    out = [fees.normalize_candle(c, ticker, interval) for c in raw]
    assert out and all(c.source_tier == tier for c in out)
    assert all(c.yes_bid_close is not None and c.yes_ask_close is not None for c in out)
    con = duckdb.connect()
    create_tables(con)
    insert_rows(con, "kalshi_candles", [KalshiCandle.from_normalized(c) for c in fees.dedupe_candles(out)])
    n, bad = con.execute(
        "SELECT count(*), count(*) FILTER (WHERE yes_bid_close > yes_ask_close) FROM kalshi_candles"
    ).fetchone()
    assert n == len(out) and bad == 0


def _as_live(raw: dict) -> dict:
    live = {"end_period_ts": raw["end_period_ts"], "volume_fp": raw["volume"], "open_interest_fp": raw["open_interest"]}
    for g in ("yes_bid", "yes_ask", "price"):
        live[g] = {k + "_dollars": v for k, v in raw[g].items()}
    return live


def test_tier_merge_dedupes_identical_and_refuses_conflicts():
    _, ticker, interval, raw = _load_candles(P1 / "candlesticks_historical_KXHIGHNY-26OCT22-B67.5_60m.json")
    hist = [fees.normalize_candle(c, ticker, interval) for c in raw]
    live = [fees.normalize_candle(_as_live(c), ticker, interval) for c in raw[-5:]]
    assert all(c.source_tier == "live" for c in live)
    merged = fees.dedupe_candles(live + hist)
    assert len(merged) == len(hist) and all(c.source_tier == "historical" for c in merged)
    assert [c.end_period_ts for c in merged] == sorted(c.end_period_ts for c in hist)
    bad = dict(_as_live(raw[-1]))
    bad["yes_bid"] = dict(bad["yes_bid"], close_dollars="0.0100")
    with pytest.raises(fees.CandleTierConflict):
        fees.dedupe_candles(hist + [fees.normalize_candle(bad, ticker, interval)])


def test_candle_shape_errors():
    _, ticker, _, raw = _load_candles(P1 / "candlesticks_live_KXHIGHNY-26DEC18-B44.5_60m.json")
    mixed = dict(raw[0], volume="1.00")
    with pytest.raises(ValueError, match="tier"):
        fees.normalize_candle(mixed, ticker, 60)
    wrong_keys = dict(raw[0], yes_bid={"close": "0.1"})
    with pytest.raises(ValueError, match="other tier"):
        fees.normalize_candle(wrong_keys, ticker, 60)
    with pytest.raises(ValueError):
        fees.normalize_candle(raw[0], ticker, 5)
    crossed = dict(raw[0], yes_bid=dict(raw[0]["yes_bid"], close_dollars="0.9000"))
    with pytest.raises(ValueError, match="yes_bid_close"):
        fees.normalize_candle(crossed, ticker, 60)


def test_market_tier_routing_uses_historical_cutoff():
    cutoff_doc = json.loads((P1 / "historical_cutoff.json").read_text())["response"]
    cutoff = dt.datetime.fromisoformat(cutoff_doc["market_settled_ts"].replace("Z", "+00:00"))
    assert cutoff == utc(2026, 10, 24)
    assert fees.route_market_tier(utc(2026, 10, 23, 11, 9), cutoff) == "historical"
    assert fees.route_market_tier(utc(2026, 10, 27), cutoff) == "live"  # KXHIGHLAX-26OCT22
    assert fees.route_market_tier(None, cutoff) == "live"


# --------------------------------------------------------------------------
# Tickers and climate date
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "ticker,series,event,date,legacy,strike",
    [
        ("KXHIGHNY-26OCT22-B67.5", "KXHIGHNY", "KXHIGHNY-26OCT22", dt.date(2026, 10, 22), False, "B67.5"),
        ("KXHIGHNY-26OCT22", "KXHIGHNY", "KXHIGHNY-26OCT22", dt.date(2026, 10, 22), False, None),
        ("KXHIGHTDC-26JUL04-T100", "KXHIGHTDC", "KXHIGHTDC-26JUL04", dt.date(2026, 7, 4), False, "T100"),
        ("HIGHNY-21AUG06-T86", "KXHIGHNY", "HIGHNY-21AUG06", dt.date(2021, 8, 6), True, "T86"),
        ("HIGHCHI-24APR20-B50.5", "KXHIGHCHI", "HIGHCHI-24APR20", dt.date(2024, 4, 20), True, "B50.5"),
        ("HIGHMIA--23MAY11-T89", "KXHIGHMIA", "HIGHMIA-23MAY11", dt.date(2023, 5, 11), True, "T89"),
        ("HIGHAUS-23MAY11", "KXHIGHAUS", "HIGHAUS-23MAY11", dt.date(2023, 5, 11), True, None),
    ],
)
def test_parse_ticker(ticker, series, event, date, legacy, strike):
    p = fees.parse_kalshi_ticker(ticker)
    assert (p.series_ticker, p.event_ticker, p.climate_date, p.is_legacy, p.strike_code) == (
        series, event, date, legacy, strike)


@pytest.mark.parametrize("bad", ["KXHIGHNY", "KXHIGHNY-26FOO22", "KXHIGHNY-26FEB30", "kxhighny-26OCT22", "KXHIGHNY-26OCT22-"])
def test_parse_ticker_rejects(bad):
    with pytest.raises(ValueError):
        fees.parse_kalshi_ticker(bad)


def test_parse_every_ticker_in_probe1_depth_table():
    with open(P1 / "candles_trades_depth.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 80
    for r in rows:
        ev, mk = fees.parse_kalshi_ticker(r["event"]), fees.parse_kalshi_ticker(r["market"])
        assert mk.event_ticker == ev.event_ticker == r["event"]
        assert ev.climate_date.isoformat() == r["event_date"]
        assert ev.series_ticker == r["series"]


def test_climate_date_is_not_the_close_time_date():
    doc = json.loads((P1 / "settled_market_live_KXHIGHNY-26DEC17.json").read_text())
    m = doc["markets"][0]
    close = dt.datetime.fromisoformat(m["close_time"].replace("Z", "+00:00"))
    assert close.date() == dt.date(2026, 12, 18)
    assert fees.parse_kalshi_ticker(m["event_ticker"]).climate_date == dt.date(2026, 12, 17)


# --------------------------------------------------------------------------
# Markets: models, strike semantics, settlement label
# --------------------------------------------------------------------------
def _market_model(m: dict, tier: str) -> KalshiMarket:
    def ts(v):
        return dt.datetime.fromisoformat(v.replace("Z", "+00:00")) if v else None

    ev = fees.parse_kalshi_ticker(m["event_ticker"])
    return KalshiMarket(
        ticker=m["ticker"], event_ticker=m["event_ticker"], series_ticker=ev.series_ticker,
        climate_date=ev.climate_date, strike_type=m.get("strike_type"),
        floor_strike=None if m.get("floor_strike") is None else float(m["floor_strike"]),
        cap_strike=None if m.get("cap_strike") is None else float(m["cap_strike"]),
        yes_sub_title=m.get("yes_sub_title"), result=m.get("result") or None,
        settlement_value_dollars=Decimal(m["settlement_value_dollars"]),
        expiration_value=m.get("expiration_value"), settlement_ts=ts(m.get("settlement_ts")),
        close_time=ts(m["close_time"]), rules_primary=m["rules_primary"], status=m["status"], source_tier=tier,
    )


def _subtitle_bracket(s: str):
    if m := re.fullmatch(r"(\d+)° to (\d+)°", s):
        return int(m[1]), int(m[2])
    if m := re.fullmatch(r"(\d+)° or above", s):
        return int(m[1]), None
    if m := re.fullmatch(r"(\d+)° or below", s):
        return None, int(m[1])
    raise AssertionError(s)


@pytest.mark.parametrize(
    "fname,tier,settled",
    [("settled_market_historical_KXHIGHNY-26OCT22.json", "historical", 67),
     ("settled_market_live_KXHIGHNY-26DEC17.json", "live", 44)],
)
def test_settled_markets_validate_and_brackets_match_subtitles(fname, tier, settled):
    markets = [_market_model(m, tier) for m in json.loads((P1 / fname).read_text())["markets"]]
    con = duckdb.connect()
    create_tables(con)
    insert_rows(con, "kalshi_markets", markets)
    winners = []
    for mk in markets:
        lo, hi = mk.reported_bracket()
        assert (lo, hi) == _subtitle_bracket(mk.yes_sub_title)
        contains = (lo is None or settled >= lo) and (hi is None or settled <= hi)
        assert contains == (mk.result == "yes")
        winners += [mk] if mk.result == "yes" else []
        assert int(Decimal(mk.expiration_value)) == settled
    assert len(winners) == 1 and winners[0].settlement_value_dollars == 1


def test_market_model_rejects_inconsistent_rows():
    m = json.loads((P1 / "settled_market_live_KXHIGHNY-26DEC17.json").read_text())["markets"][0]
    ok = _market_model(m, "live")
    with pytest.raises(ValidationError, match="climate_date"):
        KalshiMarket(**{**ok.model_dump(), "climate_date": dt.date(2026, 12, 18)})
    with pytest.raises(ValidationError, match="belong"):
        KalshiMarket(**{**ok.model_dump(), "ticker": "KXHIGHNY-26DEC18-B41.5"})
    with pytest.raises(ValidationError, match="between"):
        KalshiMarket(**{**ok.model_dump(), "cap_strike": None})
    with pytest.raises(ValidationError):
        KalshiMarket(**{**ok.model_dump(), "close_time": dt.datetime(2026, 12, 18, 4, 59)})  # naive


# --------------------------------------------------------------------------
# DDL and models
# --------------------------------------------------------------------------
def test_ddl_columns_match_models_and_is_idempotent():
    con = duckdb.connect()
    create_tables(con)
    create_tables(con)
    for table, model in schemas.TABLES.items():
        cols = [r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()]
        if model is not None:
            assert cols == list(model.model_fields), table
    for t in schemas.POINT_IN_TIME_TABLES:
        assert "available_at_ts" in [r[0] for r in con.execute(f"DESCRIBE {t}").fetchall()]
    rows = dict(con.execute("SELECT source, publish_lag_s FROM nwp_publish_lags").fetchall())
    assert rows == schemas.PUBLISH_LAG_SECONDS


def test_publish_lags_equal_probe2_recent_p99_plus_10_min():
    names = {"HRRR_sfc": "HRRR", "GEFS_0p25_members": "GEFS", "NBM_core_co": "NBM_CORE",
             "NBM_qmd_co": "NBM_QMD", "RRFS_3km_conus": "RRFS", "AIGFS_sfc": "AIGFS",
             "AIGEFS_sfc_members": "AIGEFS"}
    with open(P2 / "02_lastmodified_lag_summary.csv", newline="") as f:
        recent = [r for r in csv.DictReader(f) if r["period"].startswith("recent")]
    assert {names[r["product"]] for r in recent} == set(schemas.PUBLISH_LAG_SECONDS) - set(schemas.M3_GUIDANCE_SOURCES)
    for r in recent:
        src = names[r["product"]]
        assert schemas.PUBLISH_LAG_OBSERVED_P99_MIN[src] == float(r["p99"])
        assert float(r["p99_plus_10"]) == pytest.approx(float(r["p99"]) + 10, abs=1e-9)
        assert schemas.PUBLISH_LAG_SECONDS[src] == round(float(r["p99_plus_10"]) * 60)
    # the per-product constant covers every per-fxx max seen in the same window
    with open(P2 / "02_lastmodified_recent_by_fxx.csv", newline="") as f:
        for r in csv.DictReader(f):
            assert schemas.PUBLISH_LAG_SECONDS[names[r["product"]]] >= float(r["max"]) * 60


def test_guidance_publish_lags_follow_probe4_evidence():
    """Milestone 3: p99 + 10 min (raised to the observed max), rounded up to the minute; GFS MOS a bound."""
    import json
    import math

    ev = json.loads((P2.parents[1] / "probe-4-m3-guidance" / "evidence" / "summary.json").read_text())["lags"]
    for src in ("LAMP", "NBS", "NBE"):
        e = ev[src]
        assert schemas.PUBLISH_LAG_OBSERVED_P99_MIN[src] == pytest.approx(e["p99_min"], abs=0.05)
        want = math.ceil(max(e["p99_min"] + 10.0, e["max_min"]) - 1e-9) * 60
        assert schemas.PUBLISH_LAG_SECONDS[src] == want, src
        assert schemas.PUBLISH_LAG_SECONDS[src] >= e["max_min"] * 60
    assert math.isnan(schemas.PUBLISH_LAG_OBSERVED_P99_MIN["GFS_MOS"])  # unmeasured, never invented
    assert schemas.PUBLISH_LAG_SECONDS["GFS_MOS"] == 6 * 3600


def _nwp(**kw):
    init = utc(2026, 12, 15, 12)
    base = dict(source="HRRR", member="det", station_id="KNYC", init_ts=init, fxx=6,
                valid_ts=init + dt.timedelta(hours=6), var="TMP", level="2 m above ground",
                value=5.5, s3_key="hrrr.20261215/conus/hrrr.t12z.wrfsfcf06.grib2",
                publish_lag_s=6468, available_at_ts=init + dt.timedelta(seconds=6468))
    base.update(kw)
    return NwpPointForecast(**base)


def test_nwp_availability_is_init_plus_constant_never_last_modified():
    row = _nwp(s3_last_modified_ts=utc(2026, 12, 15, 13, 5))
    assert row.available_at_ts == utc(2026, 12, 15, 13, 47, 48)
    with pytest.raises(ValidationError, match="never S3 LastModified"):
        _nwp(available_at_ts=utc(2026, 12, 15, 13, 5))
    with pytest.raises(ValidationError, match="p99"):
        _nwp(publish_lag_s=3600, available_at_ts=utc(2026, 12, 15, 13))
    with pytest.raises(ValidationError, match="fxx"):
        _nwp(valid_ts=utc(2026, 12, 15, 19))
    with pytest.raises(ValidationError):
        _nwp(fxx="6")  # strict: no str -> int coercion
    con = duckdb.connect()
    create_tables(con)
    insert_rows(con, "nwp_point_forecasts", [row])
    with pytest.raises(duckdb.ConstraintException):
        con.execute("UPDATE nwp_point_forecasts SET available_at_ts = available_at_ts - INTERVAL 1 MINUTE")


def test_asos_rules_from_probe2():
    raw = "KMDW 100000Z AUTO 18006KT 10SM CLR 06/M02 A2994 RMK T00601020 MADISHF"
    t0 = utc(2026, 12, 10)
    ok = AsosObservation(station_id="KMDW", obs_ts=t0, report_kind="HFMETAR", raw_text=raw, tgroup_tenth_c=60,
                         body_whole_c=6, precision="TENTH_C", available_at_ts=t0 + dt.timedelta(minutes=30))
    with pytest.raises(ValidationError, match="no HFMETAR"):
        AsosObservation(**{**ok.model_dump(), "station_id": "KNYC"})
    with pytest.raises(ValidationError, match="tmpf"):
        AsosObservation(**{**ok.model_dump(), "iem_tmpf": 42.8})
    with pytest.raises(ValidationError, match="TENTH_C"):
        AsosObservation(**{**ok.model_dump(), "tgroup_tenth_c": None})
    with pytest.raises(ValidationError, match=">= obs_ts"):
        AsosObservation(**{**ok.model_dump(), "available_at_ts": t0 - dt.timedelta(seconds=1)})
    one_min = dict(station_id="KNYC", obs_ts=t0, report_kind="ASOS1MIN", whole_f=33, precision="WHOLE_F")
    AsosObservation(**one_min, available_at_ts=utc(2026, 12, 16))
    with pytest.raises(ValidationError, match="6 days"):
        AsosObservation(**one_min, available_at_ts=utc(2026, 12, 15, 23, 59))
    con = duckdb.connect()
    create_tables(con)
    insert_rows(con, "asos_observations", [ok])
    with pytest.raises(duckdb.ConstraintException):
        con.execute("UPDATE asos_observations SET iem_tmpf = 42.8")


def _cli(issued, maximum, summary=dt.date(2026, 12, 15), pil="CLIMIA", station="KMIA", off=-5, rank=1, prelim=None):
    text = f"{pil} {issued.isoformat()} MAXIMUM {maximum}"
    day_end = schemas.lst_day_bounds_utc(summary, off)[1]
    return CliReport(pil=pil, station_id=station, summary_date=summary, lst_utc_offset_h=off, issued_at_ts=issued,
                     is_preliminary=issued < day_end if prelim is None else prelim, is_corrected=False,
                     maximum_f=maximum, version_rank=rank, raw_text=text,
                     raw_text_sha256=hashlib.sha256(text.encode()).hexdigest(), available_at_ts=issued)


def test_cli_preliminary_rule_on_probe2_climia_duplicates():
    # CLIMIA 2026-12-15: prelims 21:24Z (83) and 21:57Z (79); finals 12-16 09:23Z (83) and 09:40Z (79)
    versions = [_cli(utc(2026, 12, 15, 21, 24), 83, rank=1), _cli(utc(2026, 12, 15, 21, 57), 79, rank=2),
                _cli(utc(2026, 12, 16, 9, 23), 83, rank=3), _cli(utc(2026, 12, 16, 9, 40), 79, rank=4)]
    assert [v.is_preliminary for v in versions] == [True, True, False, False]
    assert schemas.lst_day_bounds_utc(dt.date(2026, 12, 15), -5) == (utc(2026, 12, 15, 5), utc(2026, 12, 16, 5))
    first_final = min((v for v in versions if not v.is_preliminary), key=lambda v: v.issued_at_ts)
    assert first_final.maximum_f == 83  # probe 1: Kalshi settled 79 -> exceptions table
    with pytest.raises(ValidationError, match="is_preliminary"):
        _cli(utc(2026, 12, 16, 4, 59), 80, prelim=False)
    with pytest.raises(ValidationError, match="LST"):
        _cli(utc(2026, 12, 16, 9, 23), 83, off=-6)
    con = duckdb.connect()
    create_tables(con)
    insert_rows(con, "cli_reports", versions)
    with pytest.raises(duckdb.ConstraintException):
        con.execute("UPDATE cli_reports SET is_preliminary = NOT is_preliminary WHERE version_rank = 1")


def test_insert_rows_type_guard():
    con = duckdb.connect()
    create_tables(con)
    with pytest.raises(TypeError):
        insert_rows(con, "cli_reports", [_nwp()])


# --------------------------------------------------------------------------
# Oracle gate + exceptions table
# --------------------------------------------------------------------------
def _exception_rows():
    with open(P1 / "settlement_oracle_exceptions.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_exceptions_csv_matches_probe1_counts_and_loads():
    rows = _exception_rows()
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["oracle_status"]] = counts.get(r["oracle_status"], 0) + 1
    assert counts == {k: v for k, v in oracle.PROBE1_ORACLE_COUNTS.items() if k not in schemas.AUTO_PASS_STATUSES}
    models = []
    for r in rows:
        ev = r["expiration_values"].split("|")[0] if r["expiration_values"] else ""
        bracket = json.loads(r["winning_bracket"]) if r["winning_bracket"].startswith("[") else [None, None]
        models.append(SettlementException(
            event_ticker=r["event_ticker"], series_ticker=r["series"],
            climate_date=dt.date.fromisoformat(r["climate_date"]), oracle_status=r["oracle_status"],
            kalshi_settled_high=int(Decimal(ev)) if re.fullmatch(r"\d+(\.\d+)?", ev) else None,
            cli_first_final_high=int(r["cli_first_final_high"]) if r["cli_first_final_high"] else None,
            winning_bracket_lo=bracket[0], winning_bracket_hi=bracket[1],
            settlement_ts=dt.datetime.fromisoformat(r["settlement_ts_utc"].replace("Z", "+00:00")),
            note=r["oracle_status"],
        ))
    con = duckdb.connect()
    create_tables(con)
    assert insert_rows(con, "settlement_exceptions", models) == 34
    hou = con.execute("SELECT kalshi_settled_high, winning_bracket_lo, winning_bracket_hi "
                      "FROM settlement_exceptions WHERE event_ticker = 'KXHIGHTHOU-26DEC04'").fetchone()
    assert hou == (86, 85, 86)


def test_oracle_gate_on_probe1_counts():
    res = oracle.evaluate_oracle_gate(oracle.PROBE1_ORACLE_COUNTS, exceptions_recorded=len(_exception_rows()))
    assert (res.total, res.comparable, res.first_final_matches, res.pre_settlement_matches) == (9569, 9545, 9535, 9540)
    # probe 1 printed 99.90%; the exact first-final rate is below 0.999
    assert res.first_final_rate < oracle.ORACLE_GATE_THRESHOLD
    assert f"{float(res.first_final_rate):.2%}" == "99.90%"
    assert res.pre_settlement_rate >= oracle.ORACLE_GATE_THRESHOLD
    assert res.passed and res.exceptions_expected == 34
    missing = oracle.evaluate_oracle_gate(oracle.PROBE1_ORACLE_COUNTS, exceptions_recorded=33)
    assert not missing.passed
    worse = dict(oracle.PROBE1_ORACLE_COUNTS, MISMATCH_UNEXPLAINED=13)
    assert not oracle.evaluate_oracle_gate(worse, exceptions_recorded=44).passed
    with pytest.raises(ValidationError, match="auto-pass"):
        SettlementException(event_ticker="KXHIGHNY-26DEC17", series_ticker="KXHIGHNY",
                            climate_date=dt.date(2026, 12, 17), oracle_status="MATCH_FIRST_FINAL_CLI",
                            kalshi_settled_high=44, cli_first_final_high=44, winning_bracket_lo=43,
                            winning_bracket_hi=44, settlement_ts=None)


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------
def _git(repo: Path, *args: str) -> str:
    cmd = ["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
           "-c", "commit.gpgsign=false", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q")
    (r / "code.py").write_text("x = 1\n")
    (r / ".gitignore").write_text("ignored/\n")
    _git(r, "add", ".")
    _git(r, "commit", "-q", "-m", "init")
    return r


def test_provenance_is_deterministic_and_sensitive(repo, tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.parquet").write_bytes(b"\x00\x01")
    ds = hash_dataset(data)
    fold = {"train": ["2025-01-01", "2025-12-31"], "test": ["2026-01-01", "2026-06-30"]}
    cfg = {"model": "emos", "p_already_set": 0.0}
    a = compute_run_provenance(repo, dataset_sha256=ds, fold_spec=fold, config=cfg)
    b = compute_run_provenance(repo, dataset_sha256=ds, fold_spec=dict(reversed(list(fold.items()))), config=cfg)
    assert a == b and len(a.run_id) == 64
    assert a.git_sha == _git(repo, "rev-parse", "HEAD").strip()
    assert compute_run_provenance(repo, dataset_sha256=ds, fold_spec=fold, config={**cfg, "seed": 1}).run_id != a.run_id
    (data / "a.parquet").write_bytes(b"\x00\x02")
    assert hash_dataset(data) != ds
    (data / "a.parquet").rename(data / "b.parquet")
    assert hash_dataset(data) != ds
    (repo / "ignored").mkdir()
    (repo / "ignored" / "cache.bin").write_bytes(b"x")  # ignored files do not dirty the tree
    compute_run_provenance(repo, dataset_sha256=ds, fold_spec=fold, config=cfg)
    with pytest.raises(ValueError):
        compute_run_provenance(repo, dataset_sha256="abc", fold_spec=fold, config=cfg)
    with pytest.raises(ValueError):
        compute_run_provenance(repo, dataset_sha256=ds, fold_spec=fold, config={"x": float("nan")})


@pytest.mark.parametrize("change", ["modify", "stage", "untracked", "delete"])
def test_provenance_refuses_dirty_tree(repo, change):
    if change == "modify":
        (repo / "code.py").write_text("x = 2\n")
    elif change == "stage":
        (repo / "code.py").write_text("x = 3\n")
        _git(repo, "add", "code.py")
    elif change == "untracked":
        (repo / "new.py").write_text("")
    else:
        (repo / "code.py").unlink()
    with pytest.raises(DirtyWorkingTreeError):
        compute_run_provenance(repo, dataset_sha256="0" * 64, fold_spec={}, config={})
