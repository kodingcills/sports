"""Milestone-2 components on synthetic data: lags, NWP specs, chunking, parsers, arena models, Bar 2 engine."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from sports.backtest import arena_score, scorecard
from sports.backtest.arena import ArenaFolds
from sports.contracts import fees
from sports.contracts.metar import parse_metar_weather
from sports.contracts.schemas import M2_OBS_AVAILABILITY_LAG, OBS_AVAILABILITY_LAG, PUBLISH_LAG_SECONDS
from sports.ingest import noaa
from sports.ingest.iem import quarter_chunks
from sports.models.common import bracket_outcome, event_codes, simplex_normalize
from sports.models.stack import HybridStack, StackConfig

UTC = dt.timezone.utc


# --------------------------------------------------------------------------
# Step 1 contracts
# --------------------------------------------------------------------------
def test_observation_lags_milestone3_primary_and_milestone2_sensitivity():
    # Milestone 3: HFMETAR 25 min, above the 23.8-min worst first-seen IEM latency (SPEC 4.6)
    assert {k: int(v.total_seconds()) for k, v in OBS_AVAILABILITY_LAG.items()} == {
        "METAR": 1500, "SPECI": 1500, "HFMETAR": 1500}
    assert {k: int(v.total_seconds()) for k, v in M2_OBS_AVAILABILITY_LAG.items()} == {
        "METAR": 1500, "SPECI": 1500, "HFMETAR": 900}


def test_hrrr_specs_three_hourly_cycles_with_six_hour_prior_and_fxx_limits():
    day = dt.date(2026, 3, 10)
    specs = noaa.hrrr_specs(day)
    cycles = sorted({s.init_ts.hour for s in specs})
    assert cycles == [0, 3, 6, 9, 12, 15, 18, 21]
    for s in specs:
        assert s.init_ts + dt.timedelta(hours=s.fxx) >= dt.datetime.combine(day, dt.time(15), tzinfo=UTC)
        assert s.fxx <= (48 if s.init_ts.hour % 6 == 0 else 18)
    assert len(specs) == 68 and len({s.cache_key for s in specs}) == 68
    # every cycle that can be the latest at a decision time (10Z..00Z) has its 6-h-earlier cycle pulled
    for c in cycles:
        if c >= 6:
            assert c - 6 in cycles


def test_gefs_specs_mean_and_spread_tmax_windows_and_publish_lag():
    day = dt.date(2025, 7, 1)
    specs = noaa.gefs_specs(day)
    assert len(specs) == 16 and len({s.cache_key for s in specs}) == 16
    assert {s.member for s in specs} == {"mean", "spread"}
    ends = {s.init_ts + dt.timedelta(hours=s.fxx) for s in specs}
    assert ends == {dt.datetime(2025, 7, 1, 18, tzinfo=UTC), dt.datetime(2025, 7, 2, 0, tzinfo=UTC)}
    assert all("pgrb2sp25/ge" in s.s3_key for s in specs)
    d = {"values": {"TMAX": {"KNYC": 300.0}}, "last_modified": None}
    rows = noaa.rows_from_message(specs[0], d, ["KNYC"])
    assert rows[0].available_at_ts == rows[0].init_ts + dt.timedelta(seconds=PUBLISH_LAG_SECONDS["GEFS"])
    assert rows[0].member == specs[0].member


def test_quarter_chunks_partition_the_window():
    lo, hi = dt.date(2024, 12, 18), dt.date(2026, 12, 20)
    ch = quarter_chunks(lo, hi)
    assert ch[0][0] == lo and ch[-1][1] == hi
    assert all(a < b for a, b in ch) and all(ch[i][1] == ch[i + 1][0] for i in range(len(ch) - 1))
    assert all(a.day == 1 and a.month in (1, 4, 7, 10) for a, _ in ch[1:])


def test_metar_weather_parser():
    w = parse_metar_weather("KMDW 141855Z AUTO 25009KT 10SM CLR 09/M03 A3020 RMK T00901031 MADISHF")
    assert (w.wind_dir_deg, w.wind_speed_kt, w.sky_cover, w.dewpoint_tenth_c) == (250.0, 9.0, 0.0, -31)
    w = parse_metar_weather("KNYC 101851Z VRB04G18KT 10SM FEW040 BKN250 M02/M08 A3011 RMK AO2 T10171083")
    assert w.wind_dir_deg is None and w.wind_gust_kt == 18.0 and w.sky_cover == 0.75 and w.dewpoint_tenth_c == -83
    w = parse_metar_weather("KMIA 101853Z 00000KT 10SM SCT025 OVC100 27/22 A3001 RMK AO2")
    assert w.wind_speed_kt == 0.0 and w.wind_dir_deg is None and w.sky_cover == 1.0 and w.dewpoint_tenth_c == 220


# --------------------------------------------------------------------------
# helpers / folds
# --------------------------------------------------------------------------
def test_simplex_normalize_and_bracket_outcome():
    df = pd.DataFrame({"event_ticker": ["A", "A", "B", "B", "B"], "as_of_ts": [1] * 5})
    c = event_codes(df)
    p = simplex_normalize(np.array([0.2, 0.6, 1.0, 1.0, np.nan]), c)
    assert np.allclose(p[:2], [0.25, 0.75]) and np.isnan(p[2:]).all()
    y = bracket_outcome(pd.Series([50.0, 50.0, np.nan]), pd.Series([None, 50, 48], dtype="Int64"),
                        pd.Series([49, 51, None], dtype="Int64"))
    assert y.iloc[0] == 0 and y.iloc[1] == 1 and np.isnan(y.iloc[2])


def test_simplex_normalize_non_finite_inputs_give_a_nan_event():
    """Regression: +inf used to come out as an `inf` probability next to denormals, and finite inputs whose
    total overflows as silent zeros. Both events now have no normalisation (NaN); finite events are unchanged."""
    c = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    p = simplex_normalize(np.array([0.2, np.inf, 0.3, 0.5, 0.5, 1e308, 1e308, 0.5]), c)
    assert np.isnan(p[:3]).all() and np.isnan(p[5:]).all()
    assert np.array_equal(p[3:5], [0.5, 0.5])
    q = np.array([0.1, 0.7, 0.0, -1.0, 2e-7])
    assert np.array_equal(simplex_normalize(q, np.zeros(5, dtype=int)),
                          np.maximum(q, 1e-6) / np.maximum(q, 1e-6).sum())  # -inf..0 floored as before


def test_arena_fold_grid_is_contiguous_and_stack_is_aligned():
    f = ArenaFolds(dt.date(2025, 12, 19), dt.date(2026, 12, 18), warmup_days=60, meta_warmup_days=42)
    b = f.blocks()
    assert b[0][0] == f.base_start and b[-1][1] == f.end
    assert all((b[i + 1][0] - b[i][1]).days == 1 for i in range(len(b) - 1))
    assert f.stack_start in [s for s, _ in b]
    assert f.blocks(until=f.stack_start)[-1][1] == f.stack_start


# --------------------------------------------------------------------------
# hybrid stack
# --------------------------------------------------------------------------
def _stack_frame(n_events=600, seed=0, k=6):
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_events):
        logits = rng.normal(0, 1.5, k)
        truth = np.exp(logits) / np.exp(logits).sum()
        win = rng.choice(k, p=truth)
        mk = truth ** 0.7 / (truth ** 0.7).sum()  # under-confident market
        good = truth  # a model that knows the truth
        noise = rng.dirichlet(np.ones(k))
        for i in range(k):
            rows.append({"event_ticker": f"E{e}", "as_of_ts": 0, "local_hour": [6, 10, 14, 17][e % 4],
                         "y": float(i == win), "p_market": mk[i], "p_good": good[i], "p_noise": noise[i]})
    return pd.DataFrame(rows)


def test_hybrid_stack_learns_weights_and_outputs_a_simplex():
    tr, te = _stack_frame(seed=1), _stack_frame(seed=2)
    st = HybridStack(["p_market", "p_good", "p_noise"], StackConfig(ridge=1e-4)).fit(tr)
    w = st.weights()
    assert all(abs(v["p_noise"]) < 0.25 for v in w.values())
    p = st.predict(te)
    s = pd.Series(p).groupby(te["event_ticker"]).sum()
    assert np.allclose(s, 1.0)

    def ll(q):
        return -np.mean(np.log(q[te["y"].to_numpy() == 1]))

    assert ll(p) < ll(te["p_market"].to_numpy())
    small = HybridStack(["p_market", "p_good"], StackConfig(min_events=10_000)).fit(tr)
    assert not small.fitted and np.allclose(small.predict(te), te["p_market"].to_numpy())


# --------------------------------------------------------------------------
# Bar 2 engine (exact money)
# --------------------------------------------------------------------------
def _bar2_frame():
    rows = []
    rng = np.random.default_rng(5)
    for d in range(8):
        day = (dt.date(2026, 6, 1) + dt.timedelta(days=d)).isoformat()
        for h in (6, 10, 14, 17):
            for i in range(4):
                bid = Decimal(int(rng.integers(1, 90))) / 100
                ask = min(bid + Decimal(int(rng.integers(1, 8))) / 100, Decimal("0.99"))
                if i == 3 and h == 6:
                    bid = Decimal("0.0000")  # one-sided
                rows.append({"snapshot_id": f"{day}-{h}-{i}", "climate_date": day, "event_ticker": f"E{day}",
                             "as_of_ts": h, "local_hour": h, "station_id": "KNYC", "y": int(i == d % 4),
                             "yes_bid_str": f"{bid:.4f}", "yes_ask_str": f"{ask:.4f}", "quote_fresh": True,
                             "p": float(rng.uniform(0, 1))})
    return pd.DataFrame(rows)


def test_selective_flat_matches_milestone1_trade_simulator_on_two_sided_rows():
    f = _bar2_frame()
    t = arena_score.trade_table(f)
    fee = arena_score._FeeTable(fees.CENT)
    for th in (0.02, 0.05, 0.10):
        mine = arena_score.selective_trades(t, f["p"].to_numpy(), arena_score.SelectiveConfig(th, None, None, "flat"),
                                            fee)
        ref = scorecard.simulate_trades(f[t["two_sided"].to_numpy()], "p", th)
        assert len(mine) == len(ref) > 0
        assert Decimal(int(mine["net_u"].sum())) / arena_score.U == sum(ref["net"], Decimal(0))
        assert Decimal(int(mine["fee_u"].sum())) / arena_score.U == sum(ref["fee"], Decimal(0))


def test_kelly_sizing_respects_the_event_cap_and_exact_fees():
    f = _bar2_frame()
    t = arena_score.trade_table(f)
    cfg = arena_score.SelectiveConfig(0.02, None, None, "kelly", event_cap=5)
    tr = arena_score.selective_trades(t, f["p"].to_numpy(), cfg, arena_score._FeeTable(fees.CENT))
    assert len(tr) > 0 and (tr["contracts"] >= 1).all()
    per_event = tr.assign(e=tr["snapshot_id"].str.rsplit("-", n=1).str[0]).groupby("e")["cost_u"].sum()
    assert (per_event <= 5 * arena_score.U).all()
    for r in tr.itertuples():
        want = fees.taker_fee(Decimal(int(r.fill_u)) / arena_score.U, int(r.contracts))
        assert Decimal(int(r.fee_u)) / arena_score.U == want


def test_maker_midpoint_fill_has_no_fee_and_exact_midpoints():
    f = _bar2_frame()
    t = arena_score.trade_table(f)
    tr = arena_score.maker_trades(t, f["p"].to_numpy(), 0.05)
    assert len(tr) > 0 and (tr["fee_u"] == 0).all()
    two = t.set_index("snapshot_id").loc[tr["snapshot_id"]]
    mid_u = (two["bid_u"].to_numpy() + two["ask_u"].to_numpy()) // 2
    assert ((two["bid_u"] + two["ask_u"]) % 2 == 0).all()  # midpoints are exact in half-centicents
    want = np.where(tr["side"].to_numpy() == 1, mid_u, arena_score.U - mid_u)
    assert np.array_equal(tr["fill_u"].to_numpy(), want)


# --------------------------------------------------------------------------
# learned models on a synthetic market-level frame
# --------------------------------------------------------------------------
def _model_frame(n_days=40, seed=0):
    from sports.features.store import BRACKET_FEATURES, BRACKET_MARKET_FEATURES, EVENT_FEATURES, MARKET_EVENT_FEATURES

    rng = np.random.default_rng(seed)
    cols = EVENT_FEATURES + MARKET_EVENT_FEATURES + BRACKET_FEATURES + BRACKET_MARKET_FEATURES
    rows = []
    for d in range(n_days):
        day = dt.date(2026, 1, 1) + dt.timedelta(days=d)
        for stn in ("KNYC", "KMDW"):
            truth = 50 + 10 * np.sin(d / 7) + rng.normal(0, 2)
            label = float(np.floor(truth + 0.5))
            for h in (6, 14):
                lo = [None, 44, 46, 48, 50, 52]
                hi = [43, 45, 47, 49, 51, None]
                centre = np.array([42.0, 44.5, 46.5, 48.5, 50.5, 53.0]) + (truth - 48)
                pm = np.exp(-0.5 * ((centre - truth) / 2.0) ** 2) + 0.02
                pm = pm / pm.sum()
                for i in range(6):
                    r = {c: float(rng.normal()) for c in cols}
                    r.update({"snapshot_id": f"{day}{stn}{h}{i}", "event_ticker": f"{stn}{day}", "as_of_ts": h,
                              "climate_date": day, "station_id": stn, "local_hour": h, "bracket_lo": lo[i],
                              "bracket_hi": hi[i], "p_market": pm[i], "bracket_rank": float(i + 1),
                              "running_max_f": truth - 5.0, "nwp_mean_f": truth + rng.normal(0, 1),
                              "y": float((lo[i] is None or label >= lo[i]) and (hi[i] is None or label <= hi[i]))})
                    rows.append(r)
    df = pd.DataFrame(rows)
    df["bracket_lo"] = df["bracket_lo"].astype("Int64")
    df["bracket_hi"] = df["bracket_hi"].astype("Int64")
    return df[df.groupby(["event_ticker", "as_of_ts"])["y"].transform("sum") == 1].reset_index(drop=True)


@pytest.mark.parametrize("cls_name", ["LgbmDirect", "LgbmResidual", "CatBoostResidual"])
def test_gbm_models_are_deterministic_simplex_forecasts(cls_name):
    from sports.models import gbm

    df = _model_frame()
    tr, te = df[df["climate_date"] < dt.date(2026, 2, 1)], df[df["climate_date"] >= dt.date(2026, 2, 1)]
    cfg = gbm.GbmConfig(max_rounds=200, early_stop=20)
    a = getattr(gbm, cls_name)(cfg).fit(tr).predict(te)
    b = getattr(gbm, cls_name)(cfg).fit(tr).predict(te)
    assert np.array_equal(a, b)
    s = pd.Series(a).groupby([te["event_ticker"].to_numpy(), te["as_of_ts"].to_numpy()]).sum()
    assert np.allclose(s, 1.0) and ((a > 0) & (a < 1)).all()


def test_mlx_net_runs_on_gpu_deterministically_and_outputs_a_simplex():
    import mlx.core as mx

    from sports.models.mlx_net import MlxConfig, MlxDistNet

    df = _model_frame()
    tr, te = df[df["climate_date"] < dt.date(2026, 2, 1)], df[df["climate_date"] >= dt.date(2026, 2, 1)]
    cfg = MlxConfig(max_epochs=4)
    m1 = MlxDistNet(cfg).fit(tr)
    assert mx.default_device() == mx.gpu
    a = m1.predict(te)
    b = MlxDistNet(cfg).fit(tr).predict(te)
    assert np.array_equal(a, b)
    s = pd.Series(a).groupby([te["event_ticker"].to_numpy(), te["as_of_ts"].to_numpy()]).sum()
    assert np.allclose(s, 1.0, atol=1e-5)
    assert 1 <= m1.epochs <= 4


def test_nbm_cache_entries_from_extract_version_1_are_reextracted(tmp_path):
    """Version-1 NBM point values (read before the alternative-row-scanning fix) must not be reused."""
    import json

    from sports.ingest.cities import CITIES
    from sports.ingest.http import CachedClient

    c = CachedClient(tmp_path, per_second=100)
    nbm = noaa.nbm_specs(dt.date(2026, 1, 5))[0]
    hrrr = noaa.hrrr_specs(dt.date(2026, 1, 5))[0]
    st = [x.station_id for x in CITIES.values()]
    for spec in (nbm, hrrr):
        vals = {n: {s: 280.0 for s in st} for n, *_ in spec.wanted}
        p = c.cache_path(spec.cache_key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"values": vals, "last_modified": None}))
    calls = []
    c.get = lambda *a, **k: calls.append(a) or b""  # an .idx miss -> recorded as missing, no network
    grid = noaa.GridIndex(list(CITIES.values()), tmp_path)
    assert noaa.extract_message(c, hrrr, grid, st) is not None and not calls  # HRRR v1 cache reused
    noaa.extract_message(c, nbm, grid, st)
    assert calls  # NBM v1 cache refetched
    assert noaa.EXTRACT_VERSION == 2 and "NBM_CORE" in noaa.REEXTRACT_V1_SOURCES


def test_null_strikes_are_derived_from_the_subtitle_and_cross_checked_with_the_ticker():
    from sports.contracts.schemas import KalshiMarket
    from sports.ingest.kalshi import market_row, strike_from_subtitle

    assert strike_from_subtitle("KXHIGHAUS-25FEB09-B70.5", "70° to 71°") == ("between", 70.0, 71.0)
    assert strike_from_subtitle("KXHIGHAUS-25FEB03-T83", "84° or above") == ("greater", 83.0, None)
    assert strike_from_subtitle("KXHIGHAUS-25JAN28-T54", "53° or below") == ("less", None, 54.0)
    with pytest.raises(ValueError):
        strike_from_subtitle("KXHIGHAUS-25JAN28-T55", "53° or below")
    with pytest.raises(ValueError):
        strike_from_subtitle("KXHIGHAUS-25JAN28-B70.5", "seventy")
    m = market_row({"ticker": "KXHIGHAUS-25FEB03-T83", "event_ticker": "KXHIGHAUS-25FEB03", "strike_type": None,
                    "floor_strike": None, "cap_strike": None, "yes_sub_title": "84° or above", "result": "yes",
                    "close_time": "2025-02-04T05:59:00Z", "status": "finalized"}, "historical")
    assert isinstance(m, KalshiMarket) and m.reported_bracket() == (84, None)
