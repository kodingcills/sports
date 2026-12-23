"""Tests for the paper-only d0_00z_rev (h5_stack) engine on feat/d0-00z-rev-engine.

$0 BigQuery (client mocked), $0 capital, no network. Model equivalence uses a <= 2026-12-16 feature slice
built by the test session from the read-only research loader (sources end 2026-12-18; filtered <= 12-16).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

WT = Path(__file__).resolve().parents[1]
MAIN = Path("/Users/tofuinparis/Projects/sports")
ARTIFACT = MAIN / "data" / "frozen_d0_00z_rev_model"
CONFIG = WT / "configs" / "d0_00z_rev_taker_paper.json"
SLICE = Path(os.environ.get("D0REV_SLICE", "/tmp/d0rev/slice_le_1216.parquet"))
DEV_CUTOFF = dt.date(2026, 12, 16)

sys.path.insert(0, str(WT / "src"))

from sports.shadow import d0_rev_taker as T  # noqa: E402
from sports.shadow import wn3_bq_live as W  # noqa: E402


# ---------------------------------------------------------------------------------------------------
# BigQuery fetcher (mocked client, $0)
# ---------------------------------------------------------------------------------------------------

class FakeJob:
    def __init__(self, processed=0, billed=0, rows=None):
        self.total_bytes_processed = processed
        self.total_bytes_billed = billed
        self._rows = rows or []

    def result(self):
        return self._rows


class FakeBQClient:
    def __init__(self, dry_bytes=1_000_000_000, rows=None):
        self.calls = []
        self.dry_bytes = dry_bytes
        self.rows = rows or []

    def query(self, sql, job_config=None):
        self.calls.append((sql, dict(job_config)))
        if job_config["dry_run"]:
            return FakeJob(processed=self.dry_bytes)
        return FakeJob(billed=self.dry_bytes, rows=self.rows)


def fake_cfg(dry_run, maximum_bytes_billed=None):
    cfg = {"dry_run": dry_run, "use_query_cache": False}
    if maximum_bytes_billed is not None:
        cfg["maximum_bytes_billed"] = maximum_bytes_billed
    return cfg


def test_bq_sql_clustered_literal_or_no_join_no_cte():
    d = dt.date(2026, 12, 16)
    for run, init_lit, hours in (("d0_00z", "2026-12-16 00:00:00+00:00", "BETWEEN 4 AND 32"),
                                 ("dm1_17z", "2026-12-15 17:00:00+00:00", "BETWEEN 11 AND 40")):
        sql = W.build_clustered_sql([d], list(W.STATIONS), run)
        up = sql.upper()
        assert "JOIN" not in up
        assert "WITH " not in up
        assert sql.count("ST_DWITHIN(geography, ST_GEOGPOINT(") == 24
        assert sql.count(" OR ") == 23
        assert "), 4000)" in sql
        assert f"TIMESTAMP('{init_lit}')" in sql
        assert hours in sql
        assert "UNNEST(forecast)" in sql
    assert len(W.STATIONS) == 24


def test_bq_dry_run_first_and_maximum_bytes_billed(tmp_path):
    client = FakeBQClient(dry_bytes=2_000_000_000)
    f = W.WN3LiveFetcher(client, tmp_path, job_config_factory=fake_cfg)
    res = f.fetch_run(dt.date(2026, 12, 16), "d0_00z", ["KNYC", "KMDW"],
                      observed_arrival_utc=dt.datetime(2026, 12, 16, 8, 0, tzinfo=dt.timezone.utc))
    assert len(client.calls) == 2
    assert client.calls[0][1]["dry_run"] is True
    assert "maximum_bytes_billed" not in client.calls[0][1]
    billed_cfg = client.calls[1][1]
    assert billed_cfg["dry_run"] is False
    assert billed_cfg["maximum_bytes_billed"] == int(2_000_000_000 * 1.1) + 100_000_000
    assert res.maximum_bytes_billed == billed_cfg["maximum_bytes_billed"]
    assert res.from_cache is False
    # second call is served from the local cache: no further queries
    res2 = f.fetch_run(dt.date(2026, 12, 16), "d0_00z", ["KNYC", "KMDW"])
    assert res2.from_cache is True and len(client.calls) == 2


def test_bq_refuses_over_cap_and_unobserved_arrival(tmp_path):
    client = FakeBQClient(dry_bytes=50_000_000_000)
    f = W.WN3LiveFetcher(client, tmp_path, per_query_cap_bytes=20_000_000_000, job_config_factory=fake_cfg)
    with pytest.raises(W.BytesCapExceeded):
        f.fetch_run(dt.date(2026, 12, 16), "d0_00z", ["KNYC"],
                    observed_arrival_utc=dt.datetime(2026, 12, 16, 8, tzinfo=dt.timezone.utc))
    assert len(client.calls) == 1 and client.calls[0][1]["dry_run"] is True  # nothing billed
    client2 = FakeBQClient()
    f2 = W.WN3LiveFetcher(client2, tmp_path / "b", job_config_factory=fake_cfg)
    with pytest.raises(W.WN3NotArrived):
        f2.fetch_run(dt.date(2026, 12, 16), "d0_00z", ["KNYC"], observed_arrival_utc=None)
    assert client2.calls == []


def test_bq_real_job_config_carries_cap():
    bigquery = pytest.importorskip("google.cloud.bigquery")
    cfg = W._job_config(False, 123456789)
    assert isinstance(cfg, bigquery.QueryJobConfig)
    assert int(cfg.maximum_bytes_billed) == 123456789
    assert W._job_config(True).dry_run is True


def test_revision_features_match_research_definitions():
    d0 = pd.DataFrame({"station_id": ["KNYC"], "climate_date": ["2026-12-16"], "wn3_tmax_mean_f": [40.0],
                       "wn3_tmax_spread_f": [4.0], "wn3_tmax_upper_skew_f": [2.0], "wn3_tmax_lower_skew_f": [2.0],
                       "wn3_dtr_f": [10.0], "wn3_peak_hour_lst": [14]})
    dm1 = pd.DataFrame({"station_id": ["KNYC"], "climate_date": ["2026-12-16"], "wn3_tmax_mean_f": [38.5],
                        "wn3_tmax_spread_f": [5.0]})
    br = pd.DataFrame({"station_id": ["KNYC"] * 3, "climate_date": ["2026-12-16"] * 3,
                       "floor_strike": [np.nan, 39.0, 42.0], "cap_strike": [38.0, 40.0, np.nan],
                       "strike_type": ["less", "between", "greater"], "p_market": [0.3, 0.4, 0.3],
                       "nbm_tmax_f": [39.0] * 3, "hrrr_day_max_f": [39.5] * 3, "temp_now_f": [35.0] * 3,
                       "nbm_sd_f": [2.0] * 3})
    out = W.revision_features(d0, dm1, br)
    assert np.allclose(out["wn3_rev_mean"], 1.5)
    assert np.allclose(out["wn3_rev_spread"], -1.0)
    _, p0 = W.gaussian_bracket_prob([40.0] * 3, [4.0] * 3, br.floor_strike, br.cap_strike, br.strike_type)
    _, p1 = W.gaussian_bracket_prob([38.5] * 3, [5.0] * 3, br.floor_strike, br.cap_strike, br.strike_type)
    assert np.allclose(out["wn3_rev_prob"], p0 - p1)
    assert np.all(np.isfinite(out["wn3_rev_prob"]))


def test_arrival_gate():
    anchor = dt.datetime(2026, 12, 16, 11, 0, tzinfo=dt.timezone.utc)
    assert W.d0_usable_at_anchor(anchor - dt.timedelta(minutes=1), anchor)
    assert W.d0_usable_at_anchor(anchor, anchor)
    assert not W.d0_usable_at_anchor(anchor + dt.timedelta(minutes=1), anchor)
    assert not W.d0_usable_at_anchor(None, anchor)


# ---------------------------------------------------------------------------------------------------
# Morning-only gating
# ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("hour,mode,ok", [
    (6, "06h_10h", True), (10, "06h_10h", True), (14, "06h_10h", False), (17, "06h_10h", False),
    (6, "06h_only", True), (10, "06h_only", False), (14, "06h_only", False), (17, "06h_only", False),
    (0, "06h_10h", False), (12, "06h_10h", False),
])
def test_morning_only_gating(hour, mode, ok):
    assert T.entry_hour_allowed(hour, mode) is ok


def test_engine_rejects_afternoon_signals():
    cfg = T.load_policy_config(CONFIG)
    eng = T.D0RevPaperEngine(cfg)
    book = T.WSL2Book.from_ws("KXHIGHNY-X", {0.40: 100}, {0.55: 100})
    for h in (14, 17):
        order, reason = eng.on_signal("KXHIGHNY-X", "KNYC", "2026-12-23", h, 0.95, book)
        assert order is None and reason == "hour_blocked"
    order, reason = eng.on_signal("KXHIGHNY-X", "KNYC", "2026-12-23", 6, 0.95, book)
    assert reason == "paper_order" and order is not None and order.side == "yes"


# ---------------------------------------------------------------------------------------------------
# Book walk, sizing, caps
# ---------------------------------------------------------------------------------------------------

def test_book_walk_vwap_and_partial_fill():
    # NO bids at 0.60 (10), 0.58 (20), 0.55 (5) -> YES asks 0.40 (10), 0.42 (20), 0.45 (5)
    book = T.WSL2Book.from_ws("T", yes_bids={0.30: 50}, no_bids={0.60: 10, 0.58: 20, 0.55: 5})
    asks = book.asks_for("yes")
    assert asks == [(0.40, 10), (0.42, 20), (0.45, 5)]
    w = T.walk_book(asks, 20)
    assert w.filled == 20 and not w.partial
    assert w.cost == pytest.approx(10 * 0.40 + 10 * 0.42)
    assert w.vwap == pytest.approx(0.41)
    w2 = T.walk_book(asks, 100)
    assert w2.filled == 35 and w2.partial
    assert w2.vwap == pytest.approx((10 * 0.40 + 20 * 0.42 + 5 * 0.45) / 35)
    w3 = T.walk_book(asks, 30, limit=0.42)
    assert w3.filled == 30
    # NO side walks YES bids: asks 0.70 x 50
    assert book.asks_for("no") == [(pytest.approx(0.70), 50)]
    assert book.best_yes_bid() == 0.30 and book.best_yes_ask() == 0.40


def test_ws_delta_updates_book():
    book = T.WSL2Book.from_ws("T", [[40, 10]], {"60": 5})  # cents accepted
    assert book.yes_bids == {0.40: 10} and book.no_bids == {0.60: 5}
    book.apply_delta("yes", 0.40, -10)
    book.apply_delta("no", 0.58, 7)
    assert book.yes_bids == {} and book.no_bids[0.58] == 7


def _cfg(**kw):
    base = T.load_policy_config(CONFIG)
    return T.TakerPolicyConfig(**{**base.__dict__, **kw})


def test_three_cent_buffer_limits_tier():
    asks = [(0.40, 1000)]
    # pw - 3c = 0.47; 0.40 + fee(0.40)=0.02 -> 0.42 <= 0.47 -> full depth but capped at 200
    assert T.tier_nmax(asks, 0.50, 0.03) == 200
    # pw - 3c = 0.41 < 0.42 -> nothing
    assert T.tier_nmax(asks, 0.44, 0.03) == 0
    # float guard: 0.40 + 0.02 == 0.42000000000000004 must still count as <= 0.44 - 0.02
    assert T.tier_nmax(asks, 0.44, 0.02) == 200
    assert T.tier_nmax(asks, 0.45, 0.03) == 200
    # ladder: marginal worsens with depth
    ladder = [(0.40, 30), (0.44, 100), (0.50, 100)]
    # 0.44 + fee(0.44)=0.02 -> 0.46; pw-buf = 0.47 ok; 0.50+0.02=0.52 > 0.47
    assert T.tier_nmax(ladder, 0.50, 0.03) == 130


def test_quarter_kelly_and_caps():
    cfg = _cfg()
    # deep flat book, big edge -> Kelly binds? compute expected
    book = T.WSL2Book.from_ws("T", yes_bids={0.38: 5000}, no_bids={0.60: 5000})  # yes ask 0.40, mid 0.39
    cand = T.evaluate_candidate(0.70, book, cfg, 6)
    assert cand.qualifies and cand.side == "yes"
    led = T.DayLedger(cfg.bankroll_usd, cfg.city_cap_frac, cfg.day_cap_frac)
    o = T.size_and_walk("T", "KNYC", "2026-12-23", cand, book, led, cfg)
    c1 = 0.40 + T.kalshi_taker_fee_1lot(0.40)
    f = (0.70 - c1) / (1 - c1)
    k_stake = 0.25 * f * 5000
    # quarter-Kelly wants ~$603 here, so the 5% city cap ($250) binds
    assert k_stake > 0.05 * 5000
    assert o.budget_usd == pytest.approx(0.05 * 5000)
    unit = 0.40 + T.kalshi_taker_fee_1lot(0.40)
    assert o.requested == min(200, int(np.floor(k_stake / unit + 1e-9)))
    assert o.stake_usd <= k_stake + 1e-9

    # city cap binds when Kelly is huge and the city already used most of its 5%
    led2 = T.DayLedger(5000.0, 0.05, 0.25)
    led2.deploy("KNYC", 0.05 * 5000 - 10.0)  # $10 left in city
    o2 = T.size_and_walk("T2", "KNYC", "2026-12-23", cand, book, led2, cfg)
    assert o2.budget_usd == pytest.approx(10.0)
    assert o2.stake_usd <= 10.0 + 1e-9
    assert led2.deployed_city["KNYC"] <= 0.05 * 5000 + 1e-9

    # day cap binds: 25% of 5000 = 1250
    led3 = T.DayLedger(5000.0, 0.05, 0.25)
    led3.deployed_day = 1245.0
    o3 = T.size_and_walk("T3", "KBOS", "2026-12-23", cand, book, led3, cfg)
    assert o3.budget_usd == pytest.approx(5.0)
    assert led3.deployed_day <= 1250.0 + 1e-9

    # exhausted caps -> no order
    led4 = T.DayLedger(5000.0, 0.05, 0.25)
    led4.deployed_day = 1250.0
    assert T.size_and_walk("T4", "KBOS", "2026-12-23", cand, book, led4, cfg) is None


def test_engine_city_and_day_caps_across_orders():
    cfg = _cfg()
    eng = T.D0RevPaperEngine(cfg)
    total = 0.0
    per_city = {}
    for i in range(40):
        stn = cfg.stations[i % 24]
        book = T.WSL2Book.from_ws(f"M{i}", yes_bids={0.48: 5000}, no_bids={0.50: 5000})
        o, _ = eng.on_signal(f"M{i}", stn, "2026-12-23", 10, 0.99, book)
        if o is not None:
            total += o.stake_usd
            per_city[stn] = per_city.get(stn, 0.0) + o.stake_usd
    assert total <= 0.25 * 5000 + 1e-6
    assert all(v <= 0.05 * 5000 + 1e-6 for v in per_city.values())
    assert total > 0


def test_first_qualifying_signal_per_market():
    cfg = _cfg()
    eng = T.D0RevPaperEngine(cfg)
    book = T.WSL2Book.from_ws("M", yes_bids={0.40: 500}, no_bids={0.55: 500})
    o1, r1 = eng.on_signal("M", "KNYC", "2026-12-23", 6, 0.80, book)
    o2, r2 = eng.on_signal("M", "KNYC", "2026-12-23", 10, 0.80, book)
    assert o1 is not None and r1 == "paper_order"
    assert o2 is None and r2 == "already_traded_market"


def test_ioc_partial_fill_recorded():
    cfg = _cfg()
    # thin book: only 3 contracts at the touch, then nothing
    book = T.WSL2Book.from_ws("M", yes_bids={0.38: 3}, no_bids={0.60: 3})
    cand = T.evaluate_candidate(0.70, book, cfg, 6)
    led = T.DayLedger(5000.0, 0.05, 0.25)
    o = T.size_and_walk("M", "KNYC", "2026-12-23", cand, book, led, cfg)
    assert o.requested == 3 and o.filled == 3 and o.time_in_force == "IOC"
    assert o.vwap == pytest.approx(0.40)


# ---------------------------------------------------------------------------------------------------
# Adaptive REST pacing
# ---------------------------------------------------------------------------------------------------

class FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def test_rate_limiter_4rps_and_429_backoff():
    clk = FakeClock()
    rl = T.AdaptiveRateLimiter(4.0, 120.0, clock=clk, sleep=clk.sleep)
    stamps = []
    for _ in range(9):
        rl.acquire()
        stamps.append(clk.t)
    gaps = np.diff(stamps)
    assert np.allclose(gaps, 0.25)
    rl.on_429()
    assert rl.in_backoff() and rl.current_gap() == pytest.approx(0.5)
    stamps = []
    for _ in range(5):
        rl.acquire()
        stamps.append(clk.t)
    assert np.allclose(np.diff(stamps), 0.5)  # half pace
    clk.t += 120.0
    assert not rl.in_backoff() and rl.current_gap() == pytest.approx(0.25)
    with pytest.raises(ValueError):
        T.AdaptiveRateLimiter(6.0)


def test_rate_limiter_backoff_restarts_on_repeat_429():
    clk = FakeClock()
    rl = T.AdaptiveRateLimiter(clock=clk, sleep=clk.sleep)
    rl.on_429()
    clk.t += 100
    rl.on_429()
    clk.t += 100
    assert rl.in_backoff()
    clk.t += 21
    assert not rl.in_backoff()


# ---------------------------------------------------------------------------------------------------
# paper_only hard guard
# ---------------------------------------------------------------------------------------------------

def test_paper_only_guard(tmp_path):
    cfg = T.load_policy_config(CONFIG)
    assert cfg.paper_only is True
    with pytest.raises(T.LiveExecutionRefused):
        T.D0RevPaperEngine(cfg, paper_only=False)
    with pytest.raises(T.LiveExecutionRefused):
        T.D0RevPaperEngine(_cfg(paper_only=False))
    eng = T.D0RevPaperEngine(cfg)
    with pytest.raises(T.LiveExecutionRefused):
        eng.submit_live("anything")
    book = T.WSL2Book.from_ws("M", yes_bids={0.40: 500}, no_bids={0.55: 500})
    o, _ = eng.on_signal("M", "KNYC", "2026-12-23", 6, 0.80, book)
    assert o.paper_only is True
    with pytest.raises(T.LiveExecutionRefused):
        eng.execute(o, live=True)
    bad = json.loads(CONFIG.read_text())
    bad["paper_only"] = False
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(T.LiveExecutionRefused):
        T.load_policy_config(p)
    # no order-entry surface in the module
    src = Path(T.__file__).read_text()
    for needle in ("/portfolio/orders", "requests.post", "sign(", "private_key"):
        assert needle not in src


def test_config_preregistered_values():
    d = json.loads(CONFIG.read_text())
    assert d["paper_only"] is True
    assert len(d["universe"]["stations"]) == 24
    p = d["policy"]
    assert p["entry_local_hours"] == [6, 10] and p["blocked_entry_local_hours"] == [14, 17]
    assert p["edge_tier"] == 0.08 and p["buffer"] == 0.03 and p["kelly_fraction"] == 0.25
    assert p["city_cap_frac"] == 0.05 and p["day_cap_frac"] == 0.25 and p["bankroll_usd"] == 5000.0


# ---------------------------------------------------------------------------------------------------
# Self-contained model equivalence
# ---------------------------------------------------------------------------------------------------

def _ensure_slice() -> Path:
    if SLICE.exists():
        return SLICE
    SLICE.parent.mkdir(parents=True, exist_ok=True)
    code = f"""
import datetime as dt, sys
sys.path.insert(0, {str(MAIN / 'research')!r})
import pandas as pd
import train_wn3_d0_00z as T
T.G.register_feature_sets(); T.S2B.register_feature_sets(); T.register_rev_feature_set()
df, _ = T.load_unified_with_d0_00z_and_rev()
df['climate_date'] = pd.to_datetime(df['climate_date']).dt.date
s = df[(df['climate_date'] >= dt.date(2026, 12, 10)) & (df['climate_date'] <= dt.date(2026, 12, 16))].copy()
s.to_parquet({str(SLICE)!r})
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(MAIN), capture_output=True)
    return SLICE


@pytest.fixture(scope="module")
def slice_df():
    if not ARTIFACT.exists():
        pytest.skip("frozen artifact not present")
    df = pd.read_parquet(_ensure_slice())
    df["climate_date"] = pd.to_datetime(df["climate_date"]).dt.date
    assert df["climate_date"].max() <= DEV_CUTOFF, "holdout guard"
    return df


def test_self_contained_model_matches_reference(slice_df, tmp_path):
    from sports.shadow import d0_rev_model as M

    assert "diag-place" not in str(Path(M.__file__))
    assert not any("diag-place" in p for p in sys.path)
    new = M.predict_frozen_d0_rev(slice_df, ARTIFACT)
    ref_path = tmp_path / "ref.parquet"
    code = f"""
import sys
sys.path.insert(0, {str(MAIN / 'research')!r})
import pandas as pd
import infer_frozen_d0_rev as INF
df = pd.read_parquet({str(SLICE)!r})
INF.predict_frozen_d0_rev(df, {str(ARTIFACT)!r}).to_parquet({str(ref_path)!r})
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(MAIN), capture_output=True)
    ref = pd.read_parquet(ref_path)
    assert len(slice_df) > 1000
    for c in ["p_emos_plus", "p_lgbm_residual", "p_catboost_residual", "p_mlx_dist_net", "p_hurdle_bqn_raw",
              "p_hurdle_bqn", "p_h5_stack"]:
        a, b = ref[c].to_numpy(float), new[c].to_numpy(float)
        assert int((np.isfinite(a) != np.isfinite(b)).sum()) == 0, c
        both = np.isfinite(a) & np.isfinite(b)
        assert float(np.max(np.abs(a[both] - b[both]))) <= 1e-12, c
    p = new["p_h5_stack"].to_numpy(float)
    assert np.all(np.isfinite(p))
    assert np.all((p > 0) & (p < 1))
    sums = new.assign(ev=slice_df["event_ticker"].astype(str) + "@" + slice_df["as_of_ts"].astype(str),
                      p=p).groupby("ev")["p"].sum()
    assert np.allclose(sums.to_numpy(), 1.0, atol=1e-9)
    assert not any(m.startswith("sports.models.") and "diag" in str(getattr(sys.modules[m], "__file__", ""))
                   for m in sys.modules)


def test_model_loader_checks_feature_hash(tmp_path):
    from sports.shadow import d0_rev_model as M

    assert M.feature_set_sha256(M.FEATURE_SET) == json.loads((ARTIFACT / "manifest.json").read_text())["feature_sha256"]
