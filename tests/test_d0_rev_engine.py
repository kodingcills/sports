"""Tests for the paper-only d0_00z_rev (h5_stack) engine on feat/d0-00z-rev-engine.

$0 BigQuery (client mocked), $0 capital, no network. Model equivalence uses a <= 2026-12-16 feature slice
built by the test session from the read-only research loader (sources end 2026-12-18; filtered <= 12-16).
"""
from __future__ import annotations

import datetime as dt
import gzip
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



# ---------------------------------------------------------------------------------------------------
# Live feature rows, WS tape books, dry-run paper runner
# ---------------------------------------------------------------------------------------------------

PT = Path("/Users/tofuinparis/.t3/worktrees/sports/diag-place-vs-time-96200d1a6e1f4146/data/placetime")
OOS = Path("/Users/tofuinparis/.t3/worktrees/sports/spatial-oos-17-cities-8a784f356ea3f0ee/data/spatial_oos17")
STORES = {"dev5": PT / "dev5" / "sports.duckdb", "p13": PT / "p13" / "sports.duckdb",
          "phllax": PT / "phllax" / "sports.duckdb", "oos17": OOS / "sports_oos17.duckdb"}
WN3_D0 = MAIN / "data" / "wn3_24stn_d0_00z.parquet"
WN3_DM1 = MAIN / "data" / "wn3_24stn_d1.parquet"
PARITY_END = dt.date(2026, 12, 18)


def _stores_present() -> bool:
    return all(p.exists() for p in STORES.values()) and WN3_D0.exists() and WN3_DM1.exists()


@pytest.fixture(scope="module")
def parity():
    if not _stores_present():
        pytest.skip("research stores not present")
    import duckdb

    from sports.shadow import d0_rev_features as F

    ref = pd.read_parquet(_ensure_slice())
    ref["climate_date"] = pd.to_datetime(ref["climate_date"]).dt.date
    assert ref["climate_date"].max() <= DEV_CUTOFF <= PARITY_END, "holdout guard"
    dates = sorted(set(ref["climate_date"]))
    parts = []
    for p in STORES.values():
        con = duckdb.connect(str(p), read_only=True)
        try:
            b = F.build_base_rows(con)
        finally:
            con.close()
        parts.append(b[b["climate_date"].isin(dates)])
    base = pd.concat(parts, ignore_index=True)
    base = base[base["snapshot_id"].isin(set(ref["snapshot_id"]))]
    built, audit = F.attach_wn3(base, pd.read_parquet(WN3_D0), pd.read_parquet(WN3_DM1))
    built = F.finalize_rows(built)
    return built, ref, audit


def test_feature_parity_103_event_24_bracket(parity):
    from sports.shadow import d0_rev_features as F

    built, ref, _ = parity
    assert len(F.EVENT_FEATURES_REV) == 103 and len(F.BRACKET_FEATURES_REV) == 24
    assert set(built["snapshot_id"]) == set(ref["snapshot_id"])
    cols = F.EVENT_FEATURES_REV + F.BRACKET_FEATURES_REV + list(F.MARKET_EVENT_FEATURES) + list(F.BRACKET_MARKET_FEATURES)
    cmp = F.compare_frames(built, ref, cols)
    assert cmp["n_rows"] == len(ref) > 3000
    assert cmp["nan_mismatch_total"] == 0
    assert cmp["max_abs_diff"] <= 1e-12, {k: v for k, v in cmp["per_feature"].items()
                                          if v.get("missing") or v.get("max_abs_diff", 0) > 1e-12
                                          or v.get("nan_mismatch", 0)}
    assert built["station_id"].nunique() == 24  # includes KSDF, absent from this tree's schemas.STATIONS


def test_feature_parity_end_to_end_probabilities(parity):
    from sports.shadow import d0_rev_model as M

    built, ref, _ = parity
    bundle = M.load_frozen_d0_rev(ARTIFACT)
    a = M.predict_frozen_d0_rev(built, bundle=bundle)
    b = M.predict_frozen_d0_rev(ref.sort_values(["climate_date", "station_id", "event_ticker", "as_of_ts",
                                                 "snapshot_id"], kind="mergesort").reset_index(drop=True),
                                bundle=bundle)
    ib = built["snapshot_id"].to_numpy()
    rb = ref.sort_values(["climate_date", "station_id", "event_ticker", "as_of_ts", "snapshot_id"],
                         kind="mergesort").reset_index(drop=True)["snapshot_id"].to_numpy()
    assert (ib == rb).all()
    for c in a.columns:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        assert int((np.isfinite(x) != np.isfinite(y)).sum()) == 0, c
        ok = np.isfinite(x) & np.isfinite(y)
        assert float(np.max(np.abs(x[ok] - y[ok]))) <= 1e-12, c


def test_missing_wn3_is_flagged_not_zero_filled(parity):
    from sports.shadow import d0_rev_features as F

    built, _, _ = parity
    base = built.drop(columns=[c for c in built.columns if c.startswith("wn3_")])
    d0 = pd.read_parquet(WN3_D0)
    d0["climate_date"] = pd.to_datetime(d0["climate_date"]).dt.date
    d0 = d0[d0["station_id"] != "KNYC"]
    out, audit = F.attach_wn3(base, d0, pd.read_parquet(WN3_DM1))
    assert audit["missing_d0_00z"] and all(s.startswith("KNYC@") for s in audit["missing_d0_00z"])
    knyc = out[out["station_id"] == "KNYC"]
    assert knyc["wn3_tmax_mean_f"].isna().all() and knyc["wn3_rev_mean"].isna().all()
    assert not (knyc["wn3_tmax_mean_f"] == 0).any()
    out2, audit2 = F.attach_wn3(base, None, None)
    assert len(audit2["missing_d0_00z"]) == audit2["station_days"] > 0
    assert out2["wn3_rev_prob"].isna().all()


def test_missing_model_input_column_raises(parity):
    from sports.shadow import d0_rev_features as F

    built, _, _ = parity
    with pytest.raises(F.FeatureInputError):
        F.check_model_inputs(built.drop(columns=["nbm_tmax_f"]))


def _tape_lines():
    t0 = 1_000_000_000_000
    L = []

    def add(i, msg, d="in"):
        L.append({"recv_ts_ns": t0 + i * 1_000_000, "dir": d, "msg": msg})

    add(0, {"id": 1, "cmd": "subscribe", "params": {"channels": ["orderbook_delta"]}}, "out")
    add(1, {"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}})
    add(2, {"type": "ok", "sid": 1, "seq": 1, "msg": {"market_tickers": ["A", "B"]}})
    add(3, {"type": "orderbook_snapshot", "sid": 1, "seq": 2,
            "msg": {"market_ticker": "A", "yes_dollars_fp": [["0.40", "10"], ["0.38", "50"]],
                    "no_dollars_fp": [["0.55", "20"], ["0.50", "30"]]}})
    add(4, {"type": "orderbook_snapshot", "sid": 1, "seq": 3,
            "msg": {"market_ticker": "B", "yes_dollars_fp": [["0.30", "5"]], "no_dollars_fp": [["0.60", "5"]]}})
    add(5, {"type": "orderbook_delta", "sid": 1, "seq": 4,
            "msg": {"market_ticker": "A", "price_dollars": "0.55", "delta_fp": "-20", "side": "no"}})
    add(7, {"type": "orderbook_delta", "sid": 1, "seq": 6,  # seq 5 missing -> gap
            "msg": {"market_ticker": "A", "price_dollars": "0.41", "delta_fp": "5", "side": "yes"}})
    add(8, {"type": "orderbook_snapshot", "sid": 1, "seq": 7,
            "msg": {"market_ticker": "A", "yes_dollars_fp": [["0.42", "7"]], "no_dollars_fp": [["0.52", "9"]]}})
    return L, t0


def _write_tape(path: Path, lines):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt") as fh:
        for l in lines:
            fh.write(json.dumps(l) + "\n")
        fh.write('{"recv_ts_ns": 1, "msg": {"trunc')  # partial trailing line while the recorder writes
    return path


def test_ws_tape_books_deltas_gap_and_gz(tmp_path):
    from sports.shadow import d0_rev_paper_runner as R

    lines, t0 = _tape_lines()
    for name in ("raw_events.jsonl", "raw_events.jsonl.gz"):
        rp = R.TapeReplayer([_write_tape(tmp_path / name, lines)])
        at = lambda i: dt.datetime.fromtimestamp((t0 + i * 1_000_000) / 1e9, tz=dt.timezone.utc)  # noqa: E731
        b = rp.books_at(at(5))
        assert b["A"].best_yes_bid() == 0.40 and b["A"].best_yes_ask() == 0.50  # NO 0.55 level removed
        assert b["A"].asks_for("yes") == [(0.5, 30.0)]
        assert b["B"].best_yes_ask() == 0.40
        b = rp.books_at(at(7))
        assert rp.state.seq_gaps == 1
        assert not b["A"].valid and not b["B"].valid  # gap invalidates until a fresh snapshot
        b = rp.books_at(at(8))
        assert b["A"].valid and b["A"].best_yes_bid() == 0.42 and b["A"].best_yes_ask() == 0.48
        assert not b["B"].valid


def test_ws_tape_reconnect_clears_books(tmp_path):
    from sports.shadow import d0_rev_paper_runner as R

    lines, t0 = _tape_lines()
    lines = lines[:6] + [{"recv_ts_ns": t0 + 6_000_000, "dir": "out",
                          "msg": {"id": 2, "cmd": "subscribe", "params": {"channels": ["orderbook_delta"]}}}]
    rp = R.TapeReplayer([_write_tape(tmp_path / "t.jsonl", lines)])
    b = rp.books_at(dt.datetime.fromtimestamp((t0 + 9_000_000) / 1e9, tz=dt.timezone.utc))
    assert b == {} and rp.state.connections == 2


def _synth_tape_for(feats: pd.DataFrame, path: Path) -> Path:
    lines, seq = [], 0
    ns = lambda t: int(pd.Timestamp(t).tz_localize("UTC").value)  # noqa: E731
    lines.append({"recv_ts_ns": ns("2026-12-16 00:00"), "dir": "out",
                  "msg": {"id": 1, "cmd": "subscribe", "params": {"channels": ["orderbook_delta"]}}})
    lines.append({"recv_ts_ns": ns("2026-12-16 00:00:01"), "dir": "in",
                  "msg": {"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}}})
    seq = 1
    lines.append({"recv_ts_ns": ns("2026-12-16 00:00:02"), "dir": "in",
                  "msg": {"type": "ok", "sid": 1, "seq": seq, "msg": {"market_tickers": sorted(feats.market_ticker.unique())}}})
    for a, blk in feats.groupby("as_of_ts"):
        t = int(pd.Timestamp(a).tz_localize("UTC").value) - 60 * 10**9
        for r in blk.itertuples():
            if pd.isna(r.yes_bid) or pd.isna(r.yes_ask):
                continue
            seq += 1
            yb, ya = float(r.yes_bid), float(r.yes_ask)
            yes = [[f"{yb:.4f}", "40"]] + ([[f"{yb - 0.02:.4f}", "100"]] if yb - 0.02 > 0 else [])
            no = [[f"{1 - ya:.4f}", "25"], [f"{1 - ya - 0.02:.4f}", "100"]]
            lines.append({"recv_ts_ns": t, "dir": "in", "msg": {"type": "orderbook_snapshot", "sid": 1, "seq": seq,
                                                               "msg": {"market_ticker": r.market_ticker,
                                                                       "yes_dollars_fp": yes, "no_dollars_fp": no}}})
    with open(path, "w") as fh:
        for l in lines:
            fh.write(json.dumps(l) + "\n")
    return path


def test_dry_run_end_to_end(parity, tmp_path):
    from sports.shadow import d0_rev_paper_runner as R

    if not _stores_present():
        pytest.skip("research stores not present")
    D = dt.date(2026, 12, 16)
    feats, audit = R.load_features_from_stores(STORES, D, WN3_D0, WN3_DM1)
    assert len(feats) > 0 and feats["station_id"].nunique() == 24
    assert set(feats["local_hour"]) == {6, 10}
    tape = _synth_tape_for(feats, tmp_path / "tape.jsonl")
    ledger = tmp_path / "ledger.jsonl"
    rc = R.main(["--dry-run", "--climate-date", D.isoformat(), "--tape", str(tape), "--ledger", str(ledger)])
    assert rc == 0
    recs = [json.loads(l) for l in ledger.read_text().splitlines()]
    assert recs[0]["record"] == "feature_audit"
    dec = recs[1:]
    assert len(dec) == len(feats)
    assert all(r["paper_only"] is True and r["mode"] == "dry_run" for r in recs)
    assert not any(r.get("reason") == "no_ws_book" for r in dec)
    orders = [r for r in dec if r["decision"] == "paper_order"]
    assert orders and all(o["filled"] <= o["requested"] <= 200 for o in orders)
    # arrival gate: unknown arrival skips the station-day
    led2 = tmp_path / "ledger2.jsonl"
    arr = tmp_path / "arr.json"
    arr.write_text("{}")
    assert R.main(["--dry-run", "--climate-date", D.isoformat(), "--tape", str(tape), "--ledger", str(led2),
                   "--arrivals-json", str(arr)]) == 0
    dec2 = [json.loads(l) for l in led2.read_text().splitlines()][1:]
    assert all(r["reason"] == "d0_00z_not_observed_by_anchor" for r in dec2)


def test_runner_refuses_holdout_dates_and_live_modes(tmp_path):
    from sports.shadow import d0_rev_paper_runner as R
    from sports.shadow.d0_rev_taker import LiveExecutionRefused, load_policy_config

    led = str(tmp_path / "l.jsonl")
    assert R.main(["--dry-run", "--climate-date", "2026-12-19", "--ledger", led]) == 2
    assert R.main(["--live-paper", "--climate-date", "2026-12-16", "--ledger", led]) == 2
    assert not (tmp_path / "l.jsonl").exists()
    cfg = load_policy_config(CONFIG)
    with pytest.raises(LiveExecutionRefused):
        R.PaperRunner(cfg, paper_only=False)
    runner = R.PaperRunner(cfg, artifact_dir=ARTIFACT)
    with pytest.raises(LiveExecutionRefused):
        runner.submit_live()
