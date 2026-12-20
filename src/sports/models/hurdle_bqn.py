"""Milestone-3 arena model ``hurdle_bqn``: censored-at-M_t hurdle + Bernstein quantile tail, MLX (Metal GPU).

Physical target geometry (SPEC 12.5). With the running max ``M`` (exact F of its 0.1 C value) the daily
high ``T`` satisfies ``T >= M``:

    T = M                with probability pi            (already set: point mass at M)
    T = M + E, E > 0     with probability 1 - pi        (truncated upper tail)

so ``P(T < M) = 0`` by construction; a documented sensor-spike epsilon ``eps_below`` (default 0.002) is
then spread over brackets entirely below ``nws_round(M)``: 8 of 3,639 Milestone-2 event-days (0.22%)
settled below the reported running max (SPEC 4.6, all source disagreements).

The excess ``E`` has a Bernstein quantile function (BQN, Bremnes 2020) of degree ``d``:
``Q(tau) = sum_j theta_j B_{j,d}(tau)`` with ``theta_0 = softplus(.) >= 0`` and
``theta_j = theta_{j-1} + softplus(.)``: non-negative and monotone in ``tau`` by construction. Its CDF is
read off ``n_tau`` quantile levels with a logistic kernel of width ``smooth_f``, re-based so that
``F_E(0) = 0``.

Exact 0.1 C -> whole F likelihood: bracket ``[lo, hi]`` holds the reported value iff
``T in [e(lo), e(hi + 1))`` with ``e(k)`` the exact continuous edge of ``contracts.cli_rounding`` (the
tenth-C cells, not the naive ``k +- 0.5``). So

    p_dist_i = pi * 1[nws_round(M) in bracket i] + (1 - pi) * (F_E(e_hi_i - M) - F_E(e_lo_i - M)).

Residual over the market in log-odds space, with simplex coherence (multinomial softmax = Dirichlet
calibration with a learned per-bracket offset):

    z_i = alpha * log p_market_i + beta * log p_dist_i + c_i(h, bracket features_i),   p = softmax(z).

Loss: multi-bracket cross-entropy of p + ``rps_weight`` x RPS of p + ``dist_weight`` x cross-entropy of
p_dist. Early stopping on the newest ``val_frac`` of training dates, then refit on the whole fold, as for
every Milestone-2 model. The online adaptive conformal temperature (``AciTemperature``) is applied by the
walk-forward on this model's out-of-fold outputs (``backtest.arena3``).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from sports.contracts import cli_rounding as cr
from sports.features.store import FEATURE_SETS, MARKET_EVENT_FEATURES

from .common import P_FLOOR, time_val_split

BR_COLS = ["b_rel_nwp", "b_rel_mkt", "b_z_mkt", "b_z_nwp", "b_hi_minus_max", "b_dead", "b_is_lower_tail",
           "b_is_upper_tail", "yes_bid", "yes_ask", "spread", "one_sided", "mom_1h", "mom_3h", "quote_age_min",
           "b_tenths_to_enter", "b_contains_atom", "b_atom_at_top", "b_cons_rel", "b_z_cons"]
EDGE_INF = 1e3


def br_cols(feature_set: str) -> list[str]:
    """Bracket inputs: the fixed Milestone-2/3 columns plus a feature set's ``bracket_extra`` (Challenger v1.1)."""
    return BR_COLS + list(FEATURE_SETS[feature_set].get("bracket_extra", []))


@dataclass(frozen=True)
class HurdleConfig:
    hidden: int = 64
    bracket_hidden: int = 32
    degree: int = 8
    n_tau: int = 33
    smooth_f: float = 0.25
    eps_below: float = 0.002
    max_epochs: int = 30
    batch_events: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-2
    dropout: float = 0.2
    val_frac: float = 0.15
    fallback_epochs: int = 2
    rps_weight: float = 1.0
    dist_weight: float = 0.3
    seed: int = 20261219
    feature_set: str = "m3"

    def to_dict(self) -> dict:
        return asdict(self)


def _bernstein(degree: int, taus: np.ndarray) -> np.ndarray:
    from math import comb

    j = np.arange(degree + 1)
    t = taus[:, None]
    return np.array([[comb(degree, k) for k in j]], dtype="float64") * t ** j * (1 - t) ** (degree - j)


def event_tensors(df: pd.DataFrame, k_max: int, feature_set: str = "m3"):
    df = df.sort_values(["event_ticker", "as_of_ts", "bracket_rank"], kind="mergesort")
    key = df["event_ticker"].astype(str) + "@" + df["as_of_ts"].astype(str)
    codes, uniq = pd.factorize(key, sort=False)
    E = len(uniq)
    pos = df.groupby(codes).cumcount().to_numpy()
    if E and pos.max() >= k_max:
        raise ValueError(f"event with more than {k_max} brackets")
    first = ~pd.Series(codes).duplicated().to_numpy()
    ev_cols = FEATURE_SETS[feature_set]["event"] + MARKET_EVENT_FEATURES
    ev = df.loc[first, ev_cols].to_numpy(dtype="float64")

    def grid(values, fill):
        a = np.full((E, k_max), fill, dtype="float64")
        a[codes, pos] = values
        return a

    lo = df["bracket_lo"].astype("float64")
    hi = df["bracket_hi"].astype("float64")
    e_lo = np.where(lo.isna(), -EDGE_INF, cr.exact_lower_edge_f(lo.fillna(0).astype("int64").to_numpy()))
    e_hi = np.where(hi.isna(), EDGE_INF, cr.exact_lower_edge_f(hi.fillna(0).astype("int64").to_numpy() + 1))
    tc = df.loc[first, "running_max_tenth_c"]
    has_m = tc.notna().to_numpy()
    ti = tc.fillna(0).astype("int64").to_numpy()
    M = np.where(has_m, (9.0 * ti + 1600.0) / 50.0, np.nan)
    rM = cr.reported_f(ti).astype("float64")
    lo_i, hi_i = lo.fillna(-np.inf).to_numpy(), hi.fillna(np.inf).to_numpy()
    atom = ((lo_i <= rM[codes]) & (rM[codes] <= hi_i) & has_m[codes]).astype("float64")
    below = ((hi_i < rM[codes]) & has_m[codes]).astype("float64")
    cons = df.loc[first, "cons_mean_f"].to_numpy(dtype="float64")
    out = {
        "ev": ev, "br": np.stack([grid(df[c].to_numpy(dtype="float64"), 0.0) for c in br_cols(feature_set)], axis=-1),
        "elo": grid(e_lo, 0.0), "ehi": grid(e_hi, 0.0), "mask": grid(np.ones(len(df)), 0.0),
        "atom": grid(atom, 0.0), "below": grid(below, 0.0), "M": M, "cons": cons,
        "logp_mkt": grid(np.log(np.clip(df["p_market"].to_numpy(dtype="float64"), P_FLOOR, 1.0)), 0.0),
        "y": grid(df["y"].to_numpy(dtype="float64") if "y" in df else np.zeros(len(df)), 0.0),
    }
    return out, df.index.to_numpy(), codes, pos


class HurdleBqn:
    name = "hurdle_bqn"

    def __init__(self, cfg: HurdleConfig = HurdleConfig()):
        self.cfg = cfg
        taus = (np.arange(cfg.n_tau) + 0.5) / cfg.n_tau
        self.basis = _bernstein(cfg.degree, taus).astype(np.float32)  # [n_tau, d+1]

    # ------------------------------------------------------------------
    def _standardize(self, t: dict, fit: bool) -> dict:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ev, br = t["ev"], t["br"]
            if fit:
                self.ev_mu = np.nan_to_num(np.nanmean(ev, axis=0))
                sd = np.nanstd(ev, axis=0)
                self.ev_sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)
                m = t["mask"][..., None] > 0
                brf = np.where(m, br, np.nan).reshape(-1, br.shape[-1])
                self.br_mu = np.nan_to_num(np.nanmean(brf, axis=0))
                sd = np.nanstd(brf, axis=0)
                self.br_sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)
                c = t["cons"]
                self.cons_fill = float(np.nanmean(c)) if np.isfinite(c).any() else 60.0
        evz = np.clip(np.nan_to_num((ev - self.ev_mu) / self.ev_sd, nan=0.0), -8, 8)
        brz = np.clip(np.nan_to_num((br - self.br_mu) / self.br_sd, nan=0.0), -8, 8)
        cons = np.where(np.isfinite(t["cons"]), t["cons"], self.cons_fill)
        has_m = np.isfinite(t["M"]).astype("float64")
        # no running max (rare): the tail starts 25 F below the consensus and the hurdle is off
        M = np.where(has_m > 0, t["M"], cons - 25.0)
        return {**t, "evz": evz, "brz": brz, "has_m": has_m, "Mf": M}

    def _build(self, n_ev: int, n_br: int):
        import mlx.core as mx
        import mlx.nn as nn

        cfg = self.cfg
        basis = mx.array(self.basis)
        D = cfg.degree + 1

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.trunk = nn.Sequential(nn.Linear(n_ev, cfg.hidden), nn.SiLU(), nn.Dropout(cfg.dropout),
                                           nn.Linear(cfg.hidden, cfg.hidden), nn.SiLU(), nn.Dropout(cfg.dropout))
                self.hurdle = nn.Linear(cfg.hidden, 1)
                self.theta = nn.Linear(cfg.hidden, D)
                out = nn.Linear(cfg.bracket_hidden, 1)
                out.weight = mx.zeros_like(out.weight)
                out.bias = mx.zeros_like(out.bias)
                self.br = nn.Sequential(nn.Linear(cfg.hidden + n_br + 2, cfg.bracket_hidden), nn.SiLU(),
                                        nn.Dropout(cfg.dropout), out)
                self.ab = mx.array([1.0, 0.2])

            def dist(self, b, h):
                pi = mx.sigmoid(self.hurdle(h)[:, 0] - 1.0) * b["has_m"]
                inc = nn.softplus(self.theta(h) + 0.5)  # [E, D] >= 0
                theta = mx.cumsum(inc, axis=1)  # monotone, theta_0 >= 0
                q = theta @ basis.T  # [E, n_tau] quantiles of the excess (F)

                def cdf(x):  # x: [E, K] excess thresholds; smoothed empirical CDF over quantile levels
                    k = mx.sigmoid((x[..., None] - q[:, None, :]) / cfg.smooth_f)
                    return mx.mean(k, axis=-1)

                zero = cdf(mx.zeros_like(b["elo"]))
                M = b["Mf"][:, None]
                lo_x = mx.maximum(b["elo"] - M, 0.0)
                hi_x = mx.maximum(b["ehi"] - M, 0.0)
                denom = mx.maximum(1.0 - zero, 1e-6)
                F_hi = (cdf(hi_x) - zero) / denom
                F_lo = (cdf(lo_x) - zero) / denom
                cont = mx.maximum(F_hi - F_lo, 0.0) * b["mask"]
                cont = cont / mx.maximum(mx.sum(cont, axis=1, keepdims=True), 1e-9)
                p = pi[:, None] * b["atom"] + (1.0 - pi[:, None]) * cont
                nb = mx.sum(b["below"], axis=1, keepdims=True)
                spike = mx.where(nb > 0, b["below"] / mx.maximum(nb, 1.0), 0.0)
                eps = cfg.eps_below * (nb > 0)
                p = (1.0 - eps) * p + eps * spike
                return p, pi, q

            def __call__(self, b):
                h = self.trunk(b["evz"])
                p_dist, pi, q = self.dist(b, h)
                logp_dist = mx.log(mx.maximum(p_dist, 1e-6))
                K = b["brz"].shape[1]
                hb = mx.broadcast_to(h[:, None, :], (h.shape[0], K, h.shape[1]))
                xb = mx.concatenate([hb, b["brz"], b["logp_mkt"][..., None], logp_dist[..., None]], axis=-1)
                c = self.br(xb)[..., 0]
                z = self.ab[0] * b["logp_mkt"] + self.ab[1] * logp_dist + c
                z = mx.where(b["mask"] > 0, z, -1e9)
                return z, logp_dist, pi, q

        return Net()

    @staticmethod
    def _loss(net, b, cfg: HurdleConfig):
        import mlx.core as mx

        z, logp_dist, _, _ = net(b)
        logp = z - mx.logsumexp(z, axis=1, keepdims=True)
        ce = -mx.sum(b["y"] * logp, axis=1)
        p = mx.exp(logp) * b["mask"]
        rps = mx.sum((mx.cumsum(p, axis=1) - mx.cumsum(b["y"], axis=1)) ** 2 * b["mask"], axis=1)
        dist_ce = -mx.sum(b["y"] * logp_dist * b["mask"], axis=1)
        return mx.mean(ce + cfg.rps_weight * rps + cfg.dist_weight * dist_ce)

    def _to_mx(self, t: dict, idx: np.ndarray) -> dict:
        import mlx.core as mx

        keys = ("evz", "brz", "elo", "ehi", "mask", "atom", "below", "logp_mkt", "y", "has_m", "Mf")
        return {k: mx.array(t[k][idx].astype(np.float32)) for k in keys}

    def _train(self, t: dict, epochs: int, val: dict | None = None) -> list[float]:
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim

        mx.random.seed(self.cfg.seed)
        self.net = self._build(t["evz"].shape[1], t["brz"].shape[-1])
        mx.eval(self.net.parameters())
        opt = optim.AdamW(learning_rate=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        cfg = self.cfg
        loss_and_grad = nn.value_and_grad(self.net, lambda net, b: self._loss(net, b, cfg))
        rng = np.random.default_rng(self.cfg.seed)
        n = len(t["evz"])
        vb = self._to_mx(val, np.arange(len(val["evz"]))) if val is not None else None
        losses = []
        for _ in range(epochs):
            self.net.train()
            order = rng.permutation(n)
            for s in range(0, n, self.cfg.batch_events):
                b = self._to_mx(t, order[s:s + self.cfg.batch_events])
                _, grads = loss_and_grad(self.net, b)
                opt.update(self.net, grads)
                mx.eval(self.net.parameters(), opt.state)
            if vb is not None:
                self.net.eval()
                losses.append(float(self._loss(self.net, vb, cfg).item()))
        self.net.eval()
        return losses

    def fit(self, tr: pd.DataFrame) -> "HurdleBqn":
        import mlx.core as mx

        mx.set_default_device(mx.gpu)
        tr = tr[tr["p_market"].notna() & tr["y"].notna()]
        ok = tr.groupby(["event_ticker", "as_of_ts"])["y"].transform("sum") == 1
        tr = tr[ok]
        k_max = int(tr.groupby(["event_ticker", "as_of_ts"]).size().max())
        val = time_val_split(tr["climate_date"], self.cfg.val_frac)
        self.epochs = self.cfg.fallback_epochs
        if val.any() and (~val).any():
            ta, _, _, _ = event_tensors(tr[~val], k_max, self.cfg.feature_set)
            tv, _, _, _ = event_tensors(tr[val], k_max, self.cfg.feature_set)
            ta = self._standardize(ta, fit=True)
            tv = self._standardize(tv, fit=False)
            losses = self._train(ta, self.cfg.max_epochs, tv)
            self.epochs = int(np.argmin(losses)) + 1
            self.val_curve = losses
        t, _, _, _ = event_tensors(tr, k_max, self.cfg.feature_set)
        t = self._standardize(t, fit=True)
        self.n_train_events = int(len(t["evz"]))
        self._train(t, self.epochs)
        self.n_rounds = self.epochs
        return self

    def predict(self, te: pd.DataFrame, return_parts: bool = False):
        import mlx.core as mx

        mx.set_default_device(mx.gpu)
        out = np.full(len(te), np.nan)
        ok = te["p_market"].notna().to_numpy()
        sub = te[ok]
        if sub.empty:
            return (out, None) if return_parts else out
        t, idx, codes, pos = event_tensors(sub, int(sub.groupby(["event_ticker", "as_of_ts"]).size().max()),
                                           self.cfg.feature_set)
        t = self._standardize(t, fit=False)
        z, logp_dist, pi, q = self.net(self._to_mx(t, np.arange(len(t["evz"]))))
        p = np.array(mx.softmax(z, axis=1))
        vals = p[codes, pos].astype("float64")
        out[ok] = pd.Series(vals, index=idx).reindex(sub.index).to_numpy()
        if not return_parts:
            return out
        pd_ = np.exp(np.array(logp_dist))[codes, pos].astype("float64")
        parts = pd.DataFrame({"p_dist": pd.Series(pd_, index=idx).reindex(sub.index).to_numpy(),
                              "pi": pd.Series(np.array(pi)[codes], index=idx).reindex(sub.index).to_numpy()},
                             index=sub.index)
        return out, parts


# --------------------------------------------------------------------------
# online adaptive conformal calibration (ACI) of a bracket forecaster
# --------------------------------------------------------------------------
def aps_coverage_prob(p: np.ndarray, y_idx: int, alpha: float) -> float:
    """P(winning bracket in the randomised APS set of level 1 - alpha) (Romano et al. 2020).

    Brackets are added in decreasing probability; the boundary bracket is included with the probability
    that makes the set's expected mass exactly 1 - alpha. With ``c`` the mass ranked strictly above the
    winner: covered surely if ``c + p_y <= 1 - alpha``, never if ``c >= 1 - alpha``, otherwise with
    probability ``(1 - alpha - c) / p_y``. For calibrated forecasts the expected coverage is exactly
    ``1 - alpha``; a non-randomised set would over-cover and bias the temperature toward sharpening.
    """
    order = np.argsort(-p, kind="mergesort")
    rank = int(np.flatnonzero(order == y_idx)[0])
    c = float(p[order[:rank]].sum())
    py = float(p[y_idx])
    target = 1.0 - alpha
    if c + py <= target:
        return 1.0
    if c >= target or py <= 0:
        return 0.0
    return (target - c) / py


def temper(p: np.ndarray, codes: np.ndarray, tau: float | np.ndarray) -> np.ndarray:
    """softmax_i(log p_i / tau) within each event (rows of an event share ``codes``)."""
    z = np.log(np.clip(p, P_FLOOR, 1.0)) / tau
    zmax = np.full(codes.max() + 1, -np.inf)
    np.maximum.at(zmax, codes, z)
    e = np.exp(z - zmax[codes])
    s = np.bincount(codes, weights=e)
    return e / s[codes]


@dataclass(frozen=True)
class AciConfig:
    alpha: float = 0.2  # target miscoverage of the APS bracket set (80% sets)
    gamma: float = 0.05  # ACI step size on log temperature (Gibbs & Candes 2021, adapted)
    log_tau_bounds: tuple[float, float] = (-1.0, 1.0)

    def to_dict(self) -> dict:
        return asdict(self)


class AciTemperature:
    """Online temperature for a bracket forecaster, updated day by day on out-of-fold outcomes.

    ``log_tau <- clip(log_tau + gamma * (err_d - alpha))`` with ``err_d`` the expected miscoverage of the
    randomised 80% APS set of the *calibrated* forecasts on labelled day ``d`` (``aps_coverage_prob``;
    zero-mean for calibrated forecasts): under-coverage (overconfidence)
    raises the temperature (flatter forecasts), over-coverage lowers it. Days are consumed strictly in
    date order and only once their labels are known (the walk-forward passes labels known at the block
    start).
    """

    def __init__(self, cfg: AciConfig = AciConfig()):
        self.cfg = cfg
        self.log_tau = 0.0
        self.history: list[tuple[str, float, float]] = []

    @property
    def tau(self) -> float:
        return float(math.exp(self.log_tau))

    def update_day(self, day: str, p_cal: np.ndarray, codes: np.ndarray, y: np.ndarray) -> None:
        errs = []
        for c in np.unique(codes):
            m = codes == c
            yi = np.flatnonzero(y[m] == 1)
            if len(yi) != 1:
                continue
            errs.append(1.0 - aps_coverage_prob(p_cal[m], int(yi[0]), self.cfg.alpha))
        if not errs:
            return
        err = float(np.mean(errs))
        lo, hi = self.cfg.log_tau_bounds
        self.log_tau = float(min(max(self.log_tau + self.cfg.gamma * (err - self.cfg.alpha), lo), hi))
        self.history.append((day, err, self.tau))
