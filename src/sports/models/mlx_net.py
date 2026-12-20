"""MLX distributional + residual-over-market network (arena model ``mlx_dist_net``), Metal GPU.

One training example is one event snapshot with K brackets (padded to K_max
with a mask). Architecture:

    h      = MLP(event features)                                   (trunk)
    dist   : (mu, sigma, p_set) = heads(h); mu = nwp_mean + d_mu
             p_dist_i = p_set * 1[bracket i holds nws_round(M_t)]
                        + (1 - p_set) * P(Y in bracket i | Y >= M_t),  Y ~ Normal(mu, sigma)
             (the EMOS mixture of SPEC 5, HARD conditioning, written in MLX)
    resid  : c_i = MLP([h, bracket features_i, log p_market_i, log p_dist_i])
    logits : z_i = alpha * log p_market_i + beta * log p_dist_i + c_i
    p      = softmax over the event's brackets

Loss (end-to-end): multi-bracket cross-entropy of p + ``rps_weight`` x RPS
(discrete CRPS over the bracket grid) of p + ``dist_weight`` x cross-entropy of
p_dist alone (keeps the distribution head a proper forecast). AdamW, dropout,
the residual head's output layer starts at zero (so training starts from the
market/distribution pool), fixed seed; trained on ``Device(gpu, 0)``. The
epoch count is chosen by early stopping on the most recent ``val_frac`` of
training dates (inside the training fold), then the net is refit on the whole
fold for that many epochs, as for the GBMs. Standardisation uses
training-fold statistics only.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from sports.features.store import EVENT_FEATURES, FEATURE_SETS, MARKET_EVENT_FEATURES

from .common import P_FLOOR

EV_COLS = EVENT_FEATURES + MARKET_EVENT_FEATURES
BR_COLS = ["b_rel_nwp", "b_rel_mkt", "b_z_mkt", "b_z_nwp", "b_hi_minus_max", "b_dead", "b_is_lower_tail",
           "b_is_upper_tail", "yes_bid", "yes_ask", "spread", "one_sided", "mom_1h", "mom_3h", "quote_age_min"]
EDGE_INF = 1e3


def br_cols(feature_set: str) -> list[str]:
    """Bracket inputs: the fixed Milestone-2/3 columns plus a feature set's ``bracket_extra`` (Challenger v1.1)."""
    return BR_COLS + list(FEATURE_SETS[feature_set].get("bracket_extra", []))


@dataclass(frozen=True)
class MlxConfig:
    hidden: int = 64
    bracket_hidden: int = 32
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
    feature_set: str = "m2"  # "m3": Milestone-3 guidance / consensus / cliff event features

    def to_dict(self) -> dict:
        return asdict(self)


def ev_cols(feature_set: str) -> list[str]:
    return FEATURE_SETS[feature_set]["event"] + MARKET_EVENT_FEATURES


def _event_tensors(df: pd.DataFrame, k_max: int, feature_set: str = "m2"):
    """Pack market rows into [E, K] arrays (rows of an event ordered by bracket rank)."""
    df = df.sort_values(["event_ticker", "as_of_ts", "bracket_rank"], kind="mergesort")
    key = df["event_ticker"].astype(str) + "@" + df["as_of_ts"].astype(str)
    codes, uniq = pd.factorize(key, sort=False)
    E = len(uniq)
    pos = df.groupby(codes).cumcount().to_numpy()
    if E and pos.max() >= k_max:
        raise ValueError(f"event with more than {k_max} brackets")
    first = ~pd.Series(codes).duplicated().to_numpy()
    ev = df.loc[first, ev_cols(feature_set)].to_numpy(dtype="float64")

    def grid(values, fill):
        a = np.full((E, k_max), fill, dtype="float64")
        a[codes, pos] = values
        return a

    mask = grid(np.ones(len(df)), 0.0)
    lo = df["bracket_lo"].astype("float64").fillna(-EDGE_INF + 0.5).to_numpy() - 0.5
    hi = df["bracket_hi"].astype("float64").fillna(EDGE_INF - 0.5).to_numpy() + 0.5
    M = df.loc[first, "running_max_f"].to_numpy(dtype="float64")
    rM = np.floor(M + 0.5)
    atom = ((lo <= rM[codes]) & (rM[codes] < hi)).astype("float64")
    out = {
        "ev": ev, "br": np.stack([grid(df[c].to_numpy(dtype="float64"), 0.0) for c in br_cols(feature_set)], axis=-1),
        "lo": grid(lo, 0.0), "hi": grid(hi, 0.0), "mask": mask, "M": M, "atom": grid(atom, 0.0),
        "logp_mkt": grid(np.log(np.clip(df["p_market"].to_numpy(dtype="float64"), P_FLOOR, 1.0)), 0.0),
        "nwp_mean": df.loc[first, "nwp_mean_f"].to_numpy(dtype="float64"),
        "y": grid(df["y"].to_numpy(dtype="float64") if "y" in df else np.zeros(len(df)), 0.0),
    }
    return out, df.index.to_numpy(), codes, pos


class MlxDistNet:
    name = "mlx_dist_net"

    def __init__(self, cfg: MlxConfig = MlxConfig()):
        self.cfg = cfg

    # ------------------------------------------------------------------
    def _standardize(self, t: dict, fit: bool) -> dict:
        with warnings.catch_warnings():  # all-NaN columns in early folds are expected (mean 0, scale 1)
            warnings.simplefilter("ignore", RuntimeWarning)
            return self._standardize_impl(t, fit)

    def _standardize_impl(self, t: dict, fit: bool) -> dict:
        ev, br = t["ev"], t["br"]
        if fit:
            self.ev_mu = np.nanmean(ev, axis=0)
            self.ev_sd = np.nanstd(ev, axis=0)
            self.ev_mu = np.nan_to_num(self.ev_mu)
            self.ev_sd = np.where(np.isfinite(self.ev_sd) & (self.ev_sd > 1e-9), self.ev_sd, 1.0)
            m = t["mask"][..., None] > 0
            brf = np.where(m, br, np.nan).reshape(-1, br.shape[-1])
            self.br_mu = np.nan_to_num(np.nanmean(brf, axis=0))
            sd = np.nanstd(brf, axis=0)
            self.br_sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)
            nm = np.nanmean(t["nwp_mean"]) if np.isfinite(t["nwp_mean"]).any() else 60.0
            self.nwp_fill = float(nm)
        evz = np.clip(np.nan_to_num((ev - self.ev_mu) / self.ev_sd, nan=0.0), -8, 8)
        brz = np.clip(np.nan_to_num((br - self.br_mu) / self.br_sd, nan=0.0), -8, 8)
        nwp = np.where(np.isfinite(t["nwp_mean"]), t["nwp_mean"], self.nwp_fill)
        has_m = np.isfinite(t["M"]).astype("float64")
        return {**t, "evz": evz, "brz": brz, "nwp": nwp, "has_m": has_m, "Mf": np.nan_to_num(t["M"], nan=-EDGE_INF)}

    def _build(self, n_ev: int, n_br: int):
        import mlx.core as mx
        import mlx.nn as nn

        cfg = self.cfg

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.trunk = nn.Sequential(nn.Linear(n_ev, cfg.hidden), nn.SiLU(), nn.Dropout(cfg.dropout),
                                           nn.Linear(cfg.hidden, cfg.hidden), nn.SiLU(), nn.Dropout(cfg.dropout))
                self.dist = nn.Linear(cfg.hidden, 3)
                out = nn.Linear(cfg.bracket_hidden, 1)
                out.weight = mx.zeros_like(out.weight)
                out.bias = mx.zeros_like(out.bias)
                self.br = nn.Sequential(nn.Linear(cfg.hidden + n_br + 2, cfg.bracket_hidden), nn.SiLU(),
                                        nn.Dropout(cfg.dropout), out)
                self.ab = mx.array([1.0, 0.2])

            def __call__(self, b):
                h = self.trunk(b["evz"])
                d = self.dist(h)
                mu = b["nwp"] + 3.0 * d[:, 0]
                sig = nn.softplus(d[:, 1] + 1.0) + 0.5
                pset = mx.sigmoid(d[:, 2] - 1.0) * b["has_m"]
                # HARD conditioning on M_t; mu is kept >= M_t - 3 sigma for float32 stability
                M = b["Mf"]
                mu_e = mx.where(b["has_m"] > 0, mx.maximum(mu, M - 3.0 * sig), mu)

                def cdf(x):
                    return 0.5 * (1.0 + mx.erf((x - mu_e[:, None]) / (sig[:, None] * math.sqrt(2.0))))

                lo = mx.where(b["has_m"][:, None] > 0, mx.maximum(b["lo"], M[:, None]), b["lo"])
                cont = mx.maximum(cdf(b["hi"]) - cdf(lo), 0.0) * b["mask"]
                surv = mx.maximum(1.0 - 0.5 * (1.0 + mx.erf((M - mu_e) / (sig * math.sqrt(2.0)))), 1e-6)
                cont = mx.where(b["has_m"][:, None] > 0, cont / surv[:, None], cont)
                cont = cont / mx.maximum(mx.sum(cont, axis=1, keepdims=True), 1e-9)
                p_dist = pset[:, None] * b["atom"] + (1.0 - pset[:, None]) * cont
                logp_dist = mx.log(mx.maximum(p_dist, 1e-6))
                K = b["brz"].shape[1]
                hb = mx.broadcast_to(h[:, None, :], (h.shape[0], K, h.shape[1]))
                xb = mx.concatenate([hb, b["brz"], b["logp_mkt"][..., None], logp_dist[..., None]], axis=-1)
                c = self.br(xb)[..., 0]
                z = self.ab[0] * b["logp_mkt"] + self.ab[1] * logp_dist + c
                z = mx.where(b["mask"] > 0, z, -1e9)
                return z, logp_dist

        return Net()

    @staticmethod
    def _loss(net, b, cfg: MlxConfig):
        import mlx.core as mx

        z, logp_dist = net(b)
        logp = z - mx.logsumexp(z, axis=1, keepdims=True)
        ce = -mx.sum(b["y"] * logp, axis=1)
        p = mx.exp(logp) * b["mask"]
        rps = mx.sum((mx.cumsum(p, axis=1) - mx.cumsum(b["y"], axis=1)) ** 2 * b["mask"], axis=1)
        dist_ce = -mx.sum(b["y"] * logp_dist * b["mask"], axis=1)
        return mx.mean(ce + cfg.rps_weight * rps + cfg.dist_weight * dist_ce)

    def _to_mx(self, t: dict, idx: np.ndarray) -> dict:
        import mlx.core as mx

        keys = ("evz", "brz", "lo", "hi", "mask", "atom", "logp_mkt", "y", "nwp", "has_m", "Mf")
        return {k: mx.array(t[k][idx].astype(np.float32)) for k in keys}

    # ------------------------------------------------------------------
    def _train(self, t: dict, epochs: int, val: dict | None = None) -> list[float]:
        """Fresh net (fixed seed) trained ``epochs`` epochs on ``t``; returns per-epoch validation losses."""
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
                loss, grads = loss_and_grad(self.net, b)
                opt.update(self.net, grads)
                mx.eval(self.net.parameters(), opt.state)
            if vb is not None:
                self.net.eval()
                losses.append(float(self._loss(self.net, vb, cfg).item()))
        self.net.eval()
        return losses

    def fit(self, tr: pd.DataFrame) -> "MlxDistNet":
        import mlx.core as mx

        from .common import time_val_split

        mx.set_default_device(mx.gpu)
        tr = tr[tr["p_market"].notna() & tr["y"].notna()]
        ok = tr.groupby(["event_ticker", "as_of_ts"])["y"].transform("sum") == 1  # exactly one winning bracket
        tr = tr[ok]
        k_max = int(tr.groupby(["event_ticker", "as_of_ts"]).size().max())
        val = time_val_split(tr["climate_date"], self.cfg.val_frac)
        self.epochs = self.cfg.fallback_epochs
        if val.any() and (~val).any():
            ta, _, _, _ = _event_tensors(tr[~val], k_max, self.cfg.feature_set)
            tv, _, _, _ = _event_tensors(tr[val], k_max, self.cfg.feature_set)
            ta = self._standardize(ta, fit=True)
            tv = self._standardize(tv, fit=False)
            losses = self._train(ta, self.cfg.max_epochs, tv)
            self.epochs = int(np.argmin(losses)) + 1
            self.val_curve = losses
        t, _, _, _ = _event_tensors(tr, k_max, self.cfg.feature_set)
        t = self._standardize(t, fit=True)
        self.n_train_events = int(len(t["evz"]))
        self._train(t, self.epochs)
        self.n_rounds = self.epochs
        return self

    def predict(self, te: pd.DataFrame) -> np.ndarray:
        import mlx.core as mx

        mx.set_default_device(mx.gpu)
        out = np.full(len(te), np.nan)
        ok = te["p_market"].notna().to_numpy()
        sub = te[ok]
        if sub.empty:
            return out
        # the network is K-agnostic (per-bracket head + softmax), so the test grid may differ in size
        t, idx, codes, pos = _event_tensors(sub, int(sub.groupby(["event_ticker", "as_of_ts"]).size().max()),
                                            self.cfg.feature_set)
        t = self._standardize(t, fit=False)
        z, _ = self.net(self._to_mx(t, np.arange(len(t["evz"]))))
        p = np.array(mx.softmax(z, axis=1))
        vals = p[codes, pos].astype("float64")
        res = pd.Series(vals, index=idx).reindex(sub.index).to_numpy()
        out[ok] = res
        return out
