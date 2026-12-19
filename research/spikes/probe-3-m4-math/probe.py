"""Single-fold timing / memory sanity check on Apple Silicon.

One fold = 10,000 train rows x 60 float32 features, 2,000 test rows.
Each model runs in its own subprocess so ru_maxrss is per model.

Synthetic data-generating process (seed 20260101)
    Z ~ N(0, I_5)                       5 latent weather factors
    X = Z W + 0.6 E, W ~ N(0, 0.8^2)    60 correlated features, then standardised
    mu    = 62 + 5 x0 + 3 x1 - 2.5 x2 + 2 tanh(x3 x4) + 1.5 sin(2 x5) + 0.5 x10 x11
    sigma = exp(0.6 + 0.3 x6)           heteroscedastic
    y     = mu + sigma * eps, eps ~ N(0, 1)
The linear EMOS cannot represent the nonlinear terms, so its error floor is
higher than the tree / network models by construction. The "oracle" row uses
the true (mu, sigma) and is the best achievable NLL / CRPS.

Usage
    uv run python research/spikes/probe-3-m4-math/probe.py            # all models
    uv run python research/spikes/probe-3-m4-math/probe.py --repeats 1
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

N_TRAIN, N_TEST, N_FEAT = 10_000, 2_000, 60
SEED = 20260101
N_THREADS = 10  # M4 Pro performance cores (hw.perflevel0.physicalcpu = 10)
MODELS = ("emos", "lightgbm", "catboost", "mlx")


def rss_mb() -> float:
    # macOS reports ru_maxrss in BYTES (Linux reports KiB)
    div = 1024.0**2 if sys.platform == "darwin" else 1024.0
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / div


def make_fold():
    import numpy as np

    rng = np.random.default_rng(SEED)
    n = N_TRAIN + N_TEST
    z = rng.standard_normal((n, 5))
    w = rng.normal(0.0, 0.8, size=(5, N_FEAT))
    x = z @ w + 0.6 * rng.standard_normal((n, N_FEAT))
    x = (x - x.mean(0)) / x.std(0)
    mu = (
        62.0
        + 5.0 * x[:, 0]
        + 3.0 * x[:, 1]
        - 2.5 * x[:, 2]
        + 2.0 * np.tanh(x[:, 3] * x[:, 4])
        + 1.5 * np.sin(2.0 * x[:, 5])
        + 0.5 * x[:, 10] * x[:, 11]
    )
    sigma = np.exp(0.6 + 0.3 * x[:, 6])
    y = mu + sigma * rng.standard_normal(n)
    x32 = x.astype(np.float32)
    sl_tr, sl_te = slice(0, N_TRAIN), slice(N_TRAIN, n)
    return x32[sl_tr], y[sl_tr], x32[sl_te], y[sl_te], mu[sl_te], sigma[sl_te]


def gaussian_metrics(y, mu, sigma):
    import numpy as np
    from scipy.stats import norm

    mu, y = np.asarray(mu, float), np.asarray(y, float)
    out = {"rmse": float(np.sqrt(np.mean((y - mu) ** 2)))}
    if sigma is not None:
        sigma = np.maximum(np.asarray(sigma, float), 1e-6)
        z = (y - mu) / sigma
        out["nll"] = float(np.mean(0.5 * z**2 + np.log(sigma) + 0.5 * np.log(2 * np.pi)))
        out["crps"] = float(np.mean(sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))))
    return out


# --------------------------------------------------------------------------
# Models (each returns (fit_s, predict_s, metrics, extra))
# --------------------------------------------------------------------------
def run_emos(x_tr, y_tr, x_te, y_te):
    import numpy as np
    from scipy.optimize import minimize

    xm, xs = x_tr.mean(0, dtype=np.float64), x_tr.std(0, dtype=np.float64)
    ym = float(y_tr.mean())

    def design(x):
        return np.hstack([(x.astype(np.float64) - xm) / xs, np.ones((len(x), 1))])

    t0 = time.perf_counter()
    a = design(x_tr)
    yc = y_tr - ym
    k = a.shape[1]
    half = 0.5 * np.log(2 * np.pi)

    def fg(theta):
        mu = a @ theta[:k]
        ls = np.clip(a @ theta[k:], -6.0, 4.0)
        inv = np.exp(-ls)
        r = (yc - mu) * inv
        f = float(np.mean(0.5 * r**2 + ls + half))
        g_mu = -r * inv / len(yc)
        g_ls = (1.0 - r**2) / len(yc)
        return f, np.concatenate([a.T @ g_mu, a.T @ g_ls])

    theta0 = np.zeros(2 * k)
    theta0[k - 1] = 0.0
    res = minimize(fg, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 1000, "maxfun": 3000})
    fit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    b = design(x_te)
    mu = b @ res.x[:k] + ym
    sigma = np.exp(np.clip(b @ res.x[k:], -6.0, 4.0))
    predict_s = time.perf_counter() - t0
    extra = {"optimizer": "scipy L-BFGS-B, analytic gradient, float64", "n_params": 2 * k,
             "iterations": int(res.nit), "converged": bool(res.success), "train_nll": float(res.fun),
             "threads": "numpy/Accelerate default (not pinned)"}
    return fit_s, predict_s, gaussian_metrics(y_te, mu, sigma), extra


def run_lightgbm(x_tr, y_tr, x_te, y_te):
    import numpy as np
    import lightgbm as lgb

    # native API: lightgbm.sklearn would additionally require scikit-learn (not installed)
    params = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 31, "bagging_fraction": 0.8,
              "bagging_freq": 1, "feature_fraction": 0.8, "num_threads": N_THREADS, "verbosity": -1, "seed": 0}
    t0 = time.perf_counter()
    booster = lgb.train(params, lgb.Dataset(x_tr, label=y_tr), num_boost_round=500)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    mu = booster.predict(x_te, num_threads=N_THREADS)
    predict_s = time.perf_counter() - t0
    sigma = float(np.sqrt(np.mean((y_tr - booster.predict(x_tr, num_threads=N_THREADS)) ** 2)))
    extra = {"loss": "L2, 500 trees, 31 leaves, lr 0.05", "num_threads": N_THREADS, "lightgbm": lgb.__version__,
             "nll_sigma": "constant = train residual RMSE (optimistic: in-sample)"}
    return fit_s, predict_s, gaussian_metrics(y_te, mu, np.full(len(mu), sigma)), extra


def run_catboost(x_tr, y_tr, x_te, y_te):
    import numpy as np
    import catboost

    model = catboost.CatBoostRegressor(iterations=500, depth=6, learning_rate=0.05,
                                       loss_function="RMSEWithUncertainty", thread_count=N_THREADS,
                                       random_seed=0, verbose=0, allow_writing_files=False)
    t0 = time.perf_counter()
    model.fit(x_tr, y_tr)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = model.predict(x_te)  # columns: mean, variance
    predict_s = time.perf_counter() - t0
    mu, sigma = pred[:, 0], np.sqrt(np.maximum(pred[:, 1], 1e-12))
    extra = {"loss": "RMSEWithUncertainty (mean, variance), 500 iters, depth 6, lr 0.05",
             "thread_count": N_THREADS, "catboost": catboost.__version__}
    return fit_s, predict_s, gaussian_metrics(y_te, mu, sigma), extra


def run_mlx(x_tr, y_tr, x_te, y_te):
    import numpy as np
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    device = str(mx.default_device())
    assert mx.default_device() == mx.gpu, f"MLX default device is {device}, expected GPU"
    mx.random.seed(0)
    ym, ys = float(y_tr.mean()), float(y_tr.std())

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1, self.l2, self.l3 = nn.Linear(N_FEAT, 128), nn.Linear(128, 128), nn.Linear(128, 2)

        def __call__(self, x):
            h = nn.relu(self.l2(nn.relu(self.l1(x))))
            return self.l3(h)

    def loss_fn(model, x, y):
        out = model(x)
        mu, ls = out[:, 0], mx.clip(out[:, 1], -6.0, 4.0)
        return mx.mean(0.5 * mx.square((y - mu) * mx.exp(-ls)) + ls)

    model = Net()
    mx.eval(model.parameters())
    opt = optim.Adam(learning_rate=2e-3)
    step = nn.value_and_grad(model, loss_fn)
    xt, yt = mx.array(x_tr), mx.array(((y_tr - ym) / ys).astype(np.float32))
    epochs, bs = 40, 256
    rng = np.random.default_rng(0)

    t0 = time.perf_counter()
    for _ in range(epochs):
        perm = mx.array(rng.permutation(len(x_tr)))
        for i in range(0, len(x_tr), bs):
            idx = perm[i : i + bs]
            _, grads = step(model, xt[idx], yt[idx])
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)
    fit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    out = model(mx.array(x_te))
    mx.eval(out)
    out_np = np.array(out)
    predict_s = time.perf_counter() - t0  # cold: first inference at this batch shape
    t0 = time.perf_counter()
    mx.eval(model(mx.array(x_te)))
    predict_warm_s = time.perf_counter() - t0
    mu = out_np[:, 0] * ys + ym
    sigma = np.exp(np.clip(out_np[:, 1], -6.0, 4.0)) * ys
    try:
        peak_gpu = mx.get_peak_memory() / 1024**2
    except Exception:  # older MLX
        peak_gpu = mx.metal.get_peak_memory() / 1024**2
    extra = {"device": device, "arch": "60-128-128-2 ReLU, Adam lr 2e-3, 40 epochs, batch 256 (1,600 steps), "
             "one mx.eval per step", "mlx_peak_memory_mb": round(peak_gpu, 1),
             "metal_available": bool(mx.metal.is_available()), "predict_warm_s": round(predict_warm_s, 5),
             "fit_includes_first_step_kernel_build": True}
    return fit_s, predict_s, gaussian_metrics(y_te, mu, sigma), extra


RUNNERS = {"emos": run_emos, "lightgbm": run_lightgbm, "catboost": run_catboost, "mlx": run_mlx}


def child(model: str) -> None:
    x_tr, y_tr, x_te, y_te, mu_true, sigma_true = make_fold()
    assert x_tr.dtype.name == "float32" and x_tr.shape == (N_TRAIN, N_FEAT) and x_te.shape == (N_TEST, N_FEAT)
    rss_before = rss_mb()
    fit_s, predict_s, metrics, extra = RUNNERS[model](x_tr, y_tr, x_te, y_te)
    result = {
        "model": model,
        "fit_s": round(fit_s, 4),
        "predict_s": round(predict_s, 5),
        "metrics": {k: round(v, 5) for k, v in metrics.items()},
        "peak_rss_mb": round(rss_mb(), 1),
        "rss_after_data_before_model_mb": round(rss_before, 1),
        "pid": os.getpid(),
        **extra,
    }
    print("RESULT_JSON:" + json.dumps(result))


def parent(repeats: int, out_path: Path) -> None:
    import numpy as np  # parent only needs the oracle row

    _, _, _, y_te, mu_true, sigma_true = make_fold()
    oracle = {k: round(v, 5) for k, v in gaussian_metrics(y_te, mu_true, sigma_true).items()}
    runs: dict[str, list[dict]] = {m: [] for m in MODELS}
    for rep in range(repeats):
        for m in MODELS:
            cmd = ["/usr/bin/time", "-l", sys.executable, os.path.abspath(__file__), "--child", m]
            proc = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": str(N_THREADS)})
            line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT_JSON:")), None)
            if proc.returncode != 0 or line is None:
                raise SystemExit(f"{m} failed (rc={proc.returncode})\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
            res = json.loads(line[len("RESULT_JSON:"):])
            mt = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
            if mt:  # macOS /usr/bin/time -l reports bytes: independent cross-check of ru_maxrss
                res["peak_rss_mb_usr_bin_time"] = round(int(mt.group(1)) / 1024**2, 1)
            res["repeat"] = rep
            runs[m].append(res)
            print(f"[rep {rep}] {m:9s} fit {res['fit_s']:8.3f}s  predict {res['predict_s']:.4f}s  "
                  f"peakRSS {res['peak_rss_mb']:7.1f} MB  {res['metrics']}", flush=True)

    def med(m, key):
        return round(statistics.median(r[key] for r in runs[m]), 4)

    summary = {m: {"fit_s_median": med(m, "fit_s"), "predict_s_median": med(m, "predict_s"),
                   "peak_rss_mb_max": max(r["peak_rss_mb"] for r in runs[m]),
                   "metrics_last": runs[m][-1]["metrics"]} for m in MODELS}
    doc = {
        "fold": {"n_train": N_TRAIN, "n_test": N_TEST, "n_features": N_FEAT, "dtype": "float32", "seed": SEED,
                 "dgp": "see module docstring"},
        "repeats": repeats,
        "threads": {"N_THREADS_lightgbm_catboost": N_THREADS, "OMP_NUM_THREADS_env": N_THREADS,
                    "os.cpu_count": os.cpu_count(), "perf_cores": 10, "efficiency_cores": 4},
        "platform": {"machine": platform.machine(), "python": platform.python_version(), "mac_ver": platform.mac_ver()[0]},
        "oracle_true_params_test": oracle,
        "summary": summary,
        "runs": runs,
        "notes": ["ru_maxrss is bytes on macOS; peak_rss_mb divides by 1024^2",
                  "peak RSS includes interpreter + library imports + the 12k x 60 data (~3 MB)",
                  "cross-check column peak_rss_mb_usr_bin_time comes from /usr/bin/time -l"],
    }
    out_path.write_text(json.dumps(doc, indent=2))
    print(f"\noracle (true mu, sigma) on test: {oracle}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", choices=MODELS)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=str(Path(__file__).parent / "evidence" / "benchmark.json"))
    a = ap.parse_args()
    child(a.child) if a.child else parent(a.repeats, Path(a.out))
