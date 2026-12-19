# Probe 3 verdict: M4 Pro arm64 stack + bracket-integration math contract

## DECISION
- GO on the stack: Python 3.12 (`.python-version`, `requires-python >=3.12`), uv-locked; duckdb, lightgbm, catboost, mlx, numpy, scipy, pandas, pyarrow, pydantic, requests (+ dev: pytest, hypothesis) all installed from arm64 wheels, no source builds.
- GRIB tooling stays an optional dependency group (`uv sync --group grib`: herbie-data, cfgrib, eccodes, pygrib). It needs no Homebrew eccodes (the `eccodeslib` wheel bundles the C library).
- Math contract adopted: Y is continuous; R = round-half-up(Y); bracket [a,b] = Y in [a-0.5, b+0.5); running max M (F = C*9/5+32 from 0.1 C, never whole-C) conditions Y by HARD truncation (`Y>=M`) or SOFT latent-gap weighting (`f(y)*G(y-M)`); delta=0 is exactly hard. Implemented in `bracket_math.py`; 50 tests pass.
- Benchmark default for v1: fit EMOS / LightGBM / CatBoost / MLX as peers; one fold costs <= 2.2 s each on this machine, so cost does not constrain model choice.

## OBSERVED_FACTS
Hardware (evidence/hardware.txt): Apple M4 Pro, 24 GB RAM (25,769,803,776 B), 14 cores (10 performance + 4 efficiency), macOS 27.0 (26A428), arm64, uv 0.10.10, system python3 3.14.7, project Python 3.12.13. Homebrew libomp 23.1.1 present; Homebrew eccodes NOT installed (no libeccodes.dylib anywhere under /opt/homebrew).
Python choice (evidence/python_version_wheel_check.txt, herbie_cfgrib_install.log): core stack AND herbie-data/cfgrib/eccodes/pygrib resolve wheel-only (`--no-build`) on 3.12, 3.13 and 3.14. 3.14 is NOT blocked. 3.12 was chosen as the conservative floor (already installed, widest wheel history for future adds, e.g. xgboost/torch) - this reason is a judgement, not tested.
Resolved versions (evidence/packages.txt): duckdb 2.0.1, lightgbm 4.7.0, catboost 1.2.10, mlx 0.33.0, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, pyarrow 26.0.1, pydantic 2.14.4, requests 2.34.2, pytest 9.2.0, hypothesis 6.177.1. Binaries checked with `file`: arm64 (catboost is a universal2 x86_64+arm64 binary).
Friction found:
- LightGBM wheel does NOT bundle libomp: `lib_lightgbm.dylib` links `@rpath/libomp.dylib` with rpaths `/opt/homebrew/opt/libomp/lib` and `/opt/local/lib/libomp` only (evidence/lightgbm_libomp_check.txt). Works here only because Homebrew libomp is installed. Behaviour without it was not run.
- `lightgbm.sklearn` needs scikit-learn (not installed); probe uses the native `lgb.train` API.
- Importing Herbie creates `~/.config/herbie/config.toml` (outside the repo).
GRIB (evidence/herbie_cfgrib_install.log, eccodes_clib_check.txt): herbie-data 2026.11.0 pulls cfgrib 0.9.15.1, eccodes 2.50.1 + eccodeslib 2.50.2.38 (arm64 libeccodes.dylib inside the wheel), xarray 2026.12.0, pyproj 3.8.0. pygrib 2.1.8 ships its own libeccodes (2.44.0). All import; an ecCodes grib2 sample message was created and read on arm64. No GRIB file was downloaded.
Fold timing (evidence/benchmark.json; 10,000x60 float32 train, 2,000 test, 3 fresh subprocesses each, median fit; peak RSS = max over runs, ru_maxrss bytes/1024^2, matches `/usr/bin/time -l` within 1%):
| model | fit s | predict s | peak RSS MB | test RMSE | test NLL | test CRPS | threads |
|---|---|---|---|---|---|---|---|
| EMOS (L-BFGS-B, 122 params) | 0.037 | 0.0002 | 115 | 2.558 | 2.324 | 1.405 | numpy/Accelerate default |
| LightGBM (500 trees) | 2.18 | 0.0059 | 210 | 2.126 | 2.850* | 1.235* | num_threads=10 |
| CatBoost (RMSEWithUncertainty, 500 it) | 1.10 | 0.0008 | 235 | 2.087 | 2.181 | 1.148 | thread_count=10 |
| MLX MLP 60-128-128-2 (1,600 Adam steps) | 0.64 | 0.0010 (warm 0.0002) | 137 | 2.167 | 2.251 | 1.183 | GPU |
Oracle (true mu, sigma): RMSE 1.949, NLL 1.993, CRPS 1.043. *LightGBM uses a constant sigma (train residual RMSE), so its NLL/CRPS are not comparable. MLX `mx.default_device()` = `Device(gpu, 0)`, `mx.metal.is_available()` True, MLX peak memory 5.3 MB. Synthetic DGP is in `probe.py`; RMSE ordering reflects that DGP, not weather data.
Math tests (evidence/pytest_full.txt): 50 passed in ~4.5 s; Hypothesis profile "ci" (max_examples=120, derandomize=True; MC tests 40 examples x 300,000 draws; soft-vs-trapezoid tests 25). Random "explore" profile (600 examples/property): early runs passed, a later run found a real defect (quad split point 2e-308 from an endpoint when M is denormal; fixed, regression test added, evidence/explore_profile_finding.txt); 7 consecutive runs after the fix passed (50 tests each). Mutation check: 8 injected bugs (edges without -0.5, soft weight ignored, unclipped uniform gap, missing truncation, mode sign, unshifted point gap, floor(x+0.5) rounding, ...) were each caught after one test was tightened.
NWS rounding (evidence/nws_asos_rounding_websearch.txt, search summary only, pages not read): ASOS stores 5-min averages in whole F; hourly METAR T-group is 0.1 C and 5-min METAR body is whole C; running daily max/min tracked in 0.1 C; ASOS guide says midpoints round up.

## REJECTED
- Python 3.14 as the pin: not rejected for missing wheels (all installed); only deferred as less conservative. Revisit freely.
- Homebrew eccodes / system C-library install for GRIB: unnecessary, wheels bundle libeccodes.
- A hand-written byte-range + eccodes/pygrib fetcher *as an install workaround*: install showed no friction, so no install-side reason. (Herbie itself uses idx byte-range reads; its xarray/pyproj/pandas weight is the only argument for a lighter fetcher.)
- `lightgbm.sklearn` (extra scikit-learn dependency) - native API used.
- Treating METAR body whole-C values as `running_max_f`: they move M by up to 0.9 F (test shows ~20%+ of values change integer F), shifting bracket mass by >0.02.
- A per-bracket "mass never increases" monotonicity claim: replaced by the correct invariant (see SCHEMA_CONTRACT).
- `floor(x+0.5)` rounding (wrong for 0.49999999999999994).

## UNVERIFIED_RISKS
- [UNVERIFIED] Which tie rule the NWS CLI uses for negative half-integers (half-up vs half-away). It does not change any probability (ties have probability 0) but changes `nws_round` on exact negative ties. ASOS guide reportedly rounds midpoints up; Handbook 8 reportedly differs for negatives; neither page was read.
- [UNVERIFIED] Whether 0.1 C values are derived from whole-F sensor readings (search summary says 5-min data are stored in whole F). If so `running_max_f` is an integer F +- 0.04 F conversion noise; brackets are unaffected (edges are 0.46 F away) but the 0.1 C column then carries no extra information beyond integer F. The exact CLI daily-max procedure was not found.
- Continuous truncation `Y|Y>=M` ignores the atom at M (the daily max may already have occurred); late-day probability for the bracket containing M is approximated, not exact. Needs a backtest against realised CLI values.
- Soft mode assumes the hourly-to-true gap D is independent of Y and takes a parametric family (exponential/uniform/point); delta must be calibrated from 1-min/5-min data. Not calibrated here.
- M is treated as exact (sensor/quantisation noise ignored).
- Tests are derandomised in CI; MC agreement uses 5-sigma tolerances (family-wise false-alarm ~1e-3 for random runs).
- LightGBM import without Homebrew libomp was not exercised; CI/other machines must install libomp.
- Timings are one machine, one synthetic fold, 3 repeats; MLX first-ever run is slower (Metal shader cache cold; seen in an unsaved smoke run: fit 1.6 s, predict 0.26 s).
- Skew-Normal supported only for |alpha| <= 100; numeric integration path ~ms per piece (not vectorised).
- ru_maxrss includes interpreter and library imports (~55 MB before model code), not just model memory.

## SCHEMA_CONTRACT
Forced columns / invariants for v1 (names are proposals):
- `running_max_f` FLOAT64, nullable (null = no conditioning). Derived from integer `running_max_tenth_c` (INT) via `F = (9*t + 1600)/50`; store the tenths-of-C source, never whole C.
- `running_max_source` in {`hf_asos`, `dsm`, `hourly_metar`}; `hf_asos` and `dsm` imply `censor_mode='hard'`, `hourly_metar` implies `censor_mode='soft'`.
- `censor_mode` in {`hard`,`soft`}; for soft: `censor_delta_f` FLOAT64 >= 0 and `censor_gap` in {`exponential`,`uniform`,`point`}. `delta=0` must reproduce hard exactly.
- Distribution columns: `family` in {`normal`,`skewnormal`}, `loc_f`, `scale_f` > 0, `skew` (0 for normal, |skew| <= 100; `loc_f` is NOT the mean when skew != 0). Optional moment form via `skew_normal_from_moments`.
- Brackets: integer `lo`, `hi` (nullable for open tails), contiguous (`lo_{i+1} = hi_i + 1`), first may have null `lo`, last null `hi`. Continuous edges are `lo-0.5` and `hi+0.5` (half-up; `[lo-0.5, hi+0.5)`); store integers only, derive edges.
- `rounding_tie` recorded (`half_up` default) until the NWS negative-tie rule is verified.
- Probability invariants to enforce on write: each p in [0,1]; for exhaustive grids sum = 1 within 1e-9; for closed-ended grids sum + outside mass = 1; no NaN/Inf even for M > mu + 10 sigma (tested to 200 sigma).
- Support invariant: any bracket with `hi < round(running_max_f)` has probability exactly 0 in both modes.
- Monotonicity invariant (replaces the naive one): raising `running_max_f` never increases the cumulative probability P(R <= k) for any k; soft is stochastically >= hard at the same M; both hold to 1e-9.
- Point-gap soft mode equals hard truncation at `M + delta`.
