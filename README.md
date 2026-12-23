# xmaxentrust

Pure-Rust implementation of extended Maximum Entropy (MaxEnt) species
distribution modeling consuming `maxentrust` (`src/rust/core`) and `lkj-core`
with `savvy` R bindings (`#![forbid(unsafe_code)]` in `xmaxentrust-core`).

## Features

- **9 Analytical-Gradient Optimizers** (`xmaxent_fit()`, `xmaxent_benchmark_solvers()`):
  - `lkj_vine`: Active-set Proximal-Newton with pivoted $K$-truncated LKJ C-vine curvature factorization ($O(NmK)$ build + $O(mK)$ sweeps, zero Cholesky).
  - `newton`: Proximal-Newton Active-Set (centered pre-computed Gram + CD / Group-Lasso block CD, switching automatically to matrix-free Newton-CG).
  - `fista_bb`, `owlqn`, `tmpn_orthant`, `pseudo_huber` (with smooth Fisher SEs & implicit bilevel sensitivity `xmaxent_bilevel_sensitivity()`), `irls_ridge`, `hadamard`, and Java-reference `sequential`.
- **Two-Layer Scaling & Preconditioning**: `scale_env = c("zscore", "maxent", "center", "robust")` + lossless solver diagonal equilibration (`precondition = TRUE`).
- **Basis Functions & Model Selection**: `smooth_hinge`, monotone `ispline`, `bspline`/`nspline` with Group Lasso, `xmaxent_refit()`, `xmaxent_null_fit()`, `xmaxent_compare()` (enforcing `experiment_key`), and `xmaxent_path()` (`include_null = TRUE`).
- **Classic MaxEnt Superset (`xmaxent_classic()`, `xmaxent_evaluate()`, `xmaxent_jackknife()`)**: Full Classic Java `3.4.4` parity (`types = "auto"` / `"auto_3.3"`, `reg_schedule = "java"`, `.lambdas` I/O, Partial ROC, TSS, 10% omission) with seamless upgrades to all 9 analytical-gradient solvers.
- **Virtual Worlds & Ellipsoidal Niche Equivalence**: `xmaxent_virtual_env()` (LKJ Gaussian, uniform, grid, spatial fields), `xmaxent_virtual_response()` / `xmaxent_vsp()` (`ellipsoid`, `skewed`, `bimodal`, `trapezoid`, `custom`), `xmaxent_ellipsoid_to_maxent()`, `xmaxent_maxent_to_ellipsoid()`, and `xmaxent_ellipsoid_equiv()`.
- **Extended Penalty Family & Strong-Rule Paths**: Elastic-Net (`alpha`), folded non-convex `MCP`/`SCAD`/`Group-MCP`/`Group-SCAD` via LLA, Anderson `AA(5)` on `fista_bb`, closed-form `xmaxent_beta_max()`, and Strong-Rule `xmaxent_path()`.
- **Calibrated Prediction & Diagnostics**: Point-wise calibrated `xmaxent_predict()`, `xmaxent_heldout_loglik()`, `xmaxent_spatial_cv()`, `xmaxent_niche()`, `xmaxent_profile_likelihood()`, `xmaxent_transfer_distance()`, `xmaxent_response_curve()`, `xmaxent_mess()`, `xmaxent_importance()`, and streaming `xmaxent_space_rast()` / `xmaxent_predict_rast()`.

## Real-World & Cross-Engine Benchmarks (`OMP_NUM_THREADS=1`)

See [`benchmarks/PHASE4_CROSS_BENCHMARK.md`](benchmarks/PHASE4_CROSS_BENCHMARK.md) and [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md):

- *Rhipicephalus microplus* (`J = 714`, `max|r| = 0.993`): `lkj_vine` (`472.5 ms`) vs `newton` (`1,506 ms`, **3.2x**) and C++17 `newton` (`17,625 ms`, **37.3x**).
- *Anopheles gambiae* Continental Africa (`N = 297,274`, `J = 228`): `newton` (`8.48 s`), `lkj_vine` (`9.71 s`) vs C++17 `newton` (`80.85 s`, **8.3x–9.5x**); prediction **64x** faster (`17–18 ms` vs `1,155 ms`).
