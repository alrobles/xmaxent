# xmaxent

<!-- badges: start -->
[![R-CMD-check](https://github.com/alrobles/xmaxent/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/alrobles/xmaxent/actions/workflows/R-CMD-check.yaml)
<!-- badges: end -->

Pure-Rust implementation of extended Maximum Entropy (MaxEnt) species
distribution modeling (`v0.7.0`), consuming `maxentrust`, `lkj-core`,
`xaoa-core`, `xsolver-core`, `xgrad-core`, and `xmanifold-core` with zero-copy
`savvy` R bindings (`#![forbid(unsafe_code)]` in `xmaxent-core`).

## Capabilities

- **Analytical-Gradient & `xsolver-core` Optimizers** (`xmaxent_fit()`, `xmaxent_benchmark_solvers()`):
  - `lkj_vine`, `xsolver_prox`, `xsolver_newton_cg` (Woodbury `lkj::CVineFactor` preconditioned), `newton`, `fista_bb` (`AA(5)`), `owlqn`, `tmpn_orthant`, `pseudo_huber`, `irls_ridge`, `hadamard`, and Java-reference `sequential`.
- **Intrinsic Riemannian Ellipsoidal MaxEnt (`xmanifold-core`)**: `xmaxent_ellipsoid_fit()` (`"spd_log_chol"` and pole-free `"corr_phc"`), `xmaxent_phc_cor()`, and `xmaxent_canonicalize_ellipsoid()`.
- **Compiled Custom Features & Implicit Sensitivity (`xgrad-core`)**: `xmaxent_custom_feature()`, `xmaxent_custom_feature_eval()`, and matrix-free `xmaxent_implicit_sensitivity()` (`"hyperpar"`, `"background_ij"`, `"presence_ij"`).
- **Two-Layer Scaling, Basis Functions & Model Selection**: `scale_env = c("zscore", "maxent", "center", "robust")`, `smooth_hinge`, monotone `ispline`, `bspline`/`nspline` (with $C^1$ natural-spline boundary extrapolation), relaxed MLE refits (`xmaxent_refit()`), `experiment_key`-locked `xmaxent_compare()`, Elastic-Net/MCP/SCAD penalties, and Strong-Rule `xmaxent_path()`.
- **Classic MaxEnt Parity & Ellipsoidal Equivalence**: `xmaxent_classic()`, `xmaxent_evaluate()`, `xmaxent_jackknife()`, `xmaxent_virtual_env()`, `xmaxent_vsp()`, `xmaxent_ellipsoid_to_maxent()`, `xmaxent_maxent_to_ellipsoid()`, `xmaxent_niche()`, and `xmaxent_profile_likelihood()`.
- **Transferability Guardrails (`xaoa-core`)**: 7-regime `xmaxent_aoa()`, shrinkage-Mahalanobis `xmaxent_mop()` (`xMOP`), model-weighted `xmaxent_mess()` (`xMESS`), `xmaxent_spatial_folds()`, and unified `xmaxent_extrapolation()`.
- **Analytical Feature-Space Epistemic Uncertainty**: `xmaxent_uncertainty()` and `xmaxent_predict(..., interval = "confidence")` using active-set Fisher information and exact Shannon entropy gradients.

## Installation

```r
# From GitHub (requires Rust >= 1.88.0)
remotes::install_github("alrobles/xmaxent")
```

## Quick Example

```r
library(xmaxent)

set.seed(1)
env <- xmaxent_virtual_env(n = 200L, k = 2L)
vsp <- xmaxent_vsp(env, optimum = c(env1 = 0.2, env2 = 0.2), n = 40L)
sp  <- xmaxent_space(env, vsp$sample_indices, types = c("linear", "quadratic", "product"))

fit <- xmaxent_fit(sp, optimizer = "lkj_vine", beta_multiplier = 0.2)
ref <- xmaxent_refit(sp, fit)

pred <- xmaxent_predict(sp, env[1:10, ], fit = ref, type = "cloglog",
                        clamp = FALSE, interval = "confidence")
ext  <- xmaxent_extrapolation(sp, env[1:10, ], fit = fit)
```

## License

Licensed under **GPL (>= 3)**.
