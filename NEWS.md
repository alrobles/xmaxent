# xmaxent 0.7.0

* **`xsolver-core` Integration & Pure-Rust Profile Likelihood (`xsolver_bridge.rs`, `profile.rs`, `R/profile_likelihood.R`)**:
  * Added `"xsolver_prox"` (`xsolver_core::minimize_composite_gram` Active-Set Proximal-Newton supporting L1, Elastic-Net, Group-Lasso, sign constraints, and LLA MCP/SCAD) and `"xsolver_newton_cg"` (`xsolver_core::minimize_newton_cg` preconditioned by `lkj::CVineFactor` Woodbury inverse) to `xmaxent_fit()` and `xmaxent_available_optimizers()`.
  * Replaced `stats::optim(..., method = "BFGS")` in `xmaxent_profile_likelihood()` with pure-Rust `profile_coef_grid()`, `profile_q0_states()`, and `profile_optimum_grid()` powered by `xsolver_core::minimize(..., Method::BfgsHz)`.
* **`xmanifold-core` Intrinsic Riemannian Ellipsoidal MaxEnt (`ellipsoid_manifold.rs`, `R/ellipsoid_manifold.R`)**:
  * Added `xmaxent_ellipsoid_fit()` optimizing exact IPP log-likelihood directly on `Product2(Euclidean, SpdLogCholesky)` (`geometry = "spd_log_chol"`) and `ProductManifold(Euclidean, Euclidean, CorrPolyHyperbolic)` (`geometry = "corr_phc"` with optional LKJ correlation prior and multi-start Sobol/LHS initialization), guaranteeing `is_spd == TRUE` and bounded out-of-sample extrapolation without post-hoc eigenvalue clipping.
  * Added `xmaxent_phc_cor()` (bijection between unconstrained PHC gnomonic coordinates and full-rank correlation matrices) and `xmaxent_canonicalize_ellipsoid()` ($B_p^+$ Hungarian LSAP canonicalization).
* **`xgrad-core` Differentiable Custom Features & Matrix-Free Implicit Sensitivity (`custom_features.rs`, `implicit_sens.rs`, `R/xgrad_features.R`)**:
  * Added `xmaxent_custom_feature()` and `xmaxent_custom_feature_eval()` compiling R formulas or `xgrad::xg_compile()` graphs to `xgrad_core::graph::CompiledGraph` with exact `Dual` derivatives, plus `custom_features =` support in `xmaxent_space()`.
  * Added `xmaxent_implicit_sensitivity()` using `xgrad_core::implicit::{implicit_adjoint, ij_influence}` for matrix-free CG / Cholesky sensitivities across `"hyperpar"` (validation NLL or custom target w.r.t. group/global regularization multipliers), `"background_ij"`, and `"presence_ij"`.

# xmaxent 0.6.0

* **Analytical Feature-Space Epistemic Uncertainty (`uncertainty.rs`, `R/uncertainty.R`)**:
  * Added native pure-Rust `xmaxent_uncertainty()` and `predict.xmaxent_uncertainty()`
    computing pointwise standard errors (`se`, `se_lp`), monotone link-transformed
    confidence intervals (`lower`, `upper`, `ci_width`), and feature-space leverage
    from the active-set Fisher information and exact entropy Jacobian
    `dH/dlambda = -Cov_q(phi, ln q)`.
  * Integrated `se.fit = TRUE` and `interval = "confidence"` into `xmaxent_predict()`,
    epistemic uncertainty columns (`se_pred`, `ci_lower`, `ci_upper`, `ci_width`,
    `leverage`) into `xmaxent_extrapolation()`, and `"se"`, `"ci_width"`, `"leverage"`
    streaming raster layers into `xmaxent_predict_rast()`.
  * Extracted generic spatial transferability diagnostics (`AOA`, `xMOP`, `xMESS`,
    and `spatial_folds`) into the standalone `xaoa` (`xaoa-core`) crate/package,
    and removed the non-CRAN `terrio` `Suggests` entry.

# xmaxent 0.5.0

* **Surpassing `MESS` and `MOP` (`mop.rs`, `R/mop.R`, `R/predict.R`, `R/diagnostics.R`, `R/raster.R`)**:
  * Added `clamp = FALSE` unclamped prediction mode to `xmaxent_predict()` and
    `xmaxent_predict_rast()`, including exact $C^1$ linear boundary extrapolation
    for natural splines (`NSplineBasis::eval_mode`) and continuous extrapolation for
    linear, quadratic, product, and hinge features.
  * Upgraded `xmaxent_mess()` with model-weighted `xMESS`, `mess_equal`, `n_out`,
    `link_clamp_delta`, and `response_clamp_delta` clamping distortion metrics.
  * Added native pure-Rust `xmaxent_mop()`, `predict.xmaxent_mop()`, and
    `xmaxent_mop_rast()` (`xMOP`) supporting `"weighted_mahalanobis"` ($L_R^{-1}(w \odot z)$
    with LKJ shrinkage), `"mahalanobis"`, `"weighted"`, and `"euclidean"` metrics,
    $O(N_{\text{ref}})$ partial selection via `select_nth_unstable_by`,
    projection-extent-invariant `mop_di`, Spatial-CV calibrated `mop_aoa`,
    Owens et al. (2013) `mop_rescaled`/`mop_simple`, and univariate out-of-range
    counts and directions (`n_vars_out`, `vars_low`, `vars_high`; Elith et al.,
    2010; Mesgaran et al., 2014).
  * Added unified `xmaxent_extrapolation()` synthesizing `AOA` 1-NN, `xMOP` $p\%$-cloud,
    `xMESS`, `NT1`/`NT2`, `LPD`, and clamping divergence into `risk_class`
    (`"safe"`, `"borderline_clamped"`, `"outlier_island"`, `"diffuse_edge"`,
    `"extrapolated_unsafe"`).

# xmaxent 0.4.0

* **Area of Applicability (AOA) & Formal Interpolation/Extrapolation Delimitation (`aoa.rs`, `R/aoa.R`)**:
  * Added native pure-Rust `xmaxent_aoa()`, `predict.xmaxent_aoa()`, and
    `xmaxent_aoa_rast()` implementing Meyer & Pebesma (2021) Dissimilarity Index
    (`DI`) and Area of Applicability (`AOA`), Schumacher et al. (2024) Local
    Point Density (`LPD` / `rel_lpd`), and Mesgaran et al. (2014) univariate
    (`NT1`) and combinatorial (`NT2`) novelty indices.
  * Formally classifies every target location into 7 regimes:
    `"interpolation_applicable"`, `"interpolation_gap"`,
    `"extrapolation_combinatorial_applicable"`,
    `"extrapolation_combinatorial_outside_aoa"`,
    `"extrapolation_univariate_applicable"`,
    `"extrapolation_univariate_outside_aoa"`, and `"novel_category"`.
  * Added analytical model-informed variable weighting (`weights = "model"`,
    plus `"equal"`, custom numeric vectors, or `xmaxent_importance()` tables),
    unit-sphere chord spatial fold partitioning `xmaxent_spatial_folds()`, and
    transfer skill calibration `xmaxent_aoa_skill()`.
  * Integrated optional AOA masking (`aoa =`, `mask_aoa = TRUE`) into
    `xmaxent_predict()` and `xmaxent_predict_rast()`, and added `frac_in_aoa`
    and `mean_di` diagnostics to `xmaxent_spatial_cv()` and
    `xmaxent_transfer_distance()`.

# xmaxent 0.3.1

* **Numerical & Solver Invariants**:
  * Fixed Elastic-Net `ridge_diag` scaling under `precondition = TRUE` so
    `alpha < 1` optimizes the identical statistical objective regardless of
    preconditioning.
  * Fixed `apply_base_multipliers` group weights on mixed-class `reg_schedule = "java"`
    groups to be permutation-invariant and match `xmaxent_beta_max()`.
  * Updated `kkt_sup_norm` and Strong-Rule screening `verify_kkt_and_expand`
    to certify exact Euclidean group dual norms, and preserved `reg_schedule = "java"`
    plus true folded-objective KKT certification across all `MCP`/`SCAD` LLA stages.
  * Fixed `minimize_pseudo_huber` buffer resize when sign constraints drop
    coordinates below `cg_switch_threshold`, `solve_vine_cd` subproblem
    diagonal, `proximal`/`lkj_vine`/`owlqn` early-exit KKT certification, and
    out-of-sample clamping for `threshold` and `hinge` features.
  * Upgraded `xmaxent_bilevel_sensitivity()` to honor `precondition`, `alpha`,
    and `reg_schedule`.
* **FFI, Classic MaxEnt, Ellipsoid & Diagnostics**:
  * Default `xmaxent_fit()` optimizer is now `"newton"` (compatible with
    default `scale_env = "zscore"`), and `"sequential"` now rejects
    sign-constrained/monotone spaces cleanly.
  * Preserved pre-existing `space` lambdas in `xmaxent_evaluate()`,
    `xmaxent_ellipsoid_equiv()`, and `relaxed_refit()` error paths; fixed
    `xmaxent_evaluate()` `gain` computation on held-out `newdata` and
    biased/offset training spaces.
  * Added exact `.lambdas` quadratic/product basis conversion when `vmin != 0`,
    scale-free SPD checks and consistent projected `precision` in
    `xmaxent_maxent_to_ellipsoid()`, SPD input checks in virtual species specs,
    active product-interaction guards in `xmaxent_niche()` /
    `xmaxent_profile_likelihood()`, and Haversine/non-syntactic fixes in
    `xmaxent_spatial_cv()` / `xmaxent_response_curve()`.
  * Disabled default `rayon` feature on `maxentrust` for CRAN thread hygiene and
    made `tools/vendor.R` deterministic against `Cargo.lock` by default.

# xmaxent 0.3.0

* **Classic MaxEnt Superset (`classic.R`)**:
  * Added `xmaxent_classic()`, `xmaxent_evaluate()` (AUC, Max-TSS, Max-Kappa,
    10-percentile omission, bootstrap Partial ROC), `xmaxent_jackknife()`,
    `xmaxent_write_lambdas()`, `xmaxent_read_lambdas()`, `types = "auto"` /
    `"auto_3.3"`, and `reg_schedule = c("uniform", "java")`.
* **Virtual Worlds & Exact Ellipsoidal Equivalence (`vsp.R`, `virtual_ellipsoid.R`)**:
  * Added `xmaxent_virtual_env()` (`lkj_gaussian`, `uniform`, `grid`,
    `spatial_field`) and `xmaxent_virtual_response()` (`ellipsoid`, `skewed`,
    `bimodal`, `trapezoid`, `custom`) backing `xmaxent_vsp()`.
  * Added exact algebraic bijection `xmaxent_ellipsoid_to_maxent()`, inverse
    extraction `xmaxent_maxent_to_ellipsoid()`, and IPP density/parameter
    equivalence `xmaxent_ellipsoid_equiv()` across all four `scale_env` modes.
* **Extended Optimizer & Penalty Family**:
  * Added native Group-Lasso in `lkj_vine` (`solve_group_secular_eigen`),
    scale-invariant Elastic-Net (`alpha`), folded non-convex `MCP` / `SCAD` /
    `Group-MCP` / `Group-SCAD` via LLA, Anderson `AA(5)` acceleration on
    `fista_bb`, closed-form `xmaxent_beta_max()`, and Strong-Rule `xmaxent_path()`.

# xmaxent 0.2.0

* **Phase 2 Diagnostics & C++17 Parity**:
  * Added `xmaxent_niche()`, `xmaxent_profile_likelihood()`,
    `xmaxent_transfer_distance()` (NT1/NT2/Mahalanobis/cosine), and
    `xmaxent_vsp()` virtual species simulation.

# xmaxent 0.1.0

* Initial pure-Rust implementation of extended MaxEnt optimization routes
  (`lkj_vine`, `newton`, `fista_bb`, `owlqn`, `tmpn_orthant`, `pseudo_huber`,
  `irls_ridge`, `hadamard`, `sequential`), powered by `maxentrust` and
  `lkj-core`.
* Added two-layer environmental scaling (`zscore`, `maxent`, `center`, `robust`)
  and lossless solver diagonal preconditioning (`precondition = TRUE`).
* Added extended basis classes (`smooth_hinge`, `ispline`, `bspline`,
  `nspline`), relaxed MLE refits (`xmaxent_refit()`), `xmaxent_null_fit()`,
  `xmaxent_compare()` with `experiment_key` enforcement, IC regularization
  paths (`xmaxent_path()` with `include_null = TRUE`), and implicit bilevel
  sensitivity (`xmaxent_bilevel_sensitivity()`).
* Added point-wise calibrated `xmaxent_predict()`, `xmaxent_heldout_loglik()`,
  `xmaxent_spatial_cv()`, `xmaxent_response_curve()`, `xmaxent_mess()`,
  `xmaxent_importance()`, and streaming `xmaxent_space_rast()` /
  `xmaxent_predict_rast()`.
