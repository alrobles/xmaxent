# xmaxentrust 0.3.0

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

# xmaxentrust 0.2.0

* **Phase 2 Diagnostics & C++17 Parity**:
  * Added `xmaxent_niche()`, `xmaxent_profile_likelihood()`,
    `xmaxent_transfer_distance()` (NT1/NT2/Mahalanobis/cosine), and
    `xmaxent_vsp()` virtual species simulation.

# xmaxentrust 0.1.0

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
