#![forbid(unsafe_code)]

//! Pure-Rust extended Maxent optimization, spline basis, relaxed MLE refit,
//! regularization path, and multi-solver benchmarking engine.

pub mod anderson;
pub mod benchmark;
pub mod custom_features;
pub mod dispatch;
pub mod ellipsoid_basis;
pub mod ellipsoid_manifold;
pub mod feature_gen;
pub mod implicit_sens;
pub mod importance;
pub mod linalg;
pub mod model_weights;
pub mod nonconvex;
pub mod objective;
pub mod orthant_smooth;
pub mod owlqn;
pub mod path;
pub mod predict;
pub mod profile;
pub mod proximal;
pub mod refit;
pub mod smooth_zero;
pub mod splines;
pub mod uncertainty;
pub mod vine_lkj;
pub mod xsolver_bridge;

pub use benchmark::{SolverBenchmarkRow, benchmark_all_solvers};
pub use custom_features::CustomGraphFeature;
pub use dispatch::optimize_featured_space;
pub use ellipsoid_basis::{canonicalize_ellipsoid_b_plus, phc_correlation};
pub use ellipsoid_manifold::{
    EllipsoidGeometry, EllipsoidManifoldResult, fit_ellipsoid_manifold, parse_manifold_method,
};
pub use feature_gen::{
    ExtendedFeatureMeta, ExtendedFeatureSpec, GeneratedFeatures, generate_extended_features,
};
pub use implicit_sens::{ImplicitSensitivityResult, compute_implicit_sensitivity};
pub use importance::{PredictiveImportanceRow, compute_predictive_importance};
pub use model_weights::{calibrate_maxent_aoa, compute_model_var_weights};
pub use objective::{
    MaxentObjective, OptimizerKind, OptimizerOptions, OptimizerResult, PenaltyKind,
};
pub use path::{RegularizationPathResult, compute_beta_max, fit_regularization_path};
pub use predict::{
    EnvScaleMode, ExtendedFeatureEval, VarTransform, compute_experiment_key, predict_env_link,
    predict_env_link_mode,
};
pub use profile::{profile_coef_grid, profile_optimum_grid, profile_q0_states};
pub use refit::{RefitResult, SeparationType, relaxed_refit};
pub use smooth_zero::{BilevelSensitivity, bilevel_beta_sensitivity};
pub use splines::{BSplineBasis, ISplineBasis, NSplineBasis, SmoothHinge};
pub use uncertainty::{UncertaintyModel, UncertaintyScore};
pub use vine_lkj::{CVineFactor, LkjMatrix, generate_lkj_correlation, minimize_lkj_vine};
pub use xaoa_core::{
    AoaConfig, AoaModel, AoaScoreResult, AoaThresholdMethod, MessResult, MopConfig, MopMetric,
    MopModel, MopScoreResult, WeightedMessResult, compute_mess_and_clamp, compute_spatial_folds,
    compute_weighted_mess,
};
