#![forbid(unsafe_code)]

//! Pure-Rust extended Maxent optimization, spline basis, relaxed MLE refit,
//! regularization path, and multi-solver benchmarking engine.

pub mod anderson;
pub mod benchmark;
pub mod dispatch;
pub mod feature_gen;
pub mod importance;
pub mod linalg;
pub mod model_weights;
pub mod nonconvex;
pub mod objective;
pub mod orthant_smooth;
pub mod owlqn;
pub mod path;
pub mod predict;
pub mod proximal;
pub mod refit;
pub mod smooth_zero;
pub mod splines;
pub mod uncertainty;
pub mod vine_lkj;

pub use benchmark::{SolverBenchmarkRow, benchmark_all_solvers};
pub use dispatch::optimize_featured_space;
pub use feature_gen::{
    ExtendedFeatureMeta, ExtendedFeatureSpec, GeneratedFeatures, generate_extended_features,
};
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
