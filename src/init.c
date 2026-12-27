
// clang-format sorts includes unless SortIncludes: Never. However, the ordering
// does matter here. So, we need to disable clang-format for safety.

// clang-format off
#include <stdint.h>
#include <Rinternals.h>
#include <R_ext/Parse.h>
// clang-format on

#include "rust/api.h"

static uintptr_t TAGGED_POINTER_MASK = (uintptr_t)1;

SEXP handle_result(SEXP res_) {
    uintptr_t res = (uintptr_t)res_;

    // An error is indicated by tag.
    if ((res & TAGGED_POINTER_MASK) == 1) {
        // Remove tag
        SEXP res_aligned = (SEXP)(res & ~TAGGED_POINTER_MASK);

        // Currently, there are two types of error cases:
        //
        //   1. Error from Rust code
        //   2. Error from R's C API, which is caught by R_UnwindProtect()
        //
        if (TYPEOF(res_aligned) == CHARSXP) {
            // In case 1, the result is an error message that can be passed to
            // Rf_errorcall() directly.
            Rf_errorcall(R_NilValue, "%s", CHAR(res_aligned));
        } else {
            // In case 2, the result is the token to restart the
            // cleanup process on R's side.
            R_ContinueUnwind(res_aligned);
        }
    }

    return (SEXP)res;
}

SEXP savvy_ffi_evaluate_predictions__impl(SEXP c_arg__presence, SEXP c_arg__background, SEXP c_arg__n_bootstrap, SEXP c_arg__max_omission, SEXP c_arg__seed) {
    SEXP res = savvy_ffi_evaluate_predictions__ffi(c_arg__presence, c_arg__background, c_arg__n_bootstrap, c_arg__max_omission, c_arg__seed);
    return handle_result(res);
}

SEXP savvy_ffi_spatial_folds__impl(SEXP c_arg__lon, SEXP c_arg__lat, SEXP c_arg__lonlat, SEXP c_arg__k, SEXP c_arg__seed) {
    SEXP res = savvy_ffi_spatial_folds__ffi(c_arg__lon, c_arg__lat, c_arg__lonlat, c_arg__k, c_arg__seed);
    return handle_result(res);
}

SEXP savvy_xmaxent_append_custom_features_ffi__impl(SEXP c_arg__sp, SEXP c_arg__specs) {
    SEXP res = savvy_xmaxent_append_custom_features_ffi__ffi(c_arg__sp, c_arg__specs);
    return handle_result(res);
}

SEXP savvy_xmaxent_canonicalize_ellipsoid_ffi__impl(SEXP c_arg__p, SEXP c_arg__sigma_plus, SEXP c_arg__sigma_minus, SEXP c_arg__rot) {
    SEXP res = savvy_xmaxent_canonicalize_ellipsoid_ffi__ffi(c_arg__p, c_arg__sigma_plus, c_arg__sigma_minus, c_arg__rot);
    return handle_result(res);
}

SEXP savvy_xmaxent_ellipsoid_fit_ffi__impl(SEXP c_arg__sp, SEXP c_arg__geometry, SEXP c_arg__method, SEXP c_arg__reg_tau, SEXP c_arg__reg_nu, SEXP c_arg__lkj_eta, SEXP c_arg__n_starts, SEXP c_arg__unit_samples, SEXP c_arg__max_iter, SEXP c_arg__grad_tol, SEXP c_arg__seed) {
    SEXP res = savvy_xmaxent_ellipsoid_fit_ffi__ffi(c_arg__sp, c_arg__geometry, c_arg__method, c_arg__reg_tau, c_arg__reg_nu, c_arg__lkj_eta, c_arg__n_starts, c_arg__unit_samples, c_arg__max_iter, c_arg__grad_tol, c_arg__seed);
    return handle_result(res);
}

SEXP savvy_xmaxent_eval_custom_feature_ffi__impl(SEXP c_arg__op, SEXP c_arg__a, SEXP c_arg__b, SEXP c_arg__c, SEXP c_arg__consts, SEXP c_arg__theta, SEXP c_arg__env) {
    SEXP res = savvy_xmaxent_eval_custom_feature_ffi__ffi(c_arg__op, c_arg__a, c_arg__b, c_arg__c, c_arg__consts, c_arg__theta, c_arg__env);
    return handle_result(res);
}

SEXP savvy_xmaxent_implicit_sensitivity_ffi__impl(SEXP c_arg__sp, SEXP c_arg__lambdas, SEXP c_arg__mode, SEXP c_arg__grad_target, SEXP c_arg__val_env, SEXP c_arg__val_indices, SEXP c_arg__hyper_groups, SEXP c_arg__beta_multiplier, SEXP c_arg__min_deviation, SEXP c_arg__smoothing_eps, SEXP c_arg__alpha, SEXP c_arg__java_schedule, SEXP c_arg__solver, SEXP c_arg__tol, SEXP c_arg__max_iter) {
    SEXP res = savvy_xmaxent_implicit_sensitivity_ffi__ffi(c_arg__sp, c_arg__lambdas, c_arg__mode, c_arg__grad_target, c_arg__val_env, c_arg__val_indices, c_arg__hyper_groups, c_arg__beta_multiplier, c_arg__min_deviation, c_arg__smoothing_eps, c_arg__alpha, c_arg__java_schedule, c_arg__solver, c_arg__tol, c_arg__max_iter);
    return handle_result(res);
}

SEXP savvy_xmaxent_lkj_cor_ffi__impl(SEXP c_arg__dim, SEXP c_arg__eta, SEXP c_arg__onion, SEXP c_arg__seed) {
    SEXP res = savvy_xmaxent_lkj_cor_ffi__ffi(c_arg__dim, c_arg__eta, c_arg__onion, c_arg__seed);
    return handle_result(res);
}

SEXP savvy_xmaxent_phc_cor_ffi__impl(SEXP c_arg__d, SEXP c_arg__w, SEXP c_arg__cor) {
    SEXP res = savvy_xmaxent_phc_cor_ffi__ffi(c_arg__d, c_arg__w, c_arg__cor);
    return handle_result(res);
}

SEXP savvy_xmaxent_profile_coef_ffi__impl(SEXP c_arg__sp, SEXP c_arg__active, SEXP c_arg__mle, SEXP c_arg__j_target, SEXP c_arg__grid) {
    SEXP res = savvy_xmaxent_profile_coef_ffi__ffi(c_arg__sp, c_arg__active, c_arg__mle, c_arg__j_target, c_arg__grid);
    return handle_result(res);
}

SEXP savvy_xmaxent_profile_opt_ffi__impl(SEXP c_arg__sp, SEXP c_arg__active, SEXP c_arg__mle, SEXP c_arg__j_l, SEXP c_arg__j_q, SEXP c_arg__z0_grid, SEXP c_arg__rel_flat, SEXP c_arg__g_flat) {
    SEXP res = savvy_xmaxent_profile_opt_ffi__ffi(c_arg__sp, c_arg__active, c_arg__mle, c_arg__j_l, c_arg__j_q, c_arg__z0_grid, c_arg__rel_flat, c_arg__g_flat);
    return handle_result(res);
}

SEXP savvy_xmaxent_profile_q0_ffi__impl(SEXP c_arg__sp, SEXP c_arg__active, SEXP c_arg__mle, SEXP c_arg__j_l, SEXP c_arg__j_q) {
    SEXP res = savvy_xmaxent_profile_q0_ffi__ffi(c_arg__sp, c_arg__active, c_arg__mle, c_arg__j_l, c_arg__j_q);
    return handle_result(res);
}

SEXP savvy_XMaxentAoa_info__impl(SEXP self__) {
    SEXP res = savvy_XMaxentAoa_info__ffi(self__);
    return handle_result(res);
}

SEXP savvy_XMaxentAoa_score__impl(SEXP self__, SEXP c_arg__newdata) {
    SEXP res = savvy_XMaxentAoa_score__ffi(self__, c_arg__newdata);
    return handle_result(res);
}

SEXP savvy_XMaxentMop_info__impl(SEXP self__) {
    SEXP res = savvy_XMaxentMop_info__ffi(self__);
    return handle_result(res);
}

SEXP savvy_XMaxentMop_score__impl(SEXP self__, SEXP c_arg__newdata) {
    SEXP res = savvy_XMaxentMop_score__ffi(self__, c_arg__newdata);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_benchmark_solvers__impl(SEXP self__, SEXP c_arg__optimizers, SEXP c_arg__penalty_kind, SEXP c_arg__groups, SEXP c_arg__max_iter, SEXP c_arg__convergence, SEXP c_arg__beta_multiplier, SEXP c_arg__min_deviation, SEXP c_arg__gradient_tolerance, SEXP c_arg__smoothing_eps, SEXP c_arg__homotopy, SEXP c_arg__polish_cd, SEXP c_arg__precondition, SEXP c_arg__vine_rank, SEXP c_arg__lkj_eta, SEXP c_arg__alpha, SEXP c_arg__nonconvex_gamma, SEXP c_arg__lla_steps, SEXP c_arg__nonconvex_tau, SEXP c_arg__anderson_memory, SEXP c_arg__java_schedule) {
    SEXP res = savvy_XMaxentSpace_benchmark_solvers__ffi(self__, c_arg__optimizers, c_arg__penalty_kind, c_arg__groups, c_arg__max_iter, c_arg__convergence, c_arg__beta_multiplier, c_arg__min_deviation, c_arg__gradient_tolerance, c_arg__smoothing_eps, c_arg__homotopy, c_arg__polish_cd, c_arg__precondition, c_arg__vine_rank, c_arg__lkj_eta, c_arg__alpha, c_arg__nonconvex_gamma, c_arg__lla_steps, c_arg__nonconvex_tau, c_arg__anderson_memory, c_arg__java_schedule);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_beta_max__impl(SEXP self__, SEXP c_arg__min_deviation, SEXP c_arg__alpha, SEXP c_arg__fixed_at_zero, SEXP c_arg__groups, SEXP c_arg__java_schedule) {
    SEXP res = savvy_XMaxentSpace_beta_max__ffi(self__, c_arg__min_deviation, c_arg__alpha, c_arg__fixed_at_zero, c_arg__groups, c_arg__java_schedule);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_bilevel_sensitivity__impl(SEXP self__, SEXP c_arg__lambdas, SEXP c_arg__beta_multiplier, SEXP c_arg__min_deviation, SEXP c_arg__smoothing_eps, SEXP c_arg__fixed_at_zero, SEXP c_arg__precondition, SEXP c_arg__alpha, SEXP c_arg__java_schedule) {
    SEXP res = savvy_XMaxentSpace_bilevel_sensitivity__ffi(self__, c_arg__lambdas, c_arg__beta_multiplier, c_arg__min_deviation, c_arg__smoothing_eps, c_arg__fixed_at_zero, c_arg__precondition, c_arg__alpha, c_arg__java_schedule);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_build_aoa__impl(SEXP self__, SEXP c_arg__lambdas, SEXP c_arg__weights_mode, SEXP c_arg__custom_weights, SEXP c_arg__folds, SEXP c_arg__coords_lon, SEXP c_arg__coords_lat, SEXP c_arg__lonlat, SEXP c_arg__buffer, SEXP c_arg__k_folds, SEXP c_arg__reference, SEXP c_arg__threshold_method, SEXP c_arg__threshold_prob, SEXP c_arg__nt2_prob, SEXP c_arg__max_ref, SEXP c_arg__seed) {
    SEXP res = savvy_XMaxentSpace_build_aoa__ffi(self__, c_arg__lambdas, c_arg__weights_mode, c_arg__custom_weights, c_arg__folds, c_arg__coords_lon, c_arg__coords_lat, c_arg__lonlat, c_arg__buffer, c_arg__k_folds, c_arg__reference, c_arg__threshold_method, c_arg__threshold_prob, c_arg__nt2_prob, c_arg__max_ref, c_arg__seed);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_build_mop__impl(SEXP self__, SEXP c_arg__prop, SEXP c_arg__metric, SEXP c_arg__shrinkage, SEXP c_arg__weights, SEXP c_arg__folds, SEXP c_arg__coords_lon, SEXP c_arg__coords_lat, SEXP c_arg__lonlat, SEXP c_arg__k_folds, SEXP c_arg__reference, SEXP c_arg__threshold_method, SEXP c_arg__threshold_prob, SEXP c_arg__max_ref, SEXP c_arg__seed) {
    SEXP res = savvy_XMaxentSpace_build_mop__ffi(self__, c_arg__prop, c_arg__metric, c_arg__shrinkage, c_arg__weights, c_arg__folds, c_arg__coords_lon, c_arg__coords_lat, c_arg__lonlat, c_arg__k_folds, c_arg__reference, c_arg__threshold_method, c_arg__threshold_prob, c_arg__max_ref, c_arg__seed);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_build_uncertainty__impl(SEXP self__, SEXP c_arg__lambdas, SEXP c_arg__ridge) {
    SEXP res = savvy_XMaxentSpace_build_uncertainty__ffi(self__, c_arg__lambdas, c_arg__ridge);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_calibration_stats__impl(SEXP self__, SEXP c_arg__lambdas) {
    SEXP res = savvy_XMaxentSpace_calibration_stats__ffi(self__, c_arg__lambdas);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_fit_path__impl(SEXP self__, SEXP c_arg__betas, SEXP c_arg__optimizer, SEXP c_arg__penalty_kind, SEXP c_arg__relaxed, SEXP c_arg__strong_rule, SEXP c_arg__max_iter, SEXP c_arg__convergence, SEXP c_arg__min_deviation, SEXP c_arg__lbfgs_memory, SEXP c_arg__gradient_tolerance, SEXP c_arg__newton_working_set, SEXP c_arg__hessian_refresh, SEXP c_arg__cg_switch_threshold, SEXP c_arg__smoothing_eps, SEXP c_arg__homotopy, SEXP c_arg__polish_cd, SEXP c_arg__precondition, SEXP c_arg__vine_rank, SEXP c_arg__lkj_eta, SEXP c_arg__fixed_at_zero, SEXP c_arg__groups, SEXP c_arg__alpha, SEXP c_arg__nonconvex_gamma, SEXP c_arg__lla_steps, SEXP c_arg__nonconvex_tau, SEXP c_arg__anderson_memory, SEXP c_arg__java_schedule) {
    SEXP res = savvy_XMaxentSpace_fit_path__ffi(self__, c_arg__betas, c_arg__optimizer, c_arg__penalty_kind, c_arg__relaxed, c_arg__strong_rule, c_arg__max_iter, c_arg__convergence, c_arg__min_deviation, c_arg__lbfgs_memory, c_arg__gradient_tolerance, c_arg__newton_working_set, c_arg__hessian_refresh, c_arg__cg_switch_threshold, c_arg__smoothing_eps, c_arg__homotopy, c_arg__polish_cd, c_arg__precondition, c_arg__vine_rank, c_arg__lkj_eta, c_arg__fixed_at_zero, c_arg__groups, c_arg__alpha, c_arg__nonconvex_gamma, c_arg__lla_steps, c_arg__nonconvex_tau, c_arg__anderson_memory, c_arg__java_schedule);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_from_env__impl(SEXP c_arg__vars, SEXP c_arg__sample_indices, SEXP c_arg__types, SEXP c_arg__n_hinges, SEXP c_arg__n_thresholds, SEXP c_arg__n_splines, SEXP c_arg__spline_degree, SEXP c_arg__bias_weights, SEXP c_arg__prior_offsets, SEXP c_arg__scale_env, SEXP c_arg__smooth_width, SEXP c_arg__categorical, SEXP c_arg__monotone, SEXP c_arg__ispline_sign) {
    SEXP res = savvy_XMaxentSpace_from_env__ffi(c_arg__vars, c_arg__sample_indices, c_arg__types, c_arg__n_hinges, c_arg__n_thresholds, c_arg__n_splines, c_arg__spline_degree, c_arg__bias_weights, c_arg__prior_offsets, c_arg__scale_env, c_arg__smooth_width, c_arg__categorical, c_arg__monotone, c_arg__ispline_sign);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_get_lambdas__impl(SEXP self__) {
    SEXP res = savvy_XMaxentSpace_get_lambdas__ffi(self__);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_info__impl(SEXP self__) {
    SEXP res = savvy_XMaxentSpace_info__ffi(self__);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_loglik__impl(SEXP self__) {
    SEXP res = savvy_XMaxentSpace_loglik__ffi(self__);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_mess__impl(SEXP self__, SEXP c_arg__newdata) {
    SEXP res = savvy_XMaxentSpace_mess__ffi(self__, c_arg__newdata);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_mess_weighted__impl(SEXP self__, SEXP c_arg__newdata, SEXP c_arg__weights) {
    SEXP res = savvy_XMaxentSpace_mess_weighted__ffi(self__, c_arg__newdata, c_arg__weights);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_model_var_weights__impl(SEXP self__, SEXP c_arg__lambdas) {
    SEXP res = savvy_XMaxentSpace_model_var_weights__ffi(self__, c_arg__lambdas);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_optimize__impl(SEXP self__, SEXP c_arg__optimizer, SEXP c_arg__penalty_kind, SEXP c_arg__max_iter, SEXP c_arg__convergence, SEXP c_arg__beta_multiplier, SEXP c_arg__min_deviation, SEXP c_arg__lbfgs_memory, SEXP c_arg__gradient_tolerance, SEXP c_arg__newton_working_set, SEXP c_arg__hessian_refresh, SEXP c_arg__cg_switch_threshold, SEXP c_arg__smoothing_eps, SEXP c_arg__homotopy, SEXP c_arg__polish_cd, SEXP c_arg__precondition, SEXP c_arg__vine_rank, SEXP c_arg__lkj_eta, SEXP c_arg__fixed_at_zero, SEXP c_arg__groups, SEXP c_arg__alpha, SEXP c_arg__nonconvex_gamma, SEXP c_arg__lla_steps, SEXP c_arg__nonconvex_tau, SEXP c_arg__anderson_memory, SEXP c_arg__java_schedule) {
    SEXP res = savvy_XMaxentSpace_optimize__ffi(self__, c_arg__optimizer, c_arg__penalty_kind, c_arg__max_iter, c_arg__convergence, c_arg__beta_multiplier, c_arg__min_deviation, c_arg__lbfgs_memory, c_arg__gradient_tolerance, c_arg__newton_working_set, c_arg__hessian_refresh, c_arg__cg_switch_threshold, c_arg__smoothing_eps, c_arg__homotopy, c_arg__polish_cd, c_arg__precondition, c_arg__vine_rank, c_arg__lkj_eta, c_arg__fixed_at_zero, c_arg__groups, c_arg__alpha, c_arg__nonconvex_gamma, c_arg__lla_steps, c_arg__nonconvex_tau, c_arg__anderson_memory, c_arg__java_schedule);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_predict_link__impl(SEXP self__, SEXP c_arg__newdata, SEXP c_arg__lambdas) {
    SEXP res = savvy_XMaxentSpace_predict_link__ffi(self__, c_arg__newdata, c_arg__lambdas);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_predict_link_mode__impl(SEXP self__, SEXP c_arg__newdata, SEXP c_arg__lambdas, SEXP c_arg__clamp) {
    SEXP res = savvy_XMaxentSpace_predict_link_mode__ffi(self__, c_arg__newdata, c_arg__lambdas, c_arg__clamp);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_predictive_importance__impl(SEXP self__, SEXP c_arg__env_data, SEXP c_arg__sample_indices, SEXP c_arg__lambdas, SEXP c_arg__bias_weights, SEXP c_arg__n_perm, SEXP c_arg__seed) {
    SEXP res = savvy_XMaxentSpace_predictive_importance__ffi(self__, c_arg__env_data, c_arg__sample_indices, c_arg__lambdas, c_arg__bias_weights, c_arg__n_perm, c_arg__seed);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_profile_data__impl(SEXP self__, SEXP c_arg__active) {
    SEXP res = savvy_XMaxentSpace_profile_data__ffi(self__, c_arg__active);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_read_lambdas__impl(SEXP self__, SEXP c_arg__path) {
    SEXP res = savvy_XMaxentSpace_read_lambdas__ffi(self__, c_arg__path);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_relaxed_refit__impl(SEXP self__, SEXP c_arg__lambdas_init, SEXP c_arg__max_iter) {
    SEXP res = savvy_XMaxentSpace_relaxed_refit__ffi(self__, c_arg__lambdas_init, c_arg__max_iter);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_score_self_aoa__impl(SEXP self__, SEXP c_arg__aoa) {
    SEXP res = savvy_XMaxentSpace_score_self_aoa__ffi(self__, c_arg__aoa);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_score_self_mop__impl(SEXP self__, SEXP c_arg__mop) {
    SEXP res = savvy_XMaxentSpace_score_self_mop__ffi(self__, c_arg__mop);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_set_lambdas__impl(SEXP self__, SEXP c_arg__lambdas) {
    SEXP res = savvy_XMaxentSpace_set_lambdas__ffi(self__, c_arg__lambdas);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_weights__impl(SEXP self__) {
    SEXP res = savvy_XMaxentSpace_weights__ffi(self__);
    return handle_result(res);
}

SEXP savvy_XMaxentSpace_write_lambdas__impl(SEXP self__, SEXP c_arg__path, SEXP c_arg__lambdas) {
    SEXP res = savvy_XMaxentSpace_write_lambdas__ffi(self__, c_arg__path, c_arg__lambdas);
    return handle_result(res);
}

SEXP savvy_XMaxentUncertainty_info__impl(SEXP self__) {
    SEXP res = savvy_XMaxentUncertainty_info__ffi(self__);
    return handle_result(res);
}

SEXP savvy_XMaxentUncertainty_score__impl(SEXP self__, SEXP c_arg__newdata, SEXP c_arg__clamp) {
    SEXP res = savvy_XMaxentUncertainty_score__ffi(self__, c_arg__newdata, c_arg__clamp);
    return handle_result(res);
}


static const R_CallMethodDef CallEntries[] = {
    {"savvy_ffi_evaluate_predictions__impl", (DL_FUNC) &savvy_ffi_evaluate_predictions__impl, 5},
    {"savvy_ffi_spatial_folds__impl", (DL_FUNC) &savvy_ffi_spatial_folds__impl, 5},
    {"savvy_xmaxent_append_custom_features_ffi__impl", (DL_FUNC) &savvy_xmaxent_append_custom_features_ffi__impl, 2},
    {"savvy_xmaxent_canonicalize_ellipsoid_ffi__impl", (DL_FUNC) &savvy_xmaxent_canonicalize_ellipsoid_ffi__impl, 4},
    {"savvy_xmaxent_ellipsoid_fit_ffi__impl", (DL_FUNC) &savvy_xmaxent_ellipsoid_fit_ffi__impl, 11},
    {"savvy_xmaxent_eval_custom_feature_ffi__impl", (DL_FUNC) &savvy_xmaxent_eval_custom_feature_ffi__impl, 7},
    {"savvy_xmaxent_implicit_sensitivity_ffi__impl", (DL_FUNC) &savvy_xmaxent_implicit_sensitivity_ffi__impl, 15},
    {"savvy_xmaxent_lkj_cor_ffi__impl", (DL_FUNC) &savvy_xmaxent_lkj_cor_ffi__impl, 4},
    {"savvy_xmaxent_phc_cor_ffi__impl", (DL_FUNC) &savvy_xmaxent_phc_cor_ffi__impl, 3},
    {"savvy_xmaxent_profile_coef_ffi__impl", (DL_FUNC) &savvy_xmaxent_profile_coef_ffi__impl, 5},
    {"savvy_xmaxent_profile_opt_ffi__impl", (DL_FUNC) &savvy_xmaxent_profile_opt_ffi__impl, 8},
    {"savvy_xmaxent_profile_q0_ffi__impl", (DL_FUNC) &savvy_xmaxent_profile_q0_ffi__impl, 5},
    {"savvy_XMaxentAoa_info__impl", (DL_FUNC) &savvy_XMaxentAoa_info__impl, 1},
    {"savvy_XMaxentAoa_score__impl", (DL_FUNC) &savvy_XMaxentAoa_score__impl, 2},
    {"savvy_XMaxentMop_info__impl", (DL_FUNC) &savvy_XMaxentMop_info__impl, 1},
    {"savvy_XMaxentMop_score__impl", (DL_FUNC) &savvy_XMaxentMop_score__impl, 2},
    {"savvy_XMaxentSpace_benchmark_solvers__impl", (DL_FUNC) &savvy_XMaxentSpace_benchmark_solvers__impl, 21},
    {"savvy_XMaxentSpace_beta_max__impl", (DL_FUNC) &savvy_XMaxentSpace_beta_max__impl, 6},
    {"savvy_XMaxentSpace_bilevel_sensitivity__impl", (DL_FUNC) &savvy_XMaxentSpace_bilevel_sensitivity__impl, 9},
    {"savvy_XMaxentSpace_build_aoa__impl", (DL_FUNC) &savvy_XMaxentSpace_build_aoa__impl, 16},
    {"savvy_XMaxentSpace_build_mop__impl", (DL_FUNC) &savvy_XMaxentSpace_build_mop__impl, 15},
    {"savvy_XMaxentSpace_build_uncertainty__impl", (DL_FUNC) &savvy_XMaxentSpace_build_uncertainty__impl, 3},
    {"savvy_XMaxentSpace_calibration_stats__impl", (DL_FUNC) &savvy_XMaxentSpace_calibration_stats__impl, 2},
    {"savvy_XMaxentSpace_fit_path__impl", (DL_FUNC) &savvy_XMaxentSpace_fit_path__impl, 28},
    {"savvy_XMaxentSpace_from_env__impl", (DL_FUNC) &savvy_XMaxentSpace_from_env__impl, 14},
    {"savvy_XMaxentSpace_get_lambdas__impl", (DL_FUNC) &savvy_XMaxentSpace_get_lambdas__impl, 1},
    {"savvy_XMaxentSpace_info__impl", (DL_FUNC) &savvy_XMaxentSpace_info__impl, 1},
    {"savvy_XMaxentSpace_loglik__impl", (DL_FUNC) &savvy_XMaxentSpace_loglik__impl, 1},
    {"savvy_XMaxentSpace_mess__impl", (DL_FUNC) &savvy_XMaxentSpace_mess__impl, 2},
    {"savvy_XMaxentSpace_mess_weighted__impl", (DL_FUNC) &savvy_XMaxentSpace_mess_weighted__impl, 3},
    {"savvy_XMaxentSpace_model_var_weights__impl", (DL_FUNC) &savvy_XMaxentSpace_model_var_weights__impl, 2},
    {"savvy_XMaxentSpace_optimize__impl", (DL_FUNC) &savvy_XMaxentSpace_optimize__impl, 26},
    {"savvy_XMaxentSpace_predict_link__impl", (DL_FUNC) &savvy_XMaxentSpace_predict_link__impl, 3},
    {"savvy_XMaxentSpace_predict_link_mode__impl", (DL_FUNC) &savvy_XMaxentSpace_predict_link_mode__impl, 4},
    {"savvy_XMaxentSpace_predictive_importance__impl", (DL_FUNC) &savvy_XMaxentSpace_predictive_importance__impl, 7},
    {"savvy_XMaxentSpace_profile_data__impl", (DL_FUNC) &savvy_XMaxentSpace_profile_data__impl, 2},
    {"savvy_XMaxentSpace_read_lambdas__impl", (DL_FUNC) &savvy_XMaxentSpace_read_lambdas__impl, 2},
    {"savvy_XMaxentSpace_relaxed_refit__impl", (DL_FUNC) &savvy_XMaxentSpace_relaxed_refit__impl, 3},
    {"savvy_XMaxentSpace_score_self_aoa__impl", (DL_FUNC) &savvy_XMaxentSpace_score_self_aoa__impl, 2},
    {"savvy_XMaxentSpace_score_self_mop__impl", (DL_FUNC) &savvy_XMaxentSpace_score_self_mop__impl, 2},
    {"savvy_XMaxentSpace_set_lambdas__impl", (DL_FUNC) &savvy_XMaxentSpace_set_lambdas__impl, 2},
    {"savvy_XMaxentSpace_weights__impl", (DL_FUNC) &savvy_XMaxentSpace_weights__impl, 1},
    {"savvy_XMaxentSpace_write_lambdas__impl", (DL_FUNC) &savvy_XMaxentSpace_write_lambdas__impl, 3},
    {"savvy_XMaxentUncertainty_info__impl", (DL_FUNC) &savvy_XMaxentUncertainty_info__impl, 1},
    {"savvy_XMaxentUncertainty_score__impl", (DL_FUNC) &savvy_XMaxentUncertainty_score__impl, 3},
    {NULL, NULL, 0}
};

void R_init_xmaxent(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);

    // Functions for initialization, if any.

}
