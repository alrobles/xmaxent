SEXP savvy_ffi_evaluate_predictions__ffi(SEXP c_arg__presence, SEXP c_arg__background, SEXP c_arg__n_bootstrap, SEXP c_arg__max_omission, SEXP c_arg__seed);
SEXP savvy_ffi_spatial_folds__ffi(SEXP c_arg__lon, SEXP c_arg__lat, SEXP c_arg__lonlat, SEXP c_arg__k, SEXP c_arg__seed);
SEXP savvy_xmaxent_append_custom_features_ffi__ffi(SEXP c_arg__sp, SEXP c_arg__specs);
SEXP savvy_xmaxent_canonicalize_ellipsoid_ffi__ffi(SEXP c_arg__p, SEXP c_arg__sigma_plus, SEXP c_arg__sigma_minus, SEXP c_arg__rot);
SEXP savvy_xmaxent_ellipsoid_fit_ffi__ffi(SEXP c_arg__sp, SEXP c_arg__geometry, SEXP c_arg__method, SEXP c_arg__reg_tau, SEXP c_arg__reg_nu, SEXP c_arg__lkj_eta, SEXP c_arg__n_starts, SEXP c_arg__unit_samples, SEXP c_arg__max_iter, SEXP c_arg__grad_tol, SEXP c_arg__seed);
SEXP savvy_xmaxent_eval_custom_feature_ffi__ffi(SEXP c_arg__op, SEXP c_arg__a, SEXP c_arg__b, SEXP c_arg__c, SEXP c_arg__consts, SEXP c_arg__theta, SEXP c_arg__env);
SEXP savvy_xmaxent_implicit_sensitivity_ffi__ffi(SEXP c_arg__sp, SEXP c_arg__lambdas, SEXP c_arg__mode, SEXP c_arg__grad_target, SEXP c_arg__val_env, SEXP c_arg__val_indices, SEXP c_arg__hyper_groups, SEXP c_arg__beta_multiplier, SEXP c_arg__min_deviation, SEXP c_arg__smoothing_eps, SEXP c_arg__alpha, SEXP c_arg__java_schedule, SEXP c_arg__solver, SEXP c_arg__tol, SEXP c_arg__max_iter);
SEXP savvy_xmaxent_lkj_cor_ffi__ffi(SEXP c_arg__dim, SEXP c_arg__eta, SEXP c_arg__onion, SEXP c_arg__seed);
SEXP savvy_xmaxent_phc_cor_ffi__ffi(SEXP c_arg__d, SEXP c_arg__w, SEXP c_arg__cor);
SEXP savvy_xmaxent_profile_coef_ffi__ffi(SEXP c_arg__sp, SEXP c_arg__active, SEXP c_arg__mle, SEXP c_arg__j_target, SEXP c_arg__grid);
SEXP savvy_xmaxent_profile_opt_ffi__ffi(SEXP c_arg__sp, SEXP c_arg__active, SEXP c_arg__mle, SEXP c_arg__j_l, SEXP c_arg__j_q, SEXP c_arg__z0_grid, SEXP c_arg__rel_flat, SEXP c_arg__g_flat);
SEXP savvy_xmaxent_profile_q0_ffi__ffi(SEXP c_arg__sp, SEXP c_arg__active, SEXP c_arg__mle, SEXP c_arg__j_l, SEXP c_arg__j_q);

// methods and associated functions for XMaxentAoa
SEXP savvy_XMaxentAoa_info__ffi(SEXP self__);
SEXP savvy_XMaxentAoa_score__ffi(SEXP self__, SEXP c_arg__newdata);

// methods and associated functions for XMaxentMop
SEXP savvy_XMaxentMop_info__ffi(SEXP self__);
SEXP savvy_XMaxentMop_score__ffi(SEXP self__, SEXP c_arg__newdata);

// methods and associated functions for XMaxentSpace
SEXP savvy_XMaxentSpace_benchmark_solvers__ffi(SEXP self__, SEXP c_arg__optimizers, SEXP c_arg__penalty_kind, SEXP c_arg__groups, SEXP c_arg__max_iter, SEXP c_arg__convergence, SEXP c_arg__beta_multiplier, SEXP c_arg__min_deviation, SEXP c_arg__gradient_tolerance, SEXP c_arg__smoothing_eps, SEXP c_arg__homotopy, SEXP c_arg__polish_cd, SEXP c_arg__precondition, SEXP c_arg__vine_rank, SEXP c_arg__lkj_eta, SEXP c_arg__alpha, SEXP c_arg__nonconvex_gamma, SEXP c_arg__lla_steps, SEXP c_arg__nonconvex_tau, SEXP c_arg__anderson_memory, SEXP c_arg__java_schedule);
SEXP savvy_XMaxentSpace_beta_max__ffi(SEXP self__, SEXP c_arg__min_deviation, SEXP c_arg__alpha, SEXP c_arg__fixed_at_zero, SEXP c_arg__groups, SEXP c_arg__java_schedule);
SEXP savvy_XMaxentSpace_bilevel_sensitivity__ffi(SEXP self__, SEXP c_arg__lambdas, SEXP c_arg__beta_multiplier, SEXP c_arg__min_deviation, SEXP c_arg__smoothing_eps, SEXP c_arg__fixed_at_zero, SEXP c_arg__precondition, SEXP c_arg__alpha, SEXP c_arg__java_schedule);
SEXP savvy_XMaxentSpace_build_aoa__ffi(SEXP self__, SEXP c_arg__lambdas, SEXP c_arg__weights_mode, SEXP c_arg__custom_weights, SEXP c_arg__folds, SEXP c_arg__coords_lon, SEXP c_arg__coords_lat, SEXP c_arg__lonlat, SEXP c_arg__buffer, SEXP c_arg__k_folds, SEXP c_arg__reference, SEXP c_arg__threshold_method, SEXP c_arg__threshold_prob, SEXP c_arg__nt2_prob, SEXP c_arg__max_ref, SEXP c_arg__seed);
SEXP savvy_XMaxentSpace_build_mop__ffi(SEXP self__, SEXP c_arg__prop, SEXP c_arg__metric, SEXP c_arg__shrinkage, SEXP c_arg__weights, SEXP c_arg__folds, SEXP c_arg__coords_lon, SEXP c_arg__coords_lat, SEXP c_arg__lonlat, SEXP c_arg__k_folds, SEXP c_arg__reference, SEXP c_arg__threshold_method, SEXP c_arg__threshold_prob, SEXP c_arg__max_ref, SEXP c_arg__seed);
SEXP savvy_XMaxentSpace_build_uncertainty__ffi(SEXP self__, SEXP c_arg__lambdas, SEXP c_arg__ridge);
SEXP savvy_XMaxentSpace_calibration_stats__ffi(SEXP self__, SEXP c_arg__lambdas);
SEXP savvy_XMaxentSpace_fit_path__ffi(SEXP self__, SEXP c_arg__betas, SEXP c_arg__optimizer, SEXP c_arg__penalty_kind, SEXP c_arg__relaxed, SEXP c_arg__strong_rule, SEXP c_arg__max_iter, SEXP c_arg__convergence, SEXP c_arg__min_deviation, SEXP c_arg__lbfgs_memory, SEXP c_arg__gradient_tolerance, SEXP c_arg__newton_working_set, SEXP c_arg__hessian_refresh, SEXP c_arg__cg_switch_threshold, SEXP c_arg__smoothing_eps, SEXP c_arg__homotopy, SEXP c_arg__polish_cd, SEXP c_arg__precondition, SEXP c_arg__vine_rank, SEXP c_arg__lkj_eta, SEXP c_arg__fixed_at_zero, SEXP c_arg__groups, SEXP c_arg__alpha, SEXP c_arg__nonconvex_gamma, SEXP c_arg__lla_steps, SEXP c_arg__nonconvex_tau, SEXP c_arg__anderson_memory, SEXP c_arg__java_schedule);
SEXP savvy_XMaxentSpace_from_env__ffi(SEXP c_arg__vars, SEXP c_arg__sample_indices, SEXP c_arg__types, SEXP c_arg__n_hinges, SEXP c_arg__n_thresholds, SEXP c_arg__n_splines, SEXP c_arg__spline_degree, SEXP c_arg__bias_weights, SEXP c_arg__prior_offsets, SEXP c_arg__scale_env, SEXP c_arg__smooth_width, SEXP c_arg__categorical, SEXP c_arg__monotone, SEXP c_arg__ispline_sign);
SEXP savvy_XMaxentSpace_get_lambdas__ffi(SEXP self__);
SEXP savvy_XMaxentSpace_info__ffi(SEXP self__);
SEXP savvy_XMaxentSpace_loglik__ffi(SEXP self__);
SEXP savvy_XMaxentSpace_mess__ffi(SEXP self__, SEXP c_arg__newdata);
SEXP savvy_XMaxentSpace_mess_weighted__ffi(SEXP self__, SEXP c_arg__newdata, SEXP c_arg__weights);
SEXP savvy_XMaxentSpace_model_var_weights__ffi(SEXP self__, SEXP c_arg__lambdas);
SEXP savvy_XMaxentSpace_optimize__ffi(SEXP self__, SEXP c_arg__optimizer, SEXP c_arg__penalty_kind, SEXP c_arg__max_iter, SEXP c_arg__convergence, SEXP c_arg__beta_multiplier, SEXP c_arg__min_deviation, SEXP c_arg__lbfgs_memory, SEXP c_arg__gradient_tolerance, SEXP c_arg__newton_working_set, SEXP c_arg__hessian_refresh, SEXP c_arg__cg_switch_threshold, SEXP c_arg__smoothing_eps, SEXP c_arg__homotopy, SEXP c_arg__polish_cd, SEXP c_arg__precondition, SEXP c_arg__vine_rank, SEXP c_arg__lkj_eta, SEXP c_arg__fixed_at_zero, SEXP c_arg__groups, SEXP c_arg__alpha, SEXP c_arg__nonconvex_gamma, SEXP c_arg__lla_steps, SEXP c_arg__nonconvex_tau, SEXP c_arg__anderson_memory, SEXP c_arg__java_schedule);
SEXP savvy_XMaxentSpace_predict_link__ffi(SEXP self__, SEXP c_arg__newdata, SEXP c_arg__lambdas);
SEXP savvy_XMaxentSpace_predict_link_mode__ffi(SEXP self__, SEXP c_arg__newdata, SEXP c_arg__lambdas, SEXP c_arg__clamp);
SEXP savvy_XMaxentSpace_predictive_importance__ffi(SEXP self__, SEXP c_arg__env_data, SEXP c_arg__sample_indices, SEXP c_arg__lambdas, SEXP c_arg__bias_weights, SEXP c_arg__n_perm, SEXP c_arg__seed);
SEXP savvy_XMaxentSpace_profile_data__ffi(SEXP self__, SEXP c_arg__active);
SEXP savvy_XMaxentSpace_read_lambdas__ffi(SEXP self__, SEXP c_arg__path);
SEXP savvy_XMaxentSpace_relaxed_refit__ffi(SEXP self__, SEXP c_arg__lambdas_init, SEXP c_arg__max_iter);
SEXP savvy_XMaxentSpace_score_self_aoa__ffi(SEXP self__, SEXP c_arg__aoa);
SEXP savvy_XMaxentSpace_score_self_mop__ffi(SEXP self__, SEXP c_arg__mop);
SEXP savvy_XMaxentSpace_set_lambdas__ffi(SEXP self__, SEXP c_arg__lambdas);
SEXP savvy_XMaxentSpace_weights__ffi(SEXP self__);
SEXP savvy_XMaxentSpace_write_lambdas__ffi(SEXP self__, SEXP c_arg__path, SEXP c_arg__lambdas);

// methods and associated functions for XMaxentUncertainty
SEXP savvy_XMaxentUncertainty_info__ffi(SEXP self__);
SEXP savvy_XMaxentUncertainty_score__ffi(SEXP self__, SEXP c_arg__newdata, SEXP c_arg__clamp);
