//! Closed-form `beta_max` calculation and native warm-started regularization
//! paths with Tibshirani Sequential Strong Rule screening, global KKT
//! certification, `var0` preconditioning reuse, and optional relaxed refits.

use maxentrust::FeaturedSpace;

use crate::feature_gen::java_kind_multipliers;
use crate::objective::{
    MaxentObjective, OptimizerKind, OptimizerOptions, OptimizerResult,
    optimize_featured_space_with_var0,
};
use crate::refit::{RefitResult, relaxed_refit};

#[derive(Debug, Clone)]
pub struct RegularizationPathResult {
    pub betas: Vec<f64>,
    pub beta_max: f64,
    pub fits: Vec<OptimizerResult>,
    pub refits: Option<Vec<RefitResult>>,
}

#[inline]
fn coord_violation(g: f64, sign_c: i8) -> f64 {
    if sign_c > 0 {
        (-g).max(0.0)
    } else if sign_c < 0 {
        g.max(0.0)
    } else {
        g.abs()
    }
}

fn compute_beta_max_from_grad(
    obj: &MaxentObjective<'_>,
    g0_raw: &[f64],
    sd_unit: &[f64],
    alpha: f64,
) -> Result<f64, String> {
    if alpha <= 0.0 || !alpha.is_finite() {
        return Err("beta_max requires alpha > 0".to_string());
    }
    let mut bmax = 0.0_f64;
    for &j in &obj.active_indices {
        if obj.groups[j] < 0 && sd_unit[j] > 0.0 {
            let viol = coord_violation(g0_raw[j], obj.sign_constraints[j]);
            bmax = bmax.max(viol / (alpha * sd_unit[j]));
        }
    }
    for members in obj.group_members.values() {
        let mut g2 = 0.0_f64;
        let mut s2 = 0.0_f64;
        for &j in members {
            if obj.active[j] {
                g2 += g0_raw[j] * g0_raw[j];
                s2 += sd_unit[j] * sd_unit[j];
            }
        }
        if s2 > 0.0 {
            bmax = bmax.max(g2.sqrt() / (alpha * s2.sqrt()));
        }
    }
    Ok(bmax)
}

/// Exact smallest `beta_multiplier` at which `lambda_hat = 0` solves the KKT
/// optimality conditions (supporting Lasso, Group-Lasso, sign constraints, and
/// Elastic-Net `alpha > 0`).
#[allow(clippy::too_many_arguments)]
pub fn compute_beta_max(
    space: &mut FeaturedSpace,
    fixed_at_zero: &[bool],
    sign_constraints: &[i8],
    groups: &[i32],
    min_deviation: f64,
    alpha: f64,
    java_schedule: bool,
    feature_kinds: &[String],
) -> Result<f64, String> {
    let nf = space.num_features();
    if nf == 0 {
        return Ok(0.0);
    }
    let saved_lam = space.lambdas_slice().to_vec();
    let res = (|| -> Result<f64, String> {
        space.set_sample_expectations_schedule(
            1.0,
            min_deviation,
            java_schedule && feature_kinds.is_empty(),
        )?;
        let mut sd_unit = space.sample_deviations_slice().to_vec();
        if java_schedule && !feature_kinds.is_empty() {
            let mults = java_kind_multipliers(feature_kinds, space.num_samples());
            for (s, m) in sd_unit.iter_mut().zip(mults.iter()) {
                *s *= *m;
            }
        }
        let zeros = vec![0.0; nf];
        let mut g0 = vec![0.0; nf];
        space.eval_loss_and_grad(&zeros, &[], &mut g0)?;
        let obj = MaxentObjective::new_full(
            space,
            fixed_at_zero,
            sign_constraints,
            groups,
            false,
            alpha,
            None,
        )?;
        compute_beta_max_from_grad(&obj, &g0, &sd_unit, alpha)
    })();
    let _ = space.set_lambdas(&saved_lam);
    let _ = space.set_linear_predictor();
    let _ = space.set_density();
    res
}

fn build_strong_survivors(
    obj: &MaxentObjective<'_>,
    lam_prev: &[f64],
    g_prev_raw: &[f64],
    sd_unit: &[f64],
    beta_k: f64,
    beta_prev: f64,
    alpha: f64,
) -> Vec<bool> {
    let nf = obj.dim();
    let thresh_factor = alpha * (2.0 * beta_k - beta_prev).max(0.0);
    let mut surv = vec![false; nf];
    for &j in &obj.active_indices {
        if lam_prev[j] != 0.0 {
            surv[j] = true;
            continue;
        }
        if obj.groups[j] < 0 {
            let viol = coord_violation(g_prev_raw[j], obj.sign_constraints[j]);
            if viol >= thresh_factor * sd_unit[j] - 1e-12 {
                surv[j] = true;
            }
        }
    }
    for members in obj.group_members.values() {
        let active_grp = members.iter().any(|&j| lam_prev[j] != 0.0);
        let pass_sr = if active_grp {
            true
        } else {
            let mut g2 = 0.0_f64;
            let mut s2 = 0.0_f64;
            for &j in members {
                if obj.active[j] {
                    g2 += g_prev_raw[j] * g_prev_raw[j];
                    s2 += sd_unit[j] * sd_unit[j];
                }
            }
            g2.sqrt() >= thresh_factor * s2.sqrt() - 1e-12
        };
        if pass_sr {
            for &j in members {
                if obj.active[j] {
                    surv[j] = true;
                }
            }
        }
    }
    surv
}

fn verify_kkt_and_expand(
    obj: &MaxentObjective<'_>,
    lambdas: &[f64],
    g_full_raw: &[f64],
    survivors: &mut [bool],
    tol: f64,
) -> (bool, f64) {
    let nf = obj.dim();
    let x_scaled: Vec<f64> = lambdas
        .iter()
        .zip(obj.scale.iter())
        .map(|(&l, &s)| l * s)
        .collect();
    let mut g_scaled = vec![0.0; nf];
    for &j in &obj.active_indices {
        g_scaled[j] = g_full_raw[j] * obj.inv_scale[j] + obj.ridge_diag[j] * x_scaled[j];
    }
    let mut pg = vec![0.0; nf];
    obj.pseudo_gradient(&x_scaled, &g_scaled, &mut pg);
    let full_kkt = obj.kkt_sup_norm(&pg);

    let mut violated = false;
    for &j in &obj.active_indices {
        if !survivors[j] && obj.groups[j] < 0 && (pg[j] * obj.scale[j]).abs() >= tol {
            survivors[j] = true;
            violated = true;
        }
    }
    for members in obj.group_members.values() {
        let any_out = members.iter().any(|&j| obj.active[j] && !survivors[j]);
        if any_out {
            let grp_viol = members
                .iter()
                .filter(|&&j| obj.active[j])
                .map(|&j| {
                    let v = pg[j] * obj.scale[j];
                    v * v
                })
                .sum::<f64>()
                .sqrt();
            if grp_viol >= tol {
                for &j in members {
                    if obj.active[j] {
                        survivors[j] = true;
                    }
                }
                violated = true;
            }
        }
    }
    (violated, full_kkt)
}

/// Fit a descending regularization path natively in Rust with `var0` caching,
/// closed-form `beta_max` null shortcut, Sequential Strong Rule screening +
/// exact global KKT certification, and optional relaxed active-set refits.
pub fn fit_regularization_path(
    space: &mut FeaturedSpace,
    betas_in: &[f64],
    kind: OptimizerKind,
    base_opts: &OptimizerOptions,
    relaxed: bool,
    strong_rule: bool,
) -> Result<RegularizationPathResult, String> {
    if betas_in.is_empty() || betas_in.iter().any(|&b| !b.is_finite() || b <= 0.0) {
        return Err("betas must be a non-empty finite positive vector".to_string());
    }
    let mut betas = betas_in.to_vec();
    betas.sort_by(|a, b| b.total_cmp(a));
    betas.dedup_by(|a, b| (*a - *b).abs() <= 1e-15);

    let nf = space.num_features();
    let zeros = vec![0.0_f64; nf];
    space.set_sample_expectations_schedule(
        1.0,
        base_opts.min_deviation,
        base_opts.java_schedule && base_opts.feature_kinds.is_empty(),
    )?;
    let mut sd_unit = space.sample_deviations_slice().to_vec();
    let java_mults = if base_opts.java_schedule && !base_opts.feature_kinds.is_empty() {
        let m = java_kind_multipliers(&base_opts.feature_kinds, space.num_samples());
        for (s, mv) in sd_unit.iter_mut().zip(m.iter()) {
            *s *= *mv;
        }
        Some(m)
    } else {
        None
    };
    let mut g0 = vec![0.0_f64; nf];
    let (null_loss, _) = space.eval_loss_and_grad(&zeros, &[], &mut g0)?;
    let mut var0 = vec![0.0_f64; nf];
    if base_opts.precondition && nf > 0 {
        space.centered_variance_diag(&[], &mut var0)?;
    }

    let user_fixed = if base_opts.fixed_at_zero.is_empty() {
        vec![false; nf]
    } else if base_opts.fixed_at_zero.len() == nf {
        base_opts.fixed_at_zero.clone()
    } else {
        return Err("fixed_at_zero length must equal num_features".to_string());
    };

    let base_obj_unit = MaxentObjective::new_full(
        space,
        &user_fixed,
        &base_opts.sign_constraints,
        &base_opts.groups,
        base_opts.precondition,
        base_opts.alpha,
        if base_opts.precondition { Some(&var0) } else { None },
    )?;
    let beta_max = if base_opts.alpha > 0.0 {
        compute_beta_max_from_grad(&base_obj_unit, &g0, &sd_unit, base_opts.alpha)?
    } else {
        0.0
    };
    let null_moment_res = base_obj_unit.moment_residual_raw(&g0);
    drop(base_obj_unit);
    let null_entropy = space.get_entropy();
    let null_log_norm = space.log_normalizer();
    let null_loglik = space.log_likelihood_multinomial();
    let nobs = space.num_samples();

    let has_exact_l1_zero = !(kind == OptimizerKind::PseudoHuber
        && (!base_opts.homotopy || !base_opts.polish_cd));
    let use_sr = strong_rule
        && has_exact_l1_zero
        && base_opts.alpha > 0.0
        && kind != OptimizerKind::Sequential
        && !base_opts.penalty_kind.is_nonconvex();

    let mut g_prev = g0;
    let mut beta_prev = beta_max;
    let mut fits = Vec::with_capacity(betas.len());
    let mut refits = if relaxed {
        Some(Vec::with_capacity(betas.len()))
    } else {
        None
    };
    let mut step_opts = base_opts.clone();

    for &beta_k in &betas {
        step_opts.beta_multiplier = beta_k;
        let is_all_zero = space.lambdas_slice().iter().all(|&v| v == 0.0);
        let mut fit = if has_exact_l1_zero
            && !base_opts.penalty_kind.is_nonconvex()
            && base_opts.alpha > 0.0
            && beta_k >= beta_max * (1.0 + 1e-12)
            && is_all_zero
        {
            OptimizerResult {
                optimizer: kind.as_str().to_string(),
                loss: null_loss,
                unpenalized_loss: null_loss,
                penalty: 0.0,
                entropy: null_entropy,
                log_normalizer: null_log_norm,
                loglik: null_loglik,
                nobs,
                df: 0,
                iterations: 0,
                converged: true,
                n_evals: 0,
                inner_iterations: 0,
                hessian_builds: 0,
                hessian_reuses: 0,
                line_search_trials: 0,
                max_working_set: 0,
                hessian_seconds: 0.0,
                subproblem_seconds: 0.0,
                line_search_seconds: 0.0,
                kkt_residual: 0.0,
                moment_residual: null_moment_res,
                smoothing_bias_bound: 0.0,
                lambdas: zeros.clone(),
            }
        } else if use_sr {
            space.set_sample_expectations_schedule(
                beta_k,
                base_opts.min_deviation,
                base_opts.java_schedule && base_opts.feature_kinds.is_empty(),
            )?;
            let mut step_obj = MaxentObjective::new_full(
                space,
                &user_fixed,
                &base_opts.sign_constraints,
                &base_opts.groups,
                base_opts.precondition,
                base_opts.alpha,
                if base_opts.precondition { Some(&var0) } else { None },
            )?;
            if let Some(ref m) = java_mults {
                step_obj.apply_base_multipliers(m);
            }
            let lam_prev = step_obj.space.lambdas_slice().to_vec();
            let mut survivors = build_strong_survivors(
                &step_obj,
                &lam_prev,
                &g_prev,
                &sd_unit,
                beta_k,
                beta_prev,
                base_opts.alpha,
            );
            drop(step_obj);

            let mut final_fit: Option<OptimizerResult> = None;
            let mut g_full = vec![0.0_f64; nf];
            for round in 0..5 {
                if !survivors.iter().any(|&v| v) && round == 0 && is_all_zero {
                    // Check KKT at current zero point directly
                    let cur_lam = space.lambdas_slice().to_vec();
                    space.eval_loss_and_grad(&cur_lam, &[], &mut g_full)?;
                    space.set_sample_expectations_schedule(
                        beta_k,
                        base_opts.min_deviation,
                        base_opts.java_schedule && base_opts.feature_kinds.is_empty(),
                    )?;
                    let mut check_obj = MaxentObjective::new_full(
                        space,
                        &user_fixed,
                        &base_opts.sign_constraints,
                        &base_opts.groups,
                        base_opts.precondition,
                        base_opts.alpha,
                        if base_opts.precondition { Some(&var0) } else { None },
                    )?;
                    if let Some(ref m) = java_mults {
                        check_obj.apply_base_multipliers(m);
                    }
                    let (viol, full_kkt) = verify_kkt_and_expand(
                        &check_obj,
                        &cur_lam,
                        &g_full,
                        &mut survivors,
                        step_opts.gradient_tolerance,
                    );
                    if !viol {
                        final_fit = Some(OptimizerResult {
                            optimizer: kind.as_str().to_string(),
                            loss: null_loss,
                            unpenalized_loss: null_loss,
                            penalty: 0.0,
                            entropy: null_entropy,
                            log_normalizer: null_log_norm,
                            loglik: null_loglik,
                            nobs,
                            df: 0,
                            iterations: 0,
                            converged: true,
                            n_evals: 1,
                            inner_iterations: 0,
                            hessian_builds: 0,
                            hessian_reuses: 0,
                            line_search_trials: 0,
                            max_working_set: 0,
                            hessian_seconds: 0.0,
                            subproblem_seconds: 0.0,
                            line_search_seconds: 0.0,
                            kkt_residual: full_kkt,
                            moment_residual: check_obj.moment_residual_raw(&g_full),
                            smoothing_bias_bound: 0.0,
                            lambdas: cur_lam,
                        });
                        break;
                    }
                }
                step_opts.fixed_at_zero = (0..nf).map(|j| user_fixed[j] || !survivors[j]).collect();
                let mut f_sub = optimize_featured_space_with_var0(
                    space,
                    kind,
                    &step_opts,
                    if base_opts.precondition { Some(&var0) } else { None },
                )?;
                space.eval_loss_and_grad(&f_sub.lambdas, &[], &mut g_full)?;
                space.set_sample_expectations_schedule(
                    beta_k,
                    base_opts.min_deviation,
                    base_opts.java_schedule && base_opts.feature_kinds.is_empty(),
                )?;
                let mut check_obj = MaxentObjective::new_full(
                    space,
                    &user_fixed,
                    &base_opts.sign_constraints,
                    &base_opts.groups,
                    base_opts.precondition,
                    base_opts.alpha,
                    if base_opts.precondition { Some(&var0) } else { None },
                )?;
                if let Some(ref m) = java_mults {
                    check_obj.apply_base_multipliers(m);
                }
                let (viol, full_kkt) = verify_kkt_and_expand(
                    &check_obj,
                    &f_sub.lambdas,
                    &g_full,
                    &mut survivors,
                    step_opts.gradient_tolerance,
                );
                f_sub.kkt_residual = full_kkt;
                f_sub.moment_residual = check_obj.moment_residual_raw(&g_full);
                if !viol {
                    final_fit = Some(f_sub);
                    break;
                }
                if round == 4 {
                    step_opts.fixed_at_zero = user_fixed.clone();
                    let mut f_full = optimize_featured_space_with_var0(
                        space,
                        kind,
                        &step_opts,
                        if base_opts.precondition { Some(&var0) } else { None },
                    )?;
                    space.eval_loss_and_grad(&f_full.lambdas, &[], &mut g_full)?;
                    let check_full = crate::dispatch::build_scheduled_objective(
                        space,
                        &step_opts,
                        Some(&user_fixed),
                        if base_opts.precondition { Some(&var0) } else { None },
                    )?;
                    let (_, kkt_full) = verify_kkt_and_expand(
                        &check_full,
                        &f_full.lambdas,
                        &g_full,
                        &mut survivors,
                        step_opts.gradient_tolerance,
                    );
                    f_full.kkt_residual = kkt_full;
                    f_full.moment_residual = check_full.moment_residual_raw(&g_full);
                    f_full.converged = f_full.converged && kkt_full < step_opts.gradient_tolerance;
                    final_fit = Some(f_full);
                    break;
                }
            }
            g_prev = g_full;
            beta_prev = beta_k;
            final_fit.ok_or("Strong-rule path failed to produce fit")?
        } else {
            step_opts.fixed_at_zero = user_fixed.clone();
            let f_step = optimize_featured_space_with_var0(
                space,
                kind,
                &step_opts,
                if base_opts.precondition { Some(&var0) } else { None },
            )?;
            space.eval_loss_and_grad(&f_step.lambdas, &[], &mut g_prev)?;
            beta_prev = beta_k;
            f_step
        };

        if let Some(ref mut rf_vec) = refits {
            let pen_lam = fit.lambdas.clone();
            let rf_res = relaxed_refit(
                space,
                &pen_lam,
                &base_opts.sign_constraints,
                base_opts.max_iter,
            );
            let _ = space.set_lambdas(&pen_lam);
            let _ = space.set_linear_predictor();
            let _ = space.set_density();
            rf_vec.push(rf_res?);
        }
        let _ = &mut fit;
        fits.push(fit);
    }

    Ok(RegularizationPathResult {
        betas,
        beta_max,
        fits,
        refits,
    })
}
