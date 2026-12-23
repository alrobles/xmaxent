//! Folded non-convex penalties (`MCP`, `SCAD`, `Group-MCP`, `Group-SCAD`) in
//! scale-invariant preconditioned coordinates via Local Linear Approximation (LLA).
//! Pair with `nonconvex_tau in [0.01, 0.05]` to eliminate Lasso shrinkage bias
//! on strong signals while preventing unpenalized recession-ray divergence.

use std::collections::BTreeMap;

use maxentrust::FeaturedSpace;

use crate::objective::{
    MaxentObjective, OptimizerKind, OptimizerOptions, OptimizerResult, PenaltyKind,
    optimize_featured_space_with_var0,
};

pub(crate) fn resolve_gamma(kind: PenaltyKind, gamma: f64) -> Result<f64, String> {
    match kind {
        PenaltyKind::Mcp | PenaltyKind::GroupMcp => {
            let g = if gamma <= 0.0 { 3.0 } else { gamma };
            if !g.is_finite() || g <= 1.0 {
                return Err("MCP requires gamma > 1.0".to_string());
            }
            Ok(g)
        }
        PenaltyKind::Scad | PenaltyKind::GroupScad => {
            let g = if gamma <= 0.0 { 3.7 } else { gamma };
            if !g.is_finite() || g <= 2.0 {
                return Err("SCAD requires gamma > 2.0".to_string());
            }
            Ok(g)
        }
        PenaltyKind::Lasso | PenaltyKind::Group => Ok(gamma),
    }
}

#[inline]
pub(crate) fn folded_weight_factor(
    u: f64,
    beta_tilde: f64,
    kind: PenaltyKind,
    gamma: f64,
    tau: f64,
) -> f64 {
    if beta_tilde <= 0.0 || !beta_tilde.is_finite() {
        return 1.0;
    }
    let a = u.abs();
    let raw = match kind {
        PenaltyKind::Mcp | PenaltyKind::GroupMcp => (1.0 - a / (gamma * beta_tilde)).max(0.0),
        PenaltyKind::Scad | PenaltyKind::GroupScad => {
            if a <= beta_tilde {
                1.0
            } else {
                ((gamma * beta_tilde - a) / ((gamma - 1.0) * beta_tilde)).max(0.0)
            }
        }
        PenaltyKind::Lasso | PenaltyKind::Group => 1.0,
    };
    raw.max(tau)
}

#[inline]
pub(crate) fn folded_penalty_value(
    u: f64,
    beta_tilde: f64,
    kind: PenaltyKind,
    gamma: f64,
    tau: f64,
) -> f64 {
    let a = u.abs();
    if a == 0.0 || beta_tilde <= 0.0 {
        return 0.0;
    }
    match kind {
        PenaltyKind::Mcp | PenaltyKind::GroupMcp => {
            let u_crit = (1.0 - tau) * gamma * beta_tilde;
            if a <= u_crit {
                beta_tilde * a - (a * a) / (2.0 * gamma)
            } else {
                let base = beta_tilde * u_crit - (u_crit * u_crit) / (2.0 * gamma);
                base + tau * beta_tilde * (a - u_crit)
            }
        }
        PenaltyKind::Scad | PenaltyKind::GroupScad => {
            if a <= beta_tilde {
                beta_tilde * a
            } else {
                let u_crit = (gamma - tau * (gamma - 1.0)) * beta_tilde;
                if a <= u_crit {
                    beta_tilde * beta_tilde
                        + (gamma * beta_tilde * (a - beta_tilde) - 0.5 * (a * a - beta_tilde * beta_tilde))
                            / (gamma - 1.0)
                } else {
                    let base = beta_tilde * beta_tilde
                        + (gamma * beta_tilde * (u_crit - beta_tilde)
                            - 0.5 * (u_crit * u_crit - beta_tilde * beta_tilde))
                            / (gamma - 1.0);
                    base + tau * beta_tilde * (a - u_crit)
                }
            }
        }
        PenaltyKind::Lasso | PenaltyKind::Group => beta_tilde * a,
    }
}

pub(crate) fn compute_folded_penalty(
    obj: &MaxentObjective<'_>,
    x_scaled: &[f64],
    kind: PenaltyKind,
    gamma: f64,
    tau: f64,
) -> f64 {
    let mut pen = obj.ridge_penalty(x_scaled);
    for &j in &obj.active_indices {
        if obj.groups[j] < 0 {
            let bt = obj.alpha * obj.base_scaled_beta[j];
            pen += folded_penalty_value(x_scaled[j], bt, kind, gamma, tau);
        }
    }
    for (&g, members) in &obj.group_members {
        let norm_g = members
            .iter()
            .map(|&j| x_scaled[j] * x_scaled[j])
            .sum::<f64>()
            .sqrt();
        let wt = obj.alpha * obj.base_group_weights[&g];
        pen += folded_penalty_value(norm_g, wt, kind, gamma, tau);
    }
    pen
}

pub fn minimize_nonconvex_lla(
    space: &mut FeaturedSpace,
    base_kind: OptimizerKind,
    opts: &OptimizerOptions,
    var0_cache: Option<&[f64]>,
) -> Result<OptimizerResult, String> {
    if !opts.nonconvex_tau.is_finite() || !(0.0..=1.0).contains(&opts.nonconvex_tau) {
        return Err("nonconvex_tau must be finite and in [0, 1]".to_string());
    }
    let gamma = resolve_gamma(opts.penalty_kind, opts.nonconvex_gamma)?;
    let tau = opts.nonconvex_tau;
    let nf = space.num_features();

    let owned_var0;
    let var0_ref: Option<&[f64]> = if opts.precondition && nf > 0 {
        if let Some(v0) = var0_cache {
            Some(v0)
        } else {
            let saved = space.lambdas_slice().to_vec();
            let zeros = vec![0.0; nf];
            let mut g0 = vec![0.0; nf];
            space.eval_loss_and_grad(&zeros, &[], &mut g0)?;
            let mut v0 = vec![0.0; nf];
            space.centered_variance_diag(&[], &mut v0)?;
            space.set_lambdas(&saved)?;
            owned_var0 = v0;
            Some(&owned_var0)
        }
    } else {
        None
    };

    let convex_kind = if opts.penalty_kind.is_grouped() {
        PenaltyKind::Group
    } else {
        PenaltyKind::Lasso
    };
    let mut stage_opts = opts.clone();
    stage_opts.penalty_kind = convex_kind;

    let mut total_iters = 0usize;
    let mut total_evals = 0usize;
    let mut total_inner = 0usize;
    let mut total_h_builds = 0usize;
    let mut total_h_reuses = 0usize;
    let mut total_ls = 0usize;
    let mut max_ws = 0usize;
    let mut total_h_sec = 0.0_f64;
    let mut total_sub_sec = 0.0_f64;
    let mut total_ls_sec = 0.0_f64;
    let mut last_res: Option<OptimizerResult> = None;

    let is_cold = space.lambdas_slice().iter().all(|&v| v == 0.0);
    if is_cold {
        let init_res = optimize_featured_space_with_var0(space, base_kind, &stage_opts, var0_ref)?;
        total_iters += init_res.iterations;
        total_evals += init_res.n_evals;
        total_inner += init_res.inner_iterations;
        total_h_builds += init_res.hessian_builds;
        total_h_reuses += init_res.hessian_reuses;
        total_ls += init_res.line_search_trials;
        max_ws = max_ws.max(init_res.max_working_set);
        total_h_sec += init_res.hessian_seconds;
        total_sub_sec += init_res.subproblem_seconds;
        total_ls_sec += init_res.line_search_seconds;
        last_res = Some(init_res);
    }

    let mut prev_coord_mult = if is_cold {
        vec![1.0_f64; nf]
    } else {
        vec![f64::NAN; nf]
    };
    let mut prev_group_mult: BTreeMap<i32, f64> = BTreeMap::new();
    let n_stages = opts.lla_steps.max(1);
    let mut stopped_by_dm = false;

    for _stage in 0..n_stages {
        let mut obj = crate::dispatch::build_scheduled_objective(space, opts, None, var0_ref)?;
        let x_cur = obj.initial_scaled_x();

        let mut coord_mult = vec![1.0_f64; nf];
        for &j in &obj.active_indices {
            if obj.groups[j] < 0 {
                let bt = obj.alpha * obj.base_scaled_beta[j];
                coord_mult[j] =
                    folded_weight_factor(x_cur[j], bt, opts.penalty_kind, gamma, tau);
            }
        }
        let mut group_mult = BTreeMap::new();
        for (&g, members) in &obj.group_members {
            let norm_g = members
                .iter()
                .filter(|&&j| obj.active[j])
                .map(|&j| x_cur[j] * x_cur[j])
                .sum::<f64>()
                .sqrt();
            let wt = obj.alpha * obj.base_group_weights[&g];
            group_mult.insert(
                g,
                folded_weight_factor(norm_g, wt, opts.penalty_kind, gamma, tau),
            );
        }

        let max_dm = coord_mult
            .iter()
            .zip(prev_coord_mult.iter())
            .map(|(&a, &b)| if b.is_finite() { (a - b).abs() } else { f64::INFINITY })
            .chain(
                group_mult
                    .iter()
                    .map(|(g, &v)| (v - prev_group_mult.get(g).copied().unwrap_or(1.0)).abs()),
            )
            .fold(0.0_f64, f64::max);

        obj.apply_penalty_multipliers(&coord_mult, &group_mult);
        let stage_res = crate::dispatch::dispatch_objective(&mut obj, base_kind, &stage_opts)?;
        total_iters += stage_res.iterations;
        total_evals += stage_res.n_evals;
        total_inner += stage_res.inner_iterations;
        total_h_builds += stage_res.hessian_builds;
        total_h_reuses += stage_res.hessian_reuses;
        total_ls += stage_res.line_search_trials;
        max_ws = max_ws.max(stage_res.max_working_set);
        total_h_sec += stage_res.hessian_seconds;
        total_sub_sec += stage_res.subproblem_seconds;
        total_ls_sec += stage_res.line_search_seconds;
        let done = stage_res.converged && max_dm < 1e-8;
        last_res = Some(stage_res);
        prev_coord_mult = coord_mult;
        prev_group_mult = group_mult;
        if done {
            stopped_by_dm = true;
            break;
        }
    }

    let mut res = last_res.ok_or("LLA produced no result")?;
    let mut obj_final = crate::dispatch::build_scheduled_objective(space, opts, None, var0_ref)?;
    let x_final: Vec<f64> = res
        .lambdas
        .iter()
        .zip(obj_final.scale.iter())
        .map(|(&l, &s)| l * s)
        .collect();
    let mut coord_mult_fin = vec![1.0_f64; nf];
    for &j in &obj_final.active_indices {
        if obj_final.groups[j] < 0 {
            let bt = obj_final.alpha * obj_final.base_scaled_beta[j];
            coord_mult_fin[j] =
                folded_weight_factor(x_final[j], bt, opts.penalty_kind, gamma, tau);
        }
    }
    let mut group_mult_fin = BTreeMap::new();
    for (&g, members) in &obj_final.group_members {
        let norm_g = members
            .iter()
            .filter(|&&j| obj_final.active[j])
            .map(|&j| x_final[j] * x_final[j])
            .sum::<f64>()
            .sqrt();
        let wt = obj_final.alpha * obj_final.base_group_weights[&g];
        group_mult_fin.insert(
            g,
            folded_weight_factor(norm_g, wt, opts.penalty_kind, gamma, tau),
        );
    }
    obj_final.apply_penalty_multipliers(&coord_mult_fin, &group_mult_fin);
    let mut g_fin = vec![0.0_f64; nf];
    let (smooth_fin, _) = obj_final.evaluate(&x_final, &mut g_fin)?;
    let mut pg_fin = vec![0.0_f64; nf];
    obj_final.pseudo_gradient(&x_final, &g_fin, &mut pg_fin);
    let true_kkt = obj_final.kkt_sup_norm(&pg_fin);
    let mut g_raw = vec![0.0_f64; nf];
    for &j in &obj_final.active_indices {
        g_raw[j] = (g_fin[j] - obj_final.ridge_diag[j] * x_final[j]) * obj_final.scale[j];
    }

    let folded_pen = compute_folded_penalty(&obj_final, &x_final, opts.penalty_kind, gamma, tau);
    res.unpenalized_loss = smooth_fin - obj_final.ridge_penalty(&x_final);
    res.penalty = folded_pen;
    res.loss = res.unpenalized_loss + folded_pen;
    res.kkt_residual = true_kkt;
    res.moment_residual = obj_final.moment_residual_raw(&g_raw);
    res.converged = res.converged && (true_kkt < opts.gradient_tolerance || (!stopped_by_dm && n_stages < 10));
    res.iterations = total_iters;
    res.n_evals = total_evals;
    res.inner_iterations = total_inner;
    res.hessian_builds = total_h_builds;
    res.hessian_reuses = total_h_reuses;
    res.line_search_trials = total_ls;
    res.max_working_set = max_ws;
    res.hessian_seconds = total_h_sec;
    res.subproblem_seconds = total_sub_sec;
    res.line_search_seconds = total_ls_sec;
    Ok(res)
}
