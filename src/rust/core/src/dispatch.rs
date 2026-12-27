//! Scheduled objective builder and optimizer dispatch.

use maxentrust::FeaturedSpace;

use crate::objective::{MaxentObjective, OptimizerKind, OptimizerOptions, OptimizerResult};
use crate::orthant_smooth::minimize_tmpn_orthant;
use crate::owlqn::minimize_owlqn;
use crate::proximal::{minimize_fista_bb, minimize_newton};
use crate::smooth_zero::{minimize_hadamard, minimize_irls_ridge, minimize_pseudo_huber};
use crate::vine_lkj::minimize_lkj_vine;
use crate::xsolver_bridge::{minimize_xsolver_newton_cg, minimize_xsolver_prox};

/// Construct a [`MaxentObjective`] with `beta_multiplier`, `min_deviation`,
/// and optional Phillips & Dudik (2008) `java_schedule` multipliers applied.
pub(crate) fn build_scheduled_objective<'a>(
    space: &'a mut FeaturedSpace,
    opts: &OptimizerOptions,
    fixed_override: Option<&[bool]>,
    var0_cache: Option<&[f64]>,
) -> Result<MaxentObjective<'a>, String> {
    space.set_sample_expectations_schedule(
        opts.beta_multiplier,
        opts.min_deviation,
        opts.java_schedule && opts.feature_kinds.is_empty(),
    )?;
    let fixed = fixed_override.unwrap_or(&opts.fixed_at_zero);
    let mut obj = MaxentObjective::new_full(
        space,
        fixed,
        &opts.sign_constraints,
        &opts.groups,
        opts.precondition,
        opts.alpha,
        var0_cache,
    )?;
    if opts.java_schedule && !opts.feature_kinds.is_empty() {
        let mults = crate::feature_gen::java_kind_multipliers(
            &opts.feature_kinds,
            obj.space.num_samples(),
        );
        obj.apply_base_multipliers(&mults);
    }
    Ok(obj)
}

/// Dispatch any [`OptimizerKind`] on a [`FeaturedSpace`], optionally reusing
/// a cached `var0` variance vector across a regularization path.
pub fn optimize_featured_space(
    space: &mut FeaturedSpace,
    kind: OptimizerKind,
    opts: &OptimizerOptions,
) -> Result<OptimizerResult, String> {
    optimize_featured_space_with_var0(space, kind, opts, None)
}

pub fn optimize_featured_space_with_var0(
    space: &mut FeaturedSpace,
    kind: OptimizerKind,
    opts: &OptimizerOptions,
    var0_cache: Option<&[f64]>,
) -> Result<OptimizerResult, String> {
    if kind == OptimizerKind::Sequential {
        if opts.fixed_at_zero.iter().any(|&v| v)
            || opts.sign_constraints.iter().any(|&s| s != 0)
            || opts.groups.iter().any(|&g| g >= 0)
            || (opts.alpha - 1.0).abs() > 1e-15
            || opts.penalty_kind.is_nonconvex()
            || opts.penalty_kind.is_grouped()
        {
            return Err(
                "sequential optimizer does not support fixed_at_zero, sign_constraints, groups, alpha < 1, or non-convex penalties"
                    .to_string(),
            );
        }
        let is_warm = space.lambdas_slice().iter().any(|&v| v != 0.0);
        let params = maxentrust::SequentialParams {
            max_iter: opts.max_iter,
            convergence_threshold: opts.convergence,
            beta_multiplier: opts.beta_multiplier,
            min_deviation: opts.min_deviation,
            disable_convergence_test: opts.convergence <= 0.0,
            java_reg_schedule: opts.java_schedule,
            ..maxentrust::SequentialParams::default()
        };
        let mut seq = maxentrust::Sequential::new(space, params)?;
        if is_warm {
            seq.set_warm_start(true);
        }
        let tr = seq.fit()?;
        let mut g = vec![0.0; space.num_features()];
        let (smooth, pen) = space.eval_loss_and_grad(&tr.lambdas, &[], &mut g)?;
        let obj = MaxentObjective::new(space, &[], &[], &[])?;
        let mut pg = vec![0.0; g.len()];
        obj.pseudo_gradient(&tr.lambdas, &g, &mut pg);
        let df = tr.lambdas.iter().filter(|&&v| v != 0.0).count();
        return Ok(OptimizerResult {
            optimizer: "sequential".to_string(),
            loss: smooth + pen,
            unpenalized_loss: smooth,
            penalty: pen,
            entropy: tr.entropy,
            log_normalizer: obj.space.log_normalizer(),
            loglik: obj.space.log_likelihood_multinomial(),
            nobs: obj.space.num_samples(),
            df,
            iterations: tr.iterations,
            converged: tr.converged,
            n_evals: tr.iterations,
            inner_iterations: 0,
            hessian_builds: 0,
            hessian_reuses: 0,
            line_search_trials: 0,
            max_working_set: 0,
            hessian_seconds: 0.0,
            subproblem_seconds: 0.0,
            line_search_seconds: 0.0,
            kkt_residual: obj.kkt_sup_norm(&pg),
            moment_residual: obj.moment_residual_raw(&g),
            smoothing_bias_bound: 0.0,
            lambdas: tr.lambdas,
        });
    }

    if opts.penalty_kind.is_nonconvex() {
        return crate::nonconvex::minimize_nonconvex_lla(space, kind, opts, var0_cache);
    }

    let mut obj = build_scheduled_objective(space, opts, None, var0_cache)?;
    dispatch_objective(&mut obj, kind, opts)
}

pub(crate) fn dispatch_objective(
    obj: &mut MaxentObjective<'_>,
    kind: OptimizerKind,
    opts: &OptimizerOptions,
) -> Result<OptimizerResult, String> {
    match kind {
        OptimizerKind::Sequential => {
            Err("sequential must be routed via optimize_featured_space".to_string())
        }
        OptimizerKind::Newton => minimize_newton(obj, opts),
        OptimizerKind::FistaBb => minimize_fista_bb(obj, opts),
        OptimizerKind::Owlqn => minimize_owlqn(obj, opts),
        OptimizerKind::TmpnOrthant => minimize_tmpn_orthant(obj, opts),
        OptimizerKind::PseudoHuber => minimize_pseudo_huber(obj, opts),
        OptimizerKind::IrlsRidge => minimize_irls_ridge(obj, opts),
        OptimizerKind::Hadamard => minimize_hadamard(obj, opts),
        OptimizerKind::LkjVine => minimize_lkj_vine(obj, opts),
        OptimizerKind::XsolverProx => minimize_xsolver_prox(obj, opts),
        OptimizerKind::XsolverNewtonCg => minimize_xsolver_newton_cg(obj, opts),
    }
}
