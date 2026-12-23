//! Collinearity-immune multi-solver benchmark harness and unit tests.

use std::time::Instant;

use maxentrust::FeaturedSpace;

use crate::feature_gen::java_kind_multipliers;
use crate::objective::{MaxentObjective, OptimizerKind, OptimizerOptions, optimize_featured_space};

#[derive(Debug, Clone)]
pub struct SolverBenchmarkRow {
    pub optimizer: String,
    pub wall_seconds: f64,
    pub loss: f64,
    pub primal_gap: f64,
    pub kkt_residual: f64,
    pub moment_residual: f64,
    pub kl_to_ref: f64,
    pub df: usize,
    pub support_jaccard: f64,
    pub iterations: usize,
    pub n_evals: usize,
    pub converged: bool,
    pub smoothing_bias_bound: f64,
}

fn kl_divergence(p: &[f64], q: &[f64]) -> f64 {
    let mut kl = 0.0;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        if pi > 1e-30 {
            let q_safe = qi.max(1e-30);
            kl += pi * (pi.ln() - q_safe.ln());
        }
    }
    kl.max(0.0)
}

fn support_jaccard(a: &[f64], b: &[f64], thresh: f64) -> f64 {
    let mut inter = 0usize;
    let mut union = 0usize;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let sa = va.abs() > thresh;
        let sb = vb.abs() > thresh;
        if sa && sb {
            inter += 1;
        }
        if sa || sb {
            union += 1;
        }
    }
    if union == 0 {
        1.0
    } else {
        (inter as f64) / (union as f64)
    }
}

/// Run a list of [`OptimizerKind`] solvers from zero lambdas on `space` and
/// compare all metrics against a tight `Newton` reference (`1e-11` KKT).
pub fn benchmark_all_solvers(
    space: &mut FeaturedSpace,
    kinds: &[OptimizerKind],
    base_opts: &OptimizerOptions,
) -> Result<Vec<SolverBenchmarkRow>, String> {
    let nf = space.num_features();
    let zeros = vec![0.0; nf];

    // High-precision Newton reference
    space.set_lambdas(&zeros)?;
    let mut ref_opts = base_opts.clone();
    ref_opts.gradient_tolerance = 1e-11;
    ref_opts.convergence = 1e-12;
    let ref_res = optimize_featured_space(space, OptimizerKind::Newton, &ref_opts)?;
    let q_ref = space.get_weights();

    let mut rows = Vec::with_capacity(kinds.len());
    for &kind in kinds {
        space.set_lambdas(&zeros)?;
        let t0 = Instant::now();
        let res = optimize_featured_space(space, kind, base_opts)?;
        let wall = t0.elapsed().as_secs_f64();
        let q_hat = space.get_weights();
        let mut eval_obj = MaxentObjective::new_full(
            space,
            &base_opts.fixed_at_zero,
            &base_opts.sign_constraints,
            &base_opts.groups,
            base_opts.precondition,
            base_opts.alpha,
            None,
        )?;
        if base_opts.java_schedule && !base_opts.feature_kinds.is_empty() {
            let mults = java_kind_multipliers(&base_opts.feature_kinds, eval_obj.space.num_samples());
            eval_obj.apply_base_multipliers(&mults);
        }
        let x_scaled: Vec<f64> = res
            .lambdas
            .iter()
            .zip(eval_obj.scale.iter())
            .map(|(&l, &s)| l * s)
            .collect();
        let mut grad_buf = vec![0.0; nf];
        let (smooth_loss, pen_conv) = eval_obj.evaluate(&x_scaled, &mut grad_buf)?;
        let total_loss = if base_opts.penalty_kind.is_nonconvex() {
            let gamma = crate::nonconvex::resolve_gamma(
                base_opts.penalty_kind,
                base_opts.nonconvex_gamma,
            )?;
            let folded = crate::nonconvex::compute_folded_penalty(
                &eval_obj,
                &x_scaled,
                base_opts.penalty_kind,
                gamma,
                base_opts.nonconvex_tau,
            );
            (smooth_loss - eval_obj.ridge_penalty(&x_scaled)) + folded
        } else {
            smooth_loss + pen_conv
        };

        rows.push(SolverBenchmarkRow {
            optimizer: res.optimizer,
            wall_seconds: wall,
            loss: total_loss,
            primal_gap: total_loss - ref_res.loss,
            kkt_residual: res.kkt_residual,
            moment_residual: res.moment_residual,
            kl_to_ref: kl_divergence(&q_ref, &q_hat),
            df: res.df,
            support_jaccard: support_jaccard(&res.lambdas, &ref_res.lambdas, 1e-7),
            iterations: res.iterations,
            n_evals: res.n_evals,
            converged: res.converged,
            smoothing_bias_bound: res.smoothing_bias_bound,
        });
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::refit::relaxed_refit;
    use crate::smooth_zero::bilevel_beta_sensitivity;
    use crate::splines::{ExtendedFeatureSpec, generate_extended_features};

    fn make_test_space(types: &[&str]) -> (FeaturedSpace, Vec<i8>, Vec<i32>) {
        let n = 80;
        let env1: Vec<f64> = (0..n).map(|i| (i as f64) / (n as f64)).collect();
        let env2: Vec<f64> = (0..n).map(|i| ((i * 7 % n) as f64) / (n as f64)).collect();
        let spec = ExtendedFeatureSpec {
            types: types.iter().map(|s| s.to_string()).collect(),
            n_hinges: 5,
            n_thresholds: 5,
            n_splines: 5,
            spline_degree: 3,
            ..ExtendedFeatureSpec::default()
        };
        let (feats, meta) = generate_extended_features(
            &[env1, env2],
            &["bio1".to_string(), "bio12".to_string()],
            &spec,
        )
        .unwrap();
        let sc: Vec<i8> = meta.iter().map(|m| m.sign_constraint).collect();
        let grp: Vec<i32> = meta
            .iter()
            .map(|m| {
                if m.requires_group {
                    m.var_index.unwrap_or(0) as i32
                } else {
                    -1
                }
            })
            .collect();
        let occ: Vec<usize> = (60..n).step_by(2).collect();
        let fs = FeaturedSpace::new(n, occ, feats, None).unwrap();
        (fs, sc, grp)
    }

    #[test]
    fn all_convex_routes_agree_in_density_and_objective() {
        let (mut fs, _, _) = make_test_space(&["linear", "quadratic", "hinge"]);
        let opts = OptimizerOptions {
            max_iter: 400,
            beta_multiplier: 1.0,
            gradient_tolerance: 1e-6,
            ..OptimizerOptions::default()
        };
        let kinds = [
            OptimizerKind::Newton,
            OptimizerKind::LkjVine,
            OptimizerKind::Owlqn,
            OptimizerKind::TmpnOrthant,
            OptimizerKind::PseudoHuber,
            OptimizerKind::IrlsRidge,
            OptimizerKind::FistaBb,
            OptimizerKind::Sequential,
        ];
        let rows = benchmark_all_solvers(&mut fs, &kinds, &opts).unwrap();
        for r in &rows {
            if matches!(
                r.optimizer.as_str(),
                "newton" | "lkj_vine" | "owlqn" | "tmpn_orthant" | "pseudo_huber" | "irls_ridge"
            ) {
                assert!(
                    r.kl_to_ref < 1e-8 && r.primal_gap.abs() < 1e-6,
                    "{} failed parity: kl={} gap={} kkt={}",
                    r.optimizer,
                    r.kl_to_ref,
                    r.primal_gap,
                    r.kkt_residual
                );
            }
        }
    }

    #[test]
    fn ispline_and_group_lasso_and_bilevel_sensitivity_work() {
        let (mut fs_iso, sc, _) = make_test_space(&["ispline"]);
        let opts_iso = OptimizerOptions {
            sign_constraints: sc.clone(),
            ..OptimizerOptions::default()
        };
        for kind in [
            OptimizerKind::Newton,
            OptimizerKind::Owlqn,
            OptimizerKind::TmpnOrthant,
            OptimizerKind::PseudoHuber,
        ] {
            fs_iso.set_lambdas(&vec![0.0; fs_iso.num_features()]).unwrap();
            let res = optimize_featured_space(&mut fs_iso, kind, &opts_iso).unwrap();
            assert!(
                res.lambdas.iter().all(|&v| v >= -1e-12),
                "{} violated non-negativity",
                res.optimizer
            );
        }

        let (mut fs_grp, _, grp) = make_test_space(&["bspline"]);
        let opts_grp = OptimizerOptions {
            groups: grp,
            beta_multiplier: 1.5,
            ..OptimizerOptions::default()
        };
        let r_grp = optimize_featured_space(&mut fs_grp, OptimizerKind::Newton, &opts_grp).unwrap();
        assert!(r_grp.converged);

        // Relaxed refit works cleanly
        let refit = relaxed_refit(&mut fs_grp, &r_grp.lambdas, &[], 200).unwrap();
        assert!(refit.loglik.is_finite());

        // Bilevel sensitivity on smooth pseudo_huber matches finite differences
        let (mut fs_ph, _, _) = make_test_space(&["linear"]);
        let mut ph_opts = OptimizerOptions {
            homotopy: false,
            polish_cd: false,
            smoothing_eps: 1e-2,
            gradient_tolerance: 1e-10,
            beta_multiplier: 1.0,
            ..OptimizerOptions::default()
        };
        let fit0 = optimize_featured_space(&mut fs_ph, OptimizerKind::PseudoHuber, &ph_opts).unwrap();
        let sens = bilevel_beta_sensitivity(&mut fs_ph, &fit0.lambdas, 1.0, 0.001, 1e-2, &[], &[]).unwrap();

        let h = 1e-4;
        ph_opts.beta_multiplier = 1.0 + h;
        fs_ph.set_lambdas(&[0.0, 0.0]).unwrap();
        let fit_p = optimize_featured_space(&mut fs_ph, OptimizerKind::PseudoHuber, &ph_opts).unwrap();
        ph_opts.beta_multiplier = 1.0 - h;
        fs_ph.set_lambdas(&[0.0, 0.0]).unwrap();
        let fit_m = optimize_featured_space(&mut fs_ph, OptimizerKind::PseudoHuber, &ph_opts).unwrap();
        for j in 0..2 {
            let fd = (fit_p.lambdas[j] - fit_m.lambdas[j]) / (2.0 * h);
            assert!(
                (sens.dlambda_dbeta_mult[j] - fd).abs() < 1e-4,
                "dlam[{j}]={} fd={fd}",
                sens.dlambda_dbeta_mult[j]
            );
        }
    }
}
