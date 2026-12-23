//! Route 3 (Smooth Orthant Decomposition: `lambda = lambda^+ - lambda^-`, `lambda^\pm >= 0`):
//! Bertsekas (1982) Two-Metric Projected Newton (TMPN) with exact post-step
//! complementarity contraction `m_j = min(lambda_j^+, lambda_j^-)`:
//! leaves `lambda` invariant and strictly reduces L1 loss by `2 * beta_j * m_j`,
//! preserving Armijo descent without any artificial `rho` penalty.

use std::time::Instant;

use crate::linalg::cholesky_solve_spd;
use crate::objective::{MaxentObjective, OptimizerOptions, OptimizerResult};
use crate::proximal::build_result;

pub fn minimize_tmpn_orthant(
    obj: &mut MaxentObjective<'_>,
    opts: &OptimizerOptions,
) -> Result<OptimizerResult, String> {
    if obj.has_groups() {
        return Err("group penalty requires optimizer = 'newton' or 'fista_bb'".to_string());
    }
    let n = obj.dim();
    let x0 = obj.initial_scaled_x();
    let mut lp = vec![0.0; n];
    let mut lm = vec![0.0; n];
    for j in 0..n {
        if !obj.active[j] {
            continue;
        }
        if x0[j] > 0.0 && obj.sign_constraints[j] >= 0 {
            lp[j] = x0[j];
        } else if x0[j] < 0.0 && obj.sign_constraints[j] <= 0 {
            lm[j] = -x0[j];
        }
    }

    let mut lam: Vec<f64> = (0..n).map(|j| lp[j] - lm[j]).collect();
    let mut g = vec![0.0; n];
    let (mut smooth, mut pen) = obj.evaluate(&lam, &mut g)?;
    let mut f = smooth + pen;
    let mut pg = vec![0.0; n];
    obj.pseudo_gradient(&lam, &g, &mut pg);
    let mut kkt = obj.kkt_sup_norm(&pg);

    let mut h_builds = 0usize;
    let mut ls_trials = 0usize;
    let mut max_ws = 0usize;
    let mut h_sec = 0.0_f64;
    let mut sub_sec = 0.0_f64;
    let mut ls_sec = 0.0_f64;
    let mut iter_done = 0usize;
    let mut converged = kkt < opts.gradient_tolerance;

    let mut diag_h = vec![0.0; n];
    let mut lp_trial = vec![0.0; n];
    let mut lm_trial = vec![0.0; n];
    let mut lam_trial = vec![0.0; n];

    for _ in 0..opts.max_iter {
        if converged {
            break;
        }
        let beta = obj.beta_slice().to_vec();
        let proj_res = (0..n).fold(0.0_f64, |acc, j| {
            if !obj.active[j] {
                return acc;
            }
            let gp = g[j] + beta[j];
            let gm = -g[j] + beta[j];
            let rp = if obj.sign_constraints[j] >= 0 {
                (lp[j] - (lp[j] - gp).max(0.0)).abs()
            } else {
                0.0
            };
            let rm = if obj.sign_constraints[j] <= 0 {
                (lm[j] - (lm[j] - gm).max(0.0)).abs()
            } else {
                0.0
            };
            acc.max(rp).max(rm)
        });
        let eps_b = (1e-3_f64).min(0.5 * proj_res.max(1e-12));

        // Fast O(NJ) diagonal curvature for boundary diagonal-metric step
        let t0 = Instant::now();
        obj.centered_variance_diag(&[], &mut diag_h)?;
        let mut max_diag = 0.0_f64;
        for dh in &mut diag_h {
            *dh = dh.max(0.0);
            max_diag = max_diag.max(*dh);
        }
        let nu = (1e-6 * max_diag).max(1e-8);

        // Bertsekas two-metric split:
        //   F (interior): z_k > eps_b  -> coupled damped Newton
        //   B (boundary): 0 <= z_k <= eps_b -> diagonal-metric projected step
        let mut free_cols: Vec<usize> = Vec::new();
        let mut free_sign: Vec<f64> = Vec::new();
        let mut dir_p = vec![0.0; n];
        let mut dir_m = vec![0.0; n];

        for j in 0..n {
            if !obj.active[j] {
                continue;
            }
            let gp = g[j] + beta[j];
            let gm = -g[j] + beta[j];
            let d_scale = diag_h[j] + nu;

            if obj.sign_constraints[j] >= 0 {
                if lp[j] > eps_b {
                    free_cols.push(j);
                    free_sign.push(1.0);
                } else if !(lp[j] == 0.0 && gp >= 0.0) {
                    dir_p[j] = -gp / d_scale;
                }
            }
            if obj.sign_constraints[j] <= 0 {
                if lm[j] > eps_b {
                    free_cols.push(j);
                    free_sign.push(-1.0);
                } else if !(lm[j] == 0.0 && gm >= 0.0) {
                    dir_m[j] = -gm / d_scale;
                }
            }
        }

        let m = free_cols.len();
        max_ws = max_ws.max(m);
        if m > 0 {
            let mut h_sub = vec![0.0; m * m];
            obj.centered_gram_subset(&free_cols, &mut h_sub)?;
            for a in 0..m {
                for b in 0..m {
                    h_sub[b * m + a] *= free_sign[a] * free_sign[b];
                }
                h_sub[a * m + a] += nu;
            }
            h_sec += t0.elapsed().as_secs_f64();
            h_builds += 1;

            let t1 = Instant::now();
            let mut rhs = vec![0.0; m];
            for (a, &j) in free_cols.iter().enumerate() {
                rhs[a] = -(free_sign[a] * g[j] + beta[j]);
            }
            let step_free = cholesky_solve_spd(&h_sub, &rhs)?;
            for (a, &j) in free_cols.iter().enumerate() {
                if free_sign[a] > 0.0 {
                    dir_p[j] = step_free[a];
                } else {
                    dir_m[j] = step_free[a];
                }
            }
            sub_sec += t1.elapsed().as_secs_f64();
        } else {
            h_sec += t0.elapsed().as_secs_f64();
        }

        let t2 = Instant::now();
        let mut t = 1.0_f64;
        let mut accepted = false;
        let mut f_new = f;
        let mut smooth_new = smooth;
        let mut pen_new = pen;

        for _ in 0..35 {
            ls_trials += 1;
            for j in 0..n {
                lp_trial[j] = if obj.active[j] && obj.sign_constraints[j] >= 0 {
                    (lp[j] + t * dir_p[j]).max(0.0)
                } else {
                    0.0
                };
                lm_trial[j] = if obj.active[j] && obj.sign_constraints[j] <= 0 {
                    (lm[j] + t * dir_m[j]).max(0.0)
                } else {
                    0.0
                };
                // Exact complementarity contraction: preserves lambda, strictly lowers L1
                let mj = lp_trial[j].min(lm_trial[j]);
                lp_trial[j] -= mj;
                lm_trial[j] -= mj;
                lam_trial[j] = lp_trial[j] - lm_trial[j];
            }
            let (s_n, p_n) = obj.evaluate_loss_only(&lam_trial)?;
            let fn_cand = s_n + p_n;
            let slope: f64 = (0..n)
                .map(|j| {
                    let gp = g[j] + beta[j];
                    let gm = -g[j] + beta[j];
                    gp * (lp_trial[j] - lp[j]) + gm * (lm_trial[j] - lm[j])
                })
                .sum();
            if fn_cand <= f + 1e-4 * slope.min(0.0) && fn_cand <= f {
                accepted = true;
                f_new = fn_cand;
                smooth_new = s_n;
                pen_new = p_n;
                break;
            }
            t *= 0.5;
        }
        ls_sec += t2.elapsed().as_secs_f64();

        if !accepted {
            let _ = obj.evaluate(&lam, &mut g)?;
            break;
        }

        lp.copy_from_slice(&lp_trial);
        lm.copy_from_slice(&lm_trial);
        lam.copy_from_slice(&lam_trial);
        let (s_eval, p_eval) = obj.evaluate(&lam, &mut g)?;
        f = s_eval + p_eval;
        smooth = s_eval;
        pen = p_eval;
        let _ = (f_new, smooth_new, pen_new);
        obj.pseudo_gradient(&lam, &g, &mut pg);
        kkt = obj.kkt_sup_norm(&pg);
        iter_done += 1;

        if kkt < opts.gradient_tolerance {
            converged = true;
            break;
        }
    }

    Ok(build_result(
        "tmpn_orthant",
        obj,
        &lam,
        &g,
        smooth,
        pen,
        iter_done,
        converged,
        0,
        h_builds,
        0,
        ls_trials,
        max_ws,
        h_sec,
        sub_sec,
        ls_sec,
        kkt,
    ))
}
