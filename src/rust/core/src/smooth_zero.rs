//! Route 4 (Smooth Singularity at Zero & Alternative Gradient Dynamics):
//! 1. `pseudo_huber`: phi_eps(x) = sqrt(x^2 + eps^2) - eps (C^inf, supports
//!    both eps->0 homotopy + CD polish AND smooth eps>0 Fisher/bilevel mode).
//! 2. `irls_ridge`: variational quadratic majorization |x| = min_{eta>0} 0.5*(x^2/eta + eta).
//! 3. `hadamard`: explicit non-convex ablation lambda_j = u_j * v_j via L-BFGS.

use std::collections::VecDeque;
use std::time::Instant;

use maxentrust::FeaturedSpace;

use crate::linalg::{cholesky_solve_spd, pcg_solve};
use crate::objective::{MaxentObjective, OptimizerOptions, OptimizerResult};
use crate::proximal::{build_result, minimize_newton};

/// Bilevel sensitivity `d(lambda_hat) / d(beta_multiplier)` and smooth Fisher
/// standard errors from the implicit function theorem on the `pseudo_huber` optimum.
#[derive(Debug, Clone)]
pub struct BilevelSensitivity {
    pub dlambda_dbeta_mult: Vec<f64>,
    pub smooth_se: Vec<f64>,
    pub smoothing_eps: f64,
}

#[inline]
fn ph_val_grad_hess(x: f64, eps: f64) -> (f64, f64, f64) {
    let r = (x * x + eps * eps).sqrt();
    let val = r - eps;
    let gp = x / r;
    let hp = (eps * eps) / (r * r * r);
    (val, gp, hp)
}

pub fn minimize_pseudo_huber(
    obj: &mut MaxentObjective<'_>,
    opts: &OptimizerOptions,
) -> Result<OptimizerResult, String> {
    if obj.has_groups() {
        return Err("pseudo_huber does not support group penalty".to_string());
    }
    let eps_schedule: Vec<f64> = if opts.homotopy {
        vec![1e-2, 1e-4, opts.smoothing_eps.clamp(1e-9, 1e-6)]
    } else {
        vec![opts.smoothing_eps.max(1e-9)]
    };

    let n = obj.dim();
    let mut x = obj.initial_scaled_x();
    let active_cols: Vec<usize> = (0..n).filter(|&j| obj.active[j]).collect();
    let m = active_cols.len();
    let mut g = vec![0.0; n];
    let (mut smooth, mut pen_l1) = obj.evaluate(&x, &mut g)?;

    let mut h_builds = 0usize;
    let mut ls_trials = 0usize;
    let mut h_sec = 0.0_f64;
    let mut sub_sec = 0.0_f64;
    let mut ls_sec = 0.0_f64;
    let mut iter_done = 0usize;
    let mut converged = false;

    let stage_budget = (opts.max_iter / eps_schedule.len().max(1)).max(15);
    let mut h = if m <= opts.cg_switch_threshold {
        vec![0.0; m * m]
    } else {
        Vec::new()
    };
    let mut diag_h = vec![0.0; m];
    let mut hv_buf = vec![0.0; m];
    let mut x_trial = vec![0.0_f64; n];

    for (stage_idx, &eps) in eps_schedule.iter().enumerate() {
        let is_last = stage_idx + 1 == eps_schedule.len();
        let stage_tol = if is_last {
            opts.gradient_tolerance
        } else {
            (opts.gradient_tolerance * 100.0).max(1e-4)
        };

        for _ in 0..stage_budget {
            if m == 0 {
                converged = true;
                break;
            }
            let beta = obj.beta_slice().to_vec();
            let mut g_eff = vec![0.0; m];
            let mut ph_sum = 0.0;
            for (a, &j) in active_cols.iter().enumerate() {
                let eps_j = eps * obj.scale[j];
                let (pv, pg_j, _) = ph_val_grad_hess(x[j], eps_j);
                ph_sum += beta[j] * pv;
                g_eff[a] = g[j] + beta[j] * pg_j;
            }
            let f_smooth = smooth + ph_sum;
            let eff_norm = g_eff
                .iter()
                .enumerate()
                .filter(|&(a, _)| {
                    let j = active_cols[a];
                    !(obj.sign_constraints[j] > 0 && x[j] <= 0.0 && g_eff[a] > 0.0)
                        && !(obj.sign_constraints[j] < 0 && x[j] >= 0.0 && g_eff[a] < 0.0)
                })
                .fold(0.0_f64, |acc, (a, &v)| acc.max((v * obj.scale[active_cols[a]]).abs()));

            if eff_norm < stage_tol {
                if is_last {
                    converged = true;
                }
                break;
            }

            let free_cols: Vec<usize> = active_cols
                .iter()
                .copied()
                .filter(|&j| {
                    let (_, pg_j, _) = ph_val_grad_hess(x[j], eps * obj.scale[j]);
                    let ge = g[j] + beta[j] * pg_j;
                    !(obj.sign_constraints[j] > 0 && x[j] <= 0.0 && ge > 0.0)
                        && !(obj.sign_constraints[j] < 0 && x[j] >= 0.0 && ge < 0.0)
                })
                .collect();
            let mf = free_cols.len();
            let mut g_free = vec![0.0; mf];
            for (a, &j) in free_cols.iter().enumerate() {
                let (_, pg_j, _) = ph_val_grad_hess(x[j], eps * obj.scale[j]);
                g_free[a] = g[j] + beta[j] * pg_j;
            }

            let d_sub = if mf == 0 {
                Vec::new()
            } else if mf > opts.cg_switch_threshold {
                let t0 = Instant::now();
                obj.centered_variance_diag(&free_cols, &mut diag_h[..mf])?;
                let max_diag = diag_h[..mf].iter().fold(0.0_f64, |acc, &d| acc.max(d));
                let nu = (1e-8 * max_diag).max(1e-12);
                let mut precond = vec![0.0; mf];
                let mut ph_diag = vec![0.0; mf];
                for (a, &j) in free_cols.iter().enumerate() {
                    let (_, _, ph_h) = ph_val_grad_hess(x[j], eps * obj.scale[j]);
                    let reg_h = beta[j] * ph_h + nu;
                    ph_diag[a] = reg_h;
                    precond[a] = diag_h[a] + reg_h;
                }
                let rhs: Vec<f64> = g_free.iter().map(|&v| -v).collect();
                let cg_tol = (0.1 * eff_norm).clamp(1e-9, 1e-2);
                let (sol, _) = pcg_solve(mf, &rhs, &precond, cg_tol, mf.min(120), |v, out| {
                    obj.hessian_vec_prod(&free_cols, v, &mut hv_buf[..mf])?;
                    for a in 0..mf {
                        out[a] = hv_buf[a] + ph_diag[a] * v[a];
                    }
                    Ok(())
                })?;
                sub_sec += t0.elapsed().as_secs_f64();
                sol
            } else {
                let t0 = Instant::now();
                if h.len() < mf * mf {
                    h.resize(mf * mf, 0.0);
                }
                obj.centered_gram_subset(&free_cols, &mut h[..mf * mf])?;
                let max_diag = (0..mf).fold(0.0_f64, |acc, a| acc.max(h[a * mf + a]));
                let nu = (1e-6 * max_diag).max(1e-10);
                for (a, &j) in free_cols.iter().enumerate() {
                    let (_, _, ph_h) = ph_val_grad_hess(x[j], eps * obj.scale[j]);
                    h[a * mf + a] += beta[j] * ph_h + nu;
                }
                h_sec += t0.elapsed().as_secs_f64();
                h_builds += 1;

                let t1 = Instant::now();
                let rhs: Vec<f64> = g_free.iter().map(|&v| -v).collect();
                let sol = cholesky_solve_spd(&h[..mf * mf], &rhs)?;
                sub_sec += t1.elapsed().as_secs_f64();
                sol
            };

            let t2 = Instant::now();
            let mut t = 1.0_f64;
            let mut accepted = false;
            let slope: f64 = g_free.iter().zip(d_sub.iter()).map(|(&gi, &di)| gi * di).sum();

            for _ in 0..30 {
                ls_trials += 1;
                x_trial.copy_from_slice(&x);
                for (a, &j) in free_cols.iter().enumerate() {
                    x_trial[j] += t * d_sub[a];
                }
                obj.project_feasible(&mut x_trial);
                let (s_n, _) = obj.evaluate_loss_only(&x_trial)?;
                let mut ph_n = 0.0;
                for &j in &active_cols {
                    let (pv, _, _) = ph_val_grad_hess(x_trial[j], eps * obj.scale[j]);
                    ph_n += obj.beta_slice()[j] * pv;
                }
                if s_n + ph_n <= f_smooth + 1e-4 * t * slope.min(0.0) {
                    x.copy_from_slice(&x_trial);
                    let (s_eval, p_l1_n) = obj.evaluate(&x, &mut g)?;
                    smooth = s_eval;
                    pen_l1 = p_l1_n;
                    accepted = true;
                    break;
                }
                t *= 0.5;
            }
            ls_sec += t2.elapsed().as_secs_f64();
            iter_done += 1;
            if !accepted {
                let _ = obj.evaluate(&x, &mut g)?;
                break;
            }
        }
    }

    let eps_final = *eps_schedule.last().unwrap_or(&1e-4);
    let mut bias_bound = 0.0;
    for &j in &active_cols {
        let (pv, _, _) = ph_val_grad_hess(x[j], eps_final * obj.scale[j]);
        bias_bound += obj.beta_slice()[j] * (x[j].abs() - pv).max(0.0);
    }

    // Optional CD polish in homotopy mode to snap near-zero weights to exact L1 KKT
    if opts.homotopy && opts.polish_cd {
        let x_raw = obj.to_raw_x(&x);
        obj.space.set_lambdas(&x_raw)?;
        let mut polish_opts = opts.clone();
        polish_opts.max_iter = 25;
        let res = minimize_newton(obj, &polish_opts)?;
        return Ok(OptimizerResult {
            optimizer: "pseudo_huber".to_string(),
            iterations: iter_done + res.iterations,
            hessian_builds: h_builds + res.hessian_builds,
            line_search_trials: ls_trials + res.line_search_trials,
            hessian_seconds: h_sec + res.hessian_seconds,
            subproblem_seconds: sub_sec + res.subproblem_seconds,
            line_search_seconds: ls_sec + res.line_search_seconds,
            smoothing_bias_bound: 0.0,
            ..res
        });
    }

    let mut pg = vec![0.0; n];
    obj.pseudo_gradient(&x, &g, &mut pg);
    let kkt = obj.kkt_sup_norm(&pg);
    let mut res = build_result(
        "pseudo_huber",
        obj,
        &x,
        &g,
        smooth,
        pen_l1,
        iter_done,
        converged,
        0,
        h_builds,
        0,
        ls_trials,
        m,
        h_sec,
        sub_sec,
        ls_sec,
        kkt,
    );
    res.smoothing_bias_bound = bias_bound;
    Ok(res)
}

/// Implicit bilevel sensitivity `d(lambda_hat)/d(beta_multiplier)` and smooth
/// Fisher standard errors at a `pseudo_huber` optimum, restricted to free
/// unconstrained coordinates (respecting `fixed_at_zero`, inactive features,
/// and `sign_constraints`).
#[allow(clippy::too_many_arguments)]
pub fn bilevel_beta_sensitivity(
    space: &mut FeaturedSpace,
    lambdas: &[f64],
    beta_multiplier: f64,
    min_deviation: f64,
    smoothing_eps: f64,
    fixed_at_zero: &[bool],
    sign_constraints: &[i8],
    precondition: bool,
    alpha: f64,
    java_schedule: bool,
    feature_kinds: &[String],
) -> Result<BilevelSensitivity, String> {
    if !beta_multiplier.is_finite() || beta_multiplier <= 0.0 {
        return Err("beta_multiplier must be finite and > 0".to_string());
    }
    let n = space.num_features();
    if lambdas.len() != n {
        return Err("lambdas length must equal num_features".to_string());
    }
    if lambdas.iter().any(|&v| !v.is_finite()) {
        return Err("lambdas must be finite".to_string());
    }
    if !fixed_at_zero.is_empty() && fixed_at_zero.len() != n {
        return Err("fixed_at_zero length must equal num_features".to_string());
    }
    if !sign_constraints.is_empty() && sign_constraints.len() != n {
        return Err("sign_constraints length must equal num_features".to_string());
    }

    let opts = OptimizerOptions {
        beta_multiplier,
        min_deviation,
        smoothing_eps,
        precondition,
        fixed_at_zero: fixed_at_zero.to_vec(),
        sign_constraints: sign_constraints.to_vec(),
        alpha,
        java_schedule,
        feature_kinds: feature_kinds.to_vec(),
        ..OptimizerOptions::default()
    };
    let mut obj = crate::dispatch::build_scheduled_objective(space, &opts, None, None)?;
    let x: Vec<f64> = lambdas
        .iter()
        .zip(obj.scale.iter())
        .map(|(&l, &s)| l * s)
        .collect();
    let mut g = vec![0.0; n];
    obj.evaluate(&x, &mut g)?;
    let eps = smoothing_eps.max(1e-9);
    let beta = obj.beta_slice().to_vec();

    let free: Vec<usize> = (0..n)
        .filter(|&j| {
            if !obj.active[j] {
                return false;
            }
            let sc = obj.sign_constraints[j];
            let (_, pg_j, _) = ph_val_grad_hess(x[j], eps * obj.scale[j]);
            let g_tot = g[j] + beta[j] * pg_j;
            !(sc > 0 && x[j] <= 0.0 && g_tot > 0.0)
                && !(sc < 0 && x[j] >= 0.0 && g_tot < 0.0)
        })
        .collect();

    let mut dlam_full = vec![0.0; n];
    let mut se_full = vec![0.0; n];
    let m_free = free.len();
    if m_free == 0 {
        return Ok(BilevelSensitivity {
            dlambda_dbeta_mult: dlam_full,
            smooth_se: se_full,
            smoothing_eps: eps,
        });
    }

    let mut h = vec![0.0; m_free * m_free];
    obj.centered_gram_subset(&free, &mut h)?;

    let inv_bm = 1.0 / beta_multiplier;
    let mut rhs = vec![0.0; m_free];
    for (a, &j) in free.iter().enumerate() {
        let (_, pg_j, ph_h) = ph_val_grad_hess(x[j], eps * obj.scale[j]);
        h[a * m_free + a] += beta[j] * ph_h + 1e-12;
        rhs[a] = -inv_bm * (beta[j] * pg_j + obj.ridge_diag[j] * x[j]);
    }

    let dx_sub = cholesky_solve_spd(&h, &rhs)?;
    let m_samples = (obj.space.num_samples().max(1)) as f64;
    let mut ej = vec![0.0; m_free];
    for (a, &j) in free.iter().enumerate() {
        dlam_full[j] = dx_sub[a] * obj.inv_scale[j];
        ej.fill(0.0);
        ej[a] = 1.0;
        let col = cholesky_solve_spd(&h, &ej)?;
        se_full[j] = obj.inv_scale[j] * (col[a].max(0.0) / m_samples).sqrt();
    }

    Ok(BilevelSensitivity {
        dlambda_dbeta_mult: dlam_full,
        smooth_se: se_full,
        smoothing_eps: eps,
    })
}

/// Route 4b: Variational IRLS / Adaptive Ridge (`|lambda_j| = min_{eta>0} 0.5*(lambda_j^2/eta + eta)`).
pub fn minimize_irls_ridge(
    obj: &mut MaxentObjective<'_>,
    opts: &OptimizerOptions,
) -> Result<OptimizerResult, String> {
    if obj.has_groups() {
        return Err("irls_ridge does not support group penalty".to_string());
    }
    let n = obj.dim();
    let mut x = obj.initial_scaled_x();
    let active_cols: Vec<usize> = (0..n).filter(|&j| obj.active[j]).collect();
    let m = active_cols.len();
    let mut g = vec![0.0; n];
    let (mut smooth, mut pen) = obj.evaluate(&x, &mut g)?;
    let mut pg = vec![0.0; n];
    obj.pseudo_gradient(&x, &g, &mut pg);
    let mut kkt = obj.kkt_sup_norm(&pg);

    let mut h_builds = 0usize;
    let mut ls_trials = 0usize;
    let mut h_sec = 0.0_f64;
    let mut sub_sec = 0.0_f64;
    let mut ls_sec = 0.0_f64;
    let mut iter_done = 0usize;
    let mut converged = kkt < opts.gradient_tolerance;

    let mut h = vec![0.0; m * m];
    let mut x_trial = vec![0.0_f64; n];

    for it in 0..opts.max_iter {
        if converged || m == 0 {
            if m == 0 {
                converged = true;
            }
            break;
        }
        let delta = (1e-2 * 0.5_f64.powi((it as i32).min(26))).max(1e-10);
        let beta = obj.beta_slice().to_vec();
        let mut g_ridge = vec![0.0; m];
        let mut diag_ridge = vec![0.0; m];
        for (a, &j) in active_cols.iter().enumerate() {
            let eta = (x[j] * x[j] + delta * delta).sqrt();
            let w_j = beta[j] / eta;
            diag_ridge[a] = w_j;
            g_ridge[a] = g[j] + w_j * x[j];
        }

        let t0 = Instant::now();
        obj.centered_gram_subset(&active_cols, &mut h)?;
        let max_diag = (0..m).fold(0.0_f64, |acc, a| acc.max(h[a * m + a]));
        let nu = (1e-8 * max_diag).max(1e-12);
        for a in 0..m {
            h[a * m + a] += diag_ridge[a] + nu;
        }
        h_sec += t0.elapsed().as_secs_f64();
        h_builds += 1;

        let t1 = Instant::now();
        let rhs: Vec<f64> = g_ridge.iter().map(|&v| -v).collect();
        let d_sub = cholesky_solve_spd(&h, &rhs)?;
        sub_sec += t1.elapsed().as_secs_f64();

        let t2 = Instant::now();
        let f_cur = smooth + pen;
        let mut t = 1.0_f64;
        let mut accepted = false;
        for _ in 0..30 {
            ls_trials += 1;
            x_trial.copy_from_slice(&x);
            for (a, &j) in active_cols.iter().enumerate() {
                x_trial[j] += t * d_sub[a];
            }
            obj.project_feasible(&mut x_trial);
            let (s_n, p_n) = obj.evaluate_loss_only(&x_trial)?;
            if s_n + p_n <= f_cur + 1e-12 {
                x.copy_from_slice(&x_trial);
                let (s_eval, p_eval) = obj.evaluate(&x, &mut g)?;
                smooth = s_eval;
                pen = p_eval;
                accepted = true;
                break;
            }
            t *= 0.5;
        }
        ls_sec += t2.elapsed().as_secs_f64();
        iter_done += 1;
        if !accepted {
            let _ = obj.evaluate(&x, &mut g)?;
            break;
        }

        // KKT zero-snapping for inactive near-zero coordinates when delta <= 1e-4
        if delta <= 1e-4 {
            let snap_tol = (1000.0 * delta).max(1e-4);
            let mut x_snap = x.clone();
            let mut snapped = false;
            for &j in &active_cols {
                if x_snap[j] != 0.0 && x_snap[j].abs() <= snap_tol && g[j].abs() < beta[j] - 1e-12
                {
                    x_snap[j] = 0.0;
                    snapped = true;
                }
            }
            if snapped {
                let (s_snap, p_snap) = obj.evaluate_loss_only(&x_snap)?;
                if s_snap + p_snap <= smooth + pen + 1e-12 {
                    x = x_snap;
                    let (s_eval, p_eval) = obj.evaluate(&x, &mut g)?;
                    smooth = s_eval;
                    pen = p_eval;
                }
            }
        }
        obj.pseudo_gradient(&x, &g, &mut pg);
        kkt = obj.kkt_sup_norm(&pg);

        if kkt < opts.gradient_tolerance {
            converged = true;
            break;
        }
        if delta <= 1e-8 && (f_cur - (smooth + pen)).abs() <= 1e-13 {
            break;
        }
    }

    if !converged && opts.polish_cd {
        obj.space.set_lambdas(&obj.to_raw_x(&x))?;
        let mut polish_opts = opts.clone();
        polish_opts.max_iter = 15;
        let mut p_res = minimize_newton(obj, &polish_opts)?;
        p_res.optimizer = "irls_ridge".to_string();
        p_res.iterations += iter_done;
        p_res.hessian_builds += h_builds;
        p_res.line_search_trials += ls_trials;
        p_res.hessian_seconds += h_sec;
        p_res.subproblem_seconds += sub_sec;
        p_res.line_search_seconds += ls_sec;
        return Ok(p_res);
    }

    Ok(build_result(
        "irls_ridge",
        obj,
        &x,
        &g,
        smooth,
        pen,
        iter_done,
        converged,
        0,
        h_builds,
        0,
        ls_trials,
        m,
        h_sec,
        sub_sec,
        ls_sec,
        kkt,
    ))
}

/// Route 4c (Experimental Non-Convex Ablation): Hadamard parameterization `lambda_j = u_j * v_j`
/// with smooth quadratic penalty `0.5 * beta_j * (u_j^2 + v_j^2)` minimized via L-BFGS.
pub fn minimize_hadamard(
    obj: &mut MaxentObjective<'_>,
    opts: &OptimizerOptions,
) -> Result<OptimizerResult, String> {
    if obj.has_groups() {
        return Err("hadamard does not support group penalty".to_string());
    }
    if obj.sign_constraints.iter().any(|&s| s != 0) {
        return Err("hadamard ablation does not support sign_constraints".to_string());
    }
    let n = obj.dim();
    let x0 = obj.initial_scaled_x();
    let mut u = vec![0.0; n];
    let mut v = vec![0.0; n];
    for j in 0..n {
        if !obj.active[j] {
            continue;
        }
        if x0[j] == 0.0 {
            u[j] = 1e-2;
            v[j] = 0.0;
        } else {
            let s = x0[j].abs().sqrt();
            u[j] = s;
            v[j] = if x0[j] >= 0.0 { s } else { -s };
        }
    }

    let mut lam: Vec<f64> = (0..n).map(|j| u[j] * v[j]).collect();
    let mut g_lam = vec![0.0; n];
    let (mut smooth, mut pen_l1) = obj.evaluate(&lam, &mut g_lam)?;
    let mut f_had = hadamard_obj(obj, &u, &v, smooth);
    let mut grad_uv = hadamard_grad(obj, &u, &v, &g_lam);

    let m_mem = opts.lbfgs_memory.max(1);
    let mut s_hist: VecDeque<Vec<f64>> = VecDeque::with_capacity(m_mem);
    let mut y_hist: VecDeque<Vec<f64>> = VecDeque::with_capacity(m_mem);
    let mut rho_hist: VecDeque<f64> = VecDeque::with_capacity(m_mem);
    let mut ls_trials = 0usize;
    let mut ls_sec = 0.0_f64;
    let mut iter_done = 0usize;
    let mut converged = false;

    for _ in 0..opts.max_iter {
        let g_norm = grad_uv.iter().fold(0.0_f64, |a, &val| a.max(val.abs()));
        if g_norm < opts.gradient_tolerance {
            converged = true;
            break;
        }
        let dir = crate::owlqn::lbfgs_direction_pub(&grad_uv, &s_hist, &y_hist, &rho_hist);
        let slope: f64 = grad_uv.iter().zip(dir.iter()).map(|(&gi, &di)| gi * di).sum();
        if slope >= 0.0 {
            break;
        }

        let t0 = Instant::now();
        let mut t = 1.0_f64;
        let mut accepted = false;
        let mut u_t = u.clone();
        let mut v_t = v.clone();
        let mut lam_t = lam.clone();
        let mut g_t = g_lam.clone();
        let mut smooth_t = smooth;
        let mut pen_t = pen_l1;
        let mut f_t = f_had;

        for _ in 0..30 {
            ls_trials += 1;
            for j in 0..n {
                u_t[j] = u[j] + t * dir[j];
                v_t[j] = v[j] + t * dir[n + j];
                lam_t[j] = u_t[j] * v_t[j];
            }
            obj.project_feasible(&mut lam_t);
            let (s_n, p_n) = obj.evaluate(&lam_t, &mut g_t)?;
            let fn_h = hadamard_obj(obj, &u_t, &v_t, s_n);
            if fn_h <= f_had + 1e-4 * t * slope {
                accepted = true;
                smooth_t = s_n;
                pen_t = p_n;
                f_t = fn_h;
                break;
            }
            t *= 0.5;
        }
        ls_sec += t0.elapsed().as_secs_f64();
        if !accepted {
            break;
        }

        let grad_next = hadamard_grad(obj, &u_t, &v_t, &g_t);
        let s_vec: Vec<f64> = (0..n)
            .map(|j| u_t[j] - u[j])
            .chain((0..n).map(|j| v_t[j] - v[j]))
            .collect();
        let y_vec: Vec<f64> = grad_next
            .iter()
            .zip(grad_uv.iter())
            .map(|(&gn, &go)| gn - go)
            .collect();
        let sy: f64 = s_vec.iter().zip(y_vec.iter()).map(|(&a, &b)| a * b).sum();
        if sy > 1e-12 {
            if s_hist.len() == m_mem {
                s_hist.pop_front();
                y_hist.pop_front();
                rho_hist.pop_front();
            }
            s_hist.push_back(s_vec);
            y_hist.push_back(y_vec);
            rho_hist.push_back(1.0 / sy);
        }

        u = u_t;
        v = v_t;
        lam = lam_t;
        g_lam = g_t;
        smooth = smooth_t;
        pen_l1 = pen_t;
        f_had = f_t;
        grad_uv = grad_next;
        iter_done += 1;
    }

    for v in lam.iter_mut().take(n) {
        if v.abs() < 1e-9 {
            *v = 0.0;
        }
    }
    let (s_n, p_n) = obj.evaluate(&lam, &mut g_lam)?;
    let mut pg = vec![0.0; n];
    obj.pseudo_gradient(&lam, &g_lam, &mut pg);
    let kkt = obj.kkt_sup_norm(&pg);

    Ok(build_result(
        "hadamard",
        obj,
        &lam,
        &g_lam,
        s_n,
        p_n,
        iter_done,
        converged,
        0,
        0,
        0,
        ls_trials,
        n,
        0.0,
        0.0,
        ls_sec,
        kkt,
    ))
}

fn hadamard_obj(obj: &MaxentObjective<'_>, u: &[f64], v: &[f64], smooth: f64) -> f64 {
    let beta = obj.beta_slice();
    let reg: f64 = (0..u.len())
        .filter(|&j| obj.active[j])
        .map(|j| 0.5 * beta[j] * (u[j] * u[j] + v[j] * v[j]))
        .sum();
    smooth + reg
}

fn hadamard_grad(obj: &MaxentObjective<'_>, u: &[f64], v: &[f64], g_lam: &[f64]) -> Vec<f64> {
    let n = u.len();
    let beta = obj.beta_slice();
    let mut out = vec![0.0; 2 * n];
    for j in 0..n {
        if !obj.active[j] {
            continue;
        }
        out[j] = g_lam[j] * v[j] + beta[j] * u[j];
        out[n + j] = g_lam[j] * u[j] + beta[j] * v[j];
    }
    out
}
