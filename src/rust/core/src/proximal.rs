//! Route 1 (Proximal Operator):
//! `newton`: Proximal-Newton Active-Set (Yuan, Ho & Lin 2012) with damped
//! pre-centered Gram, `W <= W_prev` subset compaction, exact 1D Hebden
//! secular Group-Lasso solver, and matrix-free Newton-CG fallback.

use std::time::Instant;

pub use crate::anderson::minimize_fista_bb;
use crate::linalg::{
    pcg_solve, soft_threshold, solve_group_secular_eigen, symmetric_jacobi_eigen,
};
use crate::objective::{MaxentObjective, OptimizerOptions, OptimizerResult};

/// If `sub` (sorted ascending) is a subset of `sup` (sorted ascending), return
/// the 0-based positions in `sup` for each element of `sub`.
pub(crate) fn subset_positions(sub: &[usize], sup: &[usize]) -> Option<Vec<usize>> {
    if sub.len() > sup.len() {
        return None;
    }
    let mut pos = Vec::with_capacity(sub.len());
    let mut p = 0usize;
    for &s in sub {
        while p < sup.len() && sup[p] < s {
            p += 1;
        }
        if p >= sup.len() || sup[p] != s {
            return None;
        }
        pos.push(p);
        p += 1;
    }
    Some(pos)
}

pub fn minimize_newton(
    obj: &mut MaxentObjective<'_>,
    opts: &OptimizerOptions,
) -> Result<OptimizerResult, String> {
    let n = obj.dim();
    let mut x = obj.initial_scaled_x();
    let mut g = vec![0.0; n];
    let (mut smooth, mut pen) = obj.evaluate(&x, &mut g)?;
    let mut f = smooth + pen;
    let mut pg = vec![0.0; n];
    obj.pseudo_gradient(&x, &g, &mut pg);
    let mut kkt = obj.kkt_sup_norm(&pg);

    let mut inner_total = 0usize;
    let mut h_builds = 0usize;
    let mut h_reuses = 0usize;
    let mut ls_trials = 0usize;
    let mut max_ws = 0usize;
    let mut h_sec = 0.0_f64;
    let mut sub_sec = 0.0_f64;
    let mut ls_sec = 0.0_f64;

    let mut cached_ws: Vec<usize> = Vec::new();
    let mut cached_h: Vec<f64> = Vec::new();
    let mut reuse_age = 0usize;
    let mut outer_done = 0usize;
    let mut converged = kkt < opts.gradient_tolerance;

    let mut d = vec![0.0; n];
    let mut x_trial = vec![0.0; n];
    let mut g_trial = vec![0.0; n];

    for _iter in 0..opts.max_iter {
        if converged {
            break;
        }
        let ws = build_working_set(obj, &x, &pg, opts.newton_working_set);
        let m = ws.len();
        max_ws = max_ws.max(m);
        if m == 0 {
            converged = true;
            break;
        }

        d.fill(0.0);
        if m > opts.cg_switch_threshold && !obj.has_groups() {
            let t0 = Instant::now();
            let (d_ws, cg_it) = solve_newton_cg_ws(obj, &ws, &x, &g, kkt)?;
            sub_sec += t0.elapsed().as_secs_f64();
            inner_total += cg_it;
            h_reuses += 1;
            for (a, &j) in ws.iter().enumerate() {
                d[j] = d_ws[a];
            }
        } else {
            let can_reuse = opts.hessian_refresh > 1
                && reuse_age < opts.hessian_refresh
                && !cached_ws.is_empty();
            let reused_pos = if can_reuse {
                subset_positions(&ws, &cached_ws)
            } else {
                None
            };

            if let Some(pos) = reused_pos {
                if pos.len() < cached_ws.len() {
                    let m_old = cached_ws.len();
                    let mut h_compact = vec![0.0; m * m];
                    for (b, &pb) in pos.iter().enumerate() {
                        for (a, &pa) in pos.iter().enumerate() {
                            h_compact[b * m + a] = cached_h[pb * m_old + pa];
                        }
                    }
                    cached_h = h_compact;
                    cached_ws = ws.clone();
                }
                h_reuses += 1;
                reuse_age += 1;
            } else {
                let t0 = Instant::now();
                cached_h.resize(m * m, 0.0);
                obj.centered_gram_subset(&ws, &mut cached_h)?;
                let max_diag = (0..m).fold(0.0_f64, |acc, a| acc.max(cached_h[a * m + a]));
                let cached_nu = (1e-6 * max_diag).max(1e-12);
                for a in 0..m {
                    cached_h[a * m + a] += cached_nu;
                }
                h_sec += t0.elapsed().as_secs_f64();
                cached_ws = ws.clone();
                h_builds += 1;
                reuse_age = 1;
            }

            let t1 = Instant::now();
            let sweeps = solve_cd_subproblem(obj, &ws, &cached_h, &x, &g, kkt, &mut d)?;
            sub_sec += t1.elapsed().as_secs_f64();
            inner_total += sweeps;
        }

        let mut delta_lin = tseng_yun_slope(obj, &x, &d, &g);
        if delta_lin >= 0.0 {
            if m > opts.cg_switch_threshold && !obj.has_groups() {
                let mut diag_h = vec![0.0; m];
                obj.centered_variance_diag(&ws, &mut diag_h)?;
                let max_d = diag_h.iter().fold(0.0_f64, |acc, &v| acc.max(v));
                let nu = (1e-4 * max_d).max(1e-8);
                let beta = obj.beta_slice();
                d.fill(0.0);
                for (a, &j) in ws.iter().enumerate() {
                    let h_aa = diag_h[a] + nu;
                    let c = x[j] - g[j] / h_aa;
                    let mut z_new = soft_threshold(c, beta[j] / h_aa);
                    if (obj.sign_constraints[j] > 0 && z_new < 0.0)
                        || (obj.sign_constraints[j] < 0 && z_new > 0.0)
                    {
                        z_new = 0.0;
                    }
                    d[j] = z_new - x[j];
                }
                delta_lin = tseng_yun_slope(obj, &x, &d, &g);
            }
            if delta_lin >= 0.0 {
                obj.pseudo_gradient(&x, &g, &mut pg);
                kkt = obj.kkt_sup_norm(&pg);
                let tight_tol = opts.gradient_tolerance.max((100.0 * opts.gradient_tolerance).min(1e-8));
                converged = kkt < tight_tol;
                break;
            }
        }

        let t2 = Instant::now();
        let (accepted, step_trials, f_new, smooth_new, pen_new) = tseng_yun_line_search(
            obj,
            &x,
            &d,
            f,
            delta_lin,
            &mut x_trial,
            &mut g_trial,
        )?;
        ls_sec += t2.elapsed().as_secs_f64();
        ls_trials += step_trials;

        let (f_new, smooth_new, pen_new, step_ok) = if accepted {
            (f_new, smooth_new, pen_new, true)
        } else {
            for j in 0..n {
                x_trial[j] = x[j] + d[j];
            }
            obj.project_feasible(&mut x_trial);
            let (s_try, p_try) = obj.evaluate(&x_trial, &mut g_trial)?;
            let f_try = s_try + p_try;
            obj.pseudo_gradient(&x_trial, &g_trial, &mut pg);
            let kkt_try = obj.kkt_sup_norm(&pg);
            if f_try <= f + 1e-12 * f.abs().max(1.0) && kkt_try < 0.5 * kkt {
                (f_try, s_try, p_try, true)
            } else {
                (f, smooth, pen, false)
            }
        };

        if !step_ok {
            let _ = obj.evaluate(&x, &mut g)?;
            obj.pseudo_gradient(&x, &g, &mut pg);
            kkt = obj.kkt_sup_norm(&pg);
            let tight_tol = opts.gradient_tolerance.max((100.0 * opts.gradient_tolerance).min(1e-8));
            converged = kkt < tight_tol;
            break;
        }

        let f_prev = f;
        x.copy_from_slice(&x_trial);
        g.copy_from_slice(&g_trial);
        f = f_new;
        smooth = smooth_new;
        pen = pen_new;
        obj.pseudo_gradient(&x, &g, &mut pg);
        kkt = obj.kkt_sup_norm(&pg);
        outer_done += 1;

        if kkt < opts.gradient_tolerance {
            converged = true;
            break;
        }
        let sec_tol = opts.gradient_tolerance.max((100.0 * opts.gradient_tolerance).min(1e-7));
        if (f_prev - f).abs() < opts.convergence * 1e-3 && kkt < sec_tol {
            converged = true;
            break;
        }
    }

    Ok(build_result(
        "newton",
        obj,
        &x,
        &g,
        smooth,
        pen,
        outer_done,
        converged,
        inner_total,
        h_builds,
        h_reuses,
        ls_trials,
        max_ws,
        h_sec,
        sub_sec,
        ls_sec,
        kkt,
    ))
}

pub(crate) fn build_working_set(
    obj: &MaxentObjective<'_>,
    x: &[f64],
    pg: &[f64],
    use_ws: bool,
) -> Vec<usize> {
    let n = obj.dim();
    if !use_ws {
        return (0..n).filter(|&j| obj.active[j]).collect();
    }
    let mut in_ws = vec![false; n];
    for j in 0..n {
        if obj.active[j] && (x[j] != 0.0 || pg[j].abs() > 0.0) {
            in_ws[j] = true;
        }
    }
    if obj.has_groups() {
        for members in obj.group_members.values() {
            if members.iter().any(|&j| in_ws[j]) {
                for &j in members {
                    if obj.active[j] {
                        in_ws[j] = true;
                    }
                }
            }
        }
    }
    let mut ws: Vec<usize> = (0..n).filter(|&j| in_ws[j]).collect();
    if ws.is_empty() {
        ws = (0..n).filter(|&j| obj.active[j]).collect();
    }
    ws
}

struct GroupEigenBlock {
    pos: Vec<usize>,
    h_g: Vec<f64>,
    evals: Vec<f64>,
    q_vecs: Vec<f64>,
    w_g: f64,
}

fn solve_cd_subproblem(
    obj: &MaxentObjective<'_>,
    ws: &[usize],
    h: &[f64],
    x: &[f64],
    g: &[f64],
    kkt: f64,
    d_full: &mut [f64],
) -> Result<usize, String> {
    let m = ws.len();
    let beta = obj.beta_slice();
    let inner_tol = (0.1 * kkt * kkt.min(1.0)).max(1e-12);
    let mut d = vec![0.0; m];
    let mut hd = vec![0.0; m];
    let mut active_cd = vec![true; m];
    let mut ws_pos = vec![usize::MAX; obj.dim()];
    for (a, &j) in ws.iter().enumerate() {
        ws_pos[j] = a;
    }

    let mut group_blocks = Vec::new();
    if obj.has_groups() {
        for (&grp_id, members) in &obj.group_members {
            let pos: Vec<usize> = members
                .iter()
                .filter_map(|&j| {
                    let p = ws_pos[j];
                    if p < m { Some(p) } else { None }
                })
                .collect();
            let k = pos.len();
            if k == 0 {
                continue;
            }
            let mut h_g = vec![0.0; k * k];
            for (b, &pb) in pos.iter().enumerate() {
                for (a, &pa) in pos.iter().enumerate() {
                    h_g[b * k + a] = h[pb * m + pa];
                }
            }
            let (evals, q_vecs) = symmetric_jacobi_eigen(&h_g, k)?;
            group_blocks.push(GroupEigenBlock {
                pos,
                h_g,
                evals,
                q_vecs,
                w_g: obj.group_weights[&grp_id],
            });
        }
    }

    let max_sweeps = (200 + 2 * m).min(2000);
    let mut sweeps = 0usize;

    for sweep in 0..max_sweeps {
        sweeps = sweep + 1;
        let mut max_diff = 0.0_f64;

        for a in 0..m {
            if !active_cd[a] {
                continue;
            }
            let j = ws[a];
            if obj.groups[j] >= 0 {
                continue;
            }
            let diag = h[a * m + a];
            if diag <= 0.0 {
                continue;
            }
            let z = x[j] + d[a];
            let grad_q = g[j] + hd[a];
            let c = z - grad_q / diag;
            let mut z_new = soft_threshold(c, beta[j] / diag);
            if (obj.sign_constraints[j] > 0 && z_new < 0.0)
                || (obj.sign_constraints[j] < 0 && z_new > 0.0)
            {
                z_new = 0.0;
            }
            let delta = z_new - z;
            if delta != 0.0 {
                d[a] += delta;
                let col = &h[a * m..(a + 1) * m];
                for b in 0..m {
                    hd[b] += delta * col[b];
                }
                max_diff = max_diff.max(delta.abs());
            } else if sweep > 0 && z == 0.0 && grad_q.abs() < beta[j] - 1e-12 {
                active_cd[a] = false;
            }
        }

        if !group_blocks.is_empty() {
            let diff_g = update_group_blocks(ws, &group_blocks, h, x, g, &mut d, &mut hd);
            max_diff = max_diff.max(diff_g);
        }

        if max_diff <= inner_tol {
            if active_cd.iter().all(|&v| v) {
                break;
            }
            active_cd.fill(true);
        }
    }

    for (a, &j) in ws.iter().enumerate() {
        d_full[j] = d[a];
    }
    Ok(sweeps)
}

fn update_group_blocks(
    ws: &[usize],
    group_blocks: &[GroupEigenBlock],
    h: &[f64],
    x: &[f64],
    g: &[f64],
    d: &mut [f64],
    hd: &mut [f64],
) -> f64 {
    let m = ws.len();
    let mut max_diff = 0.0_f64;
    for gb in group_blocks {
        let k = gb.pos.len();
        let mut rhs = vec![0.0; k];
        let mut z_cur = vec![0.0; k];
        for (a, &pa) in gb.pos.iter().enumerate() {
            z_cur[a] = x[ws[pa]] + d[pa];
        }
        for (a, &pa) in gb.pos.iter().enumerate() {
            let ja = ws[pa];
            let mut h_z = 0.0;
            for b in 0..k {
                h_z += gb.h_g[b * k + a] * z_cur[b];
            }
            rhs[a] = -(g[ja] + hd[pa] - h_z);
        }
        let z_new = solve_group_secular_eigen(&gb.evals, &gb.q_vecs, &rhs, gb.w_g);
        for (a, &pa) in gb.pos.iter().enumerate() {
            let delta = z_new[a] - z_cur[a];
            if delta != 0.0 {
                d[pa] += delta;
                let col = &h[pa * m..(pa + 1) * m];
                for b in 0..m {
                    hd[b] += delta * col[b];
                }
                max_diff = max_diff.max(delta.abs());
            }
        }
    }
    max_diff
}

fn solve_newton_cg_ws(
    obj: &MaxentObjective<'_>,
    ws: &[usize],
    x: &[f64],
    g: &[f64],
    kkt: f64,
) -> Result<(Vec<f64>, usize), String> {
    let m = ws.len();
    let beta = obj.beta_slice();
    let mut rhs = vec![0.0; m];
    for (a, &j) in ws.iter().enumerate() {
        let s = if x[j] > 0.0 {
            beta[j]
        } else if x[j] < 0.0 {
            -beta[j]
        } else if g[j] < -beta[j] {
            beta[j]
        } else if g[j] > beta[j] {
            -beta[j]
        } else {
            0.0
        };
        rhs[a] = -(g[j] + s);
    }
    let mut diag_h = vec![0.0; m];
    obj.centered_variance_diag(ws, &mut diag_h)?;
    let max_diag = diag_h.iter().fold(0.0_f64, |a, &v| a.max(v));
    let nu = (1e-4 * max_diag).max(1e-8);
    let precond: Vec<f64> = diag_h.iter().map(|&v| v + nu).collect();
    let tol = (0.1 * kkt).clamp(1e-8, 1e-2);
    let mut hv_buf = vec![0.0; m];
    let (mut d_ws, iters) = pcg_solve(m, &rhs, &precond, tol, m.min(100), |v, out| {
        obj.hessian_vec_prod(ws, v, &mut hv_buf)?;
        for a in 0..m {
            out[a] = hv_buf[a] + nu * v[a];
        }
        Ok(())
    })?;
    for (a, &j) in ws.iter().enumerate() {
        if x[j] == 0.0 && d_ws[a] * rhs[a] <= 0.0 {
            d_ws[a] = rhs[a] / precond[a];
        } else if (x[j] > 0.0 && x[j] + d_ws[a] < 0.0)
            || (x[j] < 0.0 && x[j] + d_ws[a] > 0.0)
        {
            d_ws[a] = -x[j];
        }
        if (obj.sign_constraints[j] > 0 && x[j] + d_ws[a] < 0.0)
            || (obj.sign_constraints[j] < 0 && x[j] + d_ws[a] > 0.0)
        {
            d_ws[a] = -x[j];
        }
    }
    Ok((d_ws, iters))
}

pub(crate) fn tseng_yun_slope(obj: &MaxentObjective<'_>, x: &[f64], d: &[f64], g: &[f64]) -> f64 {
    let mut x_plus_d = x.to_vec();
    for j in 0..x.len() {
        x_plus_d[j] += d[j];
    }
    let g_dot_d: f64 = g.iter().zip(d.iter()).map(|(&gi, &di)| gi * di).sum();
    g_dot_d + (obj.penalty(&x_plus_d) - obj.penalty(x))
}

pub(crate) fn tseng_yun_line_search(
    obj: &mut MaxentObjective<'_>,
    x: &[f64],
    d: &[f64],
    f: f64,
    delta_lin: f64,
    x_trial: &mut [f64],
    g_trial: &mut [f64],
) -> Result<(bool, usize, f64, f64, f64), String> {
    let mut t = 1.0_f64;
    let sigma = 0.01;
    let mut trials = 0usize;
    for _ in 0..30 {
        trials += 1;
        for j in 0..x.len() {
            x_trial[j] = x[j] + t * d[j];
        }
        obj.project_feasible(x_trial);
        let (smooth, pen) = obj.evaluate_loss_only(x_trial)?;
        let f_new = smooth + pen;
        if f_new <= f + sigma * t * delta_lin {
            let (s_eval, p_eval) = obj.evaluate(x_trial, g_trial)?;
            return Ok((true, trials, s_eval + p_eval, s_eval, p_eval));
        }
        t *= 0.5;
    }
    Ok((false, trials, f, f, 0.0))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_result(
    name: &str,
    obj: &mut MaxentObjective<'_>,
    x: &[f64],
    g: &[f64],
    smooth: f64,
    pen: f64,
    iterations: usize,
    converged: bool,
    inner_iterations: usize,
    hessian_builds: usize,
    hessian_reuses: usize,
    line_search_trials: usize,
    max_working_set: usize,
    hessian_seconds: f64,
    subproblem_seconds: f64,
    line_search_seconds: f64,
    kkt_residual: f64,
) -> OptimizerResult {
    let ridge_pen = obj.ridge_penalty(x);
    let x_raw = obj.to_raw_x(x);
    let mut g_raw = vec![0.0; x_raw.len()];
    let _ = obj.space.eval_loss_and_grad(&x_raw, &[], &mut g_raw);
    let _ = g;
    let df = x_raw.iter().filter(|&&v| v != 0.0).count();
    OptimizerResult {
        optimizer: name.to_string(),
        loss: smooth + pen,
        unpenalized_loss: smooth - ridge_pen,
        penalty: pen + ridge_pen,
        entropy: obj.space.get_entropy(),
        log_normalizer: obj.space.log_normalizer(),
        loglik: obj.space.log_likelihood_multinomial(),
        nobs: obj.space.num_samples(),
        df,
        iterations,
        converged,
        n_evals: obj.n_evals,
        inner_iterations,
        hessian_builds,
        hessian_reuses,
        line_search_trials,
        max_working_set,
        hessian_seconds,
        subproblem_seconds,
        line_search_seconds,
        kkt_residual,
        moment_residual: obj.moment_residual_raw(&g_raw),
        smoothing_bias_bound: 0.0,
        lambdas: x_raw,
    }
}
