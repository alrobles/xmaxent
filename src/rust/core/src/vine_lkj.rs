//! Lewandowski-Kurowicka-Joe (2009) C-vine & extended-onion correlation
//! parameterization (`DOI: 10.1016/j.jmva.2009.04.008`) and pivoted
//! `K`-truncated LKJ C-vine proximal-Newton optimizer (`lkj_vine`),
//! powered by `lkj-core`, supporting `W <= W_prev` subset reuse and
//! native `O(N m K)` Group-Lasso via 1D Hebden secular solves.

use std::time::Instant;

pub use lkj_core::CVineFactor;
use lkj_core::{LkjMethod, MatrixOrder, generate_lkj_single};

use crate::linalg::{soft_threshold, solve_group_secular_eigen, symmetric_jacobi_eigen};
use crate::objective::{MaxentObjective, OptimizerOptions, OptimizerResult};
use crate::proximal::{
    build_result, build_working_set, subset_positions, tseng_yun_line_search, tseng_yun_slope,
};

/// Result of LKJ (2009) correlation matrix generation in column-major layout.
#[derive(Debug, Clone)]
pub struct LkjMatrix {
    pub dim: usize,
    pub cor: Vec<f64>,
    pub factor_w: Vec<f64>,
    pub log_det: f64,
}

/// Generate a `d x d` correlation matrix distributed as `LKJ(eta)` using `lkj-core`.
pub fn generate_lkj_correlation(
    d: usize,
    eta: f64,
    onion: bool,
    seed: u64,
) -> Result<LkjMatrix, String> {
    let method = if onion { LkjMethod::Onion } else { LkjMethod::CVine };
    let sample = generate_lkj_single(d, eta, method, MatrixOrder::ColMajor, seed)
        .map_err(|e| e.to_string())?;
    Ok(LkjMatrix {
        dim: sample.dim,
        cor: sample.cor,
        factor_w: sample.cholesky,
        log_det: sample.log_det,
    })
}

fn build_maxent_vine_factor(
    obj: &MaxentObjective<'_>,
    ws: &[usize],
    max_rank: usize,
    lkj_eta: f64,
) -> Result<CVineFactor, String> {
    let m = ws.len();
    let mut var_diag = vec![0.0; m];
    obj.centered_variance_diag(ws, &mut var_diag)?;
    let sigma: Vec<f64> = var_diag.iter().map(|&v| v.max(0.0).sqrt()).collect();
    CVineFactor::build_lazy(&sigma, max_rank, lkj_eta, |pivot, rem_idx, cov_buf| {
        let rem_ws: Vec<usize> = rem_idx.iter().map(|&a| ws[a]).collect();
        obj.centered_cov_column(ws[pivot], &rem_ws, cov_buf)
    })
    .map_err(|e| e.to_string())
}

fn restrict_vine_factor(vine: &CVineFactor, pos: &[usize]) -> CVineFactor {
    let m_new = pos.len();
    let k = vine.k;
    let mut sigma = Vec::with_capacity(m_new);
    let mut d_rem = Vec::with_capacity(m_new);
    let mut is_pivot = Vec::with_capacity(m_new);
    for &p in pos {
        sigma.push(vine.sigma[p]);
        d_rem.push(vine.d_rem[p]);
        is_pivot.push(vine.is_pivot[p]);
    }
    let mut w_cols = vec![0.0_f64; m_new * k];
    for l in 0..k {
        for (a, &p) in pos.iter().enumerate() {
            w_cols[l * m_new + a] = vine.w_cols[l * vine.m + p];
        }
    }
    CVineFactor {
        m: m_new,
        k,
        perm: Vec::new(),
        is_pivot,
        sigma,
        w_cols,
        d_rem,
    }
}

/// Route 5 (`lkj_vine`): Active-set Proximal-Newton with pivoted `K`-truncated
/// LKJ C-vine curvature factorization (`O(N m K)` build + `O(m K)` CD sweeps, zero Cholesky),
/// supporting both L1 and Group-Lasso penalties.
pub fn minimize_lkj_vine(
    obj: &mut MaxentObjective<'_>,
    opts: &OptimizerOptions,
) -> Result<OptimizerResult, String> {
    let n = obj.dim();
    let mut x = obj.initial_scaled_x();
    let mut g = vec![0.0; n];
    let (mut smooth, mut pen) = obj.evaluate(&x, &mut g)?;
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
    let mut outer_done = 0usize;
    let mut converged = kkt < opts.gradient_tolerance;

    let mut cached_ws: Vec<usize> = Vec::new();
    let mut cached_vine: Option<CVineFactor> = None;
    let mut reuse_age = 0usize;
    let mut d = vec![0.0; n];
    let mut x_trial = vec![0.0; n];
    let mut g_trial = vec![0.0; n];

    for _ in 0..opts.max_iter {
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

        let can_reuse = cached_vine.is_some()
            && opts.hessian_refresh > 1
            && reuse_age < opts.hessian_refresh;
        let reused_pos = if can_reuse {
            subset_positions(&ws, &cached_ws)
        } else {
            None
        };

        if let Some(pos) = reused_pos {
            if pos.len() < cached_ws.len() {
                if let Some(ref v) = cached_vine {
                    cached_vine = Some(restrict_vine_factor(v, &pos));
                    cached_ws = ws.clone();
                }
            }
            h_reuses += 1;
            reuse_age += 1;
        } else {
            let t0 = Instant::now();
            cached_vine = Some(build_maxent_vine_factor(obj, &ws, opts.vine_rank, opts.lkj_eta)?);
            h_sec += t0.elapsed().as_secs_f64();
            cached_ws = ws.clone();
            h_builds += 1;
            reuse_age = 1;
        }

        let t1 = Instant::now();
        d.fill(0.0);
        let vine = cached_vine.as_ref().ok_or("missing vine factor")?;
        let sweeps = solve_vine_cd(obj, &ws, vine, &x, &g, kkt, &mut d)?;
        sub_sec += t1.elapsed().as_secs_f64();
        inner_total += sweeps;

        let delta_lin = tseng_yun_slope(obj, &x, &d, &g);
        if delta_lin >= 0.0 {
            obj.pseudo_gradient(&x, &g, &mut pg);
            kkt = obj.kkt_sup_norm(&pg);
            let tight_tol = opts.gradient_tolerance.max((100.0 * opts.gradient_tolerance).min(1e-8));
            converged = kkt < tight_tol;
            break;
        }

        let t2 = Instant::now();
        let (accepted, step_trials, f_new, smooth_new, pen_new) =
            tseng_yun_line_search(obj, &x, &d, smooth + pen, delta_lin, &mut x_trial, &mut g_trial)?;
        ls_sec += t2.elapsed().as_secs_f64();
        ls_trials += step_trials;
        if !accepted {
            let _ = obj.evaluate(&x, &mut g)?;
            converged = false;
            break;
        }

        let f_prev = smooth + pen;
        x.copy_from_slice(&x_trial);
        g.copy_from_slice(&g_trial);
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
        if (f_prev - f_new).abs() < opts.convergence * 1e-3 && kkt < sec_tol {
            converged = true;
            break;
        }
    }

    Ok(build_result(
        "lkj_vine",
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

struct VineGroupBlock {
    pos: Vec<usize>,
    h_g: Vec<f64>,
    evals: Vec<f64>,
    q_vecs: Vec<f64>,
    w_g: f64,
}

fn solve_vine_cd(
    obj: &MaxentObjective<'_>,
    ws: &[usize],
    vine: &CVineFactor,
    x: &[f64],
    g: &[f64],
    kkt: f64,
    d_full: &mut [f64],
) -> Result<usize, String> {
    let m = vine.m;
    let k = vine.k;
    let beta = obj.beta_slice();
    let max_sig2 = vine.sigma.iter().fold(0.0_f64, |acc, &s| acc.max(s * s));
    let nu = (1e-6 * max_sig2).max(1e-12);
    let inner_tol = (0.1 * kkt * kkt.min(1.0)).max(1e-12);

    let mut d_diag = vec![0.0_f64; m];
    let mut full_diag = vec![0.0_f64; m];
    let mut u_low = vec![0.0_f64; m * k];
    for a in 0..m {
        let sig = vine.sigma[a];
        d_diag[a] = (sig * vine.d_rem[a]).powi(2) + nu;
        let mut u2_sum = 0.0_f64;
        for l in 0..k {
            let u_al = sig * vine.w_cols[l * m + a];
            u_low[l * m + a] = u_al;
            u2_sum += u_al * u_al;
        }
        full_diag[a] = d_diag[a] + u2_sum;
    }

    let mut group_blocks = Vec::new();
    if obj.has_groups() {
        let mut ws_pos = vec![usize::MAX; obj.dim()];
        for (a, &j) in ws.iter().enumerate() {
            ws_pos[j] = a;
        }
        for (&grp_id, members) in &obj.group_members {
            let pos: Vec<usize> = members
                .iter()
                .filter_map(|&j| {
                    let p = ws_pos[j];
                    if p < m { Some(p) } else { None }
                })
                .collect();
            let kg = pos.len();
            if kg == 0 {
                continue;
            }
            let mut h_g = vec![0.0_f64; kg * kg];
            for (c, &pc) in pos.iter().enumerate() {
                h_g[c * kg + c] = d_diag[pc];
                for (d_idx, &pd) in pos.iter().enumerate().take(c + 1) {
                    let mut dot = 0.0_f64;
                    for l in 0..k {
                        dot += u_low[l * m + pc] * u_low[l * m + pd];
                    }
                    h_g[d_idx * kg + c] += dot;
                    if c != d_idx {
                        h_g[c * kg + d_idx] = h_g[d_idx * kg + c];
                    }
                }
            }
            let (evals, q_vecs) = symmetric_jacobi_eigen(&h_g, kg)?;
            group_blocks.push(VineGroupBlock {
                pos,
                h_g,
                evals,
                q_vecs,
                w_g: obj.group_weights[&grp_id],
            });
        }
    }

    let mut d = vec![0.0; m];
    let mut s_low = vec![0.0; k];
    let mut active_cd = vec![true; m];
    let max_sweeps = (200 + 2 * m).min(1500);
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
            let diag = full_diag[a];
            if diag <= 0.0 {
                continue;
            }
            let mut hd_a = d_diag[a] * d[a];
            for l in 0..k {
                hd_a += u_low[l * m + a] * s_low[l];
            }
            let z = x[j] + d[a];
            let grad_q = g[j] + hd_a;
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
                for l in 0..k {
                    s_low[l] += delta * u_low[l * m + a];
                }
                max_diff = max_diff.max(delta.abs());
            } else if sweep > 0 && z == 0.0 && grad_q.abs() < beta[j] - 1e-12 {
                active_cd[a] = false;
            }
        }

        for gb in &group_blocks {
            let kg = gb.pos.len();
            let mut z_cur = vec![0.0_f64; kg];
            let mut rhs = vec![0.0_f64; kg];
            for (c, &pc) in gb.pos.iter().enumerate() {
                z_cur[c] = x[ws[pc]] + d[pc];
            }
            for (c, &pc) in gb.pos.iter().enumerate() {
                let mut hd_c = d_diag[pc] * d[pc];
                for l in 0..k {
                    hd_c += u_low[l * m + pc] * s_low[l];
                }
                let mut h_z = 0.0_f64;
                for e in 0..kg {
                    h_z += gb.h_g[e * kg + c] * z_cur[e];
                }
                rhs[c] = h_z - (g[ws[pc]] + hd_c);
            }
            let z_new = solve_group_secular_eigen(&gb.evals, &gb.q_vecs, &rhs, gb.w_g);
            for (c, &pc) in gb.pos.iter().enumerate() {
                let delta = z_new[c] - z_cur[c];
                if delta != 0.0 {
                    d[pc] += delta;
                    for l in 0..k {
                        s_low[l] += delta * u_low[l * m + pc];
                    }
                    max_diff = max_diff.max(delta.abs());
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lkj_cvine_and_onion_produce_valid_spd_correlation_matrices() {
        for onion in [false, true] {
            let m_lo = generate_lkj_correlation(12, 0.2, onion, 7).unwrap();
            let m_hi = generate_lkj_correlation(12, 10.0, onion, 7).unwrap();
            for mat in [&m_lo, &m_hi] {
                assert!(mat.log_det.is_finite());
                for i in 0..mat.dim {
                    assert!((mat.cor[i * mat.dim + i] - 1.0).abs() < 1e-12);
                    for j in 0..mat.dim {
                        assert!((mat.cor[j * mat.dim + i] - mat.cor[i * mat.dim + j]).abs() < 1e-13);
                    }
                }
            }
            let off_lo: f64 = (0..12)
                .flat_map(|i| (0..i).map(move |j| (i, j)))
                .map(|(i, j)| m_lo.cor[j * 12 + i].powi(2))
                .sum();
            let off_hi: f64 = (0..12)
                .flat_map(|i| (0..i).map(move |j| (i, j)))
                .map(|(i, j)| m_hi.cor[j * 12 + i].powi(2))
                .sum();
            assert!(off_lo > off_hi);
        }
    }
}
