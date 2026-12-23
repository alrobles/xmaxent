//! Route 1b: Safeguarded Type-II Anderson-accelerated FISTA-BB (`AA(m)`).
//! Accelerates the proximal fixed-point map `T_alpha(y) = prox_{alpha P}(y - alpha grad L(y))`
//! with monotonic objective safeguard `F(x_AA) <= F(T_alpha(y)) - 1e-12`.

use std::collections::VecDeque;
use std::time::Instant;

use crate::linalg::{cholesky_solve_spd, soft_threshold};
use crate::objective::{MaxentObjective, OptimizerOptions, OptimizerResult};
use crate::proximal::build_result;

/// Type-II Anderson Acceleration over fixed-point pairs `(y_i, T(y_i))`.
pub struct AndersonAccelerator {
    mem: usize,
    hist: VecDeque<(Vec<f64>, Vec<f64>)>,
}

impl AndersonAccelerator {
    pub fn new(mem: usize) -> Self {
        Self {
            mem,
            hist: VecDeque::with_capacity(mem + 1),
        }
    }

    pub fn clear(&mut self) {
        self.hist.clear();
    }

    pub fn propose(&mut self, y_k: &[f64], t_k: &[f64]) -> Option<Vec<f64>> {
        if self.mem < 2 {
            return None;
        }
        if self.hist.len() >= self.mem + 1 {
            self.hist.pop_front();
        }
        self.hist.push_back((y_k.to_vec(), t_k.to_vec()));
        let len = self.hist.len();
        if len < 2 {
            return None;
        }
        let q = len - 1;
        let n = y_k.len();
        let mut dr = vec![vec![0.0_f64; n]; q];
        let mut dt = vec![vec![0.0_f64; n]; q];
        for l in 0..q {
            let (ref y_new, ref t_new) = self.hist[len - 1 - l];
            let (ref y_old, ref t_old) = self.hist[len - 2 - l];
            for j in 0..n {
                let r_new = t_new[j] - y_new[j];
                let r_old = t_old[j] - y_old[j];
                dr[l][j] = r_new - r_old;
                dt[l][j] = t_new[j] - t_old[j];
            }
        }

        let mut g_mat = vec![0.0_f64; q * q];
        let mut rhs = vec![0.0_f64; q];
        let mut trace = 0.0_f64;
        for a in 0..q {
            let mut b_a = 0.0_f64;
            for j in 0..n {
                let rk_j = t_k[j] - y_k[j];
                b_a += dr[a][j] * rk_j;
            }
            rhs[a] = b_a;
            for b in a..q {
                let dot: f64 = dr[a].iter().zip(dr[b].iter()).map(|(&u, &v)| u * v).sum();
                g_mat[b * q + a] = dot;
                g_mat[a * q + b] = dot;
            }
            trace += g_mat[a * q + a];
        }
        let reg = 1e-10 * (trace / (q as f64)).max(1e-16);
        for a in 0..q {
            g_mat[a * q + a] += reg;
        }

        let theta = cholesky_solve_spd(&g_mat, &rhs).ok()?;
        let theta_norm2: f64 = theta.iter().map(|&v| v * v).sum();
        if !theta_norm2.is_finite() || theta_norm2 > 10_000.0 {
            return None;
        }
        let mut x_aa = t_k.to_vec();
        for l in 0..q {
            let th = theta[l];
            for j in 0..n {
                x_aa[j] -= th * dt[l][j];
            }
        }
        Some(x_aa)
    }
}

/// First-order FISTA with Barzilai-Borwein step, O'Donoghue-Candes restart,
/// and optional safeguarded Anderson Type-II acceleration (`anderson_memory >= 2`).
pub fn minimize_fista_bb(
    obj: &mut MaxentObjective<'_>,
    opts: &OptimizerOptions,
) -> Result<OptimizerResult, String> {
    let n = obj.dim();
    let mut x = obj.initial_scaled_x();
    let mut y = x.clone();
    let mut g = vec![0.0; n];
    let (mut smooth, mut pen) = obj.evaluate(&x, &mut g)?;
    let mut pg = vec![0.0; n];
    obj.pseudo_gradient(&x, &g, &mut pg);
    let mut kkt = obj.kkt_sup_norm(&pg);

    let mut gy = g.clone();
    let mut smooth_y = smooth;
    let mut t_mom = 1.0_f64;
    let mut alpha = 1.0_f64;
    let mut ls_trials = 0usize;
    let mut ls_sec = 0.0_f64;
    let mut iter_done = 0usize;
    let mut converged = kkt < opts.gradient_tolerance;

    let mut aa = AndersonAccelerator::new(opts.anderson_memory);
    let mut x_next = vec![0.0; n];
    let mut y_prev = y.clone();
    let mut gy_prev = gy.clone();

    for _ in 0..opts.max_iter {
        if converged {
            break;
        }
        let t0 = Instant::now();
        let mut accepted = false;
        let mut smooth_next = smooth_y;
        let mut pen_next = pen;
        for _ in 0..30 {
            ls_trials += 1;
            prox_step(obj, &y, &gy, alpha, &mut x_next)?;
            let (s_new, p_new) = obj.evaluate_loss_only(&x_next)?;
            let mut q_upper = smooth_y;
            let mut diff_sq = 0.0;
            for j in 0..n {
                let dj = x_next[j] - y[j];
                q_upper += gy[j] * dj;
                diff_sq += dj * dj;
            }
            q_upper += 0.5 * diff_sq / alpha;
            if s_new <= q_upper + 1e-12 {
                accepted = true;
                smooth_next = s_new;
                pen_next = p_new;
                break;
            }
            alpha *= 0.5;
        }
        ls_sec += t0.elapsed().as_secs_f64();
        if !accepted {
            break;
        }

        y_prev.copy_from_slice(&y);
        gy_prev.copy_from_slice(&gy);

        let mut used_aa = false;
        if let Some(mut x_aa) = aa.propose(&y, &x_next) {
            obj.project_feasible(&mut x_aa);
            let (s_aa, p_aa) = obj.evaluate_loss_only(&x_aa)?;
            if (s_aa + p_aa).is_finite() && s_aa + p_aa <= smooth_next + pen_next - 1e-12 {
                x.copy_from_slice(&x_aa);
                y.copy_from_slice(&x);
                t_mom = 1.0;
                let (s_eval, p_eval) = obj.evaluate(&x, &mut g)?;
                gy.copy_from_slice(&g);
                smooth = s_eval;
                pen = p_eval;
                smooth_y = s_eval;
                used_aa = true;
            }
        }

        if !used_aa {
            let restart_dot: f64 = (0..n)
                .map(|j| (y[j] - x_next[j]) * (x_next[j] - x[j]))
                .sum();
            let restarted = restart_dot > 0.0;
            if restarted {
                t_mom = 1.0;
                y.copy_from_slice(&x_next);
                aa.clear();
            } else {
                let t_new = 0.5 * (1.0 + (1.0 + 4.0 * t_mom * t_mom).sqrt());
                let mom = (t_mom - 1.0) / t_new;
                for j in 0..n {
                    y[j] = x_next[j] + mom * (x_next[j] - x[j]);
                }
                obj.project_feasible(&mut y);
                t_mom = t_new;
            }

            x.copy_from_slice(&x_next);
            let (s_eval, p_eval) = obj.evaluate(&x, &mut g)?;
            smooth = s_eval;
            pen = p_eval;
            if restarted {
                gy.copy_from_slice(&g);
                smooth_y = smooth;
            } else {
                let (sy, _) = obj.evaluate(&y, &mut gy)?;
                smooth_y = sy;
            }
        }

        let mut s_dot_s = 0.0;
        let mut s_dot_y = 0.0;
        for j in 0..n {
            let sj = y[j] - y_prev[j];
            let yj = gy[j] - gy_prev[j];
            s_dot_s += sj * sj;
            s_dot_y += sj * yj;
        }
        if s_dot_y > 1e-14 && s_dot_s > 0.0 {
            alpha = (s_dot_s / s_dot_y).clamp(1e-6, 100.0);
        } else {
            alpha = (alpha * 1.2).min(10.0);
        }

        obj.pseudo_gradient(&x, &g, &mut pg);
        kkt = obj.kkt_sup_norm(&pg);
        iter_done += 1;
        if kkt < opts.gradient_tolerance {
            converged = true;
            break;
        }
    }

    Ok(build_result(
        "fista_bb",
        obj,
        &x,
        &g,
        smooth,
        pen,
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

fn prox_step(
    obj: &MaxentObjective<'_>,
    y: &[f64],
    gy: &[f64],
    alpha: f64,
    out: &mut [f64],
) -> Result<(), String> {
    let beta = obj.beta_slice();
    for j in 0..y.len() {
        if !obj.active[j] {
            out[j] = 0.0;
            continue;
        }
        if obj.groups[j] >= 0 {
            continue;
        }
        let u = y[j] - alpha * gy[j];
        let mut v = soft_threshold(u, alpha * beta[j]);
        if (obj.sign_constraints[j] > 0 && v < 0.0) || (obj.sign_constraints[j] < 0 && v > 0.0) {
            v = 0.0;
        }
        out[j] = v;
    }
    for (&grp_id, members) in &obj.group_members {
        let w = obj.group_weights[&grp_id];
        let mut norm_u = 0.0;
        for &j in members {
            let uj = y[j] - alpha * gy[j];
            out[j] = uj;
            norm_u += uj * uj;
        }
        norm_u = norm_u.sqrt();
        let thresh = alpha * w;
        if norm_u <= thresh || norm_u == 0.0 {
            for &j in members {
                out[j] = 0.0;
            }
        } else {
            let scale = (norm_u - thresh) / norm_u;
            for &j in members {
                out[j] *= scale;
            }
        }
    }
    Ok(())
}
