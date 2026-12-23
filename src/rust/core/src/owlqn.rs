//! Route 2 (Subgradient / Pseudo-Gradient):
//! OWL-QN (Andrew & Gao, ICML 2007) in safe pure Rust.

use std::collections::VecDeque;
use std::time::Instant;

use crate::objective::{MaxentObjective, OptimizerOptions, OptimizerResult};
use crate::proximal::build_result;

pub fn minimize_owlqn(
    obj: &mut MaxentObjective<'_>,
    opts: &OptimizerOptions,
) -> Result<OptimizerResult, String> {
    if obj.has_groups() {
        return Err("group penalty requires optimizer = 'newton' or 'fista_bb'".to_string());
    }
    let n = obj.dim();
    let m = opts.lbfgs_memory.max(1);
    let mut x = obj.initial_scaled_x();
    let mut g = vec![0.0; n];
    let (mut smooth, mut pen) = obj.evaluate(&x, &mut g)?;
    let mut f = smooth + pen;
    let mut pg = vec![0.0; n];
    obj.pseudo_gradient(&x, &g, &mut pg);
    let mut kkt = obj.kkt_sup_norm(&pg);

    let mut s_hist: VecDeque<Vec<f64>> = VecDeque::with_capacity(m);
    let mut y_hist: VecDeque<Vec<f64>> = VecDeque::with_capacity(m);
    let mut rho_hist: VecDeque<f64> = VecDeque::with_capacity(m);
    let mut ls_trials = 0usize;
    let mut sub_sec = 0.0_f64;
    let mut ls_sec = 0.0_f64;
    let mut iter_done = 0usize;
    let mut small_streak = 0usize;
    let mut converged = kkt < opts.gradient_tolerance;

    let mut x_trial = vec![0.0; n];
    let mut g_trial = vec![0.0; n];

    for _ in 0..opts.max_iter {
        if converged {
            break;
        }
        let t0 = Instant::now();
        let mut d = two_loop_direction(&pg, &s_hist, &y_hist, &rho_hist);
        for j in 0..n {
            if !obj.active[j] || d[j] * pg[j] >= 0.0 {
                d[j] = 0.0;
            }
        }
        sub_sec += t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let mut t = 1.0_f64;
        let mut accepted = false;
        let mut f_new = f;
        let mut smooth_new = smooth;
        let mut pen_new = pen;

        for _ in 0..30 {
            ls_trials += 1;
            for j in 0..n {
                if !obj.active[j] {
                    x_trial[j] = 0.0;
                    continue;
                }
                let xi = if x[j] > 0.0 {
                    1.0
                } else if x[j] < 0.0 {
                    -1.0
                } else if pg[j] < 0.0 {
                    1.0
                } else if pg[j] > 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let cand = x[j] + t * d[j];
                x_trial[j] = if xi == 0.0 || cand * xi <= 0.0 {
                    0.0
                } else {
                    cand
                };
            }
            obj.project_feasible(&mut x_trial);
            let (s_n, p_n) = obj.evaluate_loss_only(&x_trial)?;
            let fn_cand = s_n + p_n;
            let slope: f64 = (0..n).map(|j| pg[j] * (x_trial[j] - x[j])).sum();
            if fn_cand <= f + 1e-4 * slope {
                accepted = true;
                let (s_eval, p_eval) = obj.evaluate(&x_trial, &mut g_trial)?;
                f_new = s_eval + p_eval;
                smooth_new = s_eval;
                pen_new = p_eval;
                break;
            }
            t *= 0.5;
        }
        ls_sec += t1.elapsed().as_secs_f64();

        if !accepted {
            let _ = obj.evaluate(&x, &mut g)?;
            converged = false;
            break;
        }

        let s: Vec<f64> = (0..n).map(|j| x_trial[j] - x[j]).collect();
        let y: Vec<f64> = (0..n).map(|j| g_trial[j] - g[j]).collect();
        let sy: f64 = s.iter().zip(y.iter()).map(|(&si, &yi)| si * yi).sum();
        if sy > 1e-10 {
            if s_hist.len() == m {
                s_hist.pop_front();
                y_hist.pop_front();
                rho_hist.pop_front();
            }
            s_hist.push_back(s);
            y_hist.push_back(y);
            rho_hist.push_back(1.0 / sy);
        }

        let f_prev = f;
        x.copy_from_slice(&x_trial);
        g.copy_from_slice(&g_trial);
        f = f_new;
        smooth = smooth_new;
        pen = pen_new;
        obj.pseudo_gradient(&x, &g, &mut pg);
        kkt = obj.kkt_sup_norm(&pg);
        iter_done += 1;

        if kkt < opts.gradient_tolerance {
            converged = true;
            break;
        }
        if (f_prev - f).abs() < opts.convergence * 1e-4 {
            small_streak += 1;
            if small_streak >= 3 && kkt < 5.0 * opts.gradient_tolerance {
                converged = true;
                break;
            }
        } else {
            small_streak = 0;
        }
    }

    Ok(build_result(
        "owlqn",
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
        sub_sec,
        ls_sec,
        kkt,
    ))
}

pub(crate) fn lbfgs_direction_pub(
    pg: &[f64],
    s_hist: &VecDeque<Vec<f64>>,
    y_hist: &VecDeque<Vec<f64>>,
    rho_hist: &VecDeque<f64>,
) -> Vec<f64> {
    two_loop_direction(pg, s_hist, y_hist, rho_hist)
}

fn two_loop_direction(
    pg: &[f64],
    s_hist: &VecDeque<Vec<f64>>,
    y_hist: &VecDeque<Vec<f64>>,
    rho_hist: &VecDeque<f64>,
) -> Vec<f64> {
    let n = pg.len();
    let mut q: Vec<f64> = pg.iter().map(|&v| -v).collect();
    let k = s_hist.len();
    if k == 0 {
        return q;
    }
    let mut alpha = vec![0.0; k];
    for i in (0..k).rev() {
        let a = rho_hist[i]
            * s_hist[i]
                .iter()
                .zip(q.iter())
                .map(|(&si, &qi)| si * qi)
                .sum::<f64>();
        alpha[i] = a;
        for j in 0..n {
            q[j] -= a * y_hist[i][j];
        }
    }
    let last = k - 1;
    let yy: f64 = y_hist[last].iter().map(|&v| v * v).sum();
    let sy: f64 = s_hist[last]
        .iter()
        .zip(y_hist[last].iter())
        .map(|(&s, &y)| s * y)
        .sum();
    let gamma = if yy > 1e-20 { sy / yy } else { 1.0 };
    let mut r: Vec<f64> = q.iter().map(|&v| gamma * v).collect();

    for i in 0..k {
        let b = rho_hist[i]
            * y_hist[i]
                .iter()
                .zip(r.iter())
                .map(|(&yi, &ri)| yi * ri)
                .sum::<f64>();
        let diff = alpha[i] - b;
        for j in 0..n {
            r[j] += diff * s_hist[i][j];
        }
    }
    r
}
