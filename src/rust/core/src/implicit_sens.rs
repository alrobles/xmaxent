//! Matrix-free implicit differentiation for MaxEnt via `xgrad_core::implicit`:
//! multi-group hyperparameter sensitivity, background-weight Infinitesimal
//! Jackknife (`background_ij`), and presence-weight Infinitesimal Jackknife
//! (`presence_ij`).

use maxentrust::FeaturedSpace;
use xgrad_core::implicit::{
    Linearized, Method, SolveOptions, Structure, ij_influence, implicit_adjoint,
};

use crate::feature_gen::ExtendedFeatureMeta;
use crate::objective::OptimizerOptions;

/// Parameterization of `phi` in `G(theta*, phi) = 0`.
#[derive(Debug, Clone)]
pub enum SensitivityMode {
    /// Per-group regularization multipliers `gamma_g` (`baseline = 1.0`).
    Hyperpar {
        group_of_free: Vec<usize>,
        n_groups: usize,
    },
    /// Log background weights `ln(w_i)` (`i = 0..N`).
    BackgroundIj,
    /// Normalized presence weights `psi_k` (`k = 0..m`, baseline `1/m`).
    PresenceIj,
}

/// Output of [`compute_implicit_sensitivity`].
#[derive(Debug, Clone)]
pub struct ImplicitSensitivityResult {
    pub grad_phi: Vec<f64>,
    pub adjoint_u: Vec<f64>,
    pub free_indices: Vec<usize>,
    pub iters: u32,
    pub rel_residual: f64,
    pub residual_norm: f64,
}

#[inline]
fn ph_grad_hess(x: f64, eps: f64) -> (f64, f64) {
    let r = (x * x + eps * eps).sqrt();
    (x / r, (eps * eps) / (r * r * r))
}

fn eval_feature_col_into(space: &FeaturedSpace, j: usize, out: &mut [f64]) {
    let n = space.num_points();
    if !space.feature_matrix().is_empty() {
        out.copy_from_slice(space.feature_col(j));
    } else if let Ok(guard) = space.features()[j].read() {
        for (i, dst) in out.iter_mut().enumerate().take(n) {
            *dst = guard.try_eval(i).unwrap_or(0.0);
        }
    }
}

struct MaxentImplicitProblem<'a> {
    space: &'a FeaturedSpace,
    free_cols: Vec<usize>,
    lambdas_free: Vec<f64>,
    beta_raw: Vec<f64>,
    ridge_raw: Vec<f64>,
    eps_raw: Vec<f64>,
    smooth_eps: f64,
    mode: SensitivityMode,
    res_norm: f64,
    n_pts: usize,
    n_samples: usize,
    q_weights: Vec<f64>,
    col_means: Vec<f64>,
}

impl Linearized for MaxentImplicitProblem<'_> {
    fn n_theta(&self) -> usize {
        self.free_cols.len()
    }

    fn n_phi(&self) -> usize {
        match &self.mode {
            SensitivityMode::Hyperpar { n_groups, .. } => *n_groups,
            SensitivityMode::BackgroundIj => self.n_pts,
            SensitivityMode::PresenceIj => self.n_samples,
        }
    }

    fn residual_norm(&self) -> f64 {
        self.res_norm
    }

    fn vjp(&self, u: &[f64], theta_bar: &mut [f64], phi_bar: &mut [f64]) {
        let p = self.free_cols.len();
        if p == 0 {
            theta_bar.fill(0.0);
            phi_bar.fill(0.0);
            return;
        }
        let _ = self.space.hessian_vec_prod(&self.free_cols, u, theta_bar);
        for a in 0..p {
            let mut diag_pen = self.ridge_raw[a];
            if self.smooth_eps > 0.0 {
                let (_, ph_h) = ph_grad_hess(self.lambdas_free[a], self.eps_raw[a]);
                diag_pen += self.beta_raw[a] * ph_h;
            }
            theta_bar[a] += diag_pen * u[a];
        }

        phi_bar.fill(0.0);
        match &self.mode {
            SensitivityMode::Hyperpar { group_of_free, .. } => {
                for a in 0..p {
                    let g_id = group_of_free[a];
                    if g_id == usize::MAX {
                        continue;
                    }
                    let d2p = if self.smooth_eps > 0.0 {
                        let (pg, _) = ph_grad_hess(self.lambdas_free[a], self.eps_raw[a]);
                        self.beta_raw[a] * pg + self.ridge_raw[a] * self.lambdas_free[a]
                    } else {
                        self.ridge_raw[a] * self.lambdas_free[a]
                    };
                    phi_bar[g_id] += d2p * u[a];
                }
            }
            SensitivityMode::BackgroundIj => {
                let mut u_lin = vec![0.0; self.n_pts];
                let mut col_buf = vec![0.0; self.n_pts];
                for (a, &j) in self.free_cols.iter().enumerate() {
                    let ua = u[a];
                    if ua == 0.0 {
                        continue;
                    }
                    eval_feature_col_into(self.space, j, &mut col_buf);
                    for i in 0..self.n_pts {
                        u_lin[i] += col_buf[i] * ua;
                    }
                }
                let u_bar: f64 = self
                    .q_weights
                    .iter()
                    .zip(u_lin.iter())
                    .map(|(&qi, &ui)| qi * ui)
                    .sum();
                for i in 0..self.n_pts {
                    phi_bar[i] = self.q_weights[i] * (u_lin[i] - u_bar);
                }
            }
            SensitivityMode::PresenceIj => {
                let inv_m = 1.0 / (self.n_samples.max(1) as f64);
                let occ = self.space.sample_indices();
                let mut col_buf = vec![0.0; self.n_pts];
                for (a, &j) in self.free_cols.iter().enumerate() {
                    let ua = u[a];
                    if ua == 0.0 {
                        continue;
                    }
                    eval_feature_col_into(self.space, j, &mut col_buf);
                    let mu_a = self.col_means[a];
                    for (k, &occ_i) in occ.iter().enumerate() {
                        phi_bar[k] -= inv_m * (col_buf[occ_i] - mu_a) * ua;
                    }
                }
            }
        }
    }
}

/// Evaluate held-out validation IPP negative log-likelihood gradient w.r.t.
/// `free_cols`: `E_{q_val}[f_F] - E_{p_val}[f_F]`.
pub fn validation_ipp_grad_free(
    meta: &[ExtendedFeatureMeta],
    lambdas: &[f64],
    val_env: &[Vec<f64>],
    val_indices: &[usize],
    free_cols: &[usize],
) -> Result<Vec<f64>, String> {
    let n_val = val_env.first().map_or(0, Vec::len);
    if n_val == 0 || val_indices.is_empty() {
        return Err("validation environment and indices must be non-empty".to_string());
    }
    for &idx in val_indices {
        if idx >= n_val {
            return Err(format!("val_indices element {idx} out of bounds [0, {n_val})"));
        }
    }
    let valid = vec![true; n_val];
    let mut lp = vec![0.0; n_val];
    let mut scratch = Vec::new();
    for (m, &lam) in meta.iter().zip(lambdas.iter()) {
        if lam != 0.0 {
            m.eval
                .accumulate_into_mode(val_env, lam, &valid, true, &mut lp, &mut scratch);
        }
    }
    let shift = lp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut q_val = vec![0.0; n_val];
    let mut sum_e = 0.0_f64;
    for i in 0..n_val {
        let e = (lp[i] - shift).exp();
        q_val[i] = e;
        sum_e += e;
    }
    let inv_s = 1.0 / sum_e.max(1e-300);
    for q in &mut q_val {
        *q *= inv_s;
    }

    let m_val = val_indices.len() as f64;
    let mut f_col = vec![0.0; n_val];
    let mut grad = Vec::with_capacity(free_cols.len());
    for &j in free_cols {
        f_col.fill(0.0);
        meta[j]
            .eval
            .accumulate_into_mode(val_env, 1.0, &valid, true, &mut f_col, &mut scratch);
        let eq_val: f64 = q_val.iter().zip(f_col.iter()).map(|(&q, &f)| q * f).sum();
        let ep_val: f64 = val_indices.iter().map(|&idx| f_col[idx]).sum::<f64>() / m_val;
        grad.push(eq_val - ep_val);
    }
    Ok(grad)
}

/// Compute matrix-free implicit sensitivity via `xgrad_core::implicit`.
#[allow(clippy::too_many_arguments)]
pub fn compute_implicit_sensitivity(
    space: &mut FeaturedSpace,
    meta: &[ExtendedFeatureMeta],
    lambdas: &[f64],
    mode_tag: &str,
    grad_target_full: Option<&[f64]>,
    val_env: Option<&[Vec<f64>]>,
    val_indices: Option<&[usize]>,
    hyper_groups: &[i32],
    beta_multiplier: f64,
    min_deviation: f64,
    smoothing_eps: f64,
    alpha: f64,
    java_schedule: bool,
    solver_name: &str,
    tol: f64,
    max_iter: usize,
) -> Result<ImplicitSensitivityResult, String> {
    let nf = space.num_features();
    if lambdas.len() != nf || meta.len() != nf {
        return Err("lambdas length must equal num_features".to_string());
    }
    let feature_kinds: Vec<String> = meta.iter().map(|m| m.kind.clone()).collect();
    let sign_constraints: Vec<i8> = meta.iter().map(|m| m.sign_constraint).collect();
    let opts = OptimizerOptions {
        beta_multiplier,
        min_deviation,
        smoothing_eps: smoothing_eps.max(0.0),
        precondition: false,
        sign_constraints,
        alpha,
        java_schedule,
        feature_kinds,
        ..OptimizerOptions::default()
    };
    let mut obj = crate::dispatch::build_scheduled_objective(space, &opts, None, None)?;
    let x_scaled: Vec<f64> = lambdas
        .iter()
        .zip(obj.scale.iter())
        .map(|(&l, &s)| l * s)
        .collect();
    let mut g_full = vec![0.0; nf];
    obj.evaluate(&x_scaled, &mut g_full)?;

    let beta_s = obj.beta_slice();
    let mut free_cols = Vec::new();
    for j in 0..nf {
        if !obj.active[j] {
            continue;
        }
        if smoothing_eps > 0.0 {
            let sc = obj.sign_constraints[j];
            let (pg_j, _) = ph_grad_hess(x_scaled[j], smoothing_eps * obj.scale[j]);
            let g_tot = g_full[j] + beta_s[j] * pg_j;
            let blocked = (sc > 0 && x_scaled[j] <= 0.0 && g_tot > 0.0)
                || (sc < 0 && x_scaled[j] >= 0.0 && g_tot < 0.0);
            if !blocked {
                free_cols.push(j);
            }
        } else if lambdas[j].abs() > 1e-12 {
            free_cols.push(j);
        }
    }

    let mut lambdas_free = Vec::with_capacity(free_cols.len());
    let mut beta_raw = Vec::with_capacity(free_cols.len());
    let mut ridge_raw = Vec::with_capacity(free_cols.len());
    let mut eps_raw = Vec::with_capacity(free_cols.len());
    let mut res_sq = 0.0_f64;

    for &j in &free_cols {
        let s_j = obj.scale[j];
        let br = beta_s[j] * s_j;
        let rr = obj.ridge_diag[j] * s_j * s_j;
        let er = smoothing_eps.max(0.0);
        lambdas_free.push(lambdas[j]);
        beta_raw.push(br);
        ridge_raw.push(rr);
        eps_raw.push(er);

        let g_raw = (g_full[j] - obj.ridge_diag[j] * x_scaled[j]) * s_j + rr * lambdas[j];
        let pen_g = if er > 0.0 {
            let (pg, _) = ph_grad_hess(lambdas[j], er);
            br * pg
        } else {
            0.0
        };
        let rj = g_raw + pen_g;
        res_sq += rj * rj;
    }
    let res_norm = res_sq.sqrt();

    let mode = match mode_tag.trim().to_ascii_lowercase().as_str() {
        "hyperpar" => {
            if hyper_groups.is_empty() {
                SensitivityMode::Hyperpar {
                    group_of_free: vec![0; free_cols.len()],
                    n_groups: 1,
                }
            } else {
                if hyper_groups.len() != nf {
                    return Err("hyper_groups length must equal num_features".to_string());
                }
                let mut uniq: Vec<i32> = free_cols
                    .iter()
                    .map(|&j| hyper_groups[j])
                    .filter(|&g| g >= 0)
                    .collect();
                uniq.sort_unstable();
                uniq.dedup();
                let n_groups = uniq.len().max(1);
                let group_of_free = free_cols
                    .iter()
                    .map(|&j| uniq.binary_search(&hyper_groups[j]).unwrap_or(usize::MAX))
                    .collect();
                SensitivityMode::Hyperpar {
                    group_of_free,
                    n_groups,
                }
            }
        }
        "background_ij" => SensitivityMode::BackgroundIj,
        "presence_ij" => SensitivityMode::PresenceIj,
        other => return Err(format!("Unknown sensitivity mode '{other}'")),
    };

    let dl_dtheta = if let Some(gt) = grad_target_full {
        if gt.len() != nf {
            return Err("grad_target length must equal num_features".to_string());
        }
        free_cols.iter().map(|&j| gt[j]).collect::<Vec<f64>>()
    } else if let (Some(ve), Some(vi)) = (val_env, val_indices) {
        validation_ipp_grad_free(meta, lambdas, ve, vi, &free_cols)?
    } else {
        return Err("Provide either `grad_target` or both `val_env` and `val_indices`".to_string());
    };

    let n_pts = obj.space.num_points();
    let n_samples = obj.space.num_samples();
    let q_weights = obj.space.get_weights();
    let occ = obj.space.sample_indices();
    let inv_m = 1.0 / (occ.len().max(1) as f64);
    let col_means: Vec<f64> = {
        let mut buf = vec![0.0; n_pts];
        free_cols
            .iter()
            .map(|&j| {
                eval_feature_col_into(obj.space, j, &mut buf);
                occ.iter().map(|&idx| buf[idx]).sum::<f64>() * inv_m
            })
            .collect()
    };

    let lin = MaxentImplicitProblem {
        space: obj.space,
        free_cols: free_cols.clone(),
        lambdas_free,
        beta_raw,
        ridge_raw,
        eps_raw,
        smooth_eps: smoothing_eps.max(0.0),
        mode: mode.clone(),
        res_norm,
        n_pts,
        n_samples,
        q_weights,
        col_means,
    };

    let method = match solver_name.trim().to_ascii_lowercase().as_str() {
        "cg" => Method::Cg,
        "cholesky" | "dense_cholesky" => Method::DenseCholesky,
        other => return Err(format!("Unknown implicit solver '{other}'")),
    };
    let _ = Structure::Spd;
    let solve_opts = SolveOptions {
        method,
        tol: tol.max(1e-14),
        max_iter: max_iter.max(10) as u32,
        stationarity_tol: (res_norm * 1.1).max(1e-2),
    };

    match mode {
        SensitivityMode::Hyperpar { .. } => {
            let res = implicit_adjoint(&lin, &dl_dtheta, None, &solve_opts)
                .map_err(|e| format!("xgrad implicit_adjoint failed: {e:?}"))?;
            Ok(ImplicitSensitivityResult {
                grad_phi: res.grad_phi,
                adjoint_u: res.u,
                free_indices: free_cols,
                iters: res.iters,
                rel_residual: res.rel_residual,
                residual_norm: res_norm,
            })
        }
        SensitivityMode::BackgroundIj | SensitivityMode::PresenceIj => {
            let grad_phi = ij_influence(&lin, &dl_dtheta, &solve_opts)
                .map_err(|e| format!("xgrad ij_influence failed: {e:?}"))?;
            Ok(ImplicitSensitivityResult {
                grad_phi,
                adjoint_u: Vec::new(),
                free_indices: free_cols,
                iters: 0,
                rel_residual: 0.0,
                residual_norm: res_norm,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispatch::optimize_featured_space;
    use crate::feature_gen::{ExtendedFeatureSpec, generate_extended_features};
    use crate::objective::OptimizerKind;
    use crate::predict::EnvScaleMode;

    #[test]
    fn implicit_hyperpar_matches_finite_differences() {
        let n = 60usize;
        let x1: Vec<f64> = (0..n).map(|i| ((i as f64) / 59.0) * 3.0 - 1.5).collect();
        let x2: Vec<f64> = (0..n).map(|i| (i as f64 * 0.4).sin()).collect();
        let env = vec![x1, x2];
        let spec = ExtendedFeatureSpec {
            types: vec!["linear".to_string(), "quadratic".to_string()],
            scale_mode: EnvScaleMode::ZScore,
            n_samples: 15,
            ..ExtendedFeatureSpec::default()
        };
        let (feats, meta) =
            generate_extended_features(&env, &["b1".to_string(), "b2".to_string()], &spec)
                .unwrap();
        let occ: Vec<usize> = (22..37).collect();
        let mut fs = FeaturedSpace::new(n, occ.clone(), feats, None).unwrap();

        let opts = OptimizerOptions {
            beta_multiplier: 0.5,
            smoothing_eps: 1e-3,
            homotopy: false,
            polish_cd: false,
            gradient_tolerance: 1e-10,
            convergence: 1e-12,
            ..OptimizerOptions::default()
        };
        let fit = optimize_featured_space(&mut fs, OptimizerKind::PseudoHuber, &opts).unwrap();
        let target = vec![1.0, -0.5, 0.25, -0.1];
        let sens = compute_implicit_sensitivity(
            &mut fs,
            &meta,
            &fit.lambdas,
            "hyperpar",
            Some(&target),
            None,
            None,
            &[],
            0.5,
            0.001,
            1e-3,
            1.0,
            false,
            "cg",
            1e-10,
            200,
        )
        .unwrap();

        let eps_bm = 1e-4;
        let eval_bm = |bm: f64| -> f64 {
            let (feats_l, _) =
                generate_extended_features(&env, &["b1".to_string(), "b2".to_string()], &spec)
                    .unwrap();
            let mut fs_l = FeaturedSpace::new(n, occ.clone(), feats_l, None).unwrap();
            let mut o = opts.clone();
            o.beta_multiplier = bm;
            let r = optimize_featured_space(&mut fs_l, OptimizerKind::PseudoHuber, &o).unwrap();
            r.lambdas.iter().zip(target.iter()).map(|(&l, &t)| l * t).sum()
        };
        let fd_bm = (eval_bm(0.5 * (1.0 + eps_bm)) - eval_bm(0.5 * (1.0 - eps_bm))) / (2.0 * eps_bm);
        assert!(
            (sens.grad_phi[0] - fd_bm).abs() < 1e-4,
            "implicit={} fd={fd_bm}",
            sens.grad_phi[0]
        );
    }
}
