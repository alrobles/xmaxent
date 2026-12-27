//! Intrinsic Riemannian SPD and Poly-Hyperbolic-Cholesky ellipsoidal
//! MaxEnt estimation via `xmanifold-core`, guaranteeing strictly
//! positive-definite precision matrices `Omega in S_{++}^d` under exact IPP
//! log-likelihood.

use std::time::Instant;

use maxentrust::FeaturedSpace;
use xmanifold_core::{
    CorrPolyHyperbolic, Euclidean, Manifold, ManifoldBlock, Product2, ProductManifold,
    RiemannianObjective, RiemannianSolverOptions, SolveStatus, SolverMethod, SpdLogCholesky,
    lower_tri_mul_lt, minimize_riemannian, solve_lower_tri, solve_lower_tri_transpose,
};
use xsolver_core::lhs_unit_colmajor;

use crate::ellipsoid_basis::LqpBasis;
use crate::feature_gen::ExtendedFeatureMeta;
use crate::objective::OptimizerResult;

/// Riemannian parameterization geometry for ellipsoidal MaxEnt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EllipsoidGeometry {
    SpdLogChol,
    CorrPhc,
}

impl EllipsoidGeometry {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "spd_log_chol" | "log_chol" => Ok(Self::SpdLogChol),
            "corr_phc" | "phc" => Ok(Self::CorrPhc),
            other => Err(format!("Unknown ellipsoid geometry '{other}'")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SpdLogChol => "spd_log_chol",
            Self::CorrPhc => "corr_phc",
        }
    }
}

/// Parse Riemannian solver method name for `xmaxent_ellipsoid_fit`.
pub fn parse_manifold_method(s: &str) -> Result<SolverMethod, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "rlbfgs" | "auto" => Ok(SolverMethod::RLbfgs),
        "rbfgs_hz" | "bfgs" => Ok(SolverMethod::RBfgsHz),
        "rtr_cg" | "tr" => Ok(SolverMethod::RTrCg),
        "rcg" | "cg" => Ok(SolverMethod::RCg),
        other => Err(format!("Unknown Riemannian method '{other}'")),
    }
}

/// Result of [`fit_ellipsoid_manifold`].
#[derive(Debug, Clone)]
pub struct EllipsoidManifoldResult {
    pub opt_result: OptimizerResult,
    pub geometry: String,
    pub method: String,
    pub rgrad_norm: f64,
    pub min_eig_z: f64,
    pub status_code: i32,
}

fn spd_inverse_from_chol(d: usize, l_dense: &[f64]) -> Result<Vec<f64>, xmanifold_core::EvalError> {
    let mut inv = vec![0.0; d * d];
    for j in 0..d {
        inv[j * d + j] = 1.0;
    }
    solve_lower_tri(d, d, l_dense, &mut inv)?;
    solve_lower_tri_transpose(d, d, l_dense, &mut inv)?;
    Ok(inv)
}

struct SpdLogCholObj<'a> {
    space: &'a mut FeaturedSpace,
    basis: &'a LqpBasis,
    spd_man: SpdLogCholesky,
    reg_tau: f64,
    reg_nu: f64,
}

impl RiemannianObjective for SpdLogCholObj<'_> {
    fn eval_cost(&mut self, x: &[f64]) -> Result<f64, xmanifold_core::EvalError> {
        let d = self.basis.d;
        let mu_z = &x[..d];
        let l_packed = &x[d..];
        let mut l_dense = vec![0.0; d * d];
        self.spd_man.to_lower_dense(l_packed, &mut l_dense)?;
        let mut om_z = vec![0.0; d * d];
        lower_tri_mul_lt(d, &l_dense, &mut om_z);
        let mut val = self.basis.eval_mu_om(self.space, mu_z, &om_z, None, None)?;
        if self.reg_tau > 0.0 {
            let tr: f64 = (0..d).map(|a| om_z[a * d + a]).sum();
            val += 0.5 * self.reg_tau * tr;
        }
        if self.reg_nu > 0.0 {
            let logdet: f64 = 2.0 * (0..d).map(|a| l_dense[a * d + a].ln()).sum::<f64>();
            val -= 0.5 * self.reg_nu * logdet;
        }
        Ok(val)
    }

    fn eval_cost_egrad(
        &mut self,
        x: &[f64],
        egrad_out: &mut [f64],
    ) -> Result<f64, xmanifold_core::EvalError> {
        let d = self.basis.d;
        let mu_z = &x[..d];
        let l_packed = &x[d..];
        let mut l_dense = vec![0.0; d * d];
        self.spd_man.to_lower_dense(l_packed, &mut l_dense)?;
        let mut om_z = vec![0.0; d * d];
        lower_tri_mul_lt(d, &l_dense, &mut om_z);

        let mut g_mu = vec![0.0; d];
        let mut g_om = vec![0.0; d * d];
        let mut val =
            self.basis
                .eval_mu_om(self.space, mu_z, &om_z, Some(&mut g_mu), Some(&mut g_om))?;
        if self.reg_tau > 0.0 {
            let tr: f64 = (0..d).map(|a| om_z[a * d + a]).sum();
            val += 0.5 * self.reg_tau * tr;
            for a in 0..d {
                g_om[a * d + a] += 0.5 * self.reg_tau;
            }
        }
        if self.reg_nu > 0.0 {
            let logdet: f64 = 2.0 * (0..d).map(|a| l_dense[a * d + a].ln()).sum::<f64>();
            val -= 0.5 * self.reg_nu * logdet;
            let om_inv = spd_inverse_from_chol(d, &l_dense)?;
            for idx_m in 0..(d * d) {
                g_om[idx_m] -= 0.5 * self.reg_nu * om_inv[idx_m];
            }
        }
        egrad_out[..d].copy_from_slice(&g_mu);
        self.spd_man
            .pullback_spd_grad(l_packed, &g_om, &mut egrad_out[d..])?;
        Ok(val)
    }
}

struct CorrPhcObj<'a> {
    space: &'a mut FeaturedSpace,
    basis: &'a LqpBasis,
    phc: CorrPolyHyperbolic,
    reg_tau: f64,
    reg_nu: f64,
    lkj_eta: f64,
}

type SigmaOmegaTuple = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

impl CorrPhcObj<'_> {
    fn build_sigma_omega(
        &self,
        log_sd: &[f64],
        w: &[f64],
    ) -> Result<SigmaOmegaTuple, xmanifold_core::EvalError> {
        let d = self.basis.d;
        let sd: Vec<f64> = log_sd.iter().map(|&v| v.clamp(-12.0, 12.0).exp()).collect();
        let mut l_r = vec![0.0; d * d];
        self.phc.to_cholesky(w, &mut l_r)?;
        let mut r_mat = vec![0.0; d * d];
        lower_tri_mul_lt(d, &l_r, &mut r_mat);
        let r_inv = spd_inverse_from_chol(d, &l_r)?;
        let mut om_z = vec![0.0; d * d];
        for b in 0..d {
            for a in 0..d {
                om_z[b * d + a] = r_inv[b * d + a] / (sd[a] * sd[b]);
            }
        }
        Ok((sd, l_r, r_mat, om_z))
    }
}

impl RiemannianObjective for CorrPhcObj<'_> {
    fn eval_cost(&mut self, x: &[f64]) -> Result<f64, xmanifold_core::EvalError> {
        let d = self.basis.d;
        let mu_z = &x[..d];
        let log_sd = &x[d..(2 * d)];
        let w = &x[(2 * d)..];
        let (_sd, l_r, _, om_z) = self.build_sigma_omega(log_sd, w)?;
        let mut val = self.basis.eval_mu_om(self.space, mu_z, &om_z, None, None)?;
        if self.reg_tau > 0.0 {
            let tr: f64 = (0..d).map(|a| om_z[a * d + a]).sum();
            val += 0.5 * self.reg_tau * tr;
        }
        let log_det_r: f64 = 2.0 * (0..d).map(|a| l_r[a * d + a].ln()).sum::<f64>();
        if self.reg_nu > 0.0 {
            let log_det_om = -2.0 * log_sd.iter().map(|&v| v.clamp(-12.0, 12.0)).sum::<f64>() - log_det_r;
            val -= 0.5 * self.reg_nu * log_det_om;
        }
        if (self.lkj_eta - 1.0).abs() > 1e-15 {
            val -= (self.lkj_eta - 1.0) * log_det_r;
        }
        Ok(val)
    }

    fn eval_cost_egrad(
        &mut self,
        x: &[f64],
        egrad_out: &mut [f64],
    ) -> Result<f64, xmanifold_core::EvalError> {
        let d = self.basis.d;
        let mu_z = &x[..d];
        let log_sd = &x[d..(2 * d)];
        let w = &x[(2 * d)..];
        let (sd, l_r, r_mat, om_z) = self.build_sigma_omega(log_sd, w)?;

        let mut g_mu = vec![0.0; d];
        let mut g_om = vec![0.0; d * d];
        let mut val =
            self.basis
                .eval_mu_om(self.space, mu_z, &om_z, Some(&mut g_mu), Some(&mut g_om))?;
        if self.reg_tau > 0.0 {
            let tr: f64 = (0..d).map(|a| om_z[a * d + a]).sum();
            val += 0.5 * self.reg_tau * tr;
            for a in 0..d {
                g_om[a * d + a] += 0.5 * self.reg_tau;
            }
        }
        let log_det_r: f64 = 2.0 * (0..d).map(|a| l_r[a * d + a].ln()).sum::<f64>();
        let mut sigma_z = vec![0.0; d * d];
        for b in 0..d {
            for a in 0..d {
                sigma_z[b * d + a] = sd[a] * r_mat[b * d + a] * sd[b];
            }
        }
        if self.reg_nu > 0.0 {
            let log_det_om = -2.0 * log_sd.iter().map(|&v| v.clamp(-12.0, 12.0)).sum::<f64>() - log_det_r;
            val -= 0.5 * self.reg_nu * log_det_om;
            for idx_m in 0..(d * d) {
                g_om[idx_m] -= 0.5 * self.reg_nu * sigma_z[idx_m];
            }
        }
        // dL/dSigma = -Omega * (dL/dOmega) * Omega
        let mut tmp = vec![0.0; d * d];
        for b in 0..d {
            for a in 0..d {
                let mut s = 0.0;
                for c in 0..d {
                    s += om_z[c * d + a] * g_om[b * d + c];
                }
                tmp[b * d + a] = s;
            }
        }
        let mut g_sig = vec![0.0; d * d];
        for b in 0..d {
            for a in 0..d {
                let mut s = 0.0;
                for c in 0..d {
                    s -= tmp[c * d + a] * om_z[b * d + c];
                }
                g_sig[b * d + a] = s;
            }
        }
        for a in 0..d {
            let mut s = 0.0;
            for b in 0..d {
                s += g_sig[b * d + a] * r_mat[b * d + a] * sd[b];
            }
            egrad_out[d + a] = 2.0 * sd[a] * s;
        }

        let mut g_r = vec![0.0; d * d];
        for b in 0..d {
            for a in 0..d {
                if a != b {
                    g_r[b * d + a] = sd[a] * g_sig[b * d + a] * sd[b];
                }
            }
        }
        self.phc
            .pullback_corr_grad(w, &g_r, &mut egrad_out[(2 * d)..])?;

        if (self.lkj_eta - 1.0).abs() > 1e-15 {
            val -= (self.lkj_eta - 1.0) * log_det_r;
            let mut g_l_lkj = vec![0.0; d * d];
            for a in 1..d {
                g_l_lkj[a * d + a] = -2.0 * (self.lkj_eta - 1.0) / l_r[a * d + a];
            }
            let mut g_w_lkj = vec![0.0; w.len()];
            self.phc
                .pullback_cholesky_grad(w, &l_r, &g_l_lkj, &mut g_w_lkj)?;
            for (dst, &gw) in egrad_out[(2 * d)..].iter_mut().zip(g_w_lkj.iter()) {
                *dst += gw;
            }
        }

        egrad_out[..d].copy_from_slice(&g_mu);
        Ok(val)
    }
}

fn empirical_presence_init(
    basis: &LqpBasis,
    train_env: &[Vec<f64>],
    sample_indices: &[usize],
) -> (Vec<f64>, Vec<f64>) {
    let d = basis.d;
    let m = sample_indices.len().max(1) as f64;
    let mut mu_z = vec![0.0; d];
    for &idx in sample_indices {
        for (a, &vi) in basis.cont_var_indices.iter().enumerate() {
            let z = (train_env[vi][idx] - basis.c0[a]) / basis.cs[a];
            mu_z[a] += z / m;
        }
    }
    let mut cov = vec![0.0; d * d];
    for &idx in sample_indices {
        for (a, &va) in basis.cont_var_indices.iter().enumerate() {
            let za = (train_env[va][idx] - basis.c0[a]) / basis.cs[a] - mu_z[a];
            for (b, &vb) in basis.cont_var_indices.iter().enumerate() {
                let zb = (train_env[vb][idx] - basis.c0[b]) / basis.cs[b] - mu_z[b];
                cov[b * d + a] += za * zb / m;
            }
        }
    }
    for a in 0..d {
        cov[a * d + a] = 0.85 * cov[a * d + a] + 0.15;
        for b in 0..d {
            if a != b {
                cov[b * d + a] *= 0.85;
            }
        }
    }
    (mu_z, cov)
}

#[allow(clippy::too_many_arguments)]
fn build_multistart_points<M: Manifold>(
    man: &M,
    s0: &[f64],
    split: usize,
    scale_lo: f64,
    scale_hi: f64,
    n_st: usize,
    unit_samples: Option<&[f64]>,
    seed: u64,
) -> Result<Vec<Vec<f64>>, String> {
    let amb = man.ambient_dim();
    let mut starts = vec![s0.to_vec()];
    if n_st <= 1 {
        return Ok(starts);
    }
    let u_buf = match unit_samples {
        Some(u) if u.len() == amb * n_st => u.to_vec(),
        _ => {
            let mut buf = vec![0.0; n_st * amb];
            lhs_unit_colmajor(n_st, amb, seed, &mut buf)
                .map_err(|_| "LHS sampling failed".to_string())?;
            buf
        }
    };
    for k in 1..n_st {
        let mut sk = s0.to_vec();
        for i in 0..split {
            sk[i] += scale_lo * xmanifold_core::normal_icdf(u_buf[i * n_st + k]);
        }
        for p in split..amb {
            sk[p] += scale_hi * xmanifold_core::normal_icdf(u_buf[p * n_st + k]);
        }
        let sk_in = sk.clone();
        let _ = man.project_point(&sk_in, &mut sk);
        starts.push(sk);
    }
    Ok(starts)
}

/// Fit an intrinsically SPD ellipsoidal MaxEnt model on `space` via `xmanifold-core`.
#[allow(clippy::too_many_arguments)]
pub fn fit_ellipsoid_manifold(
    space: &mut FeaturedSpace,
    meta: &[ExtendedFeatureMeta],
    train_env: &[Vec<f64>],
    is_categorical: &[bool],
    geometry: EllipsoidGeometry,
    method: SolverMethod,
    reg_tau: f64,
    reg_nu: f64,
    lkj_eta: f64,
    n_starts: usize,
    unit_samples: Option<&[f64]>,
    max_iter: usize,
    grad_tol: f64,
    seed: u64,
) -> Result<EllipsoidManifoldResult, String> {
    if !reg_tau.is_finite() || reg_tau < 0.0 || !reg_nu.is_finite() || reg_nu < 0.0 {
        return Err("reg_tau and reg_nu must be finite and >= 0".to_string());
    }
    space.set_sample_expectations(0.0, 0.001)?;
    let basis = LqpBasis::extract(meta, is_categorical)?;
    let d = basis.d;
    if geometry == EllipsoidGeometry::CorrPhc && d < 2 {
        return Err("geometry = 'corr_phc' requires at least 2 continuous variables".to_string());
    }
    let (mu0, cov0) = empirical_presence_init(&basis, train_env, space.sample_indices());

    let opts = RiemannianSolverOptions {
        method,
        grad_tol: grad_tol.max(1e-12),
        step_tol: 1e-12,
        max_iters: max_iter.max(1),
        max_evals: max_iter.saturating_mul(8).max(400),
        ..RiemannianSolverOptions::default()
    };

    let n_st = n_starts.max(1);
    let t0 = Instant::now();

    let (best_x, best_f, best_rgrad, best_iters, best_evals, best_status, best_om) = match geometry {
        EllipsoidGeometry::SpdLogChol => {
            let man = Product2 {
                first: Euclidean::new(d).map_err(|e| e.to_string())?,
                second: SpdLogCholesky::new(d).map_err(|e| e.to_string())?,
            };
            let amb = man.ambient_dim();
            let mut s0 = vec![0.0; amb];
            s0[..d].copy_from_slice(&mu0);
            let om0 = crate::linalg::cholesky_factor_spd(&cov0, d).and_then(|l| {
                spd_inverse_from_chol(d, &l).map_err(|_| "inv".to_string())
            });
            let spd_man = man.second;
            if let Ok(om_init) = om0 {
                let _ = spd_man.from_spd(&om_init, &mut s0[d..]);
            } else {
                let _ = spd_man.base_point(&mut s0[d..]);
            }
            let starts = build_multistart_points(&man, &s0, d, 0.5, 0.15, n_st, unit_samples, seed)?;

            let mut best: Option<(Vec<f64>, f64, f64, usize, usize, SolveStatus)> = None;
            for x0 in &starts {
                let mut obj = SpdLogCholObj {
                    space,
                    basis: &basis,
                    spd_man,
                    reg_tau,
                    reg_nu,
                };
                let rep = minimize_riemannian(&man, &mut obj, x0, &opts);
                let replace = match &best {
                    None => true,
                    Some((_, bf, _, _, _, _)) => rep.f_val.is_finite() && rep.f_val < *bf,
                };
                if replace {
                    best = Some((rep.x, rep.f_val, rep.rgrad_norm, rep.iterations, rep.f_evals, rep.status));
                }
            }
            let (bx, bf, brg, bi, be, bst) = best.ok_or("no start evaluated")?;
            let mut l_dense = vec![0.0; d * d];
            spd_man.to_lower_dense(&bx[d..], &mut l_dense).map_err(|e| e.to_string())?;
            let mut om = vec![0.0; d * d];
            lower_tri_mul_lt(d, &l_dense, &mut om);
            (bx, bf, brg, bi, be, bst, om)
        }
        EllipsoidGeometry::CorrPhc => {
            let phc = CorrPolyHyperbolic::new(d).map_err(|e| e.to_string())?;
            let man = ProductManifold::new(vec![
                ManifoldBlock::Euclidean(Euclidean::new(d).map_err(|e| e.to_string())?),
                ManifoldBlock::Euclidean(Euclidean::new(d).map_err(|e| e.to_string())?),
                ManifoldBlock::CorrPolyHyperbolic(phc),
            ])
            .map_err(|e| e.to_string())?;
            let amb = man.ambient_dim();
            let mut s0 = vec![0.0; amb];
            s0[..d].copy_from_slice(&mu0);
            let mut sd0 = vec![1.0; d];
            for a in 0..d {
                sd0[a] = cov0[a * d + a].max(1e-4).sqrt();
                s0[d + a] = sd0[a].ln();
            }
            let mut cor0 = vec![0.0; d * d];
            for b in 0..d {
                for a in 0..d {
                    cor0[b * d + a] = cov0[b * d + a] / (sd0[a] * sd0[b]);
                }
                cor0[b * d + b] = 1.0;
            }
            let _ = phc.from_corr(&cor0, &mut s0[(2 * d)..]);
            let starts = build_multistart_points(&man, &s0, 2 * d, 0.35, 0.25, n_st, unit_samples, seed)?;

            let mut best: Option<(Vec<f64>, f64, f64, usize, usize, SolveStatus)> = None;
            for x0 in &starts {
                let mut obj = CorrPhcObj {
                    space,
                    basis: &basis,
                    phc,
                    reg_tau,
                    reg_nu,
                    lkj_eta,
                };
                let rep = minimize_riemannian(&man, &mut obj, x0, &opts);
                let replace = match &best {
                    None => true,
                    Some((_, bf, _, _, _, _)) => rep.f_val.is_finite() && rep.f_val < *bf,
                };
                if replace {
                    best = Some((rep.x, rep.f_val, rep.rgrad_norm, rep.iterations, rep.f_evals, rep.status));
                }
            }
            let (bx, bf, brg, bi, be, bst) = best.ok_or("no start evaluated")?;
            let obj_tmp = CorrPhcObj {
                space,
                basis: &basis,
                phc,
                reg_tau,
                reg_nu,
                lkj_eta,
            };
            let (_, _, _, om) = obj_tmp
                .build_sigma_omega(&bx[d..(2 * d)], &bx[(2 * d)..])
                .map_err(|_| "failed to reconstruct Omega".to_string())?;
            (bx, bf, brg, bi, be, bst, om)
        }
    };

    let elapsed = t0.elapsed().as_secs_f64();
    let _ = best_f;
    let mut lam_final = vec![0.0; basis.nf];
    basis.write_lambdas(&best_x[..d], &best_om, &mut lam_final);
    let mut g_final = vec![0.0; basis.nf];
    let (smooth, _) = space.eval_loss_and_grad(&lam_final, &[], &mut g_final)?;
    let (evals_om, _) = crate::linalg::symmetric_jacobi_eigen(&best_om, d)?;
    let min_eig_z = evals_om.into_iter().fold(f64::INFINITY, f64::min);

    let df = lam_final.iter().filter(|&&v| v != 0.0).count();
    let moment_res = g_final.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let opt_result = OptimizerResult {
        optimizer: format!("xmanifold_{}", geometry.as_str()),
        loss: smooth,
        unpenalized_loss: smooth,
        penalty: 0.0,
        entropy: space.get_entropy(),
        log_normalizer: space.log_normalizer(),
        loglik: space.log_likelihood_multinomial(),
        nobs: space.num_samples(),
        df,
        iterations: best_iters,
        converged: best_status.is_converged() || best_rgrad < grad_tol,
        n_evals: best_evals,
        inner_iterations: 0,
        hessian_builds: 0,
        hessian_reuses: 0,
        line_search_trials: 0,
        max_working_set: basis.lqp_cols.len(),
        hessian_seconds: 0.0,
        subproblem_seconds: elapsed,
        line_search_seconds: 0.0,
        kkt_residual: best_rgrad,
        moment_residual: moment_res,
        smoothing_bias_bound: 0.0,
        lambdas: lam_final,
    };

    Ok(EllipsoidManifoldResult {
        opt_result,
        geometry: geometry.as_str().to_string(),
        method: format!("{method:?}"),
        rgrad_norm: best_rgrad,
        min_eig_z,
        status_code: best_status.code(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature_gen::{ExtendedFeatureSpec, generate_extended_features};
    use crate::predict::EnvScaleMode;

    #[test]
    fn riemannian_pullbacks_match_central_finite_differences() {
        let n = 60usize;
        let x1: Vec<f64> = (0..n).map(|i| ((i as f64) / 59.0) * 4.0 - 2.0).collect();
        let x2: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin() * 1.5).collect();
        let env = vec![x1, x2];
        let spec = ExtendedFeatureSpec {
            types: vec!["linear".to_string(), "quadratic".to_string(), "product".to_string()],
            scale_mode: EnvScaleMode::ZScore,
            n_samples: 15,
            ..ExtendedFeatureSpec::default()
        };
        let (feats, meta) =
            generate_extended_features(&env, &["b1".to_string(), "b2".to_string()], &spec)
                .unwrap();
        let occ: Vec<usize> = (22..37).collect();
        let mut fs = FeaturedSpace::new(n, occ, feats, None).unwrap();
        fs.set_sample_expectations(0.1, 0.001).unwrap();
        let basis = LqpBasis::extract(&meta, &[false, false]).unwrap();

        let eps = 1e-6;
        // 1. SpdLogCholesky pullback check
        let spd_man = SpdLogCholesky::new(2).unwrap();
        let mut x_spd = vec![0.1, -0.2, 0.9, 0.25, 1.1];
        let mut g_spd = vec![0.0; x_spd.len()];
        {
            let mut obj = SpdLogCholObj {
                space: &mut fs,
                basis: &basis,
                spd_man,
                reg_tau: 1e-3,
                reg_nu: 1e-3,
            };
            obj.eval_cost_egrad(&x_spd, &mut g_spd).unwrap();
            for k in 0..x_spd.len() {
                let orig = x_spd[k];
                x_spd[k] = orig + eps;
                let fp = obj.eval_cost(&x_spd).unwrap();
                x_spd[k] = orig - eps;
                let fm = obj.eval_cost(&x_spd).unwrap();
                x_spd[k] = orig;
                let fd = (fp - fm) / (2.0 * eps);
                assert!((g_spd[k] - fd).abs() < 1e-6, "spd k={k} g={} fd={fd}", g_spd[k]);
            }
        }

        // 2. CorrPolyHyperbolic + LKJ pullback check
        let phc = CorrPolyHyperbolic::new(2).unwrap();
        let mut x_phc = vec![0.1, -0.2, 0.15, -0.1, 0.45];
        let mut g_phc = vec![0.0; x_phc.len()];
        let mut obj2 = CorrPhcObj {
            space: &mut fs,
            basis: &basis,
            phc,
            reg_tau: 1e-3,
            reg_nu: 1e-3,
            lkj_eta: 1.5,
        };
        obj2.eval_cost_egrad(&x_phc, &mut g_phc).unwrap();
        for k in 0..x_phc.len() {
            let orig = x_phc[k];
            x_phc[k] = orig + eps;
            let fp = obj2.eval_cost(&x_phc).unwrap();
            x_phc[k] = orig - eps;
            let fm = obj2.eval_cost(&x_phc).unwrap();
            x_phc[k] = orig;
            let fd = (fp - fm) / (2.0 * eps);
            assert!((g_phc[k] - fd).abs() < 1e-6, "phc k={k} g={} fd={fd}", g_phc[k]);
        }
    }

    #[test]
    fn fit_ellipsoid_manifold_initializes_fresh_space_expectations() {
        let n = 100usize;
        let x1: Vec<f64> = (0..n).map(|i| ((i as f64) / 99.0) * 4.0 - 2.0).collect();
        let x2: Vec<f64> = (0..n).map(|i| (i as f64 * 0.29).sin() * 1.5).collect();
        let env = vec![x1, x2];
        let spec = ExtendedFeatureSpec {
            types: vec!["linear".to_string(), "quadratic".to_string(), "product".to_string()],
            scale_mode: EnvScaleMode::ZScore,
            n_samples: 20,
            ..ExtendedFeatureSpec::default()
        };
        let (feats, meta) =
            generate_extended_features(&env, &["b1".to_string(), "b2".to_string()], &spec)
                .unwrap();
        let occ: Vec<usize> = (35..55).collect();
        let mut fs = FeaturedSpace::new(n, occ, feats, None).unwrap();
        let res = fit_ellipsoid_manifold(
            &mut fs,
            &meta,
            &env,
            &[false, false],
            EllipsoidGeometry::SpdLogChol,
            SolverMethod::RLbfgs,
            1e-4,
            0.0,
            1.0,
            1,
            None,
            200,
            1e-6,
            42,
        )
        .unwrap();
        assert!(res.opt_result.loss < (n as f64).ln() - 0.1);
        assert!(res.min_eig_z > 0.0);
    }
}
