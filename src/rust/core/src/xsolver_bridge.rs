//! Bridge between [`MaxentObjective`] and `xsolver-core` (`xsolver_prox`,
//! `xsolver_newton_cg`), preserving exact Elastic-Net ridge, sign constraints,
//! Group-Lasso, LKJ C-vine preconditioning, and raw KKT certification.

use std::time::Instant;

use lkj_core::CVineFactor;
use xsolver_core::{
    ActiveGramObjective, BoxBounds, CompositeMethod, CompositePenalty, EvalError, GroupSpec,
    HvpObjective, NonconvexFamily, Preconditioner, SmoothObjective, SolverOptions,
    minimize_composite_gram, minimize_newton_cg,
};

use crate::linalg::cholesky_factor_spd;
use crate::objective::{MaxentObjective, OptimizerOptions, OptimizerResult};
use crate::proximal::build_result;

fn map_eval_err(e: String) -> EvalError {
    if e.contains("non-finite") || e.contains("NaN") {
        EvalError::NonFinite
    } else {
        EvalError::DomainError
    }
}

#[inline]
fn ph_val_grad_hess(x: f64, eps: f64) -> (f64, f64, f64) {
    let r = (x * x + eps * eps).sqrt();
    (r - eps, x / r, (eps * eps) / (r * r * r))
}

struct MaxentSolverAdapter<'a, 'b> {
    obj: &'a mut MaxentObjective<'b>,
    /// Sign flip `s_j in {+1, -1}` (`-1` iff `sign_constraints[j] < 0`) so all
    /// constrained coordinates live in `[0, +inf)`.
    signs: Vec<f64>,
    all_cols: Vec<usize>,
    x_buf: Vec<f64>,
    g_buf: Vec<f64>,
    v_buf: Vec<f64>,
    hv_buf: Vec<f64>,
    /// Optional `pseudo_huber` smoothing epsilon (`None` = unsmoothed).
    ph_eps: Option<f64>,
}

impl<'a, 'b> MaxentSolverAdapter<'a, 'b> {
    fn new(obj: &'a mut MaxentObjective<'b>, ph_eps: Option<f64>) -> Self {
        let n = obj.dim();
        let signs: Vec<f64> = (0..n)
            .map(|j| if obj.sign_constraints[j] < 0 { -1.0 } else { 1.0 })
            .collect();
        let all_cols: Vec<usize> = (0..n).collect();
        Self {
            obj,
            signs,
            all_cols,
            x_buf: vec![0.0; n],
            g_buf: vec![0.0; n],
            v_buf: vec![0.0; n],
            hv_buf: vec![0.0; n],
            ph_eps,
        }
    }

    fn z_to_x(&mut self, z: &[f64]) {
        for (j, (&zj, &sj)) in z.iter().zip(self.signs.iter()).enumerate() {
            self.x_buf[j] = sj * zj;
        }
    }
}

impl SmoothObjective for MaxentSolverAdapter<'_, '_> {
    fn dim(&self) -> usize {
        self.obj.dim()
    }

    fn eval_fg(&mut self, z: &[f64], g_out: &mut [f64]) -> Result<f64, EvalError> {
        let n = z.len();
        self.z_to_x(z);
        let x_copy = self.x_buf.clone();
        let (mut f, _) = self.obj.evaluate(&x_copy, &mut self.g_buf).map_err(map_eval_err)?;
        for j in 0..n {
            g_out[j] = self.signs[j] * self.g_buf[j];
        }
        if let Some(eps) = self.ph_eps {
            let beta = self.obj.beta_slice();
            for j in 0..n {
                if !self.obj.active[j] || beta[j] <= 0.0 {
                    continue;
                }
                let eps_j = eps * self.obj.scale[j];
                let (pv, pg_j, _) = ph_val_grad_hess(self.x_buf[j], eps_j);
                f += beta[j] * pv;
                g_out[j] += self.signs[j] * beta[j] * pg_j;
            }
        }
        if !f.is_finite() || g_out.iter().any(|v| !v.is_finite()) {
            return Err(EvalError::NonFinite);
        }
        Ok(f)
    }

    fn eval_f(&mut self, z: &[f64]) -> Result<f64, EvalError> {
        self.z_to_x(z);
        let x_copy = self.x_buf.clone();
        let (mut f, _) = self.obj.evaluate_loss_only(&x_copy).map_err(map_eval_err)?;
        if let Some(eps) = self.ph_eps {
            let beta = self.obj.beta_slice();
            for j in 0..z.len() {
                if !self.obj.active[j] || beta[j] <= 0.0 {
                    continue;
                }
                let (pv, _, _) = ph_val_grad_hess(self.x_buf[j], eps * self.obj.scale[j]);
                f += beta[j] * pv;
            }
        }
        if !f.is_finite() {
            return Err(EvalError::NonFinite);
        }
        Ok(f)
    }
}

impl HvpObjective for MaxentSolverAdapter<'_, '_> {
    fn prepare_hvp(&mut self, z: &[f64]) -> Result<(), EvalError> {
        self.z_to_x(z);
        let x_copy = self.x_buf.clone();
        self.obj
            .evaluate(&x_copy, &mut self.g_buf)
            .map(|_| ())
            .map_err(map_eval_err)
    }

    fn eval_hvp(&mut self, z: &[f64], v: &[f64], hv_out: &mut [f64]) -> Result<(), EvalError> {
        let n = z.len();
        for j in 0..n {
            self.v_buf[j] = self.signs[j] * v[j];
        }
        self.obj
            .hessian_vec_prod(&self.all_cols, &self.v_buf, &mut self.hv_buf)
            .map_err(map_eval_err)?;
        for j in 0..n {
            hv_out[j] = self.signs[j] * self.hv_buf[j];
        }
        if let Some(eps) = self.ph_eps {
            self.z_to_x(z);
            let beta = self.obj.beta_slice();
            for j in 0..n {
                if !self.obj.active[j] || beta[j] <= 0.0 {
                    continue;
                }
                let (_, _, ph_h) = ph_val_grad_hess(self.x_buf[j], eps * self.obj.scale[j]);
                hv_out[j] += beta[j] * ph_h * v[j];
            }
        }
        Ok(())
    }
}

impl ActiveGramObjective for MaxentSolverAdapter<'_, '_> {
    fn eval_active_gram(
        &mut self,
        z: &[f64],
        active: &[usize],
        gram_out: &mut [f64],
    ) -> Result<(), EvalError> {
        self.prepare_hvp(z)?;
        self.obj
            .centered_gram_subset(active, gram_out)
            .map_err(map_eval_err)?;
        let m = active.len();
        let beta = self.obj.beta_slice();
        for (c, &jc) in active.iter().enumerate() {
            let sc = self.signs[jc];
            for (r, &jr) in active.iter().enumerate() {
                gram_out[c * m + r] *= sc * self.signs[jr];
            }
            if let Some(eps) = self.ph_eps
                && self.obj.active[jc]
                && beta[jc] > 0.0
            {
                let (_, _, ph_h) = ph_val_grad_hess(self.x_buf[jc], eps * self.obj.scale[jc]);
                gram_out[c * m + c] += beta[jc] * ph_h;
            }
        }
        Ok(())
    }
}

/// Pivoted LKJ C-vine Woodbury preconditioner `(D_extra + U U^T)^{-1}` for
/// matrix-free `xsolver_newton_cg`.
struct LkjVinePreconditioner {
    n: usize,
    k: usize,
    signs: Vec<f64>,
    d_inv: Vec<f64>,
    /// `n x k` column-major `U = D_sigma * W_cols` (with sign-flips applied).
    u_mat: Vec<f64>,
    /// Lower Cholesky factor `L_cap` of `I_k + U^T D_extra^{-1} U` (`k x k`).
    cap_chol: Vec<f64>,
}

impl LkjVinePreconditioner {
    fn build(
        obj: &MaxentObjective<'_>,
        z: &[f64],
        ph_eps: Option<f64>,
        vine_rank: usize,
        lkj_eta: f64,
    ) -> Result<Self, EvalError> {
        let n = obj.dim();
        let signs: Vec<f64> = (0..n)
            .map(|j| if obj.sign_constraints[j] < 0 { -1.0 } else { 1.0 })
            .collect();
        let all_cols: Vec<usize> = (0..n).collect();
        let mut var_diag = vec![0.0; n];
        obj.centered_variance_diag(&all_cols, &mut var_diag)
            .map_err(map_eval_err)?;
        let sigma: Vec<f64> = var_diag
            .iter()
            .enumerate()
            .map(|(j, &v)| (v - obj.ridge_diag[j]).max(0.0).sqrt())
            .collect();
        let vine = CVineFactor::build_lazy(&sigma, vine_rank.max(1), lkj_eta.max(1.0), |piv, rem, buf| {
            obj.centered_cov_column(piv, rem, buf)
        })
        .map_err(|_| EvalError::DomainError)?;

        let k = vine.k;
        let max_sig2 = sigma.iter().fold(0.0_f64, |a, &s| a.max(s * s));
        let nu = (1e-6 * max_sig2).max(1e-10);
        let beta = obj.beta_slice();

        let mut d_inv = vec![0.0; n];
        for j in 0..n {
            let mut d_j = (sigma[j] * vine.d_rem[j]).powi(2) + obj.ridge_diag[j] + nu;
            if let Some(eps) = ph_eps
                && obj.active[j]
                && beta[j] > 0.0
            {
                let (_, _, ph_h) = ph_val_grad_hess(signs[j] * z[j], eps * obj.scale[j]);
                d_j += beta[j] * ph_h;
            }
            d_inv[j] = 1.0 / d_j.max(1e-12);
        }

        let mut u_mat = vec![0.0; n * k];
        for l in 0..k {
            for j in 0..n {
                u_mat[l * n + j] = signs[j] * sigma[j] * vine.w_cols[l * n + j];
            }
        }

        let mut cap = vec![0.0; k * k];
        for l in 0..k {
            cap[l * k + l] = 1.0;
            for r in l..k {
                let mut dot = 0.0;
                for j in 0..n {
                    dot += u_mat[l * n + j] * d_inv[j] * u_mat[r * n + j];
                }
                cap[r * k + l] += dot;
                if r != l {
                    cap[l * k + r] = cap[r * k + l];
                }
            }
        }
        let cap_chol = cholesky_factor_spd(&cap, k).map_err(|_| EvalError::DomainError)?;
        Ok(Self {
            n,
            k,
            signs,
            d_inv,
            u_mat,
            cap_chol,
        })
    }
}

impl Preconditioner for LkjVinePreconditioner {
    fn apply(&mut self, r: &[f64], z_out: &mut [f64]) -> Result<(), EvalError> {
        let n = self.n;
        let k = self.k;
        for j in 0..n {
            z_out[j] = self.d_inv[j] * r[j];
        }
        if k == 0 {
            return Ok(());
        }
        let mut rhs_k = vec![0.0; k];
        for (l, rk) in rhs_k.iter_mut().enumerate() {
            let mut s = 0.0;
            for j in 0..n {
                s += self.u_mat[l * n + j] * z_out[j];
            }
            *rk = s;
        }
        let mut y_k = vec![0.0; k];
        for i in 0..k {
            let mut s = rhs_k[i];
            for p in 0..i {
                s -= self.cap_chol[p * k + i] * y_k[p];
            }
            y_k[i] = s / self.cap_chol[i * k + i];
        }
        let mut w_k = vec![0.0; k];
        for i in (0..k).rev() {
            let mut s = y_k[i];
            for p in (i + 1)..k {
                s -= self.cap_chol[i * k + p] * w_k[p];
            }
            w_k[i] = s / self.cap_chol[i * k + i];
        }
        for l in 0..k {
            let wl = w_k[l];
            for j in 0..n {
                z_out[j] -= self.d_inv[j] * self.u_mat[l * n + j] * wl;
            }
        }
        let _ = &self.signs;
        Ok(())
    }
}

fn build_orthant_bounds(obj: &MaxentObjective<'_>) -> (Vec<f64>, Vec<f64>) {
    let n = obj.dim();
    let mut lower = vec![f64::NEG_INFINITY; n];
    let mut upper = vec![f64::INFINITY; n];
    for j in 0..n {
        if !obj.active[j] {
            lower[j] = 0.0;
            upper[j] = 0.0;
        } else if obj.sign_constraints[j] != 0 {
            lower[j] = 0.0;
        }
    }
    (lower, upper)
}

fn make_xsolver_opts(obj: &MaxentObjective<'_>, opts: &OptimizerOptions) -> SolverOptions {
    let max_scale = obj.scale.iter().copied().fold(1.0_f64, f64::max).max(1e-13);
    SolverOptions {
        grad_tol: (opts.gradient_tolerance / max_scale).max(1e-14),
        step_tol: (opts.convergence * 1e-4).max(1e-14),
        max_iter: opts.max_iter,
        max_evals: opts.max_iter.saturating_mul(12).max(500),
        lbfgs_memory: opts.lbfgs_memory.max(3),
        max_cg_iter: obj.dim().clamp(20, 120),
        ..SolverOptions::default()
    }
}

/// Route: `xsolver_prox` (`xsolver_core::minimize_composite_gram` with `ProxNewton`).
pub fn minimize_xsolver_prox(
    obj: &mut MaxentObjective<'_>,
    opts: &OptimizerOptions,
) -> Result<OptimizerResult, String> {
    let n = obj.dim();
    let x0 = obj.initial_scaled_x();
    let (lower, upper) = build_orthant_bounds(obj);
    let bounds = BoxBounds {
        lower: &lower,
        upper: &upper,
    };
    let beta = obj.beta_slice().to_vec();
    let mut l1_weights = vec![0.0; n];
    for j in 0..n {
        if obj.active[j] && obj.groups[j] < 0 {
            l1_weights[j] = beta[j];
        }
    }
    let group_vecs: Vec<(Vec<usize>, f64)> = obj
        .group_members
        .iter()
        .map(|(&gid, members)| {
            let active_m: Vec<usize> = members
                .iter()
                .copied()
                .filter(|&j| obj.active[j])
                .collect();
            (active_m, obj.group_weights[&gid])
        })
        .filter(|(m, _)| !m.is_empty())
        .collect();
    let group_specs: Vec<GroupSpec<'_>> = group_vecs
        .iter()
        .map(|(idx, w)| GroupSpec {
            indices: idx.as_slice(),
            weight: *w,
        })
        .collect();

    let pen_spec = CompositePenalty {
        l1_weights: &l1_weights,
        l2_weights: &[],
        groups: &group_specs,
        bounds: Some(bounds),
        nonconvex: NonconvexFamily::Convex,
    };
    let xs_opts = make_xsolver_opts(obj, opts);
    let t0 = Instant::now();
    let mut adapter = MaxentSolverAdapter::new(obj, None);
    let z0: Vec<f64> = x0
        .iter()
        .zip(adapter.signs.iter())
        .map(|(&xv, &sv)| sv * xv)
        .collect();
    let rep = minimize_composite_gram(
        &mut adapter,
        &z0,
        &pen_spec,
        CompositeMethod::ProxNewton {
            cg_switch_threshold: opts.cg_switch_threshold,
        },
        &xs_opts,
    );
    let elapsed = t0.elapsed().as_secs_f64();

    let mut x_final: Vec<f64> = rep
        .x
        .iter()
        .zip(adapter.signs.iter())
        .map(|(&zv, &sv)| sv * zv)
        .collect();
    obj.project_feasible(&mut x_final);
    let mut g = vec![0.0; n];
    let (smooth, pen) = obj.evaluate(&x_final, &mut g)?;
    let mut pg = vec![0.0; n];
    obj.pseudo_gradient(&x_final, &g, &mut pg);
    let kkt = obj.kkt_sup_norm(&pg);
    let converged = rep.status.is_converged() || kkt < opts.gradient_tolerance;

    Ok(build_result(
        "xsolver_prox",
        obj,
        &x_final,
        &g,
        smooth,
        pen,
        rep.iterations,
        converged,
        rep.hvp_evals,
        rep.iterations,
        0,
        rep.f_evals,
        n,
        0.0,
        elapsed,
        0.0,
        kkt,
    ))
}

/// Route: `xsolver_newton_cg` (`xsolver_core::minimize_newton_cg` preconditioned by `lkj::CVineFactor`).
pub fn minimize_xsolver_newton_cg(
    obj: &mut MaxentObjective<'_>,
    opts: &OptimizerOptions,
) -> Result<OptimizerResult, String> {
    if obj.has_groups() {
        return Err("xsolver_newton_cg does not support group penalty".to_string());
    }
    let n = obj.dim();
    let mut x = obj.initial_scaled_x();
    let (lower, upper) = build_orthant_bounds(obj);
    let bounds = BoxBounds {
        lower: &lower,
        upper: &upper,
    };
    let smooth_only = opts.beta_multiplier == 0.0 || opts.alpha == 0.0;
    let eps_schedule: Vec<Option<f64>> = if smooth_only {
        vec![None]
    } else if opts.homotopy {
        vec![
            Some(1e-2),
            Some(1e-4),
            Some(opts.smoothing_eps.clamp(1e-9, 1e-6)),
        ]
    } else {
        vec![Some(opts.smoothing_eps.max(1e-9))]
    };

    let t0 = Instant::now();
    let mut total_iters = 0usize;
    let mut total_evals = 0usize;
    let mut total_hvps = 0usize;
    let mut last_converged = false;
    let stage_iters = (opts.max_iter / eps_schedule.len().max(1)).max(20);

    for (idx, &ph_eps) in eps_schedule.iter().enumerate() {
        let is_last = idx + 1 == eps_schedule.len();
        let mut stage_opts = make_xsolver_opts(obj, opts);
        stage_opts.max_iter = stage_iters;
        if !is_last {
            stage_opts.grad_tol = (stage_opts.grad_tol * 100.0).max(1e-4);
        }
        let mut g_init = vec![0.0; n];
        let _ = obj.evaluate(&x, &mut g_init)?;
        let z0: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(j, &xv)| if obj.sign_constraints[j] < 0 { -xv } else { xv })
            .collect();
        let mut precond =
            LkjVinePreconditioner::build(obj, &z0, ph_eps, opts.vine_rank, opts.lkj_eta)
                .map_err(|_| "Failed to build LKJ C-vine preconditioner".to_string())?;
        let mut adapter = MaxentSolverAdapter::new(obj, ph_eps);
        let rep = minimize_newton_cg(&mut adapter, &z0, Some(bounds), &mut precond, &stage_opts);
        total_iters += rep.iterations;
        total_evals += rep.f_evals;
        total_hvps += rep.hvp_evals;
        last_converged = rep.status.is_converged();
        for (j, (&zv, &sj)) in rep.x.iter().zip(adapter.signs.iter()).enumerate() {
            x[j] = sj * zv;
        }
        obj.project_feasible(&mut x);
    }

    if !smooth_only && opts.homotopy && opts.polish_cd {
        let pre_polish_sec = t0.elapsed().as_secs_f64();
        let x_raw = obj.to_raw_x(&x);
        obj.space.set_lambdas(&x_raw)?;
        let mut polish_opts = opts.clone();
        polish_opts.max_iter = 25;
        let mut res = minimize_xsolver_prox(obj, &polish_opts)?;
        res.optimizer = "xsolver_newton_cg".to_string();
        res.iterations += total_iters;
        res.n_evals += total_evals;
        res.inner_iterations += total_hvps;
        res.subproblem_seconds += pre_polish_sec;
        return Ok(res);
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let mut g = vec![0.0; n];
    let (smooth, pen) = obj.evaluate(&x, &mut g)?;
    let mut pg = vec![0.0; n];
    obj.pseudo_gradient(&x, &g, &mut pg);
    let kkt = obj.kkt_sup_norm(&pg);
    let converged = last_converged || kkt < opts.gradient_tolerance;

    Ok(build_result(
        "xsolver_newton_cg",
        obj,
        &x,
        &g,
        smooth,
        pen,
        total_iters,
        converged,
        total_hvps,
        eps_schedule.len(),
        0,
        total_evals,
        n,
        0.0,
        elapsed,
        0.0,
        kkt,
    ))
}
