//! Pure-Rust IPP profile likelihood engine powered by `xsolver_core::minimize`
//! (`Method::BfgsHz` with Hager-Zhang Approximate Wolfe line search).

use xsolver_core::{EvalError, Method, SmoothObjective, SolverOptions, minimize};

struct ProfileSubproblem<'a> {
    design: &'a [f64],
    n_pts: usize,
    logp: &'a [f64],
    obs: &'a [f64],
    free_cols: Vec<usize>,
    fixed_col: Option<usize>,
    fixed_delta: f64,
    mode: ProfileMode,
    j_l: usize,
    j_q: usize,
    mle: &'a [f64],
    z0: f64,
    eta_buf: Vec<f64>,
    probs_buf: Vec<f64>,
}

enum ProfileMode {
    FixedCoord,
    FlatAll,
    OptimumRay,
}

impl<'a> ProfileSubproblem<'a> {
    fn eval_delta(&mut self, delta_full: &[f64], g_full: Option<&mut [f64]>) -> Result<f64, EvalError> {
        let n_pts = self.n_pts;
        let p = self.obs.len();
        self.eta_buf.copy_from_slice(self.logp);
        for (col_idx, &d_j) in delta_full.iter().enumerate() {
            if d_j == 0.0 {
                continue;
            }
            let col = &self.design[col_idx * n_pts..(col_idx + 1) * n_pts];
            for i in 0..n_pts {
                self.eta_buf[i] += col[i] * d_j;
            }
        }
        let shift = self
            .eta_buf
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if !shift.is_finite() {
            return Err(EvalError::NonFinite);
        }
        let mut sum_e = 0.0_f64;
        for i in 0..n_pts {
            let e = (self.eta_buf[i] - shift).exp();
            self.probs_buf[i] = e;
            sum_e += e;
        }
        if sum_e <= 0.0 || !sum_e.is_finite() {
            return Err(EvalError::NonFinite);
        }
        let inv_s = 1.0 / sum_e;
        let mut lin_obs = 0.0_f64;
        for col_idx in 0..p {
            lin_obs += self.obs[col_idx] * delta_full[col_idx];
        }
        let val = shift + sum_e.ln() - lin_obs;
        if let Some(gf) = g_full {
            for pb in &mut self.probs_buf {
                *pb *= inv_s;
            }
            for col_idx in 0..p {
                let col = &self.design[col_idx * n_pts..(col_idx + 1) * n_pts];
                let mut e_q = 0.0_f64;
                for i in 0..n_pts {
                    e_q += self.probs_buf[i] * col[i];
                }
                gf[col_idx] = e_q - self.obs[col_idx];
            }
        }
        Ok(val)
    }

    fn build_delta(&self, par: &[f64]) -> Vec<f64> {
        let p = self.obs.len();
        let mut delta = vec![0.0; p];
        match self.mode {
            ProfileMode::FixedCoord => {
                if let Some(fc) = self.fixed_col {
                    delta[fc] = self.fixed_delta;
                }
                for (a, &col) in self.free_cols.iter().enumerate() {
                    delta[col] = par[a];
                }
            }
            ProfileMode::FlatAll => {
                delta[self.j_l] = -self.mle[self.j_l];
                delta[self.j_q] = -self.mle[self.j_q];
                for (a, &col) in self.free_cols.iter().enumerate() {
                    delta[col] = par[a];
                }
            }
            ProfileMode::OptimumRay => {
                let q_val = par[0];
                delta[self.j_l] = (-2.0 * self.z0 * q_val) - self.mle[self.j_l];
                delta[self.j_q] = q_val - self.mle[self.j_q];
                for (a, &col) in self.free_cols.iter().enumerate() {
                    delta[col] = par[a + 1] - self.mle[col];
                }
            }
        }
        delta
    }
}

impl SmoothObjective for ProfileSubproblem<'_> {
    fn dim(&self) -> usize {
        match self.mode {
            ProfileMode::FixedCoord | ProfileMode::FlatAll => self.free_cols.len(),
            ProfileMode::OptimumRay => 1 + self.free_cols.len(),
        }
    }

    fn eval_fg(&mut self, par: &[f64], g: &mut [f64]) -> Result<f64, EvalError> {
        let p = self.obs.len();
        let delta = self.build_delta(par);
        let mut g_full = vec![0.0; p];
        let val = self.eval_delta(&delta, Some(&mut g_full))?;
        match self.mode {
            ProfileMode::FixedCoord | ProfileMode::FlatAll => {
                for (a, &col) in self.free_cols.iter().enumerate() {
                    g[a] = g_full[col];
                }
            }
            ProfileMode::OptimumRay => {
                g[0] = -2.0 * self.z0 * g_full[self.j_l] + g_full[self.j_q];
                for (a, &col) in self.free_cols.iter().enumerate() {
                    g[a + 1] = g_full[col];
                }
            }
        }
        Ok(val)
    }

    fn eval_f(&mut self, par: &[f64]) -> Result<f64, EvalError> {
        let delta = self.build_delta(par);
        self.eval_delta(&delta, None)
    }
}

fn prepare_mle_state(
    design: &[f64],
    n_pts: usize,
    n_active: usize,
    log_offset: &[f64],
    events: &[usize],
    mle: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if n_pts == 0 || n_active == 0 || events.is_empty() {
        return Err("Profile likelihood requires non-empty points, active features, and events".to_string());
    }
    if design.len() != n_pts * n_active || log_offset.len() != n_pts || mle.len() != n_active {
        return Err("Profile likelihood dimension mismatch".to_string());
    }
    let mut eta = log_offset.to_vec();
    for j in 0..n_active {
        let mj = mle[j];
        if mj == 0.0 {
            continue;
        }
        let col = &design[j * n_pts..(j + 1) * n_pts];
        for i in 0..n_pts {
            eta[i] += col[i] * mj;
        }
    }
    let shift = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum_e = 0.0_f64;
    for &e in &eta {
        sum_e += (e - shift).exp();
    }
    let lse = shift + sum_e.ln();
    let logp: Vec<f64> = eta.iter().map(|&v| v - lse).collect();

    let m = events.len() as f64;
    let mut obs = vec![0.0_f64; n_active];
    for j in 0..n_active {
        let col = &design[j * n_pts..(j + 1) * n_pts];
        let mut s = 0.0_f64;
        for &ev in events {
            if ev >= n_pts {
                return Err("Event index out of bounds".to_string());
            }
            s += col[ev];
        }
        obs[j] = s / m;
    }
    Ok((logp, obs))
}

fn bfgs_opts() -> SolverOptions {
    SolverOptions {
        grad_tol: 1e-8,
        step_tol: 1e-13,
        max_iter: 300,
        max_evals: 1500,
        ..SolverOptions::default()
    }
}

/// Evaluate relative profile log-likelihood for coordinate `j_target` across `grid`.
#[allow(clippy::too_many_arguments)]
pub fn profile_coef_grid(
    design: &[f64],
    n_pts: usize,
    n_active: usize,
    log_offset: &[f64],
    events: &[usize],
    mle: &[f64],
    j_target: usize,
    grid: &[f64],
) -> Result<Vec<f64>, String> {
    if j_target >= n_active {
        return Err("j_target out of bounds".to_string());
    }
    let (logp, obs) = prepare_mle_state(design, n_pts, n_active, log_offset, events, mle)?;
    let n_obs = events.len() as f64;
    let free_cols: Vec<usize> = (0..n_active).filter(|&j| j != j_target).collect();
    let opts = bfgs_opts();
    let mut out = Vec::with_capacity(grid.len());

    let mut sub = ProfileSubproblem {
        design,
        n_pts,
        logp: &logp,
        obs: &obs,
        free_cols,
        fixed_col: Some(j_target),
        fixed_delta: 0.0,
        mode: ProfileMode::FixedCoord,
        j_l: 0,
        j_q: 0,
        mle,
        z0: 0.0,
        eta_buf: vec![0.0; n_pts],
        probs_buf: vec![0.0; n_pts],
    };

    for &val in grid {
        let d = val - mle[j_target];
        if d == 0.0 {
            out.push(0.0);
            continue;
        }
        sub.fixed_delta = d;
        if sub.free_cols.is_empty() {
            let delta = sub.build_delta(&[]);
            match sub.eval_delta(&delta, None) {
                Ok(v) if v.is_finite() => out.push(-v * n_obs),
                _ => out.push(f64::NAN),
            }
            continue;
        }
        let x0 = vec![0.0; sub.free_cols.len()];
        let rep = minimize(&mut sub, &x0, Method::BfgsHz, &opts);
        if (rep.status.is_converged() || rep.grad_inf_norm <= 1e-6) && rep.f.is_finite() {
            out.push(-rep.f * n_obs);
        } else {
            out.push(f64::NAN);
        }
    }
    Ok(out)
}

/// Compute `(rel_flat, g_flat, rel_q0, l_q0)` for ecological optimum/breadth profiling.
#[allow(clippy::too_many_arguments)]
pub fn profile_q0_states(
    design: &[f64],
    n_pts: usize,
    n_active: usize,
    log_offset: &[f64],
    events: &[usize],
    mle: &[f64],
    j_l: usize,
    j_q: usize,
) -> Result<(f64, Vec<f64>, f64, f64), String> {
    if j_l >= n_active || j_q >= n_active || j_l == j_q {
        return Err("Invalid j_l / j_q indices".to_string());
    }
    let (logp, obs) = prepare_mle_state(design, n_pts, n_active, log_offset, events, mle)?;
    let n_obs = events.len() as f64;
    let opts = bfgs_opts();

    let nuis: Vec<usize> = (0..n_active).filter(|&j| j != j_l && j != j_q).collect();
    let mut sub_flat = ProfileSubproblem {
        design,
        n_pts,
        logp: &logp,
        obs: &obs,
        free_cols: nuis.clone(),
        fixed_col: None,
        fixed_delta: 0.0,
        mode: ProfileMode::FlatAll,
        j_l,
        j_q,
        mle,
        z0: 0.0,
        eta_buf: vec![0.0; n_pts],
        probs_buf: vec![0.0; n_pts],
    };
    let delta_flat = if nuis.is_empty() {
        sub_flat.build_delta(&[])
    } else {
        let rep = minimize(&mut sub_flat, &vec![0.0; nuis.len()], Method::BfgsHz, &opts);
        sub_flat.build_delta(&rep.x)
    };
    let mut g_flat = vec![0.0; n_active];
    let v_flat = sub_flat
        .eval_delta(&delta_flat, Some(&mut g_flat))
        .map_err(|_| "Failed to evaluate flat profile state".to_string())?;
    let rel_flat = -v_flat * n_obs;

    let keep_q0: Vec<usize> = (0..n_active).filter(|&j| j != j_q).collect();
    let mut sub_q0 = ProfileSubproblem {
        design,
        n_pts,
        logp: &logp,
        obs: &obs,
        free_cols: keep_q0.clone(),
        fixed_col: Some(j_q),
        fixed_delta: -mle[j_q],
        mode: ProfileMode::FixedCoord,
        j_l,
        j_q,
        mle,
        z0: 0.0,
        eta_buf: vec![0.0; n_pts],
        probs_buf: vec![0.0; n_pts],
    };
    let rep_q0 = minimize(&mut sub_q0, &vec![0.0; keep_q0.len()], Method::BfgsHz, &opts);
    let delta_q0 = sub_q0.build_delta(&rep_q0.x);
    let rel_q0 = -rep_q0.f * n_obs;
    let l_q0 = mle[j_l] + delta_q0[j_l];
    Ok((rel_flat, g_flat, rel_q0, l_q0))
}

/// Evaluate ecological optimum profile log-likelihood across standardized `z0_grid`.
#[allow(clippy::too_many_arguments)]
pub fn profile_optimum_grid(
    design: &[f64],
    n_pts: usize,
    n_active: usize,
    log_offset: &[f64],
    events: &[usize],
    mle: &[f64],
    j_l: usize,
    j_q: usize,
    z0_grid: &[f64],
    rel_flat: f64,
    g_flat: &[f64],
) -> Result<Vec<f64>, String> {
    if j_l >= n_active || j_q >= n_active || j_l == j_q || g_flat.len() != n_active {
        return Err("Invalid optimum profile arguments".to_string());
    }
    let (logp, obs) = prepare_mle_state(design, n_pts, n_active, log_offset, events, mle)?;
    let n_obs = events.len() as f64;
    let nuis: Vec<usize> = (0..n_active).filter(|&j| j != j_l && j != j_q).collect();
    let opts = bfgs_opts();
    let mut par0 = Vec::with_capacity(1 + nuis.len());
    par0.push(mle[j_q]);
    for &j in &nuis {
        par0.push(mle[j]);
    }

    let mut sub = ProfileSubproblem {
        design,
        n_pts,
        logp: &logp,
        obs: &obs,
        free_cols: nuis,
        fixed_col: None,
        fixed_delta: 0.0,
        mode: ProfileMode::OptimumRay,
        j_l,
        j_q,
        mle,
        z0: 0.0,
        eta_buf: vec![0.0; n_pts],
        probs_buf: vec![0.0; n_pts],
    };

    let mut out = Vec::with_capacity(z0_grid.len());
    for &z0 in z0_grid {
        let d_q_at_zero = -2.0 * z0 * g_flat[j_l] + g_flat[j_q];
        if d_q_at_zero.is_finite() && d_q_at_zero <= 0.0 {
            out.push(rel_flat);
            continue;
        }
        sub.z0 = z0;
        let rep = minimize(&mut sub, &par0, Method::BfgsHz, &opts);
        if !(rep.status.is_converged() || rep.grad_inf_norm <= 1e-6) || !rep.f.is_finite() {
            out.push(f64::NAN);
        } else if rep.x[0] >= 0.0 {
            out.push(rel_flat);
        } else {
            out.push(-rep.f * n_obs);
        }
    }
    Ok(out)
}
