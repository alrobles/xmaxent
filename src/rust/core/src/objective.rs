//! Shared Maxent regularized objective abstraction, KKT pseudo-gradient,
//! sign constraints, group-lasso weights, and entropy dual certificate.

use std::collections::BTreeMap;

use maxentrust::{FeaturedSpace, Sequential, SequentialParams};

use crate::orthant_smooth::minimize_tmpn_orthant;
use crate::owlqn::minimize_owlqn;
use crate::proximal::{minimize_fista_bb, minimize_newton};
use crate::smooth_zero::{minimize_hadamard, minimize_irls_ridge, minimize_pseudo_huber};
use crate::vine_lkj::minimize_lkj_vine;

/// Supported optimization routes in `xmaxentrust`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizerKind {
    Sequential,
    Newton,
    FistaBb,
    Owlqn,
    TmpnOrthant,
    PseudoHuber,
    IrlsRidge,
    Hadamard,
    LkjVine,
}

impl OptimizerKind {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sequential" => Ok(Self::Sequential),
            "newton" | "proximal_newton" => Ok(Self::Newton),
            "fista" | "fista_bb" => Ok(Self::FistaBb),
            "owlqn" => Ok(Self::Owlqn),
            "tmpn_orthant" | "orthant" | "smooth_orthant" => Ok(Self::TmpnOrthant),
            "pseudo_huber" | "huber" => Ok(Self::PseudoHuber),
            "irls" | "irls_ridge" => Ok(Self::IrlsRidge),
            "hadamard" => Ok(Self::Hadamard),
            "lkj_vine" | "vine" => Ok(Self::LkjVine),
            other => Err(format!("Unknown optimizer '{other}'")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Sequential => "sequential",
            Self::Newton => "newton",
            Self::FistaBb => "fista_bb",
            Self::Owlqn => "owlqn",
            Self::TmpnOrthant => "tmpn_orthant",
            Self::PseudoHuber => "pseudo_huber",
            Self::IrlsRidge => "irls_ridge",
            Self::Hadamard => "hadamard",
            Self::LkjVine => "lkj_vine",
        }
    }
}

/// Penalty family for regularized Maxent estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PenaltyKind {
    #[default]
    Lasso,
    Group,
    Mcp,
    Scad,
    GroupMcp,
    GroupScad,
}

impl PenaltyKind {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lasso" => Ok(Self::Lasso),
            "group" => Ok(Self::Group),
            "mcp" => Ok(Self::Mcp),
            "scad" => Ok(Self::Scad),
            "group_mcp" | "groupmcp" => Ok(Self::GroupMcp),
            "group_scad" | "groupscad" => Ok(Self::GroupScad),
            other => Err(format!("Unknown penalty kind '{other}'")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Lasso => "lasso",
            Self::Group => "group",
            Self::Mcp => "mcp",
            Self::Scad => "scad",
            Self::GroupMcp => "group_mcp",
            Self::GroupScad => "group_scad",
        }
    }

    #[inline]
    pub fn is_nonconvex(&self) -> bool {
        matches!(self, Self::Mcp | Self::Scad | Self::GroupMcp | Self::GroupScad)
    }

    #[inline]
    pub fn is_grouped(&self) -> bool {
        matches!(self, Self::Group | Self::GroupMcp | Self::GroupScad)
    }
}

/// Shared options across all optimization backends.
#[derive(Debug, Clone)]
pub struct OptimizerOptions {
    pub max_iter: usize,
    pub convergence: f64,
    pub beta_multiplier: f64,
    pub min_deviation: f64,
    pub lbfgs_memory: usize,
    pub gradient_tolerance: f64,
    pub newton_working_set: bool,
    pub hessian_refresh: usize,
    pub cg_switch_threshold: usize,
    pub smoothing_eps: f64,
    pub homotopy: bool,
    pub polish_cd: bool,
    pub precondition: bool,
    pub vine_rank: usize,
    pub lkj_eta: f64,
    pub fixed_at_zero: Vec<bool>,
    pub sign_constraints: Vec<i8>,
    pub groups: Vec<i32>,
    pub alpha: f64,
    pub penalty_kind: PenaltyKind,
    pub nonconvex_gamma: f64,
    pub lla_steps: usize,
    pub nonconvex_tau: f64,
    pub anderson_memory: usize,
    pub java_schedule: bool,
    pub feature_kinds: Vec<String>,
}

impl Default for OptimizerOptions {
    fn default() -> Self {
        Self {
            max_iter: 500,
            convergence: 1e-5,
            beta_multiplier: 1.0,
            min_deviation: 0.001,
            lbfgs_memory: 15,
            gradient_tolerance: 1e-6,
            newton_working_set: true,
            hessian_refresh: 1,
            cg_switch_threshold: 512,
            smoothing_eps: 1e-4,
            homotopy: true,
            polish_cd: true,
            precondition: true,
            vine_rank: 32,
            lkj_eta: 1.05,
            fixed_at_zero: Vec::new(),
            sign_constraints: Vec::new(),
            groups: Vec::new(),
            alpha: 1.0,
            penalty_kind: PenaltyKind::Lasso,
            nonconvex_gamma: 0.0,
            lla_steps: 3,
            nonconvex_tau: 0.02,
            anderson_memory: 5,
            java_schedule: false,
            feature_kinds: Vec::new(),
        }
    }
}

/// Detailed optimization outcome and phase timings.
#[derive(Debug, Clone)]
pub struct OptimizerResult {
    pub optimizer: String,
    pub loss: f64,
    pub unpenalized_loss: f64,
    pub penalty: f64,
    pub entropy: f64,
    pub log_normalizer: f64,
    pub loglik: f64,
    pub nobs: usize,
    pub df: usize,
    pub iterations: usize,
    pub converged: bool,
    pub n_evals: usize,
    pub inner_iterations: usize,
    pub hessian_builds: usize,
    pub hessian_reuses: usize,
    pub line_search_trials: usize,
    pub max_working_set: usize,
    pub hessian_seconds: f64,
    pub subproblem_seconds: f64,
    pub line_search_seconds: f64,
    pub kkt_residual: f64,
    pub moment_residual: f64,
    pub smoothing_bias_bound: f64,
    pub lambdas: Vec<f64>,
}

/// Regularized MaxEnt objective view over a mutable [`FeaturedSpace`]
/// supporting lossless diagonal feature equilibration (`scale[j] * lambda[j]`),
/// scale-invariant Elastic-Net (`alpha`), LLA penalty multipliers, and `var0` caching.
pub struct MaxentObjective<'a> {
    pub space: &'a mut FeaturedSpace,
    pub active: Vec<bool>,
    pub active_indices: Vec<usize>,
    pub sign_constraints: Vec<i8>,
    pub groups: Vec<i32>,
    pub group_weights: BTreeMap<i32, f64>,
    pub base_group_weights: BTreeMap<i32, f64>,
    pub group_members: BTreeMap<i32, Vec<usize>>,
    pub scale: Vec<f64>,
    pub inv_scale: Vec<f64>,
    pub scaled_beta: Vec<f64>,
    pub base_scaled_beta: Vec<f64>,
    pub ridge_diag: Vec<f64>,
    pub alpha: f64,
    pub n_evals: usize,
}

impl<'a> MaxentObjective<'a> {
    pub fn new(
        space: &'a mut FeaturedSpace,
        fixed_at_zero: &[bool],
        sign_constraints: &[i8],
        groups: &[i32],
    ) -> Result<Self, String> {
        Self::new_full(space, fixed_at_zero, sign_constraints, groups, false, 1.0, None)
    }

    pub fn new_with_precondition(
        space: &'a mut FeaturedSpace,
        fixed_at_zero: &[bool],
        sign_constraints: &[i8],
        groups: &[i32],
        precondition: bool,
    ) -> Result<Self, String> {
        Self::new_full(space, fixed_at_zero, sign_constraints, groups, precondition, 1.0, None)
    }

    pub fn new_full(
        space: &'a mut FeaturedSpace,
        fixed_at_zero: &[bool],
        sign_constraints: &[i8],
        groups: &[i32],
        precondition: bool,
        alpha: f64,
        var0_cache: Option<&[f64]>,
    ) -> Result<Self, String> {
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err("alpha must be finite and in [0, 1]".to_string());
        }
        let nf = space.num_features();
        let mut active = vec![true; nf];
        let se = space.sample_expectations_slice();
        for j in 0..nf {
            if se[j] == -1.0 {
                active[j] = false;
            }
        }
        if !fixed_at_zero.is_empty() {
            if fixed_at_zero.len() != nf {
                return Err("fixed_at_zero length must equal num_features".to_string());
            }
            for j in 0..nf {
                if fixed_at_zero[j] {
                    active[j] = false;
                }
            }
        }
        let active_indices: Vec<usize> = (0..nf).filter(|&j| active[j]).collect();

        let sc = if sign_constraints.is_empty() {
            vec![0_i8; nf]
        } else if sign_constraints.len() == nf {
            sign_constraints.to_vec()
        } else {
            return Err("sign_constraints length must equal num_features".to_string());
        };

        let grp = if groups.is_empty() {
            vec![-1_i32; nf]
        } else if groups.len() == nf {
            groups.to_vec()
        } else {
            return Err("groups length must equal num_features".to_string());
        };

        let mut group_members: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        let sd_raw = space.sample_deviations_slice().to_vec();
        let mut ssq: BTreeMap<i32, f64> = BTreeMap::new();
        for j in 0..nf {
            if grp[j] >= 0 {
                if sc[j] != 0 {
                    return Err("Sign-constrained features must stay ungrouped (group = -1)".to_string());
                }
                *ssq.entry(grp[j]).or_insert(0.0) += sd_raw[j] * sd_raw[j];
                group_members.entry(grp[j]).or_default().push(j);
            }
        }

        let mut scale = vec![1.0_f64; nf];
        if precondition && nf > 0 {
            let var0 = if let Some(v0) = var0_cache {
                if v0.len() != nf {
                    return Err("var0_cache length must equal num_features".to_string());
                }
                v0.to_vec()
            } else {
                let saved_lam = space.lambdas_slice().to_vec();
                let zeros = vec![0.0; nf];
                let mut g0 = vec![0.0; nf];
                space.eval_loss_and_grad(&zeros, &[], &mut g0)?;
                let mut v0 = vec![0.0; nf];
                space.centered_variance_diag(&[], &mut v0)?;
                space.set_lambdas(&saved_lam)?;
                v0
            };
            for j in 0..nf {
                if active[j] && grp[j] < 0 {
                    let s = var0[j].max(0.0).sqrt();
                    scale[j] = if s > 1e-12 { s.max(1e-3) } else { 1.0 };
                }
            }
            for members in group_members.values() {
                let mean_var = members
                    .iter()
                    .map(|&j| var0[j].max(0.0))
                    .sum::<f64>()
                    / (members.len().max(1) as f64);
                let s_g = mean_var.sqrt();
                let sc_g = if s_g > 1e-12 { s_g.max(1e-3) } else { 1.0 };
                for &j in members {
                    scale[j] = sc_g;
                }
            }
        }

        let inv_scale: Vec<f64> = scale.iter().map(|&s| 1.0 / s).collect();
        let base_scaled_beta: Vec<f64> = sd_raw
            .iter()
            .zip(inv_scale.iter())
            .map(|(&b, &inv)| b * inv)
            .collect();
        let scaled_beta: Vec<f64> = base_scaled_beta.iter().map(|&b| alpha * b).collect();
        let ridge_diag: Vec<f64> = (0..nf)
            .map(|j| if active[j] { (1.0 - alpha) * base_scaled_beta[j] } else { 0.0 })
            .collect();

        let mut base_group_weights = BTreeMap::new();
        let mut group_weights = BTreeMap::new();
        for (&g, members) in &group_members {
            let s2 = ssq[&g];
            let sc_g = members.first().map_or(1.0, |&j| scale[j]);
            let base_w = s2.sqrt() / sc_g;
            base_group_weights.insert(g, base_w);
            group_weights.insert(g, alpha * base_w);
        }

        Ok(Self {
            space,
            active,
            active_indices,
            sign_constraints: sc,
            groups: grp,
            group_weights,
            base_group_weights,
            group_members,
            scale,
            inv_scale,
            scaled_beta,
            base_scaled_beta,
            ridge_diag,
            alpha,
            n_evals: 0,
        })
    }

    pub fn apply_base_multipliers(&mut self, mults: &[f64]) {
        for j in 0..self.base_scaled_beta.len() {
            let m = mults.get(j).copied().unwrap_or(1.0);
            self.base_scaled_beta[j] *= m;
            self.scaled_beta[j] = self.alpha * self.base_scaled_beta[j];
            self.ridge_diag[j] = if self.active[j] {
                (1.0 - self.alpha) * self.base_scaled_beta[j]
            } else {
                0.0
            };
        }
        let mut updated_groups = BTreeMap::new();
        for (&g, &base_w) in &self.base_group_weights {
            let m = self
                .group_members
                .get(&g)
                .and_then(|mem| mem.first())
                .and_then(|&j| mults.get(j).copied())
                .unwrap_or(1.0);
            let nw = base_w * m;
            updated_groups.insert(g, nw);
            self.group_weights.insert(g, self.alpha * nw);
        }
        self.base_group_weights = updated_groups;
    }

    pub fn apply_penalty_multipliers(
        &mut self,
        coord_mult: &[f64],
        group_mult: &BTreeMap<i32, f64>,
    ) {
        for j in 0..self.scaled_beta.len() {
            let m = coord_mult.get(j).copied().unwrap_or(1.0);
            self.scaled_beta[j] = self.alpha * self.base_scaled_beta[j] * m;
        }
        for (&g, &base_w) in &self.base_group_weights {
            let m = group_mult.get(&g).copied().unwrap_or(1.0);
            self.group_weights.insert(g, self.alpha * base_w * m);
        }
    }

    #[inline]
    pub fn ridge_penalty(&self, x_scaled: &[f64]) -> f64 {
        0.5 * self
            .active_indices
            .iter()
            .map(|&j| self.ridge_diag[j] * x_scaled[j] * x_scaled[j])
            .sum::<f64>()
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.space.num_features()
    }

    #[inline]
    pub fn has_groups(&self) -> bool {
        !self.group_weights.is_empty()
    }

    pub fn beta_slice(&self) -> &[f64] {
        &self.scaled_beta
    }

    pub fn initial_scaled_x(&self) -> Vec<f64> {
        let mut x: Vec<f64> = self
            .space
            .lambdas_slice()
            .iter()
            .zip(self.scale.iter())
            .map(|(&l, &s)| l * s)
            .collect();
        self.project_feasible(&mut x);
        x
    }

    pub fn to_raw_x(&self, x_scaled: &[f64]) -> Vec<f64> {
        x_scaled
            .iter()
            .zip(self.inv_scale.iter())
            .map(|(&x, &inv)| x * inv)
            .collect()
    }

    pub fn evaluate(&mut self, x_scaled: &[f64], grad_scaled_out: &mut [f64]) -> Result<(f64, f64), String> {
        let mut clamped = x_scaled.to_vec();
        self.project_feasible(&mut clamped);
        let lam_raw = self.to_raw_x(&clamped);
        let nll = if self.active_indices.len() < clamped.len() {
            let mut grad_sub = vec![0.0; self.active_indices.len()];
            let (s_nll, _) =
                self.space
                    .eval_loss_and_grad(&lam_raw, &self.active_indices, &mut grad_sub)?;
            grad_scaled_out.fill(0.0);
            for (k, &j) in self.active_indices.iter().enumerate() {
                grad_scaled_out[j] =
                    grad_sub[k] * self.inv_scale[j] + self.ridge_diag[j] * clamped[j];
            }
            s_nll
        } else {
            let (s_nll, _) = self.space.eval_loss_and_grad(&lam_raw, &[], grad_scaled_out)?;
            for j in 0..clamped.len() {
                grad_scaled_out[j] = if self.active[j] {
                    grad_scaled_out[j] * self.inv_scale[j] + self.ridge_diag[j] * clamped[j]
                } else {
                    0.0
                };
            }
            s_nll
        };
        self.n_evals += 1;
        let smooth = nll + self.ridge_penalty(&clamped);
        let pen = self.penalty(&clamped);
        Ok((smooth, pen))
    }

    pub fn evaluate_loss_only(&mut self, x_scaled: &[f64]) -> Result<(f64, f64), String> {
        let mut clamped = x_scaled.to_vec();
        self.project_feasible(&mut clamped);
        let lam_raw = self.to_raw_x(&clamped);
        let (nll, _) = self.space.eval_loss_only(&lam_raw)?;
        self.n_evals += 1;
        let smooth = nll + self.ridge_penalty(&clamped);
        let pen = self.penalty(&clamped);
        Ok((smooth, pen))
    }

    pub fn centered_gram_subset(&self, ws: &[usize], gram_out: &mut [f64]) -> Result<(), String> {
        self.space.centered_gram_subset(ws, gram_out)?;
        let m = ws.len();
        for (b, &jb) in ws.iter().enumerate() {
            let ib = self.inv_scale[jb];
            for (a, &ja) in ws.iter().enumerate() {
                gram_out[b * m + a] *= self.inv_scale[ja] * ib;
            }
            gram_out[b * m + b] += self.ridge_diag[jb];
        }
        Ok(())
    }

    pub fn centered_variance_diag(&self, ws: &[usize], diag_out: &mut [f64]) -> Result<(), String> {
        self.space.centered_variance_diag(ws, diag_out)?;
        if ws.is_empty() {
            for (a, d) in diag_out.iter_mut().enumerate() {
                let inv = self.inv_scale[a];
                *d = *d * inv * inv + self.ridge_diag[a];
            }
        } else {
            for (&j, d) in ws.iter().zip(diag_out.iter_mut()) {
                let inv = self.inv_scale[j];
                *d = *d * inv * inv + self.ridge_diag[j];
            }
        }
        Ok(())
    }

    pub fn centered_cov_column(
        &self,
        pivot_col: usize,
        targets: &[usize],
        cov_out: &mut [f64],
    ) -> Result<(), String> {
        self.space.centered_cov_column(pivot_col, targets, cov_out)?;
        let inv_p = self.inv_scale[pivot_col];
        for (&j, c) in targets.iter().zip(cov_out.iter_mut()) {
            *c *= inv_p * self.inv_scale[j];
        }
        Ok(())
    }

    pub fn hessian_vec_prod(
        &self,
        ws: &[usize],
        v_scaled: &[f64],
        out_scaled: &mut [f64],
    ) -> Result<(), String> {
        let mut v_raw = vec![0.0; ws.len()];
        for (a, &j) in ws.iter().enumerate() {
            v_raw[a] = v_scaled[a] * self.inv_scale[j];
        }
        self.space.hessian_vec_prod(ws, &v_raw, out_scaled)?;
        for (a, &j) in ws.iter().enumerate() {
            out_scaled[a] = out_scaled[a] * self.inv_scale[j] + self.ridge_diag[j] * v_scaled[a];
        }
        Ok(())
    }

    pub fn project_feasible(&self, lam: &mut [f64]) {
        for j in 0..lam.len() {
            let zero_out = !self.active[j]
                || (self.sign_constraints[j] > 0 && lam[j] < 0.0)
                || (self.sign_constraints[j] < 0 && lam[j] > 0.0);
            if zero_out {
                lam[j] = 0.0;
            }
        }
    }

    pub fn penalty(&self, lam: &[f64]) -> f64 {
        let sd = &self.scaled_beta;
        let mut pen = 0.0;
        let mut grp_sq: BTreeMap<i32, f64> = BTreeMap::new();
        for j in 0..lam.len() {
            if !self.active[j] {
                continue;
            }
            let g = self.groups[j];
            if g >= 0 {
                *grp_sq.entry(g).or_insert(0.0) += lam[j] * lam[j];
            } else {
                pen += sd[j] * lam[j].abs();
            }
        }
        for (g, s2) in grp_sq {
            pen += self.group_weights[&g] * s2.sqrt();
        }
        pen
    }

    /// Global KKT pseudo-gradient in scaled coordinates.
    pub fn pseudo_gradient(&self, lam: &[f64], smooth_g: &[f64], pg_out: &mut [f64]) {
        let sd = &self.scaled_beta;
        for j in 0..lam.len() {
            if !self.active[j] {
                pg_out[j] = 0.0;
                continue;
            }
            if self.groups[j] >= 0 {
                continue;
            }
            pg_out[j] = l1_coord_pseudo_grad(lam[j], smooth_g[j], sd[j], self.sign_constraints[j]);
        }
        for (&g, members) in &self.group_members {
            let w = self.group_weights[&g];
            let norm_g = members.iter().map(|&j| lam[j] * lam[j]).sum::<f64>().sqrt();
            if norm_g > 0.0 {
                for &j in members {
                    pg_out[j] = smooth_g[j] + w * (lam[j] / norm_g);
                }
            } else {
                let g_norm = members
                    .iter()
                    .map(|&j| smooth_g[j] * smooth_g[j])
                    .sum::<f64>()
                    .sqrt();
                if g_norm > w && g_norm > 0.0 {
                    let scale = (g_norm - w) / g_norm;
                    for &j in members {
                        pg_out[j] = smooth_g[j] * scale;
                    }
                } else {
                    for &j in members {
                        pg_out[j] = 0.0;
                    }
                }
            }
        }
    }

    pub fn moment_residual_raw(&self, smooth_g_raw: &[f64]) -> f64 {
        let mut r = 0.0_f64;
        for j in 0..smooth_g_raw.len() {
            if self.active[j] {
                r = r.max(smooth_g_raw[j].abs());
            }
        }
        r
    }

    pub fn kkt_sup_norm(&self, pg_scaled: &[f64]) -> f64 {
        (0..pg_scaled.len()).fold(0.0_f64, |a, j| a.max((pg_scaled[j] * self.scale[j]).abs()))
    }
}

#[inline]
pub fn l1_coord_pseudo_grad(x: f64, g: f64, beta: f64, sign_c: i8) -> f64 {
    if sign_c > 0 {
        if x > 0.0 || g + beta < 0.0 {
            g + beta
        } else {
            0.0
        }
    } else if sign_c < 0 {
        if x < 0.0 || g - beta > 0.0 {
            g - beta
        } else {
            0.0
        }
    } else if x > 0.0 || (x == 0.0 && g + beta < 0.0) {
        g + beta
    } else if x < 0.0 || (x == 0.0 && g - beta > 0.0) {
        g - beta
    } else {
        0.0
    }
}

/// Dispatch any [`OptimizerKind`] on a [`FeaturedSpace`], optionally reusing
/// a cached `var0` variance vector across a regularization path.
pub fn optimize_featured_space(
    space: &mut FeaturedSpace,
    kind: OptimizerKind,
    opts: &OptimizerOptions,
) -> Result<OptimizerResult, String> {
    optimize_featured_space_with_var0(space, kind, opts, None)
}

pub fn optimize_featured_space_with_var0(
    space: &mut FeaturedSpace,
    kind: OptimizerKind,
    opts: &OptimizerOptions,
    var0_cache: Option<&[f64]>,
) -> Result<OptimizerResult, String> {
    if kind == OptimizerKind::Sequential {
        if opts.fixed_at_zero.iter().any(|&v| v)
            || opts.sign_constraints.iter().any(|&s| s != 0)
            || opts.groups.iter().any(|&g| g >= 0)
            || (opts.alpha - 1.0).abs() > 1e-15
            || opts.penalty_kind.is_nonconvex()
            || opts.penalty_kind.is_grouped()
        {
            return Err("sequential optimizer does not support fixed_at_zero, sign_constraints, groups, alpha < 1, or non-convex penalties".to_string());
        }
        let is_warm = space.lambdas_slice().iter().any(|&v| v != 0.0);
        let params = SequentialParams {
            max_iter: opts.max_iter,
            convergence_threshold: opts.convergence,
            beta_multiplier: opts.beta_multiplier,
            min_deviation: opts.min_deviation,
            disable_convergence_test: opts.convergence <= 0.0,
            java_reg_schedule: opts.java_schedule,
            ..SequentialParams::default()
        };
        let mut seq = Sequential::new(space, params)?;
        if is_warm {
            seq.set_warm_start(true);
        }
        let tr = seq.fit()?;
        let mut g = vec![0.0; space.num_features()];
        let (smooth, pen) = space.eval_loss_and_grad(&tr.lambdas, &[], &mut g)?;
        let obj = MaxentObjective::new(space, &[], &[], &[])?;
        let mut pg = vec![0.0; g.len()];
        obj.pseudo_gradient(&tr.lambdas, &g, &mut pg);
        let df = tr.lambdas.iter().filter(|&&v| v != 0.0).count();
        return Ok(OptimizerResult {
            optimizer: "sequential".to_string(),
            loss: smooth + pen,
            unpenalized_loss: smooth,
            penalty: pen,
            entropy: tr.entropy,
            log_normalizer: obj.space.log_normalizer(),
            loglik: obj.space.log_likelihood_multinomial(),
            nobs: obj.space.num_samples(),
            df,
            iterations: tr.iterations,
            converged: tr.converged,
            n_evals: tr.iterations,
            inner_iterations: 0,
            hessian_builds: 0,
            hessian_reuses: 0,
            line_search_trials: 0,
            max_working_set: 0,
            hessian_seconds: 0.0,
            subproblem_seconds: 0.0,
            line_search_seconds: 0.0,
            kkt_residual: obj.kkt_sup_norm(&pg),
            moment_residual: obj.moment_residual_raw(&g),
            smoothing_bias_bound: 0.0,
            lambdas: tr.lambdas,
        });
    }

    if opts.penalty_kind.is_nonconvex() {
        return crate::nonconvex::minimize_nonconvex_lla(space, kind, opts, var0_cache);
    }

    space.set_sample_expectations_schedule(
        opts.beta_multiplier,
        opts.min_deviation,
        opts.java_schedule && opts.feature_kinds.is_empty(),
    )?;
    let mut obj = MaxentObjective::new_full(
        space,
        &opts.fixed_at_zero,
        &opts.sign_constraints,
        &opts.groups,
        opts.precondition,
        opts.alpha,
        var0_cache,
    )?;
    if opts.java_schedule && !opts.feature_kinds.is_empty() {
        let mults = crate::feature_gen::java_kind_multipliers(
            &opts.feature_kinds,
            obj.space.num_samples(),
        );
        obj.apply_base_multipliers(&mults);
    }

    dispatch_objective(&mut obj, kind, opts)
}

pub(crate) fn dispatch_objective(
    obj: &mut MaxentObjective<'_>,
    kind: OptimizerKind,
    opts: &OptimizerOptions,
) -> Result<OptimizerResult, String> {
    match kind {
        OptimizerKind::Sequential => unreachable!(),
        OptimizerKind::Newton => minimize_newton(obj, opts),
        OptimizerKind::FistaBb => minimize_fista_bb(obj, opts),
        OptimizerKind::Owlqn => minimize_owlqn(obj, opts),
        OptimizerKind::TmpnOrthant => minimize_tmpn_orthant(obj, opts),
        OptimizerKind::PseudoHuber => minimize_pseudo_huber(obj, opts),
        OptimizerKind::IrlsRidge => minimize_irls_ridge(obj, opts),
        OptimizerKind::Hadamard => minimize_hadamard(obj, opts),
        OptimizerKind::LkjVine => minimize_lkj_vine(obj, opts),
    }
}
