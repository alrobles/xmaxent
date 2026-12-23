use maxentrust::FeaturedSpace;
use savvy::{
    IntegerSexp, ListSexp, LogicalSexp, OwnedIntegerSexp, OwnedListSexp, OwnedLogicalSexp,
    OwnedRealSexp, OwnedStringSexp, RealSexp, Sexp, StringSexp, savvy,
};
use xmaxentrust_core::{
    EnvScaleMode, ExtendedFeatureMeta, ExtendedFeatureSpec, OptimizerKind, OptimizerOptions,
    PenaltyKind, benchmark_all_solvers, bilevel_beta_sensitivity, compute_beta_max,
    compute_experiment_key, compute_mess_and_clamp, compute_predictive_importance,
    fit_regularization_path, generate_extended_features, generate_lkj_correlation,
    optimize_featured_space, predict_env_link, relaxed_refit,
};

use crate::helpers::{
    benchmark_to_sexp, importance_to_sexp, list_to_env_vecs, list_to_env_vecs_allow_na,
    logical_to_bools, opt_res_to_list, path_to_sexp, refit_to_sexp, summarize_env_vecs, to_i32,
    to_savvy_err,
};

#[savvy]
pub struct XMaxentSpace {
    pub(crate) space: FeaturedSpace,
    pub(crate) meta: Vec<ExtendedFeatureMeta>,
    pub(crate) env_names: Vec<String>,
    scale_env: String,
    experiment_key: String,
    null_loglik: f64,
    var_mins: Vec<f64>,
    var_maxs: Vec<f64>,
    var_means: Vec<f64>,
    var_medians: Vec<f64>,
    var_modes: Vec<f64>,
    pub(crate) is_categorical: Vec<bool>,
    monotone_dirs: Vec<i8>,
    sorted_env: Vec<Vec<f64>>,
    pub(crate) train_env: Vec<Vec<f64>>,
}

#[allow(clippy::too_many_arguments)]
#[savvy]
impl XMaxentSpace {
    pub fn from_env(
        vars: ListSexp,
        sample_indices: IntegerSexp,
        types: StringSexp,
        n_hinges: i32,
        n_thresholds: i32,
        n_splines: i32,
        spline_degree: i32,
        bias_weights: RealSexp,
        prior_offsets: RealSexp,
        scale_env: &str,
        smooth_width: f64,
        categorical: LogicalSexp,
        monotone: IntegerSexp,
        ispline_sign: i32,
    ) -> savvy::Result<Self> {
        let (env_vecs, env_names) = list_to_env_vecs(vars)?;
        let n_vars = env_vecs.len();
        let n_pts = env_vecs[0].len();
        if sample_indices.is_empty() {
            return Err(to_savvy_err("sample_indices must not be empty"));
        }
        let mut occ = Vec::with_capacity(sample_indices.len());
        for &v in sample_indices.as_slice() {
            let idx = usize::try_from(v)
                .map_err(|_| to_savvy_err("sample_indices must be non-negative and non-NA"))?;
            if idx >= n_pts {
                return Err(to_savvy_err(format!(
                    "sample_indices element {idx} out of bounds [0, {n_pts})"
                )));
            }
            occ.push(idx);
        }
        let is_categorical: Vec<bool> = if categorical.is_empty() {
            vec![false; n_vars]
        } else {
            if categorical.len() != n_vars {
                return Err(to_savvy_err("categorical mask length must match env variables"));
            }
            let mut out = Vec::with_capacity(n_vars);
            for &v in categorical.as_slice_raw() {
                if v == i32::MIN {
                    return Err(to_savvy_err("categorical mask must not contain NA"));
                }
                out.push(v != 0);
            }
            out
        };
        let monotone_dirs: Vec<i8> = if monotone.is_empty() {
            vec![0; n_vars]
        } else {
            if monotone.len() != n_vars {
                return Err(to_savvy_err("monotone vector length must match env variables"));
            }
            let mut out = Vec::with_capacity(n_vars);
            for &v in monotone.as_slice() {
                if v == i32::MIN {
                    return Err(to_savvy_err("monotone vector must not contain NA"));
                }
                out.push(v.clamp(-1, 1) as i8);
            }
            out
        };
        let scale_mode = EnvScaleMode::from_str_name(scale_env).map_err(to_savvy_err)?;
        let spec = ExtendedFeatureSpec {
            types: types.iter().map(|s| s.to_string()).collect(),
            n_hinges: n_hinges.max(0) as usize,
            n_thresholds: n_thresholds.max(0) as usize,
            n_splines: n_splines.max(2) as usize,
            spline_degree: spline_degree.max(1) as usize,
            scale_mode,
            smooth_width,
            categorical: is_categorical.clone(),
            monotone: monotone_dirs.clone(),
            ispline_sign: ispline_sign.clamp(-1, 1) as i8,
            n_samples: occ.len(),
        };
        let stats = summarize_env_vecs(&env_vecs);
        let (feats, meta) =
            generate_extended_features(&env_vecs, &env_names, &spec).map_err(to_savvy_err)?;
        let bw = if bias_weights.is_empty() {
            None
        } else {
            Some(bias_weights.as_slice().to_vec())
        };
        let po = if prior_offsets.is_empty() {
            None
        } else {
            Some(prior_offsets.as_slice().to_vec())
        };
        let exp_key = compute_experiment_key(n_pts, &occ, bw.as_deref(), po.as_deref());
        let mut space = FeaturedSpace::new(n_pts, occ, feats, bw).map_err(to_savvy_err)?;
        if let Some(po_vec) = po {
            space.set_prior_log_offsets(Some(po_vec)).map_err(to_savvy_err)?;
        }
        let null_loglik = space.log_likelihood_multinomial();
        Ok(Self {
            space,
            meta,
            env_names,
            scale_env: scale_mode.as_str().to_string(),
            experiment_key: exp_key,
            null_loglik,
            var_mins: stats.var_mins,
            var_maxs: stats.var_maxs,
            var_means: stats.var_means,
            var_medians: stats.var_medians,
            var_modes: stats.var_modes,
            is_categorical,
            monotone_dirs,
            sorted_env: stats.sorted_env,
            train_env: env_vecs,
        })
    }

    pub fn info(&self) -> savvy::Result<Sexp> {
        let mut out = OwnedListSexp::new(25, true)?;
        let _ = out.set_name_and_value(0, "num_points", OwnedIntegerSexp::try_from_scalar(to_i32(self.space.num_points())?)?);
        let _ = out.set_name_and_value(1, "num_samples", OwnedIntegerSexp::try_from_scalar(to_i32(self.space.num_samples())?)?);
        let _ = out.set_name_and_value(2, "num_features", OwnedIntegerSexp::try_from_scalar(to_i32(self.space.num_features())?)?);
        let names: Vec<&str> = self.meta.iter().map(|m| m.name.as_str()).collect();
        let kinds: Vec<&str> = self.meta.iter().map(|m| m.kind.as_str()).collect();
        let sc: Vec<i32> = self.meta.iter().map(|m| m.sign_constraint as i32).collect();
        let rg: Vec<bool> = self.meta.iter().map(|m| m.requires_group).collect();
        let vi: Vec<i32> = self.meta.iter().map(|m| m.var_index.map(|v| v as i32).unwrap_or(-1)).collect();
        let _ = out.set_name_and_value(3, "feature_names", OwnedStringSexp::try_from_iter(names)?);
        let _ = out.set_name_and_value(4, "feature_kinds", OwnedStringSexp::try_from_iter(kinds)?);
        let _ = out.set_name_and_value(5, "sign_constraints", OwnedIntegerSexp::try_from_slice(&sc)?);
        let _ = out.set_name_and_value(6, "requires_group", OwnedLogicalSexp::try_from_slice(&rg)?);
        let _ = out.set_name_and_value(7, "var_indices", OwnedIntegerSexp::try_from_slice(&vi)?);
        let enames: Vec<&str> = self.env_names.iter().map(String::as_str).collect();
        let _ = out.set_name_and_value(8, "env_names", OwnedStringSexp::try_from_iter(enames)?);
        let _ = out.set_name_and_value(9, "scale_env", OwnedStringSexp::try_from_scalar(self.scale_env.as_str())?);
        let _ = out.set_name_and_value(10, "experiment_key", OwnedStringSexp::try_from_scalar(&self.experiment_key)?);
        let _ = out.set_name_and_value(11, "null_loglik", OwnedRealSexp::try_from_scalar(self.null_loglik)?);
        let _ = out.set_name_and_value(12, "var_mins", OwnedRealSexp::try_from_slice(&self.var_mins)?);
        let _ = out.set_name_and_value(13, "var_maxs", OwnedRealSexp::try_from_slice(&self.var_maxs)?);
        let _ = out.set_name_and_value(14, "var_means", OwnedRealSexp::try_from_slice(&self.var_means)?);
        let _ = out.set_name_and_value(15, "var_medians", OwnedRealSexp::try_from_slice(&self.var_medians)?);
        let _ = out.set_name_and_value(16, "var_modes", OwnedRealSexp::try_from_slice(&self.var_modes)?);
        let _ = out.set_name_and_value(17, "is_categorical", OwnedLogicalSexp::try_from_slice(&self.is_categorical)?);
        let mono_i32: Vec<i32> = self.monotone_dirs.iter().map(|&v| v as i32).collect();
        let _ = out.set_name_and_value(18, "monotone", OwnedIntegerSexp::try_from_slice(&mono_i32)?);
        let mut c0 = Vec::with_capacity(self.meta.len());
        let mut cs = Vec::with_capacity(self.meta.len());
        let mut qscale = Vec::with_capacity(self.meta.len());
        for m in &self.meta {
            if let Some((a0, asc, qs)) = m.eval.quadratic_affine_params() {
                c0.push(a0);
                cs.push(asc);
                qscale.push(qs);
            } else {
                c0.push(f64::NAN);
                cs.push(f64::NAN);
                qscale.push(f64::NAN);
            }
        }
        let _ = out.set_name_and_value(19, "affine_c0", OwnedRealSexp::try_from_slice(&c0)?);
        let _ = out.set_name_and_value(20, "affine_cs", OwnedRealSexp::try_from_slice(&cs)?);
        let _ = out.set_name_and_value(21, "affine_qscale", OwnedRealSexp::try_from_slice(&qscale)?);
        let nf = self.meta.len();
        let mut prod_vi1 = vec![-1_i32; nf];
        let mut prod_vi2 = vec![-1_i32; nf];
        let mut pscale = vec![f64::NAN; nf];
        for (j, m) in self.meta.iter().enumerate() {
            if let Some((v1, v2, ps)) = m.eval.product_affine_params() {
                prod_vi1[j] = v1 as i32;
                prod_vi2[j] = v2 as i32;
                pscale[j] = ps;
            }
        }
        let _ = out.set_name_and_value(22, "prod_vi1", OwnedIntegerSexp::try_from_slice(&prod_vi1)?);
        let _ = out.set_name_and_value(23, "prod_vi2", OwnedIntegerSexp::try_from_slice(&prod_vi2)?);
        let _ = out.set_name_and_value(24, "affine_pscale", OwnedRealSexp::try_from_slice(&pscale)?);
        Ok(out.into())
    }

    pub fn predict_link(&self, newdata: ListSexp, lambdas: RealSexp) -> savvy::Result<Sexp> {
        let env_cols = list_to_env_vecs_allow_na(newdata)?;
        let lam_slice = if lambdas.is_empty() {
            self.space.lambdas_slice()
        } else {
            lambdas.as_slice()
        };
        let evals: Vec<_> = self.meta.iter().map(|m| m.eval.clone()).collect();
        let lp = predict_env_link(&evals, self.env_names.len(), &env_cols, lam_slice)
            .map_err(to_savvy_err)?;
        Ok(OwnedRealSexp::try_from_slice(&lp)?.into())
    }

    pub fn calibration_stats(&mut self, lambdas: RealSexp) -> savvy::Result<Sexp> {
        let (ln_z, ent) = if lambdas.is_empty() {
            (self.space.log_normalizer(), self.space.get_entropy())
        } else {
            let saved = self.space.lambdas_slice().to_vec();
            let res = (|| -> Result<(f64, f64), String> {
                self.space.set_lambdas(lambdas.as_slice())?;
                self.space.set_linear_predictor()?;
                self.space.set_density()?;
                Ok((self.space.log_normalizer(), self.space.get_entropy()))
            })();
            let _ = self.space.set_lambdas(&saved);
            let _ = self.space.set_linear_predictor();
            let _ = self.space.set_density();
            res.map_err(to_savvy_err)?
        };
        let mut out = OwnedListSexp::new(2, true)?;
        let _ = out.set_name_and_value(0, "log_normalizer", OwnedRealSexp::try_from_scalar(ln_z)?);
        let _ = out.set_name_and_value(1, "entropy", OwnedRealSexp::try_from_scalar(ent)?);
        Ok(out.into())
    }

    pub fn mess(&self, newdata: ListSexp) -> savvy::Result<Sexp> {
        let env_cols = list_to_env_vecs_allow_na(newdata)?;
        if env_cols.len() != self.env_names.len() {
            return Err(to_savvy_err("newdata variable count must match space"));
        }
        let cont_idx: Vec<usize> = (0..self.env_names.len())
            .filter(|&k| !self.is_categorical[k])
            .collect();
        if cont_idx.is_empty() {
            return Err(to_savvy_err("MESS requires at least one continuous variable"));
        }
        let refs_sub: Vec<Vec<f64>> = cont_idx.iter().map(|&k| self.sorted_env[k].clone()).collect();
        let cols_sub: Vec<Vec<f64>> = cont_idx.iter().map(|&k| env_cols[k].clone()).collect();
        let mut res = compute_mess_and_clamp(&refs_sub, &cols_sub).map_err(to_savvy_err)?;
        for mv in &mut res.mod_var {
            if *mv != i32::MIN && *mv >= 1 {
                *mv = (cont_idx[(*mv as usize) - 1] + 1) as i32;
            }
        }
        let mut out = OwnedListSexp::new(3, true)?;
        let _ = out.set_name_and_value(0, "mess", OwnedRealSexp::try_from_slice(&res.mess)?);
        let _ = out.set_name_and_value(1, "mod_var", OwnedIntegerSexp::try_from_slice(&res.mod_var)?);
        let _ = out.set_name_and_value(2, "clamp", OwnedRealSexp::try_from_slice(&res.clamp_mag)?);
        Ok(out.into())
    }

    pub fn get_lambdas(&self) -> savvy::Result<Sexp> {
        Ok(OwnedRealSexp::try_from_slice(self.space.lambdas_slice())?.into())
    }

    pub fn set_lambdas(&mut self, lambdas: RealSexp) -> savvy::Result<()> {
        self.space.set_lambdas(lambdas.as_slice()).map_err(to_savvy_err)?;
        self.space.set_linear_predictor().map_err(to_savvy_err)?;
        self.space.set_density().map_err(to_savvy_err)?;
        Ok(())
    }

    pub fn loglik(&self) -> savvy::Result<Sexp> {
        Ok(OwnedRealSexp::try_from_scalar(self.space.log_likelihood_multinomial())?.into())
    }

    pub fn weights(&self) -> savvy::Result<Sexp> {
        Ok(OwnedRealSexp::try_from_slice(self.space.get_weights())?.into())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn optimize(
        &mut self,
        optimizer: &str,
        penalty_kind: &str,
        max_iter: i32,
        convergence: f64,
        beta_multiplier: f64,
        min_deviation: f64,
        lbfgs_memory: i32,
        gradient_tolerance: f64,
        newton_working_set: bool,
        hessian_refresh: i32,
        cg_switch_threshold: i32,
        smoothing_eps: f64,
        homotopy: bool,
        polish_cd: bool,
        precondition: bool,
        vine_rank: i32,
        lkj_eta: f64,
        fixed_at_zero: LogicalSexp,
        groups: IntegerSexp,
        alpha: f64,
        nonconvex_gamma: f64,
        lla_steps: i32,
        nonconvex_tau: f64,
        anderson_memory: i32,
        java_schedule: bool,
    ) -> savvy::Result<Sexp> {
        let kind = OptimizerKind::from_str_name(optimizer).map_err(to_savvy_err)?;
        let pkind = PenaltyKind::from_str_name(penalty_kind).map_err(to_savvy_err)?;
        if kind == OptimizerKind::Sequential && self.scale_env != "maxent" {
            return Err(to_savvy_err("`sequential` requires scale_env = 'maxent' ([0, 1] features)"));
        }
        let sc: Vec<i8> = self.meta.iter().map(|m| m.sign_constraint).collect();
        let fixed = logical_to_bools(fixed_at_zero, "fixed_at_zero")?;
        let grp: Vec<i32> = if groups.is_empty() { Vec::new() } else { groups.as_slice().to_vec() };
        let fkinds = self.java_feature_kinds(java_schedule);
        let opts = OptimizerOptions {
            max_iter: max_iter.max(1) as usize,
            convergence,
            beta_multiplier,
            min_deviation,
            lbfgs_memory: lbfgs_memory.max(1) as usize,
            gradient_tolerance,
            newton_working_set,
            hessian_refresh: hessian_refresh.max(1) as usize,
            cg_switch_threshold: cg_switch_threshold.max(16) as usize,
            smoothing_eps,
            homotopy,
            polish_cd,
            precondition,
            vine_rank: vine_rank.max(1) as usize,
            lkj_eta,
            fixed_at_zero: fixed,
            sign_constraints: sc,
            groups: grp,
            alpha,
            penalty_kind: pkind,
            nonconvex_gamma,
            lla_steps: lla_steps.max(1) as usize,
            nonconvex_tau,
            anderson_memory: anderson_memory.max(0) as usize,
            java_schedule,
            feature_kinds: fkinds,
        };
        let res = optimize_featured_space(&mut self.space, kind, &opts).map_err(to_savvy_err)?;
        opt_res_to_list(&res)
    }

    pub fn beta_max(
        &mut self,
        min_deviation: f64,
        alpha: f64,
        fixed_at_zero: LogicalSexp,
        groups: IntegerSexp,
        java_schedule: bool,
    ) -> savvy::Result<Sexp> {
        let sc: Vec<i8> = self.meta.iter().map(|m| m.sign_constraint).collect();
        let fixed = logical_to_bools(fixed_at_zero, "fixed_at_zero")?;
        let grp: Vec<i32> = if groups.is_empty() { Vec::new() } else { groups.as_slice().to_vec() };
        let fkinds = self.java_feature_kinds(java_schedule);
        let bmax = compute_beta_max(
            &mut self.space,
            &fixed,
            &sc,
            &grp,
            min_deviation,
            alpha,
            java_schedule,
            &fkinds,
        )
        .map_err(to_savvy_err)?;
        Ok(OwnedRealSexp::try_from_scalar(bmax)?.into())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fit_path(
        &mut self,
        betas: RealSexp,
        optimizer: &str,
        penalty_kind: &str,
        relaxed: bool,
        strong_rule: bool,
        max_iter: i32,
        convergence: f64,
        min_deviation: f64,
        lbfgs_memory: i32,
        gradient_tolerance: f64,
        newton_working_set: bool,
        hessian_refresh: i32,
        cg_switch_threshold: i32,
        smoothing_eps: f64,
        homotopy: bool,
        polish_cd: bool,
        precondition: bool,
        vine_rank: i32,
        lkj_eta: f64,
        fixed_at_zero: LogicalSexp,
        groups: IntegerSexp,
        alpha: f64,
        nonconvex_gamma: f64,
        lla_steps: i32,
        nonconvex_tau: f64,
        anderson_memory: i32,
        java_schedule: bool,
    ) -> savvy::Result<Sexp> {
        let kind = OptimizerKind::from_str_name(optimizer).map_err(to_savvy_err)?;
        let pkind = PenaltyKind::from_str_name(penalty_kind).map_err(to_savvy_err)?;
        if kind == OptimizerKind::Sequential && self.scale_env != "maxent" {
            return Err(to_savvy_err("`sequential` requires scale_env = 'maxent' ([0, 1] features)"));
        }
        let sc: Vec<i8> = self.meta.iter().map(|m| m.sign_constraint).collect();
        let fixed = logical_to_bools(fixed_at_zero, "fixed_at_zero")?;
        let grp: Vec<i32> = if groups.is_empty() { Vec::new() } else { groups.as_slice().to_vec() };
        let fkinds = self.java_feature_kinds(java_schedule);
        let opts = OptimizerOptions {
            max_iter: max_iter.max(1) as usize,
            convergence,
            beta_multiplier: 1.0,
            min_deviation,
            lbfgs_memory: lbfgs_memory.max(1) as usize,
            gradient_tolerance,
            newton_working_set,
            hessian_refresh: hessian_refresh.max(1) as usize,
            cg_switch_threshold: cg_switch_threshold.max(16) as usize,
            smoothing_eps,
            homotopy,
            polish_cd,
            precondition,
            vine_rank: vine_rank.max(1) as usize,
            lkj_eta,
            fixed_at_zero: fixed,
            sign_constraints: sc,
            groups: grp,
            alpha,
            penalty_kind: pkind,
            nonconvex_gamma,
            lla_steps: lla_steps.max(1) as usize,
            nonconvex_tau,
            anderson_memory: anderson_memory.max(0) as usize,
            java_schedule,
            feature_kinds: fkinds,
        };
        let res = fit_regularization_path(
            &mut self.space,
            betas.as_slice(),
            kind,
            &opts,
            relaxed,
            strong_rule,
        )
        .map_err(to_savvy_err)?;
        path_to_sexp(&res)
    }

    pub fn relaxed_refit(&mut self, lambdas_init: RealSexp, max_iter: i32) -> savvy::Result<Sexp> {
        let saved_lam = self.space.lambdas_slice().to_vec();
        let sc: Vec<i8> = self.meta.iter().map(|m| m.sign_constraint).collect();
        let rr_res = relaxed_refit(&mut self.space, lambdas_init.as_slice(), &sc, max_iter.max(1) as usize);
        let _ = self.space.set_lambdas(&saved_lam);
        let _ = self.space.set_linear_predictor();
        let _ = self.space.set_density();
        refit_to_sexp(&rr_res.map_err(to_savvy_err)?)
    }

    pub fn profile_data(&self, active: IntegerSexp) -> savvy::Result<Sexp> {
        let n_pts = self.space.num_points();
        let nf = self.space.num_features();
        let mut act_idx = Vec::with_capacity(active.len());
        for &v in active.as_slice() {
            let j = usize::try_from(v)
                .map_err(|_| to_savvy_err("active indices must be non-negative"))?;
            if j >= nf {
                return Err(to_savvy_err("active index out of bounds"));
            }
            act_idx.push(j);
        }
        let k = act_idx.len();
        let mut design = Vec::with_capacity(n_pts * k);
        for &j in &act_idx {
            if !self.space.feature_matrix().is_empty() {
                design.extend_from_slice(self.space.feature_col(j));
            } else {
                let guard = self.space.features()[j]
                    .read()
                    .map_err(|_| to_savvy_err("Feature lock poisoned"))?;
                for i in 0..n_pts {
                    design.push(guard.try_eval(i).map_err(to_savvy_err)?);
                }
            }
        }
        let events: Vec<i32> = self.space.sample_indices().iter().map(|&i| i as i32).collect();
        let mut log_offset = vec![0.0_f64; n_pts];
        if let Some(po) = self.space.prior_log_offsets() {
            for (dst, &v) in log_offset.iter_mut().zip(po.iter()) {
                *dst += v;
            }
        }
        if let Some(bw) = self.space.bias_weights() {
            for (dst, &w) in log_offset.iter_mut().zip(bw.iter()) {
                *dst += if w > 0.0 { w.ln() } else { f64::NEG_INFINITY };
            }
        }
        let mut out = OwnedListSexp::new(5, true)?;
        let _ = out.set_name_and_value(0, "design", OwnedRealSexp::try_from_slice(&design)?);
        let _ = out.set_name_and_value(1, "n_pts", OwnedIntegerSexp::try_from_scalar(to_i32(n_pts)?)?);
        let _ = out.set_name_and_value(2, "n_active", OwnedIntegerSexp::try_from_scalar(to_i32(k)?)?);
        let _ = out.set_name_and_value(3, "events", OwnedIntegerSexp::try_from_slice(&events)?);
        let _ = out.set_name_and_value(4, "log_offset", OwnedRealSexp::try_from_slice(&log_offset)?);
        Ok(out.into())
    }

    pub fn predictive_importance(
        &self,
        env_data: ListSexp,
        sample_indices: IntegerSexp,
        lambdas: RealSexp,
        bias_weights: RealSexp,
        n_perm: i32,
        seed: i32,
    ) -> savvy::Result<Sexp> {
        let (env_cols, _) = list_to_env_vecs(env_data)?;
        let n_pts = env_cols.first().map_or(0, Vec::len);
        let mut occ = Vec::with_capacity(sample_indices.len());
        for &v in sample_indices.as_slice() {
            let idx = usize::try_from(v)
                .map_err(|_| to_savvy_err("sample_indices must be non-negative"))?;
            if idx >= n_pts {
                return Err(to_savvy_err("sample_indices element out of bounds"));
            }
            occ.push(idx);
        }
        let lam_slice = if lambdas.is_empty() {
            self.space.lambdas_slice()
        } else {
            lambdas.as_slice()
        };
        let bw_opt = if bias_weights.is_empty() {
            None
        } else {
            Some(bias_weights.as_slice())
        };
        let evals: Vec<_> = self.meta.iter().map(|m| m.eval.clone()).collect();
        let seed_u64 = u64::try_from(seed)
            .map_err(|_| to_savvy_err("seed must be a non-negative integer"))?;
        let rows = compute_predictive_importance(
            &evals,
            &self.env_names,
            &env_cols,
            &occ,
            lam_slice,
            bw_opt,
            n_perm.max(1) as usize,
            seed_u64,
        )
        .map_err(to_savvy_err)?;
        importance_to_sexp(&rows)
    }

    pub fn bilevel_sensitivity(
        &mut self,
        lambdas: RealSexp,
        beta_multiplier: f64,
        min_deviation: f64,
        smoothing_eps: f64,
        fixed_at_zero: LogicalSexp,
        precondition: bool,
        alpha: f64,
        java_schedule: bool,
    ) -> savvy::Result<Sexp> {
        let sc: Vec<i8> = self.meta.iter().map(|m| m.sign_constraint).collect();
        let fixed: Vec<bool> = if fixed_at_zero.is_empty() {
            Vec::new()
        } else {
            let mut out = Vec::with_capacity(fixed_at_zero.len());
            for &v in fixed_at_zero.as_slice_raw() {
                if v == i32::MIN {
                    return Err(to_savvy_err("fixed_at_zero must not contain NA"));
                }
                out.push(v != 0);
            }
            out
        };
        let fkinds = self.java_feature_kinds(java_schedule);
        let saved_lam = self.space.lambdas_slice().to_vec();
        let sens_res = bilevel_beta_sensitivity(
            &mut self.space,
            lambdas.as_slice(),
            beta_multiplier,
            min_deviation,
            smoothing_eps,
            &fixed,
            &sc,
            precondition,
            alpha,
            java_schedule,
            &fkinds,
        );
        let _ = self.space.set_lambdas(&saved_lam);
        let _ = self.space.set_linear_predictor();
        let _ = self.space.set_density();
        let sens = sens_res.map_err(to_savvy_err)?;
        let mut out = OwnedListSexp::new(3, true)?;
        let _ = out.set_name_and_value(0, "dlambda_dbeta_mult", OwnedRealSexp::try_from_slice(&sens.dlambda_dbeta_mult)?);
        let _ = out.set_name_and_value(1, "smooth_se", OwnedRealSexp::try_from_slice(&sens.smooth_se)?);
        let _ = out.set_name_and_value(2, "smoothing_eps", OwnedRealSexp::try_from_scalar(sens.smoothing_eps)?);
        Ok(out.into())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn benchmark_solvers(
        &mut self,
        optimizers: StringSexp,
        penalty_kind: &str,
        groups: IntegerSexp,
        max_iter: i32,
        convergence: f64,
        beta_multiplier: f64,
        min_deviation: f64,
        gradient_tolerance: f64,
        smoothing_eps: f64,
        homotopy: bool,
        polish_cd: bool,
        precondition: bool,
        vine_rank: i32,
        lkj_eta: f64,
        alpha: f64,
        nonconvex_gamma: f64,
        lla_steps: i32,
        nonconvex_tau: f64,
        anderson_memory: i32,
        java_schedule: bool,
    ) -> savvy::Result<Sexp> {
        let kinds: Vec<OptimizerKind> = optimizers
            .iter()
            .map(|s| OptimizerKind::from_str_name(s).map_err(to_savvy_err))
            .collect::<Result<Vec<_>, _>>()?;
        let pkind = PenaltyKind::from_str_name(penalty_kind).map_err(to_savvy_err)?;
        if self.scale_env != "maxent" && kinds.contains(&OptimizerKind::Sequential) {
            return Err(to_savvy_err("`sequential` requires scale_env = 'maxent' ([0, 1] features)"));
        }
        let sc: Vec<i8> = self.meta.iter().map(|m| m.sign_constraint).collect();
        let grp: Vec<i32> = if groups.is_empty() { Vec::new() } else { groups.as_slice().to_vec() };
        let fkinds = self.java_feature_kinds(java_schedule);
        let opts = OptimizerOptions {
            max_iter: max_iter.max(1) as usize,
            convergence,
            beta_multiplier,
            min_deviation,
            gradient_tolerance,
            smoothing_eps,
            homotopy,
            polish_cd,
            precondition,
            vine_rank: vine_rank.max(1) as usize,
            lkj_eta,
            sign_constraints: sc,
            groups: grp,
            alpha,
            penalty_kind: pkind,
            nonconvex_gamma,
            lla_steps: lla_steps.max(1) as usize,
            nonconvex_tau,
            anderson_memory: anderson_memory.max(0) as usize,
            java_schedule,
            feature_kinds: fkinds,
            ..OptimizerOptions::default()
        };
        let saved_lam = self.space.lambdas_slice().to_vec();
        let rows_res = benchmark_all_solvers(&mut self.space, &kinds, &opts);
        let _ = self.space.set_lambdas(&saved_lam);
        let _ = self.space.set_linear_predictor();
        let _ = self.space.set_density();
        let rows = rows_res.map_err(to_savvy_err)?;
        benchmark_to_sexp(&rows)
    }

    pub fn write_lambdas(&mut self, path: &str, lambdas: RealSexp) -> savvy::Result<()> {
        crate::classic_ffi::write_space_lambdas(
            &mut self.space,
            &self.scale_env,
            &self.meta,
            path,
            lambdas,
        )
    }

    pub fn read_lambdas(&mut self, path: &str) -> savvy::Result<Sexp> {
        crate::classic_ffi::read_space_lambdas(&mut self.space, &self.scale_env, &self.meta, path)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_aoa(
        &self,
        lambdas: RealSexp,
        weights_mode: &str,
        custom_weights: RealSexp,
        folds: IntegerSexp,
        coords_lon: RealSexp,
        coords_lat: RealSexp,
        lonlat: bool,
        buffer: f64,
        k_folds: i32,
        reference: &str,
        threshold_method: &str,
        threshold_prob: f64,
        nt2_prob: f64,
        max_ref: i32,
        seed: i32,
    ) -> savvy::Result<crate::aoa_ffi::XMaxentAoa> {
        crate::aoa_ffi::build_space_aoa(
            self,
            lambdas,
            weights_mode,
            custom_weights,
            folds,
            coords_lon,
            coords_lat,
            lonlat,
            buffer,
            k_folds,
            reference,
            threshold_method,
            threshold_prob,
            nt2_prob,
            max_ref,
            seed,
        )
    }

    pub fn score_self_aoa(&self, aoa: &crate::aoa_ffi::XMaxentAoa) -> savvy::Result<Sexp> {
        crate::aoa_ffi::score_space_aoa(self, aoa)
    }
}

impl XMaxentSpace {
    fn java_feature_kinds(&self, java_schedule: bool) -> Vec<String> {
        if !java_schedule {
            return Vec::new();
        }
        let needs_custom = self.scale_env != "maxent"
            || self.meta.iter().any(|m| {
                matches!(
                    m.kind.as_str(),
                    "smooth_hinge" | "ispline" | "bspline" | "nspline"
                )
            });
        if needs_custom {
            self.meta.iter().map(|m| m.kind.clone()).collect()
        } else {
            Vec::new()
        }
    }
}

#[savvy]
pub fn xmaxent_lkj_cor_ffi(dim: i32, eta: f64, onion: bool, seed: i32) -> savvy::Result<Sexp> {
    let d = usize::try_from(dim).map_err(|_| to_savvy_err("dim must be >= 1"))?;
    let seed_u64 = u64::try_from(seed).map_err(|_| to_savvy_err("seed must be >= 0"))?;
    let res = generate_lkj_correlation(d, eta, onion, seed_u64).map_err(to_savvy_err)?;
    let mut out = OwnedListSexp::new(3, true)?;
    let _ = out.set_name_and_value(0, "cor", OwnedRealSexp::try_from_slice(&res.cor)?);
    let _ = out.set_name_and_value(1, "cholesky", OwnedRealSexp::try_from_slice(&res.factor_w)?);
    let _ = out.set_name_and_value(2, "log_det", OwnedRealSexp::try_from_scalar(res.log_det)?);
    Ok(out.into())
}
