use savvy::{
    ListSexp, LogicalSexp, OwnedIntegerSexp, OwnedListSexp, OwnedLogicalSexp, OwnedRealSexp,
    OwnedStringSexp, Sexp, TypedSexp,
};
use xmaxent_core::{
    OptimizerResult, PredictiveImportanceRow, RefitResult, RegularizationPathResult,
    SolverBenchmarkRow,
};

pub(crate) fn to_savvy_err(msg: impl Into<String>) -> savvy::Error {
    savvy::Error::new(msg.into())
}

pub(crate) fn to_i32(v: usize) -> savvy::Result<i32> {
    i32::try_from(v).map_err(|_| to_savvy_err("integer overflow converting usize to i32"))
}

pub(crate) fn logical_to_bools(ls: LogicalSexp, name: &str) -> savvy::Result<Vec<bool>> {
    if ls.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(ls.len());
    for &v in ls.as_slice_raw() {
        if v == i32::MIN {
            return Err(to_savvy_err(format!("{name} must not contain NA")));
        }
        out.push(v != 0);
    }
    Ok(out)
}

pub(crate) fn list_to_env_vecs(vars: ListSexp) -> savvy::Result<(Vec<Vec<f64>>, Vec<String>)> {
    if vars.is_empty() {
        return Err(to_savvy_err("`env` must be non-empty"));
    }
    let mut vecs = Vec::with_capacity(vars.len());
    let mut names = Vec::with_capacity(vars.len());
    let mut expected_len: Option<usize> = None;
    for (i, (nm, val)) in vars.iter().enumerate() {
        let col_name = if nm.is_empty() {
            format!("var_{}", i + 1)
        } else {
            nm.to_string()
        };
        let rs: Vec<f64> = match val.into_typed() {
            TypedSexp::Real(r) => {
                let s = r.as_slice();
                if s.iter().any(|&v| !v.is_finite()) {
                    return Err(to_savvy_err(format!("Variable '{col_name}' contains NA/NaN/Inf")));
                }
                s.to_vec()
            }
            TypedSexp::Integer(iv) => {
                let s = iv.as_slice();
                let mut buf = Vec::with_capacity(s.len());
                for &v in s {
                    if v == i32::MIN {
                        return Err(to_savvy_err(format!("Variable '{col_name}' contains NA_integer_")));
                    }
                    buf.push(v as f64);
                }
                buf
            }
            _ => return Err(to_savvy_err("All environmental variables must be numeric")),
        };
        match expected_len {
            None => {
                if rs.is_empty() {
                    return Err(to_savvy_err("Environmental variables must be non-empty"));
                }
                expected_len = Some(rs.len());
            }
            Some(n) if rs.len() != n => {
                return Err(to_savvy_err(format!(
                    "Variable '{col_name}' length ({}) does not match first variable ({n})",
                    rs.len()
                )));
            }
            _ => {}
        }
        names.push(col_name);
        vecs.push(rs);
    }
    Ok((vecs, names))
}

pub(crate) fn list_to_env_vecs_allow_na(vars: ListSexp) -> savvy::Result<Vec<Vec<f64>>> {
    if vars.is_empty() {
        return Err(to_savvy_err("`newdata` must be non-empty"));
    }
    let mut vecs = Vec::with_capacity(vars.len());
    let mut expected_len: Option<usize> = None;
    for (i, (nm, val)) in vars.iter().enumerate() {
        let col_name = if nm.is_empty() {
            format!("var_{}", i + 1)
        } else {
            nm.to_string()
        };
        let rs: Vec<f64> = match val.into_typed() {
            TypedSexp::Real(r) => r.as_slice().to_vec(),
            TypedSexp::Integer(iv) => iv
                .as_slice()
                .iter()
                .map(|&v| if v == i32::MIN { f64::NAN } else { v as f64 })
                .collect(),
            _ => return Err(to_savvy_err("All environmental variables must be numeric")),
        };
        match expected_len {
            None => expected_len = Some(rs.len()),
            Some(n) if rs.len() != n => {
                return Err(to_savvy_err(format!(
                    "Variable '{col_name}' length ({}) does not match first variable ({n})",
                    rs.len()
                )));
            }
            _ => {}
        }
        vecs.push(rs);
    }
    Ok(vecs)
}

pub(crate) struct EnvSummaryStats {
    pub sorted_env: Vec<Vec<f64>>,
    pub var_mins: Vec<f64>,
    pub var_maxs: Vec<f64>,
    pub var_means: Vec<f64>,
    pub var_medians: Vec<f64>,
    pub var_modes: Vec<f64>,
}

fn sorted_mode(s: &[f64]) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    let mut best_val = s[0];
    let mut best_cnt = 1usize;
    let mut cur_val = s[0];
    let mut cur_cnt = 1usize;
    for &v in &s[1..] {
        if (v - cur_val).abs() <= 1e-12 {
            cur_cnt += 1;
        } else {
            if cur_cnt > best_cnt {
                best_cnt = cur_cnt;
                best_val = cur_val;
            }
            cur_val = v;
            cur_cnt = 1;
        }
    }
    if cur_cnt > best_cnt {
        best_val = cur_val;
    }
    best_val
}

pub(crate) fn summarize_env_vecs(env_vecs: &[Vec<f64>]) -> EnvSummaryStats {
    let mut sorted_env = Vec::with_capacity(env_vecs.len());
    let mut var_mins = Vec::with_capacity(env_vecs.len());
    let mut var_maxs = Vec::with_capacity(env_vecs.len());
    let mut var_means = Vec::with_capacity(env_vecs.len());
    let mut var_medians = Vec::with_capacity(env_vecs.len());
    let mut var_modes = Vec::with_capacity(env_vecs.len());

    for col in env_vecs {
        let mut s = col.clone();
        s.sort_by(|a, b| a.total_cmp(b));
        let n = s.len();
        var_mins.push(s[0]);
        var_maxs.push(s[n - 1]);
        let sum: f64 = s.iter().sum();
        var_means.push(sum / (n as f64));
        let med = if n % 2 == 1 {
            s[n / 2]
        } else {
            0.5 * (s[n / 2 - 1] + s[n / 2])
        };
        var_medians.push(med);
        var_modes.push(sorted_mode(&s));
        sorted_env.push(s);
    }
    EnvSummaryStats {
        sorted_env,
        var_mins,
        var_maxs,
        var_means,
        var_medians,
        var_modes,
    }
}

pub(crate) fn opt_res_to_list(res: &OptimizerResult) -> savvy::Result<OwnedListSexp> {
    let mut out = OwnedListSexp::new(24, true)?;
    let _ = out.set_name_and_value(0, "optimizer", OwnedStringSexp::try_from_scalar(&res.optimizer)?);
    let _ = out.set_name_and_value(1, "loss", OwnedRealSexp::try_from_scalar(res.loss)?);
    let _ = out.set_name_and_value(2, "unpenalized_loss", OwnedRealSexp::try_from_scalar(res.unpenalized_loss)?);
    let _ = out.set_name_and_value(3, "penalty", OwnedRealSexp::try_from_scalar(res.penalty)?);
    let _ = out.set_name_and_value(4, "entropy", OwnedRealSexp::try_from_scalar(res.entropy)?);
    let _ = out.set_name_and_value(5, "log_normalizer", OwnedRealSexp::try_from_scalar(res.log_normalizer)?);
    let _ = out.set_name_and_value(6, "loglik", OwnedRealSexp::try_from_scalar(res.loglik)?);
    let _ = out.set_name_and_value(7, "nobs", OwnedIntegerSexp::try_from_scalar(to_i32(res.nobs)?)?);
    let _ = out.set_name_and_value(8, "df", OwnedIntegerSexp::try_from_scalar(to_i32(res.df)?)?);
    let _ = out.set_name_and_value(9, "iterations", OwnedIntegerSexp::try_from_scalar(to_i32(res.iterations)?)?);
    let _ = out.set_name_and_value(10, "converged", OwnedLogicalSexp::try_from_scalar(res.converged)?);
    let _ = out.set_name_and_value(11, "n_evals", OwnedIntegerSexp::try_from_scalar(to_i32(res.n_evals)?)?);
    let _ = out.set_name_and_value(12, "inner_iterations", OwnedIntegerSexp::try_from_scalar(to_i32(res.inner_iterations)?)?);
    let _ = out.set_name_and_value(13, "hessian_builds", OwnedIntegerSexp::try_from_scalar(to_i32(res.hessian_builds)?)?);
    let _ = out.set_name_and_value(14, "hessian_reuses", OwnedIntegerSexp::try_from_scalar(to_i32(res.hessian_reuses)?)?);
    let _ = out.set_name_and_value(15, "line_search_trials", OwnedIntegerSexp::try_from_scalar(to_i32(res.line_search_trials)?)?);
    let _ = out.set_name_and_value(16, "max_working_set", OwnedIntegerSexp::try_from_scalar(to_i32(res.max_working_set)?)?);
    let _ = out.set_name_and_value(17, "hessian_seconds", OwnedRealSexp::try_from_scalar(res.hessian_seconds)?);
    let _ = out.set_name_and_value(18, "subproblem_seconds", OwnedRealSexp::try_from_scalar(res.subproblem_seconds)?);
    let _ = out.set_name_and_value(19, "line_search_seconds", OwnedRealSexp::try_from_scalar(res.line_search_seconds)?);
    let _ = out.set_name_and_value(20, "kkt_residual", OwnedRealSexp::try_from_scalar(res.kkt_residual)?);
    let _ = out.set_name_and_value(21, "moment_residual", OwnedRealSexp::try_from_scalar(res.moment_residual)?);
    let _ = out.set_name_and_value(22, "smoothing_bias_bound", OwnedRealSexp::try_from_scalar(res.smoothing_bias_bound)?);
    let _ = out.set_name_and_value(23, "lambdas", OwnedRealSexp::try_from_slice(&res.lambdas)?);
    Ok(out)
}

pub(crate) fn refit_to_sexp(rr: &RefitResult) -> savvy::Result<OwnedListSexp> {
    let mut act_i32 = Vec::with_capacity(rr.active_indices.len());
    for &j in &rr.active_indices {
        act_i32.push(to_i32(j)?);
    }
    let k = rr.active_indices.len();
    let se_vec = rr.se.as_deref().unwrap_or(&[]);
    let se_out = if se_vec.is_empty() && k > 0 {
        vec![f64::NAN; k]
    } else {
        se_vec.to_vec()
    };
    let vcov_vec = rr.vcov.as_deref().unwrap_or(&[]);

    let mut out = OwnedListSexp::new(20, true)?;
    let _ = out.set_name_and_value(0, "loglik", OwnedRealSexp::try_from_scalar(rr.loglik)?);
    let _ = out.set_name_and_value(1, "log_normalizer", OwnedRealSexp::try_from_scalar(rr.log_normalizer)?);
    let _ = out.set_name_and_value(2, "entropy", OwnedRealSexp::try_from_scalar(rr.entropy)?);
    let _ = out.set_name_and_value(3, "nobs", OwnedIntegerSexp::try_from_scalar(to_i32(rr.nobs)?)?);
    let _ = out.set_name_and_value(4, "df", OwnedIntegerSexp::try_from_scalar(to_i32(rr.df)?)?);
    let _ = out.set_name_and_value(5, "rank", OwnedIntegerSexp::try_from_scalar(to_i32(rr.df)?)?);
    let _ = out.set_name_and_value(6, "converged", OwnedLogicalSexp::try_from_scalar(rr.converged)?);
    let _ = out.set_name_and_value(7, "separation_suspected", OwnedLogicalSexp::try_from_scalar(rr.separation_suspected)?);
    let _ = out.set_name_and_value(8, "separation_type", OwnedStringSexp::try_from_scalar(rr.separation_type.as_str())?);
    let _ = out.set_name_and_value(9, "boundary_gap", OwnedRealSexp::try_from_scalar(rr.boundary_gap)?);
    let _ = out.set_name_and_value(10, "max_log_ratio", OwnedRealSexp::try_from_scalar(rr.max_log_ratio)?);
    let _ = out.set_name_and_value(11, "max_dlogw1", OwnedRealSexp::try_from_scalar(rr.max_dlogw1)?);
    let _ = out.set_name_and_value(12, "max_dlogw2", OwnedRealSexp::try_from_scalar(rr.max_dlogw2)?);
    let _ = out.set_name_and_value(13, "refined", OwnedLogicalSexp::try_from_scalar(rr.refined)?);
    let _ = out.set_name_and_value(14, "active", OwnedIntegerSexp::try_from_slice(&act_i32)?);
    let _ = out.set_name_and_value(15, "lambdas", OwnedRealSexp::try_from_slice(&rr.lambdas)?);
    let _ = out.set_name_and_value(16, "se", OwnedRealSexp::try_from_slice(&se_out)?);
    let _ = out.set_name_and_value(17, "vcov", OwnedRealSexp::try_from_slice(vcov_vec)?);
    let _ = out.set_name_and_value(18, "information", OwnedRealSexp::try_from_slice(&rr.information)?);
    let _ = out.set_name_and_value(19, "eigenvalues", OwnedRealSexp::try_from_slice(&rr.eigenvalues)?);
    Ok(out)
}

pub(crate) fn importance_to_sexp(rows: &[PredictiveImportanceRow]) -> savvy::Result<Sexp> {
    let names: Vec<&str> = rows.iter().map(|r| r.variable.as_str()).collect();
    let d_ll: Vec<f64> = rows.iter().map(|r| r.delta_loglik).collect();
    let drop_ll: Vec<f64> = rows.iter().map(|r| r.log_score_drop).collect();
    let drop_sd: Vec<f64> = rows.iter().map(|r| r.log_score_drop_sd).collect();
    let b_ll: Vec<f64> = rows.iter().map(|r| r.baseline_loglik_mean).collect();
    let p_ll: Vec<f64> = rows.iter().map(|r| r.permuted_loglik_mean).collect();
    let b_auc: Vec<f64> = rows.iter().map(|r| r.baseline_auc).collect();
    let p_auc: Vec<f64> = rows.iter().map(|r| r.permuted_auc_mean).collect();
    let d_auc: Vec<f64> = rows.iter().map(|r| r.auc_drop).collect();
    let pct: Vec<f64> = rows.iter().map(|r| r.importance_pct).collect();

    let mut out = OwnedListSexp::new(10, true)?;
    let _ = out.set_name_and_value(0, "variable", OwnedStringSexp::try_from_iter(names)?);
    let _ = out.set_name_and_value(1, "delta_loglik", OwnedRealSexp::try_from_slice(&d_ll)?);
    let _ = out.set_name_and_value(2, "log_score_drop", OwnedRealSexp::try_from_slice(&drop_ll)?);
    let _ = out.set_name_and_value(3, "log_score_drop_sd", OwnedRealSexp::try_from_slice(&drop_sd)?);
    let _ = out.set_name_and_value(4, "baseline_loglik_mean", OwnedRealSexp::try_from_slice(&b_ll)?);
    let _ = out.set_name_and_value(5, "permuted_loglik_mean", OwnedRealSexp::try_from_slice(&p_ll)?);
    let _ = out.set_name_and_value(6, "baseline_auc", OwnedRealSexp::try_from_slice(&b_auc)?);
    let _ = out.set_name_and_value(7, "permuted_auc_mean", OwnedRealSexp::try_from_slice(&p_auc)?);
    let _ = out.set_name_and_value(8, "auc_drop", OwnedRealSexp::try_from_slice(&d_auc)?);
    let _ = out.set_name_and_value(9, "importance_pct", OwnedRealSexp::try_from_slice(&pct)?);
    Ok(out.into())
}

pub(crate) fn benchmark_to_sexp(rows: &[SolverBenchmarkRow]) -> savvy::Result<Sexp> {
    let names: Vec<&str> = rows.iter().map(|r| r.optimizer.as_str()).collect();
    let wall: Vec<f64> = rows.iter().map(|r| r.wall_seconds).collect();
    let loss: Vec<f64> = rows.iter().map(|r| r.loss).collect();
    let gap: Vec<f64> = rows.iter().map(|r| r.primal_gap).collect();
    let kkt: Vec<f64> = rows.iter().map(|r| r.kkt_residual).collect();
    let mom: Vec<f64> = rows.iter().map(|r| r.moment_residual).collect();
    let kl: Vec<f64> = rows.iter().map(|r| r.kl_to_ref).collect();
    let df: Vec<i32> = rows.iter().map(|r| to_i32(r.df)).collect::<savvy::Result<_>>()?;
    let jacc: Vec<f64> = rows.iter().map(|r| r.support_jaccard).collect();
    let iters: Vec<i32> = rows.iter().map(|r| to_i32(r.iterations)).collect::<savvy::Result<_>>()?;
    let evals: Vec<i32> = rows.iter().map(|r| to_i32(r.n_evals)).collect::<savvy::Result<_>>()?;
    let conv: Vec<bool> = rows.iter().map(|r| r.converged).collect();
    let bias: Vec<f64> = rows.iter().map(|r| r.smoothing_bias_bound).collect();

    let mut out = OwnedListSexp::new(13, true)?;
    let _ = out.set_name_and_value(0, "optimizer", OwnedStringSexp::try_from_iter(names)?);
    let _ = out.set_name_and_value(1, "wall_seconds", OwnedRealSexp::try_from_slice(&wall)?);
    let _ = out.set_name_and_value(2, "loss", OwnedRealSexp::try_from_slice(&loss)?);
    let _ = out.set_name_and_value(3, "primal_gap", OwnedRealSexp::try_from_slice(&gap)?);
    let _ = out.set_name_and_value(4, "kkt_residual", OwnedRealSexp::try_from_slice(&kkt)?);
    let _ = out.set_name_and_value(5, "moment_residual", OwnedRealSexp::try_from_slice(&mom)?);
    let _ = out.set_name_and_value(6, "kl_to_ref", OwnedRealSexp::try_from_slice(&kl)?);
    let _ = out.set_name_and_value(7, "df", OwnedIntegerSexp::try_from_slice(&df)?);
    let _ = out.set_name_and_value(8, "support_jaccard", OwnedRealSexp::try_from_slice(&jacc)?);
    let _ = out.set_name_and_value(9, "iterations", OwnedIntegerSexp::try_from_slice(&iters)?);
    let _ = out.set_name_and_value(10, "n_evals", OwnedIntegerSexp::try_from_slice(&evals)?);
    let _ = out.set_name_and_value(11, "converged", OwnedLogicalSexp::try_from_slice(&conv)?);
    let _ = out.set_name_and_value(12, "smoothing_bias_bound", OwnedRealSexp::try_from_slice(&bias)?);
    Ok(out.into())
}

pub(crate) fn path_to_sexp(res: &RegularizationPathResult) -> savvy::Result<Sexp> {
    let n = res.betas.len();
    let mut fits_list = OwnedListSexp::new(n, false)?;
    for (i, f) in res.fits.iter().enumerate() {
        let _ = fits_list.set_value(i, opt_res_to_list(f)?);
    }
    let has_refits = res.refits.is_some();
    let mut refits_list = OwnedListSexp::new(if has_refits { n } else { 0 }, false)?;
    if let Some(ref rfs) = res.refits {
        for (i, rf) in rfs.iter().enumerate() {
            let _ = refits_list.set_value(i, refit_to_sexp(rf)?);
        }
    }
    let mut out = OwnedListSexp::new(4, true)?;
    let _ = out.set_name_and_value(0, "betas", OwnedRealSexp::try_from_slice(&res.betas)?);
    let _ = out.set_name_and_value(1, "beta_max", OwnedRealSexp::try_from_scalar(res.beta_max)?);
    let _ = out.set_name_and_value(2, "fits", fits_list);
    let _ = out.set_name_and_value(3, "refits", refits_list);
    Ok(out.into())
}

pub(crate) fn space_info_to_sexp(sp: &crate::ffi::XMaxentSpace) -> savvy::Result<Sexp> {
    let mut out = OwnedListSexp::new(25, true)?;
    let _ = out.set_name_and_value(0, "num_points", OwnedIntegerSexp::try_from_scalar(to_i32(sp.space.num_points())?)?);
    let _ = out.set_name_and_value(1, "num_samples", OwnedIntegerSexp::try_from_scalar(to_i32(sp.space.num_samples())?)?);
    let _ = out.set_name_and_value(2, "num_features", OwnedIntegerSexp::try_from_scalar(to_i32(sp.space.num_features())?)?);
    let names: Vec<&str> = sp.meta.iter().map(|m| m.name.as_str()).collect();
    let kinds: Vec<&str> = sp.meta.iter().map(|m| m.kind.as_str()).collect();
    let sc: Vec<i32> = sp.meta.iter().map(|m| m.sign_constraint as i32).collect();
    let rg: Vec<bool> = sp.meta.iter().map(|m| m.requires_group).collect();
    let vi: Vec<i32> = sp.meta.iter().map(|m| m.var_index.map(|v| v as i32).unwrap_or(-1)).collect();
    let _ = out.set_name_and_value(3, "feature_names", OwnedStringSexp::try_from_iter(names)?);
    let _ = out.set_name_and_value(4, "feature_kinds", OwnedStringSexp::try_from_iter(kinds)?);
    let _ = out.set_name_and_value(5, "sign_constraints", OwnedIntegerSexp::try_from_slice(&sc)?);
    let _ = out.set_name_and_value(6, "requires_group", OwnedLogicalSexp::try_from_slice(&rg)?);
    let _ = out.set_name_and_value(7, "var_indices", OwnedIntegerSexp::try_from_slice(&vi)?);
    let enames: Vec<&str> = sp.env_names.iter().map(String::as_str).collect();
    let _ = out.set_name_and_value(8, "env_names", OwnedStringSexp::try_from_iter(enames)?);
    let _ = out.set_name_and_value(9, "scale_env", OwnedStringSexp::try_from_scalar(sp.scale_env.as_str())?);
    let _ = out.set_name_and_value(10, "experiment_key", OwnedStringSexp::try_from_scalar(&sp.experiment_key)?);
    let _ = out.set_name_and_value(11, "null_loglik", OwnedRealSexp::try_from_scalar(sp.null_loglik)?);
    let _ = out.set_name_and_value(12, "var_mins", OwnedRealSexp::try_from_slice(&sp.var_mins)?);
    let _ = out.set_name_and_value(13, "var_maxs", OwnedRealSexp::try_from_slice(&sp.var_maxs)?);
    let _ = out.set_name_and_value(14, "var_means", OwnedRealSexp::try_from_slice(&sp.var_means)?);
    let _ = out.set_name_and_value(15, "var_medians", OwnedRealSexp::try_from_slice(&sp.var_medians)?);
    let _ = out.set_name_and_value(16, "var_modes", OwnedRealSexp::try_from_slice(&sp.var_modes)?);
    let _ = out.set_name_and_value(17, "is_categorical", OwnedLogicalSexp::try_from_slice(&sp.is_categorical)?);
    let mono_i32: Vec<i32> = sp.monotone_dirs.iter().map(|&v| v as i32).collect();
    let _ = out.set_name_and_value(18, "monotone", OwnedIntegerSexp::try_from_slice(&mono_i32)?);
    let mut c0 = Vec::with_capacity(sp.meta.len());
    let mut cs = Vec::with_capacity(sp.meta.len());
    let mut qscale = Vec::with_capacity(sp.meta.len());
    for m in &sp.meta {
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
    let nf = sp.meta.len();
    let mut prod_vi1 = vec![-1_i32; nf];
    let mut prod_vi2 = vec![-1_i32; nf];
    let mut pscale = vec![f64::NAN; nf];
    for (j, m) in sp.meta.iter().enumerate() {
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

pub(crate) fn space_predictive_importance(
    sp: &crate::ffi::XMaxentSpace,
    env_data: savvy::ListSexp,
    sample_indices: savvy::IntegerSexp,
    lambdas: savvy::RealSexp,
    bias_weights: savvy::RealSexp,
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
        sp.space.lambdas_slice()
    } else {
        lambdas.as_slice()
    };
    let bw_opt = if bias_weights.is_empty() {
        None
    } else {
        Some(bias_weights.as_slice())
    };
    let evals: Vec<_> = sp.meta.iter().map(|m| m.eval.clone()).collect();
    let seed_u64 = u64::try_from(seed)
        .map_err(|_| to_savvy_err("seed must be a non-negative integer"))?;
    let rows = xmaxent_core::compute_predictive_importance(
        &evals,
        &sp.env_names,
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn space_bilevel_sensitivity(
    sp: &mut crate::ffi::XMaxentSpace,
    lambdas: savvy::RealSexp,
    beta_multiplier: f64,
    min_deviation: f64,
    smoothing_eps: f64,
    fixed_at_zero: savvy::LogicalSexp,
    precondition: bool,
    alpha: f64,
    java_schedule: bool,
) -> savvy::Result<Sexp> {
    let sc: Vec<i8> = sp.meta.iter().map(|m| m.sign_constraint).collect();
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
    let fkinds = sp.java_feature_kinds(java_schedule);
    let saved_lam = sp.space.lambdas_slice().to_vec();
    let sens_res = xmaxent_core::bilevel_beta_sensitivity(
        &mut sp.space,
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
    let _ = sp.space.set_lambdas(&saved_lam);
    let _ = sp.space.set_linear_predictor();
    let _ = sp.space.set_density();
    let sens = sens_res.map_err(to_savvy_err)?;
    let mut out = OwnedListSexp::new(3, true)?;
    let _ = out.set_name_and_value(0, "dlambda_dbeta_mult", OwnedRealSexp::try_from_slice(&sens.dlambda_dbeta_mult)?);
    let _ = out.set_name_and_value(1, "smooth_se", OwnedRealSexp::try_from_slice(&sens.smooth_se)?);
    let _ = out.set_name_and_value(2, "smoothing_eps", OwnedRealSexp::try_from_scalar(sens.smoothing_eps)?);
    Ok(out.into())
}
