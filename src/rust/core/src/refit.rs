//! Relaxed (unpenalized) active-set MLE refit, Fisher information rank,
//! variance-covariance / standard errors, 2-stage settle test, and 3-tier
//! separation diagnostics (`Coordinate`, `Boundary`, `Divergent`).

use maxentrust::FeaturedSpace;

use crate::linalg::symmetric_pinv_and_rank;
use crate::objective::{OptimizerKind, OptimizerOptions, optimize_featured_space};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeparationType {
    None,
    Coordinate,
    Boundary,
    Divergent,
}

impl SeparationType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Coordinate => "coordinate",
            Self::Boundary => "boundary",
            Self::Divergent => "divergent",
        }
    }
}

#[derive(Debug, Clone)]
pub struct RefitResult {
    pub loglik: f64,
    pub log_normalizer: f64,
    pub entropy: f64,
    pub nobs: usize,
    pub df: usize,
    pub active_indices: Vec<usize>,
    pub lambdas: Vec<f64>,
    pub se: Option<Vec<f64>>,
    pub vcov: Option<Vec<f64>>,
    pub information: Vec<f64>,
    pub converged: bool,
    pub separation_suspected: bool,
    pub separation_type: SeparationType,
    pub boundary_gap: f64,
    pub max_log_ratio: f64,
    pub max_dlogw1: f64,
    pub max_dlogw2: f64,
    pub refined: bool,
    pub eigenvalues: Vec<f64>,
}

#[inline]
fn eval_feature_at(space: &FeaturedSpace, j: usize, i: usize) -> Result<f64, String> {
    if !space.feature_matrix().is_empty() {
        Ok(space.feature_col(j)[i])
    } else {
        space.features()[j]
            .read()
            .map_err(|_| "Feature lock poisoned".to_string())?
            .try_eval(i)
    }
}

fn log_weights(space: &FeaturedSpace) -> Vec<f64> {
    let dn = space.get_density_normalizer();
    let n = space.num_points();
    if dn <= 0.0 || !dn.is_finite() {
        return vec![-1e300; n];
    }
    let log_dn = dn.ln();
    space
        .density_slice()
        .iter()
        .map(|&d| {
            if d > 0.0 && d.is_finite() {
                d.ln() - log_dn
            } else {
                -1e300
            }
        })
        .collect()
}

fn max_log_weight_diff(w_a: &[f64], w_b: &[f64]) -> f64 {
    w_a.iter()
        .zip(w_b.iter())
        .filter_map(|(&a, &b)| {
            if a > -1e300 && b > -1e300 {
                Some((b - a).abs())
            } else {
                None
            }
        })
        .fold(0.0_f64, f64::max)
}

fn check_coordinate_separation(
    space: &FeaturedSpace,
    active_indices: &[usize],
) -> Result<bool, String> {
    let n_pts = space.num_points();
    let sample_idx = space.sample_indices();
    for &j in active_indices {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for i in 0..n_pts {
            let v = eval_feature_at(space, j, i)?;
            lo = lo.min(v);
            hi = hi.max(v);
        }
        let range = hi - lo;
        if range <= 0.0 || !range.is_finite() {
            continue;
        }
        let tol = 1e-12 * range;
        let mut at_min = true;
        let mut at_max = true;
        for &occ_i in sample_idx {
            let v = eval_feature_at(space, j, occ_i)?;
            if v > lo + tol {
                at_min = false;
            }
            if v < hi - tol {
                at_max = false;
            }
        }
        if at_min || at_max {
            return Ok(true);
        }
    }
    Ok(false)
}

fn compute_boundary_metrics(
    space: &FeaturedSpace,
    active_indices: &[usize],
) -> Result<(f64, f64), String> {
    let k = active_indices.len();
    if k == 0 {
        return Ok((f64::NAN, 0.0));
    }
    let lam_a: Vec<f64> = active_indices
        .iter()
        .map(|&j| space.lambdas_slice()[j])
        .collect();
    let nlam = lam_a.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if nlam <= 0.0 || !nlam.is_finite() {
        return Ok((f64::NAN, 0.0));
    }
    let d: Vec<f64> = lam_a.iter().map(|&v| v / nlam).collect();
    let sample_idx = space.sample_indices();
    let m_occ = sample_idx.len() as f64;
    let mut mu_hat = vec![0.0_f64; k];
    for (w, &j) in active_indices.iter().enumerate() {
        let mut acc = 0.0;
        for &occ_i in sample_idx {
            acc += eval_feature_at(space, j, occ_i)?;
        }
        mu_hat[w] = acc / m_occ;
    }

    let n_pts = space.num_points();
    let mut smin = f64::INFINITY;
    let mut smax = f64::NEG_INFINITY;
    let mut fmin = vec![f64::INFINITY; k];
    let mut fmax = vec![f64::NEG_INFINITY; k];
    for i in 0..n_pts {
        let mut s_i = 0.0;
        for (w, &j) in active_indices.iter().enumerate() {
            let v = eval_feature_at(space, j, i)?;
            s_i += d[w] * v;
            fmin[w] = fmin[w].min(v);
            fmax[w] = fmax[w].max(v);
        }
        smin = smin.min(s_i);
        smax = smax.max(s_i);
    }

    let range = smax - smin;
    let gap = if range > 0.0 && range.is_finite() {
        let d_dot_mu: f64 = d.iter().zip(mu_hat.iter()).map(|(&a, &b)| a * b).sum();
        (smax - d_dot_mu) / range
    } else {
        f64::NAN
    };
    let mut max_log_ratio = 0.0_f64;
    for w in 0..k {
        max_log_ratio = max_log_ratio.max(lam_a[w].abs() * (fmax[w] - fmin[w]));
    }
    Ok((gap, max_log_ratio))
}

/// Unpenalized MLE refit on `A = {j : lambdas_init[j] != 0}` (Fithian & Hastie 2013).
pub fn relaxed_refit(
    space: &mut FeaturedSpace,
    lambdas_init: &[f64],
    sign_constraints: &[i8],
    max_iter: usize,
) -> Result<RefitResult, String> {
    let nf = space.num_features();
    if lambdas_init.len() != nf {
        return Err("lambdas_init length must equal num_features".to_string());
    }
    let active_indices: Vec<usize> = (0..nf).filter(|&j| lambdas_init[j] != 0.0).collect();
    let k = active_indices.len();
    let nobs = space.num_samples();

    if k == 0 {
        let zeros = vec![0.0; nf];
        let mut g = vec![0.0; nf];
        space.eval_loss_and_grad(&zeros, &[], &mut g)?;
        return Ok(RefitResult {
            loglik: space.log_likelihood_multinomial(),
            log_normalizer: space.log_normalizer(),
            entropy: space.get_entropy(),
            nobs,
            df: 0,
            active_indices,
            lambdas: zeros,
            se: Some(Vec::new()),
            vcov: Some(Vec::new()),
            information: Vec::new(),
            converged: true,
            separation_suspected: false,
            separation_type: SeparationType::None,
            boundary_gap: f64::NAN,
            max_log_ratio: 0.0,
            max_dlogw1: 0.0,
            max_dlogw2: 0.0,
            refined: false,
            eigenvalues: Vec::new(),
        });
    }

    let mut fixed_at_zero = vec![true; nf];
    for &j in &active_indices {
        fixed_at_zero[j] = false;
    }

    space.set_lambdas(lambdas_init)?;
    let mut opts = OptimizerOptions {
        max_iter,
        beta_multiplier: 0.0,
        min_deviation: 0.0,
        gradient_tolerance: 1e-7,
        fixed_at_zero,
        sign_constraints: sign_constraints.to_vec(),
        ..OptimizerOptions::default()
    };
    let fit0 = optimize_featured_space(space, OptimizerKind::Newton, &opts)?;
    let first_lambdas = fit0.lambdas.clone();
    let w0 = log_weights(space);

    // Stage 1 settle test
    opts.gradient_tolerance = 1e-10;
    opts.max_iter = max_iter + 100;
    let fit1 = optimize_featured_space(space, OptimizerKind::Newton, &opts)?;
    let w1 = log_weights(space);
    let max_dlogw1 = max_log_weight_diff(&w0, &w1);

    let mut max_dlogw2 = 0.0;
    let mut divergent_pending = false;
    let mut refined = false;
    let active_fit = if max_dlogw1 > 0.5 {
        opts.gradient_tolerance = 1e-13;
        opts.max_iter = max_iter + 200;
        let fit2 = optimize_featured_space(space, OptimizerKind::Newton, &opts)?;
        let w2 = log_weights(space);
        max_dlogw2 = max_log_weight_diff(&w1, &w2);
        if max_dlogw2 > 0.5 || !fit2.converged {
            divergent_pending = true;
            space.set_lambdas(&first_lambdas)?;
            space.set_linear_predictor()?;
            space.set_density()?;
            fit0
        } else {
            refined = true;
            fit2
        }
    } else {
        if max_dlogw1 > 0.0 {
            refined = true;
        }
        fit1
    };

    let mut cov_a = vec![0.0; k * k];
    space.centered_gram_subset(&active_indices, &mut cov_a)?;
    let mut fisher = vec![0.0; k * k];
    for (dst, &v) in fisher.iter_mut().zip(cov_a.iter()) {
        *dst = (nobs as f64) * v;
    }
    let (pinv, rank, evals) = symmetric_pinv_and_rank(&fisher, k)?;

    let coord_sep = check_coordinate_separation(space, &active_indices)?;
    let (boundary_gap, max_log_ratio) = compute_boundary_metrics(space, &active_indices)?;

    let sep_type = if coord_sep {
        SeparationType::Coordinate
    } else if boundary_gap.is_finite() && boundary_gap < 1e-6 {
        SeparationType::Boundary
    } else if divergent_pending {
        SeparationType::Divergent
    } else {
        SeparationType::None
    };
    let sep = sep_type != SeparationType::None;
    let conv_all = active_fit.converged;
    let (vcov, se_out) = if conv_all && !sep && rank == k {
        let se_vec: Vec<f64> = (0..k).map(|i| pinv[i * k + i].max(0.0).sqrt()).collect();
        (Some(pinv), Some(se_vec))
    } else {
        (None, None)
    };

    Ok(RefitResult {
        loglik: active_fit.loglik,
        log_normalizer: space.log_normalizer(),
        entropy: space.get_entropy(),
        nobs,
        df: rank,
        active_indices,
        lambdas: active_fit.lambdas,
        se: se_out,
        vcov,
        information: fisher,
        converged: conv_all,
        separation_suspected: sep,
        separation_type: sep_type,
        boundary_gap,
        max_log_ratio,
        max_dlogw1,
        max_dlogw2,
        refined,
        eigenvalues: evals,
    })
}
