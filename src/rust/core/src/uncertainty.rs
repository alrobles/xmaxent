//! Analytical feature-space epistemic prediction uncertainty and leverage.

use maxentrust::FeaturedSpace;

use crate::feature_gen::ExtendedFeatureMeta;
use crate::linalg::symmetric_pinv_and_rank;
use crate::predict::ExtendedFeatureEval;

/// Calibrated feature-space Fisher uncertainty model on the active support.
#[derive(Debug, Clone)]
pub struct UncertaintyModel {
    pub n_vars: usize,
    pub nobs: usize,
    pub eff_rank: usize,
    pub log_normalizer: f64,
    pub entropy: f64,
    pub active_indices: Vec<usize>,
    pub active_lambdas: Vec<f64>,
    pub active_evals: Vec<ExtendedFeatureEval>,
    pub f_bar: Vec<f64>,
    pub grad_entropy: Vec<f64>,
    pub vcov: Vec<f64>,
    pub eigenvalues: Vec<f64>,
}

/// Pointwise predictions, link-scale standard errors, and leverage.
#[derive(Debug, Clone)]
pub struct UncertaintyScore {
    pub eta: Vec<f64>,
    pub se_link: Vec<f64>,
    pub se_log_raw: Vec<f64>,
    pub se_cloglog_lp: Vec<f64>,
    pub leverage: Vec<f64>,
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

#[inline]
fn quad_form_sym(v: &[f64], k: usize, x: &[f64]) -> f64 {
    let mut sum = 0.0;
    for r in 0..k {
        let xr = x[r];
        if xr == 0.0 {
            continue;
        }
        let col = &v[r * k..(r + 1) * k];
        let mut dot = 0.0;
        for c in 0..k {
            dot += col[c] * x[c];
        }
        sum += xr * dot;
    }
    sum.max(0.0)
}

impl UncertaintyModel {
    /// Calibrate Fisher information, inverse covariance `V`, and exact entropy
    /// Jacobian `dH/dlambda` on the non-zero active set of `lambdas`.
    pub fn from_space(
        space: &mut FeaturedSpace,
        meta: &[ExtendedFeatureMeta],
        n_vars: usize,
        lambdas: &[f64],
        ridge: f64,
    ) -> Result<Self, String> {
        let nf = space.num_features();
        if lambdas.len() != nf || meta.len() != nf {
            return Err("lambdas/meta length mismatch with space".to_string());
        }
        if lambdas.iter().any(|&v| !v.is_finite()) {
            return Err("lambdas must be finite".to_string());
        }
        if !ridge.is_finite() || ridge < 0.0 {
            return Err("ridge must be finite and non-negative".to_string());
        }

        let saved = space.lambdas_slice().to_vec();
        let res = (|| -> Result<Self, String> {
            space.set_lambdas(lambdas)?;
            space.set_linear_predictor()?;
            space.set_density()?;

            let log_normalizer = space.log_normalizer();
            let entropy = space.get_entropy();
            let q = space.get_weights();
            let nobs = space.num_samples();
            let n_pts = space.num_points();

            let active_indices: Vec<usize> =
                (0..nf).filter(|&j| lambdas[j] != 0.0).collect();
            let k = active_indices.len();
            let active_lambdas: Vec<f64> = active_indices.iter().map(|&j| lambdas[j]).collect();
            let active_evals: Vec<ExtendedFeatureEval> =
                active_indices.iter().map(|&j| meta[j].eval.clone()).collect();

            if k == 0 {
                return Ok(Self {
                    n_vars,
                    nobs,
                    eff_rank: 0,
                    log_normalizer,
                    entropy,
                    active_indices,
                    active_lambdas,
                    active_evals,
                    f_bar: Vec::new(),
                    grad_entropy: Vec::new(),
                    vcov: Vec::new(),
                    eigenvalues: Vec::new(),
                });
            }

            let mut f_bar = vec![0.0_f64; k];
            let mut grad_entropy = vec![0.0_f64; k];
            let log_q: Vec<f64> = q
                .iter()
                .map(|&qi| if qi > 0.0 { qi.ln() } else { 0.0 })
                .collect();

            for (a, &j) in active_indices.iter().enumerate() {
                let mut fb = 0.0;
                let mut f_logq = 0.0;
                for i in 0..n_pts {
                    let qi = q[i];
                    if qi > 0.0 {
                        let fji = eval_feature_at(space, j, i)?;
                        fb += qi * fji;
                        f_logq += qi * fji * log_q[i];
                    }
                }
                f_bar[a] = fb;
                // dH/dlambda_j = -Cov_q(f_j, ln q) = -E_q[(f_j - f_bar) * ln q]
                grad_entropy[a] = -(f_logq + fb * entropy);
            }

            let mut cov_a = vec![0.0_f64; k * k];
            space.centered_gram_subset(&active_indices, &mut cov_a)?;
            let mut fisher = vec![0.0_f64; k * k];
            for r in 0..k {
                for c in 0..k {
                    fisher[r * k + c] =
                        (nobs as f64) * cov_a[r * k + c] + if r == c { ridge } else { 0.0 };
                }
            }
            let (vcov, eff_rank, eigenvalues) = symmetric_pinv_and_rank(&fisher, k)?;

            Ok(Self {
                n_vars,
                nobs,
                eff_rank,
                log_normalizer,
                entropy,
                active_indices,
                active_lambdas,
                active_evals,
                f_bar,
                grad_entropy,
                vcov,
                eigenvalues,
            })
        })();

        let _ = space.set_lambdas(&saved);
        let _ = space.set_linear_predictor();
        let _ = space.set_density();
        res
    }

    /// Evaluate pointwise link predictions, link-scale SEs, and leverage.
    pub fn score(&self, newdata: &[Vec<f64>], clamp: bool) -> Result<UncertaintyScore, String> {
        if newdata.len() != self.n_vars {
            return Err(format!(
                "newdata has {} variables, expected {}",
                newdata.len(),
                self.n_vars
            ));
        }
        let n_rows = newdata.first().map_or(0, Vec::len);
        if newdata.iter().any(|c| c.len() != n_rows) {
            return Err("All newdata columns must have equal length".to_string());
        }
        if n_rows == 0 {
            return Ok(UncertaintyScore {
                eta: Vec::new(),
                se_link: Vec::new(),
                se_log_raw: Vec::new(),
                se_cloglog_lp: Vec::new(),
                leverage: Vec::new(),
            });
        }

        let mut valid = vec![true; n_rows];
        for col in newdata {
            for (i, &v) in col.iter().enumerate() {
                if !v.is_finite() {
                    valid[i] = false;
                }
            }
        }

        let k = self.active_indices.len();
        let mut eta = vec![f64::NAN; n_rows];
        let mut se_link = vec![f64::NAN; n_rows];
        let mut se_log_raw = vec![f64::NAN; n_rows];
        let mut se_cloglog_lp = vec![f64::NAN; n_rows];
        let mut leverage = vec![f64::NAN; n_rows];

        if k == 0 {
            for i in 0..n_rows {
                if valid[i] {
                    eta[i] = 0.0;
                    se_link[i] = 0.0;
                    se_log_raw[i] = 0.0;
                    se_cloglog_lp[i] = 0.0;
                    leverage[i] = 0.0;
                }
            }
            return Ok(UncertaintyScore {
                eta,
                se_link,
                se_log_raw,
                se_cloglog_lp,
                leverage,
            });
        }

        let mut phi_cols = vec![vec![0.0_f64; n_rows]; k];
        let mut scratch = Vec::new();
        for (a, ev) in self.active_evals.iter().enumerate() {
            ev.accumulate_into_mode(newdata, 1.0, &valid, clamp, &mut phi_cols[a], &mut scratch);
        }

        let mut phi = vec![0.0_f64; k];
        let mut g_raw = vec![0.0_f64; k];
        let mut g_xi = vec![0.0_f64; k];
        let lev_scale = (self.nobs as f64) / (self.eff_rank.max(1) as f64);

        for i in 0..n_rows {
            if !valid[i] {
                continue;
            }
            let mut lp = 0.0;
            for a in 0..k {
                let p_ai = phi_cols[a][i];
                phi[a] = p_ai;
                lp += self.active_lambdas[a] * p_ai;
                g_raw[a] = p_ai - self.f_bar[a];
                g_xi[a] = g_raw[a] + self.grad_entropy[a];
            }
            eta[i] = lp;
            se_link[i] = quad_form_sym(&self.vcov, k, &phi).sqrt();
            let q_raw = quad_form_sym(&self.vcov, k, &g_raw);
            se_log_raw[i] = q_raw.sqrt();
            se_cloglog_lp[i] = quad_form_sym(&self.vcov, k, &g_xi).sqrt();
            leverage[i] = lev_scale * q_raw;
        }

        Ok(UncertaintyScore {
            eta,
            se_link,
            se_log_raw,
            se_cloglog_lp,
            leverage,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispatch::optimize_featured_space;
    use crate::feature_gen::{ExtendedFeatureSpec, generate_extended_features};
    use crate::objective::{OptimizerKind, OptimizerOptions};
    use crate::predict::{EnvScaleMode, predict_env_link_mode};

    fn make_test_space() -> (FeaturedSpace, Vec<ExtendedFeatureMeta>, Vec<Vec<f64>>) {
        let n = 60usize;
        let x1: Vec<f64> = (0..n).map(|i| -1.5 + 3.0 * (i as f64) / ((n - 1) as f64)).collect();
        let x2: Vec<f64> = x1
            .iter()
            .enumerate()
            .map(|(i, &v)| v * 0.7 + if i % 2 == 0 { 0.2 } else { -0.2 })
            .collect();
        let env = vec![x1, x2];
        let occ: Vec<usize> = (20..45).collect();
        let spec = ExtendedFeatureSpec {
            types: vec!["linear".to_string(), "quadratic".to_string()],
            scale_mode: EnvScaleMode::ZScore,
            n_samples: occ.len(),
            ..ExtendedFeatureSpec::default()
        };
        let (feats, meta) = generate_extended_features(
            &env,
            &["bio1".to_string(), "bio2".to_string()],
            &spec,
        )
        .unwrap();
        let sp = FeaturedSpace::new(n, occ, feats, None).unwrap();
        (sp, meta, env)
    }

    #[test]
    fn entropy_gradient_matches_central_finite_differences() {
        let (mut sp, meta, _env) = make_test_space();
        let sc: Vec<i8> = meta.iter().map(|m| m.sign_constraint).collect();
        let opts = OptimizerOptions {
            beta_multiplier: 0.25,
            sign_constraints: sc,
            ..OptimizerOptions::default()
        };
        let fit = optimize_featured_space(&mut sp, OptimizerKind::Newton, &opts).unwrap();
        let u = UncertaintyModel::from_space(&mut sp, &meta, 2, &fit.lambdas, 0.0).unwrap();
        assert!(u.eff_rank >= 1);

        let pt = vec![vec![0.4], vec![-0.3]];
        let sc_pt = u.score(&pt, true).unwrap();
        assert!(sc_pt.se_cloglog_lp[0].is_finite() && sc_pt.se_cloglog_lp[0] > 0.0);

        let evals: Vec<ExtendedFeatureEval> = meta.iter().map(|m| m.eval.clone()).collect();
        let eps = 1e-6;
        for (a, &j) in u.active_indices.iter().enumerate() {
            let mut lp = fit.lambdas.clone();
            lp[j] += eps;
            sp.set_lambdas(&lp).unwrap();
            sp.set_linear_predictor().unwrap();
            sp.set_density().unwrap();
            let eta_p = predict_env_link_mode(&evals, 2, &pt, &lp, true).unwrap()[0];
            let xi_p = eta_p - sp.log_normalizer() + sp.get_entropy();

            let mut lm = fit.lambdas.clone();
            lm[j] -= eps;
            sp.set_lambdas(&lm).unwrap();
            sp.set_linear_predictor().unwrap();
            sp.set_density().unwrap();
            let eta_m = predict_env_link_mode(&evals, 2, &pt, &lm, true).unwrap()[0];
            let xi_m = eta_m - sp.log_normalizer() + sp.get_entropy();

            let fd = (xi_p - xi_m) / (2.0 * eps);
            let phi_a = u.active_evals[a]
                .accumulate_into_ret(&pt, true);
            let analytic = phi_a - u.f_bar[a] + u.grad_entropy[a];
            assert!((fd - analytic).abs() < 1e-5, "fd={fd}, analytic={analytic}");
        }
    }

    #[test]
    fn feature_space_leverage_has_unit_q_expectation() {
        let (mut sp, meta, env) = make_test_space();
        let sc: Vec<i8> = meta.iter().map(|m| m.sign_constraint).collect();
        let opts = OptimizerOptions {
            beta_multiplier: 0.25,
            sign_constraints: sc,
            ..OptimizerOptions::default()
        };
        let fit = optimize_featured_space(&mut sp, OptimizerKind::Newton, &opts).unwrap();
        let u = UncertaintyModel::from_space(&mut sp, &meta, 2, &fit.lambdas, 0.0).unwrap();
        let sc_train = u.score(&env, true).unwrap();

        sp.set_lambdas(&fit.lambdas).unwrap();
        sp.set_linear_predictor().unwrap();
        sp.set_density().unwrap();
        let q = sp.get_weights();
        let mean_lev: f64 = q.iter().zip(sc_train.leverage.iter()).map(|(&qi, &li)| qi * li).sum();
        assert!((mean_lev - 1.0).abs() < 1e-7, "expected unit leverage mean, got {mean_lev}");
    }

    trait EvalSingleExt {
        fn accumulate_into_ret(&self, pt: &[Vec<f64>], clamp: bool) -> f64;
    }

    impl EvalSingleExt for ExtendedFeatureEval {
        fn accumulate_into_ret(&self, pt: &[Vec<f64>], clamp: bool) -> f64 {
            let mut out = vec![0.0_f64; 1];
            let mut scratch = Vec::new();
            self.accumulate_into_mode(pt, 1.0, &[true], clamp, &mut out, &mut scratch);
            out[0]
        }
    }
}
