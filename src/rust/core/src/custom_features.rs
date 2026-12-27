//! Compiled differentiable custom features backed by `xgrad_core::graph::CompiledGraph`
//! and exact first-order `Dual<f64, 1>` sensitivities.

use std::sync::{Arc, RwLock};

use maxentrust::Feature;
use xgrad_core::Dual;
use xgrad_core::graph::CompiledGraph;

use crate::feature_gen::ExtendedFeatureMeta;
use crate::predict::{EnvScaleMode, ExtendedFeatureEval, mean_and_pop_sd};

/// Return type of [`CustomGraphFeature::eval_raw_and_grads`]:
/// `(values, d_vars_colmajor, d_params_colmajor)`.
pub type CustomEvalGrads = (Vec<f64>, Vec<f64>, Vec<f64>);
/// according to the training `EnvScaleMode`.
#[derive(Debug, Clone)]
pub struct CustomGraphFeature {
    pub graph: Arc<CompiledGraph>,
    pub theta: Vec<f64>,
    pub var_indices: Vec<usize>,
    pub var_bounds: Vec<(f64, f64)>,
    pub offset: f64,
    pub scale: f64,
    pub name: String,
    pub sign_constraint: i8,
}

fn sorted_quantile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = p * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

impl CustomGraphFeature {
    /// Compile a format-1 IR graph, evaluate on `train_env`, standardize by
    /// `scale_mode`, and return `(Feature, ExtendedFeatureMeta)`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_ir_and_train(
        op: &[i32],
        a: &[i32],
        b: &[i32],
        c: &[i32],
        consts: &[f64],
        theta: Vec<f64>,
        var_indices: Vec<usize>,
        train_env: &[Vec<f64>],
        var_mins: &[f64],
        var_maxs: &[f64],
        scale_mode: EnvScaleMode,
        name: String,
        sign_constraint: i8,
    ) -> Result<(Arc<RwLock<Feature>>, ExtendedFeatureMeta), String> {
        let nv = var_indices.len();
        if nv == 0 {
            return Err("custom feature must depend on at least one variable".to_string());
        }
        for &vi in &var_indices {
            if vi >= train_env.len() {
                return Err(format!("custom feature variable index {vi} out of bounds"));
            }
        }
        let graph = Arc::new(
            CompiledGraph::from_ir(op, a, b, c, consts, theta.len(), nv)
                .map_err(|e| format!("xgrad IR compile error: {e:?}"))?,
        );
        let n_pts = train_env[0].len();
        let mut raw_vals = vec![0.0; n_pts];
        let mut x_row = vec![0.0; nv];
        for (i, y) in raw_vals.iter_mut().enumerate() {
            for (k, &vi) in var_indices.iter().enumerate() {
                x_row[k] = train_env[vi][i];
            }
            let val = graph.eval(&theta, &x_row);
            if !val.is_finite() {
                return Err(format!(
                    "custom feature '{name}' produced non-finite value at training row {i}"
                ));
            }
            *y = val;
        }

        let (offset, scale) = match scale_mode {
            EnvScaleMode::Maxent => {
                let mn = raw_vals.iter().copied().fold(f64::INFINITY, f64::min);
                let mx = raw_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                (mn, (mx - mn).max(1e-15))
            }
            EnvScaleMode::ZScore => mean_and_pop_sd(&raw_vals),
            EnvScaleMode::Center => {
                let mean = raw_vals.iter().sum::<f64>() / (n_pts.max(1) as f64);
                let max_abs = raw_vals
                    .iter()
                    .fold(0.0_f64, |acc, &v| acc.max((v - mean).abs()));
                (mean, if max_abs > 1e-15 { max_abs } else { 1.0 })
            }
            EnvScaleMode::Robust => {
                let mut s = raw_vals.clone();
                s.sort_by(f64::total_cmp);
                let med = sorted_quantile(&s, 0.5);
                let q25 = sorted_quantile(&s, 0.25);
                let q75 = sorted_quantile(&s, 0.75);
                let iqr_sd = (q75 - q25) / 1.348_979_500_392_163_4;
                (
                    med,
                    if iqr_sd > 1e-15 {
                        iqr_sd
                    } else {
                        mean_and_pop_sd(&raw_vals).1
                    },
                )
            }
        };

        let scaled_col: Vec<f64> = raw_vals.iter().map(|&v| (v - offset) / scale).collect();
        let var_bounds: Vec<(f64, f64)> = var_indices
            .iter()
            .map(|&vi| (var_mins[vi], var_maxs[vi]))
            .collect();
        let primary_vi = if nv == 1 { Some(var_indices[0]) } else { None };
        let mut feat = Feature::new_linear(Arc::new(scaled_col), &name, 0.0, 1.0);
        feat.set_var_index(primary_vi);

        let cf = Arc::new(Self {
            graph,
            theta,
            var_indices,
            var_bounds,
            offset,
            scale,
            name: name.clone(),
            sign_constraint,
        });
        let meta = ExtendedFeatureMeta {
            name,
            kind: "custom_xgrad".to_string(),
            var_index: primary_vi,
            sign_constraint,
            requires_group: false,
            eval: ExtendedFeatureEval::CustomGraph(cf),
        };
        Ok((Arc::new(RwLock::new(feat)), meta))
    }

    pub(crate) fn accumulate_into_mode(
        &self,
        newdata: &[Vec<f64>],
        lam: f64,
        valid: &[bool],
        clamp: bool,
        lp: &mut [f64],
    ) {
        let nv = self.var_indices.len();
        let mut x_row = vec![0.0; nv];
        for (i, lp_i) in lp.iter_mut().enumerate() {
            if !valid[i] {
                continue;
            }
            for k in 0..nv {
                let raw = newdata[self.var_indices[k]][i];
                let (lo, hi) = self.var_bounds[k];
                x_row[k] = if clamp { raw.clamp(lo, hi) } else { raw };
            }
            let y = self.graph.eval(&self.theta, &x_row);
            if y.is_finite() {
                *lp_i += lam * ((y - self.offset) / self.scale);
            }
        }
    }

    /// Evaluate unscaled feature values and exact `Dual<f64, 1>` partial
    /// derivatives w.r.t. `vars` (and `params`) on `env_cols`.
    pub fn eval_raw_and_grads(
        op: &[i32],
        a: &[i32],
        b: &[i32],
        c: &[i32],
        consts: &[f64],
        theta: &[f64],
        env_cols: &[Vec<f64>],
    ) -> Result<CustomEvalGrads, String> {
        let nv = env_cols.len();
        let np = theta.len();
        let n_pts = env_cols.first().map_or(0, Vec::len);
        let graph = CompiledGraph::from_ir(op, a, b, c, consts, np, nv)
            .map_err(|e| format!("xgrad IR compile error: {e:?}"))?;

        let mut vals = Vec::with_capacity(n_pts);
        let mut d_vars = vec![0.0; n_pts * nv];
        let mut d_params = vec![0.0; n_pts * np];

        let theta_cst: Vec<Dual<f64, 1>> = theta.iter().map(|&t| Dual::cst(t)).collect();
        let mut theta_dual = theta_cst.clone();
        let mut x_dual = vec![Dual::cst(0.0); nv];

        for i in 0..n_pts {
            for k in 0..nv {
                x_dual[k] = Dual::cst(env_cols[k][i]);
            }
            let mut val_i = 0.0;
            for k in 0..nv {
                x_dual[k] = Dual::var(env_cols[k][i], 0);
                let out = graph.eval_generic(&theta_cst, &x_dual);
                val_i = out.v;
                d_vars[k * n_pts + i] = out.d[0];
                x_dual[k] = Dual::cst(env_cols[k][i]);
            }
            if nv == 0 {
                val_i = graph.eval(theta, &[]);
            }
            vals.push(val_i);
            for p in 0..np {
                theta_dual[p] = Dual::var(theta[p], 0);
                let out = graph.eval_generic(&theta_dual, &x_dual);
                d_params[p * n_pts + i] = out.d[0];
                theta_dual[p] = Dual::cst(theta[p]);
            }
        }
        Ok((vals, d_vars, d_params))
    }
}
