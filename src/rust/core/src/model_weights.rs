//! MaxEnt model-informed variable weighting bridge into `xaoa-core`.

use xaoa_core::{AoaConfig, AoaModel};

use crate::feature_gen::ExtendedFeatureMeta;

/// Analytical model-informed predictor importance: population SD of each
/// variable's partial linear predictor over `ref_rows`.
pub fn compute_model_var_weights(
    meta: &[ExtendedFeatureMeta],
    train_env: &[Vec<f64>],
    is_categorical: &[bool],
    lambdas: &[f64],
    ref_rows: &[usize],
) -> Result<(Vec<f64>, Vec<bool>), String> {
    let n_vars = train_env.len();
    if lambdas.len() != meta.len() {
        return Err("lambdas length must equal num_features".to_string());
    }
    let n_ref = ref_rows.len();
    let sub_env: Vec<Vec<f64>> = train_env
        .iter()
        .map(|col| ref_rows.iter().map(|&r| col[r]).collect())
        .collect();
    let valid = vec![true; n_ref];
    let mut scratch = Vec::new();
    let mut raw_sd = vec![0.0_f64; n_vars];
    let mut cat_active = vec![false; n_vars];

    for v in 0..n_vars {
        let mut eta_v = vec![0.0_f64; n_ref];
        for (j, m) in meta.iter().enumerate() {
            let lj = lambdas[j];
            if lj == 0.0 {
                continue;
            }
            if m.var_index == Some(v) {
                m.eval.accumulate_into(&sub_env, lj, &valid, &mut eta_v, &mut scratch);
            } else if let Some((v1, v2, _)) = m.eval.product_affine_params() {
                if v1 == v || v2 == v {
                    m.eval.accumulate_into(&sub_env, 0.5 * lj, &valid, &mut eta_v, &mut scratch);
                }
            } else if let crate::predict::ExtendedFeatureEval::CustomGraph(ref cf) = m.eval
                && cf.var_indices.contains(&v)
            {
                let share = lj / (cf.var_indices.len().max(1) as f64);
                m.eval.accumulate_into(&sub_env, share, &valid, &mut eta_v, &mut scratch);
            }
        }
        let mean = eta_v.iter().sum::<f64>() / (n_ref.max(1) as f64);
        let var = eta_v
            .iter()
            .map(|&z| (z - mean) * (z - mean))
            .sum::<f64>()
            / (n_ref.max(1) as f64);
        let sd = var.sqrt();
        raw_sd[v] = sd;
        if is_categorical[v] && sd > 1e-12 {
            cat_active[v] = true;
        }
    }
    Ok((raw_sd, cat_active))
}

/// Calibrate an `xaoa_core::AoaModel` using MaxEnt's analytical feature weights.
pub fn calibrate_maxent_aoa(
    meta: &[ExtendedFeatureMeta],
    train_env: &[Vec<f64>],
    sample_indices: &[usize],
    is_categorical: &[bool],
    lambdas: &[f64],
    cfg: &AoaConfig,
) -> Result<AoaModel, String> {
    AoaModel::calibrate_with(train_env, sample_indices, is_categorical, cfg, |ref_rows| {
        compute_model_var_weights(meta, train_env, is_categorical, lambdas, ref_rows)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature_gen::{ExtendedFeatureSpec, generate_extended_features};
    use crate::predict::EnvScaleMode;
    use xaoa_core::AoaThresholdMethod;

    #[test]
    fn model_weights_zero_out_unused_noise() {
        let sig: Vec<f64> = (0..40).map(|i| (i as f64) / 39.0).collect();
        let noise: Vec<f64> = (0..40).map(|i| ((i * 7 % 11) as f64) / 10.0).collect();
        let env = vec![sig, noise];
        let spec = ExtendedFeatureSpec {
            types: vec!["linear".to_string()],
            scale_mode: EnvScaleMode::ZScore,
            n_samples: 10,
            ..ExtendedFeatureSpec::default()
        };
        let (_, meta) =
            generate_extended_features(&env, &["sig".to_string(), "noise".to_string()], &spec)
                .unwrap();
        let cfg = AoaConfig {
            weights_mode: "model".to_string(),
            custom_weights: Vec::new(),
            folds: Vec::new(),
            coords_lon: Vec::new(),
            coords_lat: Vec::new(),
            lonlat: false,
            buffer: 0.0,
            k_folds: 4,
            reference_presence: false,
            max_ref: 0,
            threshold_method: AoaThresholdMethod::Iqr,
            threshold_prob: 0.95,
            nt2_prob: 1.0,
            seed: 42,
        };
        let aoa = calibrate_maxent_aoa(&meta, &env, &[30, 31, 35, 39], &[false, false], &[2.0, 0.0], &cfg)
            .unwrap();
        assert_eq!(aoa.weights[1], 0.0);
    }
}
