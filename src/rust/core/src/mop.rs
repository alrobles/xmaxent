//! Model-weighted MESS (`xMESS`) and extended Mobility-Oriented Parity (`xMOP`).

use crate::aoa::{
    AoaConfig, AoaThresholdMethod, resolve_candidate_rows, resolve_folds_for_cand,
};
use crate::linalg::cholesky_factor_spd;
use crate::predict::compute_mess_and_clamp;
use crate::spatial_folds::{stratified_subsample, type7_quantile};

/// Result of model-weighted MESS (`xMESS`) alongside classic equal-weight MESS.
#[derive(Debug, Clone)]
pub struct WeightedMessResult {
    pub mess: Vec<f64>,
    pub mess_equal: Vec<f64>,
    pub n_out: Vec<usize>,
    pub limiting_var: Vec<usize>,
    pub clamp_fraction: Vec<f64>,
}

fn mess_score_sorted(sorted: &[f64], x: f64) -> f64 {
    let min_v = sorted[0];
    let max_v = sorted[sorted.len() - 1];
    let span = max_v - min_v;
    if x < min_v {
        if span > 0.0 {
            100.0 * (x - min_v) / span
        } else {
            -100.0
        }
    } else if x > max_v {
        if span > 0.0 {
            100.0 * (max_v - x) / span
        } else {
            -100.0
        }
    } else {
        let count_le = sorted.partition_point(|&v| v <= x);
        let f = 100.0 * (count_le as f64) / (sorted.len() as f64);
        if f <= 50.0 {
            2.0 * f
        } else {
            2.0 * (100.0 - f)
        }
    }
}

/// Compute classic MESS and model-weighted `xMESS` for out-of-sample `newdata`.
///
/// When `weights` are uniform (or all non-positive), `mess` equals `mess_equal`.
/// Otherwise, out-of-range penalties scale by `w_norm[j] * p` so uninformative
/// variables (`w_j ~ 0`) do not dominate extrapolation alarms, while interior
/// rows report the weighted similarity `sum_j w_norm[j] * s_{ij}`.
pub fn compute_weighted_mess(
    train_cols: &[Vec<f64>],
    newdata: &[Vec<f64>],
    weights: &[f64],
) -> Result<WeightedMessResult, String> {
    let base = compute_mess_and_clamp(train_cols, newdata)?;
    let p = train_cols.len();
    let n_rows = newdata.first().map_or(0, Vec::len);
    if weights.len() != p {
        return Err(format!(
            "weights length ({}) does not match n_vars ({p})",
            weights.len()
        ));
    }
    let mut w_clean: Vec<f64> = weights
        .iter()
        .map(|&w| if w.is_finite() && w > 0.0 { w } else { 0.0 })
        .collect();
    let w_sum: f64 = w_clean.iter().sum();
    if w_sum > 0.0 {
        for w in &mut w_clean {
            *w /= w_sum;
        }
    } else {
        w_clean.fill(1.0 / (p.max(1) as f64));
    }
    let is_uniform = w_clean
        .iter()
        .all(|&w| (w - 1.0 / (p.max(1) as f64)).abs() < 1e-12);
    if is_uniform || n_rows == 0 {
        let mut n_out = vec![0usize; n_rows];
        for (i, &m) in base.mess.iter().enumerate() {
            if m.is_finite() && m < 0.0 {
                n_out[i] = 1;
            }
        }
        // Still compute exact n_out per row if needed
        let sorted_cols = prepare_sorted_cols(train_cols);
        for i in 0..n_rows {
            if !base.mess[i].is_finite() {
                n_out[i] = 0;
                continue;
            }
            n_out[i] = sorted_cols
                .iter()
                .enumerate()
                .filter(|(j, col)| mess_score_sorted(col, newdata[*j][i]) < 0.0)
                .count();
        }
        let lim_var: Vec<usize> = base
            .mod_var
            .iter()
            .map(|&mv| {
                if mv == i32::MIN || mv < 1 {
                    usize::MAX
                } else {
                    (mv as usize) - 1
                }
            })
            .collect();
        return Ok(WeightedMessResult {
            mess: base.mess.clone(),
            mess_equal: base.mess,
            n_out,
            limiting_var: lim_var,
            clamp_fraction: base.clamp_mag,
        });
    }

    let sorted_cols = prepare_sorted_cols(train_cols);
    let mut mess = vec![f64::NAN; n_rows];
    let mut n_out = vec![0usize; n_rows];
    let mut limiting_var = vec![usize::MAX; n_rows];

    for i in 0..n_rows {
        if !base.mess[i].is_finite() {
            continue;
        }
        let mut any_out = false;
        let mut out_cnt = 0usize;
        let mut worst_w = f64::INFINITY;
        let mut worst_j = 0usize;
        let mut weighted_sum = 0.0;
        let mut min_in_w = f64::INFINITY;
        let mut min_in_j = 0usize;

        for (j, col) in sorted_cols.iter().enumerate() {
            let s = mess_score_sorted(col, newdata[j][i]);
            let mult = w_clean[j] * (p as f64);
            if s < 0.0 {
                any_out = true;
                out_cnt += 1;
                let ws = mult * s;
                if ws < worst_w {
                    worst_w = ws;
                    worst_j = j;
                }
            } else {
                weighted_sum += w_clean[j] * s;
                let adj = if w_clean[j] > 0.0 { s / mult } else { f64::INFINITY };
                if adj < min_in_w {
                    min_in_w = adj;
                    min_in_j = j;
                }
            }
        }
        n_out[i] = out_cnt;
        if any_out {
            mess[i] = worst_w;
            limiting_var[i] = worst_j;
        } else {
            mess[i] = weighted_sum;
            limiting_var[i] = min_in_j;
        }
    }

    Ok(WeightedMessResult {
        mess,
        mess_equal: base.mess,
        n_out,
        limiting_var,
        clamp_fraction: base.clamp_mag,
    })
}

fn prepare_sorted_cols(train_cols: &[Vec<f64>]) -> Vec<Vec<f64>> {
    train_cols
        .iter()
        .map(|col| {
            let mut s: Vec<f64> = col.iter().copied().filter(|v| v.is_finite()).collect();
            s.sort_by(f64::total_cmp);
            s
        })
        .collect()
}

/// Distance metric for `xMOP` environmental dissimilarity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MopMetric {
    Euclidean,
    Mahalanobis,
    Weighted,
    #[default]
    WeightedMahalanobis,
}

impl MopMetric {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "euclidean" | "euclid" => Ok(Self::Euclidean),
            "mahalanobis" | "maha" => Ok(Self::Mahalanobis),
            "weighted" | "w_euclidean" => Ok(Self::Weighted),
            "weighted_mahalanobis" | "wmaha" | "lkj_mahalanobis" => Ok(Self::WeightedMahalanobis),
            other => Err(format!("Unknown MOP metric '{other}'")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Euclidean => "euclidean",
            Self::Mahalanobis => "mahalanobis",
            Self::Weighted => "weighted",
            Self::WeightedMahalanobis => "weighted_mahalanobis",
        }
    }

    pub fn uses_mahalanobis(&self) -> bool {
        matches!(self, Self::Mahalanobis | Self::WeightedMahalanobis)
    }

    pub fn uses_weights(&self) -> bool {
        matches!(self, Self::Weighted | Self::WeightedMahalanobis)
    }
}

/// Configuration for calibrating `MopModel`.
#[derive(Debug, Clone)]
pub struct MopConfig {
    pub prop: f64,
    pub metric: MopMetric,
    pub shrinkage: f64,
    pub weights: Vec<f64>,
    pub threshold_method: AoaThresholdMethod,
    pub threshold_prob: f64,
    pub folds: Vec<i32>,
    pub coords_lon: Vec<f64>,
    pub coords_lat: Vec<f64>,
    pub lonlat: bool,
    pub k_folds: usize,
    pub max_ref: usize,
    pub seed: u64,
    pub ref_pres: bool,
}

impl Default for MopConfig {
    fn default() -> Self {
        Self {
            prop: 0.1,
            metric: MopMetric::WeightedMahalanobis,
            shrinkage: 0.05,
            weights: Vec::new(),
            threshold_method: AoaThresholdMethod::Quantile,
            threshold_prob: 0.95,
            folds: Vec::new(),
            coords_lon: Vec::new(),
            coords_lat: Vec::new(),
            lonlat: true,
            k_folds: 5,
            max_ref: 2000,
            seed: 42,
            ref_pres: false,
        }
    }
}

/// Calibrated `xMOP` environmental reference model.
#[derive(Debug, Clone)]
pub struct MopModel {
    pub n_vars: usize,
    pub prop: f64,
    pub metric: MopMetric,
    pub shrinkage: f64,
    pub means: Vec<f64>,
    pub sds: Vec<f64>,
    pub eff_weights: Vec<f64>,
    pub cholesky_l: Vec<f64>,
    pub ref_z: Vec<f64>,
    pub ref_min: Vec<f64>,
    pub ref_max: Vec<f64>,
    pub ref_folds: Vec<i32>,
    pub di_calib: Vec<f64>,
    pub mean_cv_dist: f64,
    pub threshold: f64,
    pub threshold_method: AoaThresholdMethod,
}

/// Per-row `xMOP` and classic MOP diagnostics.
#[derive(Debug, Clone)]
pub struct MopScoreResult {
    pub mop_dist: Vec<f64>,
    pub mop_di: Vec<f64>,
    pub mop_aoa: Vec<bool>,
    pub mop_rescaled: Vec<f64>,
    pub mop_simple: Vec<i32>,
    pub n_vars_out: Vec<i32>,
    pub out_flags: Vec<i8>,
}

fn forward_solve_lower(l: &[f64], p: usize, b: &[f64], out: &mut [f64]) {
    for i in 0..p {
        let mut s = b[i];
        for j in 0..i {
            // cholesky_factor_spd returns column-major L: L_{i, j} = l[j * p + i]
            s -= l[j * p + i] * out[j];
        }
        let diag = l[i * p + i];
        out[i] = if diag > 1e-12 { s / diag } else { 0.0 };
    }
}

fn mean_smallest_k(dists: &mut [f64], k: usize) -> f64 {
    if dists.is_empty() {
        return 0.0;
    }
    let k_eff = k.clamp(1, dists.len());
    dists.select_nth_unstable_by(k_eff - 1, f64::total_cmp);
    dists[..k_eff].iter().sum::<f64>() / (k_eff as f64)
}

fn compute_shrunk_corr_cholesky(
    env_cols: &[Vec<f64>],
    rows: &[usize],
    means: &[f64],
    sds: &[f64],
    shrinkage: f64,
) -> Result<Vec<f64>, String> {
    let p = env_cols.len();
    let n = rows.len() as f64;
    let mut corr = vec![0.0_f64; p * p];
    let gamma = shrinkage.clamp(0.0, 1.0);
    for a in 0..p {
        corr[a * p + a] = 1.0;
        for b in (a + 1)..p {
            let mut sum = 0.0;
            for &r in rows {
                let za = (env_cols[a][r] - means[a]) / sds[a];
                let zb = (env_cols[b][r] - means[b]) / sds[b];
                sum += za * zb;
            }
            let r_ab = (1.0 - gamma) * (sum / n).clamp(-0.999, 0.999);
            corr[a * p + b] = r_ab;
            corr[b * p + a] = r_ab;
        }
    }
    // Ensure strict PD even if gamma == 0 on rank-deficient inputs
    for d in 0..p {
        corr[d * p + d] = corr[d * p + d].max(1.0) + 1e-9;
    }
    cholesky_factor_spd(&corr, p)
}

impl MopModel {
    /// Fit and Spatial-CV calibrate an `xMOP` model from training covariates.
    pub fn fit(
        env_cols: &[Vec<f64>],
        sample_indices: &[usize],
        cfg: &MopConfig,
    ) -> Result<Self, String> {
        let p = env_cols.len();
        if p == 0 {
            return Err("env_cols cannot be empty".to_string());
        }
        if !(cfg.prop.is_finite() && cfg.prop > 0.0 && cfg.prop <= 1.0) {
            return Err("prop must be in (0, 1]".to_string());
        }
        let n_pts = env_cols[0].len();
        if env_cols.iter().any(|c| c.len() != n_pts) {
            return Err("All env_cols must have equal length".to_string());
        }
        let cand = resolve_candidate_rows(n_pts, sample_indices, cfg.ref_pres)?;
        let aoa_cfg = AoaConfig {
            weights_mode: "equal".to_string(),
            custom_weights: Vec::new(),
            folds: cfg.folds.clone(),
            coords_lon: cfg.coords_lon.clone(),
            coords_lat: cfg.coords_lat.clone(),
            lonlat: cfg.lonlat,
            buffer: 0.0,
            k_folds: cfg.k_folds,
            reference_presence: cfg.ref_pres,
            max_ref: cfg.max_ref,
            threshold_method: cfg.threshold_method,
            threshold_prob: cfg.threshold_prob,
            nt2_prob: 0.95,
            seed: cfg.seed,
        };
        let (folds_c, _, _) = resolve_folds_for_cand(&cand, n_pts, &aoa_cfg)?;
        let sub_idx = if cfg.max_ref > 0 && cand.len() > cfg.max_ref {
            stratified_subsample(&cand, &folds_c, cfg.max_ref, cfg.seed)
        } else {
            (0..cand.len()).collect()
        };
        let cand_sub: Vec<usize> = sub_idx.iter().map(|&i| cand[i]).collect();
        let ref_folds: Vec<i32> = sub_idx.iter().map(|&i| folds_c[i]).collect();
        let n_ref = cand_sub.len();

        let mut means = vec![0.0; p];
        let mut sds = vec![1.0; p];
        let mut ref_min = vec![f64::INFINITY; p];
        let mut ref_max = vec![f64::NEG_INFINITY; p];
        for j in 0..p {
            let mut sum = 0.0;
            for &r in &cand_sub {
                let v = env_cols[j][r];
                if !v.is_finite() {
                    return Err(format!("Non-finite training value in variable {j}"));
                }
                sum += v;
                ref_min[j] = ref_min[j].min(v);
                ref_max[j] = ref_max[j].max(v);
            }
            let mu = sum / (n_ref as f64);
            let var = cand_sub
                .iter()
                .map(|&r| {
                    let d = env_cols[j][r] - mu;
                    d * d
                })
                .sum::<f64>()
                / (n_ref as f64);
            means[j] = mu;
            let sd = var.sqrt();
            sds[j] = if sd > 1e-12 { sd } else { 1.0 };
        }

        let eff_weights = if cfg.metric.uses_weights() {
            if cfg.weights.len() != p {
                return Err(format!(
                    "weights length ({}) does not match n_vars ({p})",
                    cfg.weights.len()
                ));
            }
            let clean: Vec<f64> = cfg
                .weights
                .iter()
                .map(|&w| if w.is_finite() && w >= 0.0 { w } else { 0.0 })
                .collect();
            let mean_w = clean.iter().sum::<f64>() / (p as f64);
            if mean_w > 0.0 {
                clean.into_iter().map(|w| w / mean_w).collect()
            } else {
                vec![1.0; p]
            }
        } else {
            vec![1.0; p]
        };

        let cholesky_l = if cfg.metric.uses_mahalanobis() {
            compute_shrunk_corr_cholesky(env_cols, &cand_sub, &means, &sds, cfg.shrinkage)?
        } else {
            Vec::new()
        };

        let mut ref_z = vec![0.0_f64; n_ref * p];
        let mut tmp = vec![0.0_f64; p];
        for (ri, &r) in cand_sub.iter().enumerate() {
            for j in 0..p {
                tmp[j] = eff_weights[j] * ((env_cols[j][r] - means[j]) / sds[j]);
            }
            let dst = &mut ref_z[ri * p..(ri + 1) * p];
            if cfg.metric.uses_mahalanobis() {
                forward_solve_lower(&cholesky_l, p, &tmp, dst);
            } else {
                dst.copy_from_slice(&tmp);
            }
        }

        // Spatial-CV leave-fold-out p%-nearest distance calibration
        let mut cv_dists = Vec::with_capacity(n_ref);
        let mut buf = Vec::with_capacity(n_ref);
        for i in 0..n_ref {
            let fi = ref_folds[i];
            let zi = &ref_z[i * p..(i + 1) * p];
            buf.clear();
            for r in 0..n_ref {
                if r != i && ref_folds[r] != fi {
                    let zr = &ref_z[r * p..(r + 1) * p];
                    let d2: f64 = zi.iter().zip(zr).map(|(a, b)| (a - b) * (a - b)).sum();
                    buf.push(d2.sqrt());
                }
            }
            if buf.is_empty() {
                for r in 0..n_ref {
                    if r != i {
                        let zr = &ref_z[r * p..(r + 1) * p];
                        let d2: f64 = zi.iter().zip(zr).map(|(a, b)| (a - b) * (a - b)).sum();
                        buf.push(d2.sqrt());
                    }
                }
            }
            let k_top = ((cfg.prop * (buf.len() as f64)).ceil() as usize).clamp(1, buf.len());
            cv_dists.push(mean_smallest_k(&mut buf, k_top));
        }

        let mean_cv_dist = (cv_dists.iter().sum::<f64>() / (cv_dists.len() as f64)).max(1e-12);
        let di_calib: Vec<f64> = cv_dists.iter().map(|&d| d / mean_cv_dist).collect();
        let mut sorted_di = di_calib.clone();
        sorted_di.sort_by(f64::total_cmp);
        let threshold = match cfg.threshold_method {
            AoaThresholdMethod::Quantile => type7_quantile(&sorted_di, cfg.threshold_prob),
            AoaThresholdMethod::Iqr => {
                let q25 = type7_quantile(&sorted_di, 0.25);
                let q75 = type7_quantile(&sorted_di, 0.75);
                q75 + 1.5 * (q75 - q25)
            }
            AoaThresholdMethod::MaxInlier => {
                let q25 = type7_quantile(&sorted_di, 0.25);
                let q75 = type7_quantile(&sorted_di, 0.75);
                let upper = q75 + 1.5 * (q75 - q25);
                sorted_di
                    .iter()
                    .copied()
                    .filter(|&v| v <= upper)
                    .fold(0.0_f64, f64::max)
            }
        };

        Ok(Self {
            n_vars: p,
            prop: cfg.prop,
            metric: cfg.metric,
            shrinkage: cfg.shrinkage,
            means,
            sds,
            eff_weights,
            cholesky_l,
            ref_z,
            ref_min,
            ref_max,
            ref_folds,
            di_calib,
            mean_cv_dist,
            threshold,
            threshold_method: cfg.threshold_method,
        })
    }

    /// Score out-of-sample rows against this calibrated `MopModel`.
    pub fn score(&self, newdata: &[Vec<f64>]) -> Result<MopScoreResult, String> {
        let p = self.n_vars;
        if newdata.len() != p {
            return Err(format!(
                "newdata has {} variables, expected {p}",
                newdata.len()
            ));
        }
        let n_new = newdata.first().map_or(0, Vec::len);
        if newdata.iter().any(|c| c.len() != n_new) {
            return Err("All newdata columns must have equal length".to_string());
        }
        let n_ref = self.ref_z.len() / p;
        let k_top = ((self.prop * (n_ref as f64)).ceil() as usize).clamp(1, n_ref);

        let mut mop_dist = vec![f64::NAN; n_new];
        let mut mop_di = vec![f64::NAN; n_new];
        let mut mop_aoa = vec![false; n_new];
        let mut mop_rescaled = vec![f64::NAN; n_new];
        let mut mop_simple = vec![0_i32; n_new];
        let mut n_vars_out = vec![0_i32; n_new];
        let mut out_flags = vec![0_i8; n_new * p];

        let mut raw_z = vec![0.0_f64; p];
        let mut whitened = vec![0.0_f64; p];
        let mut buf = vec![0.0_f64; n_ref];
        let mut max_valid_dist = 0.0_f64;

        for i in 0..n_new {
            if !newdata.iter().all(|c| c[i].is_finite()) {
                continue;
            }
            let mut out_cnt = 0_i32;
            for j in 0..p {
                let x = newdata[j][i];
                if x < self.ref_min[j] {
                    out_flags[i * p + j] = -1;
                    out_cnt += 1;
                } else if x > self.ref_max[j] {
                    out_flags[i * p + j] = 1;
                    out_cnt += 1;
                }
                raw_z[j] = self.eff_weights[j] * ((x - self.means[j]) / self.sds[j]);
            }
            n_vars_out[i] = out_cnt;
            mop_simple[i] = i32::from(out_cnt > 0);

            let u: &[f64] = if self.metric.uses_mahalanobis() {
                forward_solve_lower(&self.cholesky_l, p, &raw_z, &mut whitened);
                &whitened
            } else {
                &raw_z
            };

            for r in 0..n_ref {
                let zr = &self.ref_z[r * p..(r + 1) * p];
                let d2: f64 = u.iter().zip(zr).map(|(a, b)| (a - b) * (a - b)).sum();
                buf[r] = d2.sqrt();
            }
            let d = mean_smallest_k(&mut buf, k_top);
            mop_dist[i] = d;
            max_valid_dist = max_valid_dist.max(d);
            let di = d / self.mean_cv_dist;
            mop_di[i] = di;
            mop_aoa[i] = di <= self.threshold;
        }

        if max_valid_dist > 0.0 {
            for i in 0..n_new {
                if mop_dist[i].is_finite() {
                    mop_rescaled[i] = (1.0 - mop_dist[i] / max_valid_dist).clamp(0.0, 1.0);
                }
            }
        } else {
            for i in 0..n_new {
                if mop_dist[i].is_finite() {
                    mop_rescaled[i] = 1.0;
                }
            }
        }

        Ok(MopScoreResult {
            mop_dist,
            mop_di,
            mop_aoa,
            mop_rescaled,
            mop_simple,
            n_vars_out,
            out_flags,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_mess_suppresses_zero_weight_noise_and_matches_classic() {
        let train = vec![
            vec![0.0, 0.25, 0.5, 0.75, 1.0],
            vec![0.0, 0.25, 0.5, 0.75, 1.0],
        ];
        // Second variable far outside [0, 1], first inside at 0.5
        let newd = vec![vec![0.5], vec![3.0]];
        let eq = compute_weighted_mess(&train, &newd, &[1.0, 1.0]).unwrap();
        assert!((eq.mess[0] - (-200.0)).abs() < 1e-9);
        assert!((eq.mess_equal[0] - (-200.0)).abs() < 1e-9);

        let w0 = compute_weighted_mess(&train, &newd, &[1.0, 0.0]).unwrap();
        assert!(w0.mess[0] >= 0.0);
        assert!((w0.mess_equal[0] - (-200.0)).abs() < 1e-9);
    }

    #[test]
    fn xmop_mahalanobis_detects_off_diagonal_correlation_break() {
        // Training data strongly correlated: x2 = x1 + tiny jitter
        let n = 40;
        let x1: Vec<f64> = (0..n).map(|i| (i as f64) / ((n - 1) as f64)).collect();
        let x2: Vec<f64> = x1
            .iter()
            .enumerate()
            .map(|(i, &v)| v + if i % 2 == 0 { 0.02 } else { -0.02 })
            .collect();
        let env = vec![x1, x2];
        let idx: Vec<usize> = (0..n).collect();

        let cfg_maha = MopConfig {
            prop: 0.15,
            metric: MopMetric::Mahalanobis,
            shrinkage: 0.05,
            k_folds: 4,
            ..Default::default()
        };
        let maha = MopModel::fit(&env, &idx, &cfg_maha).unwrap();

        let cfg_eucl = MopConfig {
            metric: MopMetric::Euclidean,
            ..cfg_maha
        };
        let eucl = MopModel::fit(&env, &idx, &cfg_eucl).unwrap();

        // Point inside marginal [0, 1] x [0, 1] but breaking x1 ~ x2 correlation: (0.1, 0.9)
        let test_pt = vec![vec![0.1], vec![0.9]];
        let s_maha = maha.score(&test_pt).unwrap();
        let s_eucl = eucl.score(&test_pt).unwrap();

        assert_eq!(s_maha.n_vars_out[0], 0);
        assert!(!s_maha.mop_aoa[0], "Mahalanobis xMOP must flag off-diagonal break");
        assert!(s_maha.mop_di[0] > s_eucl.mop_di[0] * 1.5);
    }
}
