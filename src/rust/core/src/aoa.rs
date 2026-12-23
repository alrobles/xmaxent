//! Meyer & Pebesma (2021) Area of Applicability (AOA), Local Point Density
//! (LPD; Schumacher et al. 2024), and ExDet NT1/NT2 combinatorial novelty
//! (Mesgaran et al. 2014).

use crate::feature_gen::ExtendedFeatureMeta;
use crate::linalg::{cholesky_factor_spd, cholesky_forward_norm_sq};
use crate::spatial_folds::{
    SplitMix64, compute_spatial_folds, spatial_dist, stratified_subsample, type7_quantile,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AoaThresholdMethod {
    Iqr,
    MaxInlier,
    Quantile,
}

impl AoaThresholdMethod {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "iqr" => Ok(Self::Iqr),
            "max_inlier" => Ok(Self::MaxInlier),
            "quantile" => Ok(Self::Quantile),
            other => Err(format!("Unknown AOA threshold_method '{other}'")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AoaConfig {
    pub weights_mode: String,
    pub custom_weights: Vec<f64>,
    pub folds: Vec<i32>,
    pub coords_lon: Vec<f64>,
    pub coords_lat: Vec<f64>,
    pub lonlat: bool,
    pub buffer: f64,
    pub k_folds: usize,
    pub reference_presence: bool,
    pub max_ref: usize,
    pub threshold_method: AoaThresholdMethod,
    pub threshold_prob: f64,
    pub nt2_prob: f64,
    pub seed: u64,
}

#[derive(Debug, Clone)]
pub struct AoaModel {
    pub n_vars: usize,
    pub is_categorical: Vec<bool>,
    pub weights: Vec<f64>,
    pub active_cont_vars: Vec<usize>,
    pub active_cat_vars: Vec<usize>,
    pub cat_levels: Vec<Vec<f64>>,
    pub means: Vec<f64>,
    pub sds: Vec<f64>,
    pub mins: Vec<f64>,
    pub spans: Vec<f64>,
    pub chol_l: Vec<f64>,
    pub mahal_ref_sq: f64,
    pub ref_weighted: Vec<f64>,
    pub ref_orig_indices: Vec<i32>,
    pub ref_folds: Vec<i32>,
    pub di_train: Vec<f64>,
    pub d_bar: f64,
    pub threshold: f64,
    pub max_lpd: usize,
}

#[derive(Debug, Clone)]
pub struct AoaScoreResult {
    pub di: Vec<f64>,
    pub aoa_int: Vec<i32>,
    pub lpd: Vec<i32>,
    pub rel_lpd: Vec<f64>,
    pub nt1: Vec<f64>,
    pub nt2: Vec<f64>,
    pub regime_code: Vec<i32>,
    pub nearest_idx: Vec<i32>,
    pub most_dissimilar_var: Vec<i32>,
}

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
            }
        }
        let mean = eta_v.iter().sum::<f64>() / (n_ref.max(1) as f64);
        let var = eta_v.iter().map(|&z| (z - mean) * (z - mean)).sum::<f64>() / (n_ref.max(1) as f64);
        let sd = var.sqrt();
        raw_sd[v] = sd;
        if is_categorical[v] && sd > 1e-12 {
            cat_active[v] = true;
        }
    }
    Ok((raw_sd, cat_active))
}

pub(crate) fn resolve_candidate_rows(n_pts: usize, sample_indices: &[usize], ref_pres: bool) -> Result<Vec<usize>, String> {
    let cand = if ref_pres {
        let mut u = sample_indices.to_vec();
        u.sort_unstable();
        u.dedup();
        u
    } else {
        (0..n_pts).collect()
    };
    if cand.len() < 4 {
        return Err(format!("AOA calibration requires >= 4 reference rows (got {})", cand.len()));
    }
    Ok(cand)
}

pub(crate) fn resolve_folds_for_cand(
    cand: &[usize],
    n_pts: usize,
    cfg: &AoaConfig,
) -> Result<(Vec<i32>, Vec<f64>, Vec<f64>), String> {
    let has_coords = !cfg.coords_lon.is_empty();
    if has_coords && (cfg.coords_lon.len() != n_pts || cfg.coords_lat.len() != n_pts) {
        return Err("coords length must match nrow(env) of space".to_string());
    }
    let lon_c: Vec<f64> = if has_coords { cand.iter().map(|&i| cfg.coords_lon[i]).collect() } else { Vec::new() };
    let lat_c: Vec<f64> = if has_coords { cand.iter().map(|&i| cfg.coords_lat[i]).collect() } else { Vec::new() };

    let mut folds = if !cfg.folds.is_empty() {
        if cfg.folds.len() == n_pts {
            cand.iter().map(|&i| cfg.folds[i]).collect()
        } else if cfg.folds.len() == cand.len() {
            cfg.folds.clone()
        } else {
            return Err("folds length must match space num_points or reference size".to_string());
        }
    } else if has_coords {
        let k = cfg.k_folds.max(2).min(cand.len());
        compute_spatial_folds(&lon_c, &lat_c, cfg.lonlat, k, cfg.seed)
            .unwrap_or_else(|_| (0..cand.len()).map(|i| ((i % k) + 1) as i32).collect())
    } else {
        let k = cfg.k_folds.max(2).min(cand.len());
        (0..cand.len()).map(|i| ((i % k) + 1) as i32).collect()
    };

    let mut uniq = folds.clone();
    uniq.sort_unstable();
    uniq.dedup();
    if uniq.len() < 2 {
        let k = cfg.k_folds.max(2).min(cand.len());
        folds = if has_coords {
            compute_spatial_folds(&lon_c, &lat_c, cfg.lonlat, k, cfg.seed)
                .unwrap_or_else(|_| (0..cand.len()).map(|i| ((i % k) + 1) as i32).collect())
        } else {
            (0..cand.len()).map(|i| ((i % k) + 1) as i32).collect()
        };
    }
    Ok((folds, lon_c, lat_c))
}

impl AoaModel {
    pub fn calibrate(
        meta: &[ExtendedFeatureMeta],
        train_env: &[Vec<f64>],
        sample_indices: &[usize],
        is_categorical: &[bool],
        lambdas: &[f64],
        cfg: &AoaConfig,
    ) -> Result<Self, String> {
        let n_vars = train_env.len();
        let n_pts = train_env.first().map_or(0, Vec::len);
        if n_vars == 0 || n_pts == 0 || is_categorical.len() != n_vars {
            return Err("Invalid training environment for AOA".to_string());
        }
        let cand = resolve_candidate_rows(n_pts, sample_indices, cfg.reference_presence)?;
        let (cand_folds, lon_c, lat_c) = resolve_folds_for_cand(&cand, n_pts, cfg)?;
        let sub_pos = stratified_subsample(&cand, &cand_folds, cfg.max_ref, cfg.seed);
        let n_ref = sub_pos.len();
        let ref_rows: Vec<usize> = sub_pos.iter().map(|&p| cand[p]).collect();
        let ref_orig_indices: Vec<i32> = ref_rows.iter().map(|&r| (r + 1) as i32).collect();
        let ref_folds: Vec<i32> = sub_pos.iter().map(|&p| cand_folds[p]).collect();

        let (mut w, cat_act) = match cfg.weights_mode.as_str() {
            "equal" => (
                is_categorical.iter().map(|&c| if c { 0.0 } else { 1.0 }).collect(),
                is_categorical.to_vec(),
            ),
            "custom" => {
                if cfg.custom_weights.len() != n_vars || cfg.custom_weights.iter().any(|v| !v.is_finite()) {
                    return Err("custom weights must be finite and match ncol(env)".to_string());
                }
                let w_c: Vec<f64> = (0..n_vars)
                    .map(|v| if is_categorical[v] { 0.0 } else { cfg.custom_weights[v].abs() })
                    .collect();
                let c_act: Vec<bool> = (0..n_vars)
                    .map(|v| is_categorical[v] && cfg.custom_weights[v].abs() > 0.0)
                    .collect();
                if is_categorical.iter().any(|&c| !c) && w_c.iter().all(|&v| v <= 1e-15) {
                    return Err("Continuous feature weights must not all be zero".to_string());
                }
                (w_c, c_act)
            }
            _ => {
                let (mut sd_w, mut c_act) = compute_model_var_weights(meta, train_env, is_categorical, lambdas, &ref_rows)?;
                for v in 0..n_vars {
                    if is_categorical[v] {
                        sd_w[v] = 0.0;
                    }
                }
                if sd_w.iter().all(|&v| v <= 1e-15) && !c_act.iter().any(|&b| b) {
                    sd_w = is_categorical.iter().map(|&c| if c { 0.0 } else { 1.0 }).collect();
                    c_act = is_categorical.to_vec();
                }
                (sd_w, c_act)
            }
        };

        let active_cont_vars: Vec<usize> = (0..n_vars).filter(|&v| !is_categorical[v] && w[v] > 1e-15).collect();
        let active_cat_vars: Vec<usize> = (0..n_vars).filter(|&v| cat_act[v]).collect();
        if !active_cont_vars.is_empty() {
            let mean_w = active_cont_vars.iter().map(|&v| w[v]).sum::<f64>() / (active_cont_vars.len() as f64);
            for &v in &active_cont_vars {
                w[v] /= mean_w;
            }
        }

        let cat_levels: Vec<Vec<f64>> = active_cat_vars
            .iter()
            .map(|&v| {
                let mut lv: Vec<f64> = ref_rows.iter().map(|&r| train_env[v][r]).collect();
                lv.sort_by(f64::total_cmp);
                lv.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
                lv
            })
            .collect();

        let k_act = active_cont_vars.len();
        let mut means = vec![0.0_f64; k_act];
        let mut sds = vec![1.0_f64; k_act];
        let mut mins = vec![0.0_f64; k_act];
        let mut spans = vec![1.0_f64; k_act];
        let mut ref_unweighted = vec![0.0_f64; n_ref * k_act];
        let mut ref_weighted = vec![0.0_f64; n_ref * k_act];

        for (a, &v) in active_cont_vars.iter().enumerate() {
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            let mut sum = 0.0_f64;
            for &r in &ref_rows {
                let val = train_env[v][r];
                mn = mn.min(val);
                mx = mx.max(val);
                sum += val;
            }
            let mu = sum / (n_ref as f64);
            let var = ref_rows.iter().map(|&r| (train_env[v][r] - mu).powi(2)).sum::<f64>()
                / ((n_ref - 1).max(1) as f64);
            let sd = if var.sqrt() > 1e-12 { var.sqrt() } else { 1.0 };
            means[a] = mu;
            sds[a] = sd;
            mins[a] = mn;
            spans[a] = if (mx - mn) > 1e-12 { mx - mn } else { 1.0 };
            for (i, &r) in ref_rows.iter().enumerate() {
                let z = (train_env[v][r] - mu) / sd;
                ref_unweighted[i * k_act + a] = z;
                ref_weighted[i * k_act + a] = w[v] * z;
            }
        }

        let (chol_l, mahal_ref_sq) = if k_act > 0 {
            let mut cov = vec![0.0_f64; k_act * k_act];
            let denom = (n_ref - 1).max(1) as f64;
            for i in 0..n_ref {
                let zi = &ref_unweighted[i * k_act..(i + 1) * k_act];
                for b in 0..k_act {
                    for a in b..k_act {
                        cov[b * k_act + a] += zi[a] * zi[b];
                    }
                }
            }
            for b in 0..k_act {
                for a in b..k_act {
                    let val = cov[b * k_act + a] / denom;
                    cov[b * k_act + a] = val;
                    cov[a * k_act + b] = val;
                }
                cov[b * k_act + b] += 1e-8;
            }
            let l = cholesky_factor_spd(&cov, k_act)?;
            let mut d2s: Vec<f64> = (0..n_ref)
                .map(|i| cholesky_forward_norm_sq(&l, &ref_unweighted[i * k_act..(i + 1) * k_act], k_act))
                .collect();
            d2s.sort_by(f64::total_cmp);
            (l, type7_quantile(&d2s, cfg.nt2_prob.clamp(0.5, 1.0)).max(1e-12))
        } else {
            (Vec::new(), 1.0)
        };

        let d_bar = if k_act == 0 {
            1.0
        } else if n_ref <= 2000 {
            let mut sum = 0.0_f64;
            let mut cnt = 0usize;
            for i in 0..n_ref {
                let xi = &ref_weighted[i * k_act..(i + 1) * k_act];
                for j in (i + 1)..n_ref {
                    let xj = &ref_weighted[j * k_act..(j + 1) * k_act];
                    sum += (0..k_act).map(|a| (xi[a] - xj[a]).powi(2)).sum::<f64>().sqrt();
                    cnt += 1;
                }
            }
            let avg = sum / (cnt.max(1) as f64);
            if avg > 1e-15 { avg } else { 1.0 }
        } else {
            let mut rng = SplitMix64(cfg.seed ^ 0x5555_aaaa);
            let mut sum = 0.0_f64;
            for _ in 0..6000 {
                let i = rng.gen_range(n_ref);
                let j = (i + 1 + rng.gen_range(n_ref - 1)) % n_ref;
                let xi = &ref_weighted[i * k_act..(i + 1) * k_act];
                let xj = &ref_weighted[j * k_act..(j + 1) * k_act];
                sum += (0..k_act).map(|a| (xi[a] - xj[a]).powi(2)).sum::<f64>().sqrt();
            }
            let avg = sum / 6000.0;
            if avg > 1e-15 { avg } else { 1.0 }
        };

        let use_buf = cfg.buffer > 0.0 && !lon_c.is_empty();
        let mut di_train = vec![0.0_f64; n_ref];
        if k_act > 0 {
            for i in 0..n_ref {
                let xi = &ref_weighted[i * k_act..(i + 1) * k_act];
                let mut best = f64::INFINITY;
                let mut best_unbuf = f64::INFINITY;
                for j in 0..n_ref {
                    if ref_folds[j] == ref_folds[i] {
                        continue;
                    }
                    let xj = &ref_weighted[j * k_act..(j + 1) * k_act];
                    let d = (0..k_act).map(|a| (xi[a] - xj[a]).powi(2)).sum::<f64>().sqrt();
                    best_unbuf = best_unbuf.min(d);
                    if !use_buf
                        || spatial_dist(lon_c[sub_pos[i]], lat_c[sub_pos[i]], lon_c[sub_pos[j]], lat_c[sub_pos[j]], cfg.lonlat)
                            > cfg.buffer
                    {
                        best = best.min(d);
                    }
                }
                let chosen = if best.is_finite() { best } else { best_unbuf };
                di_train[i] = chosen / d_bar;
            }
        }

        let mut di_sorted = di_train.clone();
        di_sorted.sort_by(f64::total_cmp);
        let q25 = type7_quantile(&di_sorted, 0.25);
        let q75 = type7_quantile(&di_sorted, 0.75);
        let fence = q75 + 1.5 * (q75 - q25);
        let threshold = match cfg.threshold_method {
            AoaThresholdMethod::Iqr => fence,
            AoaThresholdMethod::MaxInlier => di_sorted
                .iter()
                .copied()
                .filter(|&v| v <= fence)
                .fold(0.0_f64, f64::max)
                .max(1e-15)
                .min(fence),
            AoaThresholdMethod::Quantile => type7_quantile(&di_sorted, cfg.threshold_prob.clamp(0.01, 1.0)),
        };

        let rad_sq = (threshold * d_bar).powi(2);
        let mut max_lpd = 1usize;
        if k_act > 0 {
            for i in 0..n_ref {
                let xi = &ref_weighted[i * k_act..(i + 1) * k_act];
                let mut cnt = 0usize;
                for j in 0..n_ref {
                    if i == j {
                        continue;
                    }
                    let xj = &ref_weighted[j * k_act..(j + 1) * k_act];
                    let d2 = (0..k_act).map(|a| (xi[a] - xj[a]).powi(2)).sum::<f64>();
                    if d2 <= rad_sq {
                        cnt += 1;
                    }
                }
                max_lpd = max_lpd.max(cnt);
            }
        }

        Ok(Self {
            n_vars,
            is_categorical: is_categorical.to_vec(),
            weights: w,
            active_cont_vars,
            active_cat_vars,
            cat_levels,
            means,
            sds,
            mins,
            spans,
            chol_l,
            mahal_ref_sq,
            ref_weighted,
            ref_orig_indices,
            ref_folds,
            di_train,
            d_bar,
            threshold,
            max_lpd,
        })
    }

    pub fn score(&self, newdata: &[Vec<f64>]) -> Result<AoaScoreResult, String> {
        self.score_impl(newdata, false)
    }

    pub fn score_self(&self, train_env: &[Vec<f64>]) -> Result<AoaScoreResult, String> {
        self.score_impl(train_env, true)
    }

    fn score_impl(&self, newdata: &[Vec<f64>], self_ref: bool) -> Result<AoaScoreResult, String> {
        if newdata.len() != self.n_vars {
            return Err(format!("newdata has {} variables, expected {}", newdata.len(), self.n_vars));
        }
        let m_rows = newdata.first().map_or(0, Vec::len);
        for (ci, col) in newdata.iter().enumerate() {
            if col.len() != m_rows {
                return Err(format!("newdata column {ci} has length {}, expected {m_rows}", col.len()));
            }
        }

        let k_act = self.active_cont_vars.len();
        let n_ref = self.ref_orig_indices.len();
        let rad_sq = (self.threshold * self.d_bar).powi(2);

        let mut di = vec![f64::NAN; m_rows];
        let mut aoa_int = vec![i32::MIN; m_rows];
        let mut lpd = vec![i32::MIN; m_rows];
        let mut rel_lpd = vec![f64::NAN; m_rows];
        let mut nt1 = vec![f64::NAN; m_rows];
        let mut nt2 = vec![f64::NAN; m_rows];
        let mut regime_code = vec![i32::MIN; m_rows];
        let mut nearest_idx = vec![i32::MIN; m_rows];
        let mut most_dissimilar_var = vec![i32::MIN; m_rows];

        let mut q_unw = vec![0.0_f64; k_act];
        let mut q_w = vec![0.0_f64; k_act];

        for m in 0..m_rows {
            if (0..self.n_vars).any(|v| !self.is_categorical[v] && !newdata[v][m].is_finite()) {
                continue;
            }
            let novel_cat = self.active_cat_vars.iter().enumerate().any(|(ci, &v)| {
                let val = newdata[v][m];
                !val.is_finite() || !self.cat_levels[ci].iter().any(|&lv| (val - lv).abs() <= 1e-9)
            });

            let mut nt1_val = 0.0_f64;
            for (a, &v) in self.active_cont_vars.iter().enumerate() {
                let x = newdata[v][m];
                let lo_r = (x - self.mins[a]) / self.spans[a];
                let hi_r = (self.mins[a] + self.spans[a] - x) / self.spans[a];
                nt1_val += lo_r.min(hi_r).min(0.0);
                let z = (x - self.means[a]) / self.sds[a];
                q_unw[a] = z;
                q_w[a] = self.weights[v] * z;
            }
            let nt2_val = if k_act > 0 {
                cholesky_forward_norm_sq(&self.chol_l, &q_unw, k_act) / self.mahal_ref_sq
            } else {
                0.0
            };

            let mut best_d2 = f64::INFINITY;
            let mut best_j = 0usize;
            let mut lpd_cnt = 0usize;
            let self_1based = (m + 1) as i32;
            if k_act > 0 {
                for j in 0..n_ref {
                    if self_ref && self.ref_orig_indices[j] == self_1based {
                        continue;
                    }
                    let rj = &self.ref_weighted[j * k_act..(j + 1) * k_act];
                    let d2 = (0..k_act).map(|a| (q_w[a] - rj[a]).powi(2)).sum::<f64>();
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_j = j;
                    }
                    if d2 <= rad_sq {
                        lpd_cnt += 1;
                    }
                }
            } else {
                best_d2 = 0.0;
                lpd_cnt = n_ref;
            }

            let di_val = if self_ref {
                if let Ok(pos) = self.ref_orig_indices.binary_search(&self_1based) {
                    self.di_train[pos]
                } else {
                    best_d2.sqrt() / self.d_bar
                }
            } else {
                best_d2.sqrt() / self.d_bar
            };
            let in_aoa = !novel_cat && di_val <= self.threshold + 1e-15;
            di[m] = di_val;
            aoa_int[m] = i32::from(in_aoa);
            lpd[m] = lpd_cnt as i32;
            rel_lpd[m] = (lpd_cnt as f64) / (self.max_lpd.max(1) as f64);
            nt1[m] = nt1_val;
            nt2[m] = nt2_val;
            nearest_idx[m] = self.ref_orig_indices[best_j];
            if k_act > 0 {
                let rj = &self.ref_weighted[best_j * k_act..(best_j + 1) * k_act];
                let mut best_a = 0usize;
                let mut best_c = -1.0_f64;
                for a in 0..k_act {
                    let c = (q_w[a] - rj[a]).powi(2);
                    if c > best_c {
                        best_c = c;
                        best_a = a;
                    }
                }
                most_dissimilar_var[m] = (self.active_cont_vars[best_a] + 1) as i32;
            }
            regime_code[m] = if novel_cat {
                7
            } else if nt1_val < -1e-15 {
                if in_aoa { 5 } else { 6 }
            } else if nt2_val > 1.0 + 1e-12 {
                if in_aoa { 3 } else { 4 }
            } else if in_aoa {
                1
            } else {
                2
            };
        }

        Ok(AoaScoreResult {
            di,
            aoa_int,
            lpd,
            rel_lpd,
            nt1,
            nt2,
            regime_code,
            nearest_idx,
            most_dissimilar_var,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature_gen::{ExtendedFeatureSpec, generate_extended_features};
    use crate::predict::EnvScaleMode;

    #[test]
    fn aoa_delimits_interpolation_gap_combinatorial_and_univariate_regimes() {
        let mut x1 = Vec::new();
        let mut x2 = Vec::new();
        for i in 0..40 {
            let t = (i as f64) / 39.0;
            x1.push(-3.0 + 0.8 * t);
            x2.push(-3.0 + 0.8 * t + 0.05 * ((i % 3) as f64 - 1.0));
        }
        for i in 0..40 {
            let t = (i as f64) / 39.0;
            x1.push(2.2 + 0.8 * t);
            x2.push(2.2 + 0.8 * t + 0.05 * ((i % 3) as f64 - 1.0));
        }
        let env = vec![x1, x2];
        let spec = ExtendedFeatureSpec {
            types: vec!["linear".to_string()],
            scale_mode: EnvScaleMode::ZScore,
            n_samples: 20,
            ..ExtendedFeatureSpec::default()
        };
        let (_, meta) = generate_extended_features(&env, &["v1".to_string(), "v2".to_string()], &spec).unwrap();
        let cfg = AoaConfig {
            weights_mode: "equal".to_string(),
            custom_weights: Vec::new(),
            folds: Vec::new(),
            coords_lon: Vec::new(),
            coords_lat: Vec::new(),
            lonlat: false,
            buffer: 0.0,
            k_folds: 5,
            reference_presence: false,
            max_ref: 0,
            threshold_method: AoaThresholdMethod::Iqr,
            threshold_prob: 0.95,
            nt2_prob: 1.0,
            seed: 42,
        };
        let aoa = AoaModel::calibrate(&meta, &env, &[0, 1, 40, 41], &[false, false], &[1.0, 1.0], &cfg).unwrap();
        let q = vec![
            vec![-2.6, 0.0, -2.6, 8.0],
            vec![-2.6, 0.0, 2.6, 8.0],
        ];
        let sc = aoa.score(&q).unwrap();
        assert_eq!(sc.regime_code[0], 1);
        assert_eq!(sc.regime_code[1], 2);
        assert_eq!(sc.regime_code[2], 4);
        assert_eq!(sc.regime_code[3], 6);
    }

    #[test]
    fn model_weights_zero_out_unused_noise_and_spatial_folds_are_deterministic() {
        let lon: Vec<f64> = (0..30).map(|i| -100.0 + (i as f64) * 0.2).collect();
        let lat: Vec<f64> = (0..30).map(|i| 20.0 + ((i % 5) as f64) * 0.3).collect();
        let f1 = compute_spatial_folds(&lon, &lat, true, 4, 7).unwrap();
        let f2 = compute_spatial_folds(&lon, &lat, true, 4, 7).unwrap();
        assert_eq!(f1, f2);

        let sig: Vec<f64> = (0..40).map(|i| (i as f64) / 39.0).collect();
        let noise: Vec<f64> = (0..40).map(|i| ((i * 7 % 11) as f64) / 10.0).collect();
        let env = vec![sig, noise];
        let spec = ExtendedFeatureSpec {
            types: vec!["linear".to_string()],
            scale_mode: EnvScaleMode::ZScore,
            n_samples: 10,
            ..ExtendedFeatureSpec::default()
        };
        let (_, meta) = generate_extended_features(&env, &["sig".to_string(), "noise".to_string()], &spec).unwrap();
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
        let aoa = AoaModel::calibrate(&meta, &env, &[30, 31, 35, 39], &[false, false], &[2.0, 0.0], &cfg).unwrap();
        assert_eq!(aoa.weights[1], 0.0);
        let sc = aoa.score(&[vec![0.5], vec![999.0]]).unwrap();
        assert_eq!(sc.aoa_int[0], 1);
        assert!((sc.nt1[0]).abs() < 1e-12);
    }
}
