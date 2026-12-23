//! Out-of-sample feature evaluation, environmental covariate scaling, and projection.

use std::sync::Arc;

use crate::splines::{BSplineBasis, ISplineBasis, NSplineBasis};

#[inline]
fn maybe_clamp_unit(v: f64, clamp: bool) -> f64 {
    if clamp {
        v.clamp(0.0, 1.0)
    } else {
        v
    }
}

#[inline]
fn maybe_clamp(v: f64, lo: f64, hi: f64, clamp: bool) -> f64 {
    if clamp {
        v.clamp(lo, hi)
    } else {
        v
    }
}

#[inline]
pub fn smooth_hinge_raw(x: f64, knot: f64, halfw: f64) -> f64 {
    if x <= knot - halfw {
        0.0
    } else if x >= knot + halfw {
        x - knot
    } else {
        let u = (x - (knot - halfw)) / (2.0 * halfw);
        let u2 = u * u;
        2.0 * halfw * (u2 * u - 0.5 * u2 * u2)
    }
}

/// Covariate centering/scaling mode applied before feature construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EnvScaleMode {
    #[default]
    Maxent,
    ZScore,
    Center,
    Robust,
}

impl EnvScaleMode {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "maxent" | "none" | "minmax" => Ok(Self::Maxent),
            "zscore" | "standardize" => Ok(Self::ZScore),
            "center" => Ok(Self::Center),
            "robust" => Ok(Self::Robust),
            other => Err(format!("Unknown scale_env mode '{other}'")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Maxent => "maxent",
            Self::ZScore => "zscore",
            Self::Center => "center",
            Self::Robust => "robust",
        }
    }
}

/// Training-set affine transformation `(x - offset) / scale` with `[zmin, zmax]` clamping.
#[derive(Debug, Clone, Copy)]
pub struct VarTransform {
    pub offset: f64,
    pub scale: f64,
    pub zmin: f64,
    pub zmax: f64,
}

pub(crate) fn mean_and_pop_sd(x: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let sd = var.sqrt();
    (mean, if sd > 1e-15 { sd } else { 1.0 })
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

impl VarTransform {
    pub fn fit(x: &[f64], mode: EnvScaleMode) -> (Self, Vec<f64>) {
        let (offset, scale) = match mode {
            EnvScaleMode::Maxent => (0.0, 1.0),
            EnvScaleMode::ZScore => mean_and_pop_sd(x),
            EnvScaleMode::Center => {
                let mean = x.iter().sum::<f64>() / (x.len() as f64);
                let max_abs = x.iter().fold(0.0_f64, |a, &v| a.max((v - mean).abs()));
                (mean, if max_abs > 1e-15 { max_abs } else { 1.0 })
            }
            EnvScaleMode::Robust => {
                let mut s = x.to_vec();
                s.sort_by(f64::total_cmp);
                let med = sorted_quantile(&s, 0.5);
                let q25 = sorted_quantile(&s, 0.25);
                let q75 = sorted_quantile(&s, 0.75);
                let iqr_sd = (q75 - q25) / 1.348_979_500_392_163_4;
                let sc = if iqr_sd > 1e-15 {
                    iqr_sd
                } else {
                    mean_and_pop_sd(x).1
                };
                (med, sc)
            }
        };
        let z: Vec<f64> = x.iter().map(|&v| (v - offset) / scale).collect();
        let zmin = z.iter().copied().fold(f64::INFINITY, f64::min);
        let zmax = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (
            Self {
                offset,
                scale,
                zmin,
                zmax,
            },
            z,
        )
    }

    #[inline]
    pub fn map_clamped(&self, x: f64) -> f64 {
        ((x - self.offset) / self.scale).clamp(self.zmin, self.zmax)
    }
}

/// Self-contained evaluator for a generated feature on arbitrary out-of-sample
/// environmental covariate matrices.
#[derive(Debug, Clone)]
pub enum ExtendedFeatureEval {
    Linear {
        vi: usize,
        vmin: f64,
        vmax: f64,
    },
    Quadratic {
        vi: usize,
        vmin: f64,
        vmax: f64,
    },
    Product {
        vi1: usize,
        vmin1: f64,
        vmax1: f64,
        vi2: usize,
        vmin2: f64,
        vmax2: f64,
    },
    CenteredLinear {
        vi: usize,
        vt: VarTransform,
    },
    CenteredQuad {
        vi: usize,
        vt: VarTransform,
        q_mean: f64,
        q_sd: f64,
    },
    CenteredProduct {
        vi1: usize,
        vt1: VarTransform,
        vi2: usize,
        vt2: VarTransform,
        p_mean: f64,
        p_sd: f64,
    },
    Threshold {
        vi: usize,
        offset: f64,
        scale: f64,
        threshold: f64,
        zmin: f64,
        zmax: f64,
    },
    Hinge {
        vi: usize,
        offset: f64,
        scale: f64,
        min_knot: f64,
        max_knot: f64,
        reverse: bool,
        zmin: f64,
        zmax: f64,
    },
    SmoothHinge {
        vi: usize,
        offset: f64,
        scale: f64,
        knot: f64,
        halfw: f64,
        vmin: f64,
        vmax: f64,
        reverse: bool,
    },
    ISpline {
        vi: usize,
        offset: f64,
        scale: f64,
        basis: Arc<ISplineBasis>,
        basis_idx: usize,
        vmin: f64,
        vmax: f64,
    },
    BSpline {
        vi: usize,
        offset: f64,
        scale: f64,
        basis: Arc<BSplineBasis>,
        basis_idx: usize,
        vmin: f64,
        vmax: f64,
    },
    NSpline {
        vi: usize,
        offset: f64,
        scale: f64,
        basis: Arc<NSplineBasis>,
        basis_idx: usize,
        vmin: f64,
        vmax: f64,
    },
    Binary {
        vi: usize,
        target: f64,
    },
}

impl ExtendedFeatureEval {
    /// Whether this feature depends on environmental variable index `target_vi`.
    pub fn depends_on_var(&self, target_vi: usize) -> bool {
        match self {
            Self::Linear { vi, .. }
            | Self::Quadratic { vi, .. }
            | Self::CenteredLinear { vi, .. }
            | Self::CenteredQuad { vi, .. }
            | Self::Threshold { vi, .. }
            | Self::Hinge { vi, .. }
            | Self::SmoothHinge { vi, .. }
            | Self::ISpline { vi, .. }
            | Self::BSpline { vi, .. }
            | Self::NSpline { vi, .. }
            | Self::Binary { vi, .. } => *vi == target_vi,
            Self::Product { vi1, vi2, .. } | Self::CenteredProduct { vi1, vi2, .. } => {
                *vi1 == target_vi || *vi2 == target_vi
            }
        }
    }

    /// Affine normalization parameters `(c0, cs, q_scale)` for linear/quadratic
    /// features so `z = (x - c0) / cs` and `f_Q(x) = z^2 / q_scale + const`.
    pub fn quadratic_affine_params(&self) -> Option<(f64, f64, f64)> {
        match self {
            Self::Linear { vmin, vmax, .. } | Self::Quadratic { vmin, vmax, .. } => {
                Some((*vmin, (*vmax - *vmin).max(1e-15), 1.0))
            }
            Self::CenteredLinear { vt, .. } => Some((vt.offset, vt.scale, 1.0)),
            Self::CenteredQuad { vt, q_sd, .. } => Some((vt.offset, vt.scale, *q_sd)),
            _ => None,
        }
    }

    /// Product feature variable pair `(vi1, vi2)` and scale denominator `p_scale`
    /// such that `f_P(x) = z_{vi1} * z_{vi2} / p_scale + const`.
    pub fn product_affine_params(&self) -> Option<(usize, usize, f64)> {
        match self {
            Self::Product { vi1, vi2, .. } => Some((*vi1, *vi2, 1.0)),
            Self::CenteredProduct { vi1, vi2, p_sd, .. } => Some((*vi1, *vi2, *p_sd)),
            _ => None,
        }
    }

    pub(crate) fn accumulate_into(
        &self,
        newdata: &[Vec<f64>],
        lam: f64,
        valid: &[bool],
        lp: &mut [f64],
        scratch: &mut Vec<f64>,
    ) {
        self.accumulate_into_mode(newdata, lam, valid, true, lp, scratch);
    }

    pub(crate) fn accumulate_into_mode(
        &self,
        newdata: &[Vec<f64>],
        lam: f64,
        valid: &[bool],
        clamp: bool,
        lp: &mut [f64],
        scratch: &mut Vec<f64>,
    ) {
        match self {
            Self::Linear { vi, vmin, vmax } => {
                if (*vmax - *vmin).abs() <= 0.0 {
                    return;
                }
                let inv = 1.0 / (*vmax - *vmin);
                for (i, &x) in newdata[*vi].iter().enumerate() {
                    if valid[i] {
                        lp[i] += lam * maybe_clamp_unit((x - *vmin) * inv, clamp);
                    }
                }
            }
            Self::Quadratic { vi, vmin, vmax } => {
                if (*vmax - *vmin).abs() <= 0.0 {
                    return;
                }
                let inv = 1.0 / (*vmax - *vmin);
                for (i, &x) in newdata[*vi].iter().enumerate() {
                    if valid[i] {
                        let lv = maybe_clamp_unit((x - *vmin) * inv, clamp);
                        lp[i] += lam * lv * lv;
                    }
                }
            }
            Self::Product {
                vi1,
                vmin1,
                vmax1,
                vi2,
                vmin2,
                vmax2,
            } => {
                if (*vmax1 - *vmin1).abs() <= 0.0 || (*vmax2 - *vmin2).abs() <= 0.0 {
                    return;
                }
                let (c1, c2) = (&newdata[*vi1], &newdata[*vi2]);
                let (inv1, inv2) = (1.0 / (*vmax1 - *vmin1), 1.0 / (*vmax2 - *vmin2));
                for i in 0..lp.len() {
                    if valid[i] {
                        let v1 = maybe_clamp_unit((c1[i] - *vmin1) * inv1, clamp);
                        let v2 = maybe_clamp_unit((c2[i] - *vmin2) * inv2, clamp);
                        lp[i] += lam * v1 * v2;
                    }
                }
            }
            Self::CenteredLinear { vi, vt } => {
                for (i, &x) in newdata[*vi].iter().enumerate() {
                    if valid[i] {
                        let z = if clamp {
                            vt.map_clamped(x)
                        } else {
                            (x - vt.offset) / vt.scale
                        };
                        lp[i] += lam * z;
                    }
                }
            }
            Self::CenteredQuad {
                vi,
                vt,
                q_mean,
                q_sd,
            } => {
                for (i, &x) in newdata[*vi].iter().enumerate() {
                    if valid[i] {
                        let z = if clamp {
                            vt.map_clamped(x)
                        } else {
                            (x - vt.offset) / vt.scale
                        };
                        lp[i] += lam * ((z * z - *q_mean) / *q_sd);
                    }
                }
            }
            Self::CenteredProduct {
                vi1,
                vt1,
                vi2,
                vt2,
                p_mean,
                p_sd,
            } => {
                let (c1, c2) = (&newdata[*vi1], &newdata[*vi2]);
                for i in 0..lp.len() {
                    if valid[i] {
                        let z1 = if clamp {
                            vt1.map_clamped(c1[i])
                        } else {
                            (c1[i] - vt1.offset) / vt1.scale
                        };
                        let z2 = if clamp {
                            vt2.map_clamped(c2[i])
                        } else {
                            (c2[i] - vt2.offset) / vt2.scale
                        };
                        lp[i] += lam * ((z1 * z2 - *p_mean) / *p_sd);
                    }
                }
            }
            Self::Threshold {
                vi,
                offset,
                scale,
                threshold,
                zmin,
                zmax,
            } => {
                for (i, &x_raw) in newdata[*vi].iter().enumerate() {
                    if valid[i] {
                        let x = maybe_clamp((x_raw - *offset) / *scale, *zmin, *zmax, clamp);
                        if x >= *threshold {
                            lp[i] += lam;
                        }
                    }
                }
            }
            Self::Hinge {
                vi,
                offset,
                scale,
                min_knot,
                max_knot,
                reverse,
                zmin,
                zmax,
            } => {
                let inv = 1.0 / (*max_knot - *min_knot);
                for (i, &x_raw) in newdata[*vi].iter().enumerate() {
                    if valid[i] {
                        let x = maybe_clamp((x_raw - *offset) / *scale, *zmin, *zmax, clamp);
                        if *reverse {
                            if x < *max_knot {
                                lp[i] += lam * maybe_clamp_unit((*max_knot - x) * inv, clamp);
                            }
                        } else if x > *min_knot {
                            lp[i] += lam * maybe_clamp_unit((x - *min_knot) * inv, clamp);
                        }
                    }
                }
            }
            Self::SmoothHinge {
                vi,
                offset,
                scale,
                knot,
                halfw,
                vmin,
                vmax,
                reverse,
            } => {
                let span = if *reverse {
                    (*knot - *vmin).max(1e-12)
                } else {
                    (*vmax - *knot).max(1e-12)
                };
                for (i, &x_raw) in newdata[*vi].iter().enumerate() {
                    if valid[i] {
                        let x = maybe_clamp((x_raw - *offset) / *scale, *vmin, *vmax, clamp);
                        let val = if *reverse {
                            smooth_hinge_raw(2.0 * *knot - x, *knot, *halfw) / span
                        } else {
                            smooth_hinge_raw(x, *knot, *halfw) / span
                        };
                        lp[i] += lam * val;
                    }
                }
            }
            Self::ISpline {
                vi,
                offset,
                scale,
                basis,
                basis_idx,
                vmin,
                vmax,
            } => {
                let nb = basis.nbasis();
                scratch.resize(nb, 0.0);
                for (i, &x_raw) in newdata[*vi].iter().enumerate() {
                    if valid[i] {
                        let x = maybe_clamp((x_raw - *offset) / *scale, *vmin, *vmax, clamp);
                        basis.eval(x, scratch);
                        lp[i] += lam * scratch[*basis_idx];
                    }
                }
            }
            Self::BSpline {
                vi,
                offset,
                scale,
                basis,
                basis_idx,
                vmin,
                vmax,
            } => {
                let nb = basis.nbasis();
                scratch.resize(nb, 0.0);
                for (i, &x_raw) in newdata[*vi].iter().enumerate() {
                    if valid[i] {
                        let x = maybe_clamp((x_raw - *offset) / *scale, *vmin, *vmax, clamp);
                        basis.eval(x, scratch);
                        lp[i] += lam * scratch[*basis_idx];
                    }
                }
            }
            Self::NSpline {
                vi,
                offset,
                scale,
                basis,
                basis_idx,
                vmin,
                vmax,
            } => {
                let nb = basis.nbasis();
                scratch.resize(nb, 0.0);
                for (i, &x_raw) in newdata[*vi].iter().enumerate() {
                    if valid[i] {
                        let x = maybe_clamp((x_raw - *offset) / *scale, *vmin, *vmax, clamp);
                        basis.eval_mode(x, clamp, scratch);
                        lp[i] += lam * scratch[*basis_idx];
                    }
                }
            }
            Self::Binary { vi, target } => {
                for (i, &x_raw) in newdata[*vi].iter().enumerate() {
                    if valid[i] && (x_raw - *target).abs() <= 1e-12 {
                        lp[i] += lam;
                    }
                }
            }
        }
    }
}

/// Evaluate linear predictor `eta = sum_j lambda_j f_j(x)` on out-of-sample
/// column-major environmental vectors `newdata` (returning `NaN` for rows with non-finite covariates).
pub fn predict_env_link(
    evals: &[ExtendedFeatureEval],
    n_vars: usize,
    newdata: &[Vec<f64>],
    lambdas: &[f64],
) -> Result<Vec<f64>, String> {
    predict_env_link_mode(evals, n_vars, newdata, lambdas, true)
}

/// Evaluate linear predictor `eta = sum_j lambda_j f_j(x)` on out-of-sample
/// column-major environmental vectors `newdata` with optional clamping.
pub fn predict_env_link_mode(
    evals: &[ExtendedFeatureEval],
    n_vars: usize,
    newdata: &[Vec<f64>],
    lambdas: &[f64],
    clamp: bool,
) -> Result<Vec<f64>, String> {
    if newdata.len() != n_vars {
        return Err(format!(
            "newdata has {} variables, expected {}",
            newdata.len(),
            n_vars
        ));
    }
    if lambdas.len() != evals.len() {
        return Err(format!(
            "lambdas length ({}) does not match num_features ({})",
            lambdas.len(),
            evals.len()
        ));
    }
    if lambdas.iter().any(|&l| !l.is_finite()) {
        return Err("lambdas must be finite".to_string());
    }
    let n_rows = newdata.first().map_or(0, Vec::len);
    for (ci, col) in newdata.iter().enumerate() {
        if col.len() != n_rows {
            return Err(format!(
                "newdata column {ci} has length {}, expected {n_rows}",
                col.len()
            ));
        }
    }
    if n_rows == 0 {
        return Ok(Vec::new());
    }

    let mut valid = vec![true; n_rows];
    for col in newdata {
        for (i, &v) in col.iter().enumerate() {
            if !v.is_finite() {
                valid[i] = false;
            }
        }
    }

    let mut lp = vec![0.0; n_rows];
    let mut scratch = Vec::new();
    for (ev, &lam) in evals.iter().zip(lambdas.iter()) {
        if lam != 0.0 {
            ev.accumulate_into_mode(newdata, lam, &valid, clamp, &mut lp, &mut scratch);
        }
    }
    for (i, &ok) in valid.iter().enumerate() {
        if !ok {
            lp[i] = f64::NAN;
        }
    }
    Ok(lp)
}

/// Deterministic 64-bit FNV-1a experiment fingerprint over support size, occurrences,
/// bias weights, and prior offsets so `xmaxent_compare()` refuses cross-experiment fits.
pub fn compute_experiment_key(
    num_points: usize,
    occ: &[usize],
    bias_weights: Option<&[f64]>,
    prior_offsets: Option<&[f64]>,
) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |hash: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *hash ^= b as u64;
            *hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(&mut h, &(num_points as u64).to_le_bytes());
    mix(&mut h, &(occ.len() as u64).to_le_bytes());
    let mut occ_sorted = occ.to_vec();
    occ_sorted.sort_unstable();
    for &idx in &occ_sorted {
        mix(&mut h, &(idx as u64).to_le_bytes());
    }
    match bias_weights {
        Some(bw) => {
            mix(&mut h, &[1]);
            for &v in bw {
                mix(&mut h, &v.to_bits().to_le_bytes());
            }
        }
        None => mix(&mut h, &[0]),
    }
    match prior_offsets {
        Some(po) => {
            mix(&mut h, &[1]);
            for &v in po {
                mix(&mut h, &v.to_bits().to_le_bytes());
            }
        }
        None => mix(&mut h, &[0]),
    }
    format!("{h:016x}")
}

/// Output of Multivariate Environmental Similarity Surface (MESS) and clamping magnitude.
#[derive(Debug, Clone)]
pub struct MessResult {
    pub mess: Vec<f64>,
    pub mod_var: Vec<i32>,
    pub clamp_mag: Vec<f64>,
}

/// Compute exact Elith, Kearney & Phillips (2010) MESS, 1-based MoD variable index,
/// and total clamping magnitude in `O(M * K * log N)` using pre-sorted training references.
pub fn compute_mess_and_clamp(
    sorted_refs: &[Vec<f64>],
    env_cols: &[Vec<f64>],
) -> Result<MessResult, String> {
    let k_vars = sorted_refs.len();
    if env_cols.len() != k_vars {
        return Err(format!(
            "newdata has {} variables, expected {k_vars}",
            env_cols.len()
        ));
    }
    let m_rows = env_cols.first().map_or(0, Vec::len);
    for (ci, col) in env_cols.iter().enumerate() {
        if col.len() != m_rows {
            return Err(format!(
                "newdata column {ci} has length {}, expected {m_rows}",
                col.len()
            ));
        }
    }
    let mut mess = vec![0.0_f64; m_rows];
    let mut mod_var = vec![i32::MIN; m_rows];
    let mut clamp_mag = vec![0.0_f64; m_rows];
    if m_rows == 0 || k_vars == 0 {
        return Ok(MessResult { mess, mod_var, clamp_mag });
    }

    for i in 0..m_rows {
        let mut all_fin = true;
        for col in env_cols {
            if !col[i].is_finite() {
                all_fin = false;
                break;
            }
        }
        if !all_fin {
            mess[i] = f64::NAN;
            clamp_mag[i] = f64::NAN;
            continue;
        }
        let mut min_sim = f64::INFINITY;
        let mut best_k = 1_i32;
        let mut clamp_sum = 0.0_f64;

        for (k, s) in sorted_refs.iter().enumerate() {
            let x = env_cols[k][i];
            let n = s.len();
            let min_k = s[0];
            let max_k = s[n - 1];
            let range_k = max_k - min_k;

            if x < min_k {
                clamp_sum += min_k - x;
            } else if x > max_k {
                clamp_sum += x - max_k;
            }

            let sim_k = if range_k <= 0.0 {
                if (x - min_k).abs() <= 1e-12 { 100.0 } else { -100.0 }
            } else if x <= min_k {
                (x - min_k) / range_k * 100.0
            } else if x >= max_k {
                (max_k - x) / range_k * 100.0
            } else {
                let cnt = s.partition_point(|&v| v < x);
                let f_pct = (cnt as f64) / (n as f64) * 100.0;
                if f_pct <= 50.0 { 2.0 * f_pct } else { 2.0 * (100.0 - f_pct) }
            };

            if sim_k < min_sim {
                min_sim = sim_k;
                best_k = (k + 1) as i32;
            }
        }
        mess[i] = min_sim;
        mod_var[i] = best_k;
        clamp_mag[i] = clamp_sum;
    }

    Ok(MessResult { mess, mod_var, clamp_mag })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn experiment_key_and_mess_behave_accurately() {
        let k1 = compute_experiment_key(10, &[1, 2, 3], None, None);
        let k2 = compute_experiment_key(10, &[1, 2, 4], None, None);
        let k3 = compute_experiment_key(10, &[1, 2, 3], Some(&[1.0; 10]), None);
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);

        let refs = vec![vec![0.0, 1.0, 2.0, 3.0, 4.0], vec![10.0, 20.0, 30.0, 40.0, 50.0]];
        let q = vec![vec![2.0, -1.0, f64::NAN], vec![30.0, 30.0, 30.0]];
        let res = compute_mess_and_clamp(&refs, &q).unwrap();
        assert!((res.mess[0] - 80.0).abs() < 1e-12);
        assert_eq!(res.clamp_mag[0], 0.0);
        assert!((res.mess[1] - (-25.0)).abs() < 1e-12);
        assert_eq!(res.mod_var[1], 1);
        assert!((res.clamp_mag[1] - 1.0).abs() < 1e-12);
        assert!(res.mess[2].is_nan());
        assert_eq!(res.mod_var[2], i32::MIN);
    }
}
