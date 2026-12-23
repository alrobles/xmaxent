use savvy::{
    IntegerSexp, ListSexp, OwnedIntegerSexp, OwnedListSexp, OwnedRealSexp, OwnedStringSexp,
    RealSexp, Sexp, savvy,
};
use xmaxent_core::{
    AoaConfig, AoaModel, AoaScoreResult, AoaThresholdMethod, compute_spatial_folds,
};

use crate::ffi::XMaxentSpace;
use crate::helpers::{list_to_env_vecs_allow_na, to_i32, to_savvy_err};

#[savvy]
pub struct XMaxentAoa {
    model: AoaModel,
    env_names: Vec<String>,
}

fn score_res_to_sexp(res: &AoaScoreResult) -> savvy::Result<Sexp> {
    let mut out = OwnedListSexp::new(9, true)?;
    let _ = out.set_name_and_value(0, "di", OwnedRealSexp::try_from_slice(&res.di)?);
    let _ = out.set_name_and_value(1, "aoa_int", OwnedIntegerSexp::try_from_slice(&res.aoa_int)?);
    let _ = out.set_name_and_value(2, "lpd", OwnedIntegerSexp::try_from_slice(&res.lpd)?);
    let _ = out.set_name_and_value(3, "rel_lpd", OwnedRealSexp::try_from_slice(&res.rel_lpd)?);
    let _ = out.set_name_and_value(4, "nt1", OwnedRealSexp::try_from_slice(&res.nt1)?);
    let _ = out.set_name_and_value(5, "nt2", OwnedRealSexp::try_from_slice(&res.nt2)?);
    let _ = out.set_name_and_value(6, "regime_code", OwnedIntegerSexp::try_from_slice(&res.regime_code)?);
    let _ = out.set_name_and_value(7, "nearest_idx", OwnedIntegerSexp::try_from_slice(&res.nearest_idx)?);
    let _ = out.set_name_and_value(8, "most_dissimilar_var", OwnedIntegerSexp::try_from_slice(&res.most_dissimilar_var)?);
    Ok(out.into())
}

#[savvy]
impl XMaxentAoa {
    pub fn info(&self) -> savvy::Result<Sexp> {
        let mut active_vars = Vec::with_capacity(self.model.active_cont_vars.len() + self.model.active_cat_vars.len());
        for &v in &self.model.active_cont_vars {
            active_vars.push(to_i32(v + 1)?);
        }
        for &v in &self.model.active_cat_vars {
            active_vars.push(to_i32(v + 1)?);
        }
        let enames: Vec<&str> = self.env_names.iter().map(String::as_str).collect();
        let mut out = OwnedListSexp::new(10, true)?;
        let _ = out.set_name_and_value(0, "threshold", OwnedRealSexp::try_from_scalar(self.model.threshold)?);
        let _ = out.set_name_and_value(1, "d_bar", OwnedRealSexp::try_from_scalar(self.model.d_bar)?);
        let _ = out.set_name_and_value(2, "max_lpd", OwnedIntegerSexp::try_from_scalar(to_i32(self.model.max_lpd)?)?);
        let _ = out.set_name_and_value(3, "mahal_ref_sq", OwnedRealSexp::try_from_scalar(self.model.mahal_ref_sq)?);
        let _ = out.set_name_and_value(4, "weights", OwnedRealSexp::try_from_slice(&self.model.weights)?);
        let _ = out.set_name_and_value(5, "active_vars", OwnedIntegerSexp::try_from_slice(&active_vars)?);
        let _ = out.set_name_and_value(6, "di_train", OwnedRealSexp::try_from_slice(&self.model.di_train)?);
        let _ = out.set_name_and_value(7, "ref_indices", OwnedIntegerSexp::try_from_slice(&self.model.ref_orig_indices)?);
        let _ = out.set_name_and_value(8, "folds", OwnedIntegerSexp::try_from_slice(&self.model.ref_folds)?);
        let _ = out.set_name_and_value(9, "env_names", OwnedStringSexp::try_from_iter(enames)?);
        Ok(out.into())
    }

    pub fn score(&self, newdata: ListSexp) -> savvy::Result<Sexp> {
        let env_cols = list_to_env_vecs_allow_na(newdata)?;
        let res = self.model.score(&env_cols).map_err(to_savvy_err)?;
        score_res_to_sexp(&res)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_space_aoa(
    sp: &XMaxentSpace,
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
) -> savvy::Result<XMaxentAoa> {
    let seed_u64 = u64::try_from(seed).map_err(|_| to_savvy_err("seed must be >= 0"))?;
    let lam_slice = if lambdas.is_empty() {
        sp.space.lambdas_slice()
    } else {
        lambdas.as_slice()
    };
    let tm = AoaThresholdMethod::from_str_name(threshold_method).map_err(to_savvy_err)?;
    let folds_vec = if folds.is_empty() {
        Vec::new()
    } else {
        let s = folds.as_slice();
        if s.contains(&i32::MIN) {
            return Err(to_savvy_err("folds must not contain NA"));
        }
        s.to_vec()
    };
    let cfg = AoaConfig {
        weights_mode: weights_mode.to_string(),
        custom_weights: if custom_weights.is_empty() { Vec::new() } else { custom_weights.as_slice().to_vec() },
        folds: folds_vec,
        coords_lon: if coords_lon.is_empty() { Vec::new() } else { coords_lon.as_slice().to_vec() },
        coords_lat: if coords_lat.is_empty() { Vec::new() } else { coords_lat.as_slice().to_vec() },
        lonlat,
        buffer: buffer.max(0.0),
        k_folds: k_folds.max(2) as usize,
        reference_presence: reference.eq_ignore_ascii_case("presence"),
        max_ref: max_ref.max(0) as usize,
        threshold_method: tm,
        threshold_prob,
        nt2_prob,
        seed: seed_u64,
    };
    let model = xmaxent_core::calibrate_maxent_aoa(
        &sp.meta,
        &sp.train_env,
        sp.space.sample_indices(),
        &sp.is_categorical,
        lam_slice,
        &cfg,
    )
    .map_err(to_savvy_err)?;
    Ok(XMaxentAoa {
        model,
        env_names: sp.env_names.clone(),
    })
}

pub(crate) fn score_space_aoa(sp: &XMaxentSpace, aoa: &XMaxentAoa) -> savvy::Result<Sexp> {
    let res = aoa.model.score_self(&sp.train_env).map_err(to_savvy_err)?;
    score_res_to_sexp(&res)
}

#[savvy]
pub fn ffi_spatial_folds(
    lon: RealSexp,
    lat: RealSexp,
    lonlat: bool,
    k: i32,
    seed: i32,
) -> savvy::Result<Sexp> {
    let k_u = usize::try_from(k).map_err(|_| to_savvy_err("k must be >= 2"))?;
    let seed_u64 = u64::try_from(seed).map_err(|_| to_savvy_err("seed must be >= 0"))?;
    let folds = compute_spatial_folds(lon.as_slice(), lat.as_slice(), lonlat, k_u, seed_u64)
        .map_err(to_savvy_err)?;
    Ok(OwnedIntegerSexp::try_from_slice(&folds)?.into())
}
