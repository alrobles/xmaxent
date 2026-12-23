use savvy::{
    IntegerSexp, ListSexp, OwnedIntegerSexp, OwnedListSexp, OwnedLogicalSexp, OwnedRealSexp,
    OwnedStringSexp, RealSexp, Sexp, savvy,
};
use xmaxentrust_core::{AoaThresholdMethod, MopConfig, MopMetric, MopModel, MopScoreResult};

use crate::ffi::XMaxentSpace;
use crate::helpers::{list_to_env_vecs_allow_na, to_i32, to_savvy_err};

#[savvy]
pub struct XMaxentMop {
    model: MopModel,
    cont_idx: Vec<usize>,
    cont_names: Vec<String>,
}

fn format_out_vars(flags: &[i8], p: usize, n_new: usize, names: &[String]) -> (Vec<String>, Vec<String>) {
    let mut low = Vec::with_capacity(n_new);
    let mut high = Vec::with_capacity(n_new);
    for i in 0..n_new {
        let mut l_parts: Vec<&str> = Vec::new();
        let mut h_parts: Vec<&str> = Vec::new();
        let row = &flags[i * p..(i + 1) * p];
        for (j, &f) in row.iter().enumerate() {
            if f < 0 {
                l_parts.push(names[j].as_str());
            } else if f > 0 {
                h_parts.push(names[j].as_str());
            }
        }
        low.push(l_parts.join(","));
        high.push(h_parts.join(","));
    }
    (low, high)
}

fn mop_res_to_sexp(res: &MopScoreResult, p: usize, cont_names: &[String]) -> savvy::Result<Sexp> {
    let n_new = res.mop_dist.len();
    let (vars_low, vars_high) = format_out_vars(&res.out_flags, p, n_new, cont_names);
    let low_refs: Vec<&str> = vars_low.iter().map(String::as_str).collect();
    let high_refs: Vec<&str> = vars_high.iter().map(String::as_str).collect();

    let mut out = OwnedListSexp::new(8, true)?;
    let _ = out.set_name_and_value(0, "mop_dist", OwnedRealSexp::try_from_slice(&res.mop_dist)?);
    let _ = out.set_name_and_value(1, "mop_di", OwnedRealSexp::try_from_slice(&res.mop_di)?);
    let _ = out.set_name_and_value(2, "mop_aoa", OwnedLogicalSexp::try_from_slice(&res.mop_aoa)?);
    let _ = out.set_name_and_value(3, "mop_rescaled", OwnedRealSexp::try_from_slice(&res.mop_rescaled)?);
    let _ = out.set_name_and_value(4, "mop_simple", OwnedIntegerSexp::try_from_slice(&res.mop_simple)?);
    let _ = out.set_name_and_value(5, "n_vars_out", OwnedIntegerSexp::try_from_slice(&res.n_vars_out)?);
    let _ = out.set_name_and_value(6, "vars_low", OwnedStringSexp::try_from_iter(low_refs)?);
    let _ = out.set_name_and_value(7, "vars_high", OwnedStringSexp::try_from_iter(high_refs)?);
    Ok(out.into())
}

#[savvy]
impl XMaxentMop {
    pub fn info(&self) -> savvy::Result<Sexp> {
        let cnames: Vec<&str> = self.cont_names.iter().map(String::as_str).collect();
        let mut out = OwnedListSexp::new(11, true)?;
        let _ = out.set_name_and_value(0, "threshold", OwnedRealSexp::try_from_scalar(self.model.threshold)?);
        let _ = out.set_name_and_value(1, "mean_cv_dist", OwnedRealSexp::try_from_scalar(self.model.mean_cv_dist)?);
        let _ = out.set_name_and_value(2, "prop", OwnedRealSexp::try_from_scalar(self.model.prop)?);
        let _ = out.set_name_and_value(3, "metric", OwnedStringSexp::try_from_scalar(self.model.metric.as_str())?);
        let _ = out.set_name_and_value(4, "shrinkage", OwnedRealSexp::try_from_scalar(self.model.shrinkage)?);
        let _ = out.set_name_and_value(5, "weights", OwnedRealSexp::try_from_slice(&self.model.eff_weights)?);
        let _ = out.set_name_and_value(6, "cont_names", OwnedStringSexp::try_from_iter(cnames)?);
        let _ = out.set_name_and_value(7, "di_calib", OwnedRealSexp::try_from_slice(&self.model.di_calib)?);
        let _ = out.set_name_and_value(8, "folds", OwnedIntegerSexp::try_from_slice(&self.model.ref_folds)?);
        let _ = out.set_name_and_value(9, "ref_min", OwnedRealSexp::try_from_slice(&self.model.ref_min)?);
        let _ = out.set_name_and_value(10, "ref_max", OwnedRealSexp::try_from_slice(&self.model.ref_max)?);
        let _ = to_i32(self.cont_idx.len())?;
        Ok(out.into())
    }

    pub fn score(&self, newdata: ListSexp) -> savvy::Result<Sexp> {
        let env_cols = list_to_env_vecs_allow_na(newdata)?;
        let n_expected = self.cont_idx.iter().copied().max().map_or(0, |m| m + 1);
        if env_cols.len() < n_expected {
            return Err(to_savvy_err("newdata has fewer variables than space"));
        }
        let sub_cols: Vec<Vec<f64>> = self.cont_idx.iter().map(|&k| env_cols[k].clone()).collect();
        let res = self.model.score(&sub_cols).map_err(to_savvy_err)?;
        mop_res_to_sexp(&res, self.cont_idx.len(), &self.cont_names)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_space_mop(
    sp: &XMaxentSpace,
    prop: f64,
    metric: &str,
    shrinkage: f64,
    weights: RealSexp,
    folds: IntegerSexp,
    coords_lon: RealSexp,
    coords_lat: RealSexp,
    lonlat: bool,
    k_folds: i32,
    reference: &str,
    threshold_method: &str,
    threshold_prob: f64,
    max_ref: i32,
    seed: i32,
) -> savvy::Result<XMaxentMop> {
    let cont_idx: Vec<usize> = (0..sp.env_names.len())
        .filter(|&k| !sp.is_categorical[k])
        .collect();
    if cont_idx.is_empty() {
        return Err(to_savvy_err("xMOP requires at least one continuous variable"));
    }
    let cont_names: Vec<String> = cont_idx.iter().map(|&k| sp.env_names[k].clone()).collect();
    let sub_env: Vec<Vec<f64>> = cont_idx.iter().map(|&k| sp.train_env[k].clone()).collect();

    let m_kind = MopMetric::from_str_name(metric).map_err(to_savvy_err)?;
    let tm = AoaThresholdMethod::from_str_name(threshold_method).map_err(to_savvy_err)?;
    let seed_u64 = u64::try_from(seed).map_err(|_| to_savvy_err("seed must be >= 0"))?;
    let w_vec = if weights.is_empty() {
        Vec::new()
    } else if weights.len() == sp.env_names.len() {
        cont_idx.iter().map(|&k| weights.as_slice()[k]).collect()
    } else if weights.len() == cont_idx.len() {
        weights.as_slice().to_vec()
    } else {
        return Err(to_savvy_err("weights length must match continuous variables or all env variables"));
    };
    let folds_vec = if folds.is_empty() {
        Vec::new()
    } else {
        let s = folds.as_slice();
        if s.contains(&i32::MIN) {
            return Err(to_savvy_err("folds must not contain NA"));
        }
        s.to_vec()
    };

    let cfg = MopConfig {
        prop,
        metric: m_kind,
        shrinkage,
        weights: w_vec,
        threshold_method: tm,
        threshold_prob,
        folds: folds_vec,
        coords_lon: if coords_lon.is_empty() { Vec::new() } else { coords_lon.as_slice().to_vec() },
        coords_lat: if coords_lat.is_empty() { Vec::new() } else { coords_lat.as_slice().to_vec() },
        lonlat,
        k_folds: k_folds.max(2) as usize,
        max_ref: max_ref.max(0) as usize,
        seed: seed_u64,
        ref_pres: reference.eq_ignore_ascii_case("presence"),
    };
    let model = MopModel::fit(&sub_env, sp.space.sample_indices(), &cfg).map_err(to_savvy_err)?;
    Ok(XMaxentMop {
        model,
        cont_idx,
        cont_names,
    })
}

pub(crate) fn score_space_mop(sp: &XMaxentSpace, mop: &XMaxentMop) -> savvy::Result<Sexp> {
    let sub_cols: Vec<Vec<f64>> = mop.cont_idx.iter().map(|&k| sp.train_env[k].clone()).collect();
    let res = mop.model.score(&sub_cols).map_err(to_savvy_err)?;
    mop_res_to_sexp(&res, mop.cont_idx.len(), &mop.cont_names)
}

pub(crate) fn space_mess_weighted(
    sp: &XMaxentSpace,
    newdata: ListSexp,
    weights: RealSexp,
) -> savvy::Result<Sexp> {
    let env_cols = list_to_env_vecs_allow_na(newdata)?;
    if env_cols.len() != sp.env_names.len() {
        return Err(to_savvy_err("newdata variable count must match space"));
    }
    let cont_idx: Vec<usize> = (0..sp.env_names.len())
        .filter(|&k| !sp.is_categorical[k])
        .collect();
    if cont_idx.is_empty() {
        return Err(to_savvy_err("xMESS requires at least one continuous variable"));
    }
    let refs_sub: Vec<Vec<f64>> = cont_idx.iter().map(|&k| sp.sorted_env[k].clone()).collect();
    let cols_sub: Vec<Vec<f64>> = cont_idx.iter().map(|&k| env_cols[k].clone()).collect();
    let w_sub: Vec<f64> = if weights.is_empty() {
        vec![1.0; cont_idx.len()]
    } else if weights.len() == sp.env_names.len() {
        cont_idx.iter().map(|&k| weights.as_slice()[k]).collect()
    } else if weights.len() == cont_idx.len() {
        weights.as_slice().to_vec()
    } else {
        return Err(to_savvy_err("weights length must match continuous or all variables"));
    };
    let res = xmaxentrust_core::compute_weighted_mess(&refs_sub, &cols_sub, &w_sub).map_err(to_savvy_err)?;
    let n = res.mess.len();
    let mut lim = Vec::with_capacity(n);
    for &lv in &res.limiting_var {
        if lv == usize::MAX {
            lim.push(i32::MIN);
        } else {
            lim.push((cont_idx[lv] + 1) as i32);
        }
    }
    let n_out_i32: Vec<i32> = res.n_out.iter().map(|&v| v as i32).collect();
    let mut out = OwnedListSexp::new(5, true)?;
    let _ = out.set_name_and_value(0, "mess", OwnedRealSexp::try_from_slice(&res.mess)?);
    let _ = out.set_name_and_value(1, "mess_equal", OwnedRealSexp::try_from_slice(&res.mess_equal)?);
    let _ = out.set_name_and_value(2, "n_out", OwnedIntegerSexp::try_from_slice(&n_out_i32)?);
    let _ = out.set_name_and_value(3, "mod_var", OwnedIntegerSexp::try_from_slice(&lim)?);
    let _ = out.set_name_and_value(4, "clamp_fraction", OwnedRealSexp::try_from_slice(&res.clamp_fraction)?);
    Ok(out.into())
}
