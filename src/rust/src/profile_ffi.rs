use savvy::{IntegerSexp, OwnedListSexp, OwnedRealSexp, RealSexp, Sexp, savvy};
use xmaxent_core::{profile_coef_grid, profile_optimum_grid, profile_q0_states};

use crate::ffi::XMaxentSpace;
use crate::helpers::to_savvy_err;

type ProfileArrays = (Vec<f64>, usize, usize, Vec<f64>, Vec<usize>);

fn extract_profile_arrays(
    sp: &XMaxentSpace,
    active: IntegerSexp,
) -> savvy::Result<ProfileArrays> {
    let n_pts = sp.space.num_points();
    let nf = sp.space.num_features();
    let mut act_idx = Vec::with_capacity(active.len());
    for &v in active.as_slice() {
        let j = usize::try_from(v)
            .map_err(|_| to_savvy_err("active indices must be non-negative"))?;
        if j >= nf {
            return Err(to_savvy_err("active index out of bounds"));
        }
        act_idx.push(j);
    }
    let k = act_idx.len();
    let mut design = Vec::with_capacity(n_pts * k);
    for &j in &act_idx {
        if !sp.space.feature_matrix().is_empty() {
            design.extend_from_slice(sp.space.feature_col(j));
        } else {
            let guard = sp.space.features()[j]
                .read()
                .map_err(|_| to_savvy_err("Feature lock poisoned"))?;
            for i in 0..n_pts {
                design.push(guard.try_eval(i).map_err(to_savvy_err)?);
            }
        }
    }
    let mut log_offset = vec![0.0_f64; n_pts];
    if let Some(po) = sp.space.prior_log_offsets() {
        for (dst, &v) in log_offset.iter_mut().zip(po.iter()) {
            *dst += v;
        }
    }
    if let Some(bw) = sp.space.bias_weights() {
        for (dst, &w) in log_offset.iter_mut().zip(bw.iter()) {
            *dst += if w > 0.0 { w.ln() } else { f64::NEG_INFINITY };
        }
    }
    let events = sp.space.sample_indices().to_vec();
    Ok((design, n_pts, k, log_offset, events))
}

#[savvy]
pub fn xmaxent_profile_coef_ffi(
    sp: &XMaxentSpace,
    active: IntegerSexp,
    mle: RealSexp,
    j_target: i32,
    grid: RealSexp,
) -> savvy::Result<Sexp> {
    let (design, n_pts, k, log_offset, events) = extract_profile_arrays(sp, active)?;
    let jt = usize::try_from(j_target)
        .map_err(|_| to_savvy_err("j_target must be non-negative"))?;
    let res = profile_coef_grid(
        &design,
        n_pts,
        k,
        &log_offset,
        &events,
        mle.as_slice(),
        jt,
        grid.as_slice(),
    )
    .map_err(to_savvy_err)?;
    Ok(OwnedRealSexp::try_from_slice(&res)?.into())
}

#[savvy]
pub fn xmaxent_profile_q0_ffi(
    sp: &XMaxentSpace,
    active: IntegerSexp,
    mle: RealSexp,
    j_l: i32,
    j_q: i32,
) -> savvy::Result<Sexp> {
    let (design, n_pts, k, log_offset, events) = extract_profile_arrays(sp, active)?;
    let jl = usize::try_from(j_l).map_err(|_| to_savvy_err("j_l must be non-negative"))?;
    let jq = usize::try_from(j_q).map_err(|_| to_savvy_err("j_q must be non-negative"))?;
    let (rel_flat, g_flat, rel_q0, l_q0) =
        profile_q0_states(&design, n_pts, k, &log_offset, &events, mle.as_slice(), jl, jq)
            .map_err(to_savvy_err)?;
    let mut out = OwnedListSexp::new(4, true)?;
    let _ = out.set_name_and_value(0, "rel_flat", OwnedRealSexp::try_from_scalar(rel_flat)?);
    let _ = out.set_name_and_value(1, "g_flat", OwnedRealSexp::try_from_slice(&g_flat)?);
    let _ = out.set_name_and_value(2, "rel_q0", OwnedRealSexp::try_from_scalar(rel_q0)?);
    let _ = out.set_name_and_value(3, "L_q0", OwnedRealSexp::try_from_scalar(l_q0)?);
    Ok(out.into())
}

#[savvy]
pub fn xmaxent_profile_opt_ffi(
    sp: &XMaxentSpace,
    active: IntegerSexp,
    mle: RealSexp,
    j_l: i32,
    j_q: i32,
    z0_grid: RealSexp,
    rel_flat: f64,
    g_flat: RealSexp,
) -> savvy::Result<Sexp> {
    let (design, n_pts, k, log_offset, events) = extract_profile_arrays(sp, active)?;
    let jl = usize::try_from(j_l).map_err(|_| to_savvy_err("j_l must be non-negative"))?;
    let jq = usize::try_from(j_q).map_err(|_| to_savvy_err("j_q must be non-negative"))?;
    let res = profile_optimum_grid(
        &design,
        n_pts,
        k,
        &log_offset,
        &events,
        mle.as_slice(),
        jl,
        jq,
        z0_grid.as_slice(),
        rel_flat,
        g_flat.as_slice(),
    )
    .map_err(to_savvy_err)?;
    Ok(OwnedRealSexp::try_from_slice(&res)?.into())
}
