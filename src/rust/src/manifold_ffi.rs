use savvy::{
    OwnedIntegerSexp, OwnedListSexp, OwnedRealSexp, OwnedStringSexp, RealSexp, Sexp, savvy,
};
use xmaxent_core::{
    EllipsoidGeometry, canonicalize_ellipsoid_b_plus, fit_ellipsoid_manifold,
    parse_manifold_method, phc_correlation,
};

use crate::ffi::XMaxentSpace;
use crate::helpers::{opt_res_to_list, to_i32, to_savvy_err};

#[allow(clippy::too_many_arguments)]
#[savvy]
pub fn xmaxent_ellipsoid_fit_ffi(
    sp: &mut XMaxentSpace,
    geometry: &str,
    method: &str,
    reg_tau: f64,
    reg_nu: f64,
    lkj_eta: f64,
    n_starts: i32,
    unit_samples: RealSexp,
    max_iter: i32,
    grad_tol: f64,
    seed: i32,
) -> savvy::Result<Sexp> {
    let geom = EllipsoidGeometry::from_str_name(geometry).map_err(to_savvy_err)?;
    let meth = parse_manifold_method(method).map_err(to_savvy_err)?;
    let n_st = usize::try_from(n_starts.max(1)).map_err(|_| to_savvy_err("invalid n_starts"))?;
    let mx_it = usize::try_from(max_iter.max(1)).map_err(|_| to_savvy_err("invalid max_iter"))?;
    let u_opt = if unit_samples.is_empty() {
        None
    } else {
        Some(unit_samples.as_slice())
    };
    let res = fit_ellipsoid_manifold(
        &mut sp.space,
        &sp.meta,
        &sp.train_env,
        &sp.is_categorical,
        geom,
        meth,
        reg_tau,
        reg_nu,
        lkj_eta,
        n_st,
        u_opt,
        mx_it,
        grad_tol,
        seed.max(0) as u64,
    )
    .map_err(to_savvy_err)?;

    let fit_list = opt_res_to_list(&res.opt_result)?;
    let mut out = OwnedListSexp::new(6, true)?;
    let _ = out.set_name_and_value(0, "fit", fit_list);
    let _ = out.set_name_and_value(1, "geometry", OwnedStringSexp::try_from_scalar(&res.geometry)?);
    let _ = out.set_name_and_value(2, "manifold_method", OwnedStringSexp::try_from_scalar(&res.method)?);
    let _ = out.set_name_and_value(3, "rgrad_norm", OwnedRealSexp::try_from_scalar(res.rgrad_norm)?);
    let _ = out.set_name_and_value(4, "min_eig_z", OwnedRealSexp::try_from_scalar(res.min_eig_z)?);
    let _ = out.set_name_and_value(5, "status_code", OwnedIntegerSexp::try_from_scalar(res.status_code)?);
    Ok(out.into())
}

#[savvy]
pub fn xmaxent_phc_cor_ffi(d: i32, w: RealSexp, cor: RealSexp) -> savvy::Result<Sexp> {
    let dim = usize::try_from(d).map_err(|_| to_savvy_err("d must be positive"))?;
    let w_opt = if w.is_empty() { None } else { Some(w.as_slice()) };
    let c_opt = if cor.is_empty() { None } else { Some(cor.as_slice()) };
    let (r_mat, l_mat, w_out, log_det) = phc_correlation(dim, w_opt, c_opt).map_err(to_savvy_err)?;
    let mut out = OwnedListSexp::new(5, true)?;
    let _ = out.set_name_and_value(0, "dim", OwnedIntegerSexp::try_from_scalar(to_i32(dim)?)?);
    let _ = out.set_name_and_value(1, "cor", OwnedRealSexp::try_from_slice(&r_mat)?);
    let _ = out.set_name_and_value(2, "cholesky", OwnedRealSexp::try_from_slice(&l_mat)?);
    let _ = out.set_name_and_value(3, "w", OwnedRealSexp::try_from_slice(&w_out)?);
    let _ = out.set_name_and_value(4, "log_det", OwnedRealSexp::try_from_scalar(log_det)?);
    Ok(out.into())
}

#[savvy]
pub fn xmaxent_canonicalize_ellipsoid_ffi(
    p: i32,
    sigma_plus: RealSexp,
    sigma_minus: RealSexp,
    rot: RealSexp,
) -> savvy::Result<Sexp> {
    let dim = usize::try_from(p).map_err(|_| to_savvy_err("p must be positive"))?;
    let (sp_out, sm_out, rot_out) = canonicalize_ellipsoid_b_plus(
        dim,
        sigma_plus.as_slice(),
        sigma_minus.as_slice(),
        rot.as_slice(),
    )
    .map_err(to_savvy_err)?;
    let mut out = OwnedListSexp::new(3, true)?;
    let _ = out.set_name_and_value(0, "breadth_plus", OwnedRealSexp::try_from_slice(&sp_out)?);
    let _ = out.set_name_and_value(1, "breadth_minus", OwnedRealSexp::try_from_slice(&sm_out)?);
    let _ = out.set_name_and_value(2, "rotation", OwnedRealSexp::try_from_slice(&rot_out)?);
    Ok(out.into())
}
