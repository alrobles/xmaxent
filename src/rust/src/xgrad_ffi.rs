use std::collections::HashMap;

use maxentrust::FeaturedSpace;
use savvy::{
    IntegerSexp, ListSexp, OwnedIntegerSexp, OwnedListSexp, OwnedRealSexp, RealSexp, Sexp,
    TypedSexp, savvy,
};
use xmaxent_core::{
    CustomGraphFeature, EnvScaleMode, compute_implicit_sensitivity,
};

use crate::ffi::XMaxentSpace;
use crate::helpers::{list_to_env_vecs, to_i32, to_savvy_err};

fn get_i32_vec(map: &mut HashMap<&str, Sexp>, key: &str) -> savvy::Result<Vec<i32>> {
    let s = map
        .remove(key)
        .ok_or_else(|| to_savvy_err(format!("custom feature missing '{key}'")))?;
    match s.into_typed() {
        TypedSexp::Integer(iv) => Ok(iv.as_slice().to_vec()),
        _ => Err(to_savvy_err(format!("custom feature '{key}' must be integer"))),
    }
}

fn get_f64_vec(map: &mut HashMap<&str, Sexp>, key: &str) -> savvy::Result<Vec<f64>> {
    let s = map
        .remove(key)
        .ok_or_else(|| to_savvy_err(format!("custom feature missing '{key}'")))?;
    match s.into_typed() {
        TypedSexp::Real(rv) => Ok(rv.as_slice().to_vec()),
        TypedSexp::Integer(iv) => Ok(iv.as_slice().iter().map(|&v| v as f64).collect()),
        _ => Err(to_savvy_err(format!("custom feature '{key}' must be numeric"))),
    }
}

fn get_str_vec(map: &mut HashMap<&str, Sexp>, key: &str) -> savvy::Result<Vec<String>> {
    let s = map
        .remove(key)
        .ok_or_else(|| to_savvy_err(format!("custom feature missing '{key}'")))?;
    match s.into_typed() {
        TypedSexp::String(sv) => Ok(sv.iter().map(str::to_string).collect()),
        _ => Err(to_savvy_err(format!("custom feature '{key}' must be character"))),
    }
}

#[savvy]
pub fn xmaxent_append_custom_features_ffi(
    sp: &mut XMaxentSpace,
    specs: ListSexp,
) -> savvy::Result<()> {
    if specs.is_empty() {
        return Ok(());
    }
    let scale_mode = EnvScaleMode::from_str_name(&sp.scale_env).map_err(to_savvy_err)?;
    let mut name_to_vi = HashMap::new();
    for (vi, nm) in sp.env_names.iter().enumerate() {
        name_to_vi.insert(nm.as_str(), vi);
    }

    let mut feats = sp.space.features().to_vec();
    let mut new_meta = Vec::with_capacity(specs.len());

    for (_, item) in specs.iter() {
        let lst = match item.into_typed() {
            TypedSexp::List(l) => l,
            _ => return Err(to_savvy_err("Each custom feature spec must be a list")),
        };
        let mut map = HashMap::new();
        for (k, v) in lst.iter() {
            map.insert(k, v);
        }
        let op = get_i32_vec(&mut map, "op")?;
        let a = get_i32_vec(&mut map, "a")?;
        let b = get_i32_vec(&mut map, "b")?;
        let c = get_i32_vec(&mut map, "c")?;
        let consts = get_f64_vec(&mut map, "consts")?;
        let theta = get_f64_vec(&mut map, "theta")?;
        let vars = get_str_vec(&mut map, "vars")?;
        let names = get_str_vec(&mut map, "name")?;
        let sc_vec = get_i32_vec(&mut map, "sign_constraint")?;
        let cf_name = names.into_iter().next().unwrap_or_else(|| "custom".to_string());
        let sc_i8 = sc_vec.first().copied().unwrap_or(0) as i8;

        let mut var_indices = Vec::with_capacity(vars.len());
        for v in &vars {
            let &vi = name_to_vi.get(v.as_str()).ok_or_else(|| {
                to_savvy_err(format!("Custom feature variable '{v}' not found in env"))
            })?;
            var_indices.push(vi);
        }

        let (feat, meta) = CustomGraphFeature::from_ir_and_train(
            &op,
            &a,
            &b,
            &c,
            &consts,
            theta,
            var_indices,
            &sp.train_env,
            &sp.var_mins,
            &sp.var_maxs,
            scale_mode,
            cf_name,
            sc_i8,
        )
        .map_err(to_savvy_err)?;
        feats.push(feat);
        new_meta.push(meta);
    }

    let n_pts = sp.space.num_points();
    let occ = sp.space.sample_indices().to_vec();
    let bw = sp.space.bias_weights().map(|s| s.to_vec());
    let po = sp.space.prior_log_offsets().map(|s| s.to_vec());
    let mut rebuilt = FeaturedSpace::new(n_pts, occ, feats, bw).map_err(to_savvy_err)?;
    if let Some(offsets) = po {
        rebuilt.set_prior_log_offsets(Some(offsets)).map_err(to_savvy_err)?;
    }
    sp.space = rebuilt;
    sp.meta.extend(new_meta);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[savvy]
pub fn xmaxent_eval_custom_feature_ffi(
    op: IntegerSexp,
    a: IntegerSexp,
    b: IntegerSexp,
    c: IntegerSexp,
    consts: RealSexp,
    theta: RealSexp,
    env: ListSexp,
) -> savvy::Result<Sexp> {
    let (env_vecs, _) = list_to_env_vecs(env)?;
    let (vals, d_vars, d_params) = CustomGraphFeature::eval_raw_and_grads(
        op.as_slice(),
        a.as_slice(),
        b.as_slice(),
        c.as_slice(),
        consts.as_slice(),
        theta.as_slice(),
        &env_vecs,
    )
    .map_err(to_savvy_err)?;
    let mut out = OwnedListSexp::new(3, true)?;
    let _ = out.set_name_and_value(0, "values", OwnedRealSexp::try_from_slice(&vals)?);
    let _ = out.set_name_and_value(1, "d_vars", OwnedRealSexp::try_from_slice(&d_vars)?);
    let _ = out.set_name_and_value(2, "d_params", OwnedRealSexp::try_from_slice(&d_params)?);
    Ok(out.into())
}

#[allow(clippy::too_many_arguments)]
#[savvy]
pub fn xmaxent_implicit_sensitivity_ffi(
    sp: &mut XMaxentSpace,
    lambdas: RealSexp,
    mode: &str,
    grad_target: RealSexp,
    val_env: ListSexp,
    val_indices: IntegerSexp,
    hyper_groups: IntegerSexp,
    beta_multiplier: f64,
    min_deviation: f64,
    smoothing_eps: f64,
    alpha: f64,
    java_schedule: bool,
    solver: &str,
    tol: f64,
    max_iter: i32,
) -> savvy::Result<Sexp> {
    let lam_slice = if lambdas.is_empty() {
        sp.space.lambdas_slice().to_vec()
    } else {
        lambdas.as_slice().to_vec()
    };
    let gt_opt = if grad_target.is_empty() {
        None
    } else {
        Some(grad_target.as_slice())
    };
    let val_vecs_owned;
    let val_env_opt = if val_env.is_empty() {
        None
    } else {
        let (vv, _) = list_to_env_vecs(val_env)?;
        val_vecs_owned = vv;
        Some(val_vecs_owned.as_slice())
    };
    let mut val_idx_owned = Vec::new();
    let val_idx_opt = if val_indices.is_empty() {
        None
    } else {
        for &v in val_indices.as_slice() {
            let idx = usize::try_from(v)
                .map_err(|_| to_savvy_err("val_indices must be non-negative"))?;
            val_idx_owned.push(idx);
        }
        Some(val_idx_owned.as_slice())
    };

    let res = compute_implicit_sensitivity(
        &mut sp.space,
        &sp.meta,
        &lam_slice,
        mode,
        gt_opt,
        val_env_opt,
        val_idx_opt,
        hyper_groups.as_slice(),
        beta_multiplier,
        min_deviation,
        smoothing_eps,
        alpha,
        java_schedule,
        solver,
        tol,
        max_iter.max(1) as usize,
    )
    .map_err(to_savvy_err)?;

    let free_1based: Vec<i32> = res
        .free_indices
        .iter()
        .map(|&j| to_i32(j + 1))
        .collect::<savvy::Result<_>>()?;
    let mut out = OwnedListSexp::new(6, true)?;
    let _ = out.set_name_and_value(0, "grad_phi", OwnedRealSexp::try_from_slice(&res.grad_phi)?);
    let _ = out.set_name_and_value(1, "adjoint_u", OwnedRealSexp::try_from_slice(&res.adjoint_u)?);
    let _ = out.set_name_and_value(2, "free_indices", OwnedIntegerSexp::try_from_slice(&free_1based)?);
    let _ = out.set_name_and_value(3, "iters", OwnedIntegerSexp::try_from_scalar(res.iters as i32)?);
    let _ = out.set_name_and_value(4, "rel_residual", OwnedRealSexp::try_from_scalar(res.rel_residual)?);
    let _ = out.set_name_and_value(5, "residual_norm", OwnedRealSexp::try_from_scalar(res.residual_norm)?);
    Ok(out.into())
}
