use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};

use maxentrust::java_compat::match_java_lambda_row;
use maxentrust::{Feature, FeaturedSpace, ModelEvaluation};
use savvy::{OwnedListSexp, OwnedRealSexp, RealSexp, Sexp, savvy};
use xmaxentrust_core::{ExtendedFeatureEval, ExtendedFeatureMeta};

use crate::helpers::to_savvy_err;

fn linear_index_by_var(meta: &[ExtendedFeatureMeta]) -> HashMap<usize, usize> {
    let mut map = HashMap::new();
    for (j, m) in meta.iter().enumerate() {
        if m.kind == "linear" {
            if let Some(vi) = m.var_index {
                map.insert(vi, j);
            }
        }
    }
    map
}

fn quad_java_bounds(vmin: f64, vmax: f64) -> (f64, f64) {
    let min_sq = if vmin <= 0.0 && vmax >= 0.0 {
        0.0
    } else {
        (vmin * vmin).min(vmax * vmax)
    };
    let max_sq = (vmin * vmin).max(vmax * vmax);
    (min_sq, max_sq)
}

fn prod_java_bounds(a1: f64, b1: f64, a2: f64, b2: f64) -> (f64, f64) {
    let corners = [a1 * a2, a1 * b2, b1 * a2, b1 * b2];
    let mn = corners.iter().copied().fold(f64::INFINITY, f64::min);
    let mx = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (mn, mx)
}

fn java_row_label(f: &Feature, m: &ExtendedFeatureMeta) -> (String, f64, f64) {
    match &m.eval {
        ExtendedFeatureEval::Linear { vmin, vmax, .. } => {
            let nm = f.name().strip_suffix("_linear").unwrap_or(f.name());
            (nm.to_string(), *vmin, *vmax)
        }
        ExtendedFeatureEval::Quadratic { vmin, vmax, .. } => {
            let nm = f.name().strip_suffix("_quadratic").unwrap_or(f.name());
            let (mn, mx) = quad_java_bounds(*vmin, *vmax);
            (format!("{nm}^2"), mn, mx)
        }
        ExtendedFeatureEval::Product {
            vmin1,
            vmax1,
            vmin2,
            vmax2,
            ..
        } => {
            let nm = if let Some((v1, v2)) = f.name().split_once("_x_") {
                format!("{v1}*{v2}")
            } else {
                f.name().to_string()
            };
            let (mn, mx) = prod_java_bounds(*vmin1, *vmax1, *vmin2, *vmax2);
            (nm, mn, mx)
        }
        ExtendedFeatureEval::Threshold { threshold, .. } => {
            let nm = f
                .name()
                .rsplit_once("_threshold_")
                .map_or(f.name(), |(p, _)| p);
            (format!("({threshold:.17}<{nm})"), 0.0, 1.0)
        }
        ExtendedFeatureEval::Hinge {
            min_knot,
            max_knot,
            reverse,
            ..
        } => {
            let marker = if *reverse {
                "_hinge_rev_"
            } else {
                "_hinge_fwd_"
            };
            let nm = f.name().rsplit_once(marker).map_or(f.name(), |(p, _)| p);
            let prefix = if *reverse { '`' } else { '\'' };
            (format!("{prefix}{nm}"), *min_knot, *max_knot)
        }
        ExtendedFeatureEval::Binary { .. } => (f.name().to_string(), 0.0, 1.0),
        _ => (f.name().to_string(), 0.0, 1.0),
    }
}

fn convert_xmax_to_java_lambdas(
    meta: &[ExtendedFeatureMeta],
    lam_xmax: &[f64],
) -> Result<(Vec<f64>, f64), String> {
    let lin_map = linear_index_by_var(meta);
    let mut lam_java = lam_xmax.to_vec();
    let mut delta_const = 0.0_f64;

    for (j, m) in meta.iter().enumerate() {
        let lj = lam_xmax[j];
        if lj == 0.0 {
            continue;
        }
        match &m.eval {
            ExtendedFeatureEval::Quadratic { vi, vmin, vmax } => {
                let s = vmax - vmin;
                if s <= 0.0 {
                    continue;
                }
                let (min_sq, max_sq) = quad_java_bounds(*vmin, *vmax);
                let sq = max_sq - min_sq;
                lam_java[j] = lj * (sq / (s * s));
                if vmin.abs() > 1e-12 {
                    let jl = *lin_map.get(vi).ok_or_else(|| {
                        "Java .lambdas export with non-zero quadratic feature and vmin != 0 requires a matching linear feature"
                            .to_string()
                    })?;
                    lam_java[jl] -= (2.0 * vmin / s) * lj;
                    delta_const += lj * (min_sq - vmin * vmin) / (s * s);
                }
            }
            ExtendedFeatureEval::Product {
                vi1,
                vmin1,
                vmax1,
                vi2,
                vmin2,
                vmax2,
            } => {
                let s1 = vmax1 - vmin1;
                let s2 = vmax2 - vmin2;
                if s1 <= 0.0 || s2 <= 0.0 {
                    continue;
                }
                let (min_p, max_p) = prod_java_bounds(*vmin1, *vmax1, *vmin2, *vmax2);
                let sp = max_p - min_p;
                lam_java[j] = lj * (sp / (s1 * s2));
                if vmin1.abs() > 1e-12 || vmin2.abs() > 1e-12 {
                    let j1 = *lin_map.get(vi1).ok_or_else(|| {
                        "Java .lambdas export with non-zero product feature and vmin != 0 requires matching linear features"
                            .to_string()
                    })?;
                    let j2 = *lin_map.get(vi2).ok_or_else(|| {
                        "Java .lambdas export with non-zero product feature and vmin != 0 requires matching linear features"
                            .to_string()
                    })?;
                    lam_java[j1] -= (vmin2 / s2) * lj;
                    lam_java[j2] -= (vmin1 / s1) * lj;
                    delta_const += lj * (min_p - vmin1 * vmin2) / (s1 * s2);
                }
            }
            _ => {}
        }
    }
    Ok((lam_java, delta_const))
}

fn convert_java_to_xmax_lambdas(
    meta: &[ExtendedFeatureMeta],
    lam_java: &[f64],
) -> Result<Vec<f64>, String> {
    let lin_map = linear_index_by_var(meta);
    let mut lam_xmax = lam_java.to_vec();

    for (j, m) in meta.iter().enumerate() {
        let lj = lam_java[j];
        if lj == 0.0 {
            continue;
        }
        match &m.eval {
            ExtendedFeatureEval::Quadratic { vi, vmin, vmax } => {
                let s = vmax - vmin;
                if s <= 0.0 {
                    continue;
                }
                let (min_sq, max_sq) = quad_java_bounds(*vmin, *vmax);
                let sq = max_sq - min_sq;
                let lq = if sq > 0.0 { lj * (s * s / sq) } else { 0.0 };
                lam_xmax[j] = lq;
                if vmin.abs() > 1e-12 && lq != 0.0 {
                    let jl = *lin_map.get(vi).ok_or_else(|| {
                        "Java .lambdas import with non-zero quadratic feature and vmin != 0 requires a matching linear feature"
                            .to_string()
                    })?;
                    lam_xmax[jl] += (2.0 * vmin / s) * lq;
                }
            }
            ExtendedFeatureEval::Product {
                vi1,
                vmin1,
                vmax1,
                vi2,
                vmin2,
                vmax2,
            } => {
                let s1 = vmax1 - vmin1;
                let s2 = vmax2 - vmin2;
                if s1 <= 0.0 || s2 <= 0.0 {
                    continue;
                }
                let (min_p, max_p) = prod_java_bounds(*vmin1, *vmax1, *vmin2, *vmax2);
                let sp = max_p - min_p;
                let lp = if sp > 0.0 { lj * (s1 * s2 / sp) } else { 0.0 };
                lam_xmax[j] = lp;
                if (vmin1.abs() > 1e-12 || vmin2.abs() > 1e-12) && lp != 0.0 {
                    let j1 = *lin_map.get(vi1).ok_or_else(|| {
                        "Java .lambdas import with non-zero product feature and vmin != 0 requires matching linear features"
                            .to_string()
                    })?;
                    let j2 = *lin_map.get(vi2).ok_or_else(|| {
                        "Java .lambdas import with non-zero product feature and vmin != 0 requires matching linear features"
                            .to_string()
                    })?;
                    lam_xmax[j1] += (vmin2 / s2) * lp;
                    lam_xmax[j2] += (vmin1 / s1) * lp;
                }
            }
            _ => {}
        }
    }
    Ok(lam_xmax)
}

pub(crate) fn write_space_lambdas(
    space: &mut FeaturedSpace,
    scale_env: &str,
    meta: &[ExtendedFeatureMeta],
    path: &str,
    lambdas: RealSexp,
) -> savvy::Result<()> {
    if scale_env != "maxent" {
        return Err(to_savvy_err(
            "Java .lambdas export requires scale_env = 'maxent'",
        ));
    }
    if meta.iter().any(|m| {
        !matches!(
            m.kind.as_str(),
            "linear" | "quadratic" | "product" | "hinge" | "threshold" | "binary"
        )
    }) {
        return Err(to_savvy_err(
            "Java .lambdas export supports only linear, quadratic, product, hinge, threshold, and binary features",
        ));
    }
    let nf = meta.len();
    let lam_xmax: Vec<f64> = if lambdas.is_empty() {
        space.lambdas_slice().to_vec()
    } else {
        let s = lambdas.as_slice();
        if s.len() != nf {
            return Err(to_savvy_err("lambdas length must equal num_features"));
        }
        if s.iter().any(|v| !v.is_finite()) {
            return Err(to_savvy_err("lambdas must be finite"));
        }
        s.to_vec()
    };
    let (lam_java, delta_const) =
        convert_xmax_to_java_lambdas(meta, &lam_xmax).map_err(to_savvy_err)?;

    let saved = space.lambdas_slice().to_vec();
    let res = (|| -> Result<(), String> {
        if !lambdas.is_empty() {
            space.set_lambdas(&lam_xmax)?;
            space.set_linear_predictor()?;
            space.set_density()?;
        }
        let file = File::create(path)
            .map_err(|e| format!("write_lambdas: cannot open '{path}': {e}"))?;
        let mut out = BufWriter::new(file);
        for (j, arc) in space.features().iter().enumerate() {
            let f = arc
                .read()
                .map_err(|_| "MaxentFeature lock poisoned".to_string())?;
            let (label, mn, mx) = java_row_label(&f, &meta[j]);
            writeln!(
                out,
                "{}, {:.17}, {:.17}, {:.17}",
                label, lam_java[j], mn, mx
            )
            .map_err(|e| format!("write_lambdas: write error: {e}"))?;
        }
        writeln!(
            out,
            "linearPredictorNormalizer, {:.17}",
            space.get_linear_predictor_normalizer() - delta_const
        )
        .map_err(|e| format!("write_lambdas: write error: {e}"))?;
        writeln!(
            out,
            "densityNormalizer, {:.17}",
            space.get_density_normalizer()
        )
        .map_err(|e| format!("write_lambdas: write error: {e}"))?;
        writeln!(out, "numBackgroundPoints, {}", space.num_points())
            .map_err(|e| format!("write_lambdas: write error: {e}"))?;
        writeln!(out, "entropy, {:.17}", space.get_entropy())
            .map_err(|e| format!("write_lambdas: write error: {e}"))?;
        out.flush()
            .map_err(|e| format!("write_lambdas: flush error: {e}"))?;
        Ok(())
    })();
    if !lambdas.is_empty() {
        let _ = space.set_lambdas(&saved);
        let _ = space.set_linear_predictor();
        let _ = space.set_density();
    }
    res.map_err(to_savvy_err)
}

pub(crate) fn read_space_lambdas(
    space: &mut FeaturedSpace,
    scale_env: &str,
    meta: &[ExtendedFeatureMeta],
    path: &str,
) -> savvy::Result<Sexp> {
    if scale_env != "maxent" {
        return Err(to_savvy_err(
            "Java .lambdas import requires scale_env = 'maxent'",
        ));
    }
    let text = std::fs::read_to_string(path)
        .map_err(|e| to_savvy_err(format!("read_lambdas: cannot read '{path}': {e}")))?;
    let mut feats_snap: Vec<Feature> = Vec::with_capacity(space.features().len());
    for arc in space.features() {
        let g = arc
            .read()
            .map_err(|_| to_savvy_err("MaxentFeature lock poisoned"))?;
        feats_snap.push(g.clone());
    }
    let mut lam_java = vec![0.0_f64; feats_snap.len()];
    let mut feature_rows = 0usize;
    let mut matched_rows = 0usize;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').map(|s| s.trim()).collect();
        if parts.is_empty() {
            continue;
        }
        if matches!(
            parts[0],
            "linearPredictorNormalizer"
                | "densityNormalizer"
                | "numBackgroundPoints"
                | "entropy"
        ) {
            continue;
        }
        if parts.len() < 2 {
            continue;
        }
        feature_rows += 1;
        let val = parts[1].parse::<f64>().map_err(|e| {
            to_savvy_err(format!("read_lambdas: invalid lambda '{}': {e}", parts[1]))
        })?;
        if !val.is_finite() {
            return Err(to_savvy_err(format!(
                "read_lambdas: non-finite lambda '{}'",
                parts[1]
            )));
        }
        let col3 = parts.get(2).and_then(|s| s.parse::<f64>().ok());
        let col4 = parts.get(3).and_then(|s| s.parse::<f64>().ok());
        if let Some(idx) = match_java_lambda_row(&feats_snap, parts[0], col3, col4) {
            lam_java[idx] = val;
            matched_rows += 1;
        }
    }
    if feature_rows > 0 && matched_rows == 0 {
        return Err(to_savvy_err(
            "read_lambdas: no feature rows in file matched this XMaxentSpace",
        ));
    }
    let lam = convert_java_to_xmax_lambdas(meta, &lam_java).map_err(to_savvy_err)?;
    space.set_lambdas(&lam).map_err(to_savvy_err)?;
    space.set_linear_predictor().map_err(to_savvy_err)?;
    space.set_density().map_err(to_savvy_err)?;
    Ok(OwnedRealSexp::try_from_slice(&lam)?.into())
}

#[savvy]
pub fn ffi_evaluate_predictions(
    presence: RealSexp,
    background: RealSexp,
    n_bootstrap: i32,
    max_omission: f64,
    seed: i32,
) -> savvy::Result<Sexp> {
    if seed < 0 {
        return Err(to_savvy_err("seed must be a non-negative integer"));
    }
    let pres = presence.as_slice();
    let bg = background.as_slice();
    let ev = ModelEvaluation::evaluate(pres, bg).map_err(to_savvy_err)?;
    let tss = ModelEvaluation::tss(pres, bg).map_err(to_savvy_err)?;
    let (proc_ratio, proc_sd, proc_p) = if n_bootstrap > 0 {
        let pr = ModelEvaluation::partial_roc(
            pres,
            bg,
            max_omission,
            n_bootstrap as usize,
            0.5,
            seed as u64,
        )
        .map_err(to_savvy_err)?;
        (pr.auc_ratio_mean, pr.auc_ratio_sd, pr.p_value)
    } else {
        (f64::NAN, f64::NAN, f64::NAN)
    };
    let mut out = OwnedListSexp::new(15, true)?;
    let _ = out.set_name_and_value(0, "auc", OwnedRealSexp::try_from_scalar(ev.auc)?);
    let _ = out.set_name_and_value(1, "max_tss", OwnedRealSexp::try_from_scalar(tss.max_tss)?);
    let _ = out.set_name_and_value(2, "max_tss_thresh", OwnedRealSexp::try_from_scalar(tss.max_tss_thresh)?);
    let _ = out.set_name_and_value(3, "sensitivity", OwnedRealSexp::try_from_scalar(tss.sensitivity)?);
    let _ = out.set_name_and_value(4, "specificity", OwnedRealSexp::try_from_scalar(tss.specificity)?);
    let _ = out.set_name_and_value(5, "max_kappa", OwnedRealSexp::try_from_scalar(ev.max_kappa)?);
    let _ = out.set_name_and_value(6, "max_kappa_thresh", OwnedRealSexp::try_from_scalar(ev.max_kappa_thresh)?);
    let _ = out.set_name_and_value(7, "correlation", OwnedRealSexp::try_from_scalar(ev.correlation)?);
    let _ = out.set_name_and_value(8, "logloss", OwnedRealSexp::try_from_scalar(ev.logloss)?);
    let _ = out.set_name_and_value(9, "square_error", OwnedRealSexp::try_from_scalar(ev.square_error)?);
    let _ = out.set_name_and_value(10, "misclassification", OwnedRealSexp::try_from_scalar(ev.misclassification)?);
    let _ = out.set_name_and_value(11, "prevalence", OwnedRealSexp::try_from_scalar(ev.prevalence)?);
    let _ = out.set_name_and_value(12, "proc_auc_ratio", OwnedRealSexp::try_from_scalar(proc_ratio)?);
    let _ = out.set_name_and_value(13, "proc_auc_sd", OwnedRealSexp::try_from_scalar(proc_sd)?);
    let _ = out.set_name_and_value(14, "proc_p_value", OwnedRealSexp::try_from_scalar(proc_p)?);
    Ok(out.into())
}
