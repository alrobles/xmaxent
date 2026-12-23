use maxentrust::java_compat::{match_java_lambda_row, write_lambdas_java};
use maxentrust::{Feature, FeaturedSpace, ModelEvaluation};
use savvy::{OwnedListSexp, OwnedRealSexp, RealSexp, Sexp, savvy};
use xmaxentrust_core::ExtendedFeatureMeta;

use crate::helpers::to_savvy_err;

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
    if lambdas.is_empty() {
        return write_lambdas_java(space, path).map_err(to_savvy_err);
    }
    let saved = space.lambdas_slice().to_vec();
    let res = (|| -> Result<(), String> {
        space.set_lambdas(lambdas.as_slice())?;
        space.set_linear_predictor()?;
        space.set_density()?;
        write_lambdas_java(space, path)
    })();
    let _ = space.set_lambdas(&saved);
    let _ = space.set_linear_predictor();
    let _ = space.set_density();
    res.map_err(to_savvy_err)
}

pub(crate) fn read_space_lambdas(space: &mut FeaturedSpace, path: &str) -> savvy::Result<Sexp> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| to_savvy_err(format!("read_lambdas: cannot read '{path}': {e}")))?;
    let mut feats_snap: Vec<Feature> = Vec::with_capacity(space.features().len());
    for arc in space.features() {
        let g = arc
            .read()
            .map_err(|_| to_savvy_err("MaxentFeature lock poisoned"))?;
        feats_snap.push(g.clone());
    }
    let mut lam = vec![0.0_f64; feats_snap.len()];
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
        let val = parts[1].parse::<f64>().map_err(|e| {
            to_savvy_err(format!("read_lambdas: invalid lambda '{}': {e}", parts[1]))
        })?;
        let col3 = parts.get(2).and_then(|s| s.parse::<f64>().ok());
        let col4 = parts.get(3).and_then(|s| s.parse::<f64>().ok());
        if let Some(idx) = match_java_lambda_row(&feats_snap, parts[0], col3, col4) {
            lam[idx] = val;
        }
    }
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
            seed.max(0) as u64,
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
