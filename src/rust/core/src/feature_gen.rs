//! Extended feature generator supporting categorical `Binary` indicators,
//! monotone `ISpline` restrictions, `smooth_width` control, and intercept-free
//! `BSplineBasis` / QR-projected `NSplineBasis`.

use std::sync::{Arc, RwLock};

use maxentrust::Feature;

use crate::predict::{
    EnvScaleMode, ExtendedFeatureEval, VarTransform, mean_and_pop_sd, smooth_hinge_raw,
};
use crate::splines::{BSplineBasis, ISplineBasis, NSplineBasis};

/// Specification for generating extended basis features per variable.
#[derive(Debug, Clone)]
pub struct ExtendedFeatureSpec {
    pub types: Vec<String>,
    pub n_hinges: usize,
    pub n_thresholds: usize,
    pub n_splines: usize,
    pub spline_degree: usize,
    pub scale_mode: EnvScaleMode,
    pub smooth_width: f64,
    pub categorical: Vec<bool>,
    pub monotone: Vec<i8>,
    pub ispline_sign: i8,
    pub n_samples: usize,
}

impl Default for ExtendedFeatureSpec {
    fn default() -> Self {
        Self {
            types: vec!["linear".to_string(), "quadratic".to_string(), "hinge".to_string()],
            n_hinges: 10,
            n_thresholds: 10,
            n_splines: 6,
            spline_degree: 3,
            scale_mode: EnvScaleMode::Maxent,
            smooth_width: 1.0,
            categorical: Vec::new(),
            monotone: Vec::new(),
            ispline_sign: 1,
            n_samples: 0,
        }
    }
}

/// Per-feature metadata used by `xmaxent` optimizers, group-lasso & prediction.
#[derive(Debug, Clone)]
pub struct ExtendedFeatureMeta {
    pub name: String,
    pub kind: String,
    pub var_index: Option<usize>,
    pub sign_constraint: i8,
    pub requires_group: bool,
    pub eval: ExtendedFeatureEval,
}

pub type GeneratedFeatures = (Vec<Arc<RwLock<Feature>>>, Vec<ExtendedFeatureMeta>);

fn interior_knots(vmin: f64, vmax: f64, count: usize) -> Vec<f64> {
    if count == 0 || (vmax - vmin).abs() <= 1e-15 {
        return Vec::new();
    }
    (1..=count)
        .map(|i| vmin + (vmax - vmin) * (i as f64) / ((count + 1) as f64))
        .collect()
}

fn format_cat_label(v: f64) -> String {
    if (v - v.round()).abs() <= 1e-12 && v.abs() < 1e15 {
        format!("{}", v.round() as i64)
    } else {
        format!("{v}")
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_isplines(
    vi: usize,
    vname: &str,
    env_arc: &Arc<Vec<f64>>,
    vt: VarTransform,
    vmin: f64,
    vmax: f64,
    spec: &ExtendedFeatureSpec,
    sign_constraint: i8,
    feats: &mut Vec<Arc<RwLock<Feature>>>,
    meta: &mut Vec<ExtendedFeatureMeta>,
) {
    let n = env_arc.len();
    let ik = interior_knots(vmin, vmax, spec.n_splines.saturating_sub(spec.spline_degree));
    let basis = Arc::new(ISplineBasis::make(spec.spline_degree, vmin, vmax, &ik));
    let nb = basis.nbasis();
    let mut cols = vec![vec![0.0; n]; nb];
    let mut tmp = vec![0.0; nb];
    for (i, &x) in env_arc.iter().enumerate() {
        basis.eval(x, &mut tmp);
        for b in 0..nb {
            cols[b][i] = tmp[b];
        }
    }
    for (b, col) in cols.into_iter().enumerate() {
        let nm = format!("{vname}_ispl{b}");
        let mut f = Feature::new_linear(Arc::new(col), &nm, 0.0, 1.0);
        f.set_var_index(Some(vi));
        feats.push(Arc::new(RwLock::new(f)));
        meta.push(ExtendedFeatureMeta {
            name: nm,
            kind: "ispline".to_string(),
            var_index: Some(vi),
            sign_constraint,
            requires_group: false,
            eval: ExtendedFeatureEval::ISpline {
                vi,
                offset: vt.offset,
                scale: vt.scale,
                basis: Arc::clone(&basis),
                basis_idx: b,
                vmin,
                vmax,
            },
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_continuous_type(
    ftype: &str,
    vi: usize,
    vname: &str,
    env_arc: &Arc<Vec<f64>>,
    vt: VarTransform,
    vmin: f64,
    vmax: f64,
    spec: &ExtendedFeatureSpec,
    feats: &mut Vec<Arc<RwLock<Feature>>>,
    meta: &mut Vec<ExtendedFeatureMeta>,
    want_product: &mut bool,
) -> Result<(), String> {
    let n = env_arc.len();
    match ftype.trim().to_ascii_lowercase().as_str() {
        "linear" => {
            let lname = format!("{vname}_linear");
            if spec.scale_mode == EnvScaleMode::Maxent {
                let mut f = Feature::new_linear(Arc::clone(env_arc), &lname, vmin, vmax);
                f.set_var_index(Some(vi));
                feats.push(Arc::new(RwLock::new(f)));
                meta.push(ExtendedFeatureMeta {
                    name: lname,
                    kind: "linear".to_string(),
                    var_index: Some(vi),
                    sign_constraint: 0,
                    requires_group: false,
                    eval: ExtendedFeatureEval::Linear { vi, vmin, vmax },
                });
            } else {
                let mut f = Feature::new_linear(Arc::clone(env_arc), &lname, 0.0, 1.0);
                f.set_var_index(Some(vi));
                feats.push(Arc::new(RwLock::new(f)));
                meta.push(ExtendedFeatureMeta {
                    name: lname,
                    kind: "linear".to_string(),
                    var_index: Some(vi),
                    sign_constraint: 0,
                    requires_group: false,
                    eval: ExtendedFeatureEval::CenteredLinear { vi, vt },
                });
            }
        }
        "quadratic" => {
            let qname = format!("{vname}_quadratic");
            if spec.scale_mode == EnvScaleMode::Maxent {
                let mut f = Feature::new_quadratic(Arc::clone(env_arc), &qname, vmin, vmax);
                f.set_var_index(Some(vi));
                feats.push(Arc::new(RwLock::new(f)));
                meta.push(ExtendedFeatureMeta {
                    name: qname,
                    kind: "quadratic".to_string(),
                    var_index: Some(vi),
                    sign_constraint: 0,
                    requires_group: false,
                    eval: ExtendedFeatureEval::Quadratic { vi, vmin, vmax },
                });
            } else {
                let q_raw: Vec<f64> = env_arc.iter().map(|&z| z * z).collect();
                let (q_mean, q_sd) = mean_and_pop_sd(&q_raw);
                let q_col: Vec<f64> = q_raw.iter().map(|&v| (v - q_mean) / q_sd).collect();
                let mut f = Feature::new_linear(Arc::new(q_col), &qname, 0.0, 1.0);
                f.set_var_index(Some(vi));
                feats.push(Arc::new(RwLock::new(f)));
                meta.push(ExtendedFeatureMeta {
                    name: qname,
                    kind: "quadratic".to_string(),
                    var_index: Some(vi),
                    sign_constraint: 0,
                    requires_group: false,
                    eval: ExtendedFeatureEval::CenteredQuad {
                        vi,
                        vt,
                        q_mean,
                        q_sd,
                    },
                });
            }
        }
        "product" => {
            *want_product = true;
        }
        "threshold" => {
            if vmin < vmax && spec.n_thresholds > 0 {
                let denom = (spec.n_thresholds as f64) + 1.0;
                for k in 1..=spec.n_thresholds {
                    let thr = vmin + (vmax - vmin) * (k as f64) / denom;
                    let tname = format!("{vname}_threshold_{k}");
                    let mut f = Feature::new_threshold(Arc::clone(env_arc), &tname, thr);
                    f.set_var_index(Some(vi));
                    feats.push(Arc::new(RwLock::new(f)));
                    meta.push(ExtendedFeatureMeta {
                        name: tname,
                        kind: "threshold".to_string(),
                        var_index: Some(vi),
                        sign_constraint: 0,
                        requires_group: false,
                        eval: ExtendedFeatureEval::Threshold {
                            vi,
                            offset: vt.offset,
                            scale: vt.scale,
                            threshold: thr,
                            zmin: vmin,
                            zmax: vmax,
                        },
                    });
                }
            }
        }
        "hinge" => {
            if vmin < vmax && spec.n_hinges > 0 {
                let denom = (spec.n_hinges as f64) + 1.0;
                for k in 1..=spec.n_hinges {
                    let knot = vmin + (vmax - vmin) * (k as f64) / denom;
                    let fwd_name = format!("{vname}_hinge_fwd_{k}");
                    let mut fwd =
                        Feature::new_hinge(Arc::clone(env_arc), &fwd_name, knot, vmax, false)?;
                    fwd.set_var_index(Some(vi));
                    feats.push(Arc::new(RwLock::new(fwd)));
                    meta.push(ExtendedFeatureMeta {
                        name: fwd_name,
                        kind: "hinge".to_string(),
                        var_index: Some(vi),
                        sign_constraint: 0,
                        requires_group: false,
                        eval: ExtendedFeatureEval::Hinge {
                            vi,
                            offset: vt.offset,
                            scale: vt.scale,
                            min_knot: knot,
                            max_knot: vmax,
                            reverse: false,
                            zmin: vmin,
                            zmax: vmax,
                        },
                    });

                    let rev_name = format!("{vname}_hinge_rev_{k}");
                    let mut rev =
                        Feature::new_hinge(Arc::clone(env_arc), &rev_name, vmin, knot, true)?;
                    rev.set_var_index(Some(vi));
                    feats.push(Arc::new(RwLock::new(rev)));
                    meta.push(ExtendedFeatureMeta {
                        name: rev_name,
                        kind: "hinge".to_string(),
                        var_index: Some(vi),
                        sign_constraint: 0,
                        requires_group: false,
                        eval: ExtendedFeatureEval::Hinge {
                            vi,
                            offset: vt.offset,
                            scale: vt.scale,
                            min_knot: vmin,
                            max_knot: knot,
                            reverse: true,
                            zmin: vmin,
                            zmax: vmax,
                        },
                    });
                }
            }
        }
        "smooth_hinge" => {
            if vmin < vmax && spec.n_hinges > 0 {
                let delta = (vmax - vmin) / ((spec.n_hinges as f64) + 1.0);
                for k in 1..=spec.n_hinges {
                    let knot = vmin + delta * (k as f64);
                    let max_hw = (knot - vmin).min(vmax - knot);
                    let halfw = (0.5 * delta * spec.smooth_width).min(max_hw).max(1e-12);

                    let fwd_col: Vec<f64> = env_arc
                        .iter()
                        .map(|&x| smooth_hinge_raw(x, knot, halfw) / (vmax - knot))
                        .collect();
                    let fwd_name = format!("{vname}_shinge_fwd_{k}");
                    let mut f_fwd = Feature::new_linear(Arc::new(fwd_col), &fwd_name, 0.0, 1.0);
                    f_fwd.set_var_index(Some(vi));
                    feats.push(Arc::new(RwLock::new(f_fwd)));
                    meta.push(ExtendedFeatureMeta {
                        name: fwd_name,
                        kind: "smooth_hinge".to_string(),
                        var_index: Some(vi),
                        sign_constraint: 0,
                        requires_group: false,
                        eval: ExtendedFeatureEval::SmoothHinge {
                            vi,
                            offset: vt.offset,
                            scale: vt.scale,
                            knot,
                            halfw,
                            vmin,
                            vmax,
                            reverse: false,
                        },
                    });

                    let rev_col: Vec<f64> = env_arc
                        .iter()
                        .map(|&x| smooth_hinge_raw(2.0 * knot - x, knot, halfw) / (knot - vmin))
                        .collect();
                    let rev_name = format!("{vname}_shinge_rev_{k}");
                    let mut f_rev = Feature::new_linear(Arc::new(rev_col), &rev_name, 0.0, 1.0);
                    f_rev.set_var_index(Some(vi));
                    feats.push(Arc::new(RwLock::new(f_rev)));
                    meta.push(ExtendedFeatureMeta {
                        name: rev_name,
                        kind: "smooth_hinge".to_string(),
                        var_index: Some(vi),
                        sign_constraint: 0,
                        requires_group: false,
                        eval: ExtendedFeatureEval::SmoothHinge {
                            vi,
                            offset: vt.offset,
                            scale: vt.scale,
                            knot,
                            halfw,
                            vmin,
                            vmax,
                            reverse: true,
                        },
                    });
                }
            }
        }
        "ispline" => {
            emit_isplines(
                vi,
                vname,
                env_arc,
                vt,
                vmin,
                vmax,
                spec,
                spec.ispline_sign,
                feats,
                meta,
            );
        }
        "bspline" => {
            let order = spec.spline_degree + 1;
            let n_int = spec.n_splines.saturating_sub(spec.spline_degree);
            let ik = interior_knots(vmin, vmax, n_int);
            let basis = Arc::new(BSplineBasis::make(order, vmin, vmax, &ik));
            let nb_raw = basis.nbasis();
            if nb_raw > 1 {
                let mut cols = vec![vec![0.0; n]; nb_raw];
                let mut tmp = vec![0.0; nb_raw];
                for (i, &x) in env_arc.iter().enumerate() {
                    basis.eval(x, &mut tmp);
                    for b in 1..nb_raw {
                        cols[b][i] = tmp[b];
                    }
                }
                for (out_idx, col) in cols.into_iter().skip(1).enumerate() {
                    let raw_b = out_idx + 1;
                    let nm = format!("{vname}_bspl{out_idx}");
                    let mut f = Feature::new_linear(Arc::new(col), &nm, 0.0, 1.0);
                    f.set_var_index(Some(vi));
                    feats.push(Arc::new(RwLock::new(f)));
                    meta.push(ExtendedFeatureMeta {
                        name: nm,
                        kind: "bspline".to_string(),
                        var_index: Some(vi),
                        sign_constraint: 0,
                        requires_group: true,
                        eval: ExtendedFeatureEval::BSpline {
                            vi,
                            offset: vt.offset,
                            scale: vt.scale,
                            basis: Arc::clone(&basis),
                            basis_idx: raw_b,
                            vmin,
                            vmax,
                        },
                    });
                }
            }
        }
        "nspline" => {
            let n_int = spec.n_splines.saturating_sub(1);
            let ik = interior_knots(vmin, vmax, n_int);
            let basis = Arc::new(NSplineBasis::make(vmin, vmax, &ik));
            let nb = basis.nbasis();
            let mut cols = vec![vec![0.0; n]; nb];
            let mut tmp = vec![0.0; nb];
            for (i, &x) in env_arc.iter().enumerate() {
                basis.eval(x, &mut tmp);
                for b in 0..nb {
                    cols[b][i] = tmp[b];
                }
            }
            for (b, col) in cols.into_iter().enumerate() {
                let nm = format!("{vname}_nspl{b}");
                let mut f = Feature::new_linear(Arc::new(col), &nm, 0.0, 1.0);
                f.set_var_index(Some(vi));
                feats.push(Arc::new(RwLock::new(f)));
                meta.push(ExtendedFeatureMeta {
                    name: nm,
                    kind: "nspline".to_string(),
                    var_index: Some(vi),
                    sign_constraint: 0,
                    requires_group: true,
                    eval: ExtendedFeatureEval::NSpline {
                        vi,
                        offset: vt.offset,
                        scale: vt.scale,
                        basis: Arc::clone(&basis),
                        basis_idx: b,
                        vmin,
                        vmax,
                    },
                });
            }
        }
        other => {
            return Err(format!("Unsupported extended feature type '{other}'"));
        }
    }
    Ok(())
}

/// Generate extended features + metadata from column-major environmental vectors.
pub fn generate_extended_features(
    vars: &[Vec<f64>],
    names: &[String],
    spec: &ExtendedFeatureSpec,
) -> Result<GeneratedFeatures, String> {
    if vars.is_empty() || vars.len() != names.len() {
        return Err("vars and names must be non-empty and have equal length".to_string());
    }
    if !spec.smooth_width.is_finite() || spec.smooth_width <= 0.0 {
        return Err("smooth_width must be finite and > 0".to_string());
    }
    let n = vars[0].len();
    if n == 0 {
        return Err("Environmental variable vectors must be non-empty".to_string());
    }
    for (vi, v) in vars.iter().enumerate() {
        if v.len() != n {
            return Err("All environmental variable vectors must have identical length".to_string());
        }
        if v.iter().any(|&val| !val.is_finite()) {
            return Err(format!("Environmental variable '{}' contains NA/NaN/Inf", names[vi]));
        }
    }

    let mut feats: Vec<Arc<RwLock<Feature>>> = Vec::new();
    let mut meta: Vec<ExtendedFeatureMeta> = Vec::new();
    let mut env_arcs: Vec<Arc<Vec<f64>>> = Vec::with_capacity(vars.len());
    let mut vts: Vec<VarTransform> = Vec::with_capacity(vars.len());
    let mut mins: Vec<f64> = Vec::with_capacity(vars.len());
    let mut maxs: Vec<f64> = Vec::with_capacity(vars.len());
    let mut is_cats = vec![false; vars.len()];
    let mut monos = vec![0_i8; vars.len()];
    let mut want_product = false;

    let resolved_types: Vec<String> = if spec.types.len() == 1 {
        let t0 = spec.types[0].trim().to_ascii_lowercase();
        if t0 == "auto" || t0 == "auto_3.3" {
            maxentrust::java_compat::autofeature_types(spec.n_samples, t0 == "auto_3.3")
                .into_iter()
                .map(str::to_string)
                .collect()
        } else {
            spec.types.clone()
        }
    } else {
        spec.types.clone()
    };

    for (vi, raw_env) in vars.iter().enumerate() {
        let is_cat = spec.categorical.get(vi).copied().unwrap_or(false);
        let mono = spec.monotone.get(vi).copied().unwrap_or(0);
        if is_cat && mono != 0 {
            return Err(format!(
                "categorical variable '{}' cannot be monotone",
                names[vi]
            ));
        }
        is_cats[vi] = is_cat;
        monos[vi] = mono;
        let vname = &names[vi];

        if is_cat {
            let raw_arc = Arc::new(raw_env.clone());
            let mut cats = raw_env.clone();
            cats.sort_by(f64::total_cmp);
            cats.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
            for &cat_val in &cats {
                let bname = format!("({vname}={})", format_cat_label(cat_val));
                let mut f = Feature::new_binary(Arc::clone(&raw_arc), &bname, cat_val);
                f.set_var_index(Some(vi));
                feats.push(Arc::new(RwLock::new(f)));
                meta.push(ExtendedFeatureMeta {
                    name: bname,
                    kind: "binary".to_string(),
                    var_index: Some(vi),
                    sign_constraint: 0,
                    requires_group: false,
                    eval: ExtendedFeatureEval::Binary {
                        vi,
                        target: cat_val,
                    },
                });
            }
            env_arcs.push(raw_arc);
            vts.push(VarTransform {
                offset: 0.0,
                scale: 1.0,
                zmin: cats[0],
                zmax: *cats.last().unwrap_or(&cats[0]),
            });
            mins.push(cats[0]);
            maxs.push(*cats.last().unwrap_or(&cats[0]));
            continue;
        }

        let (vt, scaled_env) = VarTransform::fit(raw_env, spec.scale_mode);
        let vmin = vt.zmin;
        let vmax = vt.zmax;
        let env_arc = Arc::new(scaled_env);
        env_arcs.push(Arc::clone(&env_arc));
        vts.push(vt);
        mins.push(vmin);
        maxs.push(vmax);

        if mono != 0 {
            emit_isplines(
                vi,
                vname,
                &env_arc,
                vt,
                vmin,
                vmax,
                spec,
                mono,
                &mut feats,
                &mut meta,
            );
            continue;
        }

        for t in &resolved_types {
            emit_continuous_type(
                t,
                vi,
                vname,
                &env_arc,
                vt,
                vmin,
                vmax,
                spec,
                &mut feats,
                &mut meta,
                &mut want_product,
            )?;
        }
    }

    if want_product && vars.len() >= 2 {
        for i in 0..vars.len() {
            if is_cats[i] || monos[i] != 0 {
                continue;
            }
            for j in (i + 1)..vars.len() {
                if is_cats[j] || monos[j] != 0 {
                    continue;
                }
                let pname = format!("{}_x_{}", names[i], names[j]);
                if spec.scale_mode == EnvScaleMode::Maxent {
                    let mut f = Feature::new_product(
                        Arc::clone(&env_arcs[i]),
                        Arc::clone(&env_arcs[j]),
                        &pname,
                        mins[i],
                        maxs[i],
                        mins[j],
                        maxs[j],
                    )?;
                    f.set_var_index(Some(i));
                    f.set_var_index2(Some(j));
                    feats.push(Arc::new(RwLock::new(f)));
                    meta.push(ExtendedFeatureMeta {
                        name: pname,
                        kind: "product".to_string(),
                        var_index: None,
                        sign_constraint: 0,
                        requires_group: false,
                        eval: ExtendedFeatureEval::Product {
                            vi1: i,
                            vmin1: mins[i],
                            vmax1: maxs[i],
                            vi2: j,
                            vmin2: mins[j],
                            vmax2: maxs[j],
                        },
                    });
                } else {
                    let p_raw: Vec<f64> = env_arcs[i]
                        .iter()
                        .zip(env_arcs[j].iter())
                        .map(|(&a, &b)| a * b)
                        .collect();
                    let (p_mean, p_sd) = mean_and_pop_sd(&p_raw);
                    let p_col: Vec<f64> = p_raw.iter().map(|&v| (v - p_mean) / p_sd).collect();
                    let mut f = Feature::new_linear(Arc::new(p_col), &pname, 0.0, 1.0);
                    f.set_var_index(Some(i));
                    f.set_var_index2(Some(j));
                    feats.push(Arc::new(RwLock::new(f)));
                    meta.push(ExtendedFeatureMeta {
                        name: pname,
                        kind: "product".to_string(),
                        var_index: None,
                        sign_constraint: 0,
                        requires_group: false,
                        eval: ExtendedFeatureEval::CenteredProduct {
                            vi1: i,
                            vt1: vts[i],
                            vi2: j,
                            vt2: vts[j],
                            p_mean,
                            p_sd,
                        },
                    });
                }
            }
        }
    }

    Ok((feats, meta))
}

pub(crate) fn java_kind_multipliers(feature_kinds: &[String], sample_cnt: usize) -> Vec<f64> {
    let has_quad = feature_kinds.iter().any(|k| k == "quadratic");
    let has_prod = feature_kinds.iter().any(|k| k == "product");
    feature_kinds
        .iter()
        .map(|k| {
            let fk = match k.as_str() {
                "hinge" | "smooth_hinge" => maxentrust::FeatureKind::Hinge {
                    min_knot: 0.0,
                    max_knot: 1.0,
                    reverse: false,
                },
                "threshold" => maxentrust::FeatureKind::Threshold { threshold: 0.5 },
                "binary" => maxentrust::FeatureKind::Binary { target: 1.0 },
                _ => maxentrust::FeatureKind::Linear,
            };
            maxentrust::java_compat::java_base_beta(&fk, sample_cnt, has_quad, has_prod)
        })
        .collect()
}
