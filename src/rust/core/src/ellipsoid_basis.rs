//! LQP affine subspace extraction, PHC correlation bijection, and `B_p^+`
//! quotient canonicalization helpers for [`crate::ellipsoid_manifold`].

use std::collections::HashMap;

use maxentrust::FeaturedSpace;
use xmanifold_core::{
    AsymEllipsoidState, CorrPolyHyperbolic, Manifold, canonicalize_b_plus, lower_tri_mul_lt,
};

use crate::feature_gen::ExtendedFeatureMeta;

pub(crate) struct LqpBasis {
    pub(crate) d: usize,
    pub(crate) nf: usize,
    pub(crate) j_l: Vec<usize>,
    pub(crate) j_q: Vec<usize>,
    pub(crate) c0: Vec<f64>,
    pub(crate) cs: Vec<f64>,
    pub(crate) q_scale: Vec<f64>,
    pub(crate) p_idx: Vec<Option<usize>>,
    pub(crate) p_scale: Vec<f64>,
    pub(crate) lqp_cols: Vec<usize>,
    pub(crate) cont_var_indices: Vec<usize>,
}

impl LqpBasis {
    pub(crate) fn extract(
        meta: &[ExtendedFeatureMeta],
        is_categorical: &[bool],
    ) -> Result<Self, String> {
        let mut cont_var_indices = Vec::new();
        for (vi, &is_cat) in is_categorical.iter().enumerate() {
            if !is_cat {
                cont_var_indices.push(vi);
            }
        }
        let d = cont_var_indices.len();
        if d == 0 {
            return Err("space has no continuous environmental variables".to_string());
        }
        let mut vi_to_a = HashMap::new();
        for (a, &vi) in cont_var_indices.iter().enumerate() {
            vi_to_a.insert(vi, a);
        }

        let mut j_l = vec![None; d];
        let mut j_q = vec![None; d];
        let mut c0 = vec![0.0; d];
        let mut cs = vec![1.0; d];
        let mut q_scale = vec![1.0; d];
        let mut p_idx = vec![None; d * d];
        let mut p_scale = vec![1.0; d * d];

        for (j, m) in meta.iter().enumerate() {
            if m.kind == "linear" {
                if let (Some(vi), Some((c0_v, cs_v, _))) =
                    (m.var_index, m.eval.quadratic_affine_params())
                    && let Some(&a) = vi_to_a.get(&vi)
                {
                    j_l[a] = Some(j);
                    c0[a] = c0_v;
                    cs[a] = cs_v;
                }
            } else if m.kind == "quadratic" {
                if let (Some(vi), Some((_, _, qs_v))) =
                    (m.var_index, m.eval.quadratic_affine_params())
                    && let Some(&a) = vi_to_a.get(&vi)
                {
                    j_q[a] = Some(j);
                    q_scale[a] = qs_v;
                }
            } else if m.kind == "product"
                && let Some((v1, v2, ps_v)) = m.eval.product_affine_params()
                && let (Some(&a), Some(&b)) = (vi_to_a.get(&v1), vi_to_a.get(&v2))
            {
                let lo = a.min(b);
                let hi = a.max(b);
                p_idx[lo * d + hi] = Some(j);
                p_scale[lo * d + hi] = ps_v;
            }
        }

        let mut l_out = Vec::with_capacity(d);
        let mut q_out = Vec::with_capacity(d);
        for a in 0..d {
            let jl = j_l[a].ok_or_else(|| {
                "space must contain `linear` and `quadratic` features for all continuous variables"
                    .to_string()
            })?;
            let jq = j_q[a].ok_or_else(|| {
                "space must contain `linear` and `quadratic` features for all continuous variables"
                    .to_string()
            })?;
            l_out.push(jl);
            q_out.push(jq);
        }

        if d >= 2 {
            for a in 0..(d - 1) {
                for b in (a + 1)..d {
                    if p_idx[a * d + b].is_none() {
                        return Err(
                            "Riemannian correlated ellipsoid fit requires `product` features for all continuous variable pairs"
                                .to_string(),
                        );
                    }
                }
            }
        }

        let mut lqp_cols = Vec::with_capacity(2 * d + d * (d.saturating_sub(1)) / 2);
        lqp_cols.extend_from_slice(&l_out);
        lqp_cols.extend_from_slice(&q_out);
        for a in 0..d {
            for b in (a + 1)..d {
                if let Some(ip) = p_idx[a * d + b] {
                    lqp_cols.push(ip);
                }
            }
        }
        lqp_cols.sort_unstable();
        lqp_cols.dedup();

        Ok(Self {
            d,
            nf: meta.len(),
            j_l: l_out,
            j_q: q_out,
            c0,
            cs,
            q_scale,
            p_idx,
            p_scale,
            lqp_cols,
            cont_var_indices,
        })
    }

    pub(crate) fn write_lambdas(&self, mu_z: &[f64], om_z: &[f64], lam_out: &mut [f64]) {
        let d = self.d;
        lam_out.fill(0.0);
        for a in 0..d {
            let mut g_a = 0.0;
            for b in 0..d {
                g_a += om_z[b * d + a] * mu_z[b];
            }
            lam_out[self.j_l[a]] = g_a;
            lam_out[self.j_q[a]] = -0.5 * self.q_scale[a] * om_z[a * d + a];
        }
        for a in 0..d {
            for b in (a + 1)..d {
                if let Some(ip) = self.p_idx[a * d + b] {
                    lam_out[ip] = -self.p_scale[a * d + b] * om_z[b * d + a];
                }
            }
        }
    }

    pub(crate) fn eval_mu_om(
        &self,
        space: &mut FeaturedSpace,
        mu_z: &[f64],
        om_z: &[f64],
        grad_mu: Option<&mut [f64]>,
        grad_om: Option<&mut [f64]>,
    ) -> Result<f64, xmanifold_core::EvalError> {
        let d = self.d;
        let mut lam = vec![0.0; self.nf];
        self.write_lambdas(mu_z, om_z, &mut lam);

        if grad_mu.is_none() && grad_om.is_none() {
            let (nll, _) = space
                .eval_loss_only(&lam)
                .map_err(|_| xmanifold_core::EvalError::DomainError)?;
            return if nll.is_finite() {
                Ok(nll)
            } else {
                Err(xmanifold_core::EvalError::NonFinite)
            };
        }

        let mut g_sub = vec![0.0; self.lqp_cols.len()];
        let (nll, _) = space
            .eval_loss_and_grad(&lam, &self.lqp_cols, &mut g_sub)
            .map_err(|_| xmanifold_core::EvalError::DomainError)?;
        if !nll.is_finite() || g_sub.iter().any(|v| !v.is_finite()) {
            return Err(xmanifold_core::EvalError::NonFinite);
        }

        let mut g_full = vec![0.0; self.nf];
        for (&col, &gv) in self.lqp_cols.iter().zip(g_sub.iter()) {
            g_full[col] = gv;
        }

        if let Some(gm) = grad_mu {
            for a in 0..d {
                let mut s = 0.0;
                for b in 0..d {
                    s += om_z[b * d + a] * g_full[self.j_l[b]];
                }
                gm[a] = s;
            }
        }
        if let Some(go) = grad_om {
            go.fill(0.0);
            for a in 0..d {
                let g_la = g_full[self.j_l[a]];
                let g_qa = g_full[self.j_q[a]];
                go[a * d + a] = mu_z[a] * g_la - 0.5 * self.q_scale[a] * g_qa;
                for b in (a + 1)..d {
                    let g_lb = g_full[self.j_l[b]];
                    let g_pab = self.p_idx[a * d + b].map_or(0.0, |ip| g_full[ip]);
                    let val = 0.5
                        * (mu_z[a] * g_lb + mu_z[b] * g_la - self.p_scale[a * d + b] * g_pab);
                    go[b * d + a] = val;
                    go[a * d + b] = val;
                }
            }
        }
        Ok(nll)
    }
}

/// Result of [`phc_correlation`]: `(cor, cholesky, w, log_det)`.
pub type PhcCorResult = (Vec<f64>, Vec<f64>, Vec<f64>, f64);

/// Result of [`canonicalize_ellipsoid_b_plus`]: `(breadth_plus, breadth_minus, rotation)`.
pub type CanonicalEllipsoid = (Vec<f64>, Vec<f64>, Vec<f64>);

/// Bijection between PHC gnomonic coordinates `w` and correlation matrix `R`.
pub fn phc_correlation(
    d: usize,
    w: Option<&[f64]>,
    cor: Option<&[f64]>,
) -> Result<PhcCorResult, String> {
    let phc = CorrPolyHyperbolic::new(d).map_err(|e| e.to_string())?;
    let m = phc.ambient_dim();
    let w_vec = match (w, cor) {
        (Some(wv), _) => {
            if wv.len() != m {
                return Err(format!("w must have length {m}, got {}", wv.len()));
            }
            wv.to_vec()
        }
        (None, Some(rv)) => {
            if rv.len() != d * d {
                return Err(format!("cor must have length {}, got {}", d * d, rv.len()));
            }
            let mut out = vec![0.0; m];
            phc.from_corr(rv, &mut out).map_err(|e| e.to_string())?;
            out
        }
        (None, None) => vec![0.0; m],
    };
    let mut l_mat = vec![0.0; d * d];
    phc.to_cholesky(&w_vec, &mut l_mat).map_err(|e| e.to_string())?;
    let mut r_mat = vec![0.0; d * d];
    lower_tri_mul_lt(d, &l_mat, &mut r_mat);
    for i in 0..d {
        r_mat[i * d + i] = 1.0;
    }
    let log_det = 2.0 * (0..d).map(|i| l_mat[i * d + i].ln()).sum::<f64>();
    Ok((r_mat, l_mat, w_vec, log_det))
}

/// Canonicalize an asymmetric rotated ellipsoid under the `B_p^+` signed-permutation group.
pub fn canonicalize_ellipsoid_b_plus(
    p: usize,
    sigma_plus: &[f64],
    sigma_minus: &[f64],
    rot_colmajor: &[f64],
) -> Result<CanonicalEllipsoid, String> {
    let st = AsymEllipsoidState::new(
        p,
        rot_colmajor.to_vec(),
        sigma_minus.to_vec(),
        sigma_plus.to_vec(),
    )
    .map_err(|e| e.to_string())?;
    let canon = canonicalize_b_plus(&st).map_err(|e| e.to_string())?;
    Ok((canon.sigma_right, canon.sigma_left, canon.o_colmajor))
}
