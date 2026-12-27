//! Pure-Rust extended spline basis math:
//! - `SmoothHinge`: C^2-smoothed hinge corner
//! - `BSplineBasis`: Cox-de Boor open B-splines with exact 2nd derivatives
//! - `ISplineBasis`: Ramsay (1988) monotone I-splines (`sign_constraint = +1/-1`)
//! - `NSplineBasis`: Orthogonal QR-projected natural cubic splines (`splines::ns(intercept = FALSE)`)

pub use crate::feature_gen::{
    ExtendedFeatureMeta, ExtendedFeatureSpec, GeneratedFeatures, generate_extended_features,
};
use crate::predict::smooth_hinge_raw;

/// C^2-smoothed hinge feature.
#[derive(Debug, Clone, Copy)]
pub struct SmoothHinge {
    pub min_knot: f64,
    pub max_knot: f64,
    pub delta: f64,
    pub reverse: bool,
}

impl SmoothHinge {
    pub fn eval(&self, x: f64) -> f64 {
        if !x.is_finite() {
            return if x.is_nan() { 0.0 } else if x.is_sign_positive() { 1.0 } else { 0.0 };
        }
        let span = (self.max_knot - self.min_knot).max(1e-12);
        let knot = if self.reverse { self.max_knot } else { self.min_knot };
        let halfw = 0.5 * self.delta.max(1e-6);
        let raw = if self.reverse {
            smooth_hinge_raw(2.0 * knot - x, knot, halfw) / span
        } else {
            smooth_hinge_raw(x, knot, halfw) / span
        };
        raw.clamp(0.0, 1.0)
    }
}

/// Open B-spline basis (Cox-de Boor Algorithm A2.2, Piegl & Tiller).
#[derive(Debug, Clone)]
pub struct BSplineBasis {
    pub knots: Vec<f64>,
    pub order: usize,
}

impl BSplineBasis {
    pub fn make(order: usize, vmin: f64, vmax: f64, interior: &[f64]) -> Self {
        let mut knots = Vec::with_capacity(interior.len() + 2 * order);
        for _ in 0..order {
            knots.push(vmin);
        }
        knots.extend_from_slice(interior);
        for _ in 0..order {
            knots.push(vmax);
        }
        Self { knots, order }
    }

    pub fn nbasis(&self) -> usize {
        self.knots.len().saturating_sub(self.order)
    }

    /// Evaluate B-spline basis of arbitrary order `ord <= self.order` on `self.knots`.
    pub fn eval_order(&self, x_in: f64, ord: usize, out: &mut [f64]) {
        let nb = self.knots.len().saturating_sub(ord);
        out.fill(0.0);
        if nb == 0 || ord == 0 || !x_in.is_finite() {
            return;
        }
        let lo = self.knots[0];
        let hi = self.knots[self.knots.len() - 1];
        if (hi - lo).abs() <= 1e-15 {
            out[0] = 1.0;
            return;
        }
        let x = x_in.clamp(lo, hi);
        let mut i = self.order.min(nb) - 1;
        while i + 1 < nb && self.knots[i + 1] <= x {
            i += 1;
        }
        if x == hi {
            while i > 0 && self.knots[i] == hi {
                i -= 1;
            }
        }
        let mut n = vec![0.0; ord];
        let mut l = vec![0.0; ord + 1];
        let mut r = vec![0.0; ord + 1];
        n[0] = 1.0;
        for j in 1..ord {
            l[j] = x - self.knots[i + 1 - j];
            r[j] = self.knots[i + j] - x;
            let mut saved = 0.0;
            for r_idx in 0..j {
                let den = r[r_idx + 1] + l[j - r_idx];
                let tmp = if den > 0.0 { n[r_idx] / den } else { 0.0 };
                n[r_idx] = saved + r[r_idx + 1] * tmp;
                saved = l[j - r_idx] * tmp;
            }
            n[j] = saved;
        }
        for (j, &nj) in n.iter().enumerate().take(ord) {
            let b = i as isize - (ord as isize) + 1 + (j as isize);
            if b >= 0 && (b as usize) < nb {
                out[b as usize] = nj;
            }
        }
    }

    pub fn eval(&self, x_in: f64, out: &mut [f64]) {
        self.eval_order(x_in, self.order, out);
    }

    /// First derivative `B'_{i, m}(x)` for `i = 0..self.nbasis()`.
    pub fn eval1(&self, x_in: f64, out: &mut [f64]) {
        let m = self.order;
        let nb = self.nbasis();
        out.fill(0.0);
        if m < 2 || nb == 0 || !x_in.is_finite() {
            return;
        }
        let nb1 = self.knots.len().saturating_sub(m - 1);
        let mut b1 = vec![0.0; nb1];
        self.eval_order(x_in, m - 1, &mut b1);
        for i in 0..nb {
            let den1 = self.knots[i + m - 1] - self.knots[i];
            let den2 = self.knots[i + m] - self.knots[i + 1];
            if den1 > 0.0 {
                out[i] += ((m - 1) as f64 / den1) * b1[i];
            }
            if den2 > 0.0 {
                out[i] -= ((m - 1) as f64 / den2) * b1[i + 1];
            }
        }
    }

    /// Second derivative `B''_{i, m}(x)` for `i = 0..self.nbasis()`.
    pub fn eval2(&self, x_in: f64, out: &mut [f64]) {
        let m = self.order;
        let nb = self.nbasis();
        out.fill(0.0);
        if m < 3 || nb == 0 || !x_in.is_finite() {
            return;
        }
        let nb1 = self.knots.len().saturating_sub(m - 1);
        let nb2 = self.knots.len().saturating_sub(m - 2);
        let mut b2 = vec![0.0; nb2];
        self.eval_order(x_in, m - 2, &mut b2);
        let mut d1 = vec![0.0; nb1];
        for j in 0..nb1 {
            let den1 = self.knots[j + m - 2] - self.knots[j];
            let den2 = self.knots[j + m - 1] - self.knots[j + 1];
            let c1 = (m - 2) as f64 / den1;
            let c2 = (m - 2) as f64 / den2;
            if den1 > 0.0 {
                d1[j] += c1 * b2[j];
            }
            if den2 > 0.0 {
                d1[j] -= c2 * b2[j + 1];
            }
        }
        for i in 0..nb {
            let den1 = self.knots[i + m - 1] - self.knots[i];
            let den2 = self.knots[i + m] - self.knots[i + 1];
            let c1 = (m - 1) as f64 / den1;
            let c2 = (m - 1) as f64 / den2;
            if den1 > 0.0 {
                out[i] += c1 * d1[i];
            }
            if den2 > 0.0 {
                out[i] -= c2 * d1[i + 1];
            }
        }
    }
}

/// Ramsay (1988) monotone I-spline basis rising from 0 at `vmin` to 1 at `vmax`.
#[derive(Debug, Clone)]
pub struct ISplineBasis {
    inner: BSplineBasis,
    nb: usize,
}

impl ISplineBasis {
    pub fn make(degree: usize, vmin: f64, vmax: f64, interior: &[f64]) -> Self {
        let m = degree + 2;
        let inner = BSplineBasis::make(m, vmin, vmax, interior);
        let nb = inner.nbasis().saturating_sub(1);
        Self { inner, nb }
    }

    pub fn nbasis(&self) -> usize {
        self.nb
    }

    pub fn eval(&self, x: f64, out: &mut [f64]) {
        let m_nb = self.inner.nbasis();
        let mut b = vec![0.0; m_nb];
        self.inner.eval(x, &mut b);
        let mut cum = 0.0;
        for j in (0..self.nb).rev() {
            cum += b[j + 1];
            out[j] = cum.clamp(0.0, 1.0);
        }
    }
}

/// Natural cubic spline basis matching `splines::ns(intercept = FALSE)`:
/// cubic B-splines with intercept column dropped and the two boundary
/// second-derivative constraints projected out via Householder QR.
#[derive(Debug, Clone)]
pub struct NSplineBasis {
    bs: BSplineBasis,
    vmin: f64,
    vmax: f64,
    m: Vec<f64>,
    ncol: usize,
}

impl NSplineBasis {
    pub fn make(vmin: f64, vmax: f64, interior: &[f64]) -> Self {
        let bs = BSplineBasis::make(4, vmin, vmax, interior);
        let nb0 = bs.nbasis().saturating_sub(1);
        if nb0 <= 2 || (vmax - vmin).abs() <= 1e-15 {
            return Self {
                bs,
                vmin,
                vmax,
                m: Vec::new(),
                ncol: 1,
            };
        }
        let ncol = nb0 - 2;
        let mut d2_lo = vec![0.0; nb0 + 1];
        let mut d2_hi = vec![0.0; nb0 + 1];
        bs.eval2(vmin, &mut d2_lo);
        bs.eval2(vmax, &mut d2_hi);

        // Matrix A is nb0 x 2: columns are B''(vmin) and B''(vmax) for cols 1..=nb0
        let mut a = vec![[0.0_f64; 2]; nb0];
        for r in 0..nb0 {
            a[r][0] = d2_lo[r + 1];
            a[r][1] = d2_hi[r + 1];
        }
        // Apply 2 Householder reflections to A and accumulate Q^T in qt (nb0 x nb0)
        let mut qt = vec![0.0_f64; nb0 * nb0];
        for i in 0..nb0 {
            qt[i * nb0 + i] = 1.0;
        }
        for col in 0..2 {
            let mut norm_sq = 0.0;
            for row in a.iter().take(nb0).skip(col) {
                norm_sq += row[col] * row[col];
            }
            let norm = norm_sq.sqrt();
            if norm <= 1e-15 {
                continue;
            }
            let alpha = if a[col][col] >= 0.0 { -norm } else { norm };
            let mut v = vec![0.0_f64; nb0 - col];
            v[0] = a[col][col] - alpha;
            for r in (col + 1)..nb0 {
                v[r - col] = a[r][col];
            }
            let v_norm_sq: f64 = v.iter().map(|&val| val * val).sum();
            if v_norm_sq <= 1e-30 {
                continue;
            }
            let tau = 2.0 / v_norm_sq;
            // Apply H = I - tau * v * v^T from the left to A[col..nb0, col..2]
            for c in col..2 {
                let mut dot = 0.0;
                for r in col..nb0 {
                    dot += v[r - col] * a[r][c];
                }
                for r in col..nb0 {
                    a[r][c] -= tau * dot * v[r - col];
                }
            }
            // Apply H from the left to qt[col..nb0, 0..nb0]
            for c in 0..nb0 {
                let mut dot = 0.0;
                for r in col..nb0 {
                    dot += v[r - col] * qt[r * nb0 + c];
                }
                for r in col..nb0 {
                    qt[r * nb0 + c] -= tau * dot * v[r - col];
                }
            }
        }

        let mut m = vec![0.0_f64; ncol * nb0];
        for j in 0..ncol {
            for k in 0..nb0 {
                m[j * nb0 + k] = qt[(j + 2) * nb0 + k];
            }
        }
        Self {
            bs,
            vmin,
            vmax,
            m,
            ncol,
        }
    }

    pub fn nbasis(&self) -> usize {
        self.ncol
    }

    pub fn eval(&self, x_in: f64, out: &mut [f64]) {
        self.eval_mode(x_in, true, out);
    }

    /// Evaluate natural spline basis with optional clamping to `[vmin, vmax]`.
    /// When `clamp == false`, extrapolates linearly with exact `C^1` boundary slope.
    pub fn eval_mode(&self, x_in: f64, clamp: bool, out: &mut [f64]) {
        out.fill(0.0);
        if !x_in.is_finite() {
            return;
        }
        if self.m.is_empty() {
            let span = (self.vmax - self.vmin).max(1e-12);
            let x_eff = if clamp {
                x_in.clamp(self.vmin, self.vmax)
            } else {
                x_in
            };
            out[0] = (x_eff - self.vmin) / span;
            return;
        }
        let nb0 = self.bs.nbasis() - 1;
        let mut b = vec![0.0; nb0 + 1];
        if clamp || (x_in >= self.vmin && x_in <= self.vmax) {
            self.bs.eval(x_in.clamp(self.vmin, self.vmax), &mut b);
            for j in 0..self.ncol {
                let mut acc = 0.0;
                for k in 0..nb0 {
                    acc += self.m[j * nb0 + k] * b[k + 1];
                }
                out[j] = acc;
            }
            return;
        }
        let anchor = if x_in < self.vmin {
            self.vmin
        } else {
            self.vmax
        };
        let dx = x_in - anchor;
        let mut db = vec![0.0; nb0 + 1];
        self.bs.eval(anchor, &mut b);
        self.bs.eval1(anchor, &mut db);
        for j in 0..self.ncol {
            let mut val = 0.0;
            let mut slope = 0.0;
            for k in 0..nb0 {
                let w = self.m[j * nb0 + k];
                val += w * b[k + 1];
                slope += w * db[k + 1];
            }
            out[j] = val + slope * dx;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nspline_unclamped_c1_extrapolation() {
        let knots = vec![0.0, 0.25, 0.5, 0.75, 1.0];
        let ns = NSplineBasis::make(0.0, 1.0, &knots);
        let nb = ns.nbasis();
        assert!(nb >= 2);
        let eps = 1e-6;
        let mut v_lo_in = vec![0.0; nb];
        let mut v_lo_at = vec![0.0; nb];
        let mut v_lo_out = vec![0.0; nb];
        ns.eval_mode(eps, false, &mut v_lo_in);
        ns.eval_mode(0.0, false, &mut v_lo_at);
        ns.eval_mode(-eps, false, &mut v_lo_out);

        let mut v_hi_in = vec![0.0; nb];
        let mut v_hi_at = vec![0.0; nb];
        let mut v_hi_out = vec![0.0; nb];
        ns.eval_mode(1.0 - eps, false, &mut v_hi_in);
        ns.eval_mode(1.0, false, &mut v_hi_at);
        ns.eval_mode(1.0 + eps, false, &mut v_hi_out);

        for j in 0..nb {
            let s_lo_in = (v_lo_in[j] - v_lo_at[j]) / eps;
            let s_lo_out = (v_lo_at[j] - v_lo_out[j]) / eps;
            assert!((s_lo_in - s_lo_out).abs() < 1e-4, "left C1 mismatch at {j}");
            let s_hi_in = (v_hi_at[j] - v_hi_in[j]) / eps;
            let s_hi_out = (v_hi_out[j] - v_hi_at[j]) / eps;
            assert!((s_hi_in - s_hi_out).abs() < 1e-4, "right C1 mismatch at {j}");
        }
    }
}
