//! Safe pure-Rust dense/matrix-free linear algebra helpers:
//! SPD Cholesky, Preconditioned Conjugate Gradient (PCG), and symmetric Jacobi
//! eigendecomposition for Fisher information rank and pseudoinverse.

/// Compute the lower-triangular Cholesky factor `L` (`A = L L^T`, column-major `k x k`)
/// for symmetric positive-definite `A`, adding progressive diagonal jitter only if needed.
pub fn cholesky_factor_spd(a: &[f64], k: usize) -> Result<Vec<f64>, String> {
    if a.len() != k * k {
        return Err(format!("Expected {}x{} matrix, got {}", k, k, a.len()));
    }
    if k == 0 {
        return Ok(Vec::new());
    }
    let max_diag = (0..k).fold(0.0_f64, |acc, i| acc.max(a[i * k + i].abs()));
    let diag_floor = (1e-14 * max_diag).max(1e-30);
    let mut jitter = 0.0_f64;
    let mut l = vec![0.0; k * k];

    for attempt in 0..7 {
        if attempt > 0 {
            jitter = if jitter == 0.0 {
                (1e-10 * max_diag).max(1e-12)
            } else {
                jitter * 100.0
            };
        }
        l.fill(0.0);
        let mut ok = true;
        for j in 0..k {
            let mut sum = a[j * k + j] + jitter;
            for p in 0..j {
                let ljp = l[p * k + j];
                sum -= ljp * ljp;
            }
            if sum <= diag_floor || !sum.is_finite() {
                ok = false;
                break;
            }
            let diag = sum.sqrt();
            l[j * k + j] = diag;
            let inv_diag = 1.0 / diag;
            for i in (j + 1)..k {
                let mut s = a[j * k + i];
                for p in 0..j {
                    s -= l[p * k + i] * l[p * k + j];
                }
                l[j * k + i] = s * inv_diag;
            }
        }
        if ok {
            return Ok(l);
        }
    }
    Err("Cholesky factorization failed even with diagonal ridge".to_string())
}

/// Compute `||L^{-1} b||_2^2 = b^T A^{-1} b` (squared Mahalanobis norm) via forward substitution.
pub fn cholesky_forward_norm_sq(l: &[f64], b: &[f64], k: usize) -> f64 {
    if k == 0 {
        return 0.0;
    }
    let mut y = vec![0.0_f64; k];
    let mut norm_sq = 0.0_f64;
    for i in 0..k {
        let mut s = b[i];
        for p in 0..i {
            s -= l[p * k + i] * y[p];
        }
        let yi = s / l[i * k + i];
        y[i] = yi;
        norm_sq += yi * yi;
    }
    norm_sq
}

/// Solve `A x = b` for symmetric positive-definite `A` (column-major `k x k`).
/// Adds tiny progressive diagonal ridge only if `A` is numerically semi-definite.
pub fn cholesky_solve_spd(a: &[f64], b: &[f64]) -> Result<Vec<f64>, String> {
    let k = b.len();
    if k == 0 {
        return Ok(Vec::new());
    }
    let l = cholesky_factor_spd(a, k)?;
    let sol = cholesky_backsub(&l, b, k);
    if sol.iter().all(|v| v.is_finite()) {
        Ok(sol)
    } else {
        Err("Cholesky back-substitution produced non-finite values".to_string())
    }
}

fn cholesky_backsub(l: &[f64], b: &[f64], k: usize) -> Vec<f64> {
    let mut y = vec![0.0; k];
    for i in 0..k {
        let mut s = b[i];
        for p in 0..i {
            s -= l[p * k + i] * y[p];
        }
        y[i] = s / l[i * k + i];
    }
    let mut x = vec![0.0; k];
    for i in (0..k).rev() {
        let mut s = y[i];
        for p in (i + 1)..k {
            s -= l[i * k + p] * x[p];
        }
        x[i] = s / l[i * k + i];
    }
    x
}

/// Matrix-free Preconditioned Conjugate Gradient solving `(A + diag_damp) x = b`.
pub fn pcg_solve<F>(
    k: usize,
    b: &[f64],
    diag_precond: &[f64],
    tol: f64,
    max_iter: usize,
    mut matvec: F,
) -> Result<(Vec<f64>, usize), String>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<(), String>,
{
    let mut x = vec![0.0; k];
    if k == 0 {
        return Ok((x, 0));
    }
    let mut r = b.to_vec();
    let mut z = vec![0.0; k];
    for i in 0..k {
        let d = diag_precond[i].max(1e-12);
        z[i] = r[i] / d;
    }
    let mut p = z.clone();
    let mut rz_old: f64 = r.iter().zip(z.iter()).map(|(&ri, &zi)| ri * zi).sum();
    let b_norm = b.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-16);
    let mut ap = vec![0.0; k];
    let mut iters = 0usize;

    for it in 0..max_iter.max(1) {
        iters = it + 1;
        matvec(&p, &mut ap)?;
        let pap: f64 = p.iter().zip(ap.iter()).map(|(&pi, &api)| pi * api).sum();
        if pap <= 1e-24 {
            break;
        }
        let alpha = rz_old / pap;
        for i in 0..k {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let r_norm = r.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if r_norm <= tol * b_norm {
            break;
        }
        for i in 0..k {
            let d = diag_precond[i].max(1e-12);
            z[i] = r[i] / d;
        }
        let rz_new: f64 = r.iter().zip(z.iter()).map(|(&ri, &zi)| ri * zi).sum();
        if rz_old.abs() <= 1e-30 {
            break;
        }
        let beta = rz_new / rz_old;
        for i in 0..k {
            p[i] = z[i] + beta * p[i];
        }
        rz_old = rz_new;
    }
    Ok((x, iters))
}

/// Symmetric Jacobi eigendecomposition returning `(eigenvalues_desc, V_col_major)`
/// for a symmetric `k x k` matrix `a`. Used for Fisher rank & pseudoinverse.
pub fn symmetric_jacobi_eigen(a: &[f64], k: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    if a.len() != k * k {
        return Err(format!("Expected {}x{} matrix, got {}", k, k, a.len()));
    }
    if k == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if !a.iter().all(|v| v.is_finite()) {
        return Err("symmetric_jacobi_eigen: input matrix contains NaN or Inf".to_string());
    }
    let mut d = vec![0.0; k * k];
    for p in 0..k {
        for q in p..k {
            let v = 0.5 * (a[p * k + q] + a[q * k + p]);
            d[p * k + q] = v;
            d[q * k + p] = v;
        }
    }
    let mut v = vec![0.0; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }

    let diag_scale = (0..k).fold(0.0_f64, |acc, i| acc.max(d[i * k + i].abs()));
    let tol = 1e-14 * diag_scale.max(1e-300);
    let max_sweeps = 60 * k * k.max(1);
    for _ in 0..max_sweeps {
        let mut p_max = 0usize;
        let mut q_max = 1.min(k - 1);
        let mut off_max = 0.0_f64;
        for p in 0..k {
            for q in (p + 1)..k {
                let val = d[q * k + p].abs();
                if val > off_max {
                    off_max = val;
                    p_max = p;
                    q_max = q;
                }
            }
        }
        if off_max <= tol {
            break;
        }
        jacobi_rotate(&mut d, &mut v, k, p_max, q_max);
    }

    let mut pairs: Vec<(f64, usize)> = (0..k).map(|i| (d[i * k + i], i)).collect();
    pairs.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
    let evals: Vec<f64> = pairs.iter().map(|&(ev, _)| ev).collect();
    let mut v_sorted = vec![0.0; k * k];
    for (new_col, &(_, old_col)) in pairs.iter().enumerate() {
        v_sorted[new_col * k..(new_col + 1) * k]
            .copy_from_slice(&v[old_col * k..(old_col + 1) * k]);
    }
    Ok((evals, v_sorted))
}

fn jacobi_rotate(d: &mut [f64], v: &mut [f64], k: usize, p: usize, q: usize) {
    let app = d[p * k + p];
    let aqq = d[q * k + q];
    let apq = d[q * k + p];
    let tau = (aqq - app) / (2.0 * apq);
    let t = if tau >= 0.0 {
        1.0 / (tau + (1.0 + tau * tau).sqrt())
    } else {
        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
    };
    let c = 1.0 / (1.0 + t * t).sqrt();
    let s = t * c;

    d[p * k + p] = app - t * apq;
    d[q * k + q] = aqq + t * apq;
    d[q * k + p] = 0.0;
    d[p * k + q] = 0.0;

    for r in 0..k {
        if r == p || r == q {
            continue;
        }
        let drp = d[p * k + r];
        let drq = d[q * k + r];
        let nrp = c * drp - s * drq;
        let nrq = s * drp + c * drq;
        d[p * k + r] = nrp;
        d[r * k + p] = nrp;
        d[q * k + r] = nrq;
        d[r * k + q] = nrq;
    }
    for r in 0..k {
        let vrp = v[p * k + r];
        let vrq = v[q * k + r];
        v[p * k + r] = c * vrp - s * vrq;
        v[q * k + r] = s * vrp + c * vrq;
    }
}

/// Rank-revealing symmetric pseudoinverse `A^+` and numerical rank using
/// eigenvalue threshold `tol = max(k, 1) * eps * max_eval`.
pub fn symmetric_pinv_and_rank(a: &[f64], k: usize) -> Result<(Vec<f64>, usize, Vec<f64>), String> {
    let (evals, v) = symmetric_jacobi_eigen(a, k)?;
    if k == 0 {
        return Ok((Vec::new(), 0, evals));
    }
    let max_ev = evals[0].max(0.0);
    if max_ev <= 0.0 {
        return Ok((vec![0.0; k * k], 0, evals));
    }
    let tol = (k as f64) * 1e-11 * max_ev;
    let mut rank = 0usize;
    let mut pinv = vec![0.0; k * k];
    for (col, &ev) in evals.iter().enumerate() {
        if ev > tol {
            rank += 1;
            let inv_ev = 1.0 / ev;
            let u = &v[col * k..(col + 1) * k];
            for i in 0..k {
                for j in i..k {
                    let delta = inv_ev * u[i] * u[j];
                    pinv[j * k + i] += delta;
                    if i != j {
                        pinv[i * k + j] += delta;
                    }
                }
            }
        }
    }
    Ok((pinv, rank, evals))
}

#[inline]
pub fn soft_threshold(z: f64, kappa: f64) -> f64 {
    if z > kappa {
        z - kappa
    } else if z < -kappa {
        z + kappa
    } else {
        0.0
    }
}

/// Exact 1D safeguarded Hebden secular solver for the Group-Lasso subproblem
/// `min_z 0.5 * z^T H z - r^T z + w_g * ||z||_2` given `H = Q * diag(evals) * Q^T`.
pub fn solve_group_secular_eigen(evals: &[f64], q_vecs: &[f64], rhs: &[f64], w_g: f64) -> Vec<f64> {
    let k = rhs.len();
    if k == 0 {
        return Vec::new();
    }
    let r_norm = rhs.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if r_norm <= w_g || r_norm == 0.0 {
        return vec![0.0; k];
    }

    let mut r_tilde = vec![0.0_f64; k];
    for i in 0..k {
        let mut acc = 0.0;
        let q_col = &q_vecs[i * k..(i + 1) * k];
        for a in 0..k {
            acc += q_col[a] * rhs[a];
        }
        r_tilde[i] = acc;
    }

    let mut z_tilde = vec![0.0_f64; k];
    if w_g <= 0.0 {
        for i in 0..k {
            z_tilde[i] = r_tilde[i] / evals[i].max(1e-15);
        }
    } else {
        let lam_max = evals[0].max(1e-15);
        let lam_min = evals[k - 1].max(1e-15);
        let mut u_lo = ((r_norm / w_g) - 1.0) / lam_max;
        let mut u_hi = ((r_norm / w_g) - 1.0) / lam_min;
        let mut u = u_lo;
        let w2 = w_g * w_g;
        if (u_hi - u_lo) <= 1e-14 * u_hi.abs().max(1e-300) {
            u = 0.5 * (u_lo + u_hi);
        } else {
            for _ in 0..25 {
                let mut f_u = -w2;
                let mut fp_u = 0.0_f64;
                for i in 0..k {
                    let lam_i = evals[i].max(1e-15);
                    let denom = 1.0 + u * lam_i;
                    let r2 = r_tilde[i] * r_tilde[i];
                    let inv2 = 1.0 / (denom * denom);
                    f_u += r2 * inv2;
                    fp_u -= 2.0 * lam_i * r2 * inv2 / denom;
                }
                if f_u.abs() <= 1e-14 * w2.max(1e-300)
                    || (u_hi - u_lo) <= 1e-13 * u.abs().max(u_lo.abs()).max(1e-300)
                {
                    break;
                }
                if f_u > 0.0 {
                    u_lo = u;
                } else {
                    u_hi = u;
                }
                let u_new = if fp_u < -1e-30 {
                    u - f_u / fp_u
                } else {
                    0.5 * (u_lo + u_hi)
                };
                u = if u_new <= u_lo || u_new >= u_hi {
                    0.5 * (u_lo + u_hi)
                } else {
                    u_new
                };
            }
        }
        for i in 0..k {
            let lam_i = evals[i].max(1e-15);
            z_tilde[i] = (u * r_tilde[i]) / (1.0 + u * lam_i);
        }
    }

    let mut z = vec![0.0_f64; k];
    for i in 0..k {
        let zt = z_tilde[i];
        let q_col = &q_vecs[i * k..(i + 1) * k];
        for a in 0..k {
            z[a] += q_col[a] * zt;
        }
    }
    z
}
