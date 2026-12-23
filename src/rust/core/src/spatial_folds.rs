//! Deterministic PRNG, unit-sphere chord & Euclidean spatial fold
//! partitioning, and stratified reference subsampling for AOA calibration.

const R_EARTH_KM: f64 = 6371.0088;

pub(crate) struct SplitMix64(pub u64);

impl SplitMix64 {
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub(crate) fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64)
    }

    pub(crate) fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

pub(crate) fn type7_quantile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

pub(crate) fn spatial_dist(x1: f64, y1: f64, x2: f64, y2: f64, lonlat: bool) -> f64 {
    if !lonlat {
        let dx = x1 - x2;
        let dy = y1 - y2;
        return (dx * dx + dy * dy).sqrt();
    }
    let rad = std::f64::consts::PI / 180.0;
    let dlat = (y2 - y1) * rad;
    let dlon = (x2 - x1) * rad;
    let a = (0.5 * dlat).sin().powi(2)
        + (y1 * rad).cos() * (y2 * rad).cos() * (0.5 * dlon).sin().powi(2);
    2.0 * R_EARTH_KM * a.clamp(0.0, 1.0).sqrt().asin()
}

/// Partition `(lon, lat)` coordinates into `k` spatially balanced folds using
/// unit-sphere chord coordinates (`lonlat = true`) or z-standardized Euclidean
/// coordinates (`lonlat = false`) via deterministic k-means++.
pub fn compute_spatial_folds(
    lon: &[f64],
    lat: &[f64],
    lonlat: bool,
    k: usize,
    seed: u64,
) -> Result<Vec<i32>, String> {
    let n = lon.len();
    if lat.len() != n || n < k || k < 2 {
        return Err("coords must have >= k rows and k >= 2".to_string());
    }
    if lon.iter().any(|v| !v.is_finite()) || lat.iter().any(|v| !v.is_finite()) {
        return Err("coords must contain finite values".to_string());
    }
    let dim = if lonlat { 3 } else { 2 };
    let mut pts = vec![0.0_f64; n * dim];
    if lonlat {
        if lon.iter().any(|&v| !(-180.0..=360.0).contains(&v))
            || lat.iter().any(|&v| !(-90.0..=90.0).contains(&v))
        {
            return Err("lonlat coordinates must have lon in [-180, 360] and lat in [-90, 90]".to_string());
        }
        let rad = std::f64::consts::PI / 180.0;
        for i in 0..n {
            let mut lon_c = lon[i];
            if lon_c > 180.0 {
                lon_c -= 360.0;
            }
            if (lon_c + 180.0).abs() <= 1e-12 {
                lon_c = 180.0;
            }
            let lat_c = lat[i];
            let lr = lon_c * rad;
            let pr = lat_c * rad;
            let (mut cx, mut cy, mut cz) = (pr.cos() * lr.cos(), pr.cos() * lr.sin(), pr.sin());
            if (lat_c.abs() - 90.0).abs() <= 1e-12 {
                cx = 0.0;
                cy = 0.0;
                cz = lat_c.signum();
            } else if (lon_c.abs() - 180.0).abs() <= 1e-12 {
                cy = 0.0;
                cx = -pr.cos();
            } else if lon_c == 0.0 {
                cy = 0.0;
            }
            if lat_c == 0.0 {
                cz = 0.0;
            }
            pts[i * 3] = cx;
            pts[i * 3 + 1] = cy;
            pts[i * 3 + 2] = cz;
        }
    } else {
        let mx = lon.iter().sum::<f64>() / (n as f64);
        let my = lat.iter().sum::<f64>() / (n as f64);
        let sx = (lon.iter().map(|&v| (v - mx).powi(2)).sum::<f64>() / (n as f64))
            .sqrt()
            .max(1e-12);
        let sy = (lat.iter().map(|&v| (v - my).powi(2)).sum::<f64>() / (n as f64))
            .sqrt()
            .max(1e-12);
        for i in 0..n {
            pts[i * 2] = (lon[i] - mx) / sx;
            pts[i * 2 + 1] = (lat[i] - my) / sy;
        }
    }

    let mut uniq_reps: Vec<usize> = Vec::new();
    for i in 0..n {
        let pi = &pts[i * dim..(i + 1) * dim];
        let seen = uniq_reps.iter().any(|&u| {
            let pu = &pts[u * dim..(u + 1) * dim];
            (0..dim).all(|d| (pi[d] - pu[d]).abs() <= 1e-12)
        });
        if !seen {
            uniq_reps.push(i);
            if uniq_reps.len() > k {
                break;
            }
        }
    }
    if uniq_reps.len() < k {
        return Err(format!(
            "Cannot build {k} spatial folds from {} unique coordinate(s)",
            uniq_reps.len()
        ));
    }

    let mut rng = SplitMix64(seed);
    let mut best_sse = f64::INFINITY;
    let mut best_assign = vec![1_i32; n];

    for _restart in 0..10 {
        let mut centers = vec![0.0_f64; k * dim];
        let first = rng.gen_range(n);
        centers[0..dim].copy_from_slice(&pts[first * dim..(first + 1) * dim]);
        let mut min_d2 = vec![f64::INFINITY; n];
        for c in 1..k {
            let prev = &centers[(c - 1) * dim..c * dim];
            let mut sum_d2 = 0.0;
            for i in 0..n {
                let pi = &pts[i * dim..(i + 1) * dim];
                let d2 = (0..dim).map(|d| (pi[d] - prev[d]).powi(2)).sum::<f64>();
                if d2 < min_d2[i] {
                    min_d2[i] = d2;
                }
                sum_d2 += min_d2[i];
            }
            let pick = if sum_d2 <= 0.0 {
                rng.gen_range(n)
            } else {
                let target = rng.next_f64() * sum_d2;
                let mut acc = 0.0;
                let mut idx = n - 1;
                for (i, &d2) in min_d2.iter().enumerate() {
                    acc += d2;
                    if acc >= target {
                        idx = i;
                        break;
                    }
                }
                idx
            };
            centers[c * dim..(c + 1) * dim].copy_from_slice(&pts[pick * dim..(pick + 1) * dim]);
        }

        let mut assign = vec![0usize; n];
        let mut counts = vec![0usize; k];
        for _iter in 0..80 {
            let mut changed = false;
            counts.fill(0);
            for i in 0..n {
                let pi = &pts[i * dim..(i + 1) * dim];
                let mut best_c = 0usize;
                let mut best_d = f64::INFINITY;
                for c in 0..k {
                    let cc = &centers[c * dim..(c + 1) * dim];
                    let d2 = (0..dim).map(|d| (pi[d] - cc[d]).powi(2)).sum::<f64>();
                    if d2 < best_d {
                        best_d = d2;
                        best_c = c;
                    }
                }
                if assign[i] != best_c {
                    assign[i] = best_c;
                    changed = true;
                }
                counts[best_c] += 1;
            }
            if !changed {
                break;
            }
            centers.fill(0.0);
            for i in 0..n {
                let c = assign[i];
                for d in 0..dim {
                    centers[c * dim + d] += pts[i * dim + d];
                }
            }
            for c in 0..k {
                if counts[c] > 0 {
                    let inv = 1.0 / (counts[c] as f64);
                    for d in 0..dim {
                        centers[c * dim + d] *= inv;
                    }
                } else {
                    let far = (0..n)
                        .max_by(|&a, &b| {
                            let da = (0..dim)
                                .map(|d| (pts[a * dim + d] - centers[assign[a] * dim + d]).powi(2))
                                .sum::<f64>();
                            let db = (0..dim)
                                .map(|d| (pts[b * dim + d] - centers[assign[b] * dim + d]).powi(2))
                                .sum::<f64>();
                            da.total_cmp(&db)
                        })
                        .unwrap_or(0);
                    centers[c * dim..(c + 1) * dim].copy_from_slice(&pts[far * dim..(far + 1) * dim]);
                    assign[far] = c;
                }
            }
        }
        let sse: f64 = (0..n)
            .map(|i| {
                let c = assign[i];
                (0..dim).map(|d| (pts[i * dim + d] - centers[c * dim + d]).powi(2)).sum::<f64>()
            })
            .sum();
        if sse < best_sse {
            best_sse = sse;
            best_assign = assign.iter().map(|&c| (c + 1) as i32).collect();
        }
    }
    Ok(best_assign)
}

pub(crate) fn stratified_subsample(cand: &[usize], folds: &[i32], max_ref: usize, seed: u64) -> Vec<usize> {
    if max_ref == 0 || cand.len() <= max_ref.max(16) {
        return (0..cand.len()).collect();
    }
    let target = max_ref.max(16);
    let mut rng = SplitMix64(seed);
    let mut order: Vec<usize> = (0..cand.len()).collect();
    for i in (1..order.len()).rev() {
        let j = rng.gen_range(i + 1);
        order.swap(i, j);
    }
    let mut uniq_f = folds.to_vec();
    uniq_f.sort_unstable();
    uniq_f.dedup();
    let mut selected = Vec::with_capacity(target);
    for &f in &uniq_f {
        let mut bucket: Vec<usize> = order.iter().copied().filter(|&p| folds[p] == f).collect();
        let take = ((bucket.len() as f64) / (cand.len() as f64) * (target as f64)).round() as usize;
        let take = take.max(1).min(bucket.len());
        selected.extend(bucket.drain(..take));
    }
    if selected.len() < target {
        let mut used = vec![false; cand.len()];
        for &p in &selected {
            used[p] = true;
        }
        for &p in &order {
            if !used[p] {
                selected.push(p);
                if selected.len() == target {
                    break;
                }
            }
        }
    }
    selected.truncate(target);
    selected.sort_unstable();
    selected
}
