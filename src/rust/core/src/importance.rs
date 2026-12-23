//! Compiled predictive variable importance using conditional IPP log-score
//! drops (nats/event), standard deviation across permutations, and Wilcoxon AUC
//! drops with an independent deterministic PRNG (never touching R's `.Random.seed`).

use crate::predict::ExtendedFeatureEval;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() % (upper as u64)) as usize
    }
}

#[derive(Debug, Clone)]
pub struct PredictiveImportanceRow {
    pub variable: String,
    pub delta_loglik: f64,
    pub log_score_drop: f64,
    pub log_score_drop_sd: f64,
    pub baseline_loglik_mean: f64,
    pub permuted_loglik_mean: f64,
    pub baseline_auc: f64,
    pub permuted_auc_mean: f64,
    pub auc_drop: f64,
    pub importance_pct: f64,
}

fn wilcoxon_auc(occ: &[usize], scores: &[f64]) -> f64 {
    let n1 = occ.len();
    let n0 = scores.len();
    if n1 == 0 || n0 == 0 {
        return f64::NAN;
    }
    let mut tagged: Vec<(f64, bool)> = Vec::with_capacity(n1 + n0);
    for &idx in occ {
        tagged.push((scores[idx], true));
    }
    for &s in scores {
        tagged.push((s, false));
    }
    tagged.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut rank_sum_occ = 0.0_f64;
    let mut i = 0usize;
    while i < tagged.len() {
        let mut j = i + 1;
        while j < tagged.len() && tagged[j].0 == tagged[i].0 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) + j) as f64;
        for item in &tagged[i..j] {
            if item.1 {
                rank_sum_occ += avg_rank;
            }
        }
        i = j;
    }
    (rank_sum_occ - (n1 as f64) * ((n1 + 1) as f64) * 0.5) / ((n1 as f64) * (n0 as f64))
}

fn ipp_mean_log_score(eta: &[f64], log_w: Option<&[f64]>, occ: &[usize]) -> f64 {
    let mut max_lp = f64::NEG_INFINITY;
    for (i, &e) in eta.iter().enumerate() {
        let lw = log_w.map_or(0.0, |w| w[i]);
        if lw.is_finite() {
            max_lp = max_lp.max(e + lw);
        }
    }
    if !max_lp.is_finite() {
        return f64::NAN;
    }
    let mut sum_exp = 0.0_f64;
    for (i, &e) in eta.iter().enumerate() {
        let lw = log_w.map_or(0.0, |w| w[i]);
        if lw.is_finite() {
            sum_exp += (e + lw - max_lp).exp();
        }
    }
    let log_z = max_lp + sum_exp.ln();
    let occ_sum: f64 = occ
        .iter()
        .map(|&idx| eta[idx] + log_w.map_or(0.0, |w| w[idx]))
        .sum();
    occ_sum / (occ.len() as f64) - log_z
}

#[allow(clippy::too_many_arguments)]
pub fn compute_predictive_importance(
    evals: &[ExtendedFeatureEval],
    env_names: &[String],
    env_cols: &[Vec<f64>],
    occ: &[usize],
    lambdas: &[f64],
    bias_weights: Option<&[f64]>,
    n_perm: usize,
    seed: u64,
) -> Result<Vec<PredictiveImportanceRow>, String> {
    if n_perm == 0 {
        return Err("n_perm must be >= 1".to_string());
    }
    if occ.is_empty() {
        return Err("sample_indices must not be empty".to_string());
    }
    if lambdas.len() != evals.len() {
        return Err("lambdas length must equal num_features".to_string());
    }
    if lambdas.iter().any(|v| !v.is_finite()) {
        return Err("lambdas must be finite".to_string());
    }
    let n_vars = env_names.len();
    if env_cols.len() != n_vars {
        return Err("env column count mismatch".to_string());
    }
    let n_pts = env_cols.first().map_or(0, Vec::len);
    if n_pts == 0 {
        return Err("env must not be empty".to_string());
    }
    for &idx in occ {
        if idx >= n_pts {
            return Err("sample_indices element out of bounds".to_string());
        }
    }

    let log_w: Option<Vec<f64>> = match bias_weights {
        Some(bw) => {
            if bw.len() != n_pts {
                return Err("bias_weights length mismatch".to_string());
            }
            Some(
                bw.iter()
                    .map(|&w| if w > 0.0 { w.ln() } else { f64::NEG_INFINITY })
                    .collect(),
            )
        }
        None => None,
    };

    let valid = vec![true; n_pts];
    let mut eta_base = vec![0.0_f64; n_pts];
    let mut scratch = Vec::new();
    for (ev, &lam) in evals.iter().zip(lambdas.iter()) {
        if lam != 0.0 {
            ev.accumulate_into(env_cols, lam, &valid, &mut eta_base, &mut scratch);
        }
    }
    let base_ll_mean = ipp_mean_log_score(&eta_base, log_w.as_deref(), occ);
    let base_auc = wilcoxon_auc(occ, &eta_base);

    let mut rng = SplitMix64::new(seed);
    let mut cols_work = env_cols.to_vec();
    let mut eta_without = vec![0.0_f64; n_pts];
    let mut eta_perm = vec![0.0_f64; n_pts];
    let mut rows = Vec::with_capacity(n_vars);

    for k in 0..n_vars {
        let dep: Vec<usize> = evals
            .iter()
            .enumerate()
            .filter_map(|(j, ev)| {
                if lambdas[j] != 0.0 && ev.depends_on_var(k) {
                    Some(j)
                } else {
                    None
                }
            })
            .collect();

        if dep.is_empty() {
            rows.push(PredictiveImportanceRow {
                variable: env_names[k].clone(),
                delta_loglik: 0.0,
                log_score_drop: 0.0,
                log_score_drop_sd: if n_perm > 1 { 0.0 } else { f64::NAN },
                baseline_loglik_mean: base_ll_mean,
                permuted_loglik_mean: base_ll_mean,
                baseline_auc: base_auc,
                permuted_auc_mean: base_auc,
                auc_drop: 0.0,
                importance_pct: 0.0,
            });
            continue;
        }

        eta_without.fill(0.0);
        for (j, ev) in evals.iter().enumerate() {
            if lambdas[j] != 0.0 && !ev.depends_on_var(k) {
                ev.accumulate_into(env_cols, lambdas[j], &valid, &mut eta_without, &mut scratch);
            }
        }

        let mut perm_lls = Vec::with_capacity(n_perm);
        let mut perm_aucs = Vec::with_capacity(n_perm);
        for _ in 0..n_perm {
            let col_k = &mut cols_work[k];
            for i in (1..n_pts).rev() {
                let r = rng.gen_range(i + 1);
                col_k.swap(i, r);
            }
            eta_perm.copy_from_slice(&eta_without);
            for &j in &dep {
                evals[j].accumulate_into(&cols_work, lambdas[j], &valid, &mut eta_perm, &mut scratch);
            }
            perm_lls.push(ipp_mean_log_score(&eta_perm, log_w.as_deref(), occ));
            perm_aucs.push(wilcoxon_auc(occ, &eta_perm));
        }
        cols_work[k].copy_from_slice(&env_cols[k]);

        let mean_ll = perm_lls.iter().sum::<f64>() / (n_perm as f64);
        let mean_auc = perm_aucs.iter().sum::<f64>() / (n_perm as f64);
        let drop_ll = base_ll_mean - mean_ll;
        let drop_sd = if n_perm > 1 {
            let ss: f64 = perm_lls
                .iter()
                .map(|&v| {
                    let d = (base_ll_mean - v) - drop_ll;
                    d * d
                })
                .sum();
            (ss / ((n_perm - 1) as f64)).sqrt()
        } else {
            f64::NAN
        };
        rows.push(PredictiveImportanceRow {
            variable: env_names[k].clone(),
            delta_loglik: (occ.len() as f64) * drop_ll,
            log_score_drop: drop_ll,
            log_score_drop_sd: drop_sd,
            baseline_loglik_mean: base_ll_mean,
            permuted_loglik_mean: mean_ll,
            baseline_auc: base_auc,
            permuted_auc_mean: mean_auc,
            auc_drop: base_auc - mean_auc,
            importance_pct: drop_ll.max(0.0),
        });
    }

    let tot: f64 = rows.iter().map(|r| r.importance_pct).sum();
    for r in &mut rows {
        r.importance_pct = if tot > 0.0 {
            100.0 * r.importance_pct / tot
        } else {
            0.0
        };
    }
    rows.sort_by(|a, b| b.importance_pct.total_cmp(&a.importance_pct));
    Ok(rows)
}
