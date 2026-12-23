# Phase 4 Cross-Engine & Virtual-Ellipsoid Benchmark (`xmaxentrust` 0.3.0)

- **Platform**: `R version 4.3.3 (2024-02-29)` (`x86_64-pc-linux-gnu`), `OMP_NUM_THREADS=1`
- **Engines**: `xmaxentrust 0.3.0` (Rust) | `maxentrust 0.5.0` (Rust) | `xmaxent` C++17 (`available=TRUE`)

## 1. Classic Java MaxEnt 3.4.4 Golden Trajectory Parity

| Feature Set | Java 3.4.4 loss | `maxentrust` |dl| | `xmaxentrust:seq` |dl| | `xmaxentrust:newton` |dl| | `xmaxentrust:seq` ms | `xmaxentrust:newton` ms |
|---|---:|---:|---:|---:|---:|---:|
| Linear (L) | 3.1709389280 | 2.66e-15 | 4.00e-15 | 3.55e-15 | 1.00 | 0.00 |
| Linear+Quad (LQ) | 3.1197924344 | 2.22e-15 | 2.22e-15 | 1.78e-15 | 1.00 | 0.00 |
| LQP | 3.3156340906 | 4.44e-15 | 3.55e-15 | 3.55e-15 | 0.00 | 0.00 |

## 2. 3-Engine Real Ecological SDM Head-to-Head

### Dataset A: *Abeillia abeillei* (WorldClim BIO1+BIO12, LQH) (`N=2371, m=70, K=2, J=36`)

| engine:solver | fit ms | pred ms | iters | primal_gap | KKT | KL(q*\|\|q) | df | conv |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| xmaxentrust:newton | 2.00 | 0.00 | 5 | +1.55e-13 | 1.26e-08 | 1.55e-13 | 6 | TRUE |
| xmaxentrust:lkj_vine | 2.00 | 0.00 | 5 | +6.53e-13 | 1.07e-07 | 6.54e-13 | 6 | TRUE |
| xmaxentrust:fista_bb_AA5 | 40.00 | 0.00 | 95 | +1.75e-10 | 8.13e-07 | 1.75e-10 | 6 | TRUE |
| xmaxentrust:fista_bb_AA0 | 32.00 | 0.00 | 90 | +1.57e-10 | 8.80e-07 | 1.57e-10 | 6 | TRUE |
| xmaxentrust:owlqn | 53.00 | 0.00 | 230 | +2.77e-09 | 4.66e-06 | 2.77e-09 | 6 | TRUE |
| xmaxentrust:tmpn_orthant | 139.00 | 0.00 | 88 | +1.78e-15 | 5.37e-09 | 2.04e-15 | 6 | TRUE |
| xmaxentrust:pseudo_huber | 60.00 | 0.00 | 56 | +1.02e-12 | 2.29e-07 | 1.02e-12 | 6 | TRUE |
| xmaxentrust:irls_ridge | 374.50 | 0.00 | 501 | +4.44e-12 | 5.05e-07 | 4.44e-12 | 6 | TRUE |
| xmaxentrust:hadamard | 18.00 | 0.00 | 120 | +2.46e-10 | 1.30e-03 | 1.38e-11 | 11 | TRUE |
| xmaxentrust:sequential | 4.00 | 0.00 | 121 | +1.17e-06 | 1.03e-04 | 5.27e-07 | 7 | TRUE |
| cpp17:newton | 2.00 | 1.00 | 5 | +1.82e-13 | 1.26e-08 | 1.83e-13 | 6 | TRUE |
| cpp17:owlqn | 4.00 | 1.00 | 48 | +1.45e-05 | 8.97e-05 | 8.23e-06 | 7 | TRUE |
| cpp17:sequential | 7.00 | 1.00 | 121 | +1.17e-06 | 1.03e-04 | 5.27e-07 | 7 | TRUE |
| maxentrust:sequential | 4.00 | — | 121 | +1.17e-06 | — | 5.27e-07 | 7 | TRUE |

### Dataset B: *Rhipicephalus microplus* (17 WorldClim vars, LQH) (`N=7288, m=215, K=17, J=374`)

| engine:solver | fit ms | pred ms | iters | primal_gap | KKT | KL(q*\|\|q) | df | conv |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| xmaxentrust:lkj_vine_k24 | 126.00 | 0.50 | 10 | +2.48e-11 | 2.53e-07 | 2.47e-11 | 18 | TRUE |
| xmaxentrust:newton_dense | 176.50 | 0.50 | 7 | +0.00e+00 | 1.54e-10 | 0.00e+00 | 18 | TRUE |
| xmaxentrust:newton_ref3 | 190.00 | 0.00 | 8 | +1.83e-12 | 1.63e-07 | 1.82e-12 | 18 | TRUE |
| xmaxentrust:owlqn | 958.50 | 1.00 | 308 | +7.11e-09 | 4.79e-06 | 7.11e-09 | 18 | TRUE |
| xmaxentrust:fista_bb_AA5 | 1487.00 | 0.00 | 182 | +7.90e-10 | 9.80e-07 | 7.90e-10 | 18 | TRUE |
| xmaxentrust:irls_ridge | 58311.00 | 0.00 | 502 | +1.78e-15 | 4.07e-11 | 9.79e-16 | 18 | TRUE |
| xmaxentrust:sequential | 41.50 | 0.50 | 321 | +4.95e-06 | 1.19e-04 | 4.95e-06 | 18 | TRUE |
| cpp17:newton | 117.50 | 11.00 | 7 | +1.78e-15 | 7.41e-11 | 9.81e-16 | 18 | TRUE |
| cpp17:owlqn | 263.00 | 11.00 | 152 | +1.79e-06 | 9.67e-05 | 1.79e-06 | 18 | TRUE |
| cpp17:sequential | 89.00 | 10.00 | 321 | +4.95e-06 | 1.19e-04 | 4.95e-06 | 18 | TRUE |
| maxentrust:sequential | 39.00 | — | 321 | +4.95e-06 | — | 4.95e-06 | 18 | TRUE |

## 3. Phase 3 Extended Optimization Family (*Rhipicephalus microplus*)

### 3A. Native Group-Lasso on 17-var B-Splines & 3B. Anderson `AA(5)` vs `AA(0)` on `fista_bb`

| Task / Solver | fit ms | iters | n_evals | loss | KKT | KL(newton\|\|lkj) | df | conv |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B-spline Group-Lasso (`newton`) | 28.0 | 4 | 9 | 8.402273 | 2.10e-07 | 0.00e+00 | 54 | TRUE |
| B-spline Group-Lasso (`lkj_vine`) | 49.0 | 9 | 19 | 8.402273 | 2.08e-06 | 6.05e-10 | 54 | TRUE |
| LQP `fista_bb` (`AA(5)`) | 1642.0 | 433 | 3213 | 8.336470 | 9.91e-07 | — | 21 | TRUE |
| LQP `fista_bb` (`AA(0)`) | 969.0 | 241 | 1891 | 8.336470 | 9.55e-07 | — | 21 | TRUE |

### 3C. Folded Non-Convex (`MCP`/`SCAD`) vs Convex (`Lasso`/`Elastic-Net`) 4-Block Spatial CV

| Penalty | full df | full loglik | held-out mean IPP score |
|---|---:|---:|---:|
| Lasso (alpha=1) | 21 | -1760.7036 | -7.136620 |
| Elastic-Net (alpha=0.5) | 35 | -1750.6449 | -7.153069 |
| MCP (LLA) | 19 | -1739.5754 | -7.369765 |
| SCAD (LLA) | 17 | -1739.8510 | -7.340384 |

### 3D. 20-Point Strong-Rule Path (`beta_max` -> `0.05 * beta_max`, LQ)

| Engine | wall ms | speedup vs C++17 | max |loglik_rust - loglik_cpp| |
|---|---:|---:|---:|
| `xmaxentrust::xmaxent_path(newton)` | 44.0 | 0.93x | 1.43e-03 |
| `xmaxentrust::xmaxent_path(lkj_vine)` | 67.0 | 0.61x | — |
| `xmaxent::maxent_path(newton)` (C++17) | 41.0 | 1.00x | 0.00e+00 |

## 4. Virtual LKJ Multi-Unit Worlds & Ellipsoidal Niche Equivalence

### 4A. Exact Algebraic Bijection Across All 4 `scale_env` Modes (`4D LKJ`, `m=50`)

| `scale_env` | `KL(q_true \|\| q_map)` | Schoener's `D` | `mu_rmse` | `cov_frobenius_rel` |
|---|---:|---:|---:|---:|
| zscore | 0.00e+00 | 1.000000000000 | 0.00e+00 | 8.32e-16 |
| maxent | 0.00e+00 | 1.000000000000 | 2.27e-13 | 3.05e-16 |
| center | 0.00e+00 | 1.000000000000 | 0.00e+00 | 4.49e-17 |
| robust | 0.00e+00 | 1.000000000000 | 0.00e+00 | 3.66e-16 |

### 4B. 4D Rotated-Ellipsoid Parameter & Density Recovery vs Sample Size `m`

| `m` | `KL(q_true \|\| q_fit)` | Schoener's `D` | `mu_rmse` | `cov_frobenius_rel` | `cor_max_abs_err` |
|---:|---:|---:|---:|---:|---:|
| 60 | 0.2096 | 0.7599 | 114.1970 | 8.0110 | 1.0664 |
| 250 | 0.0095 | 0.9506 | 7.1152 | 0.0807 | 0.1798 |
| 1000 | 0.0081 | 0.9571 | 7.7246 | 0.0522 | 0.0820 |

### 4C. Virtual Niche Misspecification Ablation (`ellipsoid` vs `skewed` vs `bimodal`, `m=350`)

| Virtual Truth | Model | `KL(q_true \|\| q_fit)` | Schoener's `D` | `df` |
|---|---|---:|---:|---:|
| ellipsoid | LQP Ellipsoid (newton) | 0.0030 | 0.9740 | 5 |
| ellipsoid | SmoothHinge (lkj_vine) | 0.0770 | 0.8713 | 13 |
| ellipsoid | BSpline Group (lkj_vine) | 0.0802 | 0.8717 | 12 |
| ellipsoid | Classic Java (sequential) | 0.0081 | 0.9543 | 12 |
| skewed | LQP Ellipsoid (newton) | 0.0628 | 0.8806 | 5 |
| skewed | SmoothHinge (lkj_vine) | 0.0212 | 0.9252 | 11 |
| skewed | BSpline Group (lkj_vine) | 0.0244 | 0.9312 | 12 |
| skewed | Classic Java (sequential) | 0.0184 | 0.9243 | 10 |
| bimodal | LQP Ellipsoid (newton) | 0.3706 | 0.6361 | 4 |
| bimodal | SmoothHinge (lkj_vine) | 0.6233 | 0.5222 | 14 |
| bimodal | BSpline Group (lkj_vine) | 0.6876 | 0.5023 | 12 |
| bimodal | Classic Java (sequential) | 0.1585 | 0.7803 | 13 |

