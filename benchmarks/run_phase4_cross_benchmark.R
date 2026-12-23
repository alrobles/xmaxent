#!/usr/bin/env Rscript
# Phase 4 Cross-Engine & Virtual-Ellipsoid Equivalence Benchmark
# Usage:
#   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
#   Rscript benchmarks/run_phase4_cross_benchmark.R

suppressMessages({
  library(xmaxentrust)
  library(maxentrust)
  library(terra)
})

has_cpp <- requireNamespace("xmaxent", quietly = TRUE)
gh_root <- Sys.getenv("XMAXENT_GITHUB_ROOT", unset = normalizePath("..", mustWork = FALSE))
clock <- function() proc.time()[["elapsed"]]

kl_div <- function(p, q) {
  keep <- p > 1e-30
  max(0, sum(p[keep] * (log(p[keep]) - log(pmax(q[keep], 1e-30)))))
}

schoener_d <- function(p, q) 1 - 0.5 * sum(abs(p - q))

md <- c(
  sprintf("# Phase 4 Cross-Engine & Virtual-Ellipsoid Benchmark (`xmaxentrust` %s)",
          as.character(utils::packageVersion("xmaxentrust"))),
  "",
  sprintf("- **Platform**: `%s` (`%s`), `OMP_NUM_THREADS=%s`",
          R.version.string, R.version$platform, Sys.getenv("OMP_NUM_THREADS", "unset")),
  sprintf("- **Engines**: `xmaxentrust %s` (Rust) | `maxentrust %s` (Rust) | `xmaxent` C++17 (`available=%s`)",
          as.character(utils::packageVersion("xmaxentrust")),
          as.character(utils::packageVersion("maxentrust")), has_cpp),
  ""
)

# ---- SECTION 1: Java MaxEnt 3.4.4 Golden Parity & xmaxent_classic() ----------
cat("=== SECTION 1: Java 3.4.4 Golden Parity & xmaxent_classic() ===\n")
gdir <- system.file("extdata", "golden", "asym", package = "maxentrust")
r_b1 <- as.numeric(t(as.matrix(utils::read.table(file.path(gdir, "bio1.asc"), skip = 6))))
r_b2 <- as.numeric(t(as.matrix(utils::read.table(file.path(gdir, "bio2.asc"), skip = 6))))
prescale <- function(v) (v - min(v)) / (max(v) - min(v))
env_g <- list(bio1 = prescale(r_b1), bio2 = prescale(r_b2))
occ_g <- as.integer(c(68L, 77L, 78L, 79L, 87L, 88L, 89L, 97L, 98L, 99L))

g_specs <- list(
  list(name = "Linear (L)",    types = "linear",                           csv = "trajectory_java.csv"),
  list(name = "Linear+Quad (LQ)", types = c("linear", "quadratic"),        csv = "trajectory_java_lq.csv"),
  list(name = "LQP",           types = c("linear", "quadratic", "product"), csv = "trajectory_java_lqp.csv")
)
md <- c(md, "## 1. Classic Java MaxEnt 3.4.4 Golden Trajectory Parity", "",
        "| Feature Set | Java 3.4.4 loss | `maxentrust` |dl| | `xmaxentrust:seq` |dl| | `xmaxentrust:newton` |dl| | `xmaxentrust:seq` ms | `xmaxentrust:newton` ms |",
        "|---|---:|---:|---:|---:|---:|---:|")
for (gs in g_specs) {
  trj <- utils::read.csv(file.path(gdir, gs$csv))
  j_loss <- trj$loss[nrow(trj)]
  feats_m <- maxentrust::maxent_generate_features(env_g, types = gs$types, n_hinges = 0L, n_thresholds = 0L)
  fs_m <- maxentrust::maxent_featured_space(length(env_g[[1L]]), occ_g, feats_m)
  rm_fit <- maxentrust::maxent_sequential_fit(fs_m, max_iter = 500L, disable_convergence_test = TRUE, reg_schedule = "java")

  sp_x <- xmaxent_space(env_g, occ_g, types = gs$types, n_hinges = 0L, n_thresholds = 0L, scale_env = "maxent")
  t0 <- clock()
  rx_seq <- xmaxent_fit(sp_x, optimizer = "sequential", max_iter = 500L, convergence = 0.0, reg_schedule = "java")
  ms_seq <- 1000 * (clock() - t0)
  xmaxent_set_lambdas(sp_x, rep(0, xmaxent_space_info(sp_x)$num_features))
  t1 <- clock()
  rx_nwt <- xmaxent_fit(sp_x, optimizer = "newton", reg_schedule = "java", gradient_tolerance = 1e-11, convergence = 1e-12)
  ms_nwt <- 1000 * (clock() - t1)

  md <- c(md, sprintf("| %s | %.10f | %.2e | %.2e | %.2e | %.2f | %.2f |",
                      gs$name, j_loss, abs(rm_fit$loss - j_loss),
                      abs(rx_seq$loss - j_loss), abs(rx_nwt$loss - j_loss), ms_seq, ms_nwt))
}
md <- c(md, "")

# ---- SECTION 2: 3-Engine Real Ecological SDM Head-to-Head ---------------------
cat("=== SECTION 2: 3-Engine Real Ecological SDM Head-to-Head ===\n")
run_head_to_head <- function(title, env_list, occ_idx, types, n_hinges, reps, rust_cfgs) {
  N <- length(env_list[[1L]])
  sp_ref <- xmaxent_space(env_list, occ_idx, types = types, n_hinges = n_hinges,
                          n_thresholds = 8L, scale_env = "maxent")
  J <- xmaxent_space_info(sp_ref)$num_features
  f_ref <- xmaxent_fit(sp_ref, optimizer = "newton", gradient_tolerance = 1e-11, convergence = 1e-12)
  q_ref <- sp_ref$weights()
  f_star <- f_ref$loss

  rows <- list()
  for (cfg in rust_cfgs) {
    one <- function() {
      sp <- xmaxent_space(env_list, occ_idx, types = types, n_hinges = n_hinges,
                          n_thresholds = 8L, scale_env = "maxent")
      t0 <- clock()
      f <- do.call(xmaxent_fit, c(list(sp, optimizer = cfg$opt), cfg$args))
      f_ms <- 1000 * (clock() - t0)
      t1 <- clock()
      pr <- xmaxent_predict(sp, env_list, fit = f, type = "link")
      p_ms <- 1000 * (clock() - t1)
      stopifnot(length(pr) == N)
      list(fit_ms = f_ms, pred_ms = p_ms, fit = f, q = sp$weights())
    }
    invisible(one())
    runs <- replicate(reps, one(), simplify = FALSE)
    ft <- vapply(runs, `[[`, numeric(1), "fit_ms")
    mi <- which.min(abs(ft - stats::median(ft)))[1L]
    r <- runs[[mi]]$fit
    rows[[length(rows) + 1L]] <- data.frame(
      engine = cfg$label,
      fit_ms = stats::median(ft),
      pred_ms = stats::median(vapply(runs, `[[`, numeric(1), "pred_ms")),
      iters = r$iterations,
      primal_gap = r$loss - f_star,
      kkt = r$kkt_residual,
      kl = kl_div(q_ref, runs[[mi]]$q),
      df = r$df,
      conv = r$converged,
      stringsAsFactors = FALSE
    )
  }

  if (has_cpp) {
    env_mat <- do.call(cbind, env_list)
    cpp_types <- setdiff(types, "smooth_hinge")
    if (length(cpp_types) == length(types)) {
      for (opt in c("newton", "owlqn", "sequential")) {
        one_c <- function() {
          feats <- xmaxent::maxent_generate_features(env_list, types = cpp_types, n_hinges = n_hinges, n_thresholds = 8L)
          fs <- xmaxent::maxent_featured_space(N, occ_idx, feats)
          t0 <- clock(); f <- xmaxent::maxent_fit(fs, optimizer = opt); f_ms <- 1000 * (clock() - t0)
          t1 <- clock(); pr <- xmaxent::maxent_predict_env(fs, env_mat); p_ms <- 1000 * (clock() - t1)
          stopifnot(length(pr) == N)
          list(fit_ms = f_ms, pred_ms = p_ms, fit = f, q = xmaxent::maxent_model_weights(fs))
        }
        invisible(one_c())
        c_reps <- if (N > 5000L && opt == "sequential") 1L else reps
        runs <- replicate(c_reps, one_c(), simplify = FALSE)
        ft <- vapply(runs, `[[`, numeric(1), "fit_ms")
        mi <- which.min(abs(ft - stats::median(ft)))[1L]
        r <- runs[[mi]]$fit
        rows[[length(rows) + 1L]] <- data.frame(
          engine = paste0("cpp17:", opt),
          fit_ms = stats::median(ft),
          pred_ms = stats::median(vapply(runs, `[[`, numeric(1), "pred_ms")),
          iters = r$iterations,
          primal_gap = r$loss - f_star,
          kkt = r$kkt_residual,
          kl = kl_div(q_ref, runs[[mi]]$q),
          df = sum(abs(r$lambdas) > 1e-12),
          conv = r$converged,
          stringsAsFactors = FALSE
        )
      }
    }
  }

  if (all(types %in% c("linear", "quadratic", "product", "hinge", "threshold"))) {
    one_m <- function() {
      feats <- maxentrust::maxent_generate_features(env_list, types = types, n_hinges = n_hinges, n_thresholds = 8L)
      fs <- maxentrust::maxent_featured_space(N, occ_idx, feats)
      t0 <- clock(); f <- maxentrust::maxent_fit(fs); f_ms <- 1000 * (clock() - t0)
      list(fit_ms = f_ms, pred_ms = NA_real_, fit = f, q = maxentrust::maxent_get_weights(fs))
    }
    invisible(one_m())
    m_reps <- if (N > 5000L) 1L else reps
    runs <- replicate(m_reps, one_m(), simplify = FALSE)
    ft <- vapply(runs, `[[`, numeric(1), "fit_ms")
    mi <- which.min(abs(ft - stats::median(ft)))[1L]
    r <- runs[[mi]]$fit
    rows[[length(rows) + 1L]] <- data.frame(
      engine = "maxentrust:sequential",
      fit_ms = stats::median(ft),
      pred_ms = NA_real_,
      iters = r$iterations,
      primal_gap = r$loss - f_star,
      kkt = NA_real_,
      kl = kl_div(q_ref, runs[[mi]]$q),
      df = sum(abs(r$lambdas) > 1e-12),
      conv = r$converged,
      stringsAsFactors = FALSE
    )
  }

  df <- do.call(rbind, rows)
  c(sprintf("### %s (`N=%d, m=%d, K=%d, J=%d`)", title, N, length(occ_idx), length(env_list), J), "",
    "| engine:solver | fit ms | pred ms | iters | primal_gap | KKT | KL(q*\\|\\|q) | df | conv |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    vapply(seq_len(nrow(df)), function(i) {
      r <- df[i, ]
      sprintf("| %s | %.2f | %s | %d | %+.2e | %s | %.2e | %d | %s |",
              r$engine, r$fit_ms,
              if (is.na(r$pred_ms)) "—" else sprintf("%.2f", r$pred_ms),
              r$iters, r$primal_gap,
              if (is.na(r$kkt)) "—" else sprintf("%.2e", r$kkt),
              r$kl, r$df, if (isTRUE(r$conv)) "TRUE" else "FALSE")
    }, character(1)), "")
}

# Dataset A: Abeillia abeillei
stack_rds <- system.file("extdata", "stack_1_12_crop.rds", package = "maxentrust")
r1 <- terra::unwrap(readRDS(stack_rds))
v1 <- terra::values(r1); k1 <- which(complete.cases(v1))
env1 <- as.list(as.data.frame(v1[k1, , drop = FALSE]))
e1 <- new.env(); utils::data("example_occ_df", package = "xmaxent", envir = e1)
occ1 <- as.integer(unique(na.omit(match(terra::cellFromXY(r1, cbind(e1$example_occ_df$long, e1$example_occ_df$lat)), k1))) - 1L)

cfg_1 <- list(
  list(label = "xmaxentrust:newton",         opt = "newton",       args = list()),
  list(label = "xmaxentrust:lkj_vine",       opt = "lkj_vine",     args = list(vine_rank = 24L)),
  list(label = "xmaxentrust:fista_bb_AA5",   opt = "fista_bb",     args = list(anderson_memory = 5L)),
  list(label = "xmaxentrust:fista_bb_AA0",   opt = "fista_bb",     args = list(anderson_memory = 0L)),
  list(label = "xmaxentrust:owlqn",          opt = "owlqn",        args = list()),
  list(label = "xmaxentrust:tmpn_orthant",   opt = "tmpn_orthant", args = list()),
  list(label = "xmaxentrust:pseudo_huber",   opt = "pseudo_huber", args = list()),
  list(label = "xmaxentrust:irls_ridge",     opt = "irls_ridge",   args = list()),
  list(label = "xmaxentrust:hadamard",       opt = "hadamard",     args = list()),
  list(label = "xmaxentrust:sequential",     opt = "sequential",   args = list())
)
md <- c(md, "## 2. 3-Engine Real Ecological SDM Head-to-Head", "",
        run_head_to_head("Dataset A: *Abeillia abeillei* (WorldClim BIO1+BIO12, LQH)",
                         env1, occ1, c("linear", "quadratic", "hinge"), 8L, 10L, cfg_1))

# Dataset B: Rhipicephalus microplus
b0 <- terra::unwrap(readRDS(file.path(gh_root, "xpam-devel", "data-raw", "bioclim_0.rds")))
e2 <- new.env(); load(file.path(gh_root, "xnicher", "data", "rhipicephalus_occ.rda"), envir = e2)
rh <- e2$rhipicephalus_occ
b0_crop <- terra::crop(b0, terra::ext(min(rh$lon) - 5, max(rh$lon) + 5, min(rh$lat) - 5, max(rh$lat) + 5))
v2 <- terra::values(b0_crop); k2 <- which(complete.cases(v2))
env2 <- as.list(as.data.frame(v2[k2, , drop = FALSE]))
xy2 <- terra::xyFromCell(b0_crop, k2)
occ2 <- as.integer(unique(na.omit(match(terra::cellFromXY(b0_crop, cbind(rh$lon, rh$lat)), k2))) - 1L)

cfg_2 <- list(
  list(label = "xmaxentrust:lkj_vine_k24",   opt = "lkj_vine",     args = list(vine_rank = 24L)),
  list(label = "xmaxentrust:newton_dense",   opt = "newton",       args = list(cg_switch_threshold = 1024L)),
  list(label = "xmaxentrust:newton_ref3",    opt = "newton",       args = list(hessian_refresh = 3L, cg_switch_threshold = 1024L)),
  list(label = "xmaxentrust:owlqn",          opt = "owlqn",        args = list()),
  list(label = "xmaxentrust:fista_bb_AA5",   opt = "fista_bb",     args = list(anderson_memory = 5L, max_iter = 300L)),
  list(label = "xmaxentrust:irls_ridge",     opt = "irls_ridge",   args = list()),
  list(label = "xmaxentrust:sequential",     opt = "sequential",   args = list())
)
md <- c(md, run_head_to_head("Dataset B: *Rhipicephalus microplus* (17 WorldClim vars, LQH)",
                             env2, occ2, c("linear", "quadratic", "hinge"), 10L, 2L, cfg_2))

# ---- SECTION 3: Phase 3 Extended Family on Rhipicephalus ---------------------
cat("=== SECTION 3: Phase 3 Extended Family ===\n")
# 3A: Group-Lasso on 17-var B-splines
sp_bs <- xmaxent_space(env2, occ2, types = "bspline", n_splines = 6L, scale_env = "zscore")
t0 <- clock(); f_bs_nwt <- xmaxent_fit(sp_bs, optimizer = "newton", penalty = "group"); ms_bs_nwt <- 1000 * (clock() - t0); q_bs_nwt <- sp_bs$weights()
xmaxent_set_lambdas(sp_bs, rep(0, xmaxent_space_info(sp_bs)$num_features))
t1 <- clock(); f_bs_lkj <- xmaxent_fit(sp_bs, optimizer = "lkj_vine", penalty = "group", vine_rank = 24L); ms_bs_lkj <- 1000 * (clock() - t1); q_bs_lkj <- sp_bs$weights()

# 3B: Anderson AA(5) vs AA(0) on Rhipicephalus LQP
sp_lqp_z <- xmaxent_space(env2, occ2, types = c("linear", "quadratic", "product"), scale_env = "zscore")
t0 <- clock(); f_aa5 <- xmaxent_fit(sp_lqp_z, optimizer = "fista_bb", anderson_memory = 5L, max_iter = 500L); ms_aa5 <- 1000 * (clock() - t0)
xmaxent_set_lambdas(sp_lqp_z, rep(0, xmaxent_space_info(sp_lqp_z)$num_features))
t1 <- clock(); f_aa0 <- xmaxent_fit(sp_lqp_z, optimizer = "fista_bb", anderson_memory = 0L, max_iter = 500L); ms_aa0 <- 1000 * (clock() - t1)

# 3C: Non-convex MCP & SCAD vs Lasso & Elastic-Net (4-block Spatial CV)
med_x <- stats::median(xy2[occ2 + 1L, 1L]); med_y <- stats::median(xy2[occ2 + 1L, 2L])
blk <- ifelse(xy2[, 1L] <= med_x, ifelse(xy2[, 2L] <= med_y, 1L, 2L), ifelse(xy2[, 2L] <= med_y, 3L, 4L))
occ_l <- rep(FALSE, length(k2)); occ_l[occ2 + 1L] <- TRUE
cv_specs <- list(
  list(label = "Lasso (alpha=1)",       pen = "lasso", alpha = 1.0),
  list(label = "Elastic-Net (alpha=0.5)", pen = "lasso", alpha = 0.5),
  list(label = "MCP (LLA)",             pen = "mcp",   alpha = 1.0),
  list(label = "SCAD (LLA)",            pen = "scad",  alpha = 1.0)
)
cv_rows <- lapply(cv_specs, function(cs) {
  f_full <- xmaxent_fit(sp_lqp_z, optimizer = "newton", penalty = cs$pen, alpha = cs$alpha, beta_multiplier = 1.0)
  f_ll <- numeric(4); f_m <- numeric(4)
  for (b in 1:4) {
    tr <- blk != b; te <- blk == b
    sp_f <- xmaxent_space(lapply(env2, `[`, tr), which(occ_l[tr]) - 1L, types = c("linear", "quadratic", "product"), scale_env = "zscore")
    ft_f <- xmaxent_fit(sp_f, optimizer = "newton", penalty = cs$pen, alpha = cs$alpha, beta_multiplier = 1.0)
    sc <- xmaxent_heldout_loglik(sp_f, lapply(env2, `[`, te), which(occ_l[te]) - 1L, fit = ft_f)
    f_ll[b] <- sc$loglik; f_m[b] <- sc$n_test_occ
  }
  data.frame(penalty = cs$label, df = f_full$df, full_ll = f_full$loglik, mean_ipp = sum(f_ll) / sum(f_m), stringsAsFactors = FALSE)
})
cv_df <- do.call(rbind, cv_rows)

# 3D: Strong-Rule Native Path vs C++17 Path (20-point LQ on Rhipicephalus, scale_env='maxent')
sp_lq_m <- xmaxent_space(env2, occ2, types = c("linear", "quadratic"), scale_env = "maxent")
bmax_lq <- xmaxent_beta_max(sp_lq_m)
betas_20 <- exp(seq(log(bmax_lq), log(0.05 * bmax_lq), length.out = 20L))
t0 <- clock(); p_r_nwt <- xmaxent_path(sp_lq_m, betas = betas_20, optimizer = "newton", type = "penalized", include_null = FALSE); ms_p_nwt <- 1000 * (clock() - t0)
t1 <- clock(); p_r_lkj <- xmaxent_path(sp_lq_m, betas = betas_20, optimizer = "lkj_vine", vine_rank = 24L, type = "penalized", include_null = FALSE); ms_p_lkj <- 1000 * (clock() - t1)
ms_p_cpp <- NA_real_; max_ll_diff <- NA_real_
if (has_cpp) {
  feats_c <- xmaxent::maxent_generate_features(env2, types = c("linear", "quadratic"), n_hinges = 0L, n_thresholds = 0L)
  fs_c <- xmaxent::maxent_featured_space(length(k2), occ2, feats_c)
  t2 <- clock(); p_cpp <- xmaxent::maxent_path(fs_c, betas = betas_20, optimizer = "newton", type = "penalized"); ms_p_cpp <- 1000 * (clock() - t2)
  max_ll_diff <- max(abs(p_r_nwt$table$loglik - p_cpp$table$loglik))
}

md <- c(md,
  "## 3. Phase 3 Extended Optimization Family (*Rhipicephalus microplus*)", "",
  "### 3A. Native Group-Lasso on 17-var B-Splines & 3B. Anderson `AA(5)` vs `AA(0)` on `fista_bb`", "",
  "| Task / Solver | fit ms | iters | n_evals | loss | KKT | KL(newton\\|\\|lkj) | df | conv |",
  "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
  sprintf("| B-spline Group-Lasso (`newton`) | %.1f | %d | %d | %.6f | %.2e | 0.00e+00 | %d | %s |",
          ms_bs_nwt, f_bs_nwt$iterations, f_bs_nwt$n_evals, f_bs_nwt$loss, f_bs_nwt$kkt_residual, f_bs_nwt$df, f_bs_nwt$converged),
  sprintf("| B-spline Group-Lasso (`lkj_vine`) | %.1f | %d | %d | %.6f | %.2e | %.2e | %d | %s |",
          ms_bs_lkj, f_bs_lkj$iterations, f_bs_lkj$n_evals, f_bs_lkj$loss, f_bs_lkj$kkt_residual, kl_div(q_bs_nwt, q_bs_lkj), f_bs_lkj$df, f_bs_lkj$converged),
  sprintf("| LQP `fista_bb` (`AA(5)`) | %.1f | %d | %d | %.6f | %.2e | — | %d | %s |",
          ms_aa5, f_aa5$iterations, f_aa5$n_evals, f_aa5$loss, f_aa5$kkt_residual, f_aa5$df, f_aa5$converged),
  sprintf("| LQP `fista_bb` (`AA(0)`) | %.1f | %d | %d | %.6f | %.2e | — | %d | %s |",
          ms_aa0, f_aa0$iterations, f_aa0$n_evals, f_aa0$loss, f_aa0$kkt_residual, f_aa0$df, f_aa0$converged),
  "",
  "### 3C. Folded Non-Convex (`MCP`/`SCAD`) vs Convex (`Lasso`/`Elastic-Net`) 4-Block Spatial CV", "",
  "| Penalty | full df | full loglik | held-out mean IPP score |",
  "|---|---:|---:|---:|",
  vapply(seq_len(nrow(cv_df)), function(i) {
    r <- cv_df[i, ]
    sprintf("| %s | %d | %.4f | %.6f |", r$penalty, r$df, r$full_ll, r$mean_ipp)
  }, character(1)),
  "",
  "### 3D. 20-Point Strong-Rule Path (`beta_max` -> `0.05 * beta_max`, LQ)", "",
  "| Engine | wall ms | speedup vs C++17 | max |loglik_rust - loglik_cpp| |",
  "|---|---:|---:|---:|",
  sprintf("| `xmaxentrust::xmaxent_path(newton)` | %.1f | %s | %s |",
          ms_p_nwt, if (is.na(ms_p_cpp)) "—" else sprintf("%.2fx", ms_p_cpp / ms_p_nwt),
          if (is.na(max_ll_diff)) "—" else sprintf("%.2e", max_ll_diff)),
  sprintf("| `xmaxentrust::xmaxent_path(lkj_vine)` | %.1f | %s | — |",
          ms_p_lkj, if (is.na(ms_p_cpp)) "—" else sprintf("%.2fx", ms_p_cpp / ms_p_lkj)),
  if (!is.na(ms_p_cpp)) sprintf("| `xmaxent::maxent_path(newton)` (C++17) | %.1f | 1.00x | 0.00e+00 |", ms_p_cpp) else NULL,
  ""
)

# ---- SECTION 4: Virtual Worlds & Ellipsoidal Niche Equivalence ---------------
cat("=== SECTION 4: Virtual Worlds & Ellipsoidal Niche Equivalence ===\n")
set.seed(404)
env_v <- xmaxent_virtual_env(n = 2500L, k = 4L, means = c(15, 1100, 0.4, 200),
                             sds = c(4, 280, 0.15, 60), lkj_eta = 1.2, seed = 404L)
mu_4 <- c(env1 = 15.8, env2 = 1050, env3 = 0.42, env4 = 190)
R_4 <- xmaxent_lkj_cor(4L, eta = 1.5, seed = 55L)$cor
sd_4 <- c(env1 = 3.1, env2 = 210, env3 = 0.12, env4 = 48)
cov_4 <- diag(sd_4) %*% R_4 %*% diag(sd_4)

# 4A: Exact algebraic bijection across all 4 scale_env modes
alg_rows <- lapply(c("zscore", "maxent", "center", "robust"), function(sm) {
  sp_a <- xmaxent_space(env_v, 0:49, types = c("linear", "quadratic", "product"), scale_env = sm)
  m_a <- xmaxent_ellipsoid_to_maxent(sp_a, mu = mu_4, cov = cov_4)
  eq_a <- xmaxent_ellipsoid_equiv(sp_a, m_a$lambdas, mu = mu_4, cov = cov_4)
  data.frame(scale_env = sm, kl = eq_a$kl_true_to_fit, schoener_d = eq_a$schoener_d,
             mu_rmse = eq_a$mu_rmse, cov_frob = eq_a$cov_frobenius_rel, stringsAsFactors = FALSE)
})
alg_df <- do.call(rbind, alg_rows)

# 4B: Sample recovery as m grows (60, 250, 1000)
rec_rows <- lapply(c(60L, 250L, 1000L), function(m_draw) {
  vs <- xmaxent_vsp(env_v, optimum = mu_4, cov = cov_4, n = m_draw)
  sp_r <- xmaxent_space(vs$env_vals, vs$sample_indices, types = c("linear", "quadratic", "product"))
  ft_r <- xmaxent_fit(sp_r, optimizer = "newton", beta_multiplier = 0.02)
  eq_r <- xmaxent_ellipsoid_equiv(sp_r, ft_r, mu = mu_4, cov = cov_4, project_spd = TRUE)
  data.frame(m = m_draw, kl = eq_r$kl_true_to_fit, schoener_d = eq_r$schoener_d,
             mu_rmse = eq_r$mu_rmse, cov_frob = eq_r$cov_frobenius_rel,
             cor_err = eq_r$cor_max_abs_err, stringsAsFactors = FALSE)
})
rec_df <- do.call(rbind, rec_rows)

# 4C: Virtual niche misspecification ablation (ellipsoid vs skewed vs bimodal)
env_2d <- xmaxent_virtual_env(n = 2000L, k = 2L, means = c(12, 500), sds = c(3, 120), lkj_eta = 1.5, seed = 88L)
miss_specs <- list(
  list(name = "ellipsoid", v = xmaxent_vsp(env_2d, optimum = c(env1 = 12.5, env2 = 480),
                                           breadth = c(env1 = 2.0, env2 = 85),
                                           cor = matrix(c(1, 0.5, 0.5, 1), 2, 2), n = 350L)),
  list(name = "skewed",    v = xmaxent_vsp(env_2d, family = "skewed", optimum = c(env1 = 10.5, env2 = 460),
                                           breadth = c(env1 = 1.0, env2 = 45),
                                           breadth_high = c(env1 = 3.5, env2 = 160), n = 350L)),
  list(name = "bimodal",   v = xmaxent_vsp(env_2d, family = "bimodal", optimum = c(env1 = 8.5, env2 = 410),
                                           optimum2 = c(env1 = 15.5, env2 = 590),
                                           breadth = c(env1 = 1.3, env2 = 55), n = 350L))
)
miss_rows <- list()
for (ms in miss_specs) {
  v <- ms$v
  models <- list(
    list(m = "LQP Ellipsoid (newton)",   types = c("linear", "quadratic", "product"), opt = "newton",     sc = "zscore", pen = "lasso", beta = 0.03),
    list(m = "SmoothHinge (lkj_vine)",   types = c("linear", "smooth_hinge"),         opt = "lkj_vine",   sc = "zscore", pen = "lasso", beta = 0.15),
    list(m = "BSpline Group (lkj_vine)", types = "bspline",                           opt = "lkj_vine",   sc = "zscore", pen = "group", beta = 0.25),
    list(m = "Classic Java (sequential)",types = "auto",                              opt = "sequential", sc = "maxent", pen = "lasso", beta = 1.00)
  )
  for (md_s in models) {
    sp_m <- xmaxent_space(v$env_vals, v$sample_indices, types = md_s$types, scale_env = md_s$sc)
    reg_s <- if (md_s$opt == "sequential") "java" else "uniform"
    ft_m <- xmaxent_fit(sp_m, optimizer = md_s$opt, penalty = md_s$pen, beta_multiplier = md_s$beta, reg_schedule = reg_s)
    q_m <- sp_m$weights()
    miss_rows[[length(miss_rows) + 1L]] <- data.frame(
      truth = ms$name, model = md_s$m,
      kl = kl_div(v$truth, q_m), d = schoener_d(v$truth, q_m), df = ft_m$df, stringsAsFactors = FALSE
    )
  }
}
miss_df <- do.call(rbind, miss_rows)

md <- c(md,
  "## 4. Virtual LKJ Multi-Unit Worlds & Ellipsoidal Niche Equivalence", "",
  "### 4A. Exact Algebraic Bijection Across All 4 `scale_env` Modes (`4D LKJ`, `m=50`)", "",
  "| `scale_env` | `KL(q_true \\|\\| q_map)` | Schoener's `D` | `mu_rmse` | `cov_frobenius_rel` |",
  "|---|---:|---:|---:|---:|",
  vapply(seq_len(nrow(alg_df)), function(i) {
    r <- alg_df[i, ]
    sprintf("| %s | %.2e | %.12f | %.2e | %.2e |", r$scale_env, r$kl, r$schoener_d, r$mu_rmse, r$cov_frob)
  }, character(1)),
  "",
  "### 4B. 4D Rotated-Ellipsoid Parameter & Density Recovery vs Sample Size `m`", "",
  "| `m` | `KL(q_true \\|\\| q_fit)` | Schoener's `D` | `mu_rmse` | `cov_frobenius_rel` | `cor_max_abs_err` |",
  "|---:|---:|---:|---:|---:|---:|",
  vapply(seq_len(nrow(rec_df)), function(i) {
    r <- rec_df[i, ]
    sprintf("| %d | %.4f | %.4f | %.4f | %.4f | %.4f |", r$m, r$kl, r$schoener_d, r$mu_rmse, r$cov_frob, r$cor_err)
  }, character(1)),
  "",
  "### 4C. Virtual Niche Misspecification Ablation (`ellipsoid` vs `skewed` vs `bimodal`, `m=350`)", "",
  "| Virtual Truth | Model | `KL(q_true \\|\\| q_fit)` | Schoener's `D` | `df` |",
  "|---|---|---:|---:|---:|",
  vapply(seq_len(nrow(miss_df)), function(i) {
    r <- miss_df[i, ]
    sprintf("| %s | %s | %.4f | %.4f | %d |", r$truth, r$model, r$kl, r$d, r$df)
  }, character(1)),
  ""
)

dir.create("benchmarks", showWarnings = FALSE, recursive = TRUE)
writeLines(md, file.path("benchmarks", "PHASE4_CROSS_BENCHMARK.md"))
cat("Wrote benchmarks/PHASE4_CROSS_BENCHMARK.md\n")
