#!/usr/bin/env Rscript
# Real-world SDM performance, parity, and ecological transfer benchmarks
# for `xmaxent` vs C++17 `xmaxent` and pure-Rust `maxentrust`.
#
# Usage:
#   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
#   R_LIBS_USER=/tmp/rlib_realbench Rscript benchmarks/run_real_benchmarks.R

suppressMessages({
  library(xmaxent)
  library(terra)
})

has_cpp  <- requireNamespace("xmaxentcpp", quietly = TRUE)
has_cran <- requireNamespace("maxentrust", quietly = TRUE)

gh_root <- Sys.getenv("XMAXENT_GITHUB_ROOT", unset = normalizePath("..", mustWork = FALSE))

read_peak_rss_mib <- function() {
  if (!file.exists("/proc/self/status")) return(NA_real_)
  st <- readLines("/proc/self/status", warn = FALSE)
  hwm <- grep("^VmHWM:", st, value = TRUE)
  if (!length(hwm)) return(NA_real_)
  as.numeric(sub("^VmHWM:\\s+([0-9]+).*$", "\\1", hwm[1L])) / 1024
}

clock <- function() proc.time()[["elapsed"]]

kl_div <- function(p, q) {
  keep <- p > 1e-30
  q_safe <- pmax(q[keep], 1e-30)
  max(0, sum(p[keep] * (log(p[keep]) - log(q_safe))))
}

supp_jaccard <- function(a, b, thr = 1e-7) {
  sa <- abs(a) > thr
  sb <- abs(b) > thr
  un <- sum(sa | sb)
  if (un == 0L) 1.0 else sum(sa & sb) / un
}

# ---- Benchmarking helper for one dataset -------------------------------------
bench_dataset <- function(
    title,
    env_list,
    occ_idx,
    types,
    n_hinges = 8L,
    n_thresholds = 8L,
    reps = 5L,
    rust_configs = NULL,
    include_cpp = has_cpp,
    include_cran = FALSE,
    scale_env = "maxent") {
  N <- length(env_list[[1L]])
  m <- length(occ_idx)
  K <- length(env_list)

  if (is.null(rust_configs)) {
    rust_configs <- list(
      list(label = "rust:newton",             opt = "newton",       args = list()),
      list(label = "rust:newton_ref3",        opt = "newton",       args = list(hessian_refresh = 3L)),
      list(label = "rust:lkj_vine",           opt = "lkj_vine",     args = list(vine_rank = 24L, lkj_eta = 1.05)),
      list(label = "rust:owlqn",              opt = "owlqn",        args = list()),
      list(label = "rust:tmpn_orthant",       opt = "tmpn_orthant", args = list()),
      list(label = "rust:pseudo_huber_exact", opt = "pseudo_huber", args = list(homotopy = TRUE, polish_cd = TRUE)),
      list(label = "rust:pseudo_huber_e1e3",  opt = "pseudo_huber", args = list(homotopy = FALSE, polish_cd = FALSE, smoothing_eps = 1e-3)),
      list(label = "rust:irls_ridge",         opt = "irls_ridge",   args = list()),
      list(label = "rust:fista_bb",           opt = "fista_bb",     args = list()),
      list(label = "rust:hadamard",           opt = "hadamard",     args = list()),
      list(label = "rust:sequential",         opt = "sequential",   args = list())
    )
  }

  # Reference tight Newton oracle (1e-11 KKT)
  sp_ref <- xmaxent_space(env_list, occ_idx, types = types,
                          n_hinges = n_hinges, n_thresholds = n_thresholds,
                          scale_env = scale_env)
  J <- xmaxent_space_info(sp_ref)$num_features
  f_ref <- xmaxent_fit(sp_ref, optimizer = "newton",
                       gradient_tolerance = 1e-11, convergence = 1e-12, max_iter = 500L)
  q_ref <- sp_ref$weights()
  f_star <- f_ref$loss

  # Also get exact L1 loss / primal_gap from Rust benchmark_solvers for each config
  rust_rows <- vector("list", length(rust_configs))
  for (ci in seq_along(rust_configs)) {
    cfg <- rust_configs[[ci]]
    run_one <- function() {
      t0 <- clock()
      sp <- xmaxent_space(env_list, occ_idx, types = types,
                          n_hinges = n_hinges, n_thresholds = n_thresholds,
                          scale_env = scale_env)
      b_ms <- 1000 * (clock() - t0)
      t1 <- clock()
      fit <- do.call(xmaxent_fit, c(list(sp, optimizer = cfg$opt), cfg$args))
      f_ms <- 1000 * (clock() - t1)
      t2 <- clock()
      pr <- xmaxent_predict(sp, env_list, fit = fit, type = "link")
      p_ms <- 1000 * (clock() - t2)
      stopifnot(length(pr) == N)
      q_hat <- sp$weights()
      list(build_ms = b_ms, fit_ms = f_ms, pred_ms = p_ms, fit = fit, q_hat = q_hat)
    }
    cat(sprintf("  [%s] (reps=%d) ... ", cfg$label, reps)); flush.console()
    invisible(run_one())
    runs <- replicate(reps, run_one(), simplify = FALSE)
    ft <- vapply(runs, `[[`, numeric(1), "fit_ms")
    cat(sprintf("med=%.1f ms\n", stats::median(ft))); flush.console()
    mi <- which.min(abs(ft - stats::median(ft)))[1L]
    r <- runs[[mi]]$fit
    q_hat <- runs[[mi]]$q_hat

    # Exact L1 loss at r$lambdas using benchmark_solvers when smooth mode is used
    l1_gap <- r$loss - f_star
    if (identical(cfg$opt, "pseudo_huber") && isFALSE(cfg$args$homotopy)) {
      btab <- xmaxent_benchmark_solvers(
        sp_ref, optimizers = "pseudo_huber",
        smoothing_eps = cfg$args$smoothing_eps,
        homotopy = FALSE, polish_cd = FALSE
      )
      l1_gap <- btab$primal_gap[1L]
    }
    rust_rows[[ci]] <- data.frame(
      engine_solver = cfg$label,
      build_ms      = stats::median(vapply(runs, `[[`, numeric(1), "build_ms")),
      fit_ms        = stats::median(ft),
      hess_ms       = 1000 * r$hessian_seconds,
      subprob_ms    = 1000 * r$subproblem_seconds,
      ls_ms         = 1000 * r$line_search_seconds,
      pred_ms       = stats::median(vapply(runs, `[[`, numeric(1), "pred_ms")),
      iters         = r$iterations,
      H_builds      = r$hessian_builds,
      H_reuses      = r$hessian_reuses,
      primal_gap    = l1_gap,
      kkt           = r$kkt_residual,
      kl_to_ref     = kl_div(q_ref, q_hat),
      df            = r$df,
      jaccard       = supp_jaccard(r$lambdas, f_ref$lambdas),
      converged     = r$converged,
      stringsAsFactors = FALSE
    )
  }

  # Optional C++17 xmaxent head-to-head
  cpp_rows <- list()
  cpp_diff <- NA_real_
  if (include_cpp) {
    env_mat <- do.call(cbind, env_list)
    cpp_ref_feats <- xmaxentcpp::maxent_generate_features(
      env_list, types = types, n_hinges = n_hinges, n_thresholds = n_thresholds
    )
    cpp_ref_fs <- xmaxentcpp::maxent_featured_space(N, occ_idx, cpp_ref_feats)
    cpp_ref_fit <- xmaxentcpp::maxent_fit(
      cpp_ref_fs, optimizer = "newton", gradient_tolerance = 1e-11,
      disable_convergence_test = TRUE, max_iter = 500L
    )
    cpp_diff <- abs(cpp_ref_fit$loss - f_star)

    # For large datasets (N >= 100k), run 1 timed rep for C++17 baseline after warm-up
    cpp_reps <- if (N >= 100000L) 1L else reps
    for (opt in c("newton", "owlqn", "sequential")) {
      run_cpp <- function() {
        t0 <- clock()
        feats <- xmaxentcpp::maxent_generate_features(
          env_list, types = types, n_hinges = n_hinges, n_thresholds = n_thresholds
        )
        fs <- xmaxentcpp::maxent_featured_space(N, occ_idx, feats)
        b_ms <- 1000 * (clock() - t0)
        t1 <- clock()
        fit <- xmaxentcpp::maxent_fit(fs, optimizer = opt)
        f_ms <- 1000 * (clock() - t1)
        t2 <- clock()
        pr <- xmaxentcpp::maxent_predict_env(fs, env_mat)
        p_ms <- 1000 * (clock() - t2)
        stopifnot(length(pr) == N)
        q_hat <- xmaxentcpp::maxent_model_weights(fs)
        list(build_ms = b_ms, fit_ms = f_ms, pred_ms = p_ms, fit = fit, q_hat = q_hat)
      }
      cat(sprintf("  [cpp17:%s] (reps=%d) ... ", opt, cpp_reps)); flush.console()
      invisible(run_cpp())
      runs <- replicate(cpp_reps, run_cpp(), simplify = FALSE)
      ft <- vapply(runs, `[[`, numeric(1), "fit_ms")
      cat(sprintf("med=%.1f ms\n", stats::median(ft))); flush.console()
      mi <- which.min(abs(ft - stats::median(ft)))[1L]
      r <- runs[[mi]]$fit
      q_hat <- runs[[mi]]$q_hat
      cpp_rows[[length(cpp_rows) + 1L]] <- data.frame(
        engine_solver = paste0("cpp17:", opt),
        build_ms      = stats::median(vapply(runs, `[[`, numeric(1), "build_ms")),
        fit_ms        = stats::median(ft),
        hess_ms       = 1000 * r$hessian_seconds,
        subprob_ms    = 1000 * r$subproblem_seconds,
        ls_ms         = 1000 * r$line_search_seconds,
        pred_ms       = stats::median(vapply(runs, `[[`, numeric(1), "pred_ms")),
        iters         = r$iterations,
        H_builds      = r$hessian_builds,
        H_reuses      = r$hessian_reuses,
        primal_gap    = r$loss - f_star,
        kkt           = r$kkt_residual,
        kl_to_ref     = kl_div(q_ref, q_hat),
        df            = sum(abs(r$lambdas) > 1e-12),
        jaccard       = supp_jaccard(r$lambdas, f_ref$lambdas),
        converged     = r$converged,
        stringsAsFactors = FALSE
      )
    }
  }

  # Optional CRAN maxentrust Sequential baseline
  cran_rows <- list()
  if (include_cran && has_cran) {
    run_cran <- function() {
      t0 <- clock()
      feats <- maxentrust::maxent_generate_features(
        env_list, types = types, n_hinges = n_hinges, n_thresholds = n_thresholds
      )
      fs <- maxentrust::maxent_featured_space(N, occ_idx, feats)
      b_ms <- 1000 * (clock() - t0)
      t1 <- clock()
      fit <- maxentrust::maxent_fit(fs)
      f_ms <- 1000 * (clock() - t1)
      q_hat <- maxentrust::maxent_get_weights(fs)
      list(build_ms = b_ms, fit_ms = f_ms, pred_ms = NA_real_, fit = fit, q_hat = q_hat)
    }
    invisible(run_cran())
    runs <- replicate(reps, run_cran(), simplify = FALSE)
    ft <- vapply(runs, `[[`, numeric(1), "fit_ms")
    mi <- which.min(abs(ft - stats::median(ft)))[1L]
    r <- runs[[mi]]$fit
    q_hat <- runs[[mi]]$q_hat
    cran_rows[[1L]] <- data.frame(
      engine_solver = "maxentrust:seq",
      build_ms      = stats::median(vapply(runs, `[[`, numeric(1), "build_ms")),
      fit_ms        = stats::median(ft),
      hess_ms       = NA_real_,
      subprob_ms    = NA_real_,
      ls_ms         = NA_real_,
      pred_ms       = NA_real_,
      iters         = r$iterations,
      H_builds      = NA_integer_,
      H_reuses      = NA_integer_,
      primal_gap    = r$loss - f_star,
      kkt           = NA_real_,
      kl_to_ref     = kl_div(q_ref, q_hat),
      df            = sum(abs(r$lambdas) > 1e-12),
      jaccard       = supp_jaccard(r$lambdas, f_ref$lambdas),
      converged     = r$converged,
      stringsAsFactors = FALSE
    )
  }

  tab <- do.call(rbind, c(rust_rows, cpp_rows, cran_rows))
  list(title = title, N = N, m = m, K = K, J = J, f_star = f_star,
       cpp_diff = cpp_diff, tab = tab)
}

fmt_table_md <- function(res) {
  hdr <- sprintf("### %s (`N=%d, m=%d, K=%d, J=%d, f*=%.9f%s`)",
                 res$title, res$N, res$m, res$K, res$J, res$f_star,
                 if (!is.na(res$cpp_diff)) sprintf(", |f*_rust - f*_cpp|=%.2e", res$cpp_diff) else "")
  lines <- c(
    hdr, "",
    "| engine:solver | build ms | fit ms | hess ms | step ms | ls ms | pred ms | iters | H_b/r | primal_gap | KKT | KL(q*\\|\\|q) | df | jaccard | conv |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
  )
  df <- res$tab
  for (i in seq_len(nrow(df))) {
    r <- df[i, ]
    f_num <- function(v, fmt) if (is.na(v)) "—" else sprintf(fmt, v)
    hb_r <- if (is.na(r$H_builds)) "—" else sprintf("%d/%d", r$H_builds, r$H_reuses)
    lines <- c(lines, sprintf(
      "| %s | %.2f | %.2f | %s | %s | %s | %s | %d | %s | %+.2e | %s | %.2e | %d | %.3f | %s |",
      r$engine_solver, r$build_ms, r$fit_ms,
      f_num(r$hess_ms, "%.2f"), f_num(r$subprob_ms, "%.2f"),
      f_num(r$ls_ms, "%.2f"), f_num(r$pred_ms, "%.2f"),
      r$iters, hb_r, r$primal_gap, f_num(r$kkt, "%.2e"),
      r$kl_to_ref, r$df, r$jaccard, if (isTRUE(r$converged)) "TRUE" else "FALSE"
    ))
  }
  c(lines, "")
}

# ---- Spatial-block CV helper (conditional IPP log-score) --------------------
run_spatial_cv <- function(title, coords_occ, env_all, occ_cell_pos, types,
                           n_hinges = 8L, betas = c(0.5, 1.0, 2.0),
                           solvers = c("newton", "owlqn", "tmpn_orthant",
                                       "pseudo_huber_exact", "pseudo_huber_e1e3",
                                       "pseudo_huber_e1e2", "irls_ridge", "sequential")) {
  # 4 geographic quadrant blocks defined by median lon/lat of presences
  med_x <- stats::median(coords_occ[, 1L])
  med_y <- stats::median(coords_occ[, 2L])
  occ_blk <- ifelse(coords_occ[, 1L] <= med_x,
                    ifelse(coords_occ[, 2L] <= med_y, 1L, 2L),
                    ifelse(coords_occ[, 2L] <= med_y, 3L, 4L))
  # Same geographic split on background cells if coords provided? Here coords_occ
  # splits presences into 4 spatial blocks while scoring against full/blocked bg.
  # Even cleaner: pass background coords too!
  stop("use run_spatial_cv_xy")
}

run_spatial_cv_xy <- function(title, bg_xy, occ_idx, env_list, types,
                              n_hinges = 8L, betas = c(0.5, 1.0, 2.0),
                              include_smooth = TRUE) {
  occ_r <- occ_idx + 1L
  med_x <- stats::median(bg_xy[occ_r, 1L])
  med_y <- stats::median(bg_xy[occ_r, 2L])
  bg_blk <- ifelse(bg_xy[, 1L] <= med_x,
                   ifelse(bg_xy[, 2L] <= med_y, 1L, 2L),
                   ifelse(bg_xy[, 2L] <= med_y, 3L, 4L))
  occ_blk <- bg_blk[occ_r]

  configs <- list(
    list(label = "newton",             opt = "newton",       args = list()),
    list(label = "lkj_vine",           opt = "lkj_vine",     args = list(vine_rank = 24L, lkj_eta = 1.05)),
    list(label = "owlqn",              opt = "owlqn",        args = list()),
    list(label = "sequential",         opt = "sequential",   args = list())
  )
  if (include_smooth) {
    configs <- c(configs, list(
      list(label = "pseudo_huber_exact", opt = "pseudo_huber", args = list(homotopy = TRUE, polish_cd = TRUE)),
      list(label = "pseudo_huber_e1e3",  opt = "pseudo_huber", args = list(homotopy = FALSE, polish_cd = FALSE, smoothing_eps = 1e-3)),
      list(label = "pseudo_huber_e1e2",  opt = "pseudo_huber", args = list(homotopy = FALSE, polish_cd = FALSE, smoothing_eps = 1e-2))
    ))
  }

  rows <- list()
  for (b in betas) {
    for (cfg in configs) {
      fold_ll <- numeric(4L)
      fold_m  <- integer(4L)
      fold_df <- numeric(4L)
      for (k in 1:4) {
        tr_bg  <- which(bg_blk != k)
        te_bg  <- which(bg_blk == k)
        tr_occ_orig <- occ_r[occ_blk != k]
        te_occ_orig <- occ_r[occ_blk == k]
        tr_occ_idx  <- as.integer(match(tr_occ_orig, tr_bg) - 1L)
        te_occ_idx  <- as.integer(match(te_occ_orig, te_bg) - 1L)
        env_tr <- lapply(env_list, `[`, tr_bg)
        env_te <- lapply(env_list, `[`, te_bg)
        sc_mode <- if (identical(cfg$opt, "sequential")) "maxent" else "zscore"
        sp <- xmaxent_space(env_tr, tr_occ_idx, types = types, n_hinges = n_hinges, scale_env = sc_mode)
        fit <- do.call(xmaxent_fit, c(list(sp, optimizer = cfg$opt, beta_multiplier = b), cfg$args))
        sc <- xmaxent_heldout_loglik(sp, env_te, te_occ_idx, fit = fit)
        fold_ll[k] <- sc$loglik
        fold_m[k]  <- sc$n_test_occ
        fold_df[k] <- fit$df
      }
      rows[[length(rows) + 1L]] <- data.frame(
        beta = b,
        solver = cfg$label,
        total_test_ll = sum(fold_ll),
        mean_ipp_score = sum(fold_ll) / sum(fold_m),
        mean_df = mean(fold_df),
        stringsAsFactors = FALSE
      )
    }
  }
  tab <- do.call(rbind, rows)
  list(title = title, tab = tab)
}

fmt_cv_md <- function(cv_res) {
  lines <- c(
    sprintf("### %s", cv_res$title), "",
    "| beta | solver | total held-out IPP loglik | mean IPP score / occ | mean df |",
    "|---:|---|---:|---:|---:|"
  )
  df <- cv_res$tab
  for (i in seq_len(nrow(df))) {
    r <- df[i, ]
    lines <- c(lines, sprintf("| %.2f | %s | %.4f | %.6f | %.1f |",
                              r$beta, r$solver, r$total_test_ll, r$mean_ipp_score, r$mean_df))
  }
  c(lines, "")
}

# ==============================================================================
# Load Real-World Ecological Landscapes
# ==============================================================================
md <- c(
  sprintf("# Real-World SDM Benchmark Results (`xmaxent` %s)", as.character(utils::packageVersion("xmaxent"))),
  "",
  sprintf("- **Platform**: `%s` (`%s`), `OMP_NUM_THREADS=%s`",
          R.version.string, R.version$platform, Sys.getenv("OMP_NUM_THREADS", "unset")),
  sprintf("- **C++17 `xmaxent` available**: `%s` | **CRAN `maxentrust` available**: `%s`",
          has_cpp, has_cran),
  ""
)

# ---- TIER 1: Abeillia abeillei (N = 2,371, m = 70, K = 2) --------------------
cat("=== TIER 1: Abeillia abeillei ===\n")
stack_rds <- system.file("extdata", "stack_1_12_crop.rds", package = "xmaxent")
if (!nzchar(stack_rds) || !file.exists(stack_rds)) {
  stack_rds <- file.path(gh_root, "xmaxent-devel", "inst", "extdata", "stack_1_12_crop.rds")
}
r1 <- terra::unwrap(readRDS(stack_rds))
v1 <- terra::values(r1)
k1 <- which(complete.cases(v1))
env1 <- as.list(as.data.frame(v1[k1, , drop = FALSE]))
e1 <- new.env(); utils::data("example_occ_df", package = "xmaxent", envir = e1)
c1 <- terra::cellFromXY(r1, cbind(e1$example_occ_df$long, e1$example_occ_df$lat))
occ1 <- as.integer(unique(na.omit(match(c1, k1))) - 1L)

res_1a <- bench_dataset(
  "Tier 1A: Abeillia abeillei (WorldClim BIO1+BIO12, LQH)",
  env1, occ1, types = c("linear", "quadratic", "hinge"), n_hinges = 8L, reps = 30L,
  include_cran = has_cran
)
md <- c(md, "## Tier 1: Neotropical Avian (*Abeillia abeillei*)", "", fmt_table_md(res_1a))

# Tier 1B: Extended Spline Bases (ISpline monotone & BSpline Group Lasso)
cat("=== TIER 1B: Abeillia Splines ===\n")
sp_iso <- xmaxent_space(env1, occ1, types = "ispline", n_splines = 6L)
iso_ref <- xmaxent_fit(sp_iso, optimizer = "newton", gradient_tolerance = 1e-11, convergence = 1e-12)
q_iso_ref <- sp_iso$weights()
iso_rows <- lapply(c("newton", "owlqn", "tmpn_orthant", "pseudo_huber"), function(opt) {
  runs <- replicate(15L, {
    sp <- xmaxent_space(env1, occ1, types = "ispline", n_splines = 6L)
    t0 <- clock()
    f <- xmaxent_fit(sp, optimizer = opt)
    ms <- 1000 * (clock() - t0)
    list(ms = ms, f = f, q = sp$weights())
  }, simplify = FALSE)
  ft <- vapply(runs, `[[`, numeric(1), "ms")
  mi <- which.min(abs(ft - stats::median(ft)))[1L]
  r <- runs[[mi]]$f
  stopifnot(all(r$lambdas >= -1e-12))
  data.frame(opt = opt, fit_ms = stats::median(ft),
             primal_gap = r$loss - iso_ref$loss, kkt = r$kkt_residual,
             kl = kl_div(q_iso_ref, runs[[mi]]$q), df = r$df,
             min_lam = min(r$lambdas), stringsAsFactors = FALSE)
})
iso_df <- do.call(rbind, iso_rows)
sp_grp <- xmaxent_space(env1, occ1, types = "bspline", n_splines = 6L)
grp_fit <- xmaxent_fit(sp_grp, optimizer = "newton", penalty = "group")
md <- c(md,
  "### Tier 1B: Monotone `ISpline` (sign-constrained `lambda >= 0`) & `BSpline` Group Lasso on *Abeillia*", "",
  "| optimizer | fit ms | primal_gap | KKT | KL(q*\\|\\|q) | df | min(lambda) |",
  "|---|---:|---:|---:|---:|---:|---:|",
  vapply(seq_len(nrow(iso_df)), function(i) {
    r <- iso_df[i, ]
    sprintf("| %s | %.2f | %+.2e | %.2e | %.2e | %d | %.2e |",
            r$opt, r$fit_ms, r$primal_gap, r$kkt, r$kl, r$df, r$min_lam)
  }, character(1)),
  "",
  sprintf("- `BSpline` Group Lasso (`newton`, `penalty = 'group'`): `loss = %.9f`, `df = %d/%d`, `kkt = %.2e`, `converged = %s`.",
          grp_fit$loss, grp_fit$df, xmaxent_space_info(sp_grp)$num_features,
          grp_fit$kkt_residual, grp_fit$converged),
  ""
)

# ---- TIER 2: Rhipicephalus microplus (N = 7,288, m = 215, K = 17) ------------
cat("=== TIER 2: Rhipicephalus microplus (17 WorldClim vars) ===\n")
b0 <- terra::unwrap(readRDS(file.path(gh_root, "xpam-devel", "data-raw", "bioclim_0.rds")))
e2 <- new.env(); load(file.path(gh_root, "xnicher", "data", "rhipicephalus_occ.rda"), envir = e2)
rh <- e2$rhipicephalus_occ
b0_crop <- terra::crop(b0, terra::ext(min(rh$lon) - 5, max(rh$lon) + 5, min(rh$lat) - 5, max(rh$lat) + 5))
v2 <- terra::values(b0_crop)
k2 <- which(complete.cases(v2))
env2 <- as.list(as.data.frame(v2[k2, , drop = FALSE]))
xy2 <- terra::xyFromCell(b0_crop, k2)
occ2 <- as.integer(unique(na.omit(match(terra::cellFromXY(b0_crop, cbind(rh$lon, rh$lat)), k2))) - 1L)

# 2A: LQH + SmoothHinge (J = 714 > 512 CG threshold)
cfg_2a <- list(
  list(label = "rust:newton_cg512",       opt = "newton",       args = list(cg_switch_threshold = 512L)),
  list(label = "rust:newton_dense1024",   opt = "newton",       args = list(cg_switch_threshold = 1024L)),
  list(label = "rust:newton_ref3",        opt = "newton",       args = list(hessian_refresh = 3L, cg_switch_threshold = 512L)),
  list(label = "rust:lkj_vine_k24",       opt = "lkj_vine",     args = list(vine_rank = 24L, lkj_eta = 1.05)),
  list(label = "rust:owlqn",              opt = "owlqn",        args = list()),
  list(label = "rust:tmpn_orthant",       opt = "tmpn_orthant", args = list(max_iter = 150L)),
  list(label = "rust:fista_bb",           opt = "fista_bb",     args = list(max_iter = 200L)),
  list(label = "rust:hadamard",           opt = "hadamard",     args = list(max_iter = 200L)),
  list(label = "rust:sequential",         opt = "sequential",   args = list())
)
res_2a <- bench_dataset(
  "Tier 2A: Rhipicephalus microplus (17 WorldClim, LQH+SmoothHinge, J=714)",
  env2, occ2, types = c("linear", "quadratic", "hinge", "smooth_hinge"),
  n_hinges = 10L, reps = 2L, rust_configs = cfg_2a
)

# 2B: LQPH (pairwise products, J = 442)
cfg_2b <- list(
  list(label = "rust:newton",             opt = "newton",       args = list()),
  list(label = "rust:newton_ref3",        opt = "newton",       args = list(hessian_refresh = 3L)),
  list(label = "rust:lkj_vine_k24",       opt = "lkj_vine",     args = list(vine_rank = 24L, lkj_eta = 1.05)),
  list(label = "rust:owlqn",              opt = "owlqn",        args = list()),
  list(label = "rust:fista_bb",           opt = "fista_bb",     args = list(max_iter = 200L)),
  list(label = "rust:hadamard",           opt = "hadamard",     args = list(max_iter = 200L)),
  list(label = "rust:sequential",         opt = "sequential",   args = list())
)
res_2b <- bench_dataset(
  "Tier 2B: Rhipicephalus microplus (17 WorldClim, LQPH with 136 products)",
  env2, occ2, types = c("linear", "quadratic", "product", "hinge"),
  n_hinges = 8L, reps = 2L, rust_configs = cfg_2b
)
md <- c(md, "## Tier 2: Strongly Collinear 17-Variable Tick Vector (*Rhipicephalus microplus*, max |r| = 0.993)",
        "", fmt_table_md(res_2a), fmt_table_md(res_2b))

# ---- TIER 3: Anopheles gambiae Regional West-Central Africa (N = 100,307) ----
cat("=== TIER 3: Anopheles gambiae Regional (N=100,307, 19 ERA5-Land vars) ===\n")
af_cal_path <- file.path(gh_root, "xsdm_anopheles", "data", "xbioclim_africa_9km", "africa_bioclim_2005.tif")
af_proj_path <- file.path(gh_root, "xsdm_anopheles", "data", "xbioclim_africa_9km", "africa_bioclim_2024.tif")
ag_csv <- file.path(gh_root, "xsdm_anopheles", "data", "gbif_anopheles_gambiae_1996_2025_africa.csv")
af_cal <- terra::rast(af_cal_path)
ag <- utils::read.csv(ag_csv)

af_sub <- terra::crop(af_cal, terra::ext(-18, 35, -10, 18))
v3 <- terra::values(af_sub)
k3 <- which(complete.cases(v3))
env3 <- as.list(as.data.frame(v3[k3, , drop = FALSE]))
xy3 <- terra::xyFromCell(af_sub, k3)
occ3 <- as.integer(unique(na.omit(match(terra::cellFromXY(af_sub, cbind(ag$lon, ag$lat)), k3))) - 1L)

cfg_3 <- list(
  list(label = "rust:newton",             opt = "newton",       args = list()),
  list(label = "rust:newton_ref3",        opt = "newton",       args = list(hessian_refresh = 3L)),
  list(label = "rust:lkj_vine_k24",       opt = "lkj_vine",     args = list(vine_rank = 24L, lkj_eta = 1.05)),
  list(label = "rust:owlqn",              opt = "owlqn",        args = list()),
  list(label = "rust:fista_bb",           opt = "fista_bb",     args = list(max_iter = 200L)),
  list(label = "rust:sequential",         opt = "sequential",   args = list())
)
res_3 <- bench_dataset(
  "Tier 3: Anopheles gambiae West-Central Africa (19 ERA5-Land, LQH)",
  env3, occ3, types = c("linear", "quadratic", "hinge"), n_hinges = 8L, reps = 2L,
  rust_configs = cfg_3
)
md <- c(md, "## Tier 3: Large Regional Malaria Vector (*Anopheles gambiae*, 100k cells x 19 ERA5-Land)",
        "", fmt_table_md(res_3))

# ---- TIER 4A: Continental Africa Full Raster (N = 297,274, K = 19) -----------
cat("=== TIER 4A: Continental Africa (N=297,274) ===\n")
v4 <- terra::values(af_cal)
k4 <- which(complete.cases(v4))
env4 <- as.list(as.data.frame(v4[k4, , drop = FALSE]))
occ4 <- as.integer(unique(na.omit(match(terra::cellFromXY(af_cal, cbind(ag$lon, ag$lat)), k4))) - 1L)

cfg_4 <- list(
  list(label = "rust:newton",             opt = "newton",       args = list()),
  list(label = "rust:newton_ref3",        opt = "newton",       args = list(hessian_refresh = 3L)),
  list(label = "rust:lkj_vine_k24",       opt = "lkj_vine",     args = list(vine_rank = 24L, lkj_eta = 1.05)),
  list(label = "rust:owlqn",              opt = "owlqn",        args = list()),
  list(label = "rust:sequential",         opt = "sequential",   args = list())
)
res_4a <- bench_dataset(
  "Tier 4A: Continental Africa Anopheles gambiae (19 ERA5-Land, LQH)",
  env4, occ4, types = c("linear", "quadratic", "hinge"), n_hinges = 5L, reps = 2L,
  rust_configs = cfg_4
)
md <- c(md, "## Tier 4: Continental-Scale Performance & Out-of-Sample Ecological Transfer",
        "", fmt_table_md(res_4a))

# ---- TIER 4B: 4-Fold Spatial-Block CV ----------------------------------------
cat("=== TIER 4B: 4-Fold Spatial-Block CV ===\n")
cv_rh <- run_spatial_cv_xy(
  "Tier 4B-1: Rhipicephalus microplus 4-Fold Spatial-Block CV (17 WorldClim, LQH)",
  xy2, occ2, env2, types = c("linear", "quadratic", "hinge"), n_hinges = 8L,
  include_smooth = FALSE
)
cv_ag <- run_spatial_cv_xy(
  "Tier 4B-2: Anopheles gambiae Regional 4-Fold Spatial-Block CV (19 ERA5-Land, LQ)",
  xy3, occ3, env3, types = c("linear", "quadratic"), n_hinges = 5L,
  include_smooth = TRUE
)
md <- c(md, fmt_cv_md(cv_rh), fmt_cv_md(cv_ag))

# ---- TIER 4C: 20-Year Temporal Climate Shift (2005 -> 2024) ------------------
cat("=== TIER 4C: 20-Year Temporal Shift (2005 -> 2024) ===\n")
af_proj <- terra::rast(af_proj_path)
v4_proj <- terra::values(af_proj)
k4_proj <- which(complete.cases(v4_proj))
env4_proj <- as.list(as.data.frame(v4_proj[k4_proj, , drop = FALSE]))

occ4_pre  <- as.integer(unique(na.omit(match(terra::cellFromXY(af_cal,  cbind(ag$lon[ag$year <= 2014], ag$lat[ag$year <= 2014])), k4))) - 1L)
occ4_post <- as.integer(unique(na.omit(match(terra::cellFromXY(af_proj, cbind(ag$lon[ag$year >= 2015], ag$lat[ag$year >= 2015])), k4_proj))) - 1L)

t_configs <- list(
  list(label = "newton",             opt = "newton",       args = list()),
  list(label = "lkj_vine",           opt = "lkj_vine",     args = list(vine_rank = 24L, lkj_eta = 1.05)),
  list(label = "owlqn",              opt = "owlqn",        args = list()),
  list(label = "sequential",         opt = "sequential",   args = list())
)
t_rows <- list()
for (b in c(0.5, 1.0, 2.0)) {
  sp_tr_z <- xmaxent_space(env4, occ4_pre, types = c("linear", "quadratic", "hinge"), n_hinges = 5L, scale_env = "zscore")
  sp_tr_m <- xmaxent_space(env4, occ4_pre, types = c("linear", "quadratic", "hinge"), n_hinges = 5L, scale_env = "maxent")
  for (cfg in t_configs) {
    sp_use <- if (identical(cfg$opt, "sequential")) sp_tr_m else sp_tr_z
    fit <- do.call(xmaxent_fit, c(list(sp_use, optimizer = cfg$opt, beta_multiplier = b), cfg$args))
    sc <- xmaxent_heldout_loglik(sp_use, env4_proj, occ4_post, fit = fit)
    t_rows[[length(t_rows) + 1L]] <- data.frame(
      beta = b, solver = cfg$label,
      test_ll = sc$loglik, mean_ipp_score = sc$mean_log_score,
      df = fit$df, stringsAsFactors = FALSE
    )
  }
}
t_df <- do.call(rbind, t_rows)
md <- c(md,
  sprintf("### Tier 4C: 20-Year Temporal Transfer (`2005` m_train=%d -> `2024` m_test=%d, Continental Africa N=%d)",
          length(occ4_pre), length(occ4_post), length(k4_proj)),
  "",
  "| beta | solver | held-out 2024 IPP loglik | mean IPP score / occ | df |",
  "|---:|---|---:|---:|---:|",
  vapply(seq_len(nrow(t_df)), function(i) {
    r <- t_df[i, ]
    sprintf("| %.2f | %s | %.4f | %.6f | %d |",
            r$beta, r$solver, r$test_ll, r$mean_ipp_score, r$df)
  }, character(1)),
  "",
  ""
)
# ---- TIER 5: Multi-Unit Scaling & Centering Ablation -------------------------
cat("=== TIER 5: Multi-Unit Scaling & Centering Ablation ===\n")
lin_quad_cor <- function(env_l, sm) {
  sapply(env_l, function(x) {
    if (sm == "maxent") {
      z <- (x - min(x)) / max(max(x) - min(x), 1e-12)
      abs(stats::cor(z, z * z))
    } else if (sm == "zscore") {
      z <- (x - mean(x)) / max(stats::sd(x), 1e-12)
      abs(stats::cor(z, z * z))
    } else {
      med <- stats::median(x)
      sc <- max(stats::IQR(x) / 1.3489795, 1e-12)
      z <- (x - med) / sc
      abs(stats::cor(z, z * z))
    }
  })
}

regimes <- list(
  list(label = "maxent + nopre", scale_env = "maxent", pre = FALSE),
  list(label = "maxent + pre",   scale_env = "maxent", pre = TRUE),
  list(label = "zscore + pre",   scale_env = "zscore", pre = TRUE),
  list(label = "robust + pre",   scale_env = "robust", pre = TRUE)
)
ab_solvers <- c("newton", "lkj_vine", "owlqn", "tmpn_orthant", "fista_bb")

ab_rows <- list()
for (reg in regimes) {
  max_lq <- max(lin_quad_cor(env2, reg$scale_env), na.rm = TRUE)
  sp_ab <- xmaxent_space(env2, occ2, types = c("linear", "quadratic", "product"),
                         scale_env = reg$scale_env)
  for (opt in ab_solvers) {
    xmaxent_set_lambdas(sp_ab, rep(0, xmaxent_space_info(sp_ab)$num_features))
    t0 <- clock()
    f_ab <- xmaxent_fit(sp_ab, optimizer = opt, precondition = reg$pre, max_iter = 500L)
    ms <- 1000 * (clock() - t0)
    ab_rows[[length(ab_rows) + 1L]] <- data.frame(
      regime = reg$label, solver = opt, max_lin_quad_cor = max_lq,
      fit_ms = ms, iters = f_ab$iterations, n_evals = f_ab$n_evals,
      kkt = f_ab$kkt_residual, df = f_ab$df, converged = f_ab$converged,
      stringsAsFactors = FALSE
    )
  }
}
ab_df <- do.call(rbind, ab_rows)
md <- c(
  md,
  "## Tier 5: Real-World Multi-Unit Scaling & Centering Ablation (*Rhipicephalus*, 17 WorldClim vars, `LQP`)",
  "",
  "| regime | solver | max \\|cor(L,Q)\\| | fit ms | iters | n_evals | KKT | df | conv |",
  "|---|---|---:|---:|---:|---:|---:|---:|---:|",
  vapply(seq_len(nrow(ab_df)), function(i) {
    r <- ab_df[i, ]
    sprintf("| %s | %s | %.4f | %.1f | %d | %d | %.2e | %d | %s |",
            r$regime, r$solver, r$max_lin_quad_cor, r$fit_ms, r$iters, r$n_evals,
            r$kkt, r$df, if (isTRUE(r$converged)) "TRUE" else "FALSE")
  }, character(1)),
  "",
  "## Tier 5B: LKJ (2009) Controlled-Collinearity Stress Sweep (`K = 20, J = 440, N = 6,000`)",
  ""
)

lkj_rows <- list()
for (eta_val in c(0.08, 0.25, 1.0, 5.0)) {
  set.seed(123)
  lk <- xmaxent_lkj_cor(20L, eta = eta_val, method = "cvine", seed = 77L)
  z <- matrix(stats::rnorm(6000L * 20L), nrow = 6000L, ncol = 20L) %*% t(lk$cholesky)
  env_lkj <- as.list(as.data.frame(z))
  names(env_lkj) <- paste0("v", seq_len(20L))
  occ_lkj <- which(z[, 1L] + 0.5 * z[, 2L] > stats::quantile(z[, 1L] + 0.5 * z[, 2L], 0.96)) - 1L
  sp_lkj <- xmaxent_space(env_lkj, as.integer(occ_lkj),
                          types = c("linear", "quadratic", "hinge"), n_hinges = 10L)
  f_ref_lkj <- xmaxent_fit(sp_lkj, optimizer = "newton", gradient_tolerance = 1e-10, convergence = 1e-11)
  q_ref_lkj <- sp_lkj$weights()
  for (cfg in list(
    list(label = "newton_dense", opt = "newton",   args = list(cg_switch_threshold = 1024L)),
    list(label = "newton_cg",    opt = "newton",   args = list(cg_switch_threshold = 256L)),
    list(label = "lkj_vine_k24", opt = "lkj_vine", args = list(vine_rank = 24L, lkj_eta = 1.05)),
    list(label = "owlqn",        opt = "owlqn",    args = list())
  )) {
    xmaxent_set_lambdas(sp_lkj, rep(0, xmaxent_space_info(sp_lkj)$num_features))
    t0 <- clock()
    f_l <- do.call(xmaxent_fit, c(list(sp_lkj, optimizer = cfg$opt), cfg$args))
    ms <- 1000 * (clock() - t0)
    lkj_rows[[length(lkj_rows) + 1L]] <- data.frame(
      eta = eta_val, log_det = lk$log_det, solver = cfg$label,
      fit_ms = ms, iters = f_l$iterations,
      primal_gap = f_l$loss - f_ref_lkj$loss,
      kl_to_ref = kl_div(q_ref_lkj, sp_lkj$weights()),
      kkt = f_l$kkt_residual, df = f_l$df,
      stringsAsFactors = FALSE
    )
  }
}
lkj_df <- do.call(rbind, lkj_rows)
md <- c(
  md,
  "| LKJ eta | log det(R) | solver | fit ms | iters | primal_gap | KL(q*\\|\\|q) | KKT | df |",
  "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
  vapply(seq_len(nrow(lkj_df)), function(i) {
    r <- lkj_df[i, ]
    sprintf("| %.2f | %.2f | %s | %.1f | %d | %+.2e | %.2e | %.2e | %d |",
            r$eta, r$log_det, r$solver, r$fit_ms, r$iters, r$primal_gap, r$kl_to_ref, r$kkt, r$df)
  }, character(1)),
  "",
  sprintf("**Process Peak RSS (`VmHWM`)**: `%.1f MiB`", read_peak_rss_mib())
)

dir.create("benchmarks", showWarnings = FALSE, recursive = TRUE)
writeLines(md, file.path("benchmarks", "RESULTS.md"))
cat(sprintf("\nDone! Peak RSS = %.1f MiB. Wrote benchmarks/RESULTS.md\n", read_peak_rss_mib()))
