test_that("exact optimization routes converge to matching Gibbs density and objective", {
  set.seed(42)
  n <- 120L
  env <- list(
    bio1 = seq(-1, 1, length.out = n),
    bio2 = sin(seq(0, 4, length.out = n))
  )
  occ <- seq(85L, 118L, by = 2L)
  sp <- xmaxent_space(env, occ, types = c("linear", "quadratic", "hinge"), n_hinges = 5L, scale_env = "maxent")

  tab <- xmaxent_benchmark_solvers(
    sp,
    optimizers = c("newton", "owlqn", "tmpn_orthant", "pseudo_huber", "irls_ridge", "fista_bb", "sequential")
  )
  expect_true(all(c("newton", "owlqn", "tmpn_orthant", "pseudo_huber", "irls_ridge") %in% tab$optimizer))
  exact_rows <- tab[tab$optimizer %in% c("newton", "owlqn", "tmpn_orthant", "pseudo_huber", "irls_ridge"), ]
  expect_true(all(exact_rows$kl_to_ref < 1e-8))
  expect_true(all(abs(exact_rows$primal_gap) < 1e-6))
})

test_that("collinear predictors agree in density KL even when lambdas lie on a flat face", {
  set.seed(7)
  n <- 100L
  x <- rnorm(n)
  env <- list(x1 = x, x2 = x + 1e-8 * rnorm(n), x3 = -x)
  sp <- xmaxent_space(env, 75:95, types = "linear")

  tab <- xmaxent_benchmark_solvers(sp, optimizers = c("newton", "owlqn", "tmpn_orthant", "pseudo_huber", "irls_ridge"))
  expect_true(all(tab$kl_to_ref < 1e-8))
  expect_true(all(abs(tab$primal_gap) < 1e-6))
})

test_that("product, threshold, xmaxent_predict, and heldout IPP loglik work", {
  set.seed(11)
  n <- 100L
  env <- list(bio1 = rnorm(n), bio12 = rnorm(n))
  env$bio1[81:100] <- env$bio1[81:100] + 1.5
  sp <- xmaxent_space(env, 80:99, types = c("linear", "quadratic", "product", "threshold", "hinge"),
                      n_hinges = 4L, n_thresholds = 4L)
  inf <- xmaxent_space_info(sp)
  expect_true("product" %in% inf$feature_kinds)
  expect_true("threshold" %in% inf$feature_kinds)
  fit <- xmaxent_fit(sp, optimizer = "newton")
  p_link <- xmaxent_predict(sp, env, fit = fit, type = "link")
  p_cl <- xmaxent_predict(sp, env, fit = fit, type = "cloglog")
  expect_equal(length(p_link), n)
  expect_true(all(p_cl >= 0 & p_cl <= 1))
  sc <- xmaxent_heldout_loglik(sp, env, 80:99, fit = fit)
  expect_true(is.finite(sc$mean_log_score))
})

test_that("multi-magnitude covariates, scale_env modes, and lossless precondition work", {
  set.seed(99)
  n <- 120L
  x <- rnorm(n)
  z <- rnorm(n)
  env_wild <- list(bio_tiny = 1e-4 * x, bio_huge = 1e4 * z + 5e5)
  env_wild$bio_tiny[91:120] <- env_wild$bio_tiny[91:120] + 1.8e-4

  for (sm in c("zscore", "maxent", "center", "robust")) {
    sp <- xmaxent_space(env_wild, 90:119, types = c("linear", "quadratic", "product", "hinge"),
                        n_hinges = 4L, scale_env = sm)
    expect_equal(xmaxent_space_info(sp)$scale_env, sm)
    for (opt in c("newton", "owlqn", "tmpn_orthant", "pseudo_huber")) {
      xmaxent_set_lambdas(sp, rep(0, xmaxent_space_info(sp)$num_features))
      fit <- xmaxent_fit(sp, optimizer = opt, precondition = TRUE)
      expect_true(fit$converged, info = paste(sm, opt))
      raw_pred <- xmaxent_predict(sp, env_wild, fit = fit, type = "raw")
      expect_lte(max(abs(raw_pred - sp$weights())), 1e-11)
    }
  }

  sp_max <- xmaxent_space(env_wild, 90:119, types = c("linear", "quadratic", "hinge"),
                          n_hinges = 5L, scale_env = "maxent")
  f_pre <- xmaxent_fit(sp_max, optimizer = "owlqn", precondition = TRUE)
  xmaxent_set_lambdas(sp_max, rep(0, xmaxent_space_info(sp_max)$num_features))
  f_no  <- xmaxent_fit(sp_max, optimizer = "owlqn", precondition = FALSE)
  expect_true(f_pre$converged)
  expect_lte(abs(f_pre$loss - f_no$loss), 1e-6)
})

test_that("lkj_vine optimizer and xmaxent_lkj_cor (cvine & onion) work cleanly", {
  for (m in c("cvine", "onion")) {
    lk <- xmaxent_lkj_cor(8L, eta = 0.25, method = m, seed = 17L)
    expect_equal(dim(lk$cor), c(8L, 8L))
    expect_lte(max(abs(tcrossprod(lk$cholesky) - lk$cor)), 1e-12)
    expect_true(all(eigen(lk$cor, symmetric = TRUE, only.values = TRUE)$values > 0))
  }
  set.seed(5)
  lk_col <- xmaxent_lkj_cor(6L, eta = 0.15, method = "cvine", seed = 3L)
  z <- matrix(rnorm(120L * 6L), nrow = 120L, ncol = 6L) %*% t(lk_col$cholesky)
  env <- as.list(as.data.frame(z))
  names(env) <- paste0("v", 1:6)
  env$v1[91:120] <- env$v1[91:120] + 1.5
  sp <- xmaxent_space(env, 90:119, types = c("linear", "quadratic", "hinge"), n_hinges = 4L)
  tab <- xmaxent_benchmark_solvers(sp, optimizers = c("newton", "lkj_vine"))
  expect_lte(tab$kl_to_ref[tab$optimizer == "lkj_vine"], 1e-8)
  expect_lte(abs(tab$primal_gap[tab$optimizer == "lkj_vine"]), 1e-6)

  expect_error(xmaxent_fit(sp, optimizer = "sequential"), "maxent")
  tab_def <- xmaxent_benchmark_solvers(sp)
  expect_false("sequential" %in% tab_def$optimizer)
})

test_that("ispline monotonicity, bspline group lasso, and bilevel sensitivity work", {
  n <- 80L
  env <- list(bio1 = seq(0, 1, length.out = n), bio2 = cos(seq(0, 3, length.out = n)))
  sp_iso <- xmaxent_space(env, seq(55L, 78L, by = 2L), types = "ispline", n_splines = 5L)
  for (opt in c("newton", "owlqn", "tmpn_orthant", "pseudo_huber")) {
    xmaxent_set_lambdas(sp_iso, rep(0, xmaxent_space_info(sp_iso)$num_features))
    fit <- xmaxent_fit(sp_iso, optimizer = opt)
    expect_true(all(fit$lambdas >= -1e-12), info = opt)
  }

  sp_grp <- xmaxent_space(env, seq(55L, 78L, by = 2L), types = "bspline", n_splines = 5L)
  fit_grp <- xmaxent_fit(sp_grp, optimizer = "newton", penalty = "group")
  expect_true(fit_grp$converged)
  rf <- xmaxent_refit(sp_grp, fit_grp)
  expect_true(is.finite(rf$loglik))
  expect_s3_class(logLik(fit_grp), "logLik")

  sp_ph <- xmaxent_space(list(x = seq(0, 1, length.out = 60L)), 45:58, types = "linear")
  f0 <- xmaxent_fit(sp_ph, optimizer = "pseudo_huber", homotopy = FALSE, polish_cd = FALSE, smoothing_eps = 1e-2, gradient_tolerance = 1e-10)
  sens <- xmaxent_bilevel_sensitivity(sp_ph, f0, beta_multiplier = 1.0, smoothing_eps = 1e-2)
  h <- 1e-4
  xmaxent_set_lambdas(sp_ph, 0)
  fp <- xmaxent_fit(sp_ph, optimizer = "pseudo_huber", homotopy = FALSE, polish_cd = FALSE, smoothing_eps = 1e-2, beta_multiplier = 1 + h, gradient_tolerance = 1e-10)
  xmaxent_set_lambdas(sp_ph, 0)
  fm <- xmaxent_fit(sp_ph, optimizer = "pseudo_huber", homotopy = FALSE, polish_cd = FALSE, smoothing_eps = 1e-2, beta_multiplier = 1 - h, gradient_tolerance = 1e-10)
  fd <- (fp$lambdas - fm$lambdas) / (2 * h)
  expect_equal(length(sens$dlambda_dbeta_mult), length(fd))
  expect_lte(max(abs(sens$dlambda_dbeta_mult - fd)), 1e-4)
})

test_that("FFI boundaries reject factors, matrices, NA values, and preserve space state", {
  df_fac <- data.frame(x = factor(1:10))
  expect_error(xmaxent_space(df_fac, 5:9, types = "linear"), "factor")
  expect_error(xmaxent_space(list(x = matrix(1:10, 5, 2)), 0:2, types = "linear"), "numeric vector")
  expect_error(xmaxent_space(list(x = c(1:9, NA_real_)), 0:4, types = "linear"), "finite")
  expect_error(xmaxent_space(list(x = 1:10), c(-1L, 2L), types = "linear"), "0-based")
  expect_error(xmaxent_space(list(x = 1:10), c(0L, 10L), types = "linear"), "0-based")

  sp <- xmaxent_space(list(x = seq(0, 1, length.out = 30L)), 20:28, types = "linear")
  expect_error(xmaxent_fit(sp, optimizer = "newton", fixed_at_zero = NA), "fixed_at_zero")
  expect_error(xmaxent_fit(sp, optimizer = "newton", max_iter = c(10L, 20L)), "single finite")

  xmaxent_set_lambdas(sp, 0.25)
  ll_before <- xmaxent_loglik(sp)
  invisible(xmaxent_benchmark_solvers(sp, optimizers = c("newton", "owlqn")))
  expect_lte(abs(xmaxent_loglik(sp) - ll_before), 1e-14)
})

test_that("xmaxent_path selects valid model on penalized and relaxed paths", {
  set.seed(12)
  env <- list(bio1 = rnorm(100), bio12 = rnorm(100))
  env$bio1[81:100] <- env$bio1[81:100] + 1.8
  sp <- xmaxent_space(env, 80:99, types = c("linear", "quadratic"))
  p1 <- xmaxent_path(sp, betas = c(4, 1, 0.25), type = "penalized")
  p2 <- xmaxent_path(sp, betas = c(4, 1, 0.25), type = "relaxed")
  expect_s3_class(p1, "xmaxent_path")
  expect_s3_class(p2, "xmaxent_path")
  expect_true(!is.na(p1$selected))
})
