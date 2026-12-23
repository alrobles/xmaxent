test_that("Default xmaxent_fit works on zscore spaces and sequential rejects monotone constraints", {
  skip_if_not_installed("xmaxentrust")

  set.seed(301)
  env <- data.frame(bio1 = seq(0, 10, length.out = 60), bio2 = rnorm(60))
  sp_def <- xmaxent_space(env, 40:59, types = c("linear", "quadratic"))
  fit_def <- xmaxent_fit(sp_def)
  expect_equal(fit_def$optimizer, "newton")
  expect_true(fit_def$converged)
  expect_true(is.finite(fit_def$moment_residual))

  sp_mono <- xmaxent_space(
    env, 40:59, types = "ispline", n_splines = 4L,
    scale_env = "maxent", monotone = c(bio1 = "increasing")
  )
  expect_error(xmaxent_fit(sp_mono, optimizer = "sequential"), "sign constraints")
  expect_error(xmaxent_path(sp_mono, optimizer = "sequential", betas = c(1, 0.5)), "sign_constraints")
})

test_that("Elastic-Net alpha < 1 optimizes identical objective with precondition TRUE vs FALSE", {
  skip_if_not_installed("xmaxentrust")

  set.seed(302)
  env <- data.frame(
    x1 = seq(0, 1, length.out = 80),
    x2 = 1e4 * sin(seq(0, 4, length.out = 80)),
    x3 = 1e-3 * rnorm(80)
  )
  sp_t <- xmaxent_space(env, 50:79, types = c("linear", "quadratic"))
  sp_f <- xmaxent_space(env, 50:79, types = c("linear", "quadratic"))

  for (alp in c(0.5, 0.0)) {
    fit_t <- xmaxent_fit(
      sp_t, optimizer = "newton", alpha = alp, beta_multiplier = 0.25,
      precondition = TRUE, gradient_tolerance = 1e-9, convergence = 1e-11
    )
    fit_f <- xmaxent_fit(
      sp_f, optimizer = "newton", alpha = alp, beta_multiplier = 0.25,
      precondition = FALSE, gradient_tolerance = 1e-9, convergence = 1e-11
    )
    expect_true(fit_t$converged && fit_f$converged)
    expect_equal(fit_t$loss, fit_f$loss, tolerance = 1e-7)
    expect_equal(fit_t$lambdas, fit_f$lambdas, tolerance = 1e-4)
    expect_equal(sp_t$weights(), sp_f$weights(), tolerance = 1e-6)
  }

  expect_error(xmaxent_path(sp_t, alpha = 0.0), "betas")
})

test_that("Java schedule groups are permutation-invariant and non-convex LLA certifies true KKT", {
  skip_if_not_installed("xmaxentrust")

  set.seed(303)
  env1 <- data.frame(
    a = seq(0, 1, length.out = 70),
    b = cos(seq(0, 3, length.out = 70)),
    c = rnorm(70)
  )
  env2 <- env1[, c("c", "a", "b")]

  sp1 <- xmaxent_space(env1, 45:69, types = c("linear", "bspline"), n_splines = 5L)
  sp2 <- xmaxent_space(env2, 45:69, types = c("linear", "bspline"), n_splines = 5L)
  bm1 <- xmaxent_beta_max(sp1, penalty = "group", reg_schedule = "java")
  bm2 <- xmaxent_beta_max(sp2, penalty = "group", reg_schedule = "java")
  expect_equal(bm1, bm2, tolerance = 1e-11)

  f1 <- xmaxent_fit(sp1, optimizer = "lkj_vine", penalty = "group", reg_schedule = "java", beta_multiplier = 0.2)
  f2 <- xmaxent_fit(sp2, optimizer = "lkj_vine", penalty = "group", reg_schedule = "java", beta_multiplier = 0.2)
  expect_equal(f1$loss, f2$loss, tolerance = 1e-6)

  # Warm-started MCP/SCAD with Java schedule certifies true folded KKT
  sp_nc <- xmaxent_space(env1, 45:69, types = c("linear", "quadratic"))
  for (pen in c("mcp", "scad")) {
    fit_nc <- xmaxent_fit(
      sp_nc, optimizer = "newton", penalty = pen, reg_schedule = "java",
      beta_multiplier = 0.3, lla_steps = 12L, gradient_tolerance = 1e-7
    )
    expect_true(fit_nc$converged)
    expect_lt(fit_nc$kkt_residual, 1e-6)
  }
})

test_that("Strong-Rule group path certifies Euclidean KKT and smooth pseudo_huber skips L1 null shortcut", {
  skip_if_not_installed("xmaxentrust")

  set.seed(304)
  env <- data.frame(a = seq(0, 1, length.out = 60), b = sin(seq(0, 4, length.out = 60)))
  sp <- xmaxent_space(env, 40:59, types = c("linear", "bspline"), n_splines = 5L)
  pth <- xmaxent_path(
    sp, optimizer = "lkj_vine", penalty = "group", n_betas = 5L,
    strong_rule = TRUE, gradient_tolerance = 1e-6
  )
  expect_true(all(pth$summary$converged))
  kkts <- vapply(pth$fits, `[[`, numeric(1), "kkt_residual")
  expect_true(all(kkts < 1e-5))

  # Smooth pseudo_huber (homotopy = FALSE, polish_cd = FALSE) has no finite L1 null threshold
  sp_ph <- xmaxent_space(env, 40:59, types = "linear")
  bmax <- xmaxent_beta_max(sp_ph)
  pth_ph <- xmaxent_path(
    sp_ph, betas = c(bmax * 1.5, bmax * 0.5),
    optimizer = "pseudo_huber", homotopy = FALSE, polish_cd = FALSE
  )
  expect_gt(max(abs(pth_ph$fits[[1]]$lambdas)), 1e-6)
})

test_that("pseudo_huber handles CG-threshold drop without panic and bilevel sensitivity matches FD", {
  skip_if_not_installed("xmaxentrust")

  set.seed(305)
  env <- as.data.frame(matrix(rnorm(70 * 6), ncol = 6))
  names(env) <- paste0("v", 1:6)
  mono <- stats::setNames(rep("increasing", 6), names(env))
  sp_m <- xmaxent_space(env, 45:69, types = "ispline", n_splines = 4L, monotone = mono)
  expect_gt(xmaxent_space_info(sp_m)$num_features, 16L)
  fit_ph_cg <- xmaxent_fit(
    sp_m, optimizer = "pseudo_huber", cg_switch_threshold = 16L,
    homotopy = FALSE, polish_cd = FALSE, max_iter = 100L
  )
  expect_true(all(is.finite(fit_ph_cg$lambdas)))

  # Bilevel sensitivity with precondition = TRUE and alpha = 0.5 matches finite differences
  env2 <- data.frame(x = seq(0, 1, length.out = 50), y = cos(seq(0, 3, length.out = 50)))
  sp2 <- xmaxent_space(env2, 35:49, types = "linear")
  bm <- 0.8
  h <- 1e-4
  f0 <- xmaxent_fit(
    sp2, optimizer = "pseudo_huber", homotopy = FALSE, polish_cd = FALSE,
    beta_multiplier = bm, alpha = 0.5, precondition = TRUE,
    smoothing_eps = 1e-3, gradient_tolerance = 1e-10, convergence = 1e-12
  )
  fp <- xmaxent_fit(
    sp2, optimizer = "pseudo_huber", homotopy = FALSE, polish_cd = FALSE,
    beta_multiplier = bm + h, alpha = 0.5, precondition = TRUE,
    smoothing_eps = 1e-3, gradient_tolerance = 1e-10, convergence = 1e-12
  )
  fm <- xmaxent_fit(
    sp2, optimizer = "pseudo_huber", homotopy = FALSE, polish_cd = FALSE,
    beta_multiplier = bm - h, alpha = 0.5, precondition = TRUE,
    smoothing_eps = 1e-3, gradient_tolerance = 1e-10, convergence = 1e-12
  )
  sens <- xmaxent_bilevel_sensitivity(
    sp2, f0, beta_multiplier = bm, smoothing_eps = 1e-3, precondition = TRUE, alpha = 0.5
  )
  fd <- (fp$lambdas - fm$lambdas) / (2 * h)
  expect_equal(sens$dlambda_dbeta_mult, fd, tolerance = 1e-4)
})

test_that("Threshold and hinge predictions clamp out-of-range covariates", {
  skip_if_not_installed("xmaxentrust")

  env <- data.frame(x = seq(0, 10, length.out = 50))
  for (sm in c("zscore", "maxent")) {
    sp <- xmaxent_space(env, 35:49, types = c("threshold", "hinge"), n_thresholds = 4L, n_hinges = 4L, scale_env = sm)
    fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.2)
    ext <- data.frame(x = c(-100, 0, 10, 100))
    pr <- xmaxent_predict(sp, ext, fit = fit, type = "link")
    expect_equal(pr[1], pr[2], tolerance = 1e-12)
    expect_equal(pr[4], pr[3], tolerance = 1e-12)
  }
})

test_that("xmaxent_evaluate and xmaxent_ellipsoid_equiv preserve space state and compute finite gain", {
  skip_if_not_installed("xmaxentrust")

  set.seed(306)
  env <- data.frame(x = seq(0, 1, length.out = 50), y = sin(seq(0, 3, length.out = 50)))
  bw <- seq(0.5, 1.5, length.out = 50)
  sp <- xmaxent_space(env, 35:49, types = c("linear", "quadratic"), bias_weights = bw)
  fit1 <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.2)
  fit2 <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 1.0)
  xmaxent_set_lambdas(sp, fit1$lambdas)
  before <- sp$get_lambdas()

  ev_tr <- xmaxent_evaluate(sp, fit = fit2, test_indices = 35:49, n_bootstrap = 20L)
  expect_equal(sp$get_lambdas(), before, tolerance = 1e-15)
  expect_true(is.finite(ev_tr$gain))
  expect_equal(ev_tr$gain, (ev_tr$ipp_loglik - xmaxent_space_info(sp)$null_loglik) / 15, tolerance = 1e-12)

  ev_te <- xmaxent_evaluate(sp, fit = fit2, newdata = env, test_indices = 35:49, n_bootstrap = 20L)
  expect_true(is.finite(ev_te$gain))
  expect_error(xmaxent_evaluate(sp, fit = fit2, test_indices = -1L), "test_indices")
  expect_equal(sp$get_lambdas(), before, tolerance = 1e-15)

  eq <- xmaxent_ellipsoid_equiv(sp, fit = fit2, mu = c(x = 0.5, y = 0), breadth = c(x = 0.3, y = 0.5))
  expect_equal(sp$get_lambdas(), before, tolerance = 1e-15)
  expect_true(is.finite(eq$schoener_d))
})

test_that("Ellipsoid extraction is scale-free, coherent under projection, and guards products", {
  skip_if_not_installed("xmaxentrust")

  set.seed(307)
  env <- xmaxent_virtual_env(n = 600L, k = 2L, means = c(0, 0), sds = c(1e5, 1e5), seed = 307L)
  sp <- xmaxent_space(env, 0:49, types = c("linear", "quadratic", "product"))
  mu_t <- c(env1 = 1e4, env2 = -2e4)
  sd_t <- c(env1 = 8e4, env2 = 9e4)
  m <- xmaxent_ellipsoid_to_maxent(sp, mu = mu_t, breadth = sd_t, apply = TRUE)
  el_null <- xmaxent_maxent_to_ellipsoid(sp)
  expect_true(el_null$is_spd)
  expect_equal(el_null$mu, mu_t, tolerance = 1e-4)

  # Projected precision equals inverse of projected cov
  lam_sad <- m$lambdas
  lam_sad[2] <- 0.5
  el_proj <- xmaxent_maxent_to_ellipsoid(sp, fit = lam_sad, project_spd = TRUE)
  expect_equal(el_proj$status, "projected_spd")
  expect_equal(el_proj$precision %*% el_proj$cov, diag(2), tolerance = 1e-8, ignore_attr = TRUE)

  # Non-SPD cov rejected cleanly
  bad_cov <- matrix(c(1, 2, 2, 1), 2, 2)
  expect_error(xmaxent_virtual_response(env, optimum = mu_t, cov = bad_cov), "positive-definite")

  # Active product interaction flagged in xmaxent_niche / profile likelihood
  v <- xmaxent_vsp(env, optimum = mu_t, breadth = sd_t, cor = matrix(c(1, 0.5, 0.5, 1), 2, 2), n = 300L)
  sp_p <- xmaxent_space(v$env_vals, v$sample_indices, types = c("linear", "quadratic", "product"))
  fit_p <- xmaxent_fit(sp_p, optimizer = "newton", beta_multiplier = 0.02)
  mle_p <- xmaxent_refit(sp_p, fit_p)
  niche_p <- xmaxent_niche(sp_p, mle_p)
  expect_true(all(niche_p$parameters$status == "non_quadratic_basis"))
  expect_error(xmaxent_profile_likelihood(niche_p, target = "env1", parameter = "optimum"), "product")
})

test_that("Spatial CV Haversine, response curves with non-syntactic names, and FFI bounds hold", {
  skip_if_not_installed("xmaxentrust")

  set.seed(308)
  coords <- cbind(lon = c(seq(-10, -8, length.out = 10), seq(-5, -3, length.out = 10), seq(0, 2, length.out = 10)),
                  lat = rep(40, 30))
  env_cv <- data.frame(temp = rep(seq(0, 1, length.out = 10), 3))
  cv <- xmaxent_spatial_cv(
    env_cv, c(7L, 8L, 16L, 18L, 27L, 29L),
    blocks = rep(1:3, each = 10),
    feature_sets = list("linear"),
    coords = coords, buffer = 50, lonlat = TRUE, optimizer = "newton"
  )
  expect_equal(cv$folds$feature_set, rep("fs_1", 3))
  expect_true(all(cv$folds$converged))

  env_ns <- list(`bio-1` = seq(0, 1, length.out = 40), `temp (C)` = cos(seq(0, 3, length.out = 40)))
  sp_ns <- xmaxent_space(env_ns, 25:39, types = "linear")
  fit_ns <- xmaxent_fit(sp_ns, optimizer = "newton")
  rc <- xmaxent_response_curve(sp_ns, var = "bio-1", fit = fit_ns, n_grid = 10L)
  expect_equal(nrow(rc), 10L)
  expect_true(all(is.finite(rc$response)))

  expect_error(sp_ns$mess(list(`bio-1` = 1:5)), "variable count")
  expect_error(
    sp_ns$predictive_importance(env_ns, 25:39, c(1.0), numeric(0), 2L, 1L),
    "lambdas length"
  )
})
