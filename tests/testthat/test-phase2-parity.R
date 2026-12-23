test_that("Phase 2: experiment_key is invariant to occurrence order and refit exposes vcov/information/separation", {
  set.seed(101)
  env <- list(a = rnorm(80), b = rnorm(80))
  env$a[61:80] <- env$a[61:80] + 1.2
  sp1 <- xmaxent_space(env, 60:79, types = "linear")
  sp2 <- xmaxent_space(env, rev(60:79), types = "linear")
  expect_identical(xmaxent_space_info(sp1)$experiment_key, xmaxent_space_info(sp2)$experiment_key)

  fit <- xmaxent_fit(sp1, optimizer = "newton", beta_multiplier = 0.2)
  rf <- xmaxent_refit(sp1, fit)
  expect_true(is.matrix(rf$vcov))
  expect_true(is.matrix(rf$information))
  expect_equal(dim(rf$vcov), c(rf$df, rf$df))
  expect_equal(dim(rf$information), c(rf$df, rf$df))
  expect_equal(rf$separation_type, "none")
  expect_false(rf$separation_suspected)

  # Coordinate separation check
  env_sep <- list(x = seq(0, 1, length.out = 50))
  sp_sep <- xmaxent_space(env_sep, c(49L, 49L, 49L), types = "linear")
  f_sep <- xmaxent_fit(sp_sep, optimizer = "newton", beta_multiplier = 0.05)
  rf_sep <- xmaxent_refit(sp_sep, f_sep)
  expect_true(rf_sep$separation_suspected)
  expect_equal(rf_sep$separation_type, "coordinate")
})

test_that("Phase 2: intercept-free bspline is full rank and QR nspline matches splines::ns column space", {
  skip_if_not_installed("splines")
  set.seed(21)
  x <- seq(-2, 3, length.out = 90)
  env <- list(bio1 = x)
  occ <- c(8L, 20L, 32L, 38L, 42L, 45L, 48L, 52L, 62L, 78L)

  sp_b <- xmaxent_space(env, occ, types = "bspline", n_splines = 5L, scale_env = "maxent")
  fit_b <- xmaxent_fit(sp_b, optimizer = "newton", penalty = "group", beta_multiplier = 0.1)
  rf_b <- xmaxent_refit(sp_b, fit_b)
  expect_true(rf_b$converged)
  expect_equal(rf_b$rank, length(rf_b$active))
  expect_false(rf_b$separation_suspected)

  sp_n <- xmaxent_space(env, occ, types = "nspline", n_splines = 5L, scale_env = "maxent")
  inf_n <- xmaxent_space_info(sp_n)
  # Evaluate basis columns on grid via unit-vector lambdas
  J_n <- inf_n$num_features
  B_rust <- vapply(seq_len(J_n), function(j) {
    lam <- numeric(J_n)
    lam[j] <- 1.0
    xmaxent_predict(sp_n, list(bio1 = x), fit = lam, type = "link")
  }, numeric(length(x)))
  ik <- seq(-2, 3, length.out = 6L)[2:5]
  B_r <- splines::ns(x, knots = ik, Boundary.knots = c(-2, 3), intercept = FALSE)
  expect_equal(ncol(B_rust), ncol(B_r))
  # Column spaces must match (projection residual ~ 0)
  Q_r <- qr.Q(qr(B_r))
  resid <- B_rust - Q_r %*% crossprod(Q_r, B_rust)
  expect_lte(max(abs(resid)), 1e-10)
})

test_that("Phase 2: monotone, categorical, and smooth_width work as expected", {
  set.seed(55)
  n <- 100L
  env <- data.frame(
    temp = seq(0, 10, length.out = n),
    precip = sin(seq(0, 4, length.out = n)),
    soil = factor(rep(c("sand", "clay", "loam"), length.out = n))
  )
  occ <- 70:95L
  sp <- xmaxent_space(
    env, occ,
    types = c("linear", "product", "smooth_hinge"),
    n_hinges = 4L,
    smooth_width = 0.5,
    categorical = "soil",
    monotone = c(temp = "decreasing")
  )
  inf <- xmaxent_space_info(sp)
  # temp must have only ispline with sign_constraint == -1 and no product involving temp
  temp_idx <- which(inf$var_indices == 0L)
  expect_true(all(inf$feature_kinds[temp_idx] == "ispline"))
  expect_true(all(inf$sign_constraints[temp_idx] == -1L))
  expect_false(any(inf$feature_kinds == "product" & grepl("temp", inf$feature_names)))
  expect_true(any(inf$feature_kinds == "binary"))

  fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.3)
  expect_true(fit$converged)
  expect_true(all(fit$lambdas[temp_idx] <= 1e-12))

  rc_cat <- xmaxent_response_curve(sp, var = "soil", fit = fit)
  expect_equal(nrow(rc_cat), 3L)

  pred <- xmaxent_predict(sp, env[1:5, ], fit = fit, type = "cloglog")
  expect_equal(length(pred), 5L)
  expect_true(all(is.finite(pred)))
})

test_that("Phase 2: xmaxent_vsp, xmaxent_niche, xmaxent_profile_likelihood, and xmaxent_path_select work", {
  set.seed(12)
  env <- list(temp = seq(10, 26, length.out = 160))
  vsp <- xmaxent_vsp(env, optimum = c(temp = 18), breadth = c(temp = 2.5), n = 180L)

  for (sm in c("zscore", "maxent")) {
    sp <- xmaxent_space(vsp$env_vals, vsp$sample_indices, types = c("linear", "quadratic"), scale_env = sm)
    fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.05)
    mle <- xmaxent_refit(sp, fit)
    niche <- xmaxent_niche(sp, mle)
    expect_equal(niche$parameters$status, "interior_peak")
    expect_lt(abs(niche$parameters$optimum - 18), 1.0)
    expect_lt(abs(niche$parameters$breadth - 2.5), 1.0)

    prof_opt <- xmaxent_profile_likelihood(niche, "temp", parameter = "optimum")
    expect_true(prof_opt$identifiable)
    expect_true(all(is.finite(prof_opt$ci)))
    expect_lte(prof_opt$ci[1L], prof_opt$estimate)
    expect_gte(prof_opt$ci[2L], prof_opt$estimate)

    prof_br <- xmaxent_profile_likelihood(niche, "temp", parameter = "breadth")
    expect_true(prof_br$identifiable)
  }

  sp_p <- xmaxent_space(vsp$env_vals, vsp$sample_indices, types = c("linear", "quadratic"))
  p <- xmaxent_path(sp_p, betas = c(2, 0.5, 0.1), optimizer = "newton", include_null = TRUE)
  sel <- xmaxent_path_select(p, sp_p)
  expect_true(is.list(sel))
})

test_that("Phase 2: spatial CV inner buffer exclusion, transfer_distance, importance RNG, and chunked raster", {
  set.seed(33)
  env <- data.frame(temp = rep(seq(0, 1, length.out = 20), 3), noise = rnorm(60))
  blocks <- rep(1:3, each = 20)
  occ <- c(15L, 16L, 17L, 18L, 19L, 35L, 36L, 37L, 38L, 39L, 55L, 56L, 57L, 58L, 59L)
  xy <- cbind(x = seq_len(60), y = rep(0, 60))

  td <- xmaxent_transfer_distance(
    env, occ, blocks, xy, buffers = c(0, 3),
    feature_sets = list(lin = "linear", lq = c("linear", "quadratic")),
    betas = c(0.5, 1.0),
    optimizer = "newton"
  )
  expect_equal(nrow(td$summary), 2L)
  expect_equal(nrow(td$folds), 6L)

  sp <- xmaxent_space(env, occ, types = "linear")
  fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.2)
  set.seed(999)
  seed_before <- .GlobalEnv$.Random.seed
  imp <- xmaxent_importance(sp, env, occ, fit = fit, n_perm = 5L, seed = 7L)
  expect_identical(.GlobalEnv$.Random.seed, seed_before)
  expect_true(all(c("log_score_drop", "log_score_drop_sd", "auc_drop") %in% names(imp)))

  if (requireNamespace("terra", quietly = TRUE)) {
    r1 <- terra::rast(nrows = 12, ncols = 12, xmin = 0, xmax = 12, ymin = 0, ymax = 12,
                      vals = seq(0, 1, length.out = 144))
    rf <- r1
    terra::values(rf) <- rep(1:3, length.out = 144)
    levels(rf) <- data.frame(ID = 1:3, lc = c("a", "b", "c"))
    rs <- c(r1, rf)
    names(rs) <- c("bio1", "lc")
    pts <- cbind(x = c(8.5, 9.5, 10.5, 11.5), y = c(1.5, 2.5, 1.5, 0.5))
    sp_r <- xmaxent_space_rast(rs, pts, types = "linear", allow_categorical = TRUE, chunk_rows = 4L)
    expect_true(all(xmaxent_space_info(sp_r)$is_categorical == c(FALSE, TRUE)))
    fit_r <- xmaxent_fit(sp_r, optimizer = "newton", beta_multiplier = 0.5)
    pr_r <- xmaxent_predict_rast(sp_r, rs, fit = fit_r, chunk_rows = 4L)
    expect_true(any(is.finite(terra::values(pr_r))))
  }
})
