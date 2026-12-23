test_that("xmaxent_spatial_folds builds deterministic chord folds without mutating .Random.seed", {
  skip_if_not_installed("xmaxentrust")

  set.seed(2026)
  seed_before <- .Random.seed
  coords <- cbind(
    lon = c(seq(-105, -100, length.out = 20), seq(-75, -70, length.out = 20)),
    lat = c(seq(18, 22, length.out = 20), seq(40, 44, length.out = 20))
  )
  f1 <- xmaxent_spatial_folds(coords, k = 4L, lonlat = TRUE, seed = 42L)
  expect_identical(.Random.seed, seed_before)
  f2 <- xmaxent_spatial_folds(coords, k = 4L, lonlat = TRUE, seed = 42L)
  expect_identical(f1, f2)
  expect_equal(length(unique(f1)), 4L)

  # Poles and antimeridian edge cases
  edge_coords <- cbind(lon = c(-180, 180, 0, 10, -10, 45), lat = c(90, -90, 0, 89.9, -89.9, 0))
  fe <- xmaxent_spatial_folds(edge_coords, k = 3L, lonlat = TRUE, seed = 7L)
  expect_equal(length(fe), 6L)
})

test_that("xmaxent_aoa formally delimits interpolation, gaps, combinatorial, univariate, and novel regimes", {
  skip_if_not_installed("xmaxentrust")

  set.seed(401)
  n_lobe <- 45L
  t1 <- seq(0, 1, length.out = n_lobe)
  env <- data.frame(
    x1 = c(-3.0 + 0.8 * t1, 2.2 + 0.8 * t1),
    x2 = c(-3.0 + 0.8 * t1 + rnorm(n_lobe, sd = 0.03), 2.2 + 0.8 * t1 + rnorm(n_lobe, sd = 0.03))
  )
  occ <- c(0:14, 75:89)
  sp <- xmaxent_space(env, occ, types = "linear")
  fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.2)

  # Self-scoring without newdata works
  aoa_self <- xmaxent_aoa(sp, fit = fit, weights = "equal")
  expect_s3_class(aoa_self, "xmaxent_aoa")
  expect_equal(length(aoa_self$aoa), nrow(env))
  expect_gt(mean(aoa_self$aoa), 0.85)

  # Probe the 6 continuous regimes:
  # 1: interior training point (-2.6, -2.6) -> interpolation_applicable
  # 2: interior valley (0, 0) -> interpolation_gap (NT1==0, NT2<=1, DI>threshold)
  # 3: off-diagonal corner (-2.6, 2.6) -> extrapolation_combinatorial_outside_aoa (NT1==0, NT2>1)
  # 4: tiny nudge just past max(x1) -> extrapolation_univariate_applicable
  # 5: far out-of-range (10, 10) -> extrapolation_univariate_outside_aoa
  probe <- data.frame(
    x1 = c(-2.6, 0.0, -2.6, max(env$x1) + 1e-3, 10.0),
    x2 = c(-2.6, 0.0, 2.6, max(env$x2), 10.0)
  )
  sc <- xmaxent_aoa(sp, probe, fit = fit, weights = "equal")
  expect_equal(as.character(sc$regime), c(
    "interpolation_applicable",
    "interpolation_gap",
    "extrapolation_combinatorial_outside_aoa",
    "extrapolation_univariate_applicable",
    "extrapolation_univariate_outside_aoa"
  ))
  expect_equal(sc$aoa, c(TRUE, FALSE, FALSE, TRUE, FALSE))
  expect_equal(sc$is_interpolation, c(TRUE, TRUE, FALSE, FALSE, FALSE))
  expect_equal(sc$is_extrapolation, c(FALSE, FALSE, TRUE, TRUE, TRUE))
  expect_equal(sc$lpd[2], 0L)
  expect_gt(sc$lpd[1], 0L)
  expect_true(sc$nt1[2] == 0 && sc$nt2[2] <= 1.0)
  expect_true(sc$nt1[3] == 0 && sc$nt2[3] > 1.0)

  # Novel category detection
  env_cat <- data.frame(
    x1 = seq(0, 1, length.out = 40),
    hab = factor(rep(c("forest", "savanna"), each = 20))
  )
  sp_cat <- xmaxent_space(env_cat, 0:14, types = "linear", categorical = "hab")
  fit_cat <- xmaxent_fit(sp_cat, optimizer = "newton", beta_multiplier = 0.2)
  sc_cat <- xmaxent_aoa(
    sp_cat,
    data.frame(x1 = c(0.2, 0.2), hab = c("forest", "tundra")),
    fit = fit_cat, weights = "equal"
  )
  expect_equal(as.character(sc_cat$regime), c("interpolation_applicable", "novel_category"))
  expect_equal(sc_cat$aoa, c(TRUE, FALSE))
})

test_that("Model-informed weights zero out unused noise predictors and support importance tables", {
  skip_if_not_installed("xmaxentrust")

  set.seed(402)
  n <- 120L
  env <- data.frame(
    sig = c(seq(-2, 0, length.out = 80), seq(1.5, 3.0, length.out = 40)),
    noise = rnorm(n)
  )
  sp <- xmaxent_space(env, 80:119, types = "linear")
  fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 1.0)
  expect_equal(fit$lambdas[2], 0.0)

  q_noise <- data.frame(sig = c(2.0, 2.0), noise = c(0.0, 500.0))
  aoa_mod <- xmaxent_aoa(sp, q_noise, fit = fit, weights = "model")
  aoa_eq <- xmaxent_aoa(sp, q_noise, fit = fit, weights = "equal")
  expect_equal(unname(aoa_mod$weights["noise"]), 0.0)
  expect_equal(aoa_mod$aoa, c(TRUE, TRUE))
  expect_equal(aoa_eq$aoa, c(TRUE, FALSE))

  imp <- xmaxent_importance(sp, env, 80:119, fit = fit, n_perm = 5L)
  aoa_imp <- xmaxent_aoa(sp, q_noise, fit = fit, weights = imp)
  expect_equal(aoa_imp$aoa, c(TRUE, TRUE))
})

test_that("predict.xmaxent_aoa, mask_aoa, xmaxent_aoa_skill, spatial_cv, and raster streaming work", {
  skip_if_not_installed("xmaxentrust")

  set.seed(403)
  env <- data.frame(
    temp = c(rnorm(60, 0, 0.5), rnorm(30, 2.5, 0.5)),
    prec = rnorm(90)
  )
  occ <- 60:89
  sp <- xmaxent_space(env, occ, types = c("linear", "quadratic"))
  fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.25)

  aoa_cal <- xmaxent_aoa(sp, fit = fit, weights = "equal")
  test_df <- rbind(env[1:5, ], data.frame(temp = c(25, NA), prec = c(25, 1)))
  aoa_pred <- predict(aoa_cal, test_df)
  aoa_dir <- xmaxent_aoa(sp, test_df, fit = fit, weights = "equal")
  expect_equal(aoa_pred$di, aoa_dir$di, tolerance = 1e-15)
  expect_true(is.na(aoa_pred$aoa[7]))
  expect_false(aoa_pred$aoa[6])

  pr_masked <- xmaxent_predict(sp, test_df, fit = fit, type = "cloglog", aoa = aoa_cal, mask_aoa = TRUE)
  expect_true(all(is.finite(pr_masked[1:5])))
  expect_true(is.na(pr_masked[6]) && is.na(pr_masked[7]))

  eta <- xmaxent_predict(sp, env, fit = fit, type = "link")
  sk <- xmaxent_aoa_skill(aoa_cal, eta, occ, n_bins = 4L)
  expect_true(is.finite(sk$overall$gain_over_null))
  expect_true(nrow(sk$bins) >= 2L)

  # Spatial CV & transfer distance include frac_in_aoa and mean_di
  xy <- cbind(x = seq_len(30), y = rep(0, 30))
  env_cv <- data.frame(temp = sin(seq_len(30) / 5) + seq(0, 1, length.out = 30))
  blocks <- rep(1:3, each = 10)
  occ_cv <- c(7L, 8L, 9L, 17L, 18L, 19L, 27L, 28L, 29L)
  td <- xmaxent_transfer_distance(
    env_cv, occ_cv, blocks, xy, buffers = c(0, 3),
    feature_sets = list(lin = "linear"), optimizer = "newton"
  )
  expect_true(all(c("mean_frac_in_aoa", "mean_di") %in% names(td$summary)))
  expect_true(all(is.finite(td$summary$mean_frac_in_aoa)))

  if (requireNamespace("terra", quietly = TRUE)) {
    r1 <- terra::rast(nrows = 8, ncols = 8, xmin = 0, xmax = 8, ymin = 0, ymax = 8,
                      vals = seq(-1, 3, length.out = 64))
    r2 <- terra::rast(nrows = 8, ncols = 8, xmin = 0, xmax = 8, ymin = 0, ymax = 8,
                      vals = cos(seq(0, 4, length.out = 64)))
    r <- c(r1, r2)
    names(r) <- c("temp", "prec")
    r_aoa <- xmaxent_aoa_rast(aoa_cal, r, chunk_rows = 4L)
    expect_equal(terra::nlyr(r_aoa), 6L)
    r_mask <- xmaxent_predict_rast(sp, r, fit = fit, aoa = aoa_cal, mask_aoa = TRUE, chunk_rows = 4L)
    expect_equal(terra::nlyr(r_mask), 1L)
  }
})
