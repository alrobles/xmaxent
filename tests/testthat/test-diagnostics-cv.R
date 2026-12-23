test_that("xmaxent_predict is point-wise invariant across raw, cloglog, and logistic", {
  set.seed(11)
  env <- data.frame(a = rnorm(60), b = rnorm(60))
  env$a[46:60] <- env$a[46:60] + 1.5
  sp <- xmaxent_space(env, 45:59, types = c("linear", "quadratic"))
  fit <- xmaxent_fit(sp, optimizer = "lkj_vine", beta_multiplier = 0.5)

  for (tp in c("link", "raw", "cloglog", "logistic")) {
    full <- xmaxent_predict(sp, env, fit = fit, type = tp)
    one <- xmaxent_predict(sp, env[1L, , drop = FALSE], fit = fit, type = tp)
    expect_equal(one, full[1L], tolerance = 1e-13, label = tp)
  }
  raw_all <- xmaxent_predict(sp, env, fit = fit, type = "raw")
  expect_equal(sum(raw_all), 1.0, tolerance = 1e-11)
})

test_that("xmaxent_compare enforces experiment_key and null model wins on pure noise", {
  set.seed(42)
  env1 <- data.frame(x1 = rnorm(80), x2 = rnorm(80))
  sp1 <- xmaxent_space(env1, 60:79, types = "linear")
  sp2 <- xmaxent_space(env1, 59:78, types = "linear")

  m0 <- xmaxent_null_fit(sp1)
  m1 <- xmaxent_fit(sp1, optimizer = "newton", beta_multiplier = 0.5)
  m_other <- xmaxent_fit(sp2, optimizer = "newton", beta_multiplier = 0.5)

  cmp <- xmaxent_compare(null = m0, lin = m1, criterion = "AICc")
  expect_equal(nrow(cmp), 2L)
  expect_equal(sum(cmp$weight), 1.0, tolerance = 1e-12)
  expect_error(xmaxent_compare(m1, m_other), "experiment_key mismatch")

  p <- xmaxent_path(sp1, betas = c(2, 1), type = "penalized", include_null = TRUE, criterion = "AICc")
  expect_true("null" %in% p$table$status)
  expect_equal(p$table$status[p$selected], "null")
})

test_that("xmaxent_spatial_cv evaluates buffered transfer and nested tuning", {
  set.seed(7)
  env <- data.frame(temp = rep(seq(0, 1, length.out = 20), 3), noise = rnorm(60))
  blocks <- rep(1:3, each = 20)
  occ <- c(15L, 16L, 17L, 18L, 19L, 35L, 36L, 37L, 38L, 39L, 55L, 56L, 57L, 58L, 59L)
  xy <- cbind(x = seq_len(60), y = rep(0, 60))

  cv0 <- xmaxent_spatial_cv(
    env, occ, blocks,
    feature_sets = list(lin = "linear", lq = c("linear", "quadratic")),
    betas = c(0.5, 1.0),
    optimizer = "lkj_vine"
  )
  expect_equal(nrow(cv0$folds), 3L)
  expect_true(all(cv0$folds$converged))
  expect_true(cv0$mean_gain_over_null > 0)

  cv_buf <- xmaxent_spatial_cv(
    env, occ, blocks,
    feature_sets = list(lin = "linear"),
    betas = 0.5,
    optimizer = "newton",
    coords = xy,
    buffer = 3
  )
  expect_true(any(cv_buf$folds$n_excluded_cells > 0L))
})

test_that("xmaxent_response_curve, xmaxent_mess, and xmaxent_importance work", {
  set.seed(99)
  env <- data.frame(sig = c(rnorm(60, 0, 1), rnorm(20, 2.5, 0.5)), noise = rnorm(80))
  sp <- xmaxent_space(env, 60:79, types = "linear")
  fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.25)

  rc <- xmaxent_response_curve(sp, var = "sig", fit = fit, n_grid = 25L)
  expect_equal(nrow(rc), 25L)
  expect_true(rc$response[25L] > rc$response[1L])

  ms <- xmaxent_mess(sp, data.frame(sig = c(mean(env$sig), min(env$sig) - 2), noise = c(0, 0)))
  expect_true(ms$mess[1L] > 0)
  expect_true(ms$mess[2L] < 0)
  expect_equal(ms$mod_variable[2L], "sig")
  expect_equal(ms$clamp[2L], 2.0, tolerance = 1e-12)

  imp <- xmaxent_importance(sp, env, 60:79, fit = fit, n_perm = 5L)
  expect_equal(imp$variable[1L], "sig")
  expect_true(imp$importance_pct[1L] > 80)
})
