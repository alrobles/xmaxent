test_that("unclamped prediction extrapolates continuously for linear, hinge, and nspline", {
  env <- list(bio1 = seq(0, 1, length.out = 40))
  sp_lin <- xmaxent_space(env, 25:39, types = "linear")
  fit_lin <- xmaxent_fit(sp_lin, optimizer = "newton")
  p_cl <- xmaxent_predict(sp_lin, list(bio1 = c(-0.5, 0.0, 1.0, 1.5)), fit = fit_lin, type = "link", clamp = TRUE)
  p_un <- xmaxent_predict(sp_lin, list(bio1 = c(-0.5, 0.0, 1.0, 1.5)), fit = fit_lin, type = "link", clamp = FALSE)
  expect_equal(p_cl[1L], p_cl[2L], tolerance = 1e-12)
  expect_equal(p_cl[4L], p_cl[3L], tolerance = 1e-12)
  expect_true(abs(p_un[1L] - p_un[2L]) > 1e-3)
  expect_true(abs(p_un[4L] - p_un[3L]) > 1e-3)

  sp_ns <- xmaxent_space(env, 25:39, types = "nspline", n_splines = 4L)
  fit_ns <- xmaxent_fit(sp_ns, optimizer = "newton", penalty = "group")
  eps <- 1e-5
  vals <- xmaxent_predict(
    sp_ns,
    list(bio1 = c(1.0 - eps, 1.0, 1.0 + eps)),
    fit = fit_ns,
    type = "link",
    clamp = FALSE
  )
  slope_in <- (vals[2L] - vals[1L]) / eps
  slope_out <- (vals[3L] - vals[2L]) / eps
  expect_equal(slope_in, slope_out, tolerance = 1e-3)
})

test_that("xMESS suppresses zero-weight noise and quantifies clamping distortion", {
  set.seed(11)
  env <- list(
    signal = seq(0, 1, length.out = 50),
    noise = seq(0, 1, length.out = 50)
  )
  sp <- xmaxent_space(env, 35:49, types = "linear")
  fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.2)
  # Manually zero out noise weight to test xMESS weighting deterministically
  lam <- c(fit$lambdas[1L], 0.0)
  newd <- list(signal = c(0.5, 2.0), noise = c(5.0, 0.5))

  m_eq <- xmaxent_mess(sp, newd, weights = "equal")
  m_w <- xmaxent_mess(sp, newd, fit = lam, weights = "model")
  expect_true(m_eq$mess[1L] < 0)
  expect_true(m_w$mess[1L] >= 0)
  expect_equal(m_w$mess_equal, m_eq$mess, tolerance = 1e-12)
  expect_equal(m_w$n_out, c(1L, 1L))
  expect_true(abs(m_w$link_clamp_delta[2L]) > 1e-3)
  expect_true(abs(m_w$response_clamp_delta[2L]) > 1e-4)
})

test_that("xMOP detects off-diagonal correlation breaks and supports predict/raster", {
  set.seed(7)
  n <- 50
  b1 <- seq(0, 1, length.out = n)
  b2 <- b1 + rnorm(n, 0, 0.03)
  env <- list(bio1 = b1, bio2 = b2)
  sp <- xmaxent_space(env, 35:49, types = "linear")
  fit <- xmaxent_fit(sp, optimizer = "newton")

  mop_maha <- xmaxent_mop(sp, fit = fit, metric = "mahalanobis", shrinkage = 0.05, prop = 0.15)
  mop_eucl <- xmaxent_mop(sp, fit = fit, metric = "euclidean", prop = 0.15)

  test_pts <- list(bio1 = c(0.5, 0.1, 1.8), bio2 = c(0.5, 0.9, 1.8))
  sc_maha <- stats::predict(mop_maha, test_pts)
  sc_eucl <- stats::predict(mop_eucl, test_pts)

  expect_true(sc_maha$mop_aoa[1L])
  expect_false(sc_maha$mop_aoa[2L])
  expect_equal(sc_maha$n_vars_out, c(0L, 0L, 2L))
  expect_equal(sc_maha$vars_high[3L], "bio1,bio2")
  expect_equal(sc_maha$mop_simple, c(0L, 0L, 1L))
  expect_true(sc_maha$mop_di[2L] > sc_eucl$mop_di[2L])

  skip_if_not_installed("terra")
  r1 <- terra::rast(nrows = 6, ncols = 6, xmin = 0, xmax = 6, ymin = 0, ymax = 6,
                    vals = seq(0, 1.2, length.out = 36))
  r2 <- terra::rast(nrows = 6, ncols = 6, xmin = 0, xmax = 6, ymin = 0, ymax = 6,
                    vals = rev(seq(0, 1.2, length.out = 36)))
  stk <- c(r1, r2)
  names(stk) <- c("bio1", "bio2")
  r_di <- xmaxent_mop_rast(sp, stk, fit = fit, output = "mop_di", chunk_rows = 3L, mop = mop_maha)
  expect_s4_class(r_di, "SpatRaster")
  expect_equal(terra::ncell(r_di), 36L)
})

test_that("xmaxent_extrapolation synthesizes AOA, xMOP, xMESS, and clamp_delta", {
  set.seed(19)
  n <- 50
  b1 <- seq(0, 1, length.out = n)
  b2 <- b1 + rnorm(n, 0, 0.04)
  env <- list(bio1 = b1, bio2 = b2)
  sp <- xmaxent_space(env, 30:49, types = "linear")
  fit <- xmaxent_fit(sp, optimizer = "newton")

  newd <- list(
    bio1 = c(0.5, 0.1, 2.0),
    bio2 = c(0.5, 0.9, 2.0)
  )
  ex <- xmaxent_extrapolation(sp, newd, fit = fit, prop = 0.15)
  expect_s3_class(ex, "xmaxent_extrapolation")
  expect_equal(nrow(ex), 3L)
  expect_equal(as.character(ex$risk_class[1L]), "safe")
  expect_equal(as.character(ex$risk_class[3L]), "extrapolated_unsafe")
  expect_true(all(c("pred_clamped", "pred_unclamped", "clamp_delta", "mop_di", "mess", "nt1", "nt2") %in% names(ex)))
})
