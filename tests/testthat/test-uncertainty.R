test_that("xmaxent_uncertainty computes bounded intervals and widens outside niche core", {
  set.seed(42)
  env <- list(
    bio1 = seq(-2, 2, length.out = 50),
    noise = rnorm(50)
  )
  sp <- xmaxent_space(env, 20:38, types = c("linear", "quadratic"))
  fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.25)

  u <- xmaxent_uncertainty(
    sp,
    list(bio1 = c(0.1, 3.5), noise = c(0.0, 0.0)),
    fit = fit,
    type = "cloglog",
    clamp = FALSE
  )
  expect_s3_class(u, "xmaxent_uncertainty")
  expect_true(all(u$lower >= 0 & u$lower <= u$fit & u$fit <= u$upper & u$upper <= 1))
  expect_true(u$ci_width[2L] > u$ci_width[1L] || u$leverage[2L] > u$leverage[1L])
  expect_true(u$leverage[2L] > u$leverage[1L])

  u_noise <- xmaxent_uncertainty(
    sp,
    list(bio1 = c(0.1, 3.5), noise = c(10.0, 10.0)),
    fit = fit,
    type = "cloglog",
    clamp = FALSE
  )
  if (!any(sp$info()$var_indices[u$active_indices] == 1L)) {
    expect_equal(u_noise$leverage, u$leverage, tolerance = 1e-12)
  }

  p_ci <- xmaxent_predict(
    sp,
    list(bio1 = c(0.1, 3.5), noise = c(0.0, 0.0)),
    fit = fit,
    type = "logistic",
    clamp = FALSE,
    interval = "confidence"
  )
  expect_s3_class(p_ci, "data.frame")
  expect_true(all(c("fit", "se", "se_lp", "lower", "upper", "ci_width", "leverage") %in% names(p_ci)))
  expect_true(all(p_ci$lower >= 0 & p_ci$lower <= p_ci$fit & p_ci$fit <= p_ci$upper & p_ci$upper <= 1))
})

test_that("xmaxent_extrapolation and xmaxent_predict_rast expose epistemic uncertainty", {
  set.seed(9)
  b1 <- seq(-1.5, 1.5, length.out = 40)
  env <- list(bio1 = b1, bio2 = b1 + rnorm(40, 0, 0.05))
  sp <- xmaxent_space(env, 18:34, types = c("linear", "quadratic"))
  fit <- xmaxent_fit(sp, optimizer = "newton")

  ex <- xmaxent_extrapolation(sp, list(bio1 = c(0.2, 3.0), bio2 = c(0.2, 3.0)), fit = fit)
  expect_true(all(c("se_pred", "ci_lower", "ci_upper", "ci_width", "leverage") %in% names(ex)))
  expect_true(ex$leverage[2L] > ex$leverage[1L])

  skip_if_not_installed("terra")
  r1 <- terra::rast(nrows = 6, ncols = 6, xmin = 0, xmax = 6, ymin = 0, ymax = 6,
                    vals = seq(-1.5, 2.5, length.out = 36))
  r2 <- terra::rast(nrows = 6, ncols = 6, xmin = 0, xmax = 6, ymin = 0, ymax = 6,
                    vals = seq(-1.5, 2.5, length.out = 36))
  stk <- c(r1, r2)
  names(stk) <- c("bio1", "bio2")
  r_w <- xmaxent_predict_rast(sp, stk, fit = fit, output = "ci_width", clamp = FALSE, chunk_rows = 3L)
  expect_s4_class(r_w, "SpatRaster")
  expect_equal(terra::ncell(r_w), 36L)
})
