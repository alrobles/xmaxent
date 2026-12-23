test_that("xmaxent_space_rast and xmaxent_predict_rast stream identically across chunk sizes", {
  skip_if_not_installed("terra")
  r1 <- terra::rast(nrows = 12, ncols = 12, xmin = 0, xmax = 12, ymin = 0, ymax = 12,
                    vals = seq(0, 1, length.out = 144))
  r2 <- terra::rast(nrows = 12, ncols = 12, xmin = 0, xmax = 12, ymin = 0, ymax = 12,
                    vals = sin(seq(0, 3, length.out = 144)))
  terra::crs(r1) <- "EPSG:4326"
  terra::crs(r2) <- "EPSG:4326"
  rs <- c(r1, r2)
  names(rs) <- c("bio1", "bio2")

  pts <- cbind(x = c(8.5, 9.5, 10.5, 11.5), y = c(1.5, 2.5, 1.5, 0.5))
  sp <- xmaxent_space_rast(rs, pts, types = "linear")
  expect_equal(attr(sp, "raster_crs"), terra::crs(rs))
  fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.5)

  p_small <- xmaxent_predict_rast(sp, rs, fit = fit, chunk_rows = 3L)
  p_big <- xmaxent_predict_rast(sp, rs[[c("bio2", "bio1")]], fit = fit, chunk_rows = 50L)
  expect_equal(terra::values(p_small), terra::values(p_big), tolerance = 1e-12)
  expect_equal(terra::crs(p_small), terra::crs(rs))

  m_r <- xmaxent_predict_rast(sp, rs, output = "mess", chunk_rows = 4L)
  expect_true(all(terra::values(m_r) >= 0, na.rm = TRUE))

  # Reject out-of-extent coordinates
  expect_error(xmaxent_space_rast(rs, cbind(x = c(50, 60), y = c(50, 60))), "outside the raster extent")

  # Reject categorical factor layers by default
  rf <- r1
  terra::values(rf) <- rep(1:2, length.out = 144)
  levels(rf) <- data.frame(ID = 1:2, cat = c("a", "b"))
  expect_error(xmaxent_space_rast(rf, pts), "Categorical/factor")
})
