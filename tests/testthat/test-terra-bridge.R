library(testthat)
test_that("maxent_grid_from_terra creates grid from SpatRaster", {
    skip_if_not_installed("xmaxent")
    skip_if_no_proj()

    library(terra)

    # Create a simple SpatRaster
    r <- rast(xmin = -120, xmax = -116,
              ymin = 35, ymax = 40, res = 1,
              crs = "EPSG:4326")
    values(r) <- 1:(nrow(r) * ncol(r))
    names(r) <- "test_layer"

    g <- maxent_grid_from_terra(r)
    info <- maxent_grid_info(g)

    expect_equal(info$nrows, 5)
    expect_equal(info$ncols, 4)
    expect_equal(info$xll, -120)
    expect_equal(info$yll, 35)
    expect_equal(info$cellsize, 1.0)
    expect_equal(info$name, "test_layer")
    expect_equal(info$count_data, 20)
})

test_that("maxent_grid_to_terra creates SpatRaster from grid", {
    skip_if_not_installed("xmaxent")
    skip_if_no_proj()

    library(terra)

    mat <- matrix(c(1, 2, 3, 4, NA, 6), nrow = 2, byrow = TRUE)
    g <- maxent_grid_from_matrix(mat, xll = -120, yll = 35,
                                 cellsize = 0.5, name = "bio1")

    r <- maxent_grid_to_terra(g)

    expect_true(inherits(r, "SpatRaster"))
    expect_equal(nrow(r), 2)
    expect_equal(ncol(r), 3)
    expect_equal(names(r), "bio1")

    e <- ext(r)
    expect_equal(unname(e[1]), -120)   # xmin
    expect_equal(unname(e[2]), -118.5) # xmax
    expect_equal(unname(e[3]), 35)     # ymin
    expect_equal(unname(e[4]), 36)     # ymax
    expect_equal(as.numeric(e[1]), -120)   # xmin
    expect_equal(as.numeric(e[2]), -118.5) # xmax
    expect_equal(as.numeric(e[3]), 35)     # ymin
    expect_equal(as.numeric(e[4]), 36)     # ymax

    vals <- as.matrix(r, wide = TRUE)
    expect_equal(vals[1, 1], 1)
    expect_equal(vals[1, 3], 3)
    expect_equal(vals[2, 3], 6)
    expect_true(is.na(vals[2, 2]))
})

test_that("terra round-trip preserves values", {
    skip_if_not_installed("xmaxent")
    skip_if_no_proj()

    library(terra)

    # Create a raster with known values including NA
    r_orig <- rast(nrows = 3, ncols = 4,
                   xmin = 0, xmax = 4,
                   ymin = 0, ymax = 3,
                   crs = "EPSG:4326")
    vals <- c(1.5, 2.5, NA, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5)
    values(r_orig) <- vals
    names(r_orig) <- "roundtrip"

    # terra → xmaxent → terra
    g <- maxent_grid_from_terra(r_orig)
    r_back <- maxent_grid_to_terra(g)

    mat_orig <- as.matrix(r_orig, wide = TRUE)
    mat_back <- as.matrix(r_back, wide = TRUE)

    # Compare non-NA cells
    for (i in 1:3) {
        for (j in 1:4) {
            if (is.na(mat_orig[i, j])) {
                expect_true(is.na(mat_back[i, j]))
            } else {
                expect_equal(mat_back[i, j], mat_orig[i, j], tolerance = 1e-5)
            }
        }
    }
})

test_that("maxent_grid_from_terra rejects multi-layer raster", {
    skip_if_not_installed("xmaxent")
    skip_if_no_terra()

    library(terra)

    r <- rast(nrows = 2, ncols = 2, nlyr = 2,
              xmin = 0, xmax = 2, ymin = 0, ymax = 2)
    values(r) <- 1:8

    expect_error(maxent_grid_from_terra(r), "exactly one layer")
})

test_that("maxent_grid_from_terra rejects non-SpatRaster", {
    skip_if_not_installed("xmaxent")

    expect_error(maxent_grid_from_terra(matrix(1:4, 2, 2)),
                 "SpatRaster")
})

test_that("grid round-trip preserves the source raster CRS", {
    skip_if_not_installed("xmaxent")
    skip_if_no_proj()
    library(terra)

    r <- rast(xmin = 500000, xmax = 504000, ymin = 4400000, ymax = 4405000,
              res = 1000, crs = "EPSG:32632")
    values(r) <- seq_len(nrow(r) * ncol(r))

    g <- maxent_grid_from_terra(r)
    r2 <- maxent_grid_to_terra(g)
    expect_equal(terra::crs(r2), terra::crs(r))

    # grids without a recorded CRS still default to lon/lat
    m <- matrix(runif(12), nrow = 3)
    g2 <- maxent_grid_from_matrix(m, xll = 0, yll = 0, cellsize = 1)
    expect_equal(terra::crs(maxent_grid_to_terra(g2)),
                 terra::crs("EPSG:4326"))
})

test_that("factor raster layers are rejected unless opted in", {
    skip_if_not_installed("xmaxent")
    skip_if_no_terra()
    library(terra)

    r1 <- rast(nrows = 4, ncols = 4, vals = runif(16))
    names(r1) <- "bio1"
    r2 <- rast(nrows = 4, ncols = 4, vals = rep(1:4, each = 4))
    names(r2) <- "landcover"
    levels(r2) <- data.frame(ID = 1:4, label = c("a", "b", "c", "d"))
    r <- c(r1, r2)
    expect_true(terra::is.factor(r)[2])

    expect_error(
        maxent_featured_space_from_rast(r, sample_indices = 0L,
                                        feature_types = "linear"),
        "categorical raster layer")
    expect_warning(
        maxent_featured_space_from_rast(r, sample_indices = 0L,
                                        feature_types = "linear",
                                        allow_categorical = TRUE),
        "categorical raster layer")
})

test_that("occurrence coordinates outside the raster extent are flagged", {
    skip_if_not_installed("xmaxent")
    skip_if_no_terra()
    library(terra)

    r <- rast(xmin = -10, xmax = 10, ymin = -10, ymax = 10, res = 1,
              crs = "EPSG:4326")
    values(r) <- runif(400)

    # all outside: likely a CRS mismatch -> hard error
    expect_error(
        maxent_train_terra(r, data.frame(longitude = 500, latitude = 500),
                           feature_types = "linear", max_iter = 5L),
        "raster extent|No valid occurrence")

    # partially outside: warning, keeps the inside ones
    expect_warning(
        maxent_train_terra(
            r,
            data.frame(longitude = c(0, 0, 500), latitude = c(0, 1, 500)),
            feature_types = "linear", max_iter = 5L),
        "outside the raster extent|dropped")
})
