# Raster / streaming path: feature-type and knot options parity with the
# dense path (smooth_hinge, ispline, bspline, nspline, monotone).
#
# Regression tests for the drift that left the streaming FeatureConfig
# builders parsing only the five original feature types, so
# `maxent_featured_space_from_rast()` silently ignored
# `feature_types = "ispline"` (and friends).
#
# skip_if_no_terra() is provided by helper-terra.R.

# -- Helpers ------------------------------------------------------------------

# Small deterministic 2-layer raster with `n_cells` finite cells, ordered so
# that bio1 increases along the cell index (values(rast) is column-major).
build_rast <- function(n_rows = 20L, n_cols = 3L) {
    skip_if_no_terra()
    set.seed(42L)
    n_cells <- n_rows * n_cols
    bio1  <- seq(10, 30, length.out = n_cells) + stats::rnorm(n_cells, 0, 0.5)
    bio12 <- seq(500, 2000, length.out = n_cells) + stats::rnorm(n_cells, 0, 20)
    r1 <- terra::rast(nrows = n_rows, ncols = n_cols,
                      xmin = 0, xmax = n_cols, ymin = 0, ymax = n_rows,
                      vals = bio1)
    names(r1) <- "bio1"
    r2 <- terra::rast(nrows = n_rows, ncols = n_cols,
                      xmin = 0, xmax = n_cols, ymin = 0, ymax = n_rows,
                      vals = bio12)
    names(r2) <- "bio12"
    c(r1, r2)
}

# Drain a raster into the dense (num_points x num_layers) matrix, in the same
# order the streaming path emits rows.
raster_dense <- function(rast) {
    vals <- terra::values(rast, mat = TRUE)
    vals[stats::complete.cases(vals), , drop = FALSE]
}

dense_data <- function(rast) {
    dense <- raster_dense(rast)
    stats::setNames(as.list(as.data.frame(dense)), names(rast))
}

feat_args <- function(...) {
    utils::modifyList(
        list(types = "linear", n_thresholds = 0L, n_hinges = 4L,
             n_isplines = 4L, n_spline_knots = 4L),
        list(...))
}

# Dense path: features + FeaturedSpace + fit on the extracted background.
fit_dense <- function(rast, idx, optimizer = "newton", penalty = "lasso",
                      ...) {
    args <- feat_args(...)
    feats <- do.call(maxent_generate_features, c(list(data = dense_data(rast)),
                                                args))
    fs <- maxent_featured_space(nrow(raster_dense(rast)), idx, feats)
    fit <- maxent_fit(fs, optimizer = optimizer, penalty = penalty,
                      max_iter = 100L, disable_convergence_test = TRUE)
    list(fs = fs, feats = feats, fit = fit)
}

# Streaming path: same configuration, but built from the SpatRaster.
fit_stream <- function(rast, idx, optimizer = "newton", penalty = "lasso",
                       ...) {
    args <- feat_args(...)
    fs <- do.call(maxent_featured_space_from_rast,
                  c(list(rast = rast, sample_indices = idx),
                    list(feature_types = args$types,
                         n_thresholds = args$n_thresholds,
                         n_hinges = args$n_hinges,
                         n_isplines = args$n_isplines,
                         n_spline_knots = args$n_spline_knots,
                         monotone = args$monotone)))
    fit <- maxent_fit(fs, optimizer = optimizer, penalty = penalty,
                      max_iter = 100L, disable_convergence_test = TRUE)
    list(fs = fs, fit = fit)
}

# Raster where bio1 drives occurrence probability upwards: presences are the
# cells with the largest bio1 values.  30 x 10 = 300 finite cells.
build_monotone_rast <- function(n_rows = 30L, n_cols = 10L) {
    skip_if_no_terra()
    set.seed(7L)
    n_cells <- n_rows * n_cols
    bio1  <- seq(0, 10, length.out = n_cells) + stats::rnorm(n_cells, 0, 0.2)
    bio12 <- stats::runif(n_cells, 0, 5)
    r1 <- terra::rast(nrows = n_rows, ncols = n_cols, xmin = 0, xmax = n_cols,
                      ymin = 0, ymax = n_rows, vals = bio1)
    names(r1) <- "bio1"
    r2 <- terra::rast(nrows = n_rows, ncols = n_cols, xmin = 0, xmax = n_cols,
                      ymin = 0, ymax = n_rows, vals = bio12)
    names(r2) <- "bio12"
    c(r1, r2)
}

meta_of <- function(fs) xmaxent:::maxent_feature_meta_cpp(fs)

# Forward smooth hinges are typed "smooth_hinge", reverse ones
# "reverse_smooth_hinge"; both belong to the "smooth_hinge" feature class.
base_type <- function(meta) sub("^reverse_", "", meta$type)

# -- 1. feature counts / names / types match the dense path -------------------

test_that("streaming path generates the same features as the dense path", {
    skip_if_no_terra()
    rast <- build_rast()
    idx  <- c(3L, 11L, 29L, 41L, 55L)

    for (tt in list("smooth_hinge", "ispline", "bspline", "nspline")) {
        fs_stream <- do.call(
            maxent_featured_space_from_rast,
            c(list(rast = rast, sample_indices = idx),
              list(feature_types = tt, n_thresholds = 0L, n_hinges = 4L,
                   n_isplines = 4L, n_spline_knots = 4L)))
        fs_dense <- maxent_featured_space(
            nrow(raster_dense(rast)), idx,
            do.call(maxent_generate_features,
                    c(list(data = dense_data(rast)),
                      feat_args(types = tt))))

        expect_equal(maxent_featured_space_info(fs_stream)$num_features,
                     maxent_featured_space_info(fs_dense)$num_features,
                     info = tt)
        expect_equal(meta_of(fs_stream), meta_of(fs_dense), info = tt)
        expect_true(all(base_type(meta_of(fs_stream)) %in% tt), info = tt)
    }

    # knot options are honoured, not just the type flags
    fs3 <- maxent_featured_space_from_rast(
        rast, idx, feature_types = "ispline", n_isplines = 6L)
    expect_equal(sum(meta_of(fs3)$type == "ispline"), 2L * (6L + 4L))
    fs4 <- maxent_featured_space_from_rast(
        rast, idx, feature_types = "bspline", n_spline_knots = 3L)
    expect_equal(sum(meta_of(fs4)$type == "bspline"), 2L * (3L + 3L))
    fs5 <- maxent_featured_space_from_rast(
        rast, idx, feature_types = "smooth_hinge", n_hinges = 3L,
        smooth_width = 2)
    expect_equal(sum(base_type(meta_of(fs5)) == "smooth_hinge"), 2L * 2L * 3L)
})

# -- 2. streaming vs dense fit parity for the new feature classes -------------

test_that("streaming and dense fits agree for the new feature classes", {
    skip_if_no_terra()
    # 300 cells with 40 presences at the high end of bio1: a non-trivial fit
    # (all-zero lambdas would make the parity check vacuous).
    rast <- build_monotone_rast()
    dense <- raster_dense(rast)
    idx <- as.integer(order(dense[, 1])[(nrow(dense) - 39L):nrow(dense)] - 1L)

    cases <- list(
        list(types = "smooth_hinge", penalty = "lasso"),
        list(types = "ispline",      penalty = "lasso"),
        list(types = "bspline",      penalty = "group"),
        list(types = "nspline",      penalty = "group"))

    for (cs in cases) {
        dense_fit  <- fit_dense(rast,  idx, penalty = cs$penalty,
                                types = cs$types)
        stream_fit <- fit_stream(rast, idx, penalty = cs$penalty,
                                 types = cs$types)

        d_obj <- dense_fit$fit$loss
        s_obj <- stream_fit$fit$loss
        nz <- which(dense_fit$fit$lambdas != 0)
        cat(sprintf(paste0("  %-12s penalty=%-5s loss dense=%.10f ",
                           "stream=%.10f |d|=%.3e support=%d/%d\n"),
                    cs$types, cs$penalty, d_obj, s_obj, abs(d_obj - s_obj),
                    length(nz), length(dense_fit$fit$lambdas)))

        expect_gt(length(nz), 0L)                # fit is not vacuous
        expect_lt(abs(d_obj - s_obj), 1e-6)
        expect_equal(stream_fit$fit$lambdas, dense_fit$fit$lambdas,
                     tolerance = 1e-8, info = cs$types)
        # identical lambda support (nonzero set)
        expect_equal(which(stream_fit$fit$lambdas != 0), nz, info = cs$types)
    }
})

# -- 3. monotone on a raster --------------------------------------------------

test_that("monotone layers give nonnegative I-spline lambdas on rasters", {
    skip_if_no_terra()
    rast <- build_monotone_rast()
    dense <- raster_dense(rast)
    # 40 presences at the high end of bio1
    idx <- as.integer(order(dense[, 1])[(nrow(dense) - 39L):nrow(dense)] - 1L)

    fs <- maxent_featured_space_from_rast(
        rast, idx, feature_types = "ispline", n_isplines = 4L,
        monotone = c(bio1 = "increasing"))
    meta <- meta_of(fs)
    expect_true(all(meta$sign_constraint[meta$var_index == 0] == 1L))
    expect_true(all(meta$sign_constraint[meta$var_index == 1] == 0L))

    fit <- maxent_fit(fs, optimizer = "newton", max_iter = 100L,
                      disable_convergence_test = TRUE)
    b1 <- meta$var_index == 0
    expect_true(all(fit$lambdas[b1] >= -1e-10))
    expect_true(any(fit$lambdas[b1] > 0))          # constraint is not vacuous

    # Response along bio1: evaluate the same feature set on a 1-D grid of
    # bio1 values (bio12 held at its median).  Appending the grid to the
    # background rows keeps min/max -- and therefore the knots -- identical
    # to the fit's feature set, so the lambdas line up.
    grid <- seq(min(dense[, 1]), max(dense[, 1]), length.out = 50L)
    dat <- dense_data(rast)
    aug <- list(
        bio1  = c(dat$bio1,  grid),
        bio12 = c(dat$bio12, rep(stats::median(dat$bio12), length(grid))))
    feats_aug <- maxent_generate_features(
        aug, types = "ispline", n_thresholds = 0L, n_hinges = 4L,
        n_isplines = 4L, n_spline_knots = 4L,
        monotone = c(bio1 = "increasing"))
    expect_equal(names(feats_aug), meta$name)

    rows <- length(dat$bio1) + seq_along(grid)
    fmat <- vapply(feats_aug, function(f) {
        vapply(rows, function(i) maxent_feature_eval(f, i), numeric(1))
    }, numeric(length(rows)))
    lp <- drop(fmat %*% fit$lambdas)
    expect_true(all(diff(lp) >= -1e-9))

    # sequential refuses sign constraints with the existing message
    expect_error(maxent_fit(fs, optimizer = "sequential"), "sign")

    # decreasing works the other way round
    fs_dec <- maxent_featured_space_from_rast(
        rast, idx, feature_types = "ispline", n_isplines = 4L,
        monotone = c(bio1 = "decreasing"))
    fit_dec <- maxent_fit(fs_dec, optimizer = "newton", max_iter = 100L,
                          disable_convergence_test = TRUE)
    expect_true(all(fit_dec$lambdas[meta$var_index == 0] <= 1e-10))
})

test_that("monotone names are validated against the layer names", {
    skip_if_no_terra()
    rast <- build_rast()
    expect_error(
        maxent_featured_space_from_rast(
            rast, c(3L, 11L), feature_types = "ispline",
            monotone = c(nope = "increasing")),
        "monotone names not in data")
    expect_error(
        maxent_featured_space_from_rast(
            rast, c(3L, 11L), feature_types = "ispline",
            monotone = c(bio1 = "up")),
        "increasing")
    expect_error(
        maxent_featured_space_from_rast(
            rast, c(3L, 11L), feature_types = "ispline",
            monotone = "increasing"),
        "named character vector")
})

# -- 4. unknown feature types -------------------------------------------------

test_that("unknown feature types raise an error naming the valid types", {
    skip_if_no_terra()
    env  <- list(bio1 = seq(0, 10, length.out = 100L))
    rast <- build_rast()

    err <- tryCatch(maxent_generate_features(env, types = "cubic"),
                    error = function(e) conditionMessage(e))
    expect_match(err, "cubic", fixed = TRUE)
    for (tt in c("ispline", "bspline", "nspline", "smooth_hinge"))
        expect_match(err, tt, fixed = TRUE)

    err2 <- tryCatch(
        maxent_featured_space_from_rast(rast, c(3L, 11L),
                                        feature_types = "cubic"),
        error = function(e) conditionMessage(e))
    expect_match(err2, "cubic", fixed = TRUE)
    for (tt in c("ispline", "bspline", "nspline", "smooth_hinge"))
        expect_match(err2, tt, fixed = TRUE)
})

# -- 5. group-penalised spline fit end to end through maxent_train_terra ------

test_that("maxent_train_terra forwards penalty = 'group' for spline fits", {
    skip_if_no_terra()
    rast <- build_monotone_rast(n_rows = 30L, n_cols = 10L)
    dense <- raster_dense(rast)
    occ_cells <- order(dense[, 1])[(nrow(dense) - 39L):nrow(dense)]
    pts <- terra::xyFromCell(rast, occ_cells)

    fit <- maxent_train_terra(
        rast = rast,
        occurrences = pts,
        feature_types = "bspline",
        n_spline_knots = 4L,
        optimizer = "newton",
        penalty = "group",
        max_iter = 100L,
        disable_convergence_test = TRUE)

    expect_equal(attr(fit, "penalty_type"), "group")
    expect_true(all(meta_of(fit$model)$type == "bspline"))
    expect_true(inherits(fit$model, "externalptr"))
    expect_equal(length(fit$lambdas),
                 maxent_featured_space_info(fit$model)$num_features)
})
