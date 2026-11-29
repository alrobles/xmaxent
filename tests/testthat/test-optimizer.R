## Tests for the pluggable optimizer interface (sequential / owlqn backends).

## Build a small synthetic FeaturedSpace: n background points, last `n_occ`
## rows are presences; two environmental variables => linear + quadratic +
## product + hinge features.
make_test_fs <- function(n = 200L, n_occ = 20L,
                         types = c("linear", "quadratic", "hinge"),
                         n_hinges = 5L) {
    set.seed(7)
    env <- list(
        bio1  = runif(n),
        bio12 = rnorm(n)
    )
    # Presences biased toward high bio1 / low bio12 so lambdas are non-trivial
    w  <- env$bio1 - abs(env$bio12)
    idx <- as.integer(order(w, decreasing = TRUE)[seq_len(n_occ)] - 1L)

    feats <- maxent_generate_features(env, types = types, n_hinges = n_hinges)
    maxent_featured_space(as.integer(n), idx, feats)
}

test_that("maxent_available_optimizers returns both backends", {
    skip_if_not_installed("xmaxent")
    expect_equal(maxent_available_optimizers(), c("sequential", "owlqn", "newton"))
})

test_that("maxent_fit default is bit-identical to maxent_sequential_fit", {
    skip_if_not_installed("xmaxent")

    fs1 <- make_test_fs()
    fs2 <- make_test_fs()

    r_fit <- maxent_fit(fs1)
    r_seq <- maxent_sequential_fit(fs2)

    expect_identical(r_fit$lambdas, r_seq$lambdas)
    expect_identical(r_fit$loss,    r_seq$loss)
    expect_identical(r_fit$iterations, r_seq$iterations)
    expect_equal(r_fit$optimizer, "sequential")
})

test_that("owlqn reaches the sequential optimum on synthetic data", {
    skip_if_not_installed("xmaxent")

    # Tight sequential reference
    fs_seq <- make_test_fs()
    r_seq <- maxent_sequential_fit(fs_seq,
                                   max_iter    = 5000L,
                                   convergence = 1e-12)

    fs_ow <- make_test_fs()
    r_ow <- maxent_fit(fs_ow, optimizer = "owlqn",
                       max_iter = 2000L, gradient_tolerance = 1e-8)

    expect_equal(r_ow$optimizer, "owlqn")
    expect_lt(abs(r_ow$loss - r_seq$loss), 1e-4)
})

test_that("newton reaches the sequential optimum on synthetic data", {
    skip_if_not_installed("xmaxent")

    fs_seq <- make_test_fs()
    r_seq <- maxent_sequential_fit(fs_seq,
                                   max_iter    = 5000L,
                                   convergence = 1e-12)

    fs_nw <- make_test_fs()
    r_nw <- maxent_fit(fs_nw, optimizer = "newton",
                       max_iter = 50L, gradient_tolerance = 1e-9)

    expect_equal(r_nw$optimizer, "newton")
    expect_lte(r_nw$loss, r_seq$loss + 1e-8)
    expect_lt(abs(r_nw$loss - r_seq$loss), 1e-6)
    expect_gt(r_nw$inner_iterations, 0)
})

test_that("optimize result exposes optimizer bookkeeping fields", {
    skip_if_not_installed("xmaxent")

    fs <- make_test_fs()
    r  <- maxent_fit(fs, optimizer = "owlqn")

    expect_equal(r$optimizer, "owlqn")
    expect_gt(r$n_evals, 0)
    expect_equal(r$loss, r$unpenalized_loss + r$penalty,
                 tolerance = 1e-12)
    expect_gte(r$penalty, 0)
})

test_that("maxent_fit errors on an unknown optimizer", {
    skip_if_not_installed("xmaxent")
    fs <- make_test_fs()
    expect_error(maxent_fit(fs, optimizer = "bogus"))
})

test_that("maxent_run(optimizer = 'newton') runs end to end", {
    skip_if_not_installed("xmaxent")
    skip_if_not_installed("terra")
    skip_if_not(exists("unwrap", envir = asNamespace("terra")),
                "terra::unwrap not available")

    stack_path      <- system.file("extdata", "stack_1_12_crop.rds",
                                   package = "xmaxent")
    example_rasters <- terra::unwrap(readRDS(stack_path))
    grids <- list(
        bio1  = maxent_grid_from_terra(example_rasters[[1]]),
        bio12 = maxent_grid_from_terra(example_rasters[[2]])
    )
    data(example_occ_df)

    out <- tempfile("xmaxent_newton_run_")
    res <- maxent_run(
        species      = "Abeillia_abeillei",
        env_grids    = grids,
        occ_df       = example_occ_df,
        output_dir   = out,
        lon_col      = "long",
        lat_col      = "lat",
        n_background = 2000L,
        optimizer    = "newton",
        pictures     = FALSE,
        response_curves = FALSE)

    expect_true(dir.exists(out))
    expect_equal(res$fit_result$optimizer, "newton")
    expect_true(is.finite(res$fit_result$loss))
})
