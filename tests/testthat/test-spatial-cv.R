test_that("spatial scores use held-out support, exposure, and event multiplicity", {
    x <- rep(seq(0, 1, length.out = 8), 2)
    blocks <- rep(c(2L, 7L), each = 8)
    idx <- c(1L, 5L, 5L, 12L, 14L, 15L)
    bias <- c(1:8, rep(1, 8))
    cv <- maxent_spatial_cv(list(x = x), idx, blocks, list(linear = "linear"),
                            bias_weights = bias, optimizer = "newton", betas = 0.1)
    f <- cv$folds[1, ]
    expect_equal(c(f$n_train_cells, f$n_test_cells, f$n_train, f$n_test), c(8, 8, 3, 3))
    expect_true(all(cv$folds$converged))
    expect_null(cv$tuning[["2"]])

    # Independent fit on the other eight cells; no held-out values enter it.
    train <- list(x = x[9:16])
    fs <- maxent_featured_space(8L, c(4L, 6L, 7L),
                                maxent_generate_features(train, types = "linear"))
    fit <- maxent_fit(fs, optimizer = "newton", beta_multiplier = 0.1)
    expect_gt(abs(fit$lambdas), 0)
    expect_equal(unname(cv$lambdas[["2"]]), fit$lambdas, tolerance = 1e-7)
    mass <- bias[1:8] * exp(x[1:8] * fit$lambdas)
    at <- c(2, 6, 6)
    expected <- log(mass[at] / sum(mass))
    expect_equal(f$test_loglik, sum(expected))
    expect_equal(f$test_loglik_mean, mean(expected))
    expect_equal(f$null_loglik_mean, mean(log(bias[at] / sum(bias[1:8]))))
    expect_equal(f$gain_over_null, mean(expected) - f$null_loglik_mean)
    expect_equal(f$test_auc, mean(outer(mass[at], mass, ">") + 0.5 * outer(mass[at], mass, "==")))
})

test_that("outer covariates and events cannot affect nested tuning or the fitted basis", {
    set.seed(81)
    blocks <- rep(1:4, each = 30)
    env <- list(temp = rnorm(120), rain = runif(120))
    idx <- as.integer(unlist(lapply(split(seq_along(blocks), blocks), function(rows) {
        rows[order(env$temp[rows], decreasing = TRUE)[1:8]] - 1L
    })))
    sets <- list(linear = "linear", lh = c("linear", "hinge"))
    run <- function(x, events) {
        maxent_spatial_cv(x, events, blocks, sets, betas = c(0.5, 2),
                          n_hinges = 2L, optimizer = "newton")
    }
    a <- run(env, idx)
    extreme <- env
    extreme$temp[blocks == 1L] <- -50
    extreme$rain[blocks == 1L] <- 100
    b <- run(extreme, c(idx, 0L, 0L))
    expect_identical(a$tuning[["1"]], b$tuning[["1"]])
    expect_identical(a$lambdas[["1"]], b$lambdas[["1"]])
    expect_identical(a$folds[1, c("feature_set", "beta")], b$folds[1, c("feature_set", "beta")])
    expect_gt(sum(abs(a$lambdas[["1"]])), 0)
    expect_false(isTRUE(all.equal(a$folds$test_loglik_mean[1], b$folds$test_loglik_mean[1])))

    # Check the inner scores against ordinary fixed-specification CV confined
    # to the training territory, including the winner, not just the fold count.
    tuning <- a$tuning[["1"]]
    for (j in seq_len(nrow(tuning))) {
        manual <- maxent_spatial_cv(lapply(env, `[`, blocks != 1), idx[idx >= 30] - 30L,
                                    blocks[blocks != 1], sets[tuning$feature_set[j]], tuning$beta[j],
                                    n_hinges = 2L, optimizer = "newton")
        expect_equal(tuning$inner_loglik_mean[j], mean(manual$folds$test_loglik_mean))
    }
    best <- which.max(tuning$inner_loglik_mean)
    expect_equal(a$folds$feature_set[1], tuning$feature_set[best])
    expect_equal(a$folds$beta[1], tuning$beta[best])
})

test_that("constant training support yields the exposure-only null", {
    cv <- maxent_spatial_cv(list(x = rep(3, 7)), c(0L, 3L, 3L), c(1L, 1L, rep(2L, 5)),
                            bias_weights = c(1, 4, 2, 3, 4, 5, 6))
    expect_equal(cv$folds$test_loglik_mean, log(c(1 / 5, 3 / 20)))
    expect_equal(cv$folds$gain_over_null, c(0, 0))
    expect_equal(lengths(cv$lambdas), c("1" = 0L, "2" = 0L))
})

test_that("impossible partitions, indices and exposures fail before fitting", {
    x <- list(t = 1:6)
    blocks <- rep(1:3, each = 2)
    expect_error(maxent_spatial_cv(x, c(0, 2), blocks), "each block")
    expect_error(maxent_spatial_cv(x, c(0, 2, 6), blocks), "zero-based")
    expect_error(maxent_spatial_cv(x, c(0, 2.5, 4), blocks), "zero-based")
    expect_error(maxent_spatial_cv(x, 0:5, blocks, bias_weights = c(0, rep(1, 5))), "positive exposure")
    expect_error(maxent_spatial_cv(x, c(0, 3), rep(1:2, each = 3), betas = c(1, 2)), "three")
})

test_that("a failed fit is never silently scored or selected", {
    x <- list(temp = rep(seq(0, 1, length.out = 10), 3))
    run <- function(betas) {
        maxent_spatial_cv(x, c(8, 9, 18, 19, 28, 29), rep(1:3, each = 10),
                          list(linear = "linear"), betas, optimizer = "newton", max_iter = 1L)
    }
    fixed <- run(0.001)
    expect_false(any(fixed$folds$converged))
    expect_true(all(is.na(fixed$folds$test_loglik_mean)))
    tuned <- run(c(0.001, 1e4))
    expect_equal(tuned$tuning[[1]]$n_converged, c(0, 2))
    expect_true(all(tuned$folds$beta == 1e4))
    expect_error(run(c(0.001, 0.002)), "no eligible inner candidate for outer block 1")
})
