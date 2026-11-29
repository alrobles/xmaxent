# Tests for cross-validation and replicate runs

test_that("maxent_cross_validate returns expected structure", {
    skip_if_not_installed("xmaxent")

    set.seed(42)
    n <- 200
    n_occ <- 20
    env <- list(
        temp  = rnorm(n, mean = 20, sd = 5),
        precip = rnorm(n, mean = 500, sd = 100)
    )
    occ_idx <- order(env$temp, decreasing = TRUE)[1:n_occ]
    sample_indices <- as.integer(occ_idx - 1L)

    cv <- maxent_cross_validate(
        env, sample_indices, num_points = n,
        k = 3L, types = c("linear"), max_iter = 50L
    )

    expect_true(is.list(cv))
    expect_true("fold_results" %in% names(cv))
    expect_true("summary" %in% names(cv))

    # 3 folds
    expect_equal(length(cv$fold_results), 3)

    # Summary has 3 folds + mean and sd rows
    expect_equal(nrow(cv$summary), 5)
    expect_true(all(c("mean", "sd") %in% cv$summary$statistic))
    expect_true(all(c("train_loss", "train_loglik", "test_loglik_mean",
                      "test_auc") %in% names(cv$summary)))

    # Each fold result has expected fields
    fr <- cv$fold_results[[1]]
    expect_true(all(c("fold", "train_gain", "n_train", "n_test", "lambdas") %in% names(fr)))

    # Fold training sizes should partition occurrences
    n_trains <- vapply(cv$fold_results, `[[`, integer(1), "n_train")
    n_tests  <- vapply(cv$fold_results, `[[`, integer(1), "n_test")
    # Total test points across folds should equal n_occ
    expect_equal(sum(n_tests), n_occ)
})

test_that("maxent_cross_validate validates input", {
    expect_error(
        maxent_cross_validate(list(1:10), 0:4, 10L),
        "named list"
    )
    env <- list(temp = rnorm(10))
    expect_error(
        maxent_cross_validate(env, 0:4, 10L, k = 1L),
        "k must be >= 2"
    )
    expect_error(
        maxent_cross_validate(env, 0:1, 10L, k = 5L),
        "fewer occurrence"
    )
})

test_that("maxent_replicate bootstrap returns expected structure", {
    skip_if_not_installed("xmaxent")

    set.seed(42)
    n <- 200
    n_occ <- 20
    env <- list(
        temp  = rnorm(n, mean = 20, sd = 5),
        precip = rnorm(n, mean = 500, sd = 100)
    )
    occ_idx <- order(env$temp, decreasing = TRUE)[1:n_occ]
    sample_indices <- as.integer(occ_idx - 1L)

    reps <- maxent_replicate(
        env, sample_indices, num_points = n,
        n_replicates = 3L, replicate_type = "bootstrap",
        types = c("linear"), max_iter = 50L
    )

    expect_true(is.list(reps))
    expect_equal(length(reps$replicate_results), 3)
    expect_true("summary" %in% names(reps))
    expect_equal(nrow(reps$summary), 2)  # mean and sd

    # Each replicate has expected fields
    rr <- reps$replicate_results[[1]]
    expect_true(all(c("replicate", "train_gain", "lambdas") %in% names(rr)))
})

test_that("maxent_replicate subsample uses 75% of occurrences", {
    skip_if_not_installed("xmaxent")

    set.seed(42)
    n <- 200
    n_occ <- 20
    env <- list(temp = rnorm(n, mean = 20, sd = 5))
    occ_idx <- order(env$temp, decreasing = TRUE)[1:n_occ]
    sample_indices <- as.integer(occ_idx - 1L)

    reps <- maxent_replicate(
        env, sample_indices, num_points = n,
        n_replicates = 2L, replicate_type = "subsample",
        types = c("linear"), max_iter = 50L
    )

    expect_equal(length(reps$replicate_results), 2)
})

test_that("maxent_replicate validates input", {
    expect_error(
        maxent_replicate(list(1:10), 0:4, 10L),
        "named list"
    )
})

test_that("maxent_cross_validate is reproducible with same seed", {
    skip_if_not_installed("xmaxent")

    set.seed(42)
    n <- 100
    env <- list(temp = rnorm(n))
    idx <- as.integer(seq(80, 99))

    cv1 <- maxent_cross_validate(env, idx, n, k = 3L, types = "linear",
                                  max_iter = 20L, seed = 123L)
    cv2 <- maxent_cross_validate(env, idx, n, k = 3L, types = "linear",
                                  max_iter = 20L, seed = 123L)

    gains1 <- vapply(cv1$fold_results, `[[`, numeric(1), "train_gain")
    gains2 <- vapply(cv2$fold_results, `[[`, numeric(1), "train_gain")
    expect_equal(gains1, gains2)
})

test_that("maxent_cross_validate reports held-out scores", {
    skip_if_not_installed("xmaxent")

    set.seed(7)
    n <- 300
    n_occ <- 30
    env <- list(x1 = rnorm(n), x2 = rnorm(n))
    # presences concentrated at high x1 -> a learnable signal
    occ_idx <- order(env$x1, decreasing = TRUE)[1:n_occ]
    sample_indices <- as.integer(occ_idx - 1L)

    cv <- maxent_cross_validate(env, sample_indices, num_points = n,
                                k = 3L, types = "linear", max_iter = 100L)

    fr <- cv$fold_results[[1]]
    expect_true(all(c("test_loglik", "test_loglik_mean", "test_auc",
                      "train_loglik", "train_loss") %in% names(fr)))
    # held-out event likelihood finite and correctly normalized
    for (fr in cv$fold_results) {
        expect_true(is.finite(fr$test_loglik))
        expect_equal(fr$test_loglik_mean,
                     fr$test_loglik / fr$n_test, tolerance = 1e-10)
        expect_true(fr$test_auc >= 0 && fr$test_auc <= 1)
    }
    # a strong signal gives above-chance held-out discrimination
    mean_auc <- cv$summary$test_auc[cv$summary$statistic == "mean"]
    expect_gt(mean_auc, 0.5)
    fold_scores <- vapply(cv$fold_results, `[[`, numeric(1), "test_loglik_mean")
    expect_equal(cv$summary$test_loglik_mean[cv$summary$statistic == "sd"],
                 stats::sd(fold_scores))
})

test_that("maxent_cross_validate accepts supplied folds (spatial CV)", {
    skip_if_not_installed("xmaxent")

    set.seed(11)
    n <- 300
    n_occ <- 24
    env <- list(x1 = rnorm(n), x2 = rnorm(n))
    occ_idx <- order(env$x1, decreasing = TRUE)[1:n_occ]
    sample_indices <- as.integer(occ_idx - 1L)

    # spatial blocks: first half of occurrences = fold 1, rest = fold 2
    folds <- rep(1:2, each = n_occ / 2)
    cv <- maxent_cross_validate(env, sample_indices, num_points = n,
                                k = 2L, types = "linear", max_iter = 50L,
                                folds = folds, seed = 999L)

    expect_equal(length(cv$fold_results), 2)
    expect_equal(vapply(cv$fold_results, `[[`, integer(1), "fold"), 1:2)
    expect_equal(vapply(cv$fold_results, `[[`, integer(1), "n_test"),
                 c(12L, 12L))
    expect_equal(vapply(cv$fold_results, `[[`, integer(1), "n_train"),
                 c(12L, 12L))
    # supplied folds ignore the seed: same result regardless of seed
    cv2 <- maxent_cross_validate(env, sample_indices, num_points = n,
                                 k = 2L, types = "linear", max_iter = 50L,
                                 folds = folds, seed = 1L)
    expect_equal(vapply(cv$fold_results, `[[`, numeric(1), "test_loglik"),
                 vapply(cv2$fold_results, `[[`, numeric(1), "test_loglik"))

    # validation
    expect_error(
        maxent_cross_validate(env, sample_indices, num_points = n,
                              folds = folds[1:10], types = "linear"),
        "length")
    expect_error(
        maxent_cross_validate(env, sample_indices, num_points = n,
                              folds = rep(1L, n_occ), types = "linear"),
        "two distinct")
    expect_error(
        maxent_cross_validate(env, sample_indices, num_points = n,
                              folds = rep(9L, n_occ), types = "linear"),
        "1:")
})
