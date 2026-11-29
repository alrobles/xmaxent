# Statistical-contract tests: refit df/rank consistency, experiment
# identity in maxent_compare(), and bias_weights validation.
# Regressions for the ASTRA P0 findings verified on 0.1.0.

mk_space <- function(env, occ_idx, types = "linear", ...) {
    feats <- maxent_generate_features(env, types = types, ...)
    list(fs = maxent_featured_space(length(env[[1]]), as.integer(occ_idx),
                                    feats),
         feats = feats)
}

test_that("refit df equals the information-matrix rank everywhere", {
    skip_if_not_installed("xmaxent")
    # duplicated variables -> rank-deficient active set: nnz != rank, and
    # logLik()/AIC()/maxent_compare()/maxent_path() must agree on rank.
    set.seed(11)
    n <- 1000L
    u <- runif(n)
    env <- list(v1 = u, v2 = u)
    sp <- mk_space(env, sample.int(n, 80L) - 1L,
                   types = c("linear", "quadratic", "hinge"), n_hinges = 10L)
    fit <- maxent_fit(sp$fs, optimizer = "newton", beta_multiplier = 0.1)
    refit <- suppressWarnings(maxent_refit(sp$fs, fit))
    skip_if(refit$rank == refit$nnz)   # need a rank-deficient case
    expect_equal(refit$df, refit$rank)
    expect_equal(attr(logLik(refit), "df"), refit$rank)
    aic_ll <- -2 * as.numeric(logLik(refit)) + 2 * attr(logLik(refit), "df")
    expect_equal(unname(AIC(refit)), aic_ll)
    cmp <- maxent_compare(m = refit)
    expect_equal(cmp$df, refit$rank)
    expect_equal(cmp$AIC, aic_ll, tolerance = 1e-10)
})

test_that("maxent_compare rejects fits from different experiments", {
    skip_if_not_installed("xmaxent")
    set.seed(41)
    d1 <- list(a = runif(400), b = runif(400))
    o1 <- sample.int(400, 30) - 1L
    d2 <- list(a = runif(400), b = runif(400))
    o2 <- sample.int(400, 30) - 1L         # same count, different data
    f1 <- maxent_fit(mk_space(d1, o1)$fs, optimizer = "newton")
    f2 <- maxent_fit(mk_space(d2, o2)$fs, optimizer = "newton")
    # same number of presences, different experiment: must be rejected
    # (the historical nobs-only check let this through).
    expect_error(maxent_compare(m1 = f1, m2 = f2), "different data")

    # fits on the same experiment still compare fine
    f3 <- maxent_fit(mk_space(d1, o1)$fs, optimizer = "newton",
                     beta_multiplier = 0.5)
    expect_silent(maxent_compare(m1 = f1, m3 = f3))
})

test_that("bias_weights reject NaN, Inf and all-zero", {
    skip_if_not_installed("xmaxent")
    set.seed(7)
    env <- list(a = runif(200), b = runif(200))
    occ <- sample.int(200, 20) - 1L
    feats <- maxent_generate_features(env, types = "linear")
    mk <- function(bw)
        maxent_featured_space(200L, as.integer(occ), feats, bias_weights = bw)

    bw <- rep(1, 200); bw[7] <- NaN
    expect_error(mk(bw))
    bw[7] <- Inf
    expect_error(mk(bw))
    bw[7] <- -Inf
    expect_error(mk(bw))
    expect_error(mk(rep(0, 200)))
    # zero on some cells is still allowed
    bw2 <- rep(1, 200); bw2[1:10] <- 0
    expect_silent(mk(bw2))
    expect_error(mk(rep(1, 50)))          # wrong length still rejected
})

test_that("experiment_key distinguishes support, presences and bias", {
    skip_if_not_installed("xmaxent")
    set.seed(9)
    env <- list(a = runif(300), b = runif(300))
    occ <- sample.int(300, 25) - 1L
    mkf <- function(o = occ, bw = NULL, n = 300L) {
        feats <- maxent_generate_features(env, types = "linear")
        maxent_fit(
            maxent_featured_space(n, as.integer(o), feats, bias_weights = bw),
            optimizer = "newton")
    }
    f_same <- mkf(); f_same2 <- mkf()
    expect_equal(f_same$experiment_key, f_same2$experiment_key)

    occ2 <- occ; occ2[1] <- (occ2[1] + 1L) %% 300L
    expect_false(f_same$experiment_key == mkf(o = occ2)$experiment_key)

    bw <- runif(300, 0.5, 1.5)
    expect_false(f_same$experiment_key == mkf(bw = bw)$experiment_key)

    # permuted occurrence order is the same experiment
    expect_equal(f_same$experiment_key, mkf(o = rev(occ))$experiment_key)
})
