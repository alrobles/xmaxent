# Tests for likelihood-based model selection (logLik, refit, compare).
# Independent oracle: Poisson GLM with free intercept — the
# multinomial–Poisson equivalence (Baker 1994; Fithian & Hastie 2013)
# says the Maxent MLE equals a Poisson GLM fit on point counts y_i
# over the background (slopes + SEs identical), and
#   logLik_glm = logLik_maxent + n*log(n) - n - sum(lfactorial(y)).

mk_likelihood_data <- function(n_bg = 2000L, n_occ = 150L, seed = 42L) {
    set.seed(seed)
    env <- list(bio1 = rnorm(n_bg + n_occ), bio2 = rnorm(n_bg + n_occ))
    env$bio1[(n_bg + 1):(n_bg + n_occ)] <-
        env$bio1[(n_bg + 1):(n_bg + n_occ)] + 1.2
    idx <- as.integer(n_bg + seq_len(n_occ) - 1L)
    list(env = env, idx = idx, n_occ = n_occ, n = n_bg + n_occ)
}

mk_parts <- function(dat, types = c("linear", "quadratic"),
                     n_hinges = 0L, bias_weights = NULL) {
    feats <- maxent_generate_features(
        dat$env, types = types, n_hinges = n_hinges, n_thresholds = 0L)
    fs <- maxent_featured_space(as.integer(dat$n), dat$idx, feats,
                                bias_weights = bias_weights)
    list(fs = fs, feats = feats)
}

# Evaluate every feature at every point: N x J matrix.
feature_matrix <- function(feats, n) {
    J  <- length(feats)
    Fm <- matrix(0.0, nrow = n, ncol = J)
    for (j in seq_len(J))
        for (i in seq_len(n))
            Fm[i, j] <- maxent_feature_eval(feats[[j]], i)
    Fm
}


test_that("logLik(df, nobs) and AIC/BIC definitions hold", {
    skip_if_not_installed("xmaxent")
    dat <- mk_likelihood_data()
    p   <- mk_parts(dat)
    fit <- maxent_fit(p$fs, optimizer = "newton")

    w <- maxent_get_weights(p$fs)
    expect_equal(fit$loglik, sum(log(w[dat$idx + 1L])), tolerance = 1e-10)

    ll <- logLik(fit)
    expect_equal(as.numeric(ll), fit$loglik)
    expect_equal(attr(ll, "df"), sum(fit$lambdas != 0))
    expect_equal(attr(ll, "nobs"), dat$n_occ)
    expect_equal(AIC(fit), -2 * fit$loglik + 2 * fit$df)
    expect_equal(BIC(fit), -2 * fit$loglik + log(dat$n_occ) * fit$df)
})


test_that("relaxed refit matches the Poisson GLM oracle", {
    skip_if_not_installed("xmaxent")
    dat <- mk_likelihood_data()
    p   <- mk_parts(dat)
    fit <- maxent_fit(p$fs, optimizer = "newton")

    r <- maxent_refit(p$fs, fit)
    expect_true(r$converged)

    A <- which(fit$lambdas != 0)
    y <- tabulate(dat$idx + 1L, nbins = dat$n)
    Fm <- feature_matrix(p$feats, dat$n)
    g  <- glm(y ~ Fm[, A, drop = FALSE], family = poisson())

    lam_glm <- coef(g)[-1L]
    lam_r   <- r$lambdas[A]
    expect_equal(unname(lam_r), unname(lam_glm), tolerance = 1e-6)

    se_glm <- summary(g)$coefficients[-1L, 2L]
    expect_equal(unname(r$se), unname(se_glm),
                 tolerance = 1e-5 * max(1, max(abs(se_glm))))

    n  <- dat$n_occ
    expect_equal(r$loglik,
                 as.numeric(logLik(g)) -
                     (n * log(n) - n - sum(lfactorial(y))),
                 tolerance = 1e-6)
})


test_that("refit matches glm with bias offset", {
    skip_if_not_installed("xmaxent")
    dat <- mk_likelihood_data()
    bw  <- runif(dat$n, 0.5, 2.0)
    p   <- mk_parts(dat, bias_weights = bw)
    fit <- maxent_fit(p$fs, optimizer = "newton")

    r <- maxent_refit(p$fs, fit)
    expect_true(r$converged)

    A <- which(fit$lambdas != 0)
    y <- tabulate(dat$idx + 1L, nbins = dat$n)
    Fm <- feature_matrix(p$feats, dat$n)
    g  <- glm(y ~ Fm[, A, drop = FALSE] + offset(log(bw)),
              family = poisson())

    expect_equal(unname(r$lambdas[A]), unname(coef(g)[-1L]),
                 tolerance = 1e-6)
    se_glm <- summary(g)$coefficients[-1L, 2L]
    expect_equal(unname(r$se), unname(se_glm),
                 tolerance = 1e-5 * max(1, max(abs(se_glm))))
})


test_that("maxent_compare ranks and computes correctly", {
    skip_if_not_installed("xmaxent")
    dat <- mk_likelihood_data()
    p1  <- mk_parts(dat, types = "linear")
    p2  <- mk_parts(dat, types = c("linear", "quadratic"))
    p3  <- mk_parts(dat, types = c("linear", "quadratic", "hinge"),
                    n_hinges = 5L)
    f1  <- maxent_fit(p1$fs, optimizer = "newton")
    f2  <- maxent_fit(p2$fs, optimizer = "newton")
    f3  <- maxent_fit(p3$fs, optimizer = "newton")

    cmp <- maxent_compare(linear = f1, lq = f2, lqh = f3)
    expect_true(all(c("model", "loglik", "df", "nobs", "AIC", "AICc",
                      "BIC", "delta_AIC", "AIC_weight",
                      "delta_BIC") %in% names(cmp)))
    expect_equal(nrow(cmp), 3L)
    expect_equal(cmp$AIC, sort(cmp$AIC))
    expect_equal(min(cmp$delta_AIC), 0)
    expect_equal(sum(cmp$AIC_weight), 1)

    # a different experiment -> error (experiment fingerprint check)
    dat2 <- mk_likelihood_data(n_occ = 200L, seed = 7L)
    p4   <- mk_parts(dat2)
    f4   <- maxent_fit(p4$fs, optimizer = "newton")
    expect_error(maxent_compare(a = f1, b = f4), "different data")
})


test_that("maxent_set_lambdas restores the penalized state", {
    skip_if_not_installed("xmaxent")
    dat <- mk_likelihood_data()
    p   <- mk_parts(dat)
    fit <- maxent_fit(p$fs, optimizer = "newton")

    invisible(maxent_refit(p$fs, fit))
    expect_false(identical(maxent_loglik(p$fs), fit$loglik) ||
                 is.na(maxent_loglik(p$fs)))

    maxent_set_lambdas(p$fs, fit$lambdas)
    expect_equal(maxent_loglik(p$fs), fit$loglik, tolerance = 1e-10)
})


mk_separator <- function(n_bg = 2000L, n_occ = 150L, seed = 42L) {
    set.seed(seed)
    ind <- as.numeric(seq_len(n_bg + n_occ) > n_bg)
    feats <- maxent_generate_features(
        list(sep = ind), types = "linear", n_hinges = 0L,
        n_thresholds = 0L)
    fs <- maxent_featured_space(
        as.integer(n_bg + n_occ),
        as.integer(n_bg + seq_len(n_occ) - 1L), feats)
    list(fs = fs, feats = feats, ind = ind)
}

test_that("separation is detected and flagged", {
    skip_if_not_installed("xmaxent")
    sep <- mk_separator()
    fit <- maxent_fit(sep$fs, optimizer = "newton",
                      beta_multiplier = 0.05, max_iter = 200L)
    expect_gt(sum(fit$lambdas != 0), 0L)

    expect_warning(
        r <- maxent_refit(sep$fs, fit), "MLE may not exist")
    expect_true(r$separation_suspected)
    expect_lt(r$boundary_gap, 1e-6)
    expect_true(all(c("se", "vcov") %in% names(r)))
    expect_null(r$se)
    expect_null(r$vcov)

    # flagged even when the magnitude check alone would miss it
    expect_warning(
        r2 <- maxent_refit(sep$fs, fit, gradient_tolerance = 1e-6),
        "MLE may not exist")
    expect_true(r2$separation_suspected)
    expect_equal(r2$separation_type, "coordinate")
    cat("sep: gap=", r$boundary_gap, "ratio=", r$max_log_ratio,
        " | gt=1e-6: gap=", r2$boundary_gap,
        " ratio=", r2$max_log_ratio, "
", sep = "")
})

test_that("well-conditioned fixtures are not flagged", {
    skip_if_not_installed("xmaxent")
    dat <- mk_likelihood_data()
    p   <- mk_parts(dat)
    fit <- maxent_fit(p$fs, optimizer = "newton")
    expect_no_warning(r <- maxent_refit(p$fs, fit))
    expect_equal(r$separation_type, "none")
    cat("well: gap=", r$boundary_gap, " ratio=", r$max_log_ratio, "
",
        sep = "")

    bw <- runif(dat$n, 0.5, 2.0)
    p2 <- mk_parts(dat, bias_weights = bw)
    fit2 <- maxent_fit(p2$fs, optimizer = "newton")
    expect_no_warning(r2 <- maxent_refit(p2$fs, fit2))
    expect_false(r2$separation_suspected)
    cat("bias: gap=", r2$boundary_gap, " ratio=", r2$max_log_ratio, "
",
        sep = "")
})

test_that("refit reports the fit that matches the state of the space", {
    skip_if_not_installed("xmaxent")
    dat <- mk_likelihood_data()
    p   <- mk_parts(dat)
    fit <- maxent_fit(p$fs, optimizer = "newton")
    r <- suppressWarnings(maxent_refit(p$fs, fit))
    # the reported loglik, the loglik of the space, and its distribution must
    # all describe the same solution (the settle test may refine the fit)
    expect_equal(maxent_loglik(p$fs), r$loglik, tolerance = 1e-8)
    # and restoring the original lambdas reproduces the original loglik
    maxent_set_lambdas(p$fs, fit$lambdas)
    expect_equal(maxent_loglik(p$fs), fit$loglik, tolerance = 1e-10)
})
