# Regularization path tests (ROADMAP 1).

mk_path_data <- function(n_bg = 2000L, n_occ = 150L, seed = 42L) {
    set.seed(seed)
    env <- list(bio1 = rnorm(n_bg + n_occ), bio2 = rnorm(n_bg + n_occ))
    env$bio1[(n_bg + 1):(n_bg + n_occ)] <-
        env$bio1[(n_bg + 1):(n_bg + n_occ)] + 1.2
    idx <- as.integer(n_bg + seq_len(n_occ) - 1L)
    list(env = env, idx = idx, n_occ = n_occ, n = n_bg + n_occ)
}

mk_path_parts <- function(dat, ...) {
    feats <- maxent_generate_features(
        dat$env, types = c("linear", "quadratic", "hinge"),
        n_hinges = 5L, n_thresholds = 0L, ...)
    fs <- maxent_featured_space(as.integer(dat$n), dat$idx, feats)
    list(fs = fs, feats = feats)
}


test_that("IC columns match the formulas and selection is argmin", {
    skip_if_not_installed("xmaxent")
    dat <- mk_path_data()
    p   <- mk_path_parts(dat)
    path <- maxent_path(p$fs, betas = c(4, 1, 0.25, 0.0625),
                        optimizer = "newton", type = "relaxed")

    n <- path$nobs
    t <- path$table
    expect_equal(t$AIC, -2 * t$loglik + 2 * t$df, tolerance = 1e-10)
    expect_equal(t$BIC, -2 * t$loglik + log(n) * t$df, tolerance = 1e-10)
    elig <- n - t$df - 1 > 0
    expect_equal(t$AICc[elig],
                 t$AIC[elig] +
                     2 * t$df[elig] * (t$df[elig] + 1) /
                     (n - t$df[elig] - 1),
                 tolerance = 1e-10)

    # selected == argmin over eligible rows
    ok <- which(t$converged & !t$separation_suspected & !is.na(t$AICc))
    if (length(ok)) {
        expect_equal(path$selected, ok[which.min(t$AICc[ok])])
    } else {
        expect_true(is.na(path$selected))
    }

    # criterion switch changes only the selection logic
    path_bic <- maxent_path(p$fs, betas = c(4, 1, 0.25, 0.0625),
                            optimizer = "newton", type = "relaxed",
                            criterion = "BIC")
    expect_equal(path_bic$table$loglik, t$loglik)
    okb <- which(t$converged & !t$separation_suspected & !is.na(t$BIC))
    expect_equal(path_bic$selected, okb[which.min(t$BIC[okb])])
})


test_that("warm start matches cold fits", {
    skip_if_not_installed("xmaxent")
    dat <- mk_path_data()
    p   <- mk_path_parts(dat)
    bs  <- c(2, 0.5)
    path <- maxent_path(p$fs, betas = bs, optimizer = "newton",
                        type = "relaxed", gradient_tolerance = 1e-10)
    for (k in seq_along(bs)) {
        p2  <- mk_path_parts(dat)
        cold <- maxent_fit(p2$fs, optimizer = "newton",
                           beta_multiplier = bs[k],
                           gradient_tolerance = 1e-10)
        expect_equal(path$fits[[k]]$loss, cold$loss, tolerance = 1e-8)
        # relaxed comparison needs the cold refit's loglik too
        if (sum(cold$lambdas != 0) > 0L) {
            rcold <- suppressWarnings(maxent_refit(p2$fs, cold))
            expect_equal(path$table$loglik[k], rcold$loglik,
                         tolerance = 1e-6)
        } else {
            expect_equal(path$table$loglik[k], cold$loglik,
                         tolerance = 1e-6)
        }
    }
})


test_that("maxent_path_select restores the row's lambdas", {
    skip_if_not_installed("xmaxent")
    dat <- mk_path_data()
    p   <- mk_path_parts(dat)
    path <- maxent_path(p$fs, betas = c(4, 1, 0.25), optimizer = "newton",
                        type = "relaxed")
    row <- path$selected
    skip_if(is.na(row))
    fit <- maxent_path_select(path, p$fs)
    expect_equal(maxent_loglik(p$fs), path$table$loglik[row],
                 tolerance = 1e-8)
    # explicit beta
    b2 <- path$table$beta[path$table$beta != path$table$beta[row]][1L]
    fit2 <- maxent_path_select(path, p$fs, beta = b2)
    expect_error(maxent_path_select(path, p$fs, beta = 999),
                 "no path row")
})


test_that("separated rows are never selected", {
    skip_if_not_installed("xmaxent")
    set.seed(42)
    n_bg <- 2000L
    n_occ <- 150L
    n <- n_bg + n_occ
    ind  <- as.numeric(seq_len(n) > n_bg)
    env  <- list(sep = ind, bio = rnorm(n))
    idx  <- as.integer(n_bg + seq_len(n_occ) - 1L)
    feats <- maxent_generate_features(env, types = "linear",
                                      n_hinges = 0L, n_thresholds = 0L)
    fs <- maxent_featured_space(as.integer(n), idx, feats)
    path <- suppressWarnings(maxent_path(
        fs, betas = c(1e-2, 1e-1, 1),
        optimizer = "newton", type = "relaxed"))
    t <- path$table
    if (all(t$separation_suspected | !t$converged)) {
        expect_true(is.na(path$selected))
    } else {
        elig <- t$converged & !t$separation_suspected
        expect_true(elig[path$selected])
        expect_false(t$separation_suspected[path$selected])
    }
})


test_that("huge beta gives the empty active set / uniform model", {
    skip_if_not_installed("xmaxent")
    dat <- mk_path_data()
    p   <- mk_path_parts(dat)
    path <- maxent_path(p$fs, betas = c(1e4, 1), optimizer = "newton",
                        type = "relaxed")
    t <- path$table
    i0 <- which.max(t$beta)
    expect_equal(t$df[i0], 0)
    expect_equal(t$loglik[i0], dat$n_occ * log(1 / dat$n),
                 tolerance = 1e-8)
})


test_that("penalized type and sequential optimizer work", {
    skip_if_not_installed("xmaxent")
    dat <- mk_path_data()
    p   <- mk_path_parts(dat)
    path <- maxent_path(p$fs, betas = c(4, 0.5), optimizer = "sequential",
                        type = "penalized")
    expect_null(path$refits)
    expect_equal(path$table$df, path$table$nnz)
    expect_equal(nrow(path$table), 2L)
})

test_that("refits stay aligned with rows after empty-model rows", {
    skip_if_not_installed("xmaxent")
    dat <- mk_path_data()
    p   <- mk_path_parts(dat)
    path <- maxent_path(p$fs, betas = c(1e4, 1, 0.5), optimizer = "newton",
                        type = "relaxed")
    expect_length(path$refits, nrow(path$table))
    expect_null(path$refits[[1L]])
    for (b in c(1, 0.5)) {
        row <- which(path$table$beta == b)
        maxent_path_select(path, p$fs, beta = b)
        expect_equal(maxent_loglik(p$fs), path$table$loglik[row],
                     tolerance = 1e-8)
    }
})

test_that("the intercept-only row is selectable with a distinct status", {
    skip_if_not_installed("xmaxent")
    dat <- mk_path_data()
    p   <- mk_path_parts(dat)
    # a path whose only eligible rows are the uniform ones: the null model
    # is a legitimate winner, flagged via status = "null" and a warning
    # when every informative model failed.
    path <- suppressWarnings(
        maxent_path(p$fs, betas = c(1e4, 5e3), optimizer = "newton",
                    type = "relaxed"))
    expect_true(all(path$table$df == 0L))
    expect_warning(
        path2 <- maxent_path(p$fs, betas = c(1e4, 5e3), optimizer = "newton",
                             type = "relaxed"),
        "only the intercept-only model")
    expect_false(is.na(path2$selected))
    expect_equal(path2$status, "null")
    expect_equal(path2$table$df[path2$selected], 0L)
    # selecting it yields the all-zero (uniform) fit, not an error
    fit <- maxent_path_select(path2, p$fs)
    expect_true(inherits(fit, "xmaxent_fit"))
    expect_true(all(fit$lambdas == 0))
    # an explicit beta still works
    fit2 <- maxent_path_select(path2, p$fs, beta = 5e3)
    expect_true(inherits(fit2, "xmaxent_fit"))
})

test_that("the null model wins when the criterion favors it", {
    skip_if_not_installed("xmaxent")
    # pure-noise presences: in this seed the df = 0 row is the AICc argmin.
    # Before the fix it could never be selected (a strictly worse model was
    # returned instead).
    set.seed(503)
    env <- list(a = runif(1500L), b = runif(1500L))
    occ <- sample.int(1500L, 40L) - 1L
    feats <- maxent_generate_features(env, types = c("linear", "hinge"),
                                      n_hinges = 8L)
    fs <- maxent_featured_space(1500L, as.integer(occ), feats)
    path <- maxent_path(fs, betas = 2^seq(8, -4, by = -1),
                        optimizer = "newton", type = "relaxed",
                        criterion = "AICc")
    t <- path$table
    ok <- which(t$converged & !t$separation_suspected & !is.na(t$AICc))
    best <- ok[which.min(t$AICc[ok])]
    expect_equal(path$selected, best)
    expect_equal(t$df[best], 0L)
    expect_equal(path$status, "null")
})
