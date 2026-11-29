# Group-lasso penalty + B-spline / natural-spline features.

mk_gl_data <- function(n_bg = 2000L, n_occ = 150L, seed = 42L) {
    set.seed(seed)
    env <- list(bio1 = rnorm(n_bg + n_occ), bio2 = rnorm(n_bg + n_occ))
    env$bio1[(n_bg + 1):(n_bg + n_occ)] <-
        env$bio1[(n_bg + 1):(n_bg + n_occ)] + 1.2
    idx <- as.integer(n_bg + seq_len(n_occ) - 1L)
    list(env = env, idx = idx, n_occ = n_occ, n = n_bg + n_occ)
}

mk_gl_parts <- function(dat, types = c("linear", "quadratic", "hinge"),
                        ...) {
    feats <- maxent_generate_features(
        dat$env, types = types, n_hinges = 5L, n_thresholds = 0L, ...)
    fs <- maxent_featured_space(as.integer(dat$n), dat$idx, feats)
    list(fs = fs, feats = feats)
}


test_that("bspline/nspline features match splines::bs / splines::ns", {
    skip_if_not_installed("xmaxent")
    dat <- mk_gl_data()
    K <- 5L
    feats <- maxent_generate_features(
        dat$env, types = c("bspline", "nspline"), n_spline_knots = K)
    meta_b <- feats[grepl("^bio1_bspline_", names(feats))]
    expect_equal(length(meta_b), K + 3L)
    x <- dat$env$bio1
    knots <- min(x) + (max(x) - min(x)) * seq_len(K) / (K + 1)
    ref_b <- splines::bs(x, knots = knots, degree = 3,
                         Boundary.knots = range(x), intercept = FALSE)
    mine_b <- sapply(meta_b, function(f) {
        vapply(seq_along(x), function(i) maxent_feature_eval(f, i),
               numeric(1))
    })
    expect_equal(as.numeric(mine_b), as.numeric(ref_b),
                 tolerance = 1e-10)

    meta_n <- feats[grepl("^bio1_nspline_", names(feats))]
    expect_equal(length(meta_n), K + 1L)
    ref_n <- splines::ns(x, knots = knots, Boundary.knots = range(x),
                         intercept = FALSE)
    mine_n <- sapply(meta_n, function(f) {
        vapply(seq_along(x), function(i) maxent_feature_eval(f, i),
               numeric(1))
    })
    expect_equal(as.numeric(mine_n), as.numeric(ref_n),
                 tolerance = 1e-10)
})


test_that("group KKT conditions hold at the newton solution", {
    skip_if_not_installed("xmaxent")
    dat <- mk_gl_data()
    p   <- mk_gl_parts(dat)
    fit <- maxent_fit(p$fs, optimizer = "newton", penalty = "group",
                      gradient_tolerance = 1e-10)
    meta <- xmaxent:::maxent_feature_meta_cpp(p$fs)
    grp  <- ifelse(meta$type == "product" | meta$sign_constraint != 0,
                   NA_integer_, meta$var_index + 1L)

    # feature matrix + weights -> smooth gradient:  E_w[f] - E_s[f]
    J  <- length(p$feats)
    Fm <- matrix(0.0, dat$n, J)
    for (j in seq_len(J))
        for (i in seq_len(dat$n))
            Fm[i, j] <- maxent_feature_eval(p$feats[[j]], i)
    w  <- maxent_get_weights(p$fs)
    es <- colMeans(Fm[dat$idx + 1L, , drop = FALSE])
    g  <- colSums(Fm * w) - es
    # sample deviations ~ beta_j: recompute the same way the C++ does is
    # not exported; instead check group norms of (g + w_g l/n) via the
    # objective's own rule -- use reported beta via a proxy: beta_j =
    # beta_multiplier * sd_j / sqrt(n_occ), clipped at min_deviation.
    beta_m <- 1.0
    sd_j <- apply(Fm[dat$idx + 1L, , drop = FALSE], 2, sd)
    beta <- pmax(beta_m * sd_j / sqrt(dat$n_occ), 0.001)

    for (gid in unique(na.omit(grp))) {
        mem <- which(grp == gid)
        w_g <- sqrt(sum(beta[mem]^2))
        nx  <- sqrt(sum(fit$lambdas[mem]^2))
        if (nx > 0) {
            viol <- max(abs(g[mem] + w_g * fit$lambdas[mem] / nx))
            expect_lt(viol, 1e-5)
        } else {
            expect_lte(sqrt(sum(g[mem]^2)), w_g * (1 + 1e-4))
        }
    }
    # ungrouped coords: usual L1 KKT
    ung <- which(is.na(grp))
    for (j in ung) {
        if (fit$lambdas[j] == 0)
            expect_lte(abs(g[j]), beta[j] * 1.001)
    }
})


test_that("explicit singleton groups equal the lasso fit", {
    skip_if_not_installed("xmaxent")
    dat <- mk_gl_data()
    p   <- mk_gl_parts(dat)
    fl  <- maxent_fit(p$fs, optimizer = "newton",
                      gradient_tolerance = 1e-10)
    p2  <- mk_gl_parts(dat)
    J   <- length(p2$feats)
    fg  <- maxent_fit(p2$fs, optimizer = "newton", penalty = "group",
                      groups = seq_len(J), gradient_tolerance = 1e-10)
    expect_equal(fg$loss, fl$loss, tolerance = 1e-8)
    expect_equal(max(abs(fg$lambdas - fl$lambdas)), 0, tolerance = 1e-8)
})


test_that("lasso on spline features and groups on other backends error", {
    skip_if_not_installed("xmaxent")
    dat <- mk_gl_data()
    p   <- mk_gl_parts(dat, types = "bspline")
    expect_error(maxent_fit(p$fs, optimizer = "newton",
                            penalty = "lasso"),
                 "penalty = 'group'")
    p2 <- mk_gl_parts(dat, types = "bspline")
    expect_error(maxent_fit(p2$fs, optimizer = "owlqn",
                            penalty = "group"),
                 "newton")
    p3 <- mk_gl_parts(dat, types = "bspline")
    expect_error(maxent_fit(p3$fs, optimizer = "sequential",
                            penalty = "group"),
                 "newton")
})


test_that("maxent_path forwards penalty='group' and selects", {
    skip_if_not_installed("xmaxent")
    dat <- mk_gl_data()
    p   <- mk_gl_parts(dat, types = "nspline", n_spline_knots = 4L)
    path <- maxent_path(p$fs, betas = c(4, 1, 0.25),
                        optimizer = "newton", type = "relaxed",
                        penalty = "group")
    expect_equal(nrow(path$table), 3L)
    expect_true(!is.na(path$selected))
    fit <- maxent_path_select(path, p$fs)
    expect_equal(maxent_loglik(p$fs),
                 path$table$loglik[path$selected], tolerance = 1e-8)
    # zero groups are exactly zero vectors
    meta <- xmaxent:::maxent_feature_meta_cpp(p$fs)
    for (v in unique(meta$var_index)) {
        mem <- which(meta$var_index == v)
        expect_true(all(fit$lambdas[mem] != 0) ||
                    all(fit$lambdas[mem] == 0))
    }
})
