# Smooth hinge + I-spline + monotone sign constraints (ROADMAP section 3a).

mk_env <- function(n = 400L, seed = 1L) {
    set.seed(seed)
    list(bio1 = runif(n, 0, 10), bio2 = runif(n, -5, 5))
}

test_that("counts/names for smooth_hinge and ispline", {
    skip_if_not_installed("xmaxent")
    env <- mk_env()
    f1 <- maxent_generate_features(env, types = c("linear", "smooth_hinge"),
                                   n_hinges = 4L)
    nm <- names(f1)
    expect_equal(sum(grepl("_shinge_fwd_", nm)), 8L)
    expect_equal(sum(grepl("_shinge_rev_", nm)), 8L)
    for (f in f1)
        expect_gte(maxent_feature_eval(f, 3L), 0)  # in [0,1]
    f2 <- maxent_generate_features(env, types = "ispline",
                                   n_isplines = 5L)
    # each var gets n_isplines + 4 basis columns
    expect_equal(sum(grepl("^bio1_ispline_", names(f2))), 9L)
    for (f in f2[grepl("_ispline_", names(f2))][1:4])
        for (i in 1:5)
            expect_gte(maxent_feature_eval(f, i), 0)
})

test_that("smooth_hinge fits run on all three optimizers", {
    skip_if_not_installed("xmaxent")
    env <- mk_env()
    feats <- maxent_generate_features(env, types = c("linear", "smooth_hinge"),
                                      n_hinges = 4L)
    idx <- as.integer(seq_len(60L) + 300L)
    objs <- setNames(numeric(3), c("sequential", "owlqn", "newton"))
    for (o in c("sequential", "owlqn", "newton")) {
        fs <- maxent_featured_space(as.integer(length(env$bio1)), idx, feats)
        fit <- maxent_fit(fs, optimizer = o)
        objs[o] <- fit$loss
    }
    expect_lt(max(abs(objs - median(objs))), 1e-3)
    cat("objs:", objs, "\n")
})

test_that("monotone constraint produces monotone response", {
    skip_if_not_installed("xmaxent")
    n <- 400L
    set.seed(3)
    x <- runif(n, 0, 10)
    env <- list(v = x)
    idx <- order(x)[1:60L]  # presences at low end -> decreasing truth
    feats <- maxent_generate_features(
        env, types = "ispline", n_isplines = 5L,
        monotone = c(v = "increasing"))
    expect_true(all(grepl("_ispline_", names(feats))))
    fs <- maxent_featured_space(as.integer(n), as.integer(idx), feats)
    fit <- maxent_fit(fs, optimizer = "newton")
    expect_true(all(fit$lambdas >= -1e-10))
    # response along v must be nondecreasing: evaluate features over
    # indices ordered by v
    ord <- order(x)
    fv <- sapply(seq_along(feats), function(j) {
        vapply(ord, function(i) maxent_feature_eval(feats[[j]], i),
               numeric(1))
    })
    lp <- drop(fv %*% fit$lambdas)
    expect_true(all(diff(lp) >= -1e-9))
    # sequential refuses
    fs2 <- maxent_featured_space(as.integer(n), as.integer(idx), feats)
    expect_error(maxent_fit(fs2, optimizer = "sequential"),
                 "sign")
    expect_error(maxent_generate_features(env, monotone = "increasing"))
    expect_error(maxent_generate_features(env, monotone = c(bad = "increasing")))
})

test_that("owlqn keeps sign constraints when the data opposes them", {
    # Regression for the dropped sign vector in the OWL-QN pseudo-gradient:
    # from iteration 2 on, constrained lambdas took the forbidden sign
    # (down to -38 under an "increasing" constraint).  A free second
    # variable keeps the iteration running past step 1.
    skip_if_not_installed("xmaxent")
    n <- 800L; nocc <- 60L
    set.seed(7)
    x1 <- runif(n); x2 <- runif(n)
    mk <- function(prob, mono) {
        occ <- sample.int(n, nocc, prob = prob) - 1L
        feats <- maxent_generate_features(
            list(x1 = x1, x2 = x2), types = c("linear", "hinge"),
            n_hinges = 8L, monotone = mono)
        list(fs = maxent_featured_space(as.integer(n), as.integer(occ), feats),
             x1 = which(grepl("^x1_", names(feats))))
    }
    decreasing <- exp(-3 * x1 + 1.5 * x2)
    increasing <- exp(3 * x1 + 1.5 * x2)

    for (o in c("newton", "owlqn")) {
        a <- mk(decreasing, c(x1 = "increasing"))
        fa <- maxent_fit(a$fs, optimizer = o, beta_multiplier = 0.05)
        expect_true(all(fa$lambdas[a$x1] >= -1e-8),
                    label = paste0(o, " violates 'increasing' (min=",
                                   min(fa$lambdas[a$x1]), ")"))
        b <- mk(increasing, c(x1 = "decreasing"))
        fb <- maxent_fit(b$fs, optimizer = o, beta_multiplier = 0.05)
        expect_true(all(fb$lambdas[b$x1] <= 1e-8),
                    label = paste0(o, " violates 'decreasing' (max=",
                                   max(fb$lambdas[b$x1]), ")"))
    }
})

test_that("decreasing monotone gives nonincreasing response", {
    skip_if_not_installed("xmaxent")
    n <- 400L
    set.seed(4)
    x <- runif(n, 0, 10)
    idx <- order(x)[1:60L]
    feats <- maxent_generate_features(
        list(v = x), types = "ispline", n_isplines = 5L,
        monotone = c(v = "decreasing"))
    fs <- maxent_featured_space(as.integer(n), as.integer(idx), feats)
    fit <- maxent_fit(fs, optimizer = "newton")
    expect_true(all(fit$lambdas <= 1e-10))
})

test_that("I-splines match splines2 when available", {
    skip_if_not_installed("xmaxent")
    skip_if_not_installed("splines2")
    env <- mk_env()
    K <- 5L
    feats <- maxent_generate_features(env, types = "ispline", n_isplines = K)
    f <- feats[grepl("^bio1_ispline_", names(feats))]
    x <- env$bio1
    n <- length(x)
    mine <- sapply(f, function(feat) {
        vapply(seq_len(n), function(i) maxent_feature_eval(feat, i),
               numeric(1))
    })
    vmin <- min(x)
    vmax <- max(x)
    knots <- vmin + (vmax - vmin) * seq_len(K) / (K + 1)
    theirs <- splines2::iSpline(x, knots = knots, degree = 3,
                                Boundary.knots = c(vmin, vmax),
                                intercept = TRUE)
    expect_equal(ncol(mine), ncol(theirs))
    expect_equal(unname(mine), unname(unclass(theirs))[, seq_len(ncol(theirs))],
                 tolerance = 1e-10, ignore_attr = TRUE)
})
