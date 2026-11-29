#' Validate Maxent Transfer to Held-Out Spatial Blocks
#'
#' Leave out an entire user-defined territory, including its background.
#' Unlike \code{\link{maxent_cross_validate}}, neither the basis functions
#' nor the training normalizer use cells from that territory.
#'
#' @param env_vals Named list or data frame of finite continuous numeric
#'   predictors. Supply one row per support cell, including occupied cells;
#'   do not append an extra row for each occurrence.
#' @param sample_indices Zero-based row indices of occurrence events.
#'   Repeated indices count as repeated events, not additional support cells.
#' @param blocks Positive integer block ID for each support cell. Each block
#'   must contain at least one event. Requires at least two blocks for a
#'   fixed candidate and three for nested selection.
#' @param feature_sets Named list of feature-type vectors for
#'   \code{\link{maxent_generate_features}}.
#' @param betas Positive regularization multipliers. Each is crossed with
#'   each feature set. With more than one candidate, leave-one-block-out
#'   selection is repeated using only the outer training blocks.
#' @param bias_weights Optional finite, positive cell exposures (e.g. cell
#'   area times sampling effort). Remove inaccessible cells before assigning
#'   indices. The null assigns mass proportional to exposure, uniform if omitted.
#' @param optimizer Backend for \code{\link{maxent_fit}}.
#' @param penalty Penalty for all candidates; spline groups require
#'   \code{"group"} with \code{optimizer = "newton"}.
#' @param n_hinges Number of hinge knots fitted on training cells only.
#' @param max_iter Maximum iterations per fit.
#' @details Test log likelihood conditions on the number of events in that
#'   block: cell mass is proportional to exposure times the fitted raw
#'   score, normalized over all test cells. This is not an occupancy
#'   probability. Compare models on the same support and events, preferably
#'   by their per-event gain over the same exposure-only null. AUC compares
#'   event scores to scores at all block cells (including occupied cells).
#'
#'   Inner selection maximizes mean per-event log score, weighting blocks
#'   equally. Candidates must converge in every inner fold; ties use grid
#'   order (feature sets vary first). An error identifies the outer block
#'   if none qualify. An unconverged outer fit is reported with NA model
#'   scores rather than silently included. No final full-domain fit is made.
#' @return A list with \code{folds} (one row per outer block: selected
#'   feature set and beta, cell/event counts, convergence, total and mean
#'   test log likelihood, mean null log likelihood, gain over null and AUC),
#'   \code{lambdas} (named coefficients per outer fit) and \code{tuning}
#'   (candidate scores and counts of converged inner blocks per outer block;
#'   NULL entries for a fixed specification).
#' @export
#' @examples
#' x <- list(temp = rep(seq(0, 1, length.out = 10), 3))
#' cv <- maxent_spatial_cv(x, c(7L, 8L, 16L, 18L, 27L, 29L),
#'                         blocks = rep(1:3, each = 10),
#'                         feature_sets = list(linear = "linear"),
#'                         optimizer = "newton")
#' cv$folds
maxent_spatial_cv <- function(env_vals, sample_indices, blocks,
                              feature_sets = list(lqh = c("linear", "quadratic", "hinge")),
                              betas = 1, bias_weights = NULL, optimizer = "sequential",
                              penalty = "lasso", n_hinges = 15L, max_iter = 500L) {
    .spatial_check_data(env_vals, sample_indices, blocks, bias_weights)
    optimizer <- match.arg(optimizer, c("sequential", "owlqn", "newton"))
    penalty <- match.arg(penalty, c("lasso", "group"))
    grid <- .spatial_grid(feature_sets, betas)
    .spatial_check_fit(optimizer, penalty, max_iter, n_hinges, feature_sets)
    ids <- sort(unique(blocks))
    if (length(ids) < 2L || (nrow(grid) > 1L && length(ids) < 3L))
        stop("need at least two blocks for evaluation or three for tuning")

    events <- as.integer(sample_indices) + 1L
    if (!all(ids %in% blocks[events])) stop("each block must contain at least one event")
    evaluate <- function(train, test, j) {
        .spatial_evaluate(env_vals, events, which(blocks %in% train), which(blocks == test),
                          feature_sets[[grid$feature_set[j]]], grid$beta[j], bias_weights,
                          optimizer, penalty, n_hinges, max_iter)
    }

    results <- lapply(ids, function(id) {
        train <- ids[ids != id]
        tuning <- NULL
        j <- 1L
        if (nrow(grid) > 1L) {
            tuning <- .spatial_tune(train, grid, evaluate)
            j <- which.max(tuning$inner_loglik_mean)
            if (!length(j)) stop("no eligible inner candidate for outer block ", id)
        }
        res <- evaluate(train, id, j)
        list(row = data.frame(block = id, grid[j, , drop = FALSE], res$scores,
                              row.names = NULL),
             lambdas = res$lambdas, tuning = tuning)
    })
    names(results) <- as.character(ids)
    list(folds = do.call(rbind, unname(lapply(results, `[[`, "row"))),
         lambdas = lapply(results, `[[`, "lambdas"),
         tuning = lapply(results, `[[`, "tuning"))
}

.spatial_named <- function(x) {
    nm <- names(x)
    is.list(x) && length(nm) > 0L && all(!is.na(nm) & nzchar(nm)) && !anyDuplicated(nm)
}

.spatial_numeric <- function(x) {
    is.numeric(x) && is.null(dim(x)) && length(x) > 0L && all(is.finite(x))
}

.spatial_whole <- function(x, lower, upper = .Machine$integer.max) {
    .spatial_numeric(x) && all(x == trunc(x)) && all(x >= lower & x <= upper)
}

.spatial_check_data <- function(env, idx, blocks, bias) {
    if (!.spatial_whole(blocks, 1L))
        stop("blocks must be positive integer IDs, one per support cell")
    valid <- function(x) .spatial_numeric(x) && length(x) == length(blocks)
    if (!.spatial_named(env) || !all(vapply(env, valid, logical(1))))
        stop("env_vals must contain uniquely named finite numeric vectors, one value per cell")
    if (!.spatial_whole(idx, 0L, length(blocks) - 1))
        stop("sample_indices must be zero-based integer indices into the support")
    if (!is.null(bias) && (!valid(bias) || any(bias <= 0)))
        stop("bias_weights must contain one finite positive exposure per cell")
}

.spatial_check_fit <- function(optimizer, penalty, max_iter, n_hinges, sets) {
    valid_count <- function(x, lower) length(x) == 1L && .spatial_whole(x, lower)
    if (!valid_count(max_iter, 1L)) stop("max_iter must be a positive integer")
    if (!valid_count(n_hinges, 0L)) stop("n_hinges must be a nonnegative integer")
    if (penalty == "group" && optimizer != "newton") stop("group penalty requires newton")
    if (penalty != "group" && any(c("bspline", "nspline") %in% unlist(sets)))
        stop("bspline/nspline require the group penalty")
}

.spatial_grid <- function(sets, betas) {
    if (!.spatial_named(sets)) stop("feature_sets must be a nonempty, uniquely named list")
    for (types in sets) {
        if (!is.character(types) || !length(types)) stop("each feature set must name its types")
        .maxent_check_feature_types(types)
    }
    if (!.spatial_numeric(betas) || any(betas <= 0)) stop("betas must be finite and positive")
    expand.grid(feature_set = names(sets), beta = unique(betas),
                KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
}

.spatial_tune <- function(train, grid, evaluate) {
    # One score per territory, not per event: a densely sampled block must
    # not dominate the choice. NA disqualifies a candidate, not a territory.
    scores <- matrix(NA_real_, nrow = length(train), ncol = nrow(grid))
    for (i in seq_along(train)) {
        for (j in seq_len(nrow(grid))) {
            res <- evaluate(train[-i], train[i], j)
            scores[i, j] <- res$scores$test_loglik_mean
        }
    }
    grid$n_converged <- colSums(!is.na(scores))
    grid$n_inner <- length(train)
    grid$inner_loglik_mean <- colMeans(scores)
    grid
}

.spatial_log_mass <- function(x) {
    centered <- x - max(x)
    centered - log(sum(exp(centered)))
}

.spatial_evaluate <- function(env, events, train, test, types, beta, bias,
                              optimizer, penalty, n_hinges, max_iter) {
    train_idx <- match(events, train, nomatch = 0L)
    train_idx <- train_idx[train_idx > 0L] - 1L
    test_idx <- match(events, test, nomatch = 0L)
    test_idx <- test_idx[test_idx > 0L]
    x <- lapply(env, `[`, train)
    varies <- vapply(x, function(col) any(col != col[1L]), logical(1))
    x <- x[varies]
    feats <- if (length(x)) maxent_generate_features(x, types = types, n_hinges = n_hinges)

    # No varying basis in this training block: the exact model is the null.
    eta <- numeric(length(test))
    lambdas <- numeric()
    converged <- TRUE
    if (length(feats)) {
        fs <- maxent_featured_space(length(train), train_idx, feats, bias[train])
        fit <- maxent_fit(fs, beta_multiplier = beta, optimizer = optimizer,
                          penalty = penalty, max_iter = max_iter)
        converged <- isTRUE(fit$converged)
        lambdas <- stats::setNames(fit$lambdas, maxent_feature_meta_cpp(fs)$name)
        if (converged) {
            held <- do.call(cbind, lapply(env[varies], `[`, test))
            eta <- maxent_log_scores_cpp(fs, held)
            if (any(!is.finite(eta))) stop("non-finite linear predictor on held-out cells")
        }
    }
    offset <- if (is.null(bias)) numeric(length(test)) else log(bias[test])
    null <- mean(.spatial_log_mass(offset)[test_idx])
    total <- avg <- auc <- NA_real_
    if (converged) {
        mass <- .spatial_log_mass(eta + offset)
        total <- sum(mass[test_idx])
        avg <- mean(mass[test_idx])
        auc <- eval_auc(mass[test_idx], mass)$auc
    }
    scores <- data.frame(n_train_cells = length(train), n_test_cells = length(test),
                         n_train = length(train_idx), n_test = length(test_idx),
                         converged = converged, test_loglik = total, test_loglik_mean = avg,
                         null_loglik_mean = null, gain_over_null = avg - null, test_auc = auc)
    list(lambdas = lambdas, scores = scores)
}
