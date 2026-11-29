# Regularization path over a beta-multiplier grid with warm starts and
# information-criterion selection.


#' Fit a Regularization Path of MaxEnt Models
#'
#' Fits a sequence of penalized MaxEnt models over a grid of
#' \code{beta_multiplier} values, warm-starting each fit from the previous
#' solution (strong to weak regularization), and selects a beta by an
#' information criterion.
#'
#' @details
#' Two flavors:
#' \itemize{
#'   \item \code{type = "penalized"}: the fitted log-likelihood at each
#'         beta with \code{df} = number of non-zero lambdas (the lasso
#'         degrees-of-freedom estimate; Zou, Hastie & Tibshirani 2007).
#'   \item \code{type = "relaxed"}: each penalized fit is followed by an
#'         unpenalized refit on its active set (\code{\link{maxent_refit}};
#'         the "relaxed lasso" of Meinshausen 2007), and \code{df} is the
#'         numerical rank of the refit information matrix.  Rows whose
#'         refit suspects separation (presences on the boundary of the
#'         background feature hull) are excluded from selection.
#' }
#' \code{AICc} is the default criterion because the number of presences
#' is typically small.  All models must come from the same background
#' points and presences -- the loglik is the discrete-background
#' multinomial log-likelihood, so paths across different backgrounds are
#' invalid.
#'
#' The warm start begins from zero lambdas, so results do not depend on
#' the featured space's prior state.
#'
#' @param featured_space External pointer to a FeaturedSpace.
#' @param betas          Positive numeric vector of beta multipliers;
#'   internally sorted descending (strong to weak regularization).
#' @param optimizer      Optimizer backend: \code{"newton"} (default),
#'   \code{"owlqn"}, or \code{"sequential"}.
#' @param type           \code{"relaxed"} (default) or \code{"penalized"}.
#' @param criterion      Selection criterion: \code{"AICc"} (default),
#'   \code{"AIC"}, or \code{"BIC"}.
#' @param max_iter       Max iterations per fit (default 500).
#' @param ...            Further backend options forwarded to
#'   \code{\link{maxent_fit}}.
#' @return An \code{xmaxent_path} object: a list with \code{table}
#'   (data.frame of beta, df, nnz, loglik, AIC, AICc, BIC, converged,
#'   separation_suspected, n_warnings), \code{fits} (penalized
#'   \code{xmaxent_fit} objects), \code{refits} (relaxed refits or
#'   \code{NULL}), \code{type}, \code{criterion}, \code{optimizer},
#'   \code{nobs}, \code{selected} (row index or \code{NA}), and
#'   \code{status}: \code{"model"} when an informative row wins,
#'   \code{"null"} when the intercept-only row (\code{df == 0}) is
#'   selected, \code{"none"} when no row is eligible.
#'
#'   The intercept-only model is a legitimate candidate: a no-signal
#'   answer is scientifically meaningful and can be selected.  When it
#'   wins only because every informative model failed the convergence or
#'   separation checks, a warning still distinguishes that diagnostic
#'   case from a genuine null result.
#' @export
#' @examples
#' # A small synthetic path: 30 presences out of 300 points, two variables,
#' # linear and quadratic features, four beta values.
#' set.seed(1)
#' env <- list(bio1 = rnorm(300), bio12 = rnorm(300))
#' env$bio1[271:300] <- env$bio1[271:300] + 1.5
#' feats <- maxent_generate_features(env, types = c("linear", "quadratic"))
#' fs <- maxent_featured_space(300L, 270:299, feats)
#' path <- maxent_path(fs, betas = c(4, 1, 0.25, 0.0625), type = "penalized")
#' path
#' best <- maxent_path_select(path, fs)
#'
#' \donttest{
#' # Real data: Abeillia abeillei, background = all non-NA raster cells,
#' # linear + quadratic + hinge features; four betas keep this quick.
#' library(terra)
#' r <- unwrap(readRDS(system.file("extdata", "stack_1_12_crop.rds",
#'                                 package = "xmaxent")))
#' data(example_occ_df)
#' vals  <- values(r)
#' keep  <- complete.cases(vals)
#' V     <- vals[keep, , drop = FALSE]
#' cells <- cellFromXY(r, cbind(example_occ_df$long, example_occ_df$lat))
#' occ   <- unique(na.omit(match(cells, which(keep)))) - 1L
#'
#' feats <- maxent_generate_features(
#'     list(bio1WH = V[, 1], bio12WH = V[, 2]),
#'     types = c("linear", "quadratic", "hinge"), n_hinges = 8L)
#' fs <- maxent_featured_space(as.integer(nrow(V)),
#'                             as.integer(occ), feats)
#' path <- maxent_path(fs, betas = 2^seq(3, -3, by = -2),
#'                     optimizer = "newton", type = "relaxed")
#' path
#' best <- maxent_path_select(path, fs)
#' }
maxent_path <- function(featured_space,
                        betas     = 2^seq(3, -3, by = -0.5),
                        optimizer = c("newton", "owlqn", "sequential"),
                        type      = c("relaxed", "penalized"),
                        criterion = c("AICc", "AIC", "BIC"),
                        max_iter  = 500L,
                        ...) {
    optimizer <- match.arg(optimizer)
    type      <- match.arg(type)
    criterion <- match.arg(criterion)
    stopifnot(is.numeric(betas), length(betas) > 0, all(betas > 0))
    betas <- sort(unique(as.numeric(betas)), decreasing = TRUE)

    n_feat <- maxent_featured_space_info(featured_space)$num_features
    maxent_set_lambdas(featured_space, rep(0, n_feat))

    fits   <- vector("list", length(betas))
    refits <- if (type == "relaxed") vector("list", length(betas)) else NULL
    rows <- vector("list", length(betas))

    for (k in seq_along(betas)) {
        fit <- maxent_fit(featured_space,
                          optimizer = optimizer,
                          beta_multiplier = betas[k],
                          max_iter = max_iter, ...)
        fits[[k]] <- fit

        loglik <- fit$loglik
        df     <- fit$df
        sep    <- FALSE
        stype  <- "none"
        conv   <- isTRUE(fit$converged)
        nwarn  <- 0L

        if (type == "relaxed") {
            if (sum(fit$lambdas != 0) == 0L) {
                # empty active set: the (bias-weighted) uniform model;
                # lambdas are already all zero on the space.
                loglik <- maxent_loglik(featured_space)
                df <- 0L
                # refits[[k]] stays NULL; assigning NULL would drop the
                # element and misalign refits with the table rows
            } else {
                lam_pen <- fit$lambdas
                warns <- character(0)
                r <- withCallingHandlers(
                    maxent_refit(featured_space, fit,
                                 max_iter = max_iter,
                                 gradient_tolerance = 1e-6),
                    warning = function(w) {
                        warns <<- c(warns, conditionMessage(w))
                        invokeRestart("muffleWarning")
                    })
                nwarn <- length(warns)
                refits[[k]] <- r
                loglik <- r$loglik
                df     <- r$rank
                sep    <- isTRUE(r$separation_suspected)
                stype  <- if (sep) r$separation_type else "none"
                conv   <- conv && isTRUE(r$converged)
                maxent_set_lambdas(featured_space, lam_pen)
            }
        }

        rows[[k]] <- data.frame(
            beta = betas[k], df = df, nnz = sum(fit$lambdas != 0),
            loglik = loglik, converged = conv,
            separation_suspected = sep, separation_type = stype,
            n_warnings = nwarn)
    }

    tab <- do.call(rbind, rows)
    n <- fit$nobs
    tab$AIC  <- -2 * tab$loglik + 2 * tab$df
    tab$BIC  <- -2 * tab$loglik + log(n) * tab$df
    tab$AICc <- tab$AIC + ifelse(n - tab$df - 1 > 0,
                               2 * tab$df * (tab$df + 1) / (n - tab$df - 1),
                               NA_real_)

    # A row with df == 0 is the intercept-only (bias-weighted uniform)
    # model.  It is a legitimate candidate — "no environmental signal" is
    # a meaningful answer — and can be selected.  `status` distinguishes
    # an informative winner ("model"), the null winner ("null"), and the
    # case where no row is usable at all ("none").
    eligible <- which(tab$converged & !tab$separation_suspected &
                      !is.na(tab[[criterion]]))
    selected <- NA_integer_
    status   <- "none"
    if (length(eligible)) {
        selected <- eligible[which.min(tab[[criterion]][eligible])]
        status   <- if (tab$df[selected] == 0L) "null" else "model"
    }
    if (status == "null" && !any(tab$df[eligible] > 0L)) {
        warning("only the intercept-only model (df = 0) is eligible on this ",
                "path: every informative model failed the convergence or ",
                "separation checks; the fitted features have no usable ",
                "maximum-likelihood solution on this data.", call. = FALSE)
    } else if (status == "none") {
        warning("no eligible model on the path (all rows failed ",
                "convergence / separation / criterion checks); ",
                "selected = NA", call. = FALSE)
    }

    structure(
        list(table = tab, fits = fits, refits = refits, type = type,
             criterion = criterion, optimizer = optimizer,
             nobs = n, selected = selected, status = status),
        class = "xmaxent_path")
}


#' @export
#' @method print xmaxent_path
print.xmaxent_path <- function(x, ...) {
    cat(sprintf("maxent_path: type=%s criterion=%s optimizer=%s nobs=%d\n",
                x$type, x$criterion, x$optimizer, x$nobs))
    print(x$table)
    if (is.na(x$selected)) {
        cat("selected: NA (no eligible model)\n")
    } else {
        cat(sprintf("selected: beta = %g (row %d, %s)\n",
                    x$table$beta[x$selected], x$selected, x$status))
    }
    invisible(x)
}


#' Select a Model From a Regularization Path
#'
#' Applies the lambdas of a path row (the selected beta by default) to the
#' featured space and returns the corresponding fit object.
#'
#' @details
#' Mutates the featured space: its lambdas become those of the chosen
#' row -- the relaxed refit's lambdas for \code{type = "relaxed"} paths,
#' or the penalized fit's lambdas for \code{type = "penalized"}.
#'
#' @param path           An \code{xmaxent_path} object.
#' @param featured_space The FeaturedSpace the path was fit on.
#' @param beta           \code{NULL} (default) selects the path's selected
#'   row; otherwise the row whose \code{beta} equals this value.
#' @return The \code{xmaxent_fit} (or refit) object of the chosen row.
#' @export
#' @examples
#' \dontrun{
#' best <- maxent_path_select(path, fs)
#' }
maxent_path_select <- function(path, featured_space, beta = NULL) {
    stopifnot(inherits(path, "xmaxent_path"))
    row <- if (is.null(beta)) {
        path$selected
    } else {
        m <- which(path$table$beta == beta)
        if (!length(m)) stop("no path row with beta = ", beta)
        m[1L]
    }
    if (is.na(row)) stop("path has no selected model")
    fit <- if (path$type == "relaxed") path$refits[[row]]
           else path$fits[[row]]
    if (is.null(fit)) {
        # empty active set: uniform model, lambdas all zero
        maxent_set_lambdas(featured_space, rep(0, length(path$fits[[row]]$lambdas)))
        return(path$fits[[row]])
    }
    maxent_set_lambdas(featured_space, fit$lambdas)
    fit
}
