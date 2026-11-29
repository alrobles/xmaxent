#' Profile the Unpenalized Event Log Likelihood of an Active Coefficient
#'
#' Fix one feature coefficient and reoptimize the other active coefficients
#' at every grid point. Inactive coefficients stay zero. This profiles the
#' relaxed model on the selected basis, not the penalized objective.
#'
#' @param featured_space The space used for the refit; its state is not changed.
#' @param refit A converged, full-rank \code{\link{maxent_refit}} from that
#'   space. Separated or sign-constrained active fits are not supported.
#' @param feature Name of one active feature (not the underlying variable).
#' @param grid Finite candidate values; the MLE is always included. Defaults
#'   to 25 points spanning three local standard errors on either side.
#' @return A list with \code{feature}, \code{estimate}, \code{se},
#'   \code{curvature} (second derivative of the profile at the MLE) and
#'   \code{table} with \code{value}, \code{loglik}, \code{relative}
#'   (log likelihood minus its maximum), and \code{converged}. Failed
#'   nuisance fits have NA scores.
#' @details Uses a dense copy of the active feature columns and the exact
#'   conditional event likelihood, including exposure weights and repeated
#'   records. With observed information \eqn{I}, the profile curvature is
#'   \eqn{-1/(I^{-1})_{jj}}, not \eqn{-I_{jj}} in general. This is local
#'   inference conditional on the chosen active set, not a correction for
#'   feature selection or spatial dependence.
#' @export
maxent_profile <- function(featured_space, refit, feature, grid = NULL) {
    .check_profile_refit(featured_space, refit)
    active <- refit$active
    meta <- maxent_feature_meta_cpp(featured_space)[active + 1L, , drop = FALSE]
    if (any(meta$sign_constraint != 0)) stop("cannot profile sign-constrained active features")
    j <- which(meta$name %in% feature)
    if (!is.character(feature) || length(feature) != 1L || length(j) != 1L)
        stop("feature must name one active coefficient")

    d <- maxent_profile_data_cpp(featured_space, active)
    mle <- refit$lambdas[active + 1L]
    objective <- .profile_objective(d, mle, refit)
    se <- sqrt(refit$vcov[j, j])
    if (is.null(grid)) grid <- mle[j] + se * seq(-3, 3, length.out = 25L)
    if (!.spatial_numeric(grid)) stop("grid must be finite numeric values")
    grid <- sort(unique(c(mle[j], grid)))
    rel <- vapply(grid, .profile_point, numeric(1), j = j, mle = mle, objective = objective,
                  n = refit$nobs)
    tab <- data.frame(value = grid, loglik = refit$loglik + rel, relative = rel,
                      converged = is.finite(rel))
    if (any(!tab$converged)) warning("some nuisance fits failed; see table$converged", call. = FALSE)
    list(feature = feature, estimate = mle[j], se = se, curvature = -1 / se^2, table = tab)
}

.check_profile_refit <- function(featured_space, refit) {
    if (!isTRUE(attr(refit, "refit")) || !isTRUE(refit$converged) ||
        !identical(refit$separation_suspected, FALSE))
        stop("a converged, non-separated unpenalized maxent_refit is required")
    if (!length(refit$active) || refit$rank != length(refit$active))
        stop("profile requires a nonempty, full-rank active set")
    if (!identical(refit$experiment_key, maxent_experiment_key_cpp(featured_space)))
        stop("refit and featured_space must describe the same experiment")
}

.profile_objective <- function(d, mle, refit) {
    X <- d$design
    events <- d$events + 1L
    eta <- drop(X %*% mle) + log(d$weight)
    centered <- eta - max(eta)
    logp <- centered - log(sum(exp(centered)))
    obs <- colMeans(X[events, , drop = FALSE])
    n <- length(events)
    p <- exp(logp)
    # The experiment key alone does not identify the feature transformations.
    info <- n * crossprod(sweep(X, 2L, drop(crossprod(p, X)), "-") * sqrt(p))
    if (!isTRUE(all.equal(info, refit$information, tolerance = 1e-7, check.attributes = FALSE)) ||
        !isTRUE(all.equal(sum(logp[events]), refit$loglik, tolerance = 1e-9)) ||
        max(abs(drop(crossprod(p, X)) - obs)) > 1e-6)
        stop("feature design or event distribution does not match the refit maximum")

    # Exponential tilt about the MLE; evaluation needs no mutation of the space.
    function(delta, gradient = FALSE) {
        v <- logp + drop(X %*% delta)
        shift <- max(v)
        e <- exp(v - shift)
        if (gradient) return(drop(crossprod(e / sum(e), X)) - obs)
        shift + log(sum(e)) - sum(obs * delta)
    }
}

.profile_point <- function(value, j, mle, objective, n) {
    delta <- numeric(length(mle))
    delta[j] <- value - mle[j]
    if (delta[j] == 0) return(0)
    at <- function(par, gradient) {
        delta[-j] <- par
        val <- objective(delta, gradient)
        if (gradient) val[-j] else val
    }
    if (length(mle) > 1L) {
        opt <- stats::optim(delta[-j], function(p) at(p, FALSE), function(p) at(p, TRUE),
                            method = "BFGS", control = list(reltol = 1e-13, maxit = 300L))
        if (opt$convergence != 0L || max(abs(at(opt$par, TRUE))) > 1e-6) return(NA_real_)
        delta[-j] <- opt$par
    }
    -objective(delta) * n
}
