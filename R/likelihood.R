# Likelihood-based model selection for xmaxent fits.
#
# Maxent fits a discrete distribution over the N background points:
# w_i = density_i / density_normalizer (density includes bias weights).
# The exact multinomial log-likelihood at the presences is
#     l = sum over sample_indices k of log w_k.
#
# Definitions (Phillips et al. 2006; Zou, Hastie & Tibshirani 2007;
# Fithian & Hastie 2013; Baker 1994):
#   penalized fit : df = number of non-zero lambdas (lasso df estimate)
#   relaxed refit : MLE with beta = 0 on A = {j : lambda_j != 0},
#                   df = numerical rank of the Hessian of -l on A.
#   AIC  = -2l + 2df ; BIC = -2l + log(n) df ;
#   AICc = AIC + 2df(df+1)/(n - df - 1)   (NA when n - df - 1 <= 0)


#' Exact Multinomial Log-Likelihood of a Fitted MaxEnt Distribution
#'
#' Returns \eqn{\ell = \sum_k \log w_{i_k}} where \eqn{w_i} is the fitted
#' probability of background point \eqn{i} (density / normalizer, including
#' bias weights) and \eqn{i_k} are the presence indices.  Computed directly
#' from the current density -- independent of the sample-expectation state.
#'
#' @param featured_space External pointer to a FeaturedSpace.
#' @return Scalar log-likelihood (\code{-Inf} if any presence weight is 0).
#' @export
#' @examples
#' \dontrun{
#' maxent_loglik(fs)
#' }
maxent_loglik <- function(featured_space) {
    maxent_log_likelihood_cpp(featured_space)
}


#' Set All Feature Lambdas on a FeaturedSpace
#'
#' Overwrites every lambda, then refreshes the linear predictor, density
#' and feature expectations.  Used to restore a space after
#' \code{\link{maxent_refit}} has mutated it.
#'
#' @param featured_space External pointer to a FeaturedSpace.
#' @param lambdas        Numeric vector of length
#'   \code{maxent_num_features(featured_space)}.
#' @return Invisibly \code{NULL}.
#' @export
#' @examples
#' \dontrun{
#' maxent_set_lambdas(fs, fit$lambdas)
#' }
maxent_set_lambdas <- function(featured_space, lambdas) {
    stopifnot(is.numeric(lambdas))
    invisible(maxent_set_lambdas_cpp(featured_space, as.numeric(lambdas)))
}


#' Log-Likelihood of an xmaxent Fit
#'
#' @param object An \code{xmaxent_fit} from \code{\link{maxent_fit}} or
#'   \code{\link{maxent_refit}}.
#' @param ...    Ignored.
#' @return A \code{logLik} object (df = non-zero lambdas for penalized
#'   fits; information-matrix rank for relaxed refits).
#' @importFrom stats logLik nobs
#' @export
#' @method logLik xmaxent_fit
logLik.xmaxent_fit <- function(object, ...) {
    structure(object$loglik, df = object$df, nobs = object$nobs,
              class = "logLik")
}

#' @export
#' @method nobs xmaxent_fit
nobs.xmaxent_fit <- function(object, ...) {
    object$nobs
}


#' Relaxed (Unpenalized) Refit of a Penalized MaxEnt Model
#'
#' Refits the model by maximum likelihood on the active set
#' \eqn{A = \{j : \lambda_j \neq 0\}} of a penalized fit -- no L1 penalty,
#' coefficients of inactive features fixed at 0 (the "relaxed lasso"
#' pattern; Fithian & Hastie 2013).  Also returns the Fisher information
#' \eqn{n \cdot \mathrm{Cov}_w(f_A)}, its numerical rank, vcov and
#' standard errors when the information is full rank.
#'
#' @details
#' WARNING: this mutates the FeaturedSpace -- afterwards its lambdas are
#' the relaxed-fit values.  Restore the penalized fit afterwards with
#' \code{maxent_set_lambdas(featured_space, fit$lambdas)}.
#'
#' The MLE of this exponential family exists iff the presence mean of the
#' active features lies in the relative interior of the convex hull of the
#' background feature vectors (Barndorff-Nielsen 1978; Albert & Anderson
#' 1984).  When presences sit on the boundary -- a separating direction --
#' \eqn{\lambda \to \infty}: the optimizer may still "converge" (the
#' gradient vanishes asymptotically) and the log-likelihood attains its
#' supremum, but coefficients and standard errors are meaningless.  The
#' refit therefore computes three diagnostics, evaluated in order and
#' reported as \code{separation_type}:
#' \itemize{
#'   \item \code{"coordinate"}: an active feature has all presences at a
#'         background extreme — an exact sufficient condition for the MLE
#'         not to exist (the unit direction is a recession direction);
#'   \item \code{"boundary"}: the fitted direction leaves a hull gap
#'         < 1e-6;
#'   \item \code{"divergent"}: a continuation refit at a 1000x tighter
#'         tolerance still moves the fitted log-density by > 0.5 — the
#'         first solution was premature convergence on a recession path
#'         (reported as \code{max_dlogw}; collinear flat directions move
#'         lambda but not the density and are not flagged).
#' }
#' \code{max_log_ratio} is informational only.
#' When flagged, \code{se} and \code{vcov} are \code{NULL};
#' \code{loglik} remains valid (it is the supremum).
#'
#' @param featured_space External pointer to the FeaturedSpace the fit
#'   was produced on.
#' @param fit            An \code{xmaxent_fit} from
#'   \code{\link{maxent_fit}}.
#' @param max_iter       Max Newton outer iterations (default 200).
#' @param gradient_tolerance Convergence tolerance on the pseudo-gradient
#'   infinity norm (default 1e-8).
#' @return An \code{xmaxent_fit} list with \code{refit = TRUE}, plus
#'   \code{se} (named by active feature index), \code{vcov}, \code{rank},
#'   \code{active} (0-based feature indices in the active set) and the
#'   separation diagnostics \code{separation_suspected},
#'   \code{boundary_gap}, \code{max_log_ratio}.  When separation is
#'   suspected \code{se} and \code{vcov} are \code{NULL}.
#' @export
#' @examples
#' \dontrun{
#' fit <- maxent_fit(fs)
#' relaxed <- maxent_refit(fs, fit)
#' maxent_set_lambdas(fs, fit$lambdas)  # restore penalized state
#' }
maxent_refit <- function(featured_space, fit,
                         max_iter = 200L, gradient_tolerance = 1e-8) {
    stopifnot(is.list(fit), !is.null(fit$lambdas))
    maxent_set_lambdas(featured_space, fit$lambdas)
    r <- maxent_refit_unpenalized_cpp(
        featured_space,
        max_iter           = as.integer(max_iter),
        gradient_tolerance = as.double(gradient_tolerance))

    na <- length(r$active)
    if (!isTRUE(r$converged)) {
        warning("relaxed refit did not converge; the MLE may not exist ",
                "-- coefficients/SEs are unreliable", call. = FALSE)
    } else if (r$rank < na) {
        warning(sprintf("rank-deficient information matrix (%d of %d); ",
                        r$rank, na),
                "standard errors set to NA", call. = FALSE)
    }
    if (isTRUE(r$separation_suspected)) {
        warning("MLE may not exist (separation detected, type = ",
                r$separation_type,
                if (!is.na(r$coordinate_feature) && r$coordinate_feature >= 0)
                    paste0(", feature ", r$coordinate_feature) else "",
                "): coefficients and standard errors are not reliable; ",
                "logLik is the supremum", call. = FALSE)
        # keep the elements (as NULL) so r$se does not partial-match
        # separation_suspected
        r["se"]   <- list(NULL)
        r["vcov"] <- list(NULL)
    } else {
        names(r$se) <- paste0("f", r$active)
    }
    # The parameter count of the relaxed model is the identifiable
    # dimension of the information matrix (rank), which can be less than
    # the number of nonzero lambdas on rank-deficient active sets.
    # logLik()/AIC()/maxent_compare() and maxent_path() must agree on it.
    r$nnz <- r$df
    r$df  <- r$rank
    r$experiment_key <- maxent_experiment_key_cpp(featured_space)
    structure(r, refit = TRUE, class = c("xmaxent_fit", "list"))
}


#' Compare MaxEnt Fits by Information Criteria
#'
#' Ranks \code{xmaxent_fit} objects by AIC and reports the full set of
#' information criteria and Akaike weights.
#'
#' @details
#' Only comparable when fitted on the same background points and
#' presences: the reported logLik is the discrete-background multinomial
#' log-likelihood, so comparisons across different backgrounds are
#' invalid.  Comparability is enforced through an experiment fingerprint
#' (support size, occurrence indices and bias weights) stored on the fit;
#' fits trained on different data are rejected.  Fits without a stored
#' fingerprint fall back to the historical same-\code{nobs} check.
#'
#' \itemize{
#'   \item AIC  = \eqn{-2\ell + 2 df}
#'   \item BIC  = \eqn{-2\ell + \log(n)\, df}
#'   \item AICc = \eqn{AIC + 2 df (df+1)/(n - df - 1)} (NA if
#'         \eqn{n - df - 1 \le 0})
#' }
#' where \eqn{df} is the number of non-zero lambdas (penalized fits) or
#' the information-matrix rank (relaxed refits), and \eqn{n} the number
#' of presences.
#'
#' @param ... Named \code{xmaxent_fit} objects, or a single named list of
#'   them.
#' @return A data.frame with columns \code{model}, \code{loglik},
#'   \code{df}, \code{nobs}, \code{AIC}, \code{AICc}, \code{BIC},
#'   \code{delta_AIC}, \code{AIC_weight}, \code{delta_BIC}, sorted by AIC.
#' @export
#' @examples
#' \dontrun{
#' maxent_compare(linear = fit_l, lq = fit_lq, full = fit_lqph)
#' }
maxent_compare <- function(...) {
    fits <- list(...)
    if (length(fits) == 1L && is.list(fits[[1L]]) &&
        is.null(fits[[1L]]$lambdas)) {
        fits <- fits[[1L]]
    }
    if (length(fits) == 0L) stop("no fits supplied")
    nms <- names(fits)
    if (is.null(nms) || any(!nzchar(nms))) {
        stop("supply named fits (model = fit)")
    }

    ll   <- vapply(fits, `[[`, numeric(1), "loglik")
    df   <- vapply(fits, `[[`, numeric(1), "df")
    nobs <- vapply(fits, `[[`, integer(1), "nobs")
    keys <- vapply(fits, function(f) {
        if (is.null(f$experiment_key)) NA_character_ else f$experiment_key
    }, character(1))
    if (anyNA(keys)) {
        # fits without a stored experiment fingerprint (older objects)
        # fall back to the sample-size check.
        if (length(unique(nobs)) != 1L) {
            stop("all fits must have the same nobs (same presences)")
        }
    } else if (length(unique(keys)) != 1L) {
        stop("fits were trained on different data (different background ",
             "support, occurrence records or bias weights): their ",
             "log-likelihoods are not comparable")
    }
    n <- nobs[1L]

    aic  <- -2 * ll + 2 * df
    bic  <- -2 * ll + log(n) * df
    aicc <- aic + ifelse(n - df - 1 > 0,
                        2 * df * (df + 1) / (n - df - 1), NA_real_)
    d_aic <- aic - min(aic)
    w    <- exp(-0.5 * d_aic)
    d_bic <- bic - min(bic)

    out <- data.frame(
        model = nms, loglik = ll, df = df, nobs = nobs,
        AIC = aic, AICc = aicc, BIC = bic,
        delta_AIC = d_aic, AIC_weight = w / sum(w), delta_BIC = d_bic,
        row.names = NULL)
    out[order(out$AIC), , drop = FALSE]
}
