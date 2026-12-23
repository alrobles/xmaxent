#' Exact Multinomial Log-Likelihood of an `XMaxentSpace`
#'
#' @param space An `XMaxentSpace` object.
#' @return Numeric scalar log-likelihood at the occurrence presences.
#' @export
#' @examples
#' sp <- xmaxent_space(list(x = seq(0, 1, length.out = 20)), 15:19, types = "linear")
#' xmaxent_loglik(sp)
xmaxent_loglik <- function(space) {
  space$loglik()
}

#' @importFrom stats logLik nobs
#' @export
#' @method logLik xmaxent_fit
logLik.xmaxent_fit <- function(object, ...) {
  structure(object$loglik, df = object$df, nobs = object$nobs, class = "logLik")
}

#' @export
#' @method nobs xmaxent_fit
nobs.xmaxent_fit <- function(object, ...) {
  object$nobs
}

#' Relaxed (Unpenalized) MLE Refit on the Active Support
#'
#' @param space An `XMaxentSpace` object.
#' @param fit An `xmaxent_fit` object (or numeric vector of `lambdas`).
#' @param max_iter Maximum Newton iterations (default `200L`).
#' @return Named list (`loglik`, `nobs`, `df`, `converged`, `separation_suspected`,
#'   `separation_type`, `lambdas`, `se`).
#' @export
#' @examples
#' env <- list(x = seq(0, 1, length.out = 40), z = sin(seq(0, 3, length.out = 40)))
#' sp <- xmaxent_space(env, 25:34, types = "linear")
#' fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.5)
#' xmaxent_refit(sp, fit)$df
xmaxent_refit <- function(space, fit, max_iter = 200L) {
  lam <- if (inherits(fit, "xmaxent_fit") || (is.list(fit) && !is.null(fit$lambdas))) {
    as.double(fit$lambdas)
  } else {
    as.double(fit)
  }
  inf <- space$info()
  res <- space$relaxed_refit(lam, .scalar_int(max_iter, "max_iter"))
  k <- length(res$active)
  act_nms <- if (k > 0L) inf$feature_names[res$active + 1L] else character(0)
  res$information <- if (k > 0L && length(res$information) == k * k) {
    matrix(res$information, nrow = k, ncol = k, dimnames = list(act_nms, act_nms))
  } else {
    matrix(numeric(0), 0L, 0L)
  }
  res$vcov <- if (k > 0L && length(res$vcov) == k * k) {
    matrix(res$vcov, nrow = k, ncol = k, dimnames = list(act_nms, act_nms))
  } else {
    matrix(numeric(0), 0L, 0L)
  }
  if (length(res$se) == k && k > 0L) {
    names(res$se) <- act_nms
  }
  res <- .attach_fit_ic(res, inf)
  attr(res, "refit") <- TRUE
  res
}

#' Compute Implicit Bilevel Sensitivity `d(lambda_hat)/d(beta_multiplier)`
#'
#' Evaluates the implicit function theorem derivative at a smooth
#' `pseudo_huber` (`homotopy = FALSE`) optimum, alongside smooth Fisher
#' standard errors.
#'
#' @param space An `XMaxentSpace` object.
#' @param fit A smooth `xmaxent_fit` (from `optimizer = "pseudo_huber", homotopy = FALSE`).
#' @param beta_multiplier Regularization multiplier used in `fit`.
#' @param min_deviation Minimum sample deviation floor (default `0.001`).
#' @param smoothing_eps Smoothing epsilon used in `fit`.
#' @param fixed_at_zero Optional logical vector pinning features at `0` (default `NULL`).
#' @param precondition Equilibrate feature variance scales internally (default `TRUE`).
#' @param alpha Elastic-Net mixing parameter in `(0, 1]` (default `1.0`).
#' @param reg_schedule Regularization schedule: `"uniform"` (default) or `"java"`.
#' @return Named list with `dlambda_dbeta_mult`, `smooth_se`, `smoothing_eps`.
#' @export
#' @examples
#' env <- list(x = seq(0, 1, length.out = 40))
#' sp <- xmaxent_space(env, 25:34, types = "linear")
#' fit <- xmaxent_fit(sp, optimizer = "pseudo_huber", homotopy = FALSE, polish_cd = FALSE)
#' xmaxent_bilevel_sensitivity(sp, fit, beta_multiplier = 1.0)$dlambda_dbeta_mult
xmaxent_bilevel_sensitivity <- function(
    space,
    fit,
    beta_multiplier = 1.0,
    min_deviation = 0.001,
    smoothing_eps = 1e-4,
    fixed_at_zero = NULL,
    precondition = TRUE,
    alpha = 1.0,
    reg_schedule = c("uniform", "java")) {
  reg_schedule <- match.arg(reg_schedule)
  lam <- if (is.list(fit) && !is.null(fit$lambdas)) as.double(fit$lambdas) else as.double(fit)
  J <- space$info()$num_features
  faz <- if (is.null(fixed_at_zero)) {
    logical(0)
  } else {
    if (!is.logical(fixed_at_zero) || length(fixed_at_zero) != J || anyNA(fixed_at_zero)) {
      stop("`fixed_at_zero` must be a logical vector of length num_features without NA.", call. = FALSE)
    }
    fixed_at_zero
  }
  space$bilevel_sensitivity(
    lam,
    .scalar_double(beta_multiplier, "beta_multiplier"),
    .scalar_double(min_deviation, "min_deviation"),
    .scalar_double(smoothing_eps, "smoothing_eps"),
    faz,
    .scalar_bool(precondition, "precondition"),
    .scalar_double(alpha, "alpha"),
    identical(reg_schedule, "java")
  )
}
