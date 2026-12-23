.uncertainty_transform <- function(sc, info_u, type, level, prevalence) {
  z <- stats::qnorm(0.5 + 0.5 * level)
  eta <- as.double(sc$eta)
  fin <- is.finite(eta)
  n <- length(eta)
  fit_v <- rep(NA_real_, n)
  se_v <- rep(NA_real_, n)
  se_lp <- rep(NA_real_, n)
  low_v <- rep(NA_real_, n)
  high_v <- rep(NA_real_, n)

  if (any(fin)) {
    if (type == "link") {
      fit_v[fin] <- eta[fin]
      se_lp[fin] <- as.double(sc$se_link)[fin]
      se_v[fin] <- se_lp[fin]
      low_v[fin] <- fit_v[fin] - z * se_lp[fin]
      high_v[fin] <- fit_v[fin] + z * se_lp[fin]
    } else if (type == "raw") {
      lp <- eta[fin] - info_u$log_normalizer
      s <- as.double(sc$se_log_raw)[fin]
      fit_v[fin] <- exp(lp)
      se_lp[fin] <- s
      se_v[fin] <- fit_v[fin] * s
      low_v[fin] <- exp(lp - z * s)
      high_v[fin] <- exp(lp + z * s)
    } else if (type == "cloglog") {
      xi <- eta[fin] - info_u$log_normalizer + info_u$entropy
      s <- as.double(sc$se_cloglog_lp)[fin]
      p <- 1 - exp(-exp(xi))
      fit_v[fin] <- p
      se_lp[fin] <- s
      se_v[fin] <- (1 - p) * exp(xi) * s
      low_v[fin] <- 1 - exp(-exp(xi - z * s))
      high_v[fin] <- 1 - exp(-exp(xi + z * s))
    } else {
      xi <- eta[fin] - info_u$log_normalizer + info_u$entropy + stats::qlogis(prevalence)
      s <- as.double(sc$se_cloglog_lp)[fin]
      p <- stats::plogis(xi)
      fit_v[fin] <- p
      se_lp[fin] <- s
      se_v[fin] <- p * (1 - p) * s
      low_v[fin] <- stats::plogis(xi - z * s)
      high_v[fin] <- stats::plogis(xi + z * s)
    }
  }

  list(
    fit = fit_v,
    se = se_v,
    se_lp = se_lp,
    lower = low_v,
    upper = high_v,
    ci_width = high_v - low_v,
    leverage = as.double(sc$leverage)
  )
}

#' Analytical Feature-Space Epistemic Prediction Uncertainty
#'
#' Computes pointwise standard errors, monotone link-transformed confidence
#' intervals, and feature-space leverage from the active-set Fisher information
#' matrix \eqn{I_{\mathcal{A}} = m \operatorname{Cov}_q(\phi_{\mathcal{A}})}
#' and exact entropy Jacobian \eqn{\nabla_{\lambda} H = -\operatorname{Cov}_q(\phi, \ln q)}.
#'
#' @param space An `XMaxentSpace` object.
#' @param newdata Optional `data.frame`, numeric `matrix`, or named `list` of
#'   covariates. If `NULL`, returns a pre-calibrated `"xmaxent_uncertainty"`
#'   object for reuse with [stats::predict()] or [xmaxent_predict_rast()].
#' @param fit Optional `xmaxent_fit` object or numeric `lambdas` vector.
#' @param type Prediction scale: `"cloglog"` (default), `"link"`, `"raw"`, or `"logistic"`.
#' @param level Confidence level strictly in `(0, 1)` (default `0.95`).
#' @param prevalence Prior species prevalence in `(0, 1)` for `type = "logistic"` (default `0.5`).
#' @param clamp Logical; whether to clamp covariates to training bounds (default `TRUE`).
#' @param ridge Non-negative diagonal Fisher ridge for ill-conditioned active sets (default `0.0`).
#' @return An S3 object of class `"xmaxent_uncertainty"`.
#' @export
#' @examples
#' env <- list(bio1 = seq(-2, 2, length.out = 40))
#' sp <- xmaxent_space(env, 15:30, types = c("linear", "quadratic"))
#' fit <- xmaxent_fit(sp, optimizer = "newton")
#' u <- xmaxent_uncertainty(sp, list(bio1 = c(0, 3)), fit = fit, clamp = FALSE)
#' u$ci_width
xmaxent_uncertainty <- function(
    space,
    newdata = NULL,
    fit = NULL,
    type = c("cloglog", "link", "raw", "logistic"),
    level = 0.95,
    prevalence = 0.5,
    clamp = TRUE,
    ridge = 0.0) {
  type <- match.arg(type)
  if (!is.numeric(level) || length(level) != 1L || !is.finite(level) || level <= 0 || level >= 1) {
    stop("`level` must be a single number strictly in (0, 1).", call. = FALSE)
  }
  if (!is.numeric(prevalence) || length(prevalence) != 1L || !is.finite(prevalence) ||
      prevalence <= 0 || prevalence >= 1) {
    stop("`prevalence` must be a single number strictly in (0, 1).", call. = FALSE)
  }
  ridge <- .scalar_double(ridge, "ridge")
  if (ridge < 0) stop("`ridge` must be >= 0.", call. = FALSE)

  inf <- space$info()
  lam <- .extract_lambdas_arg(fit, inf$num_features)
  u_ptr <- space$build_uncertainty(lam, ridge)
  info_u <- u_ptr$info()

  res <- if (is.null(newdata)) {
    list(
      fit = numeric(0), se = numeric(0), se_lp = numeric(0),
      lower = numeric(0), upper = numeric(0), ci_width = numeric(0),
      leverage = numeric(0)
    )
  } else {
    cols <- .normalize_newdata(newdata, inf$env_names, attr(space, "factor_levels", exact = TRUE))
    sc <- u_ptr$score(cols, isTRUE(clamp))
    .uncertainty_transform(sc, info_u, type, level, prevalence)
  }

  structure(
    list(
      fit = res$fit,
      se = res$se,
      se_lp = res$se_lp,
      lower = res$lower,
      upper = res$upper,
      ci_width = res$ci_width,
      leverage = res$leverage,
      eff_rank = info_u$eff_rank,
      nobs = info_u$nobs,
      active_indices = info_u$active_indices,
      eigenvalues = info_u$eigenvalues,
      log_normalizer = info_u$log_normalizer,
      entropy = info_u$entropy,
      level = level,
      prevalence = prevalence,
      type = type,
      clamp = isTRUE(clamp),
      ridge = ridge,
      model = u_ptr,
      space = space
    ),
    class = "xmaxent_uncertainty"
  )
}

#' @rdname xmaxent_uncertainty
#' @param object An `"xmaxent_uncertainty"` object from [xmaxent_uncertainty()].
#' @param ... Unused.
#' @export
predict.xmaxent_uncertainty <- function(
    object,
    newdata,
    type = object$type,
    level = object$level,
    prevalence = object$prevalence,
    clamp = object$clamp,
    ...) {
  if (!inherits(object, "xmaxent_uncertainty") || is.null(object$model)) {
    stop("`object` must be a calibrated 'xmaxent_uncertainty' object.", call. = FALSE)
  }
  type <- match.arg(type, c("cloglog", "link", "raw", "logistic"))
  inf <- object$space$info()
  cols <- .normalize_newdata(newdata, inf$env_names, attr(object$space, "factor_levels", exact = TRUE))
  info_u <- object$model$info()
  sc <- object$model$score(cols, isTRUE(clamp))
  res <- .uncertainty_transform(sc, info_u, type, level, prevalence)
  out <- object
  out$fit <- res$fit
  out$se <- res$se
  out$se_lp <- res$se_lp
  out$lower <- res$lower
  out$upper <- res$upper
  out$ci_width <- res$ci_width
  out$leverage <- res$leverage
  out$type <- type
  out$level <- level
  out$prevalence <- prevalence
  out$clamp <- isTRUE(clamp)
  out
}

#' @rdname xmaxent_uncertainty
#' @param x An `"xmaxent_uncertainty"` object.
#' @export
print.xmaxent_uncertainty <- function(x, ...) {
  n <- length(x$fit)
  cat(sprintf(
    "<xmaxent_uncertainty> type=%s | level=%.2f | clamp=%s | eff_rank=%d (m=%d)\n",
    x$type, x$level, as.character(x$clamp), x$eff_rank, x$nobs
  ))
  if (n > 0L) {
    fin <- is.finite(x$se)
    cat(sprintf(
      "  scored=%d | median se=%.4f | median ci_width=%.4f | median leverage=%.3f\n",
      n, stats::median(x$se[fin]), stats::median(x$ci_width[fin]), stats::median(x$leverage[fin])
    ))
  }
  invisible(x)
}
