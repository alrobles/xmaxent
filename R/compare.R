.attach_fit_ic <- function(res, inf) {
  ll <- res$loglik
  df <- as.integer(res$df)
  nobs <- as.integer(res$nobs)
  aic <- -2 * ll + 2 * df
  bic <- -2 * ll + log(max(nobs, 1L)) * df
  aicc <- if (isTRUE(nobs - df - 1L > 0L)) {
    aic + 2 * df * (df + 1) / (nobs - df - 1L)
  } else {
    NA_real_
  }
  res$experiment_key <- inf$experiment_key
  res$AIC <- aic
  res$AICc <- aicc
  res$BIC <- bic
  class(res) <- c("xmaxent_fit", "list")
  res
}

#' Construct the Intercept / Exposure-Only Null Fit (`df = 0`)
#'
#' @param space An `XMaxentSpace` object.
#' @return An `xmaxent_fit` object representing the `df = 0` null model.
#' @export
#' @examples
#' env <- list(x = seq(0, 1, length.out = 30))
#' sp <- xmaxent_space(env, 20:29, types = "linear")
#' nf <- xmaxent_null_fit(sp)
#' nf$df
xmaxent_null_fit <- function(space) {
  inf <- space$info()
  cal <- space$calibration_stats(rep(0, inf$num_features))
  res <- list(
    optimizer = "null",
    loss = -inf$null_loglik,
    unpenalized_loss = -inf$null_loglik,
    penalty = 0,
    entropy = cal$entropy,
    log_normalizer = cal$log_normalizer,
    loglik = inf$null_loglik,
    nobs = inf$num_samples,
    df = 0L,
    iterations = 0L,
    converged = TRUE,
    lambdas = rep(0, inf$num_features)
  )
  .attach_fit_ic(res, inf)
}

#' Compare `xmaxent_fit` Models Under Information Criteria
#'
#' Enforces matching `experiment_key` across all candidate fits (refusing
#' cross-experiment comparisons) and ranks models by `"AICc"`, `"AIC"`, or `"BIC"`.
#'
#' @param ... `xmaxent_fit` objects (or a single list of `xmaxent_fit` objects).
#' @param criterion Information criterion: `"AICc"` (default), `"AIC"`, or `"BIC"`.
#' @return A `data.frame` sorted by ascending criterion with `delta_ic` and Akaike `weight`.
#' @export
#' @examples
#' set.seed(1)
#' env <- list(x = rnorm(60), z = rnorm(60))
#' sp <- xmaxent_space(env, 40:59, types = "linear")
#' m0 <- xmaxent_null_fit(sp)
#' m1 <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.5)
#' xmaxent_compare(null = m0, lin = m1)
xmaxent_compare <- function(..., criterion = c("AICc", "AIC", "BIC")) {
  criterion <- match.arg(criterion)
  dots <- list(...)
  if (length(dots) == 1L && is.list(dots[[1L]]) && !inherits(dots[[1L]], "xmaxent_fit")) {
    dots <- dots[[1L]]
  }
  if (length(dots) == 0L) {
    stop("At least one `xmaxent_fit` object must be supplied.", call. = FALSE)
  }
  nms <- names(dots)
  if (is.null(nms)) {
    nms <- paste0("model_", seq_along(dots))
  } else {
    empty <- !nzchar(nms)
    if (any(empty)) nms[empty] <- paste0("model_", which(empty))
  }

  keys <- character(length(dots))
  rows <- vector("list", length(dots))
  for (i in seq_along(dots)) {
    fit <- dots[[i]]
    if (!inherits(fit, "xmaxent_fit") || is.null(fit$experiment_key)) {
      stop(sprintf("Argument '%s' must be an `xmaxent_fit` with `experiment_key`.", nms[i]), call. = FALSE)
    }
    keys[i] <- fit$experiment_key
    if (keys[i] != keys[1L]) {
      stop("Cannot compare fits across different experiments (experiment_key mismatch).", call. = FALSE)
    }
    rows[[i]] <- data.frame(
      model = nms[i],
      optimizer = if (!is.null(fit$optimizer)) as.character(fit$optimizer) else "refit",
      df = as.integer(fit$df),
      loglik = as.numeric(fit$loglik),
      AIC = as.numeric(fit$AIC),
      AICc = as.numeric(fit$AICc),
      BIC = as.numeric(fit$BIC),
      stringsAsFactors = FALSE
    )
  }
  tab <- do.call(rbind, rows)
  ic <- tab[[criterion]]
  ord <- order(ic, na.last = TRUE)
  tab <- tab[ord, , drop = FALSE]
  ic_ord <- tab[[criterion]]
  fin <- is.finite(ic_ord)
  tab$delta_ic <- NA_real_
  tab$weight <- NA_real_
  if (any(fin)) {
    d <- ic_ord[fin] - min(ic_ord[fin])
    w <- exp(-0.5 * d)
    tab$delta_ic[fin] <- d
    tab$weight[fin] <- w / sum(w)
  }
  rownames(tab) <- NULL
  tab
}
