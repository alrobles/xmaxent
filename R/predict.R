.normalize_newdata <- function(newdata, env_names, factor_levels = NULL) {
  if (is.matrix(newdata)) {
    if (!is.numeric(newdata)) {
      stop("`newdata` matrix must be numeric.", call. = FALSE)
    }
    cn <- colnames(newdata)
    if (is.null(cn)) {
      if (ncol(newdata) != length(env_names)) {
        stop(sprintf("`newdata` has %d columns, expected %d.", ncol(newdata), length(env_names)), call. = FALSE)
      }
      out <- lapply(seq_len(ncol(newdata)), function(j) as.double(newdata[, j]))
      names(out) <- env_names
      return(out)
    }
    newdata <- as.list(as.data.frame(newdata))
  } else if (is.data.frame(newdata)) {
    newdata <- as.list(newdata)
  }
  if (!is.list(newdata) || length(newdata) == 0L) {
    stop("`newdata` must be a non-empty list, data.frame, or numeric matrix.", call. = FALSE)
  }
  nms <- names(newdata)
  if (!is.null(nms)) {
    miss <- setdiff(env_names, nms)
    if (length(miss) > 0L) {
      stop(sprintf("`newdata` is missing training variable(s): %s", paste(miss, collapse = ", ")), call. = FALSE)
    }
    newdata <- newdata[env_names]
  } else if (length(newdata) != length(env_names)) {
    stop(sprintf("`newdata` has %d columns, expected %d.", length(newdata), length(env_names)), call. = FALSE)
  }
  out <- lapply(seq_along(newdata), function(j) {
    col <- newdata[[j]]
    nm <- env_names[j]
    if (!is.null(factor_levels) && !is.null(factor_levels[[nm]]) &&
        (is.factor(col) || is.character(col))) {
      return(as.double(match(as.character(col), factor_levels[[nm]])))
    }
    if (!is.numeric(col) || is.factor(col) || is.list(col) || !is.null(dim(col))) {
      stop(sprintf("`newdata` column '%s' must be a plain numeric vector.", nm), call. = FALSE)
    }
    as.double(col)
  })
  names(out) <- env_names
  out
}

.extract_lambdas_arg <- function(fit, J) {
  if (is.null(fit)) {
    return(numeric(0))
  }
  lam <- if (is.list(fit) && !is.null(fit$lambdas)) fit$lambdas else fit
  if (!is.numeric(lam) || length(lam) != J || anyNA(lam) || !all(is.finite(lam))) {
    stop(sprintf("`fit` lambdas must be a finite numeric vector of length %d.", J), call. = FALSE)
  }
  as.double(lam)
}

#' Predict with a Fitted `xmaxent` Model on New Environmental Data
#'
#' Evaluates the trained feature transformations (with standard `[0, 1]` clamping
#' outside training bounds) and returns calibrated point-wise linear-predictor
#' (`"link"`), Gibbs (`"raw"`), `"cloglog"`, or `"logistic"` predictions.
#'
#' @param space An `XMaxentSpace` object.
#' @param newdata `data.frame`, numeric `matrix`, or named `list` of covariates.
#' @param fit Optional `xmaxent_fit` object or numeric `lambdas` vector. If `NULL`,
#'   uses the lambdas currently stored on `space`.
#' @param type Prediction scale: `"link"` (default), `"raw"`, `"cloglog"`, or `"logistic"`.
#' @param prevalence Prior species prevalence in `(0, 1)` used when
#'   `type = "logistic"` (default `0.5`).
#' @param aoa Optional pre-calibrated `"xmaxent_aoa"` object from [xmaxent_aoa()].
#' @param mask_aoa Logical; if `TRUE`, sets predictions outside the Area of
#'   Applicability (`!aoa`) to `NA_real_` (default `FALSE`).
#' @param clamp Logical; if `TRUE` (default), clamps covariates to training
#'   bounds before feature evaluation. When `FALSE`, linear, quadratic, product,
#'   hinge, and natural-spline features extrapolate continuously beyond training bounds.
#' @param se.fit Logical; if `TRUE`, returns a `data.frame` with `fit`, `se`,
#'   `se_lp`, `lower`, `upper`, `ci_width`, and `leverage` via [xmaxent_uncertainty()].
#' @param interval Interval type: `"none"` (default) or `"confidence"`.
#' @param level Confidence level strictly in `(0, 1)` when `se.fit = TRUE` or
#'   `interval = "confidence"` (default `0.95`).
#' @return Numeric vector of length `nrow(newdata)` when `se.fit = FALSE` and
#'   `interval = "none"`, or a `data.frame` with uncertainty columns otherwise.
#' @export
#' @examples
#' env <- list(bio1 = seq(0, 1, length.out = 30))
#' sp <- xmaxent_space(env, 20:29, types = c("linear", "quadratic"))
#' fit <- xmaxent_fit(sp, optimizer = "newton")
#' p <- xmaxent_predict(sp, list(bio1 = c(0.1, 0.5, 0.9)), fit = fit, type = "cloglog")
#' length(p)
xmaxent_predict <- function(
    space,
    newdata,
    fit = NULL,
    type = c("link", "raw", "cloglog", "logistic"),
    prevalence = 0.5,
    aoa = NULL,
    mask_aoa = FALSE,
    clamp = TRUE,
    se.fit = FALSE,
    interval = c("none", "confidence"),
    level = 0.95) {
  type <- match.arg(type)
  interval <- match.arg(interval)
  if (!is.numeric(prevalence) || length(prevalence) != 1L || !is.finite(prevalence) ||
      prevalence <= 0 || prevalence >= 1) {
    stop("`prevalence` must be a single number strictly in (0, 1).", call. = FALSE)
  }
  inf <- space$info()
  cols <- .normalize_newdata(newdata, inf$env_names, attr(space, "factor_levels", exact = TRUE))
  if (isTRUE(se.fit) || interval == "confidence") {
    u <- xmaxent_uncertainty(
      space, cols, fit = fit, type = type, level = level,
      prevalence = prevalence, clamp = isTRUE(clamp)
    )
    df <- data.frame(
      fit = u$fit,
      se = u$se,
      se_lp = u$se_lp,
      lower = u$lower,
      upper = u$upper,
      ci_width = u$ci_width,
      leverage = u$leverage,
      stringsAsFactors = FALSE
    )
    if (isTRUE(mask_aoa)) {
      aoa_sc <- if (inherits(aoa, "xmaxent_aoa")) stats::predict(aoa, cols) else xmaxent_aoa(space, cols, fit = fit)
      bad <- is.na(aoa_sc$aoa) | !aoa_sc$aoa
      df[bad, c("fit", "se", "se_lp", "lower", "upper", "ci_width")] <- NA_real_
      attr(df, "aoa") <- aoa_sc
    }
    return(df)
  }
  lam <- .extract_lambdas_arg(fit, inf$num_features)
  eta <- space$predict_link_mode(cols, lam, isTRUE(clamp))
  out <- if (type == "link") {
    eta
  } else {
    fin <- is.finite(eta)
    if (!any(fin)) {
      eta
    } else {
      if (is.list(fit) && !is.null(fit$log_normalizer) && !is.null(fit$entropy) &&
          is.finite(fit$log_normalizer) && is.finite(fit$entropy)) {
        log_norm <- fit$log_normalizer
        ent <- fit$entropy
      } else {
        cal <- space$calibration_stats(lam)
        log_norm <- cal$log_normalizer
        ent <- cal$entropy
      }
      res <- rep(NA_real_, length(eta))
      if (type == "raw") {
        res[fin] <- exp(eta[fin] - log_norm)
      } else if (type == "cloglog") {
        res[fin] <- 1 - exp(-exp(eta[fin] - log_norm + ent))
      } else {
        res[fin] <- stats::plogis(eta[fin] - log_norm + ent + stats::qlogis(prevalence))
      }
      res
    }
  }
  if (isTRUE(mask_aoa)) {
    aoa_sc <- if (inherits(aoa, "xmaxent_aoa")) stats::predict(aoa, cols) else xmaxent_aoa(space, cols, fit = fit)
    out[is.na(aoa_sc$aoa) | !aoa_sc$aoa] <- NA_real_
    attr(out, "aoa") <- aoa_sc
  }
  out
}

#' Compute Held-Out Conditional IPP Log-Likelihood on Test Occurrences
#'
#' Evaluates the exact held-out inhomogeneous Poisson process (IPP) conditional
#' log-likelihood \eqn{\sum_{i \in O_{\mathrm{test}}} (\eta_i + \ln w_i) -
#' |O_{\mathrm{test}}| \ln \sum_{u \in D_{\mathrm{test}}} w_u e^{\eta_u}} on
#' spatially or temporally held-out environmental covariates.
#'
#' @param space An `XMaxentSpace` object trained on calibration data.
#' @param env_test `data.frame`, numeric `matrix`, or named `list` of test covariates.
#' @param sample_indices_test **0-based** integer indices of held-out presences in `env_test`.
#' @param fit Optional `xmaxent_fit` object or numeric `lambdas` vector.
#' @param bias_weights Optional non-negative background weights on `env_test`.
#' @return List with `loglik`, `mean_log_score`, `n_test_occ`, and `n_test_bg`.
#' @export
#' @examples
#' env <- list(bio1 = seq(0, 1, length.out = 40))
#' sp <- xmaxent_space(env, 30:39, types = "linear")
#' fit <- xmaxent_fit(sp, optimizer = "newton")
#' sc <- xmaxent_heldout_loglik(sp, env, 30:39, fit = fit)
#' is.finite(sc$mean_log_score)
xmaxent_heldout_loglik <- function(
    space,
    env_test,
    sample_indices_test,
    fit = NULL,
    bias_weights = NULL) {
  eta <- xmaxent_predict(space, env_test, fit = fit, type = "link")
  n_pts <- length(eta)
  if (!is.numeric(sample_indices_test) || length(sample_indices_test) == 0L ||
      anyNA(sample_indices_test) || !all(is.finite(sample_indices_test))) {
    stop("`sample_indices_test` must be a non-empty integer vector without NA.", call. = FALSE)
  }
  occ <- as.integer(sample_indices_test) + 1L
  if (any(occ < 1L | occ > n_pts)) {
    stop(sprintf("`sample_indices_test` must be 0-based indices in [0, %d).", n_pts), call. = FALSE)
  }
  fin <- is.finite(eta)
  if (!all(fin[occ])) {
    stop("Held-out occurrence rows contain non-finite covariates.", call. = FALSE)
  }
  log_w <- if (is.null(bias_weights)) {
    rep(0, n_pts)
  } else {
    bw <- as.double(bias_weights)
    if (length(bw) != n_pts || anyNA(bw) || !all(is.finite(bw)) || any(bw < 0)) {
      stop("`bias_weights` must have length nrow(env_test) with non-negative finite numbers.", call. = FALSE)
    }
    ifelse(bw > 0, log(bw), -Inf)
  }
  bg_keep <- fin & is.finite(log_w)
  if (!any(bg_keep) || !all(is.finite(log_w[occ]))) {
    stop("Test background/occurrences have zero effective support.", call. = FALSE)
  }
  lp_bg <- eta[bg_keep] + log_w[bg_keep]
  m_bg <- max(lp_bg)
  log_z <- m_bg + log(sum(exp(lp_bg - m_bg)))
  m_occ <- length(occ)
  ll <- sum(eta[occ] + log_w[occ]) - m_occ * log_z
  list(
    loglik = ll,
    mean_log_score = ll / m_occ,
    n_test_occ = m_occ,
    n_test_bg = sum(bg_keep)
  )
}
