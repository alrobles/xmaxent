.mop_format_score <- function(raw, info_mop, space, reference, threshold_method) {
  w <- stats::setNames(as.double(info_mop$weights), info_mop$cont_names)
  structure(
    list(
      mop_dist = as.double(raw$mop_dist),
      mop_di = as.double(raw$mop_di),
      mop_aoa = as.logical(raw$mop_aoa),
      mop_rescaled = as.double(raw$mop_rescaled),
      mop_simple = as.integer(raw$mop_simple),
      n_vars_out = as.integer(raw$n_vars_out),
      vars_low = as.character(raw$vars_low),
      vars_high = as.character(raw$vars_high),
      threshold = info_mop$threshold,
      mean_cv_dist = info_mop$mean_cv_dist,
      prop = info_mop$prop,
      metric = info_mop$metric,
      shrinkage = info_mop$shrinkage,
      weights = w,
      cont_names = info_mop$cont_names,
      di_calib = info_mop$di_calib,
      folds = info_mop$folds,
      ref_min = stats::setNames(as.double(info_mop$ref_min), info_mop$cont_names),
      ref_max = stats::setNames(as.double(info_mop$ref_max), info_mop$cont_names),
      reference = reference,
      threshold_method = threshold_method,
      model = attr(info_mop, "mop_ptr", exact = TRUE),
      space = space
    ),
    class = "xmaxent_mop"
  )
}

.resolve_mop_weights <- function(space, inf, weights, lam) {
  if (is.character(weights)) {
    mode <- match.arg(weights, c("model", "equal"))
    if (mode == "equal") {
      return(numeric(0))
    }
    return(as.double(space$model_var_weights(lam)))
  }
  if (is.data.frame(weights) && all(c("variable", "importance_pct") %in% names(weights))) {
    idx <- match(inf$env_names, weights$variable)
    w <- ifelse(is.na(idx), 0, as.double(weights$importance_pct[idx]))
    return(pmax(w, 0))
  }
  if (is.numeric(weights)) {
    if (any(!is.finite(weights)) || any(weights < 0)) {
      stop("`weights` must be finite and non-negative.", call. = FALSE)
    }
    return(as.double(weights))
  }
  stop("`weights` must be 'model', 'equal', a numeric vector, or an importance data.frame.", call. = FALSE)
}

#' Extended Mobility-Oriented Parity (`xMOP`)
#'
#' Calibrates and scores an extended Mobility-Oriented Parity diagnostic that
#' extends Owens et al. (2013) with LKJ-shrunk Mahalanobis whitening,
#' model-informed variable weighting, \eqn{O(N)} partial selection, univariate
#' range diagnostics (Elith et al., 2010; Mesgaran et al., 2014), and
#' Spatial-CV calibrated Dissimilarity Index (`mop_di`) / AOA (`mop_aoa`)
#' thresholds (Meyer & Pebesma, 2021).
#'
#' @param space An `XMaxentSpace` object.
#' @param newdata Optional `data.frame`, numeric `matrix`, or named `list` of
#'   new environmental covariates. If `NULL`, scores `space` training rows.
#' @param fit Optional `xmaxent_fit` object or numeric `lambdas` vector.
#' @param prop Proportion of nearest reference points averaged in `(0, 1]`
#'   (default `0.1`, i.e., closest 10% cloud).
#' @param metric Distance metric: `"weighted_mahalanobis"` (default),
#'   `"mahalanobis"`, `"weighted"`, or `"euclidean"`.
#' @param shrinkage LKJ correlation shrinkage in `[0, 1]` (default `0.05`).
#' @param weights Variable weighting: `"model"` (default), `"equal"`, numeric
#'   vector, or an [xmaxent_importance()] `data.frame`.
#' @param folds Optional integer fold vector for Spatial-CV calibration.
#' @param coords Optional 2-column coordinate matrix/data.frame `(lon, lat)`.
#' @param lonlat Logical; whether `coords` are longitude/latitude (default `TRUE`).
#' @param k_folds Number of spatial folds when `folds` is `NULL` (default `5L`).
#' @param reference Calibration reference set: `"background"` (default) or `"presence"`.
#' @param threshold_method Threshold rule: `"quantile"` (default), `"iqr"`, or `"max_inlier"`.
#' @param threshold_prob Quantile probability for `threshold_method = "quantile"` (default `0.95`).
#' @param max_ref Maximum reference sample size (default `2000L`).
#' @param seed Random seed (default `42L`).
#' @return An S3 object of class `"xmaxent_mop"`.
#' @export
#' @examples
#' set.seed(1)
#' b1 <- seq(0, 1, length.out = 30)
#' env <- list(bio1 = b1, bio2 = b1 + rnorm(30, 0, 0.05))
#' sp <- xmaxent_space(env, 20:29, types = "linear")
#' fit <- xmaxent_fit(sp, optimizer = "newton")
#' mop <- xmaxent_mop(sp, list(bio1 = c(0.2, 0.1), bio2 = c(0.2, 0.9)), fit = fit)
#' mop$mop_aoa
xmaxent_mop <- function(
    space,
    newdata = NULL,
    fit = NULL,
    prop = 0.1,
    metric = c("weighted_mahalanobis", "mahalanobis", "weighted", "euclidean"),
    shrinkage = 0.05,
    weights = "model",
    folds = NULL,
    coords = NULL,
    lonlat = TRUE,
    k_folds = 5L,
    reference = c("background", "presence"),
    threshold_method = c("quantile", "iqr", "max_inlier"),
    threshold_prob = 0.95,
    max_ref = 2000L,
    seed = 42L) {
  metric <- match.arg(metric)
  reference <- match.arg(reference)
  threshold_method <- match.arg(threshold_method)
  inf <- space$info()
  lam <- .extract_lambdas_arg(fit, inf$num_features)
  w_vec <- .resolve_mop_weights(space, inf, weights, lam)

  folds_i <- if (is.null(folds)) integer(0) else as.integer(folds)
  if (!is.null(coords)) {
    xy <- as.matrix(coords)
    if (!is.numeric(xy) || ncol(xy) != 2L || any(!is.finite(xy))) {
      stop("`coords` must be a finite 2-column numeric matrix/data.frame.", call. = FALSE)
    }
    lon <- as.double(xy[, 1L])
    lat <- as.double(xy[, 2L])
  } else {
    lon <- numeric(0)
    lat <- numeric(0)
  }

  mop_obj <- space$build_mop(
    prop = as.double(prop),
    metric = metric,
    shrinkage = as.double(shrinkage),
    weights = w_vec,
    folds = folds_i,
    coords_lon = lon,
    coords_lat = lat,
    lonlat = isTRUE(lonlat),
    k_folds = .scalar_int(k_folds, "k_folds"),
    reference = reference,
    threshold_method = threshold_method,
    threshold_prob = as.double(threshold_prob),
    max_ref = .scalar_int(max_ref, "max_ref"),
    seed = .scalar_int(seed, "seed")
  )
  info_mop <- mop_obj$info()
  attr(info_mop, "mop_ptr") <- mop_obj
  raw <- if (is.null(newdata)) {
    space$score_self_mop(mop_obj)
  } else {
    cols <- .normalize_newdata(newdata, inf$env_names, attr(space, "factor_levels", exact = TRUE))
    mop_obj$score(cols)
  }
  .mop_format_score(raw, info_mop, space, reference, threshold_method)
}

#' @rdname xmaxent_mop
#' @param object An `"xmaxent_mop"` object from [xmaxent_mop()].
#' @param ... Unused.
#' @export
predict.xmaxent_mop <- function(object, newdata, ...) {
  if (!inherits(object, "xmaxent_mop") || is.null(object$model)) {
    stop("`object` must be a calibrated 'xmaxent_mop' object.", call. = FALSE)
  }
  inf <- object$space$info()
  cols <- .normalize_newdata(newdata, inf$env_names, attr(object$space, "factor_levels", exact = TRUE))
  info_mop <- object$model$info()
  attr(info_mop, "mop_ptr") <- object$model
  raw <- object$model$score(cols)
  .mop_format_score(raw, info_mop, object$space, object$reference, object$threshold_method)
}

#' @rdname xmaxent_mop
#' @param x An `"xmaxent_mop"` object.
#' @export
print.xmaxent_mop <- function(x, ...) {
  n <- length(x$mop_di)
  n_fin <- sum(is.finite(x$mop_di))
  n_in <- sum(x$mop_aoa, na.rm = TRUE)
  n_out_u <- sum(x$n_vars_out > 0L, na.rm = TRUE)
  cat(sprintf(
    "<xmaxent_mop> metric=%s | prop=%.2f | shrinkage=%.2f | threshold=%.4f\n",
    x$metric, x$prop, x$shrinkage, x$threshold
  ))
  cat(sprintf(
    "  scored=%d (finite=%d) | inside xMOP-AOA=%d (%.1f%%) | univariate_out=%d (%.1f%%)\n",
    n, n_fin, n_in, if (n_fin > 0L) 100 * n_in / n_fin else 0,
    n_out_u, if (n_fin > 0L) 100 * n_out_u / n_fin else 0
  ))
  invisible(x)
}

#' Stream `xMOP` Diagnostics Over a `terra::SpatRaster`
#'
#' @param space An `XMaxentSpace` object.
#' @param x A `terra::SpatRaster` or file path(s).
#' @param fit Optional `xmaxent_fit` object or numeric `lambdas`.
#' @param output Layer to write: `"mop_di"` (default), `"mop_aoa"`, `"mop_dist"`,
#'   `"mop_rescaled"`, `"mop_simple"`, or `"n_vars_out"`.
#' @param filename Optional output raster filename (default `""` for in-memory).
#' @param overwrite Logical; overwrite existing `filename` (default `TRUE`).
#' @param chunk_rows Raster rows per streaming chunk (default `256L`).
#' @param mop Optional pre-calibrated `"xmaxent_mop"` object.
#' @param ... Additional arguments passed to [xmaxent_mop()] when `mop` is `NULL`.
#' @return A single-layer `terra::SpatRaster`.
#' @examples
#' if (requireNamespace("terra", quietly = TRUE)) {
#'   r <- terra::rast(nrows = 4, ncols = 4, nlyrs = 2,
#'                    vals = c(seq(-1, 1, length.out = 16),
#'                             seq(0, 2, length.out = 16)))
#'   names(r) <- c("bio1", "bio2")
#'   env <- list(bio1 = seq(-1, 1, length.out = 20), bio2 = seq(0, 2, length.out = 20))
#'   sp <- xmaxent_space(env, 5:14, types = "linear")
#'   out <- xmaxent_mop_rast(sp, r, output = "mop_di")
#' }
#' @export
xmaxent_mop_rast <- function(
    space,
    x,
    fit = NULL,
    output = c("mop_di", "mop_aoa", "mop_dist", "mop_rescaled", "mop_simple", "n_vars_out"),
    filename = "",
    overwrite = TRUE,
    chunk_rows = 256L,
    mop = NULL,
    ...) {
  if (!requireNamespace("terra", quietly = TRUE)) {
    stop("Package `terra` is required for `xmaxent_mop_rast()`.", call. = FALSE)
  }
  output <- match.arg(output)
  cr <- .scalar_int(chunk_rows, "chunk_rows")
  if (cr < 1L) stop("`chunk_rows` must be >= 1.", call. = FALSE)

  r <- .load_raster_input(x)
  inf <- space$info()
  miss <- setdiff(inf$env_names, names(r))
  if (length(miss) > 0L) {
    stop(sprintf("Raster is missing training layer(s): %s", paste(miss, collapse = ", ")), call. = FALSE)
  }
  r_sub <- r[[inf$env_names]]
  out_r <- terra::rast(r_sub, nlyrs = 1L)
  names(out_r) <- output
  mop_cal <- if (inherits(mop, "xmaxent_mop")) mop else xmaxent_mop(space, newdata = NULL, fit = fit, ...)

  nr <- terra::nrow(r_sub)
  terra::readStart(r_sub)
  on.exit(try(terra::readStop(r_sub), silent = TRUE), add = TRUE)
  terra::writeStart(out_r, filename = filename, overwrite = isTRUE(overwrite))
  write_open <- TRUE
  on.exit(if (write_open) try(terra::writeStop(out_r), silent = TRUE), add = TRUE)

  row_cur <- 1L
  while (row_cur <= nr) {
    n_take <- min(cr, nr - row_cur + 1L)
    mat <- terra::readValues(r_sub, row = row_cur, nrows = n_take, mat = TRUE)
    sc <- stats::predict(mop_cal, mat)
    vals <- if (output == "mop_aoa") as.double(sc$mop_aoa) else as.double(sc[[output]])
    terra::writeValues(out_r, vals, row_cur, n_take)
    row_cur <- row_cur + n_take
  }
  terra::writeStop(out_r)
  write_open <- FALSE
  out_r
}

#' Unified Extrapolation Risk Synthesis (`AOA` + `xMOP` + `xMESS` + Clamping Delta)
#'
#' Combines 1-NN Area of Applicability ([xmaxent_aoa()]), `prop`-cloud `xMOP`
#' ([xmaxent_mop()]), model-weighted `xMESS` ([xmaxent_mess()]), and clamped vs.
#' unclamped prediction divergence into a single actionable `risk_class` table.
#'
#' @param space An `XMaxentSpace` object.
#' @param newdata `data.frame`, numeric `matrix`, or named `list` of covariates.
#' @param fit Optional `xmaxent_fit` object or numeric `lambdas`.
#' @param type Prediction scale: `"cloglog"` (default), `"link"`, `"raw"`, or `"logistic"`.
#' @param prevalence Prior species prevalence in `(0, 1)` when `type = "logistic"`.
#' @param aoa Optional pre-calibrated `"xmaxent_aoa"` object.
#' @param mop Optional pre-calibrated `"xmaxent_mop"` object.
#' @param prop Proportion of nearest reference points for `xMOP` (default `0.1`).
#' @param metric Distance metric for `xMOP` (default `"weighted_mahalanobis"`).
#' @param clamp_tol Absolute prediction difference threshold flagging
#'   `"borderline_clamped"` (default `0.05`).
#' @return A `data.frame` of class `c("xmaxent_extrapolation", "data.frame")`.
#' @export
#' @examples
#' env <- list(bio1 = seq(0, 1, length.out = 30), bio2 = seq(0, 1, length.out = 30))
#' sp <- xmaxent_space(env, 20:29, types = "linear")
#' fit <- xmaxent_fit(sp, optimizer = "newton")
#' ex <- xmaxent_extrapolation(sp, list(bio1 = c(0.5, 2.0), bio2 = c(0.5, 2.0)), fit = fit)
#' ex$risk_class
xmaxent_extrapolation <- function(
    space,
    newdata,
    fit = NULL,
    type = c("cloglog", "link", "raw", "logistic"),
    prevalence = 0.5,
    aoa = NULL,
    mop = NULL,
    prop = 0.1,
    metric = "weighted_mahalanobis",
    clamp_tol = 0.05) {
  type <- match.arg(type)
  inf <- space$info()
  cols <- .normalize_newdata(newdata, inf$env_names, attr(space, "factor_levels", exact = TRUE))

  aoa_sc <- if (inherits(aoa, "xmaxent_aoa")) {
    stats::predict(aoa, cols)
  } else {
    xmaxent_aoa(space, cols, fit = fit)
  }
  mop_sc <- if (inherits(mop, "xmaxent_mop")) {
    stats::predict(mop, cols)
  } else {
    xmaxent_mop(space, cols, fit = fit, prop = prop, metric = metric)
  }
  mess_sc <- xmaxent_mess(space, cols, fit = fit, weights = "model")
  pred_cl <- xmaxent_predict(space, cols, fit = fit, type = type, prevalence = prevalence, clamp = TRUE)
  u_un <- xmaxent_uncertainty(space, cols, fit = fit, type = type, prevalence = prevalence, clamp = FALSE)
  pred_un <- u_un$fit
  delta <- pred_cl - pred_un

  lvls <- c("safe", "borderline_clamped", "outlier_island", "diffuse_edge", "extrapolated_unsafe")
  n <- length(pred_cl)
  rc <- rep(NA_character_, n)
  fin <- is.finite(aoa_sc$di) & is.finite(mop_sc$mop_di)
  for (i in which(fin)) {
    in_a <- isTRUE(aoa_sc$aoa[i])
    in_m <- isTRUE(mop_sc$mop_aoa[i])
    if (!in_a && !in_m) {
      rc[i] <- "extrapolated_unsafe"
    } else if (in_a && !in_m) {
      rc[i] <- "diffuse_edge"
    } else if (!in_a && in_m) {
      rc[i] <- "outlier_island"
    } else if (mess_sc$n_out[i] > 0L || (is.finite(delta[i]) && abs(delta[i]) > clamp_tol)) {
      rc[i] <- "borderline_clamped"
    } else {
      rc[i] <- "safe"
    }
  }

  out <- data.frame(
    risk_class = factor(rc, levels = lvls),
    pred_clamped = pred_cl,
    pred_unclamped = pred_un,
    clamp_delta = delta,
    se_pred = u_un$se,
    ci_lower = u_un$lower,
    ci_upper = u_un$upper,
    ci_width = u_un$ci_width,
    leverage = u_un$leverage,
    aoa = aoa_sc$aoa,
    di = aoa_sc$di,
    lpd = aoa_sc$lpd,
    nt1 = aoa_sc$nt1,
    nt2 = aoa_sc$nt2,
    regime = aoa_sc$regime,
    mop_aoa = mop_sc$mop_aoa,
    mop_di = mop_sc$mop_di,
    mop_rescaled = mop_sc$mop_rescaled,
    n_vars_out = mop_sc$n_vars_out,
    vars_low = mop_sc$vars_low,
    vars_high = mop_sc$vars_high,
    mess = mess_sc$mess,
    mess_equal = mess_sc$mess_equal,
    mod_variable = mess_sc$mod_variable,
    stringsAsFactors = FALSE
  )
  class(out) <- c("xmaxent_extrapolation", "data.frame")
  out
}
