.aoa_regime_levels <- function() {
  c(
    "interpolation_applicable",
    "interpolation_gap",
    "extrapolation_combinatorial_applicable",
    "extrapolation_combinatorial_outside_aoa",
    "extrapolation_univariate_applicable",
    "extrapolation_univariate_outside_aoa",
    "novel_category"
  )
}

.aoa_format_score <- function(raw, info_aoa, env_names, space, reference, threshold_method) {
  lvls <- .aoa_regime_levels()
  aoa_lgl <- as.logical(raw$aoa_int)
  rc <- as.integer(raw$regime_code)
  regime <- factor(ifelse(is.na(rc), NA_character_, lvls[rc]), levels = lvls)
  md_idx <- as.integer(raw$most_dissimilar_var)
  md_var <- ifelse(is.na(md_idx), NA_character_, env_names[md_idx])
  w <- stats::setNames(as.double(info_aoa$weights), env_names)

  tab <- data.frame(
    regime = lvls,
    count = vapply(seq_along(lvls), function(k) sum(rc == k, na.rm = TRUE), integer(1L)),
    stringsAsFactors = FALSE
  )
  n_fin <- sum(!is.na(rc))
  tab$percent <- if (n_fin > 0L) 100 * tab$count / n_fin else rep(0, nrow(tab))
  tab$applicable <- c(TRUE, FALSE, TRUE, FALSE, TRUE, FALSE, FALSE)

  structure(
    list(
      aoa = aoa_lgl,
      di = as.double(raw$di),
      lpd = as.integer(raw$lpd),
      rel_lpd = as.double(raw$rel_lpd),
      nt1 = as.double(raw$nt1),
      nt2 = as.double(raw$nt2),
      regime_code = rc,
      regime = regime,
      is_interpolation = ifelse(is.na(rc), NA, rc %in% c(1L, 2L)),
      is_extrapolation = ifelse(is.na(rc), NA, rc %in% c(3L, 4L, 5L, 6L, 7L)),
      nearest_idx = as.integer(raw$nearest_idx),
      most_dissimilar_var = md_var,
      threshold = info_aoa$threshold,
      d_bar = info_aoa$d_bar,
      max_lpd = info_aoa$max_lpd,
      mahal_ref_sq = info_aoa$mahal_ref_sq,
      di_train = info_aoa$di_train,
      weights = w,
      active_vars = env_names[info_aoa$active_vars],
      reference = reference,
      threshold_method = threshold_method,
      summary_table = tab,
      space = space,
      handle = info_aoa$handle
    ),
    class = c("xmaxent_aoa", "list")
  )
}

#' Spatially Balanced Folds via Unit-Sphere Chord or Euclidean k-Means
#'
#' Partitions coordinates into `k` spatially balanced folds without altering
#' the caller's global `.Random.seed` (matching `rclay::clay_spatial_folds()`).
#'
#' @param coords Two-column numeric matrix or `data.frame` of `(lon, lat)`
#'   or `(x, y)` coordinates.
#' @param k Integer number of folds (`>= 2L`, default `5L`).
#' @param lonlat Logical; `TRUE` (default) projects WGS84 `(lon, lat)` onto
#'   3D unit-sphere chord coordinates; `FALSE` standardizes Euclidean `(x, y)`.
#' @param seed Non-negative integer seed (default `42L`).
#' @return Integer vector of fold IDs in `1..k`.
#' @export
#' @examples
#' xy <- cbind(lon = seq(-105, -95, length.out = 30), lat = seq(15, 25, length.out = 30))
#' table(xmaxent_spatial_folds(xy, k = 3L))
xmaxent_spatial_folds <- function(coords, k = 5L, lonlat = TRUE, seed = 42L) {
  m <- as.matrix(coords)
  if (!is.numeric(m) || ncol(m) != 2L || nrow(m) < 2L || any(!is.finite(m))) {
    stop("`coords` must be a finite numeric matrix/data.frame with 2 columns.", call. = FALSE)
  }
  k_i <- .scalar_int(k, "k")
  if (k_i < 2L) stop("`k` must be >= 2.", call. = FALSE)
  s_i <- .scalar_int(seed, "seed")
  if (s_i < 0L) stop("`seed` must be >= 0.", call. = FALSE)
  ffi_spatial_folds(as.double(m[, 1L]), as.double(m[, 2L]), .scalar_bool(lonlat, "lonlat"), k_i, s_i)
}

#' Area of Applicability (AOA) & Interpolation/Extrapolation Delimitation
#'
#' Implements Meyer & Pebesma (2021) Dissimilarity Index (`DI`) and Area of
#' Applicability (`AOA`), Schumacher et al. (2024) Local Point Density (`LPD`),
#' and Mesgaran et al. (2014) univariate (`NT1`) and combinatorial (`NT2`)
#' novelty indices to formally separate applicable interpolation, interpolation
#' gaps, combinatorial extrapolation, univariate extrapolation, and novel
#' categories.
#'
#' @param space An `XMaxentSpace` object.
#' @param newdata Optional `data.frame`, numeric `matrix`, or named `list` to
#'   score. When `NULL`, scores the training rows of `space`.
#' @param fit Optional `xmaxent_fit` or numeric `lambdas` vector (defaults to
#'   the lambdas currently stored on `space`).
#' @param weights Feature weighting: `"model"` (default; analytical SD of each
#'   variable's partial linear predictor), `"equal"`, a numeric vector of
#'   length `ncol(env)`, or a `data.frame` from [xmaxent_importance()].
#' @param folds Optional integer vector of fold assignments for cross-fold `DI`
#'   calibration.
#' @param coords Optional 2-column `(lon, lat)` or `(x, y)` matrix/data.frame
#'   matching `nrow(env)` of `space` for spatial AOA folds and `buffer`.
#' @param lonlat Logical; `TRUE` (default) for WGS84 coordinates, `FALSE` for
#'   planar coordinates.
#' @param buffer Non-negative spatial exclusion buffer around each fold during
#'   `DI` calibration (default `0`).
#' @param k_folds Number of folds when `folds` is `NULL` (default `5L`).
#' @param reference Calibration support: `"background"` (default) or `"presence"`.
#' @param threshold_method Threshold rule on `di_train`: `"iqr"` (default;
#'   `Q75 + 1.5 * IQR` Tukey fence), `"max_inlier"`, or `"quantile"`.
#' @param threshold_prob Quantile level in `(0, 1]` when
#'   `threshold_method = "quantile"` (default `0.95`).
#' @param nt2_prob Mahalanobis quantile in `[0.5, 1]` defining the combinatorial
#'   ellipsoid envelope for `NT2` (default `1.0`).
#' @param max_ref Maximum stratified reference rows retained for fast `DI`/`LPD`
#'   scoring (`0L` = all rows, default `2500L`).
#' @param seed Non-negative integer seed for stratified subsampling and spatial
#'   folds (default `42L`).
#' @return An S3 `"xmaxent_aoa"` object.
#' @export
#' @examples
#' env <- data.frame(x = seq(-2, 2, length.out = 60), y = seq(-2, 2, length.out = 60))
#' sp <- xmaxent_space(env, 40:59, types = "linear")
#' fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.2)
#' aoa <- xmaxent_aoa(sp, data.frame(x = c(0, 8), y = c(0, 8)), fit = fit)
#' aoa$regime
xmaxent_aoa <- function(
    space,
    newdata = NULL,
    fit = NULL,
    weights = c("model", "equal"),
    folds = NULL,
    coords = NULL,
    lonlat = TRUE,
    buffer = 0,
    k_folds = 5L,
    reference = c("background", "presence"),
    threshold_method = c("iqr", "max_inlier", "quantile"),
    threshold_prob = 0.95,
    nt2_prob = 1.0,
    max_ref = 2500L,
    seed = 42L) {
  inf <- space$info()
  lam <- .extract_lambdas_arg(fit, inf$num_features)
  reference <- match.arg(reference)
  threshold_method <- match.arg(threshold_method)
  buf <- .scalar_double(buffer, "buffer")
  if (buf < 0) stop("`buffer` must be >= 0.", call. = FALSE)
  kf <- .scalar_int(k_folds, "k_folds")
  if (kf < 2L) stop("`k_folds` must be >= 2.", call. = FALSE)
  mr <- .scalar_int(max_ref, "max_ref")
  if (mr < 0L) stop("`max_ref` must be >= 0.", call. = FALSE)
  s_i <- .scalar_int(seed, "seed")
  if (s_i < 0L) stop("`seed` must be >= 0.", call. = FALSE)
  tp <- .scalar_double(threshold_prob, "threshold_prob")
  if (tp <= 0 || tp > 1) stop("`threshold_prob` must be in (0, 1].", call. = FALSE)
  np2 <- .scalar_double(nt2_prob, "nt2_prob")
  if (np2 < 0.5 || np2 > 1) stop("`nt2_prob` must be in [0.5, 1].", call. = FALSE)

  w_mode <- "model"
  w_vec <- numeric(0)
  if (is.character(weights)) {
    w_mode <- match.arg(weights, c("model", "equal"))
  } else if (is.data.frame(weights) && all(c("variable", "log_score_drop") %in% names(weights))) {
    w_mode <- "custom"
    idx_v <- match(inf$env_names, weights$variable)
    if (anyNA(idx_v)) {
      stop("`weights` data.frame is missing training variables.", call. = FALSE)
    }
    drops <- pmax(0, as.double(weights$log_score_drop[idx_v]))
    if (all(drops <= 0) && "importance_pct" %in% names(weights)) {
      drops <- pmax(0, as.double(weights$importance_pct[idx_v]))
    }
    w_vec <- drops
  } else if (is.numeric(weights)) {
    w_mode <- "custom"
    if (length(weights) != length(inf$env_names) || anyNA(weights) || any(!is.finite(weights))) {
      stop(sprintf("Numeric `weights` must have length %d without NA/Inf.", length(inf$env_names)), call. = FALSE)
    }
    w_vec <- as.double(weights)
  } else {
    stop("`weights` must be 'model', 'equal', a numeric vector, or an xmaxent_importance() data.frame.", call. = FALSE)
  }

  folds_i <- if (is.null(folds)) {
    integer(0)
  } else {
    if (is.factor(folds)) folds <- as.integer(folds)
    if (!is.numeric(folds) || anyNA(folds) || any(!is.finite(folds))) {
      stop("`folds` must be a finite integer vector without NA.", call. = FALSE)
    }
    as.integer(folds)
  }

  if (is.null(coords)) {
    lon_v <- numeric(0)
    lat_v <- numeric(0)
  } else {
    cm <- as.matrix(coords)
    if (!is.numeric(cm) || ncol(cm) != 2L || nrow(cm) != inf$num_points || any(!is.finite(cm))) {
      stop("`coords` must be a finite n_pts x 2 matrix matching `space`.", call. = FALSE)
    }
    lon_v <- as.double(cm[, 1L])
    lat_v <- as.double(cm[, 2L])
  }

  handle <- space$build_aoa(
    lam, w_mode, w_vec, folds_i, lon_v, lat_v,
    .scalar_bool(lonlat, "lonlat"), buf, kf, reference,
    threshold_method, tp, np2, mr, s_i
  )
  info_aoa <- handle$info()
  info_aoa$handle <- handle

  raw <- if (is.null(newdata)) {
    space$score_self_aoa(handle)
  } else {
    cols <- .normalize_newdata(newdata, inf$env_names, attr(space, "factor_levels", exact = TRUE))
    handle$score(cols)
  }
  .aoa_format_score(raw, info_aoa, inf$env_names, space, reference, threshold_method)
}

#' @export
predict.xmaxent_aoa <- function(object, newdata, ...) {
  inf <- object$space$info()
  cols <- .normalize_newdata(newdata, inf$env_names, attr(object$space, "factor_levels", exact = TRUE))
  raw <- object$handle$score(cols)
  info_aoa <- object$handle$info()
  info_aoa$handle <- object$handle
  .aoa_format_score(raw, info_aoa, inf$env_names, object$space, object$reference, object$threshold_method)
}

#' @export
print.xmaxent_aoa <- function(x, ...) {
  n_fin <- sum(!is.na(x$aoa))
  pct <- if (n_fin > 0L) 100 * sum(x$aoa, na.rm = TRUE) / n_fin else NA_real_
  cat(sprintf(
    "<xmaxent_aoa> n=%d | in_AOA=%.1f%% | threshold=%.4f | d_bar=%.4f | ref=%s\n",
    length(x$aoa), pct, x$threshold, x$d_bar, x$reference
  ))
  nz <- x$summary_table[x$summary_table$count > 0L, , drop = FALSE]
  for (i in seq_len(nrow(nz))) {
    cat(sprintf("  %-42s: %d (%.1f%%)\n", nz$regime[i], nz$count[i], nz$percent[i]))
  }
  invisible(x)
}

.aoa_subset_skill <- function(eta, occ_1, bg_mask, log_w) {
  sub_bg <- which(bg_mask & is.finite(eta) & is.finite(log_w))
  sub_occ <- occ_1[occ_1 %in% sub_bg]
  if (!length(sub_bg) || !length(sub_occ)) {
    return(list(n_bg = length(sub_bg), n_occ = length(sub_occ), gain_over_null = NA_real_, auc = NA_real_))
  }
  lp <- eta[sub_bg] + log_w[sub_bg]
  m_lp <- max(lp)
  log_z <- m_lp + log(sum(exp(lp - m_lp)))
  mean_sc <- mean(eta[sub_occ] + log_w[sub_occ]) - log_z

  lw_s <- log_w[sub_bg]
  m_w <- max(lw_s)
  null_mean <- mean(log_w[sub_occ]) - (m_w + log(sum(exp(lw_s - m_w))))
  list(
    n_bg = length(sub_bg),
    n_occ = length(sub_occ),
    gain_over_null = mean_sc - null_mean,
    auc = .wilcoxon_auc(eta[sub_occ], eta[sub_bg])
  )
}

#' Calibrate Model Transfer Skill Against Dissimilarity Index & Regimes
#'
#' Evaluates conditional IPP gain over the exposure-only null and Wilcoxon AUC
#' inside vs. outside the Area of Applicability, across each delimitation
#' regime, and across `DI` quantile bins (Meyer & Pebesma 2021).
#'
#' @param aoa An `"xmaxent_aoa"` object returned by [xmaxent_aoa()] or
#'   `predict(aoa, newdata)`.
#' @param link_pred Numeric vector of link-scale predictions from
#'   `xmaxent_predict(..., type = "link")` matching `length(aoa$di)`.
#' @param sample_indices **0-based** occurrence indices into `link_pred`.
#' @param bias_weights Optional non-negative background weights.
#' @param n_bins Integer number of `DI` quantile bins (default `5L`).
#' @return A list with `overall`, `inside_aoa`, `outside_aoa`, `by_regime`,
#'   `bins`, and `skill_threshold`.
#' @export
#' @examples
#' env <- data.frame(x = seq(-2, 2, length.out = 60), y = rnorm(60))
#' sp <- xmaxent_space(env, 40:59, types = "linear")
#' fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.2)
#' aoa <- xmaxent_aoa(sp, env, fit = fit)
#' eta <- xmaxent_predict(sp, env, fit = fit, type = "link")
#' xmaxent_aoa_skill(aoa, eta, 40:59)$inside_aoa
xmaxent_aoa_skill <- function(aoa, link_pred, sample_indices, bias_weights = NULL, n_bins = 5L) {
  if (!inherits(aoa, "xmaxent_aoa")) stop("`aoa` must be an xmaxent_aoa object.", call. = FALSE)
  n <- length(aoa$di)
  eta <- as.double(link_pred)
  if (length(eta) != n) stop("`link_pred` length must match `length(aoa$di)`.", call. = FALSE)
  occ_1 <- .validate_0based_indices(sample_indices, n, "sample_indices") + 1L
  log_w <- if (is.null(bias_weights)) {
    rep(0, n)
  } else {
    bw <- as.double(bias_weights)
    if (length(bw) != n || anyNA(bw) || any(!is.finite(bw)) || any(bw < 0)) {
      stop("`bias_weights` must have length n with finite non-negative values.", call. = FALSE)
    }
    ifelse(bw > 0, log(bw), -Inf)
  }
  nb <- .scalar_int(n_bins, "n_bins")
  if (nb < 2L) stop("`n_bins` must be >= 2.", call. = FALSE)

  fin <- is.finite(aoa$di) & is.finite(eta)
  overall <- .aoa_subset_skill(eta, occ_1, fin, log_w)
  inside <- .aoa_subset_skill(eta, occ_1, fin & isTRUE_vec(aoa$aoa), log_w)
  outside <- .aoa_subset_skill(eta, occ_1, fin & !isTRUE_vec(aoa$aoa), log_w)

  lvls <- levels(aoa$regime)
  reg_rows <- lapply(lvls, function(rg) {
    s <- .aoa_subset_skill(eta, occ_1, fin & !is.na(aoa$regime) & as.character(aoa$regime) == rg, log_w)
    data.frame(regime = rg, n_bg = s$n_bg, n_occ = s$n_occ,
               gain_over_null = s$gain_over_null, auc = s$auc, stringsAsFactors = FALSE)
  })
  by_regime <- do.call(rbind, reg_rows)
  by_regime <- by_regime[by_regime$n_bg > 0L, , drop = FALSE]
  rownames(by_regime) <- NULL

  di_fin <- aoa$di[fin]
  probs <- seq(0, 1, length.out = nb + 1L)
  brks <- unique(as.numeric(stats::quantile(di_fin, probs = probs, names = FALSE)))
  bins_df <- if (length(brks) >= 2L) {
    bid <- findInterval(aoa$di, brks, rightmost.closed = TRUE, all.inside = TRUE)
    b_rows <- lapply(seq_len(length(brks) - 1L), function(b) {
      mask <- fin & (bid == b)
      s <- .aoa_subset_skill(eta, occ_1, mask, log_w)
      data.frame(
        bin = b, di_min = brks[b], di_max = brks[b + 1L],
        n_bg = s$n_bg, n_occ = s$n_occ,
        in_aoa_pct = if (any(mask)) 100 * mean(aoa$aoa[mask], na.rm = TRUE) else NA_real_,
        gain_over_null = s$gain_over_null, auc = s$auc, stringsAsFactors = FALSE
      )
    })
    do.call(rbind, b_rows)
  } else {
    data.frame()
  }
  pos_bins <- if (nrow(bins_df) > 0L) bins_df[bins_df$n_occ >= 2L & is.finite(bins_df$gain_over_null) & bins_df$gain_over_null > 0, , drop = FALSE] else data.frame()
  skill_thr <- if (nrow(pos_bins) > 0L) max(pos_bins$di_max) else NA_real_

  list(
    overall = overall,
    inside_aoa = inside,
    outside_aoa = outside,
    by_regime = by_regime,
    bins = bins_df,
    skill_threshold = skill_thr
  )
}

isTRUE_vec <- function(x) !is.na(x) & x

#' Stream Area of Applicability & Regime Layers Over a `terra::SpatRaster`
#'
#' @param x An `"xmaxent_aoa"` object or an `XMaxentSpace` object.
#' @param rast A `terra::SpatRaster` or raster file path(s).
#' @param fit Optional `xmaxent_fit` or `lambdas` when `x` is an `XMaxentSpace`.
#' @param layers Subset of `c("aoa", "di", "lpd", "nt1", "nt2", "regime")` to write.
#' @param filename Optional output raster filename (default `""`).
#' @param overwrite Logical; overwrite existing `filename` (default `TRUE`).
#' @param chunk_rows Number of raster rows per streaming chunk (default `256L`).
#' @param ... Additional arguments passed to [xmaxent_aoa()] when `x` is an `XMaxentSpace`.
#' @return A `terra::SpatRaster` with one layer per requested diagnostic.
#' @examples
#' if (requireNamespace("terra", quietly = TRUE)) {
#'   r <- terra::rast(nrows = 4, ncols = 4, nlyrs = 2,
#'                    vals = c(seq(-1, 1, length.out = 16),
#'                             seq(0, 2, length.out = 16)))
#'   names(r) <- c("bio1", "bio2")
#'   env <- list(bio1 = seq(-1, 1, length.out = 20), bio2 = seq(0, 2, length.out = 20))
#'   sp <- xmaxent_space(env, 5:14, types = "linear")
#'   out <- xmaxent_aoa_rast(sp, r, layers = "di")
#' }
#' @export
xmaxent_aoa_rast <- function(
    x,
    rast,
    fit = NULL,
    layers = c("aoa", "di", "lpd", "nt1", "nt2", "regime"),
    filename = "",
    overwrite = TRUE,
    chunk_rows = 256L,
    ...) {
  if (!requireNamespace("terra", quietly = TRUE)) {
    stop("Package `terra` is required for `xmaxent_aoa_rast()`.", call. = FALSE)
  }
  valid_lyrs <- c("aoa", "di", "lpd", "nt1", "nt2", "regime")
  layers <- match.arg(layers, choices = valid_lyrs, several.ok = TRUE)
  cr <- .scalar_int(chunk_rows, "chunk_rows")
  if (cr < 1L) stop("`chunk_rows` must be >= 1.", call. = FALSE)

  aoa_cal <- if (inherits(x, "xmaxent_aoa")) x else xmaxent_aoa(x, newdata = NULL, fit = fit, ...)
  r <- .load_raster_input(rast)
  inf <- aoa_cal$space$info()
  miss <- setdiff(inf$env_names, names(r))
  if (length(miss) > 0L) {
    stop(sprintf("Raster is missing training layer(s): %s", paste(miss, collapse = ", ")), call. = FALSE)
  }
  r_sub <- r[[inf$env_names]]
  out_r <- terra::rast(r_sub, nlyrs = length(layers))
  names(out_r) <- layers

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
    sc <- stats::predict(aoa_cal, mat)
    cols_out <- lapply(layers, function(ly) {
      if (ly == "aoa") as.double(sc$aoa) else if (ly == "regime") as.double(sc$regime_code) else as.double(sc[[ly]])
    })
    terra::writeValues(out_r, do.call(cbind, cols_out), row_cur, n_take)
    row_cur <- row_cur + n_take
  }
  terra::writeStop(out_r)
  write_open <- FALSE
  out_r
}
