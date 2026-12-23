.load_raster_input <- function(x) {
  if (inherits(x, "SpatRaster")) {
    return(x)
  }
  if (is.character(x) && length(x) >= 1L) {
    if (requireNamespace("terra", quietly = TRUE)) {
      return(terra::rast(x))
    }
    stop("`terra` is required for `SpatRaster` streaming; install `terra`.", call. = FALSE)
  }
  stop("`x` must be a `terra::SpatRaster` or path(s) to raster files.", call. = FALSE)
}

#' Build an `XMaxentSpace` from a `terra::SpatRaster` and Occurrence Coordinates
#'
#' Validates CRS, layer types (rejecting categorical factors by default), and
#' occurrence coordinates against the raster extent before constructing an
#' `XMaxentSpace`.
#'
#' @param x A `terra::SpatRaster` or file path(s).
#' @param coords 2-column numeric matrix or `data.frame` of occurrence coordinates `(x, y)`.
#' @param types Character vector of feature classes (default `c("linear", "quadratic", "hinge")`).
#' @param allow_categorical Logical; if `FALSE` (default), error on factor/categorical layers.
#' @param chunk_rows Number of raster rows per streaming read chunk (default `256L`).
#' @param ... Additional arguments passed to [xmaxent_space()].
#' @return An `XMaxentSpace` object with `"raster_crs"` attribute.
#' @export
#' @examples
#' if (requireNamespace("terra", quietly = TRUE)) {
#'   r1 <- terra::rast(nrows = 10, ncols = 10, xmin = 0, xmax = 10, ymin = 0, ymax = 10,
#'                     vals = seq(0, 1, length.out = 100))
#'   names(r1) <- "bio1"
#'   pts <- cbind(x = c(2.5, 5.5, 7.5), y = c(2.5, 5.5, 7.5))
#'   sp <- xmaxent_space_rast(r1, pts, types = "linear")
#'   xmaxent_space_info(sp)$num_samples
#' }
xmaxent_space_rast <- function(
    x,
    coords,
    types = c("linear", "quadratic", "hinge"),
    allow_categorical = FALSE,
    chunk_rows = 256L,
    ...) {
  if (!requireNamespace("terra", quietly = TRUE)) {
    stop("Package `terra` is required for `xmaxent_space_rast()`.", call. = FALSE)
  }
  cr <- .scalar_int(chunk_rows, "chunk_rows")
  if (cr < 1L) stop("`chunk_rows` must be >= 1.", call. = FALSE)
  r <- .load_raster_input(x)
  is_fac <- terra::is.factor(r)
  if (any(is_fac) && !isTRUE(allow_categorical)) {
    stop("Categorical/factor raster layers are not supported unless `allow_categorical = TRUE`.", call. = FALSE)
  }
  xy <- as.matrix(coords)
  if (!is.numeric(xy) || ncol(xy) != 2L || nrow(xy) == 0L || any(!is.finite(xy))) {
    stop("`coords` must be a non-empty finite 2-column numeric matrix/data.frame.", call. = FALSE)
  }
  e <- terra::ext(r)
  in_ext <- xy[, 1L] >= e[1L] & xy[, 1L] <= e[2L] & xy[, 2L] >= e[3L] & xy[, 2L] <= e[4L]
  if (!any(in_ext)) {
    stop("All occurrence coordinates fall outside the raster extent (possible CRS mismatch).", call. = FALSE)
  }
  if (!all(in_ext)) {
    warning(sprintf("Dropping %d occurrence coordinate(s) outside raster extent.", sum(!in_ext)), call. = FALSE)
    xy <- xy[in_ext, , drop = FALSE]
  }

  nr <- terra::nrow(r)
  nc <- terra::ncol(r)
  terra::readStart(r)
  on.exit(try(terra::readStop(r), silent = TRUE), add = TRUE)
  valid_chunks <- list()
  valid_cells_list <- list()
  row_cur <- 1L
  while (row_cur <= nr) {
    n_take <- min(cr, nr - row_cur + 1L)
    mat <- terra::readValues(r, row = row_cur, nrows = n_take, mat = TRUE)
    ok <- stats::complete.cases(mat)
    if (any(ok)) {
      cell_base <- (row_cur - 1L) * nc
      valid_cells_list[[length(valid_cells_list) + 1L]] <- cell_base + which(ok)
      valid_chunks[[length(valid_chunks) + 1L]] <- mat[ok, , drop = FALSE]
    }
    row_cur <- row_cur + n_take
  }
  if (!length(valid_cells_list)) stop("Raster contains zero complete background cells.", call. = FALSE)
  valid_cells <- unlist(valid_cells_list, use.names = FALSE)
  vals_valid <- do.call(rbind, valid_chunks)

  cell_ids <- terra::cellFromXY(r, xy)
  occ_match <- match(cell_ids, valid_cells)
  keep_occ <- !is.na(occ_match)
  if (!any(keep_occ)) {
    stop("All occurrence coordinates fall on NA raster cells.", call. = FALSE)
  }
  occ_0 <- occ_match[keep_occ] - 1L
  env_df <- as.data.frame(vals_valid)
  names(env_df) <- names(r)

  dots <- list(...)
  if (any(is_fac)) {
    fac_nms <- names(r)[is_fac]
    dots$categorical <- unique(c(dots$categorical, fac_nms))
  }
  sp <- do.call(xmaxent_space, c(list(env = env_df, sample_indices = occ_0, types = types), dots))
  attr(sp, "raster_crs") <- terra::crs(r)
  sp
}

#' Stream Prediction, MESS, or Clamping Surface Over a `terra::SpatRaster`
#'
#' Reads and writes in bounded row strips (`chunk_rows`), matching variable
#' names automatically and preserving CRS, extent, and `NA` masks.
#'
#' @param space An `XMaxentSpace` object.
#' @param x A `terra::SpatRaster` or file path(s).
#' @param fit Optional `xmaxent_fit` object or numeric `lambdas`.
#' @param type Prediction scale when `output = "prediction"`: `"cloglog"`, `"link"`, `"raw"`, `"logistic"`.
#' @param output Layer to compute: `"prediction"` (default), `"mess"`, `"clamp"`,
#'   `"clamp_delta"`, `"aoa"`, `"di"`, `"lpd"`, `"nt1"`, `"nt2"`, `"regime"`,
#'   `"mop_di"`, `"mop_aoa"`, `"se"`, `"ci_width"`, or `"leverage"`.
#' @param filename Optional output raster filename (default `""` for in-memory `SpatRaster`).
#' @param overwrite Logical; overwrite existing `filename` (default `TRUE`).
#' @param chunk_rows Number of raster rows per streaming chunk (default `256L`).
#' @param aoa Optional pre-calibrated `"xmaxent_aoa"` object from [xmaxent_aoa()].
#' @param mask_aoa Logical; when `output = "prediction"` and `mask_aoa = TRUE`,
#'   masks cells outside AOA to `NA` (default `FALSE`).
#' @param clamp Logical; passed to [xmaxent_predict()] when `output = "prediction"`
#'   (default `TRUE`).
#' @param mop Optional pre-calibrated `"xmaxent_mop"` object from [xmaxent_mop()].
#' @return A single-layer `terra::SpatRaster`.
#' @export
#' @examples
#' if (requireNamespace("terra", quietly = TRUE)) {
#'   r1 <- terra::rast(nrows = 10, ncols = 10, xmin = 0, xmax = 10, ymin = 0, ymax = 10,
#'                     vals = seq(0, 1, length.out = 100))
#'   names(r1) <- "bio1"
#'   sp <- xmaxent_space_rast(r1, cbind(c(2.5, 5.5, 7.5), c(2.5, 5.5, 7.5)), types = "linear")
#'   fit <- xmaxent_fit(sp, optimizer = "newton")
#'   pred_r <- xmaxent_predict_rast(sp, r1, fit = fit, chunk_rows = 4L)
#'   terra::ncell(pred_r)
#' }
xmaxent_predict_rast <- function(
    space,
    x,
    fit = NULL,
    type = c("cloglog", "link", "raw", "logistic"),
    output = c("prediction", "mess", "clamp", "clamp_delta", "aoa", "di", "lpd", "nt1", "nt2", "regime", "mop_di", "mop_aoa", "se", "ci_width", "leverage"),
    filename = "",
    overwrite = TRUE,
    chunk_rows = 256L,
    aoa = NULL,
    mask_aoa = FALSE,
    clamp = TRUE,
    mop = NULL) {
  if (!requireNamespace("terra", quietly = TRUE)) {
    stop("Package `terra` is required for `xmaxent_predict_rast()`.", call. = FALSE)
  }
  type <- match.arg(type)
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
  is_fac <- terra::is.factor(r_sub)
  if (any(is_fac) && (is.null(inf$is_categorical) || any(is_fac & !inf$is_categorical))) {
    stop("Categorical/factor raster layers cannot be projected onto continuous features.", call. = FALSE)
  }
  out_r <- terra::rast(r_sub, nlyrs = 1L)
  names(out_r) <- if (output == "prediction") type else output
  aoa_cal <- if (output %in% c("aoa", "di", "lpd", "nt1", "nt2", "regime") || isTRUE(mask_aoa)) {
    if (inherits(aoa, "xmaxent_aoa")) aoa else xmaxent_aoa(space, newdata = NULL, fit = fit)
  } else {
    NULL
  }
  mop_cal <- if (output %in% c("mop_di", "mop_aoa")) {
    if (inherits(mop, "xmaxent_mop")) mop else xmaxent_mop(space, newdata = NULL, fit = fit)
  } else {
    NULL
  }
  u_cal <- if (output %in% c("se", "ci_width", "leverage")) {
    xmaxent_uncertainty(space, newdata = NULL, fit = fit, type = type, clamp = clamp)
  } else {
    NULL
  }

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
    vals <- if (output == "prediction") {
      xmaxent_predict(space, mat, fit = fit, type = type, aoa = aoa_cal, mask_aoa = mask_aoa, clamp = clamp)
    } else if (output == "mess") {
      xmaxent_mess(space, mat, fit = fit)$mess
    } else if (output == "clamp") {
      xmaxent_mess(space, mat)$clamp
    } else if (output == "clamp_delta") {
      xmaxent_predict(space, mat, fit = fit, type = type, clamp = TRUE) -
        xmaxent_predict(space, mat, fit = fit, type = type, clamp = FALSE)
    } else if (output %in% c("mop_di", "mop_aoa")) {
      sc_m <- stats::predict(mop_cal, mat)
      if (output == "mop_aoa") as.double(sc_m$mop_aoa) else as.double(sc_m$mop_di)
    } else if (output %in% c("se", "ci_width", "leverage")) {
      sc_u <- stats::predict(u_cal, mat)
      as.double(sc_u[[output]])
    } else {
      sc <- stats::predict(aoa_cal, mat)
      if (output == "aoa") as.double(sc$aoa) else if (output == "regime") as.double(sc$regime_code) else as.double(sc[[output]])
    }
    terra::writeValues(out_r, vals, row_cur, n_take)
    row_cur <- row_cur + n_take
  }
  terra::writeStop(out_r)
  write_open <- FALSE
  out_r
}
