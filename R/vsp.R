#' Generate a Virtual Environmental Landscape
#'
#' Creates a synthetic environmental dataset (`data.frame` or `terra::SpatRaster`)
#' with controlled correlation structure (LKJ C-vine/Onion, uniform, Cartesian
#' grid, or 2D spatial Gaussian field) for virtual species simulation and
#' ellipsoidal/MaxEnt equivalence studies.
#'
#' @param n Number of background cells (ignored when `design = "grid"` or
#'   `"spatial_field"`, which use `nrows * ncols`).
#' @param k Number of environmental variables (default `2L`).
#' @param design Generation design: `"lkj_gaussian"` (default), `"uniform"`,
#'   `"grid"`, or `"spatial_field"`.
#' @param ranges Optional list of length `k` of `c(min, max)` bounds (used for
#'   `"uniform"` / `"grid"`).
#' @param means Optional numeric vector of length `k` of variable means.
#' @param sds Optional numeric vector of length `k` of variable standard deviations.
#' @param lkj_eta LKJ shape parameter `eta > 0` when `cor` is `NULL` (default `1.5`).
#' @param cor Optional `k x k` correlation matrix (overrides `lkj_eta`).
#' @param lkj_method `"cvine"` (default) or `"onion"`.
#' @param nrows Grid rows for `"grid"` / `"spatial_field"` (default `50L`).
#' @param ncols Grid columns for `"grid"` / `"spatial_field"` (default `50L`).
#' @param as_raster Logical; return a `terra::SpatRaster` (default `FALSE`).
#' @param var_names Optional character vector of length `k`.
#' @param seed Optional integer RNG seed.
#' @return A `data.frame` (or `terra::SpatRaster`) with `"virtual_meta"` attribute.
#' @export
#' @examples
#' env <- xmaxent_virtual_env(n = 400L, k = 3L, lkj_eta = 1.0, sds = c(5, 200, 1), seed = 7L)
#' round(stats::cor(env), 2)
xmaxent_virtual_env <- function(
    n = 2500L,
    k = 2L,
    design = c("lkj_gaussian", "uniform", "grid", "spatial_field"),
    ranges = NULL,
    means = NULL,
    sds = NULL,
    lkj_eta = 1.5,
    cor = NULL,
    lkj_method = c("cvine", "onion"),
    nrows = 50L,
    ncols = 50L,
    as_raster = FALSE,
    var_names = NULL,
    seed = NULL) {
  design <- match.arg(design)
  lkj_method <- match.arg(lkj_method)
  k <- .scalar_int(k, "k")
  if (k < 1L) stop("`k` must be >= 1.", call. = FALSE)
  if (!is.null(seed)) set.seed(.scalar_int(seed, "seed"))
  nms <- if (is.null(var_names)) paste0("env", seq_len(k)) else as.character(var_names)
  if (length(nms) != k || any(!nzchar(nms)) || anyDuplicated(nms)) {
    stop("`var_names` must have `k` unique non-empty names.", call. = FALSE)
  }

  mu_v <- if (is.null(means)) rep(0, k) else as.double(means)
  sd_v <- if (is.null(sds)) rep(1, k) else as.double(sds)
  if (length(mu_v) != k || length(sd_v) != k || any(!is.finite(mu_v)) || any(sd_v <= 0)) {
    stop("`means` and `sds` must have length `k` with `sds > 0`.", call. = FALSE)
  }

  R <- if (!is.null(cor)) {
    Rm <- as.matrix(cor)
    if (!all(dim(Rm) == c(k, k)) || max(abs(Rm - t(Rm))) > 1e-8) {
      stop("`cor` must be a symmetric k x k matrix.", call. = FALSE)
    }
    Rm
  } else if (k == 1L) {
    matrix(1, 1L, 1L)
  } else {
    lk_seed <- if (is.null(seed)) sample.int(1e6, 1L) else as.integer(seed)
    xmaxent_lkj_cor(k, eta = lkj_eta, method = lkj_method, seed = lk_seed)$cor
  }

  coords <- NULL
  if (design == "grid") {
    if (k != 2L) stop("`design = 'grid'` requires `k = 2L`.", call. = FALSE)
    nr <- .scalar_int(nrows, "nrows")
    nc <- .scalar_int(ncols, "ncols")
    r1 <- if (is.null(ranges)) c(-3, 3) else ranges[[1L]]
    r2 <- if (is.null(ranges)) c(-3, 3) else ranges[[2L]]
    g <- expand.grid(
      seq(r1[1L], r1[2L], length.out = nc),
      seq(r2[1L], r2[2L], length.out = nr)
    )
    mat <- as.matrix(g)
    coords <- mat
  } else if (design == "spatial_field") {
    nr <- .scalar_int(nrows, "nrows")
    nc <- .scalar_int(ncols, "ncols")
    xy <- expand.grid(x = seq(-1, 1, length.out = nc), y = seq(-1, 1, length.out = nr))
    coords <- as.matrix(xy)
    L <- t(chol(R))
    raw <- matrix(0, nrow = nrow(xy), ncol = k)
    for (j in seq_len(k)) {
      ang <- 2 * pi * (j - 1) / max(k, 2L)
      raw[, j] <- cos(ang) * xy$x + sin(ang) * xy$y + 0.35 * sin(3 * xy$x + j) + stats::rnorm(nrow(xy), sd = 0.25)
    }
    raw <- scale(raw)
    mat <- sweep(sweep(raw %*% t(L), 2L, sd_v, "*"), 2L, mu_v, "+")
  } else if (design == "uniform") {
    n <- .scalar_int(n, "n")
    mat <- matrix(0, nrow = n, ncol = k)
    for (j in seq_len(k)) {
      rj <- if (is.null(ranges)) c(mu_v[j] - 2 * sd_v[j], mu_v[j] + 2 * sd_v[j]) else ranges[[j]]
      mat[, j] <- stats::runif(n, rj[1L], rj[2L])
    }
  } else {
    n <- .scalar_int(n, "n")
    L <- t(chol(R))
    z <- matrix(stats::rnorm(n * k), nrow = n, ncol = k) %*% t(L)
    mat <- sweep(sweep(z, 2L, sd_v, "*"), 2L, mu_v, "+")
  }

  df <- as.data.frame(mat)
  names(df) <- nms
  meta <- list(design = design, cor = R, means = mu_v, sds = sd_v, coords = coords)

  if (isTRUE(as_raster)) {
    if (!requireNamespace("terra", quietly = TRUE)) {
      stop("Package `terra` is required when `as_raster = TRUE`.", call. = FALSE)
    }
    nr <- if (design %in% c("grid", "spatial_field")) as.integer(nrows) else ceiling(sqrt(nrow(df)))
    nc <- if (design %in% c("grid", "spatial_field")) as.integer(ncols) else ceiling(nrow(df) / nr)
    r <- terra::rast(nrows = nr, ncols = nc, nlyrs = k, xmin = -1, xmax = 1, ymin = -1, ymax = 1)
    vals <- matrix(NA_real_, nrow = nr * nc, ncol = k)
    vals[seq_len(nrow(df)), ] <- as.matrix(df)
    terra::values(r) <- vals
    names(r) <- nms
    attr(r, "virtual_meta") <- meta
    return(r)
  }

  attr(df, "virtual_meta") <- meta
  df
}

.resolve_ellipsoid_spec <- function(nm, optimum = NULL, breadth = NULL, cov = NULL,
                                    cor = NULL, precision = NULL) {
  k <- length(nm)
  mu <- .vsp_param(optimum, nm)
  if (!is.null(precision)) {
    Om <- as.matrix(precision)
    if (!all(dim(Om) == c(k, k)) || max(abs(Om - t(Om))) > 1e-8) {
      stop("`precision` must be a symmetric k x k matrix.", call. = FALSE)
    }
    if (!is.null(colnames(Om))) Om <- Om[nm, nm, drop = FALSE]
    tryCatch(chol(Om), error = function(e) {
      stop("`precision` must be symmetric positive-definite.", call. = FALSE)
    })
    Sig <- solve(Om)
    R <- stats::cov2cor(Sig)
  } else if (!is.null(cov)) {
    Sig <- as.matrix(cov)
    if (!all(dim(Sig) == c(k, k)) || max(abs(Sig - t(Sig))) > 1e-8) {
      stop("`cov` must be a symmetric k x k matrix.", call. = FALSE)
    }
    if (!is.null(colnames(Sig))) Sig <- Sig[nm, nm, drop = FALSE]
    tryCatch(chol(Sig), error = function(e) {
      stop("`cov` must be symmetric positive-definite.", call. = FALSE)
    })
    Om <- solve(Sig)
    R <- stats::cov2cor(Sig)
  } else {
    w <- .vsp_param(breadth, nm)
    if (any(w <= 0)) stop("`breadth` must be strictly positive.", call. = FALSE)
    R <- if (is.null(cor)) diag(k) else {
      Rm <- as.matrix(cor)
      if (!all(dim(Rm) == c(k, k)) || max(abs(Rm - t(Rm))) > 1e-8 || max(abs(diag(Rm) - 1)) > 1e-8) {
        stop("`cor` must be a symmetric k x k correlation matrix with unit diagonal.", call. = FALSE)
      }
      if (!is.null(colnames(Rm))) Rm <- Rm[nm, nm, drop = FALSE]
      tryCatch(chol(Rm), error = function(e) {
        stop("`cor` must be symmetric positive-definite.", call. = FALSE)
      })
      Rm
    }
    Sig <- diag(w, nrow = k) %*% R %*% diag(w, nrow = k)
    Om <- solve(Sig)
  }
  list(mu = mu, cov = Sig, precision = Om, cor = R)
}

#' Evaluate a Virtual Niche Response Surface
#'
#' Computes ground-truth suitability, log-intensity, Mahalanobis distance, and
#' event probability mass over an environmental landscape (`SpatRaster`,
#' `data.frame`, or named `list`).
#'
#' @param env Continuous `terra::SpatRaster`, `data.frame`, or named `list`.
#' @param family Response family: `"ellipsoid"` (default), `"skewed"`,
#'   `"bimodal"`, `"trapezoid"`, or `"custom"`.
#' @param optimum Named numeric vector of niche centers.
#' @param breadth Named numeric vector of positive niche breadths.
#' @param cov Optional symmetric covariance matrix `Sigma` (`"ellipsoid"`).
#' @param cor Optional correlation matrix `R` combined with `breadth` (`"ellipsoid"`).
#' @param precision Optional symmetric precision matrix `Omega` (`"ellipsoid"`).
#' @param level Confidence level for `inside_ellipsoid` chi-square boundary (default `0.95`).
#' @param breadth_high Optional upper breadth for `"skewed"` family.
#' @param optimum2 Optional second mode center for `"bimodal"` family.
#' @param mix_weight Mixture weight in `(0, 1)` on mode 1 for `"bimodal"` (default `0.5`).
#' @param plateau_halfwidth Optional plateau half-width for `"trapezoid"` family.
#' @param fun User function `fun(X_mat)` returning log-intensity for `"custom"`.
#' @return An `xmaxent_virtual_response` object.
#' @export
#' @examples
#' env <- xmaxent_virtual_env(n = 300L, k = 2L, seed = 1L)
#' vr <- xmaxent_virtual_response(env, optimum = c(env1 = 0, env2 = 0),
#'                                breadth = c(env1 = 1, env2 = 1.5))
#' mean(vr$inside_ellipsoid)
xmaxent_virtual_response <- function(
    env,
    family = c("ellipsoid", "skewed", "bimodal", "trapezoid", "custom"),
    optimum = NULL,
    breadth = NULL,
    cov = NULL,
    cor = NULL,
    precision = NULL,
    level = 0.95,
    breadth_high = NULL,
    optimum2 = NULL,
    mix_weight = 0.5,
    plateau_halfwidth = NULL,
    fun = NULL) {
  family <- match.arg(family)
  is_rast <- inherits(env, "SpatRaster")
  if (is_rast) {
    if (!requireNamespace("terra", quietly = TRUE)) stop("Package `terra` is required.", call. = FALSE)
    if (any(terra::is.factor(env))) stop("`env` must be a continuous SpatRaster.", call. = FALSE)
    nm <- names(env)
    vals <- terra::values(env, mat = TRUE)
  } else {
    df <- as.data.frame(env)
    nm <- names(df)
    vals <- as.matrix(df)
  }
  if (!length(nm) || any(!nzchar(nm)) || anyDuplicated(nm)) {
    stop("`env` must have unique non-empty column/layer names.", call. = FALSE)
  }
  cells <- which(rowSums(!is.finite(vals)) == 0L)
  if (!length(cells)) stop("No finite support rows/cells in `env`.", call. = FALSE)
  x <- vals[cells, , drop = FALSE]
  k <- ncol(x)

  d2 <- rep(NA_real_, nrow(x))
  inside <- rep(NA, nrow(x))
  params <- list(family = family)

  if (family == "ellipsoid") {
    sp_par <- .resolve_ellipsoid_spec(nm, optimum, breadth, cov, cor, precision)
    xc <- sweep(x, 2L, sp_par$mu, "-")
    d2 <- rowSums((xc %*% sp_par$precision) * xc)
    log_int <- -0.5 * d2
    inside <- d2 <= stats::qchisq(level, df = k)
    params <- c(params, sp_par, list(level = level))
  } else if (family == "skewed") {
    mu <- .vsp_param(optimum, nm)
    w_lo <- .vsp_param(breadth, nm)
    w_hi <- if (is.null(breadth_high)) 2 * w_lo else .vsp_param(breadth_high, nm)
    xc <- sweep(x, 2L, mu, "-")
    denom <- ifelse(xc < 0, matrix(w_lo, nrow(x), k, byrow = TRUE), matrix(w_hi, nrow(x), k, byrow = TRUE))
    log_int <- -0.5 * rowSums((xc / denom)^2)
    params <- c(params, list(mu = mu, breadth_low = w_lo, breadth_high = w_hi))
  } else if (family == "bimodal") {
    mu1 <- .vsp_param(optimum, nm)
    mu2 <- if (is.null(optimum2)) -mu1 else .vsp_param(optimum2, nm)
    w <- .vsp_param(breadth, nm)
    z1 <- sweep(sweep(x, 2L, mu1, "-"), 2L, w, "/")
    z2 <- sweep(sweep(x, 2L, mu2, "-"), 2L, w, "/")
    l1 <- log(mix_weight) - 0.5 * rowSums(z1^2)
    l2 <- log(1 - mix_weight) - 0.5 * rowSums(z2^2)
    mx <- pmax(l1, l2)
    log_int <- mx + log(exp(l1 - mx) + exp(l2 - mx))
    params <- c(params, list(mu1 = mu1, mu2 = mu2, breadth = w, mix_weight = mix_weight))
  } else if (family == "trapezoid") {
    mu <- .vsp_param(optimum, nm)
    w <- .vsp_param(breadth, nm)
    hw <- if (is.null(plateau_halfwidth)) 0.75 * w else .vsp_param(plateau_halfwidth, nm)
    xc <- abs(sweep(x, 2L, mu, "-"))
    excess <- sweep(xc, 2L, hw, "-")
    excess[excess < 0] <- 0
    log_int <- -0.5 * rowSums(sweep(excess, 2L, w, "/")^2)
    params <- c(params, list(mu = mu, breadth = w, plateau_halfwidth = hw))
  } else {
    if (!is.function(fun)) stop("`fun` must be a function(X_mat) for family = 'custom'.", call. = FALSE)
    log_int <- as.double(fun(x))
    if (length(log_int) != nrow(x) || any(!is.finite(log_int))) {
      stop("`fun(X_mat)` must return a finite numeric vector of length nrow(X_mat).", call. = FALSE)
    }
  }

  suit <- exp(log_int - max(log_int))
  mass <- suit / sum(suit)
  structure(
    list(
      family = family,
      env_vals = as.data.frame(x),
      cells = cells,
      suitability = suit,
      log_intensity = log_int,
      event_mass = mass,
      mahalanobis_d2 = d2,
      inside_ellipsoid = inside,
      is_raster = is_rast,
      template = if (is_rast) env[[1L]] else NULL,
      params = params
    ),
    class = c("xmaxent_virtual_response", "list")
  )
}

#' @export
print.xmaxent_virtual_response <- function(x, ...) {
  cat(sprintf("<xmaxent_virtual_response> family=%s | cells=%d | vars=%d\n",
              x$family, length(x$cells), ncol(x$env_vals)))
  invisible(x)
}

#' Simulate Presence-Only Events from a Virtual Niche
#'
#' Generates `n` presence-only occurrence events from a virtual environmental
#' niche (rotated Mahalanobis ellipsoid, skewed, bimodal, trapezoid, or custom)
#' with optional spatial sampling bias weights.
#'
#' @param env Continuous `terra::SpatRaster`, `data.frame`, or named `list`.
#' @param optimum Named numeric vector of niche centers.
#' @param breadth Named numeric vector of positive niche breadths.
#' @param n Positive integer number of occurrence events to draw (default `100L`).
#' @param family Response family: `"ellipsoid"` (default), `"skewed"`,
#'   `"bimodal"`, `"trapezoid"`, or `"custom"`.
#' @param cov,cor,precision,level Optional ellipsoid parameters passed to
#'   [xmaxent_virtual_response()].
#' @param bias Optional positive numeric sampling-bias weights over finite cells.
#' @param replace Logical; sample with replacement (default `TRUE`).
#' @param ... Additional arguments passed to [xmaxent_virtual_response()].
#' @return A list with `truth`, `env_vals`, `cells`, `sample_indices` (0-based),
#'   `occurrences`, `suitability`, `log_intensity`, `mahalanobis_d2`,
#'   `inside_ellipsoid`, `family`, and `params`.
#' @export
#' @examples
#' set.seed(4)
#' env <- list(temp = seq(10, 26, length.out = 60))
#' sp <- xmaxent_vsp(env, optimum = c(temp = 18), breadth = c(temp = 2.5), n = 30L)
#' length(sp$sample_indices)
xmaxent_vsp <- function(
    env,
    optimum = NULL,
    breadth = NULL,
    n = 100L,
    family = c("ellipsoid", "skewed", "bimodal", "trapezoid", "custom"),
    cov = NULL,
    cor = NULL,
    precision = NULL,
    level = 0.95,
    bias = NULL,
    replace = TRUE,
    ...) {
  if (!is.numeric(n) || length(n) != 1L || !is.finite(n) || n < 1 || n != trunc(n)) {
    stop("`n` must be a positive integer.", call. = FALSE)
  }
  n_draw <- as.integer(n)
  vr <- xmaxent_virtual_response(
    env = env, family = family, optimum = optimum, breadth = breadth,
    cov = cov, cor = cor, precision = precision, level = level, ...
  )
  prob <- vr$event_mass
  if (!is.null(bias)) {
    if (length(bias) != length(prob) || any(!is.finite(bias)) || any(bias < 0)) {
      stop("`bias` must be non-negative and match finite cell count.", call. = FALSE)
    }
    prob <- prob * bias
    prob <- prob / sum(prob)
  }
  draw <- sample.int(length(prob), n_draw, replace = isTRUE(replace), prob = prob)
  if (isTRUE(vr$is_raster)) {
    vals <- terra::values(vr$template, mat = TRUE)
    map <- rep(NA_real_, nrow(vals))
    map[vr$cells] <- vr$event_mass
    truth <- terra::setValues(vr$template, map)
    names(truth) <- "event_mass"
    xy <- terra::xyFromCell(vr$template, vr$cells[draw])
    occ <- data.frame(cell = vr$cells[draw], xy)
  } else {
    truth <- vr$event_mass
    occ <- data.frame(cell = vr$cells[draw])
  }
  list(
    truth = truth,
    env_vals = vr$env_vals,
    cells = vr$cells,
    sample_indices = draw - 1L,
    occurrences = occ,
    suitability = vr$suitability,
    log_intensity = vr$log_intensity,
    mahalanobis_d2 = vr$mahalanobis_d2,
    inside_ellipsoid = vr$inside_ellipsoid,
    family = vr$family,
    params = vr$params
  )
}

.vsp_param <- function(x, nm) {
  if (!is.numeric(x) || length(x) != length(nm) || !setequal(names(x), nm) || !all(is.finite(x))) {
    stop("`optimum` and `breadth` must have one finite named value per layer/column.", call. = FALSE)
  }
  x <- x[nm]
  if (any(is.na(x))) stop("Missing names in `optimum`/`breadth`.", call. = FALSE)
  x
}
