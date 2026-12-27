#' Fit an Intrinsically SPD Ellipsoidal MaxEnt Model on Riemannian Manifolds
#'
#' Optimizes the exact IPP MaxEnt log-likelihood directly over the Riemannian
#' manifold of strictly positive-definite precision matrices
#' \eqn{\Omega_z \in \mathcal{S}_{++}^d} via `xmanifold-core` (`"spd_log_chol"`
#' or pole-free Poly-Hyperbolic-Cholesky `"corr_phc"` for extreme predictor
#' collinearity), guaranteeing `is_spd == TRUE` and bounded out-of-sample
#' extrapolation without post-hoc eigenvalue clipping.
#'
#' @param space An `XMaxentSpace` object containing `"linear"`, `"quadratic"`,
#'   and (for `d >= 2`) `"product"` features.
#' @param geometry Riemannian parameterization: `"spd_log_chol"` (Log-Cholesky)
#'   or `"corr_phc"` (Poly-Hyperbolic-Cholesky + log-SD).
#' @param method Riemannian solver: `"rlbfgs"`, `"rbfgs_hz"`, `"rtr_cg"`, or
#'   `"rcg"`.
#' @param reg_tau Non-negative Wishart trace penalty `0.5 * reg_tau * tr(Omega_z)`.
#' @param reg_nu Non-negative log-determinant barrier `-0.5 * reg_nu * log det(Omega_z)`.
#' @param lkj_eta LKJ correlation prior concentration (`1.0` = uniform) used
#'   when `geometry = "corr_phc"`.
#' @param n_starts Number of multi-start initializations (`1L` = empirical
#'   presence start; `> 1L` uses `sobol::sobol_points()` if installed or LHS).
#' @param max_iter Maximum Riemannian iterations per start (default `300L`).
#' @param gradient_tolerance Riemannian gradient norm tolerance (default `1e-6`).
#' @param seed Random seed for multi-start fallback (default `42L`).
#' @return An S3 `"xmaxent_ellipsoid_fit"` (inheriting `"xmaxent_fit"`) object
#'   with embedded `$ellipsoid`, `$rgrad_norm`, `$geometry`, and `$manifold_method`.
#' @export
#' @examples
#' env <- xmaxent_virtual_env(n = 250L, k = 2L, seed = 4L)
#' vsp <- xmaxent_vsp(env, optimum = c(env1 = 0, env2 = 0),
#'                    breadth = c(env1 = 1, env2 = 1.2), n = 80L)
#' sp <- xmaxent_space(vsp$env_vals, vsp$sample_indices,
#'                     types = c("linear", "quadratic", "product"))
#' efit <- xmaxent_ellipsoid_fit(sp)
#' efit$ellipsoid$is_spd
xmaxent_ellipsoid_fit <- function(
    space,
    geometry = c("spd_log_chol", "corr_phc"),
    method = c("rlbfgs", "rbfgs_hz", "rtr_cg", "rcg"),
    reg_tau = 1e-4,
    reg_nu = 0.0,
    lkj_eta = 1.0,
    n_starts = 1L,
    max_iter = 300L,
    gradient_tolerance = 1e-6,
    seed = 42L) {
  geometry <- match.arg(geometry)
  method <- match.arg(method)
  inf <- space$info()
  d <- sum(!inf$is_categorical)
  n_st <- .scalar_int(n_starts, "n_starts")
  if (n_st < 1L) stop("`n_starts` must be >= 1.", call. = FALSE)
  eta <- .scalar_double(lkj_eta, "lkj_eta")
  if (eta <= 0) stop("`lkj_eta` must be > 0.", call. = FALSE)
  gtol <- .scalar_double(gradient_tolerance, "gradient_tolerance")
  if (gtol <= 0) stop("`gradient_tolerance` must be > 0.", call. = FALSE)
  mit <- .scalar_int(max_iter, "max_iter")
  if (mit < 1L) stop("`max_iter` must be >= 1.", call. = FALSE)
  amb_dim <- if (geometry == "spd_log_chol") {
    d + d * (d + 1L) / 2L
  } else {
    2L * d + d * (d - 1L) / 2L
  }
  u_vec <- numeric(0)
  if (n_st > 1L && requireNamespace("sobol", quietly = TRUE)) {
    u_mat <- sobol::sobol_points(n = n_st, dim = as.integer(amb_dim))
    u_vec <- as.double(u_mat)
  }
  raw <- xmaxent_ellipsoid_fit_ffi(
    space,
    geometry,
    method,
    .scalar_double(reg_tau, "reg_tau"),
    .scalar_double(reg_nu, "reg_nu"),
    eta,
    n_st,
    u_vec,
    mit,
    gtol,
    .scalar_int(seed, "seed")
  )
  fit <- .attach_fit_ic(raw$fit, inf)
  fit$geometry <- raw$geometry
  fit$manifold_method <- raw$manifold_method
  fit$rgrad_norm <- raw$rgrad_norm
  fit$min_eig_z <- raw$min_eig_z
  fit$status_code <- raw$status_code
  fit$ellipsoid <- xmaxent_maxent_to_ellipsoid(space, fit = fit, project_spd = FALSE)
  class(fit) <- c("xmaxent_ellipsoid_fit", "xmaxent_fit", "list")
  fit
}

#' @export
print.xmaxent_ellipsoid_fit <- function(x, ...) {
  cat(sprintf(
    "<xmaxent_ellipsoid_fit> geometry=%s | method=%s | loglik=%.4f | rgrad=%.2e | spd=%s\n",
    x$geometry, x$manifold_method, x$loglik, x$rgrad_norm, x$ellipsoid$is_spd
  ))
  invisible(x)
}

#' Bijection Between Poly-Hyperbolic-Cholesky Coordinates and Correlation Matrices
#'
#' Maps unconstrained gnomonic coordinates `w` of length `d*(d-1)/2` to a
#' strictly full-rank correlation matrix `R` and Cholesky factor `L` (or inverts
#' `cor` back to `w`) via `xmanifold-core`'s pole-free `CorrPolyHyperbolic` map.
#'
#' @param d Integer dimension `>= 2L`.
#' @param w Optional numeric vector of length `d*(d-1)/2`.
#' @param cor Optional `d x d` positive-definite correlation matrix.
#' @return A list with `dim`, `cor`, `cholesky`, `w`, and `log_det`.
#' @export
#' @examples
#' phc <- xmaxent_phc_cor(3L, w = c(0.5, -0.3, 0.8))
#' back <- xmaxent_phc_cor(3L, cor = phc$cor)
#' max(abs(back$w - c(0.5, -0.3, 0.8)))
xmaxent_phc_cor <- function(d, w = NULL, cor = NULL) {
  dim <- .scalar_int(d, "d")
  if (dim < 2L) stop("`d` must be >= 2.", call. = FALSE)
  w_vec <- if (is.null(w)) {
    numeric(0)
  } else {
    wv <- as.double(w)
    if (anyNA(wv) || !all(is.finite(wv))) stop("`w` must contain only finite numbers.", call. = FALSE)
    wv
  }
  c_vec <- if (is.null(cor)) {
    numeric(0)
  } else {
    cm <- as.matrix(cor)
    storage.mode(cm) <- "double"
    if (anyNA(cm) || !all(is.finite(cm))) stop("`cor` must contain only finite numbers.", call. = FALSE)
    as.double(cm)
  }
  res <- xmaxent_phc_cor_ffi(dim, w_vec, c_vec)
  list(
    dim = res$dim,
    cor = matrix(res$cor, nrow = dim, ncol = dim),
    cholesky = matrix(res$cholesky, nrow = dim, ncol = dim),
    w = res$w,
    log_det = res$log_det
  )
}

#' Canonicalize an Asymmetric Rotated Ellipsoid Under the `B_p^+` Group
#'
#' Resolves the `2^p * p!` axis-permutation and mirror-sign ambiguity on an
#' asymmetric rotated ellipsoid `(mu, breadth_plus, breadth_minus, rotation)`
#' via `xmanifold-core`'s Hungarian LSAP `B_p^+` quotient canonicalizer.
#'
#' @param mu Numeric center vector of length `p`.
#' @param breadth_plus Numeric positive half-axis breadths of length `p`.
#' @param breadth_minus Numeric negative half-axis breadths of length `p`
#'   (defaults to `breadth_plus`).
#' @param rotation `p x p` proper orthogonal rotation matrix (`det = +1`).
#' @return A list with `mu`, `breadth_plus`, `breadth_minus`, and `rotation`.
#' @export
#' @examples
#' rot <- matrix(c(0, 1, -1, 0), 2, 2)
#' xmaxent_canonicalize_ellipsoid(c(0, 0), c(2, 1), c(3, 1.5), rot)
xmaxent_canonicalize_ellipsoid <- function(mu, breadth_plus, breadth_minus = breadth_plus, rotation) {
  mu_v <- as.double(mu)
  sp_v <- as.double(breadth_plus)
  sm_v <- as.double(breadth_minus)
  rot_m <- as.matrix(rotation)
  p <- length(mu_v)
  if (p < 1L || length(sp_v) != p || length(sm_v) != p || nrow(rot_m) != p || ncol(rot_m) != p) {
    stop("`mu`, `breadth_plus`, `breadth_minus`, and `rotation` dimensions must match and be >= 1.", call. = FALSE)
  }
  if (any(!is.finite(mu_v)) || any(!is.finite(sp_v)) || any(!is.finite(sm_v)) || any(!is.finite(rot_m))) {
    stop("`mu`, `breadth_plus`, `breadth_minus`, and `rotation` must be finite.", call. = FALSE)
  }
  storage.mode(rot_m) <- "double"
  res <- xmaxent_canonicalize_ellipsoid_ffi(as.integer(p), sp_v, sm_v, as.double(rot_m))
  list(
    mu = mu_v,
    breadth_plus = res$breadth_plus,
    breadth_minus = res$breadth_minus,
    rotation = matrix(res$rotation, nrow = p, ncol = p)
  )
}
