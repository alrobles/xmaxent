#' Exact Algebraic Mapping Between Ellipsoidal Niches and MaxEnt Lambdas
#'
#' Maps a multivariate Gaussian / Mahalanobis ellipsoid niche
#' \eqn{-\frac{1}{2}(x - \mu)^\top \Omega (x - \mu)} (\eqn{\Omega = \Sigma^{-1}})
#' into exact `lambdas` on an `XMaxentSpace` built with `"linear"`,
#' `"quadratic"`, and (when \eqn{\Omega} has non-zero off-diagonals) `"product"`
#' features across all `scale_env` modes (`"zscore"`, `"maxent"`, `"center"`,
#' `"robust"`).
#'
#' @param space An `XMaxentSpace` object.
#' @param mu Named numeric vector of niche centers in raw environmental units.
#' @param cov Optional symmetric covariance matrix `Sigma`.
#' @param precision Optional symmetric precision matrix `Omega = Sigma^{-1}`.
#' @param breadth Optional named numeric vector of standard deviations (used
#'   with `cor` when `cov` and `precision` are `NULL`).
#' @param cor Optional correlation matrix `R` (default identity).
#' @param apply Logical; if `TRUE`, also writes the resulting `lambdas` into
#'   `space` via [xmaxent_set_lambdas()] (default `FALSE`).
#' @return A list with `lambdas`, `mu`, `cov`, `precision`, `cor`, and `scale_env`.
#' @export
#' @examples
#' env <- xmaxent_virtual_env(n = 300L, k = 2L, seed = 3L)
#' sp <- xmaxent_space(env, 1:40, types = c("linear", "quadratic", "product"))
#' m <- xmaxent_ellipsoid_to_maxent(sp, mu = c(env1 = 0.2, env2 = -0.3),
#'                                  breadth = c(env1 = 1.2, env2 = 0.8),
#'                                  cor = matrix(c(1, 0.4, 0.4, 1), 2, 2))
#' length(m$lambdas)
xmaxent_ellipsoid_to_maxent <- function(
    space,
    mu,
    cov = NULL,
    precision = NULL,
    breadth = NULL,
    cor = NULL,
    apply = FALSE) {
  inf <- space$info()
  nm <- inf$env_names[!inf$is_categorical]
  k <- length(nm)
  if (!k) stop("`space` has no continuous environmental variables.", call. = FALSE)
  spec <- .resolve_ellipsoid_spec(nm, mu, breadth, cov, cor, precision)
  af <- .extract_affine_basis(inf, nm)

  if (anyNA(af$j_L) || anyNA(af$j_Q)) {
    stop("`space` must contain `linear` and `quadratic` features for all continuous variables.", call. = FALSE)
  }

  D_s <- diag(af$cs, nrow = k)
  Om_z <- D_s %*% spec$precision %*% D_s
  mu_z <- (spec$mu - af$c0) / af$cs
  g_z <- as.double(Om_z %*% mu_z)

  lam <- numeric(inf$num_features)
  lam[af$j_L] <- g_z
  lam[af$j_Q] <- -0.5 * af$q_scale * diag(Om_z)

  if (k >= 2L) {
    for (a in seq_len(k - 1L)) {
      for (b in (a + 1L):k) {
        off_val <- Om_z[a, b]
        idx_p <- af$p_idx[a, b]
        if (is.na(idx_p)) {
          if (abs(off_val) > 1e-12) {
            stop("Off-diagonal precision requires `product` features in `space`.", call. = FALSE)
          }
        } else {
          lam[idx_p] <- -af$p_scale[a, b] * off_val
        }
      }
    }
  }
  if (isTRUE(apply)) xmaxent_set_lambdas(space, lam)

  list(
    lambdas = lam,
    mu = spec$mu,
    cov = spec$cov,
    precision = spec$precision,
    cor = spec$cor,
    scale_env = inf$scale_env
  )
}

#' Extract Implied Multivariate Ellipsoid Parameters from a MaxEnt Model
#'
#' Inverts the quadratic/linear/product coefficients of a fitted `xmaxent_fit`
#' (or `xmaxent_refit` or numeric `lambdas`) back into raw environmental units
#' `mu`, `cov`, `precision`, `sd`, and `cor`.
#'
#' @param space An `XMaxentSpace` object.
#' @param fit Optional `xmaxent_fit`, `xmaxent_refit`, or numeric lambdas vector.
#' @param project_spd Logical; if `TRUE` and the implied precision matrix is not
#'   strictly positive-definite, projects eigenvalues onto `[spd_eps, Inf)`
#'   before inverting (default `FALSE`).
#' @param spd_eps Minimum eigenvalue floor for SPD check/projection (default `1e-8`).
#' @return An S3 `"xmaxent_ellipsoid"` object.
#' @export
#' @examples
#' env <- xmaxent_virtual_env(n = 400L, k = 2L, seed = 5L)
#' v <- xmaxent_vsp(env, optimum = c(env1 = 0, env2 = 0),
#'                  breadth = c(env1 = 1, env2 = 1.2), n = 120L)
#' sp <- xmaxent_space(v$env_vals, v$sample_indices, types = c("linear", "quadratic", "product"))
#' fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.05)
#' el <- xmaxent_maxent_to_ellipsoid(sp, fit)
#' el$status
xmaxent_maxent_to_ellipsoid <- function(space, fit = NULL, project_spd = FALSE, spd_eps = 1e-8) {
  inf <- space$info()
  nm <- inf$env_names[!inf$is_categorical]
  k <- length(nm)
  if (!k) stop("`space` has no continuous environmental variables.", call. = FALSE)
  lam <- .extract_lambdas_arg(fit, inf$num_features)
  if (!length(lam)) lam <- space$get_lambdas()
  af <- .extract_affine_basis(inf, nm)

  lqp_idx <- stats::na.omit(c(af$j_L, af$j_Q, as.integer(af$p_idx[upper.tri(af$p_idx)])))
  other_idx <- setdiff(seq_len(inf$num_features), lqp_idx)
  non_quadratic_active <- length(other_idx) > 0L && any(abs(lam[other_idx]) > 1e-12)

  Om_z <- matrix(0, nrow = k, ncol = k, dimnames = list(nm, nm))
  l_vec <- numeric(k)
  for (a in seq_len(k)) {
    if (!is.na(af$j_L[a])) l_vec[a] <- lam[af$j_L[a]]
    if (!is.na(af$j_Q[a])) Om_z[a, a] <- -2 * lam[af$j_Q[a]] / af$q_scale[a]
  }
  if (k >= 2L) {
    for (a in seq_len(k - 1L)) {
      for (b in (a + 1L):k) {
        ip <- af$p_idx[a, b]
        if (!is.na(ip)) {
          val <- -lam[ip] / af$p_scale[a, b]
          Om_z[a, b] <- val
          Om_z[b, a] <- val
        }
      }
    }
  }

  Om_z <- 0.5 * (Om_z + t(Om_z))
  D_inv <- diag(1 / af$cs, nrow = k)
  Om_raw <- D_inv %*% Om_z %*% D_inv
  Om_raw <- 0.5 * (Om_raw + t(Om_raw))
  dimnames(Om_raw) <- list(nm, nm)

  eig_raw <- eigen(Om_raw, symmetric = TRUE)
  eig_z <- eigen(Om_z, symmetric = TRUE)
  scale_z <- max(1, max(abs(eig_z$values)))
  is_spd <- all(eig_z$values > spd_eps * scale_z)
  status <- if (is_spd) "ellipsoid" else if (isTRUE(project_spd)) "projected_spd" else "indefinite_or_boundary"

  cov_mat <- matrix(NA_real_, nrow = k, ncol = k, dimnames = list(nm, nm))
  cor_mat <- cov_mat
  sd_vec <- stats::setNames(rep(NA_real_, k), nm)
  mu_hat <- stats::setNames(rep(NA_real_, k), nm)
  Om_out <- Om_raw

  if (is_spd || isTRUE(project_spd)) {
    Om_z_use <- if (is_spd) Om_z else {
      vals_zc <- pmax(eig_z$values, spd_eps * scale_z)
      eig_z$vectors %*% diag(vals_zc, nrow = k) %*% t(eig_z$vectors)
    }
    Om_use <- D_inv %*% Om_z_use %*% D_inv
    Om_use <- 0.5 * (Om_use + t(Om_use))
    dimnames(Om_use) <- list(nm, nm)
    Om_out <- Om_use
    cov_mat <- solve(Om_use)
    cov_mat <- 0.5 * (cov_mat + t(cov_mat))
    dimnames(cov_mat) <- list(nm, nm)
    cor_mat <- stats::cov2cor(cov_mat)
    sd_vec <- stats::setNames(sqrt(diag(cov_mat)), nm)
    mu_z <- as.double(solve(Om_z_use, l_vec))
    mu_hat <- stats::setNames(af$c0 + af$cs * mu_z, nm)
  }

  structure(
    list(
      mu = mu_hat,
      cov = cov_mat,
      precision = Om_out,
      raw_precision = Om_raw,
      sd = sd_vec,
      cor = cor_mat,
      eigenvalues = eig_raw$values,
      is_spd = is_spd,
      non_quadratic_active = non_quadratic_active,
      status = status,
      scale_env = inf$scale_env
    ),
    class = c("xmaxent_ellipsoid", "list")
  )
}

#' @export
print.xmaxent_ellipsoid <- function(x, ...) {
  cat(sprintf("<xmaxent_ellipsoid> status=%s | min_eig=%.3e\n", x$status, min(x$eigenvalues)))
  if (all(is.finite(x$mu))) {
    cat("  mu:", paste(sprintf("%s=%.4f", names(x$mu), x$mu), collapse = ", "), "\n")
    cat("  sd:", paste(sprintf("%s=%.4f", names(x$sd), x$sd), collapse = ", "), "\n")
  }
  invisible(x)
}

#' Compare a Fitted MaxEnt Model Against an Ellipsoidal Niche Model
#'
#' Computes exact IPP density-space equivalence metrics (`KL(q_true || q_fit)`,
#' `KL(q_fit || q_true)`, Hellinger distance, Schoener's `D`, Warren's `I`,
#' link correlation) and parameter recovery (`mu_rmse`, `cov_frobenius_rel`,
#' `cor_max_abs_err`) between a fitted MaxEnt model and a reference ellipsoid.
#'
#' @param space An `XMaxentSpace` object.
#' @param fit An `xmaxent_fit`, `xmaxent_refit`, or numeric lambdas vector.
#' @param mu Named numeric vector of reference ellipsoid centers.
#' @param cov,precision,breadth,cor Reference ellipsoid covariance specification.
#' @param env Optional `data.frame` / named `list` used when `space` does not
#'   contain `"linear"`/`"quadratic"`/`"product"` features.
#' @param project_spd Passed to [xmaxent_maxent_to_ellipsoid()].
#' @return A list with equivalence and parameter-recovery metrics.
#' @export
#' @examples
#' env <- xmaxent_virtual_env(n = 300L, k = 2L, seed = 9L)
#' v <- xmaxent_vsp(env, optimum = c(env1 = 0, env2 = 0),
#'                  breadth = c(env1 = 1, env2 = 1), n = 150L)
#' sp <- xmaxent_space(v$env_vals, v$sample_indices, types = c("linear", "quadratic"))
#' fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.05)
#' eq <- xmaxent_ellipsoid_equiv(sp, fit, mu = c(env1 = 0, env2 = 0),
#'                               breadth = c(env1 = 1, env2 = 1))
#' eq$schoener_d
xmaxent_ellipsoid_equiv <- function(
    space,
    fit,
    mu,
    cov = NULL,
    precision = NULL,
    breadth = NULL,
    cor = NULL,
    env = NULL,
    project_spd = FALSE) {
  inf <- space$info()
  nm <- inf$env_names[!inf$is_categorical]
  spec <- .resolve_ellipsoid_spec(nm, mu, breadth, cov, cor, precision)

  lam_fit <- .extract_lambdas_arg(fit, inf$num_features)
  orig_lam <- space$get_lambdas()
  on.exit(space$set_lambdas(orig_lam), add = TRUE)
  space$set_lambdas(lam_fit)
  q_fit <- space$weights()

  af <- .extract_affine_basis(inf, nm)
  has_lq <- !anyNA(af$j_L) && !anyNA(af$j_Q)
  has_p <- length(nm) < 2L || all(!is.na(af$p_idx[upper.tri(af$p_idx)])) ||
    max(abs(spec$precision[upper.tri(spec$precision)])) <= 1e-12

  if (has_lq && has_p) {
    m_true <- xmaxent_ellipsoid_to_maxent(
      space, mu = spec$mu, precision = spec$precision, apply = TRUE
    )
    q_true <- space$weights()
    space$set_lambdas(lam_fit)
    lam_true <- m_true$lambdas
  } else {
    if (is.null(env)) {
      stop("Provide `env` when `space` lacks exact LQP ellipsoid basis features.", call. = FALSE)
    }
    if (abs(inf$null_loglik + inf$num_samples * log(max(inf$num_points, 1L))) > 1e-8) {
      stop("`env` fallback in `xmaxent_ellipsoid_equiv()` does not support non-uniform `bias_weights` or `prior_offsets`.", call. = FALSE)
    }
    vr <- xmaxent_virtual_response(env, family = "ellipsoid", optimum = spec$mu, precision = spec$precision)
    if (length(vr$event_mass) != length(q_fit)) {
      stop("`env` active support length must match `space` num_points.", call. = FALSE)
    }
    q_true <- vr$event_mass
    lam_true <- numeric(0)
  }

  keep_t <- q_true > 1e-30
  keep_f <- q_fit > 1e-30
  kl_tf <- max(0, sum(q_true[keep_t] * (log(q_true[keep_t]) - log(pmax(q_fit[keep_t], 1e-30)))))
  kl_ft <- max(0, sum(q_fit[keep_f] * (log(q_fit[keep_f]) - log(pmax(q_true[keep_f], 1e-30)))))
  hell <- sqrt(0.5 * sum((sqrt(q_true) - sqrt(q_fit))^2))
  schoener_d <- 1 - 0.5 * sum(abs(q_true - q_fit))
  warren_i <- 1 - hell^2
  log_cor <- suppressWarnings(stats::cor(log(pmax(q_true, 1e-300)), log(pmax(q_fit, 1e-300))))

  imp <- if (has_lq) xmaxent_maxent_to_ellipsoid(space, fit = lam_fit, project_spd = project_spd) else NULL
  mu_rmse <- if (!is.null(imp) && all(is.finite(imp$mu))) sqrt(mean((imp$mu - spec$mu)^2)) else NA_real_
  cov_frob <- if (!is.null(imp) && all(is.finite(imp$cov))) {
    sqrt(sum((imp$cov - spec$cov)^2)) / max(sqrt(sum(spec$cov^2)), 1e-15)
  } else {
    NA_real_
  }
  cor_err <- if (!is.null(imp) && all(is.finite(imp$cor))) max(abs(imp$cor - spec$cor)) else NA_real_

  list(
    kl_true_to_fit = kl_tf,
    kl_fit_to_true = kl_ft,
    hellinger = hell,
    schoener_d = schoener_d,
    warren_i = warren_i,
    log_link_cor = log_cor,
    implied_ellipsoid = imp,
    mu_rmse = mu_rmse,
    cov_frobenius_rel = cov_frob,
    cor_max_abs_err = cor_err,
    lambdas_true = lam_true
  )
}

.extract_affine_basis <- function(inf, nm) {
  k <- length(nm)
  vi0 <- match(nm, inf$env_names) - 1L
  j_L <- rep(NA_integer_, k)
  j_Q <- rep(NA_integer_, k)
  c0 <- rep(NA_real_, k)
  cs <- rep(NA_real_, k)
  q_scale <- rep(1, k)

  for (a in seq_len(k)) {
    hl <- which(inf$var_indices == vi0[a] & inf$feature_kinds == "linear")
    hq <- which(inf$var_indices == vi0[a] & inf$feature_kinds == "quadratic")
    if (length(hl) == 1L) {
      j_L[a] <- hl
      c0[a] <- inf$affine_c0[hl]
      cs[a] <- inf$affine_cs[hl]
    }
    if (length(hq) == 1L) {
      j_Q[a] <- hq
      if (is.na(c0[a])) c0[a] <- inf$affine_c0[hq]
      if (is.na(cs[a])) cs[a] <- inf$affine_cs[hq]
      q_scale[a] <- inf$affine_qscale[hq]
    }
  }

  p_idx <- matrix(NA_integer_, nrow = k, ncol = k)
  p_scale <- matrix(1, nrow = k, ncol = k)
  if (k >= 2L) {
    hp <- which(inf$feature_kinds == "product")
    for (idx in hp) {
      a <- match(inf$prod_vi1[idx], vi0)
      b <- match(inf$prod_vi2[idx], vi0)
      if (!is.na(a) && !is.na(b)) {
        lo <- min(a, b)
        hi <- max(a, b)
        p_idx[lo, hi] <- idx
        p_scale[lo, hi] <- inf$affine_pscale[idx]
      }
    }
  }
  list(j_L = j_L, j_Q = j_Q, c0 = c0, cs = cs, q_scale = q_scale, p_idx = p_idx, p_scale = p_scale)
}
