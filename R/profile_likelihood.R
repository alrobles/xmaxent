#' Extract Quadratic Niche Parameters from an Unpenalized Maxent Refit
#'
#' Summarize each continuous predictor's quadratic response in its original
#' environmental units as an S3 `"xmaxent_niche"` object that can be passed
#' directly to [xmaxent_profile_likelihood()] to profile the likelihood around
#' the fitted optimum or breadth.
#'
#' @param space An `XMaxentSpace` object used for `refit`.
#' @param refit A converged, non-separated, full-rank [xmaxent_refit()] from
#'   `space`.
#' @return An object of class `c("xmaxent_niche", "list")` containing `space`,
#'   `refit`, and `parameters` (`variable`, `min`, `max`, `linear`, `quadratic`,
#'   `optimum`, `breadth`, `interior_peak`, and `status`).
#' @seealso [xmaxent_profile_likelihood()], [xmaxent_vsp()]
#' @export
#' @examples
#' env <- list(temp = seq(10, 26, length.out = 100))
#' sp_v <- xmaxent_vsp(env, optimum = c(temp = 18), breadth = c(temp = 2.5), n = 120L)
#' sp <- xmaxent_space(sp_v$env_vals, sp_v$sample_indices, types = c("linear", "quadratic"))
#' fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.05)
#' mle <- xmaxent_refit(sp, fit)
#' niche <- xmaxent_niche(sp, mle)
#' niche$parameters
xmaxent_niche <- function(space, refit) {
  .check_profile_refit(space, refit)
  inf <- space$info()
  vars <- inf$env_names[!inf$is_categorical]
  rows <- lapply(vars, function(v) .summarize_niche_var(inf, refit, v))
  params <- if (length(rows)) do.call(rbind, rows) else data.frame()
  rownames(params) <- NULL
  structure(
    list(space = space, refit = refit, parameters = params),
    class = c("xmaxent_niche", "list")
  )
}

.niche_var_bounds_info <- function(inf, v) {
  vi <- match(v, inf$env_names)
  c(inf$var_mins[vi], inf$var_maxs[vi])
}

.niche_affine_for_var <- function(inf, j_L, j_Q) {
  c0 <- inf$affine_c0[j_L]
  cs <- inf$affine_cs[j_L]
  q_scale <- inf$affine_qscale[j_Q]
  list(c0 = c0, cs = cs, q_scale = q_scale)
}

.summarize_niche_var <- function(inf, refit, v) {
  bounds <- .niche_var_bounds_info(inf, v)
  a <- bounds[1L]
  b <- bounds[2L]
  vi0 <- match(v, inf$env_names) - 1L
  act_idx <- refit$active + 1L
  act_vi <- inf$var_indices[act_idx]
  act_kinds <- inf$feature_kinds[act_idx]
  act_var <- (act_vi == vi0)
  has_prod <- any(inf$prod_vi1[act_idx] == vi0 | inf$prod_vi2[act_idx] == vi0)
  mle <- refit$lambdas[act_idx]

  if (has_prod || any(act_var & !(act_kinds %in% c("linear", "quadratic")))) {
    return(data.frame(
      variable = v, min = a, max = b, linear = NA_real_,
      quadratic = NA_real_, optimum = NA_real_, breadth = NA_real_,
      interior_peak = FALSE, status = "non_quadratic_basis",
      stringsAsFactors = FALSE
    ))
  }
  j_L <- which(act_var & act_kinds == "linear")
  j_Q <- which(act_var & act_kinds == "quadratic")
  L_val <- if (length(j_L) == 1L) mle[j_L] else 0
  Q_val <- if (length(j_Q) == 1L) mle[j_Q] else 0
  if (length(j_Q) != 1L) {
    st <- "inactive_quadratic"
  } else if (length(j_L) != 1L) {
    st <- "inactive_linear"
  } else if (Q_val >= 0) {
    st <- "convex_response"
  } else {
    st <- "concave"
  }
  if (st != "concave") {
    return(data.frame(
      variable = v, min = a, max = b, linear = L_val,
      quadratic = Q_val, optimum = NA_real_, breadth = NA_real_,
      interior_peak = FALSE, status = st, stringsAsFactors = FALSE
    ))
  }
  af <- .niche_affine_for_var(inf, act_idx[j_L], act_idx[j_Q])
  opt <- af$c0 - af$cs * af$q_scale * L_val / (2 * Q_val)
  wid <- af$cs * sqrt(af$q_scale / (-2 * Q_val))
  inside <- (opt > a) && (opt < b)
  st_fin <- if (inside) "interior_peak" else "peak_outside_support"
  data.frame(
    variable = v, min = a, max = b, linear = L_val,
    quadratic = Q_val, optimum = opt, breadth = wid,
    interior_peak = inside, status = st_fin, stringsAsFactors = FALSE
  )
}

#' Profile the Unpenalized Event Log-Likelihood Around an MLE
#'
#' Evaluates the profile log-likelihood of a converged, full-rank unpenalized
#' Maxent refit by fixing one target quantity at each candidate grid value and
#' re-optimizing all remaining active parameters.
#'
#' @param x Either an [xmaxent_niche()] object or an `XMaxentSpace` object.
#' @param ... Arguments passed to methods.
#' @return Named list with `feature`, `target`, `parameter`, `estimate`, `se`,
#'   `curvature`, and `table` (plus `variable`, `identifiable`, `interior_peak`,
#'   `status`, `ci`, and `support_range` for `"optimum"`/`"breadth"`).
#' @seealso [xmaxent_niche()], [xmaxent_refit()], [xmaxent_vsp()]
#' @examples
#' env <- list(temp = seq(10, 26, length.out = 80))
#' vsp <- xmaxent_vsp(env, optimum = c(temp = 18), breadth = c(temp = 2.5), n = 60L)
#' sp <- xmaxent_space(vsp$env_vals, vsp$sample_indices, types = c("linear", "quadratic"))
#' fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.05)
#' mle <- xmaxent_refit(sp, fit)
#' pl <- xmaxent_profile_likelihood(xmaxent_niche(sp, mle), target = "temp")
#' pl$estimate
#' @export
xmaxent_profile_likelihood <- function(x, ...) {
  UseMethod("xmaxent_profile_likelihood")
}

#' @rdname xmaxent_profile_likelihood
#' @param target For `parameter = "coefficient"`, the active feature name; for
#'   `"optimum"` or `"breadth"`, the environmental variable name.
#' @param parameter Quantity to profile: `"coefficient"`, `"optimum"`, or
#'   `"breadth"`.
#' @param grid Optional finite numeric grid values (MLE is always included).
#' @param level Confidence level in `(0, 1)` for likelihood-ratio CI (default `0.95`).
#' @export
xmaxent_profile_likelihood.xmaxent_niche <- function(
    x,
    target,
    parameter = c("optimum", "breadth", "coefficient"),
    grid = NULL,
    level = 0.95,
    ...) {
  parameter <- match.arg(parameter)
  xmaxent_profile_likelihood.default(
    x$space, x$refit, target = target,
    parameter = parameter, grid = grid, level = level, ...
  )
}

#' @rdname xmaxent_profile_likelihood
#' @param refit A converged, non-separated, full-rank [xmaxent_refit()] from `x`.
#' @export
xmaxent_profile_likelihood.default <- function(
    x,
    refit,
    target,
    parameter = c("coefficient", "optimum", "breadth"),
    grid = NULL,
    level = 0.95,
    ...) {
  parameter <- match.arg(parameter)
  if (parameter == "coefficient") {
    return(.profile_likelihood_coef(x, refit, target, grid))
  }
  .profile_likelihood_ecological(x, refit, target, parameter, grid, level)
}

.check_profile_refit <- function(space, refit) {
  ok_refit <- isTRUE(attr(refit, "refit")) && isTRUE(refit$converged) &&
    identical(refit$separation_suspected, FALSE)
  if (!ok_refit) {
    stop("A converged, non-separated unpenalized xmaxent_refit() is required.", call. = FALSE)
  }
  if (!length(refit$active) || refit$rank != length(refit$active)) {
    stop("Profile likelihood requires a non-empty, full-rank active set.", call. = FALSE)
  }
  if (!identical(refit$experiment_key, space$info()$experiment_key)) {
    stop("`refit` and `space` must describe the same experiment.", call. = FALSE)
  }
}

.profile_objective <- function(space, refit) {
  pd <- space$profile_data(as.integer(refit$active))
  X <- matrix(pd$design, nrow = pd$n_pts, ncol = pd$n_active)
  events <- pd$events + 1L
  mle <- refit$lambdas[refit$active + 1L]
  eta <- drop(X %*% mle) + pd$log_offset
  centered <- eta - max(eta)
  logp <- centered - log(sum(exp(centered)))
  obs <- colMeans(X[events, , drop = FALSE])
  n <- length(events)
  p <- exp(logp)
  info <- n * crossprod(sweep(X, 2L, drop(crossprod(p, X)), "-") * sqrt(p))
  if (!isTRUE(all.equal(info, refit$information, tolerance = 1e-6, check.attributes = FALSE)) ||
      !isTRUE(all.equal(sum(logp[events]), refit$loglik, tolerance = 1e-8))) {
    stop("Feature design or event distribution does not match the refit maximum.", call. = FALSE)
  }
  function(delta, gradient = FALSE) {
    v <- logp + drop(X %*% delta)
    shift <- max(v)
    e <- exp(v - shift)
    if (gradient) return(drop(crossprod(e / sum(e), X)) - obs)
    shift + log(sum(e)) - sum(obs * delta)
  }
}

.profile_point <- function(value, j, mle, objective, n) {
  delta <- numeric(length(mle))
  delta[j] <- value - mle[j]
  if (delta[j] == 0) return(0)
  at <- function(par, gradient) {
    delta[-j] <- par
    val <- objective(delta, gradient)
    if (gradient) val[-j] else val
  }
  if (length(mle) > 1L) {
    opt <- stats::optim(
      delta[-j],
      function(p) at(p, FALSE),
      function(p) at(p, TRUE),
      method = "BFGS",
      control = list(reltol = 1e-13, maxit = 300L)
    )
    if (opt$convergence != 0L || max(abs(at(opt$par, TRUE))) > 1e-6) return(NA_real_)
    delta[-j] <- opt$par
  }
  -objective(delta) * n
}

.profile_likelihood_coef <- function(space, refit, feature, grid = NULL) {
  .check_profile_refit(space, refit)
  inf <- space$info()
  act_idx <- refit$active + 1L
  if (any(inf$sign_constraints[act_idx] != 0L)) {
    stop("Cannot profile sign-constrained active features.", call. = FALSE)
  }
  j <- which(inf$feature_names[act_idx] %in% feature)
  if (!is.character(feature) || length(feature) != 1L || length(j) != 1L) {
    stop("`target` must name one active coefficient.", call. = FALSE)
  }
  objective <- .profile_objective(space, refit)
  mle <- refit$lambdas[act_idx]
  se <- sqrt(refit$vcov[j, j])
  if (is.null(grid)) grid <- mle[j] + se * seq(-3, 3, length.out = 25L)
  if (!is.numeric(grid) || !length(grid) || any(!is.finite(grid))) {
    stop("`grid` must contain finite numeric values.", call. = FALSE)
  }
  grid <- sort(unique(c(mle[j], grid)))
  rel <- vapply(grid, .profile_point, numeric(1), j = j, mle = mle, objective = objective, n = refit$nobs)
  tab <- data.frame(
    value = grid, loglik = refit$loglik + rel, relative = rel,
    converged = is.finite(rel), stringsAsFactors = FALSE
  )
  list(
    feature = feature, target = feature, parameter = "coefficient",
    estimate = mle[j], se = se, curvature = -1 / se^2, table = tab
  )
}

.profile_likelihood_ecological <- function(space, refit, variable, parameter, grid = NULL, level = 0.95) {
  .check_profile_refit(space, refit)
  if (!is.character(variable) || length(variable) != 1L || !nzchar(variable)) {
    stop("`target` must be a single non-empty variable name.", call. = FALSE)
  }
  if (!is.numeric(level) || length(level) != 1L || !is.finite(level) || level <= 0 || level >= 1) {
    stop("`level` must be strictly between 0 and 1.", call. = FALSE)
  }
  inf <- space$info()
  vi <- match(variable, inf$env_names)
  if (is.na(vi)) stop(sprintf("Variable '%s' is not present in space.", variable), call. = FALSE)
  act_idx <- refit$active + 1L
  if (any(inf$sign_constraints[act_idx] != 0L)) {
    stop("Cannot profile sign-constrained active features.", call. = FALSE)
  }
  vi0 <- vi - 1L
  act_var <- (inf$var_indices[act_idx] == vi0)
  has_prod <- any(inf$prod_vi1[act_idx] == vi0 | inf$prod_vi2[act_idx] == vi0)
  act_kinds <- inf$feature_kinds[act_idx]
  if (has_prod || any(act_var & !(act_kinds %in% c("linear", "quadratic")))) {
    stop("Ecological profiling requires variable to enter only via univariate linear and quadratic features (no active product interactions).", call. = FALSE)
  }
  bounds <- c(inf$var_mins[vi], inf$var_maxs[vi])
  j_L <- which(act_var & act_kinds == "linear")
  j_Q <- which(act_var & act_kinds == "quadratic")
  mle <- refit$lambdas[act_idx]
  early <- if (length(j_Q) != 1L) {
    "inactive_quadratic"
  } else if (length(j_L) != 1L) {
    "inactive_linear"
  } else if (mle[j_Q] >= 0) {
    "convex_response"
  } else {
    NULL
  }
  label <- paste0(variable, "_", parameter)
  if (!is.null(early)) {
    return(list(
      feature = label, target = variable, variable = variable, parameter = parameter,
      identifiable = FALSE, interior_peak = FALSE, status = early,
      estimate = NA_real_, se = NA_real_, curvature = NA_real_,
      ci = c(NA_real_, NA_real_), support_range = bounds,
      table = data.frame(value = numeric(0), loglik = numeric(0),
                         relative = numeric(0), converged = logical(0))
    ))
  }

  objective <- .profile_objective(space, refit)
  n <- refit$nobs
  af <- .niche_affine_for_var(inf, act_idx[j_L], act_idx[j_Q])
  L_hat <- mle[j_L]
  Q_hat <- mle[j_Q]
  mu_hat <- af$c0 - af$cs * af$q_scale * L_hat / (2 * Q_hat)
  sigma_hat <- af$cs * sqrt(af$q_scale / (-2 * Q_hat))
  crit <- -stats::qchisq(level, df = 1) / 2
  q0_info <- .niche_q0_states(j_L, j_Q, mle, objective, n)

  if (parameter == "breadth") {
    se <- (sigma_hat^3 / (af$cs^2 * af$q_scale)) * sqrt(refit$vcov[j_Q, j_Q])
    eval_fn_br <- function(s) {
      if (!is.finite(s) || s <= 0) return(NA_real_)
      .profile_point(-(af$cs^2 * af$q_scale) / (2 * s^2), j_Q, mle, objective, n)
    }
    if (is.null(grid)) grid <- seq(max(sigma_hat * 0.25, sigma_hat - 3 * se), sigma_hat + 3 * se, length.out = 25L)
    if (!is.numeric(grid) || any(!is.finite(grid)) || any(grid <= 0)) {
      stop("`breadth` grid must contain finite positive values.", call. = FALSE)
    }
    ci <- .niche_ci_breadth(sigma_hat, se, crit, eval_fn_br, q0_info$rel_q0)
    est <- sigma_hat
    eval_fn <- eval_fn_br
  } else {
    g_mu <- c(
      -af$cs * af$q_scale / (2 * Q_hat),
      af$cs * af$q_scale * L_hat / (2 * Q_hat^2)
    )
    vcov_lq <- refit$vcov[c(j_L, j_Q), c(j_L, j_Q), drop = FALSE]
    se <- sqrt(max(0, drop(crossprod(g_mu, vcov_lq %*% g_mu))))
    eval_fn_opt <- function(m) {
      .niche_optimum_point((m - af$c0) / (af$cs * af$q_scale), j_L, j_Q, mle, objective, n, q0_info)
    }
    if (is.null(grid)) grid <- mu_hat + se * seq(-3, 3, length.out = 25L)
    if (!is.numeric(grid) || any(!is.finite(grid))) {
      stop("`optimum` grid must contain finite numeric values.", call. = FALSE)
    }
    ci <- .niche_ci_optimum(mu_hat, max(se, 0.05 * af$cs), crit, eval_fn_opt, q0_info)
    est <- mu_hat
    eval_fn <- eval_fn_opt
  }

  grid <- sort(unique(c(est, grid)))
  rel <- vapply(grid, eval_fn, numeric(1))
  tab <- data.frame(
    value = grid, loglik = refit$loglik + rel, relative = rel,
    converged = is.finite(rel), stringsAsFactors = FALSE
  )
  interior_peak <- (mu_hat > bounds[1L]) && (mu_hat < bounds[2L])
  status <- if (!interior_peak) "peak_outside_support" else if (any(!is.finite(ci))) "unbounded_ci" else "interior_peak"
  list(
    feature = label, target = variable, variable = variable, parameter = parameter,
    identifiable = (status == "interior_peak"), interior_peak = interior_peak,
    status = status, estimate = est, se = se, curvature = -1 / se^2,
    ci = ci, support_range = bounds, table = tab
  )
}

.niche_q0_states <- function(j_L, j_Q, mle, objective, n) {
  p <- length(mle)
  nuis <- setdiff(seq_len(p), c(j_L, j_Q))
  delta_flat <- -mle
  if (length(nuis) > 0L) {
    opt_f <- stats::optim(
      rep(0, length(nuis)),
      function(par) { delta_flat[nuis] <- par; objective(delta_flat, FALSE) },
      function(par) { delta_flat[nuis] <- par; objective(delta_flat, TRUE)[nuis] },
      method = "BFGS", control = list(reltol = 1e-13, maxit = 300L)
    )
    if (opt_f$convergence == 0L) delta_flat[nuis] <- opt_f$par
  }
  rel_flat <- -objective(delta_flat, FALSE) * n
  g_flat <- objective(delta_flat, TRUE)

  keep_q0 <- setdiff(seq_len(p), j_Q)
  delta_q0 <- numeric(p)
  delta_q0[j_Q] <- -mle[j_Q]
  opt_q0 <- stats::optim(
    rep(0, length(keep_q0)),
    function(par) { delta_q0[keep_q0] <- par; objective(delta_q0, FALSE) },
    function(par) { delta_q0[keep_q0] <- par; objective(delta_q0, TRUE)[keep_q0] },
    method = "BFGS", control = list(reltol = 1e-13, maxit = 300L)
  )
  if (opt_q0$convergence == 0L) delta_q0[keep_q0] <- opt_q0$par
  list(
    rel_flat = rel_flat,
    g_flat = g_flat,
    rel_q0 = -objective(delta_q0, FALSE) * n,
    L_q0 = mle[j_L] + delta_q0[j_L]
  )
}

.niche_optimum_point <- function(z0, j_L, j_Q, mle, objective, n, q0_info) {
  d_q_at_zero <- -2 * z0 * q0_info$g_flat[j_L] + q0_info$g_flat[j_Q]
  if (is.finite(d_q_at_zero) && d_q_at_zero <= 0) return(q0_info$rel_flat)
  nuis <- setdiff(seq_len(length(mle)), c(j_L, j_Q))
  make_delta <- function(par) {
    q_val <- par[1L]
    lam <- mle
    lam[j_L] <- -2 * z0 * q_val
    lam[j_Q] <- q_val
    if (length(nuis) > 0L) lam[nuis] <- par[-1L]
    lam - mle
  }
  fn <- function(par) objective(make_delta(par), FALSE)
  gr <- function(par) {
    g <- objective(make_delta(par), TRUE)
    c(-2 * z0 * g[j_L] + g[j_Q], g[nuis])
  }
  opt <- stats::optim(c(mle[j_Q], mle[nuis]), fn, gr, method = "BFGS",
                      control = list(reltol = 1e-13, maxit = 300L))
  if (opt$convergence != 0L || max(abs(gr(opt$par))) > 1e-6) return(NA_real_)
  if (opt$par[1L] >= 0) return(q0_info$rel_flat)
  -opt$value * n
}

.niche_ci_breadth <- function(est, se, crit, eval_fn, rel_q0) {
  step_lo <- max(min(se, 0.4 * est), 0.05 * est)
  lo <- .niche_halve_below(max(est - step_lo, est * 0.5), crit, eval_fn)
  lower <- .niche_solve_bracket(lo, est, crit, eval_fn, NA_real_, 1e-6 * est)
  if (!is.finite(rel_q0) || rel_q0 >= crit) return(c(lower, Inf))
  hi <- .niche_expand_ray(est, max(se, 0.1 * est), 1, crit, eval_fn)
  upper <- .niche_solve_bracket(est, hi, crit, eval_fn, Inf, 1e-6 * est)
  c(lower, upper)
}

.niche_ci_optimum <- function(est, step, crit, eval_fn, q0_info) {
  asym_left <- if (q0_info$L_q0 <= 0) q0_info$rel_q0 else q0_info$rel_flat
  asym_right <- if (q0_info$L_q0 >= 0) q0_info$rel_q0 else q0_info$rel_flat
  tol <- 1e-6 * max(1, abs(est))
  lower <- -Inf
  if (is.finite(asym_left) && asym_left < crit) {
    lo <- .niche_expand_ray(est, step, -1, crit, eval_fn)
    lower <- .niche_solve_bracket(lo, est, crit, eval_fn, -Inf, tol)
  }
  upper <- Inf
  if (is.finite(asym_right) && asym_right < crit) {
    hi <- .niche_expand_ray(est, step, 1, crit, eval_fn)
    upper <- .niche_solve_bracket(est, hi, crit, eval_fn, Inf, tol)
  }
  c(lower, upper)
}

.niche_halve_below <- function(lo, crit, eval_fn) {
  for (k in seq_len(40L)) {
    v <- eval_fn(lo)
    if (is.finite(v) && v < crit) return(lo)
    lo <- lo * 0.5
  }
  lo
}

.niche_expand_ray <- function(est, step, dir_sgn, crit, eval_fn) {
  pt <- est + dir_sgn * step
  for (k in seq_len(40L)) {
    v <- eval_fn(pt)
    if (is.finite(v) && v < crit) return(pt)
    pt <- est + 2 * (pt - est)
  }
  pt
}

.niche_solve_bracket <- function(a, b, crit, eval_fn, fallback, tol) {
  va <- eval_fn(a)
  vb <- eval_fn(b)
  if (!is.finite(va) || !is.finite(vb) || min(va, vb) >= crit) return(fallback)
  stats::uniroot(function(x) eval_fn(x) - crit, c(a, b), tol = tol)$root
}
