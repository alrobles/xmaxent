.scalar_int <- function(x, name) {
  if (!is.numeric(x) || length(x) != 1L || is.na(x) || !is.finite(x) ||
      abs(x - round(x)) > 0 || abs(x) > 2147483647) {
    stop(sprintf("`%s` must be a single finite integer.", name), call. = FALSE)
  }
  as.integer(x)
}

.scalar_double <- function(x, name) {
  if (!is.numeric(x) || length(x) != 1L || is.na(x) || !is.finite(x)) {
    stop(sprintf("`%s` must be a single finite numeric value.", name), call. = FALSE)
  }
  as.double(x)
}

.scalar_bool <- function(x, name) {
  if (!is.logical(x) || length(x) != 1L || is.na(x)) {
    stop(sprintf("`%s` must be TRUE or FALSE.", name), call. = FALSE)
  }
  x
}

.validate_env_col <- function(col, nm, is_cat = FALSE) {
  if (!is.null(dim(col)) || is.list(col)) {
    stop(sprintf("`env` column '%s' must be a plain numeric vector (not matrix/list).", nm), call. = FALSE)
  }
  if (is_cat && (is.factor(col) || is.character(col))) {
    f <- if (is.factor(col)) col else factor(col)
    if (anyNA(f)) {
      stop(sprintf("`env` categorical column '%s' must not contain NA.", nm), call. = FALSE)
    }
    return(list(values = as.double(as.integer(f)), levels = levels(f)))
  }
  if (is.factor(col) || !is.numeric(col)) {
    stop(sprintf("`env` column '%s' must be a plain numeric vector (not factor/matrix/list).", nm), call. = FALSE)
  }
  v <- as.double(col)
  if (!length(v) || anyNA(v) || !all(is.finite(v))) {
    stop(sprintf("`env` column '%s' must be non-empty and contain only finite numbers.", nm), call. = FALSE)
  }
  list(values = v, levels = NULL)
}

#' List Available Analytical-Gradient Optimizers in `xmaxent`
#'
#' @return Character vector of supported optimizer backend names.
#' @export
#' @examples
#' xmaxent_available_optimizers()
xmaxent_available_optimizers <- function() {
  c(
    "sequential",
    "newton",
    "lkj_vine",
    "fista_bb",
    "owlqn",
    "tmpn_orthant",
    "pseudo_huber",
    "irls_ridge",
    "hadamard",
    "xsolver_prox",
    "xsolver_newton_cg"
  )
}

#' Construct an Extended Maxent Feature Space (`XMaxentSpace`)
#'
#' Builds environmental basis features (`"linear"`, `"quadratic"`, `"hinge"`,
#' `"smooth_hinge"`, `"ispline"`, `"bspline"`, `"nspline"`) in pure Rust.
#'
#' @param env Named list or `data.frame` of numeric environmental vectors.
#' @param sample_indices Integer vector of **0-based** occurrence indices.
#' @param types Character vector of feature classes.
#' @param n_hinges Number of hinge knots (default `10L`).
#' @param n_thresholds Number of threshold knots (default `10L`).
#' @param n_splines Number of spline basis functions per variable (default `6L`).
#' @param spline_degree Polynomial degree for splines (default `3L`).
#' @param bias_weights Optional numeric vector of per-point background weights.
#' @param prior_offsets Optional numeric vector of prior log-offsets.
#' @param scale_env Covariate centering/scaling mode: `"zscore"` (default),
#'   `"maxent"` (classic `[0, 1]` min-max), `"center"`, or `"robust"`.
#' @param categorical Optional character vector of categorical variable names in
#'   `env` (expanded as `Binary` indicators and excluded from products).
#' @param monotone Optional named character vector constraining continuous
#'   variables to monotone I-splines (`"increasing"`, `"decreasing"`, or `"none"`).
#' @param smooth_width Positive smoothing window width multiplier for
#'   `"smooth_hinge"` features (default `1.0`).
#' @param ispline_sign Default sign constraint (`1L`, `0L`, or `-1L`) for
#'   unconstrained `"ispline"` features (default `1L`).
#' @param custom_features Optional [xmaxent_custom_feature()] or list of
#'   custom feature specifications compiled via `xgrad-core`.
#' @return An `XMaxentSpace` object.
#' @export
#' @examples
#' env <- list(bio1 = seq(0, 1, length.out = 20))
#' sp <- xmaxent_space(env, sample_indices = 15:19, types = c("linear", "ispline"), n_splines = 4L)
#' xmaxent_space_info(sp)$num_features
xmaxent_space <- function(
    env,
    sample_indices,
    types = c("linear", "quadratic", "hinge"),
    n_hinges = 10L,
    n_thresholds = 10L,
    n_splines = 6L,
    spline_degree = 3L,
    bias_weights = NULL,
    prior_offsets = NULL,
    scale_env = c("zscore", "maxent", "center", "robust"),
    categorical = NULL,
    monotone = NULL,
    smooth_width = 1.0,
    ispline_sign = 1L,
    custom_features = NULL) {
  scale_env <- match.arg(scale_env)
  if (is.data.frame(env)) {
    env <- as.list(env)
  }
  if (!is.list(env) || length(env) == 0L) {
    stop("`env` must be a non-empty named list or data.frame.", call. = FALSE)
  }
  nms <- names(env)
  if (is.null(nms)) {
    nms <- paste0("var_", seq_along(env))
  }
  cat_mask <- rep(FALSE, length(nms))
  if (!is.null(categorical)) {
    if (!is.character(categorical)) {
      stop("`categorical` must be a character vector of variable names.", call. = FALSE)
    }
    bad_cat <- setdiff(categorical, nms)
    if (length(bad_cat) > 0L) {
      stop(sprintf("categorical variable(s) not found in env: %s", paste(bad_cat, collapse = ", ")), call. = FALSE)
    }
    cat_mask <- nms %in% categorical
  }

  mono_vec <- integer(length(nms))
  if (!is.null(monotone)) {
    if (!is.character(monotone) || is.null(names(monotone))) {
      stop("`monotone` must be a named character vector ('increasing', 'decreasing', 'none').", call. = FALSE)
    }
    idx <- match(names(monotone), nms)
    if (anyNA(idx)) {
      stop(sprintf("monotone variable(s) not found in env: %s", paste(names(monotone)[is.na(idx)], collapse = ", ")), call. = FALSE)
    }
    if (!all(monotone %in% c("increasing", "decreasing", "none"))) {
      stop("`monotone` values must be 'increasing', 'decreasing', or 'none'.", call. = FALSE)
    }
    if (any(cat_mask[idx] & monotone != "none")) {
      stop("categorical variables cannot be monotone.", call. = FALSE)
    }
    mono_vec[idx] <- ifelse(monotone == "increasing", 1L, ifelse(monotone == "decreasing", -1L, 0L))
  }

  sw <- .scalar_double(smooth_width, "smooth_width")
  if (sw <= 0) stop("`smooth_width` must be > 0.", call. = FALSE)
  isign <- .scalar_int(ispline_sign, "ispline_sign")
  if (!(isign %in% c(-1L, 0L, 1L))) stop("`ispline_sign` must be -1L, 0L, or 1L.", call. = FALSE)

  env_clean <- vector("list", length(env))
  names(env_clean) <- nms
  factor_levels <- list()
  for (i in seq_along(env)) {
    parsed <- .validate_env_col(env[[i]], nms[i], is_cat = cat_mask[i])
    env_clean[[i]] <- parsed$values
    if (!is.null(parsed$levels)) {
      factor_levels[[nms[i]]] <- parsed$levels
    }
  }
  n_pts <- length(env_clean[[1L]])
  if (any(lengths(env_clean) != n_pts)) {
    stop("All columns in `env` must have equal length.", call. = FALSE)
  }

  if (!is.numeric(sample_indices) || length(sample_indices) == 0L || anyNA(sample_indices) || !all(is.finite(sample_indices))) {
    stop("`sample_indices` must be a non-empty integer vector without NA.", call. = FALSE)
  }
  occ <- as.integer(sample_indices)
  if (any(occ < 0L | occ >= n_pts)) {
    stop(sprintf("`sample_indices` must be 0-based indices in [0, %d).", n_pts), call. = FALSE)
  }

  bw <- if (is.null(bias_weights)) {
    numeric(0)
  } else {
    b <- as.double(bias_weights)
    if (length(b) != n_pts || anyNA(b) || !all(is.finite(b)) || any(b < 0)) {
      stop("`bias_weights` must have length n_pts with finite non-negative numbers.", call. = FALSE)
    }
    b
  }
  po <- if (is.null(prior_offsets)) {
    numeric(0)
  } else {
    p <- as.double(prior_offsets)
    if (length(p) != n_pts || anyNA(p) || !all(is.finite(p))) {
      stop("`prior_offsets` must have length n_pts with finite numbers.", call. = FALSE)
    }
    p
  }

  sp <- XMaxentSpace$from_env(
    env_clean,
    occ,
    as.character(types),
    .scalar_int(n_hinges, "n_hinges"),
    .scalar_int(n_thresholds, "n_thresholds"),
    .scalar_int(n_splines, "n_splines"),
    .scalar_int(spline_degree, "spline_degree"),
    bw,
    po,
    scale_env,
    sw,
    cat_mask,
    mono_vec,
    isign
  )
  if (!is.null(custom_features)) {
    cf_list <- if (inherits(custom_features, "xmaxent_custom_feature")) {
      list(custom_features)
    } else if (is.list(custom_features)) {
      custom_features
    } else {
      stop("`custom_features` must be an xmaxent_custom_feature or list of them.", call. = FALSE)
    }
    if (length(cf_list) > 0L) {
      ok_cf <- vapply(cf_list, inherits, logical(1L), what = "xmaxent_custom_feature")
      if (!all(ok_cf)) {
        stop("All elements of `custom_features` must inherit from 'xmaxent_custom_feature'.", call. = FALSE)
      }
      xmaxent_append_custom_features_ffi(sp, cf_list)
    }
  }
  if (length(factor_levels) > 0L) {
    attr(sp, "factor_levels") <- factor_levels
  }
  sp
}

#' Return Metadata of an `XMaxentSpace`
#'
#' @param space An `XMaxentSpace` object from [xmaxent_space()].
#' @return Named list with `num_points`, `num_samples`, `num_features`,
#'   `feature_names`, `feature_kinds`, `sign_constraints`, `requires_group`,
#'   and `var_indices`.
#' @export
#' @examples
#' sp <- xmaxent_space(list(x = seq(0, 1, length.out = 20)), 15:19, types = "linear")
#' xmaxent_space_info(sp)$num_points
xmaxent_space_info <- function(space) {
  space$info()
}

#' Set Feature Weights (`lambdas`) on an `XMaxentSpace`
#'
#' @param space An `XMaxentSpace` object.
#' @param lambdas Numeric vector of length `num_features`.
#' @return Invisibly returns `space`.
#' @export
#' @examples
#' sp <- xmaxent_space(list(x = seq(0, 1, length.out = 20)), 15:19, types = "linear")
#' xmaxent_set_lambdas(sp, 0.5)
xmaxent_set_lambdas <- function(space, lambdas) {
  if (!is.numeric(lambdas) || anyNA(lambdas) || !all(is.finite(lambdas))) {
    stop("`lambdas` must be finite numeric values without NA.", call. = FALSE)
  }
  space$set_lambdas(as.double(lambdas))
  invisible(space)
}

.resolve_groups <- function(penalty, groups, inf) {
  J <- inf$num_features
  if (!(penalty %in% c("group", "group_mcp", "group_scad"))) {
    if (any(inf$requires_group)) {
      stop("bspline/nspline features require penalty = 'group', 'group_mcp', or 'group_scad'.", call. = FALSE)
    }
    return(integer(0))
  }
  if (is.null(groups)) {
    g <- ifelse(inf$sign_constraints != 0L, -1L, inf$var_indices)
    return(as.integer(g))
  }
  g <- as.integer(groups)
  if (length(g) != J) {
    stop(sprintf("`groups` length (%d) must equal num_features (%d).", length(g), J), call. = FALSE)
  }
  g[is.na(g)] <- -1L
  g
}

.resolve_nonconvex_gamma <- function(gamma) {
  if (is.null(gamma)) 0.0 else .scalar_double(gamma, "gamma")
}

#' Fit an Extended MaxEnt Model Using Any Analytical-Gradient Route
#'
#' @param space An `XMaxentSpace` object from [xmaxent_space()].
#' @param optimizer One of [xmaxent_available_optimizers()].
#' @param penalty Penalty family: `"lasso"` (default), `"group"`, `"mcp"`,
#'   `"scad"`, `"group_mcp"`, or `"group_scad"`.
#' @param groups Optional integer vector of group IDs (`NA` / `-1` = ungrouped).
#' @param max_iter Maximum outer iterations (default `500L`).
#' @param convergence Objective tolerance (default `1e-5`).
#' @param beta_multiplier Regularization multiplier (default `1.0`).
#' @param min_deviation Minimum sample deviation floor (default `0.001`).
#' @param lbfgs_memory L-BFGS history size for `owlqn`/`hadamard` (default `15L`).
#' @param gradient_tolerance KKT sup-norm tolerance (default `1e-6`).
#' @param newton_working_set Use active working set in `newton`/`lkj_vine` (default `TRUE`).
#' @param hessian_refresh Outer iterations per exact Hessian rebuild (default `1L`).
#' @param cg_switch_threshold Working-set size switching `newton` to matrix-free CG (default `512L`).
#' @param smoothing_eps Smoothing epsilon for `pseudo_huber` (default `1e-4`).
#' @param homotopy Use `eps -> 0` continuation in `pseudo_huber` (default `TRUE`).
#' @param polish_cd Apply active-set CD polish after `pseudo_huber` homotopy (default `TRUE`).
#' @param precondition Equilibrate feature variance scales internally (default `TRUE`).
#' @param vine_rank Maximum pivoted C-vine rank for `lkj_vine` (default `32L`).
#' @param lkj_eta LKJ partial-correlation shrinkage parameter (> 1 shrinks, default `1.05`).
#' @param fixed_at_zero Optional logical vector pinning features at `0`.
#' @param alpha Elastic-Net mixing parameter in `[0, 1]` (`1.0` = pure L1/Group,
#'   `< 1` adds scale-invariant ridge `0.5 * (1 - alpha) * beta_tilde * x^2`).
#' @param gamma Concavity parameter for `"mcp"` (`> 1`, default `3.0`) or
#'   `"scad"` (`> 2`, default `3.7`). `NULL` uses the standard default.
#' @param lla_steps Number of Local Linear Approximation stages for non-convex
#'   penalties (default `12L`).
#' @param nonconvex_tau Tail penalty floor in `[0, 1]` for MCP/SCAD (default `0.02`).
#' @param anderson_memory Anderson Type-II acceleration history size for `fista_bb`
#'   (`0L` disables, default `5L`).
#' @param reg_schedule Regularization schedule: `"uniform"` (default) or `"java"`
#'   (Phillips & Dudik 2008 per-class multipliers).
#' @return An `xmaxent_fit` object.
#' @export
#' @examples
#' env <- list(x = seq(0, 1, length.out = 40))
#' sp <- xmaxent_space(env, 30:39, types = c("linear", "quadratic"))
#' fit <- xmaxent_fit(sp, optimizer = "newton")
#' fit$converged
xmaxent_fit <- function(
    space,
    optimizer = c(
      "newton", "lkj_vine", "fista_bb", "owlqn", "tmpn_orthant",
      "pseudo_huber", "irls_ridge", "hadamard", "xsolver_prox",
      "xsolver_newton_cg", "sequential"
    ),
    penalty = c("lasso", "group", "mcp", "scad", "group_mcp", "group_scad"),
    groups = NULL,
    max_iter = 500L,
    convergence = 1e-5,
    beta_multiplier = 1.0,
    min_deviation = 0.001,
    lbfgs_memory = 15L,
    gradient_tolerance = 1e-6,
    newton_working_set = TRUE,
    hessian_refresh = 1L,
    cg_switch_threshold = 512L,
    smoothing_eps = 1e-4,
    homotopy = TRUE,
    polish_cd = TRUE,
    precondition = TRUE,
    vine_rank = 32L,
    lkj_eta = 1.05,
    fixed_at_zero = NULL,
    alpha = 1.0,
    gamma = NULL,
    lla_steps = 12L,
    nonconvex_tau = 0.02,
    anderson_memory = 5L,
    reg_schedule = c("uniform", "java")) {
  optimizer <- match.arg(optimizer)
  penalty <- match.arg(penalty)
  reg_schedule <- match.arg(reg_schedule)
  inf <- space$info()
  J <- inf$num_features

  alp <- .scalar_double(alpha, "alpha")
  if (optimizer == "sequential") {
    if (!identical(inf$scale_env, "maxent")) {
      stop("`sequential` requires scale_env = 'maxent' ([0, 1] features); use another optimizer for centered/scaled spaces.", call. = FALSE)
    }
    if (any(inf$sign_constraints != 0L) || any(inf$requires_group) || penalty != "lasso" || alp < 1.0) {
      stop("`sequential` does not support sign constraints, groups, non-lasso penalties, or alpha < 1.", call. = FALSE)
    }
  }

  grp_vec <- .resolve_groups(penalty, groups, inf)
  faz <- if (is.null(fixed_at_zero)) {
    logical(0)
  } else {
    if (!is.logical(fixed_at_zero) || length(fixed_at_zero) != J || anyNA(fixed_at_zero)) {
      stop("`fixed_at_zero` must be a logical vector of length num_features without NA.", call. = FALSE)
    }
    fixed_at_zero
  }

  res <- space$optimize(
    as.character(optimizer)[1L],
    as.character(penalty)[1L],
    .scalar_int(max_iter, "max_iter"),
    .scalar_double(convergence, "convergence"),
    .scalar_double(beta_multiplier, "beta_multiplier"),
    .scalar_double(min_deviation, "min_deviation"),
    .scalar_int(lbfgs_memory, "lbfgs_memory"),
    .scalar_double(gradient_tolerance, "gradient_tolerance"),
    .scalar_bool(newton_working_set, "newton_working_set"),
    .scalar_int(hessian_refresh, "hessian_refresh"),
    .scalar_int(cg_switch_threshold, "cg_switch_threshold"),
    .scalar_double(smoothing_eps, "smoothing_eps"),
    .scalar_bool(homotopy, "homotopy"),
    .scalar_bool(polish_cd, "polish_cd"),
    .scalar_bool(precondition, "precondition"),
    .scalar_int(vine_rank, "vine_rank"),
    .scalar_double(lkj_eta, "lkj_eta"),
    faz,
    grp_vec,
    alp,
    .resolve_nonconvex_gamma(gamma),
    .scalar_int(lla_steps, "lla_steps"),
    .scalar_double(nonconvex_tau, "nonconvex_tau"),
    .scalar_int(anderson_memory, "anderson_memory"),
    identical(reg_schedule, "java")
  )
  .attach_fit_ic(res, inf)
}
