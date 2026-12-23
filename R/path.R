#' Compute Closed-Form `beta_max` Threshold for Null Entry
#'
#' Computes the exact smallest `beta_multiplier` at which `lambda = 0` satisfies
#' the global KKT stationarity conditions (supporting Lasso, Group-Lasso, sign
#' constraints, and Elastic-Net `alpha > 0`).
#'
#' @param space An `XMaxentSpace` object.
#' @param penalty Penalty family: `"lasso"`, `"group"`, `"mcp"`, `"scad"`,
#'   `"group_mcp"`, or `"group_scad"`.
#' @param groups Optional integer vector of group IDs.
#' @param alpha Elastic-Net mixing parameter in `(0, 1]` (default `1.0`).
#' @param min_deviation Minimum sample deviation floor (default `0.001`).
#' @param fixed_at_zero Optional logical vector pinning features at `0`.
#' @param reg_schedule Regularization schedule: `"uniform"` (default) or `"java"`.
#' @return Numeric scalar `beta_max`.
#' @export
#' @examples
#' env <- list(bio1 = seq(0, 1, length.out = 50))
#' sp <- xmaxent_space(env, 35:49, types = "linear")
#' xmaxent_beta_max(sp)
xmaxent_beta_max <- function(
    space,
    penalty = c("lasso", "group", "mcp", "scad", "group_mcp", "group_scad"),
    groups = NULL,
    alpha = 1.0,
    min_deviation = 0.001,
    fixed_at_zero = NULL,
    reg_schedule = c("uniform", "java")) {
  penalty <- match.arg(penalty)
  reg_schedule <- match.arg(reg_schedule)
  inf <- space$info()
  J <- inf$num_features
  grp_vec <- .resolve_groups(penalty, groups, inf)
  faz <- if (is.null(fixed_at_zero)) {
    logical(0)
  } else {
    if (!is.logical(fixed_at_zero) || length(fixed_at_zero) != J || anyNA(fixed_at_zero)) {
      stop("`fixed_at_zero` must be a logical vector of length num_features without NA.", call. = FALSE)
    }
    fixed_at_zero
  }
  space$beta_max(
    .scalar_double(min_deviation, "min_deviation"),
    .scalar_double(alpha, "alpha"),
    faz,
    grp_vec,
    identical(reg_schedule, "java")
  )
}

#' Fit a Warm-Started Regularization Path with Strong-Rule Screening & IC Selection
#'
#' @param space An `XMaxentSpace` object.
#' @param betas Optional numeric vector of positive `beta_multiplier` values. If
#'   `NULL` (default), generates a log-spaced grid of `n_betas` values from
#'   `beta_max` down to `beta_min_ratio * beta_max`.
#' @param n_betas Number of auto-generated `betas` when `betas = NULL` (default `20L`).
#' @param beta_min_ratio Ratio `beta_min / beta_max` when `betas = NULL` (default `0.01`).
#' @param optimizer Optimizer backend (default `"newton"`).
#' @param penalty Penalty family: `"lasso"` (default), `"group"`, `"mcp"`,
#'   `"scad"`, `"group_mcp"`, or `"group_scad"`.
#' @param groups Optional integer vector of group IDs.
#' @param type `"relaxed"` (default) or `"penalized"`.
#' @param criterion `"AICc"` (default), `"AIC"`, or `"BIC"`.
#' @param max_iter Max iterations per step (default `500L`).
#' @param include_null Logical; if `TRUE` (default), include the intercept/exposure-only
#'   null model (`df = 0`) as an eligible candidate in IC selection.
#' @param strong_rule Logical; if `TRUE` (default), use sequential Strong-Rule
#'   screening with exact global KKT certification along the path.
#' @param convergence Objective tolerance (default `1e-5`).
#' @param min_deviation Minimum sample deviation floor (default `0.001`).
#' @param lbfgs_memory L-BFGS history size (default `15L`).
#' @param gradient_tolerance KKT sup-norm tolerance (default `1e-6`).
#' @param newton_working_set Use active working set (default `TRUE`).
#' @param hessian_refresh Outer iterations per Hessian rebuild (default `1L`).
#' @param cg_switch_threshold CG switch threshold (default `512L`).
#' @param smoothing_eps Smoothing epsilon for `pseudo_huber` (default `1e-4`).
#' @param homotopy Use continuation in `pseudo_huber` (default `TRUE`).
#' @param polish_cd Apply CD polish in `pseudo_huber` (default `TRUE`).
#' @param precondition Equilibrate feature variance scales internally (default `TRUE`).
#' @param vine_rank Maximum pivoted C-vine rank for `lkj_vine` (default `32L`).
#' @param lkj_eta LKJ shrinkage parameter (default `1.05`).
#' @param fixed_at_zero Optional logical vector pinning features at `0`.
#' @param alpha Elastic-Net mixing parameter in `[0, 1]` (default `1.0`).
#' @param gamma Concavity parameter for MCP/SCAD (`NULL` uses default).
#' @param lla_steps Number of LLA stages for MCP/SCAD (default `3L`).
#' @param nonconvex_tau Tail penalty floor for MCP/SCAD (default `0.02`).
#' @param anderson_memory Anderson acceleration history for `fista_bb` (default `5L`).
#' @param reg_schedule Regularization schedule: `"uniform"` (default) or `"java"`.
#' @return An `xmaxent_path` object with `table`, `fits`, `refits`, `beta_max`,
#'   and `selected`.
#' @export
#' @examples
#' set.seed(1)
#' env <- list(bio1 = rnorm(80), bio12 = rnorm(80))
#' env$bio1[61:80] <- env$bio1[61:80] + 1.5
#' sp <- xmaxent_space(env, 60:79, types = c("linear", "quadratic"))
#' p <- xmaxent_path(sp, betas = c(2, 1, 0.5), type = "penalized")
#' p$selected
xmaxent_path <- function(
    space,
    betas = NULL,
    n_betas = 20L,
    beta_min_ratio = 0.01,
    optimizer = "newton",
    penalty = c("lasso", "group", "mcp", "scad", "group_mcp", "group_scad"),
    groups = NULL,
    type = c("relaxed", "penalized"),
    criterion = c("AICc", "AIC", "BIC"),
    max_iter = 500L,
    include_null = TRUE,
    strong_rule = TRUE,
    convergence = 1e-5,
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
  type <- match.arg(type)
  criterion <- match.arg(criterion)
  penalty <- match.arg(penalty)
  reg_schedule <- match.arg(reg_schedule)
  optimizer <- match.arg(optimizer, xmaxent_available_optimizers())
  inf <- space$info()
  J <- inf$num_features
  grp_vec <- .resolve_groups(penalty, groups, inf)
  faz <- if (is.null(fixed_at_zero)) {
    logical(0)
  } else {
    if (!is.logical(fixed_at_zero) || length(fixed_at_zero) != J || anyNA(fixed_at_zero)) {
      stop("`fixed_at_zero` must be a logical vector of length num_features without NA.", call. = FALSE)
    }
    fixed_at_zero
  }

  alp <- .scalar_double(alpha, "alpha")
  if (is.null(betas)) {
    if (alp <= 0) {
      stop("Provide an explicit `betas` vector when `alpha = 0` (pure Ridge has no finite `beta_max`).", call. = FALSE)
    }
    nb <- .scalar_int(n_betas, "n_betas")
    if (nb < 2L) stop("`n_betas` must be >= 2 when `betas` is NULL.", call. = FALSE)
    bmr <- .scalar_double(beta_min_ratio, "beta_min_ratio")
    if (bmr <= 0 || bmr >= 1) stop("`beta_min_ratio` must be in (0, 1).", call. = FALSE)
    bmax <- xmaxent_beta_max(
      space, penalty = penalty, groups = groups, alpha = alp,
      min_deviation = min_deviation, fixed_at_zero = fixed_at_zero,
      reg_schedule = reg_schedule
    )
    if (!is.finite(bmax) || bmax <= 0) bmax <- 1.0
    betas <- exp(seq(log(bmax), log(bmax * bmr), length.out = nb))
  }
  if (!is.numeric(betas) || length(betas) == 0L || anyNA(betas) || !all(is.finite(betas)) || any(betas <= 0)) {
    stop("`betas` must be a non-empty finite positive numeric vector.", call. = FALSE)
  }

  raw_path <- space$fit_path(
    as.double(betas),
    as.character(optimizer)[1L],
    as.character(penalty)[1L],
    identical(type, "relaxed"),
    .scalar_bool(strong_rule, "strong_rule"),
    .scalar_int(max_iter, "max_iter"),
    .scalar_double(convergence, "convergence"),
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

  fits <- lapply(raw_path$fits, .attach_fit_ic, inf = inf)
  refits <- if (type == "relaxed") {
    lapply(seq_along(raw_path$refits), function(k) {
      rf <- raw_path$refits[[k]]
      act_nms <- if (length(rf$active) > 0L) inf$feature_names[rf$active + 1L] else character(0)
      kk <- length(act_nms)
      rf$information <- if (kk > 0L && length(rf$information) == kk * kk) {
        matrix(rf$information, nrow = kk, ncol = kk, dimnames = list(act_nms, act_nms))
      } else {
        matrix(numeric(0), 0L, 0L)
      }
      rf$vcov <- if (kk > 0L && length(rf$vcov) == kk * kk) {
        matrix(rf$vcov, nrow = kk, ncol = kk, dimnames = list(act_nms, act_nms))
      } else {
        matrix(numeric(0), 0L, 0L)
      }
      rf <- .attach_fit_ic(rf, inf)
      attr(rf, "refit") <- TRUE
      rf
    })
  } else {
    NULL
  }

  rows <- lapply(seq_along(raw_path$betas), function(k) {
    fit <- fits[[k]]
    if (type == "relaxed") {
      rf <- refits[[k]]
      ll <- rf$loglik
      df <- rf$df
      nobs <- rf$nobs
      sep <- isTRUE(rf$separation_suspected)
      conv <- isTRUE(fit$converged) && isTRUE(rf$converged)
    } else {
      ll <- fit$loglik
      df <- fit$df
      nobs <- fit$nobs
      sep <- FALSE
      conv <- isTRUE(fit$converged)
    }
    aic <- -2 * ll + 2 * df
    bic <- -2 * ll + log(max(nobs, 1L)) * df
    aicc <- if (isTRUE(nobs - df - 1L > 0L)) aic + 2 * df * (df + 1) / (nobs - df - 1L) else NA_real_
    data.frame(
      beta = raw_path$betas[k],
      status = "fit",
      df = df,
      nnz = sum(fit$lambdas != 0),
      loglik = ll,
      AIC = aic,
      AICc = aicc,
      BIC = bic,
      converged = conv,
      separation_suspected = sep,
      stringsAsFactors = FALSE
    )
  })

  tab <- do.call(rbind, rows)
  if (isTRUE(include_null)) {
    nf <- xmaxent_null_fit(space)
    null_row <- data.frame(
      beta = Inf,
      status = "null",
      df = 0L,
      nnz = 0L,
      loglik = nf$loglik,
      AIC = nf$AIC,
      AICc = nf$AICc,
      BIC = nf$BIC,
      converged = TRUE,
      separation_suspected = FALSE,
      stringsAsFactors = FALSE
    )
    tab <- rbind(null_row, tab)
    rownames(tab) <- NULL
  }

  crit_vals <- tab[[criterion]]
  eligible <- which(tab$converged & !tab$separation_suspected & is.finite(crit_vals))
  sel <- if (length(eligible)) eligible[which.min(crit_vals[eligible])] else NA_integer_

  out <- list(
    table = tab,
    fits = fits,
    refits = refits,
    beta_max = raw_path$beta_max,
    type = type,
    criterion = criterion,
    optimizer = optimizer,
    selected = sel
  )
  class(out) <- "xmaxent_path"
  out
}

#' @export
#' @method print xmaxent_path
print.xmaxent_path <- function(x, ...) {
  cat(sprintf("xmaxent_path (%s, %s, optimizer=%s)\n", x$type, x$criterion, x$optimizer))
  print(x$table, row.names = FALSE)
  invisible(x)
}

#' Select a Model From a Regularization Path
#'
#' Applies the lambdas of a path row (the selected beta by default) to the
#' `XMaxentSpace` and returns the corresponding fit/refit object.
#'
#' @param path An `xmaxent_path` object from [xmaxent_path()].
#' @param space An `XMaxentSpace` object.
#' @param beta Optional numeric `beta` value (or `Inf` for the null row). If
#'   `NULL` (default), uses `path$selected`.
#' @return The selected `xmaxent_fit` (or relaxed refit) object.
#' @export
#' @examples
#' set.seed(1)
#' env <- list(bio1 = rnorm(80), bio12 = rnorm(80))
#' env$bio1[61:80] <- env$bio1[61:80] + 1.5
#' sp <- xmaxent_space(env, 60:79, types = "linear")
#' p <- xmaxent_path(sp, betas = c(2, 1, 0.5), type = "penalized")
#' best <- xmaxent_path_select(p, sp)
#' best$df
xmaxent_path_select <- function(path, space, beta = NULL) {
  if (!inherits(path, "xmaxent_path")) {
    stop("`path` must be an `xmaxent_path` object.", call. = FALSE)
  }
  row <- if (is.null(beta)) {
    path$selected
  } else {
    m <- which(path$table$beta == beta)
    if (!length(m)) stop(sprintf("No path row with beta = %s.", as.character(beta)), call. = FALSE)
    m[1L]
  }
  if (is.na(row)) stop("Path has no eligible selected model.", call. = FALSE)
  if (identical(path$table$status[row], "null")) {
    nf <- xmaxent_null_fit(space)
    xmaxent_set_lambdas(space, nf$lambdas)
    return(nf)
  }
  has_null_row <- identical(path$table$status[1L], "null")
  fit_idx <- row - as.integer(has_null_row)
  chosen <- if (identical(path$type, "relaxed")) path$refits[[fit_idx]] else path$fits[[fit_idx]]
  xmaxent_set_lambdas(space, chosen$lambdas)
  chosen
}
