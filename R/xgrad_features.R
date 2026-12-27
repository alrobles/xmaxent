# Frozen format-1 SSA IR opcodes matching xgrad-core (opcodes 0..41).
.xm_opcodes <- c(
  PARAM = 0L, VAR = 1L, CONST = 2L,
  ADD = 10L, SUB = 11L, MUL = 12L, DIV = 13L, NEG = 14L, POWI = 15L, POW = 16L,
  EXP = 20L, LN = 21L, LN1P = 22L, EXPM1 = 23L, SQRT = 24L, ABS = 25L,
  SIGMOID = 26L, SOFTPLUS = 27L,
  MAX = 30L, MIN = 31L,
  ERF = 40L, LGAMMA = 41L
)

.xm_unary_fns <- c(
  exp = "EXP", log = "LN", log1p = "LN1P", expm1 = "EXPM1", sqrt = "SQRT",
  abs = "ABS", plogis = "SIGMOID", log1p_exp = "SOFTPLUS",
  erf = "ERF", lgamma = "LGAMMA"
)

.xm_lower_ir <- function(expr, params = character(), vars = character()) {
  body <- if (inherits(expr, "formula")) {
    if (length(expr) != 2L) stop("Formula must be one-sided, e.g. `~ exp(-0.5 * (x - m)^2)`.", call. = FALSE)
    expr[[2L]]
  } else if (is.expression(expr)) {
    expr[[1L]]
  } else {
    expr
  }

  op <- integer()
  a <- integer()
  b <- integer()
  c_op <- integer()
  consts <- double()
  cse_env <- new.env(parent = emptyenv())
  const_env <- new.env(parent = emptyenv())

  emit <- function(code, ai = -1L, bi = -1L, ci = -1L) {
    key <- sprintf("%d:%d:%d:%d", code, ai, bi, ci)
    if (exists(key, envir = cse_env, inherits = FALSE)) {
      return(get(key, envir = cse_env, inherits = FALSE))
    }
    idx <- length(op)
    op <<- c(op, as.integer(code))
    a <<- c(a, as.integer(ai))
    b <<- c(b, as.integer(bi))
    c_op <<- c(c_op, as.integer(ci))
    assign(key, idx, envir = cse_env)
    idx
  }

  emit_const <- function(val) {
    key <- sprintf("%.17g", as.double(val))
    if (exists(key, envir = const_env, inherits = FALSE)) {
      ci <- get(key, envir = const_env, inherits = FALSE)
    } else {
      ci <- length(consts)
      consts <<- c(consts, as.double(val))
      assign(key, ci, envir = const_env)
    }
    emit(.xm_opcodes[["CONST"]], ci, -1L, -1L)
  }

  lit_val <- function(node) {
    if (is.numeric(node) && length(node) == 1L && is.finite(node)) return(as.double(node))
    if (is.call(node) && is.name(node[[1L]]) && length(node) == 2L) {
      hd <- as.character(node[[1L]])
      if (hd %in% c("(", "+", "-")) {
        v <- lit_val(node[[2L]])
        if (!is.null(v)) return(if (hd == "-") -v else v)
      }
    }
    NULL
  }

  walk <- function(node) {
    lv <- lit_val(node)
    if (!is.null(lv)) return(emit_const(lv))
    if (is.name(node)) {
      nm <- as.character(node)
      pi <- match(nm, params)
      if (!is.na(pi)) return(emit(.xm_opcodes[["PARAM"]], pi - 1L, -1L, -1L))
      vi <- match(nm, vars)
      if (!is.na(vi)) return(emit(.xm_opcodes[["VAR"]], vi - 1L, -1L, -1L))
      stop(sprintf("Unknown symbol '%s' in custom feature expression.", nm), call. = FALSE)
    }
    if (!is.call(node) || !is.name(node[[1L]])) {
      stop("Unsupported AST node in custom feature expression.", call. = FALSE)
    }
    hd <- as.character(node[[1L]])
    args <- as.list(node)[-1L]
    if (hd == "(" && length(args) == 1L) return(walk(args[[1L]]))
    if (hd %in% c("+", "-") && length(args) == 1L) {
      id <- walk(args[[1L]])
      return(if (hd == "-") emit(.xm_opcodes[["NEG"]], id) else id)
    }
    if (hd %in% c("+", "-", "*", "/") && length(args) == 2L) {
      code <- switch(hd, "+" = "ADD", "-" = "SUB", "*" = "MUL", "/" = "DIV")
      return(emit(.xm_opcodes[[code]], walk(args[[1L]]), walk(args[[2L]])))
    }
    if (hd == "^" && length(args) == 2L) {
      exp_lit <- lit_val(args[[2L]])
      if (!is.null(exp_lit) && abs(exp_lit - round(exp_lit)) == 0 && abs(exp_lit) <= 2147483647) {
        return(emit(.xm_opcodes[["POWI"]], walk(args[[1L]]), as.integer(round(exp_lit))))
      }
      return(emit(.xm_opcodes[["POW"]], walk(args[[1L]]), walk(args[[2L]])))
    }
    if (hd %in% c("pmax", "pmin") && length(args) == 2L) {
      code <- if (hd == "pmax") "MAX" else "MIN"
      return(emit(.xm_opcodes[[code]], walk(args[[1L]]), walk(args[[2L]])))
    }
    if (hd %in% names(.xm_unary_fns) && length(args) == 1L) {
      return(emit(.xm_opcodes[[.xm_unary_fns[[hd]]]], walk(args[[1L]])))
    }
    stop(sprintf("Unsupported function '%s' in custom feature expression.", hd), call. = FALSE)
  }

  walk(body)
  list(op = op, a = a, b = b, c = c_op, consts = consts, vars = vars, params = params, expr = body)
}

#' Define a Compiled Differentiable Custom Feature via `xgrad-core`
#'
#' Lowers an R formula or `xgrad::xg_compile()` object into `xgrad-core`'s
#' format-1 SSA IR for native evaluation inside [xmaxent_space()] and exact
#' first-order `Dual` derivative evaluation via [xmaxent_custom_feature_eval()].
#'
#' @param expr One-sided formula (e.g. `~ exp(-0.5 * ((bio1 - t_opt) / w)^2)`),
#'   quoted call, or an `xg_f` object from `xgrad::xg_compile()`.
#' @param vars Character vector of environmental variable names used in `expr`.
#' @param params Optional named numeric vector of fixed parameters in `expr`.
#' @param name Optional feature name (defaults to deparsed `expr`).
#' @param sign_constraint Optional sign constraint (`0L`, `1L`, or `-1L`).
#' @return An S3 `"xmaxent_custom_feature"` specification object.
#' @export
#' @examples
#' cf <- xmaxent_custom_feature(
#'   ~ exp(-0.5 * ((x - t_opt) / w)^2),
#'   vars = "x",
#'   params = c(t_opt = 0.5, w = 0.4),
#'   name = "gauss_x"
#' )
#' xmaxent_custom_feature_eval(cf, list(x = c(0, 0.5, 1.0)))$values
xmaxent_custom_feature <- function(
    expr,
    vars = NULL,
    params = numeric(),
    name = NULL,
    sign_constraint = 0L) {
  if (inherits(expr, "xg_f")) {
    if (is.null(vars)) vars <- expr$vars
    expr_in <- expr$expr
  } else {
    expr_in <- expr
  }
  if (!is.character(vars) || !length(vars) || anyNA(vars) || any(!nzchar(vars))) {
    stop("`vars` must be a non-empty character vector of variable names.", call. = FALSE)
  }
  p_vals <- as.double(params)
  p_names <- if (length(p_vals)) names(params) else character()
  if (length(p_vals) && (is.null(p_names) || any(!nzchar(p_names)) || any(!is.finite(p_vals)))) {
    stop("`params` must be a named finite numeric vector.", call. = FALSE)
  }
  ir <- .xm_lower_ir(expr_in, params = p_names, vars = vars)
  nm <- if (is.null(name)) paste(deparse(ir$expr), collapse = "") else as.character(name)[1L]
  sc <- .scalar_int(sign_constraint, "sign_constraint")
  if (!(sc %in% c(-1L, 0L, 1L))) stop("`sign_constraint` must be -1L, 0L, or 1L.", call. = FALSE)

  structure(
    list(
      op = ir$op, a = ir$a, b = ir$b, c = ir$c, consts = ir$consts,
      theta = p_vals, param_names = p_names, vars = vars,
      name = nm, sign_constraint = sc, expr = ir$expr
    ),
    class = c("xmaxent_custom_feature", "list")
  )
}

#' Evaluate a Custom Feature and Its Exact `Dual` Partial Derivatives
#'
#' @param feature An [xmaxent_custom_feature()] object.
#' @param env Named `list` or `data.frame` containing `feature$vars`.
#' @param derivatives Logical; if `TRUE` (default), returns `d_vars` and
#'   `d_params` matrices computed via `xgrad_core::Dual`.
#' @return A list with `values` (and `d_vars`, `d_params` when `derivatives = TRUE`).
#' @export
#' @examples
#' cf <- xmaxent_custom_feature(~ x^2 + p * x, vars = "x", params = c(p = 2))
#' xmaxent_custom_feature_eval(cf, list(x = c(1, 3)))
xmaxent_custom_feature_eval <- function(feature, env, derivatives = TRUE) {
  if (!inherits(feature, "xmaxent_custom_feature")) {
    stop("`feature` must be an `xmaxent_custom_feature` object.", call. = FALSE)
  }
  if (is.data.frame(env)) env <- as.list(env)
  if (!all(feature$vars %in% names(env))) {
    stop("`env` is missing one or more variables required by `feature`.", call. = FALSE)
  }
  sub_env <- lapply(feature$vars, function(v) as.double(env[[v]]))
  names(sub_env) <- feature$vars
  res <- xmaxent_eval_custom_feature_ffi(
    feature$op, feature$a, feature$b, feature$c,
    feature$consts, feature$theta, sub_env
  )
  n_pts <- length(res$values)
  if (!isTRUE(derivatives)) {
    return(list(values = res$values))
  }
  dv <- matrix(res$d_vars, nrow = n_pts, ncol = length(feature$vars))
  colnames(dv) <- feature$vars
  dp <- if (length(feature$theta) > 0L) {
    m <- matrix(res$d_params, nrow = n_pts, ncol = length(feature$theta))
    colnames(m) <- feature$param_names
    m
  } else {
    matrix(numeric(0), nrow = n_pts, ncol = 0L)
  }
  list(values = res$values, d_vars = dv, d_params = dp)
}

#' Matrix-Free Implicit Differentiation Sensitivity via `xgrad-core`
#'
#' Computes exact implicit derivatives at a fitted `xmaxent_fit` (smooth
#' `pseudo_huber` or unpenalized `xmaxent_refit`) using `xgrad_core::implicit`:
#' - `"hyperpar"`: sensitivity of a target loss/quantity (e.g. held-out
#'   validation IPP NLL on `val_env`/`val_indices` or linear `grad_target`)
#'   w.r.t. group or global regularization multipliers.
#' - `"background_ij"`: Infinitesimal Jackknife influence of log background
#'   weights `ln(w_i)` across all `N` background points in one CG solve.
#' - `"presence_ij"`: Infinitesimal Jackknife influence of each presence record
#'   `k = 1..m` in one CG solve.
#'
#' @param space An `XMaxentSpace` object.
#' @param fit An `xmaxent_fit`, `xmaxent_refit`, or numeric `lambdas` vector.
#' @param mode One of `"hyperpar"`, `"background_ij"`, or `"presence_ij"`.
#' @param val_env Optional held-out environmental `list`/`data.frame`.
#' @param val_indices Optional 0-based held-out occurrence indices in `val_env`.
#' @param grad_target Optional numeric gradient vector `dL/dlambda` of length
#'   `num_features`.
#' @param hyper_groups Optional integer group IDs (length `num_features`) for
#'   `mode = "hyperpar"`.
#' @param beta_multiplier,min_deviation,smoothing_eps,alpha,reg_schedule Matching
#'   regularization parameters from `fit` (use `smoothing_eps = 0` for `xmaxent_refit`).
#' @param solver Adjoint linear solver: `"cg"` (matrix-free) or `"cholesky"`.
#' @param tol Relative adjoint solver tolerance (default `1e-8`).
#' @param max_iter Maximum CG iterations (default `300L`).
#' @return A list with `grad_phi`, `adjoint_u`, `free_indices`, `iters`,
#'   `rel_residual`, and `residual_norm`.
#' @export
#' @examples
#' env <- list(x = seq(-1, 1, length.out = 60), z = sin(seq(0, 3, length.out = 60)))
#' sp <- xmaxent_space(env, 40:54, types = c("linear", "quadratic"))
#' fit <- xmaxent_fit(sp, optimizer = "pseudo_huber", homotopy = FALSE,
#'                    polish_cd = FALSE, smoothing_eps = 1e-3, beta_multiplier = 0.5)
#' sens <- xmaxent_implicit_sensitivity(sp, fit, mode = "presence_ij",
#'                                      grad_target = rep(1, 4), smoothing_eps = 1e-3,
#'                                      beta_multiplier = 0.5)
#' length(sens$grad_phi)
xmaxent_implicit_sensitivity <- function(
    space,
    fit,
    mode = c("hyperpar", "background_ij", "presence_ij"),
    val_env = NULL,
    val_indices = NULL,
    grad_target = NULL,
    hyper_groups = NULL,
    beta_multiplier = 1.0,
    min_deviation = 0.001,
    smoothing_eps = 1e-4,
    alpha = 1.0,
    reg_schedule = c("uniform", "java"),
    solver = c("cg", "cholesky"),
    tol = 1e-8,
    max_iter = 300L) {
  mode <- match.arg(mode)
  reg_schedule <- match.arg(reg_schedule)
  solver <- match.arg(solver)
  lam <- if (is.list(fit) && !is.null(fit$lambdas)) as.double(fit$lambdas) else as.double(fit)
  if (anyNA(lam) || !all(is.finite(lam))) stop("`fit` lambdas must be finite.", call. = FALSE)
  gt <- if (is.null(grad_target)) numeric(0) else as.double(grad_target)
  if (length(gt) && (anyNA(gt) || !all(is.finite(gt)))) stop("`grad_target` must be finite.", call. = FALSE)
  tol_v <- .scalar_double(tol, "tol")
  if (tol_v <= 0) stop("`tol` must be > 0.", call. = FALSE)
  mit_v <- .scalar_int(max_iter, "max_iter")
  if (mit_v < 1L) stop("`max_iter` must be >= 1.", call. = FALSE)
  hg <- if (is.null(hyper_groups)) integer(0) else as.integer(hyper_groups)
  ve <- if (is.null(val_env)) list() else if (is.data.frame(val_env)) as.list(val_env) else val_env
  vi <- if (is.null(val_indices)) integer(0) else as.integer(val_indices)

  xmaxent_implicit_sensitivity_ffi(
    space, lam, mode, gt, ve, vi, hg,
    .scalar_double(beta_multiplier, "beta_multiplier"),
    .scalar_double(min_deviation, "min_deviation"),
    .scalar_double(smoothing_eps, "smoothing_eps"),
    .scalar_double(alpha, "alpha"),
    identical(reg_schedule, "java"),
    solver,
    .scalar_double(tol_v, "tol"),
    .scalar_int(mit_v, "max_iter")
  )
}
