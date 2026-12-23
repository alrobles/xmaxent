#' Evaluate Marginal Response Curves Across Environmental Gradients
#'
#' @param space An `XMaxentSpace` object.
#' @param var Optional character vector of variable names (default: all variables).
#' @param fit Optional `xmaxent_fit` object or numeric `lambdas`.
#' @param type Prediction scale: `"cloglog"` (default), `"link"`, `"raw"`, or `"logistic"`.
#' @param n_grid Number of grid points per variable (default `100L`).
#' @param fixed Baseline value for held variables: `"median"` (default) or `"mean"`.
#' @return A `data.frame` with columns `variable`, `value`, `response`, `type`.
#' @export
#' @examples
#' env <- list(bio1 = seq(0, 1, length.out = 30), bio2 = rnorm(30))
#' sp <- xmaxent_space(env, 20:29, types = "linear")
#' fit <- xmaxent_fit(sp, optimizer = "newton")
#' rc <- xmaxent_response_curve(sp, fit = fit, n_grid = 20L)
#' head(rc)
xmaxent_response_curve <- function(
    space,
    var = NULL,
    fit = NULL,
    type = c("cloglog", "link", "raw", "logistic"),
    n_grid = 100L,
    fixed = c("median", "mean")) {
  type <- match.arg(type)
  fixed <- match.arg(fixed)
  inf <- space$info()
  ng <- .scalar_int(n_grid, "n_grid")
  if (ng < 2L) stop("`n_grid` must be >= 2.", call. = FALSE)

  target_vars <- if (is.null(var)) inf$env_names else as.character(var)
  bad <- setdiff(target_vars, inf$env_names)
  if (length(bad) > 0L) {
    stop(sprintf("Unknown variable(s): %s", paste(bad, collapse = ", ")), call. = FALSE)
  }
  base_vals <- if (fixed == "median") inf$var_medians else inf$var_means
  if (!is.null(inf$is_categorical) && !is.null(inf$var_modes)) {
    base_vals[inf$is_categorical] <- inf$var_modes[inf$is_categorical]
  }
  names(base_vals) <- inf$env_names

  out_list <- vector("list", length(target_vars))
  for (i in seq_along(target_vars)) {
    vn <- target_vars[i]
    vi <- match(vn, inf$env_names)
    grid_v <- if (!is.null(inf$is_categorical) && inf$is_categorical[vi]) {
      bin_idx <- which(inf$var_indices == (vi - 1L) & inf$feature_kinds == "binary")
      if (length(bin_idx) > 0L) {
        sort(unique(as.numeric(sub("^.*=([^)]+)\\)$", "\\1", inf$feature_names[bin_idx]))))
      } else {
        unique(c(inf$var_mins[vi], inf$var_modes[vi], inf$var_maxs[vi]))
      }
    } else {
      seq(inf$var_mins[vi], inf$var_maxs[vi], length.out = ng)
    }
    df <- as.data.frame(as.list(base_vals), check.names = FALSE)[rep(1L, length(grid_v)), , drop = FALSE]
    df[[vn]] <- grid_v
    resp <- xmaxent_predict(space, df, fit = fit, type = type)
    out_list[[i]] <- data.frame(
      variable = vn,
      value = grid_v,
      response = resp,
      type = type,
      stringsAsFactors = FALSE
    )
  }
  res <- do.call(rbind, out_list)
  rownames(res) <- NULL
  res
}

#' Compute Multivariate Environmental Similarity Surface (MESS / xMESS) and Clamping
#'
#' When `fit = NULL` and `weights = "equal"`, computes classic Elith et al. (2010)
#' `MESS`. When `fit` is provided (or `weights = "model"` / numeric vector),
#' computes model-weighted `xMESS` alongside `mess_equal`, `n_out`, and
#' clamping prediction distortion (`link_clamp_delta`, `response_clamp_delta`).
#'
#' @param space An `XMaxentSpace` object.
#' @param newdata `data.frame`, numeric `matrix`, or named `list` of new covariates.
#' @param fit Optional `xmaxent_fit` object or numeric `lambdas` vector.
#' @param weights Weighting mode: `"equal"` (default when `fit = NULL`), `"model"`
#'   (default when `fit` is supplied), or a non-negative numeric vector.
#' @param type Prediction scale for `response_clamp_delta` (default `"cloglog"`).
#' @return A `data.frame` with `mess`, `mess_equal`, `n_out`, `mod`, `mod_variable`,
#'   `clamp`, and (when `fit` is supplied) `link_clamp_delta` and `response_clamp_delta`.
#' @export
#' @examples
#' env <- list(x = seq(0, 10, length.out = 30), y = seq(-1, 1, length.out = 30))
#' sp <- xmaxent_space(env, 20:29, types = "linear")
#' xmaxent_mess(sp, list(x = c(5, -2), y = c(0, 0)))
xmaxent_mess <- function(
    space,
    newdata,
    fit = NULL,
    weights = c("equal", "model"),
    type = c("cloglog", "link", "raw", "logistic")) {
  inf <- space$info()
  cols <- .normalize_newdata(newdata, inf$env_names, attr(space, "factor_levels", exact = TRUE))
  if (missing(weights) && !is.null(fit)) {
    weights <- "model"
  }
  w_vec <- if (is.character(weights)) {
    mode <- match.arg(weights, c("equal", "model"))
    if (mode == "equal") numeric(0) else as.double(space$model_var_weights(.extract_lambdas_arg(fit, inf$num_features)))
  } else if (is.numeric(weights)) {
    as.double(weights)
  } else {
    stop("`weights` must be 'equal', 'model', or a numeric vector.", call. = FALSE)
  }
  res_classic <- space$mess(cols)
  res_w <- space$mess_weighted(cols, w_vec)
  mod_nm <- ifelse(is.na(res_w$mod_var), NA_character_, inf$env_names[res_w$mod_var])
  out <- data.frame(
    mess = res_w$mess,
    mess_equal = res_w$mess_equal,
    n_out = res_w$n_out,
    mod = res_w$mod_var,
    mod_variable = mod_nm,
    clamp = res_classic$clamp,
    stringsAsFactors = FALSE
  )
  if (!is.null(fit)) {
    type <- match.arg(type)
    eta_c <- xmaxent_predict(space, cols, fit = fit, type = "link", clamp = TRUE)
    eta_u <- xmaxent_predict(space, cols, fit = fit, type = "link", clamp = FALSE)
    out$link_clamp_delta <- eta_c - eta_u
    if (type == "link") {
      out$response_clamp_delta <- out$link_clamp_delta
    } else {
      resp_c <- xmaxent_predict(space, cols, fit = fit, type = type, clamp = TRUE)
      resp_u <- xmaxent_predict(space, cols, fit = fit, type = type, clamp = FALSE)
      out$response_clamp_delta <- resp_c - resp_u
    }
  }
  out
}

#' Permutation Variable Importance via Conditional IPP Log-Likelihood Drop
#'
#' @param space An `XMaxentSpace` object.
#' @param env Training or evaluation covariates (`data.frame` or named `list`).
#' @param sample_indices **0-based** occurrence indices in `env`.
#' @param fit Optional `xmaxent_fit` object or numeric `lambdas`.
#' @param bias_weights Optional non-negative background weights.
#' @param n_perm Number of random permutations per variable (default `10L`).
#' @param seed Integer RNG seed for reproducible permutations (default `1L`).
#' @return A `data.frame` sorted by descending importance (`variable`,
#'   `delta_loglik`, `log_score_drop`, `log_score_drop_sd`,
#'   `baseline_loglik_mean`, `permuted_loglik_mean`, `baseline_auc`,
#'   `permuted_auc_mean`, `auc_drop`, `importance_pct`).
#' @export
#' @examples
#' set.seed(1)
#' env <- data.frame(sig = c(rnorm(60), rnorm(20, 2)), noise = rnorm(80))
#' sp <- xmaxent_space(env, 60:79, types = "linear")
#' fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.5)
#' xmaxent_importance(sp, env, 60:79, fit = fit, n_perm = 5L)
xmaxent_importance <- function(
    space,
    env,
    sample_indices,
    fit = NULL,
    bias_weights = NULL,
    n_perm = 10L,
    seed = 1L) {
  inf <- space$info()
  np <- .scalar_int(n_perm, "n_perm")
  if (np < 1L) stop("`n_perm` must be >= 1.", call. = FALSE)
  cols <- .normalize_newdata(env, inf$env_names, attr(space, "factor_levels", exact = TRUE))
  lam <- .extract_lambdas_arg(fit, inf$num_features)
  occ <- as.integer(sample_indices)
  bw <- if (is.null(bias_weights)) {
    numeric(0)
  } else {
    bw_v <- as.double(bias_weights)
    if (length(bw_v) != length(cols[[1L]]) || anyNA(bw_v) || any(!is.finite(bw_v)) ||
        any(bw_v < 0) || !any(bw_v > 0)) {
      stop("`bias_weights` must be finite, non-negative, not all zero, and match nrow(env).", call. = FALSE)
    }
    bw_v
  }
  res <- space$predictive_importance(cols, occ, lam, bw, np, .scalar_int(seed, "seed"))
  as.data.frame(res, stringsAsFactors = FALSE)
}
