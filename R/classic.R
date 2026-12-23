#' Export or Import Classic Java MaxEnt `.lambdas` Files
#'
#' Writes or loads feature weights and normalizers in the Classic Java MaxEnt
#' `3.4.4` `.lambdas` CSV format on an `XMaxentSpace` built with
#' `scale_env = "maxent"`.
#'
#' @param space An `XMaxentSpace` object built with `scale_env = "maxent"`.
#' @param file File path to write or read.
#' @param fit Optional `xmaxent_fit` (or `xmaxent_refit`) or numeric lambdas
#'   vector; defaults to the current lambdas stored in `space`.
#' @return `xmaxent_write_lambdas()` returns `file` invisibly;
#'   `xmaxent_read_lambdas()` returns the loaded numeric lambdas vector.
#' @export
#' @examples
#' env <- list(bio1 = seq(0, 1, length.out = 40), bio12 = cos(seq(0, 3, length.out = 40)))
#' sp <- xmaxent_space(env, 28:37, types = c("linear", "quadratic"), scale_env = "maxent")
#' fit <- xmaxent_fit(sp, optimizer = "sequential", max_iter = 40L)
#' tmp <- tempfile(fileext = ".lambdas")
#' xmaxent_write_lambdas(sp, tmp, fit = fit)
#' lam <- xmaxent_read_lambdas(sp, tmp)
#' max(abs(lam - fit$lambdas)) < 1e-12
xmaxent_write_lambdas <- function(space, file, fit = NULL) {
  lam <- .extract_lambdas_arg(fit, space$info()$num_features)
  space$write_lambdas(as.character(file)[1L], lam)
  invisible(file)
}

#' @rdname xmaxent_write_lambdas
#' @export
xmaxent_read_lambdas <- function(space, file) {
  space$read_lambdas(as.character(file)[1L])
}

.validate_0based_indices <- function(idx, n_max, name = "test_indices") {
  if (!is.numeric(idx) || !length(idx) || anyNA(idx) || any(!is.finite(idx)) ||
      any(abs(idx - round(idx)) > 0)) {
    stop(sprintf("`%s` must be a non-empty finite integer vector.", name), call. = FALSE)
  }
  idx_i <- as.integer(idx)
  if (any(idx_i < 0L | idx_i >= n_max)) {
    stop(sprintf("`%s` indices must be in [0, %d].", name, n_max - 1L), call. = FALSE)
  }
  idx_i
}

#' Evaluate MaxEnt Predictions with Classic Threshold & Partial-ROC Metrics
#'
#' Computes discrimination and calibration metrics in Rust (`auc`, `max_tss`,
#' `max_kappa`, `correlation`, `logloss`, `brier_score`, 10-percentile
#' omission rate, and Peterson et al. 2008 bootstrap Partial ROC) alongside
#' conditional IPP log-likelihood and gain when `space` is provided.
#'
#' @param space Optional `XMaxentSpace` object.
#' @param fit Optional `xmaxent_fit` / `xmaxent_refit` / numeric lambdas vector.
#' @param presence Optional numeric vector of presence predictions (used directly
#'   when `space` is `NULL`).
#' @param background Optional numeric vector of background predictions (used
#'   directly when `space` is `NULL`).
#' @param newdata Optional named list / `data.frame` of held-out background
#'   covariates when evaluating on a test set.
#' @param test_indices Optional 0-based integer indices into `newdata` (or into
#'   training `space` when `newdata` is `NULL`).
#' @param type Prediction scale: `"cloglog"` (default), `"logistic"`, or `"raw"`.
#' @param partial_roc Logical; compute bootstrap Partial ROC (default `TRUE`).
#' @param max_omission Maximum omission rate `E` in `(0, 1]` for Partial ROC
#'   (default `0.1`).
#' @param n_bootstrap Number of bootstrap replicates for Partial ROC (default `200L`).
#' @param seed RNG seed for Partial ROC bootstrap (default `42L`).
#' @return A list of evaluation metrics.
#' @export
#' @examples
#' env <- list(bio1 = seq(0, 1, length.out = 50), bio12 = sin(seq(0, 3, length.out = 50)))
#' sp <- xmaxent_space(env, 35:49, types = c("linear", "quadratic"))
#' fit <- xmaxent_fit(sp, optimizer = "newton")
#' ev <- xmaxent_evaluate(sp, fit, test_indices = 35:49, n_bootstrap = 50L)
#' ev$auc
xmaxent_evaluate <- function(
    space = NULL,
    fit = NULL,
    presence = NULL,
    background = NULL,
    newdata = NULL,
    test_indices = NULL,
    type = c("cloglog", "logistic", "raw"),
    partial_roc = TRUE,
    max_omission = 0.1,
    n_bootstrap = 200L,
    seed = 42L) {
  type <- match.arg(type)
  ipp_ll <- NA_real_
  gain <- NA_real_

  if (!is.null(space)) {
    inf <- space$info()
    lam <- .extract_lambdas_arg(fit, inf$num_features)
    if (!is.null(newdata)) {
      if (is.null(test_indices)) {
        stop("`test_indices` (0-based) must be provided with `newdata`.", call. = FALSE)
      }
      all_pred <- xmaxent_predict(space, newdata, fit = fit, type = type)
      idx0 <- .validate_0based_indices(test_indices, length(all_pred), "test_indices")
      presence <- all_pred[idx0 + 1L]
      presence <- presence[is.finite(presence)]
      background <- all_pred[is.finite(all_pred)]
      hl <- xmaxent_heldout_loglik(space, newdata, idx0, fit = fit)
      ipp_ll <- hl$loglik
      gain <- hl$mean_log_score + log(max(hl$n_test_bg, 1L))
    } else {
      idx0 <- if (!is.null(test_indices)) {
        .validate_0based_indices(test_indices, inf$num_points, "test_indices")
      } else {
        NULL
      }
      orig_lam <- space$get_lambdas()
      if (length(lam)) {
        on.exit(space$set_lambdas(orig_lam), add = TRUE)
        space$set_lambdas(lam)
      }
      q <- space$weights()
      st <- space$calibration_stats(lam)
      if (is.null(background)) {
        background <- switch(
          type,
          raw = q,
          logistic = (q * exp(st$entropy)) / (1 + q * exp(st$entropy)),
          cloglog = 1 - exp(-q * exp(st$entropy))
        )
      }
      if (is.null(presence)) {
        if (is.null(idx0)) {
          stop("Provide `presence` or `test_indices` when evaluating on training `space`.", call. = FALSE)
        }
        presence <- background[idx0 + 1L]
      }
      if (!is.null(idx0)) {
        ipp_ll <- sum(log(pmax(q[idx0 + 1L], 1e-300)))
        gain <- ipp_ll / length(idx0) - inf$null_loglik / max(inf$num_samples, 1L)
      } else {
        ipp_ll <- space$loglik()
        gain <- (ipp_ll - inf$null_loglik) / max(inf$num_samples, 1L)
      }
    }
  }

  if (is.null(presence) || is.null(background)) {
    stop("Provide either `(space, test_indices)` or `(presence, background)`.", call. = FALSE)
  }
  n_boot <- if (isTRUE(partial_roc)) .scalar_int(n_bootstrap, "n_bootstrap") else 0L
  ev <- ffi_evaluate_predictions(
    as.double(presence),
    as.double(background),
    n_boot,
    .scalar_double(max_omission, "max_omission"),
    .scalar_int(seed, "seed")
  )
  thr10 <- as.numeric(stats::quantile(presence, probs = 0.10, names = FALSE, type = 7))
  list(
    auc = ev$auc,
    max_tss = ev$max_tss,
    max_tss_threshold = ev$max_tss_thresh,
    sensitivity = ev$sensitivity,
    specificity = ev$specificity,
    max_kappa = ev$max_kappa,
    max_kappa_threshold = ev$max_kappa_thresh,
    correlation = ev$correlation,
    logloss = ev$logloss,
    brier_score = ev$square_error,
    omission_10pct = mean(presence < thr10),
    partial_roc_ratio = ev$proc_auc_ratio,
    partial_roc_sd = ev$proc_auc_sd,
    partial_roc_p = ev$proc_p_value,
    ipp_loglik = ipp_ll,
    gain = gain
  )
}

#' Jackknife Variable-Importance Analysis Across Any `xmaxentrust` Optimizer
#'
#' Fits the full `K`-variable model plus leave-one-out (`without`) and
#' single-variable (`only`) models for each environmental predictor.
#'
#' @param env Named list or `data.frame` of numeric environmental vectors.
#' @param sample_indices Integer vector of 0-based occurrence indices.
#' @param optimizer Optimizer backend (default `"newton"`).
#' @param types Feature classes or `"auto"` / `"auto_3.3"` (default `"auto"`).
#' @param beta_multiplier Regularization multiplier (default `1.0`).
#' @param reg_schedule `"java"` (default) or `"uniform"`.
#' @param scale_env Covariate scaling mode; defaults to `"maxent"` when
#'   `optimizer == "sequential"` and `"zscore"` otherwise.
#' @param n_hinges,n_thresholds,categorical Passed to [xmaxent_space()].
#' @param test_env Optional held-out environmental `data.frame`/`list`.
#' @param test_indices Optional 0-based test occurrence indices into `test_env`.
#' @param ... Additional arguments forwarded to [xmaxent_fit()].
#' @return A `data.frame` with one row per variable.
#' @export
#' @examples
#' set.seed(3)
#' env <- list(bio1 = seq(0, 1, length.out = 60), bio12 = cos(seq(0, 3, length.out = 60)))
#' jk <- xmaxent_jackknife(env, 45:59, optimizer = "newton", types = c("linear", "quadratic"))
#' jk[, c("variable", "gain_without", "gain_only", "gain_full")]
xmaxent_jackknife <- function(
    env,
    sample_indices,
    optimizer = "newton",
    types = "auto",
    beta_multiplier = 1.0,
    reg_schedule = c("java", "uniform"),
    scale_env = NULL,
    n_hinges = 10L,
    n_thresholds = 10L,
    categorical = NULL,
    test_env = NULL,
    test_indices = NULL,
    ...) {
  reg_schedule <- match.arg(reg_schedule)
  df <- as.data.frame(env)
  vars <- names(df)
  if (length(vars) < 2L) stop("`xmaxent_jackknife()` requires >= 2 variables.", call. = FALSE)
  if (is.null(scale_env)) {
    scale_env <- if (identical(optimizer, "sequential")) "maxent" else "zscore"
  }
  has_test <- !is.null(test_env) && !is.null(test_indices)
  if (has_test) test_df <- as.data.frame(test_env)

  fit_sub <- function(sub_vars) {
    cat_sub <- if (is.null(categorical)) NULL else intersect(categorical, sub_vars)
    sp <- xmaxent_space(
      df[, sub_vars, drop = FALSE], sample_indices,
      types = types, n_hinges = n_hinges, n_thresholds = n_thresholds,
      scale_env = scale_env, categorical = cat_sub
    )
    ft <- xmaxent_fit(
      sp, optimizer = optimizer, beta_multiplier = beta_multiplier,
      reg_schedule = reg_schedule, ...
    )
    ev <- xmaxent_evaluate(sp, ft, test_indices = sample_indices, partial_roc = FALSE)
    out <- list(gain = ev$gain, auc = ev$auc, test_ll = NA_real_)
    if (has_test) {
      hl <- xmaxent_heldout_loglik(sp, test_df[, sub_vars, drop = FALSE], test_indices, fit = ft)
      out$test_ll <- hl$loglik
    }
    out
  }

  full <- fit_sub(vars)
  rows <- lapply(vars, function(v) {
    wo <- fit_sub(setdiff(vars, v))
    on <- fit_sub(v)
    d <- data.frame(
      variable = v,
      gain_without = wo$gain, gain_only = on$gain, gain_full = full$gain,
      auc_without = wo$auc, auc_only = on$auc, auc_full = full$auc,
      stringsAsFactors = FALSE
    )
    if (has_test) {
      d$test_loglik_without <- wo$test_ll
      d$test_loglik_only <- on$test_ll
    }
    d
  })
  do.call(rbind, rows)
}

#' Classic MaxEnt Wrapper & Analytical-Gradient Superset
#'
#' Reproduces Classic Java MaxEnt `3.4.4` defaults (`types = "auto"`,
#' `reg_schedule = "java"`, `scale_env = "maxent"`, `optimizer = "sequential"`)
#' while allowing seamless upgrades to any of the 9 analytical-gradient solvers
#' (`"newton"`, `"lkj_vine"`, `"owlqn"`, etc.), custom scaling (`"zscore"`),
#' Partial ROC, TSS, and jackknife diagnostics.
#'
#' @param env `data.frame`, named `list`, or `terra::SpatRaster`.
#' @param occ 0-based integer sample indices (or 2-column `xy` coordinates when
#'   `env` is a `SpatRaster`).
#' @param beta_multiplier Regularization multiplier (default `1.0`).
#' @param types Feature classes or `"auto"` / `"auto_3.3"` (default `"auto"`).
#' @param reg_schedule `"java"` (default) or `"uniform"`.
#' @param optimizer Optimizer backend (default `"sequential"`).
#' @param scale_env Covariate scaling mode (default `"maxent"`).
#' @param n_hinges,n_thresholds,categorical Passed to [xmaxent_space()].
#' @param jackknife Logical; compute jackknife importance (default `FALSE`).
#' @param importance Logical; compute percent contribution & permutation
#'   importance (default `TRUE`).
#' @param test_occ Optional 0-based test indices (or `xy` for `SpatRaster`).
#' @param ... Additional arguments forwarded to [xmaxent_fit()].
#' @return An S3 `"xmaxent_classic"` object.
#' @export
#' @examples
#' set.seed(2)
#' env <- list(bio1 = seq(0, 1, length.out = 50), bio12 = sin(seq(0, 3, length.out = 50)))
#' m <- xmaxent_classic(env, 35:49, optimizer = "newton", importance = TRUE)
#' m$evaluation$auc
xmaxent_classic <- function(
    env,
    occ,
    beta_multiplier = 1.0,
    types = "auto",
    reg_schedule = c("java", "uniform"),
    optimizer = "sequential",
    scale_env = "maxent",
    n_hinges = 10L,
    n_thresholds = 10L,
    categorical = NULL,
    jackknife = FALSE,
    importance = TRUE,
    test_occ = NULL,
    ...) {
  reg_schedule <- match.arg(reg_schedule)
  is_rast <- inherits(env, "SpatRaster")
  if (is_rast) {
    sp <- xmaxent_space_rast(
      env, occ, types = types, n_hinges = n_hinges, n_thresholds = n_thresholds,
      scale_env = scale_env, categorical = categorical
    )
    vals <- terra::values(env, mat = TRUE)
    keep <- which(rowSums(!is.finite(vals)) == 0L)
    env_tab <- as.data.frame(vals[keep, , drop = FALSE])
    occ_idx <- if (is.matrix(occ) || is.data.frame(occ)) {
      as.integer(unique(stats::na.omit(match(terra::cellFromXY(env, as.matrix(occ[, 1:2, drop = FALSE])), keep))) - 1L)
    } else {
      as.integer(occ)
    }
    test_idx <- if (is.null(test_occ)) NULL else if (is.matrix(test_occ) || is.data.frame(test_occ)) {
      as.integer(unique(stats::na.omit(match(terra::cellFromXY(env, as.matrix(test_occ[, 1:2, drop = FALSE])), keep))) - 1L)
    } else {
      as.integer(test_occ)
    }
  } else {
    env_tab <- as.data.frame(env)
    occ_idx <- as.integer(occ)
    test_idx <- if (is.null(test_occ)) NULL else as.integer(test_occ)
    sp <- xmaxent_space(
      env_tab, occ_idx, types = types, n_hinges = n_hinges, n_thresholds = n_thresholds,
      scale_env = scale_env, categorical = categorical
    )
  }

  fit <- xmaxent_fit(
    sp, optimizer = optimizer, beta_multiplier = beta_multiplier,
    reg_schedule = reg_schedule, ...
  )
  eval_idx <- if (is.null(test_idx)) occ_idx else test_idx
  ev <- xmaxent_evaluate(sp, fit, test_indices = eval_idx, type = "cloglog", partial_roc = TRUE)
  imp <- if (isTRUE(importance)) {
    xmaxent_importance(sp, env = env_tab, sample_indices = eval_idx, fit = fit)
  } else {
    NULL
  }
  jk <- if (isTRUE(jackknife) && ncol(env_tab) >= 2L) {
    xmaxent_jackknife(
      env_tab, occ_idx, optimizer = optimizer, types = types,
      beta_multiplier = beta_multiplier, reg_schedule = reg_schedule,
      scale_env = scale_env, n_hinges = n_hinges, n_thresholds = n_thresholds,
      categorical = categorical, ...
    )
  } else {
    NULL
  }
  preds <- if (is_rast) {
    xmaxent_predict_rast(sp, env, fit = fit, type = "cloglog")
  } else {
    xmaxent_predict(sp, env_tab, fit = fit, type = "cloglog")
  }

  structure(
    list(
      space = sp,
      fit = fit,
      evaluation = ev,
      importance = imp,
      jackknife = jk,
      predictions = preds
    ),
    class = c("xmaxent_classic", "list")
  )
}

#' @export
print.xmaxent_classic <- function(x, ...) {
  cat(sprintf(
    "<xmaxent_classic> optimizer=%s | df=%d | AUC=%.4f | TSS=%.4f | pROC=%.3f | gain=%.4f\n",
    x$fit$optimizer, x$fit$df, x$evaluation$auc, x$evaluation$max_tss,
    x$evaluation$partial_roc_ratio, x$evaluation$gain
  ))
  invisible(x)
}
