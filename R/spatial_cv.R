.haversine_min_dist <- function(xy_a, xy_b) {
  r_earth <- 6371.0088
  rad <- pi / 180.0
  lat_a <- xy_a[, 2L] * rad
  lon_a <- xy_a[, 1L] * rad
  lat_b <- xy_b[, 2L] * rad
  lon_b <- xy_b[, 1L] * rad
  cos_a <- cos(lat_a)
  cos_b <- cos(lat_b)
  best <- rep(Inf, nrow(xy_a))
  chunk <- 256L
  for (start in seq.int(1L, nrow(xy_b), by = chunk)) {
    end <- min(nrow(xy_b), start + chunk - 1L)
    dlon <- outer(lon_a, lon_b[start:end], "-")
    dlat <- outer(lat_a, lat_b[start:end], "-")
    a <- sin(0.5 * dlat)^2 + (cos_a %o% cos_b[start:end]) * sin(0.5 * dlon)^2
    a_clamped <- pmin(pmax(a, 0), 1)
    dim(a_clamped) <- dim(a)
    d_mat <- 2 * r_earth * asin(sqrt(a_clamped))
    best <- pmin(best, apply(d_mat, 1L, min))
  }
  best
}

.euclid_min_dist <- function(xy_a, xy_b) {
  best <- rep(Inf, nrow(xy_a))
  chunk <- 256L
  for (start in seq.int(1L, nrow(xy_b), by = chunk)) {
    end <- min(nrow(xy_b), start + chunk - 1L)
    dx <- outer(xy_a[, 1L], xy_b[start:end, 1L], "-")
    dy <- outer(xy_a[, 2L], xy_b[start:end, 2L], "-")
    best <- pmin(best, sqrt(apply(dx * dx + dy * dy, 1L, min)))
  }
  best
}

.compute_block_min_dists <- function(xy, blocks, ids, lonlat) {
  if (isTRUE(lonlat)) {
    if (any(xy[, 1L] < -180 | xy[, 1L] > 360 | xy[, 2L] < -90 | xy[, 2L] > 90)) {
      stop("lonlat coordinates must have longitude in [-180, 360] and latitude in [-90, 90].", call. = FALSE)
    }
  }
  out <- lapply(ids, function(id) {
    target <- xy[blocks == id, , drop = FALSE]
    if (isTRUE(lonlat)) .haversine_min_dist(xy, target) else .euclid_min_dist(xy, target)
  })
  names(out) <- as.character(ids)
  out
}

.train_cells_for_block <- function(pool_cells, blocks, held_id, buffer, min_dist) {
  base_pool <- pool_cells[blocks[pool_cells] != held_id]
  if (buffer <= 0) return(base_pool)
  d <- min_dist[[as.character(held_id)]][base_pool]
  base_pool[d >= buffer]
}

.wilcoxon_auc <- function(scores_occ, scores_all) {
  if (length(scores_occ) == 0L || length(scores_all) == 0L) return(NA_real_)
  r <- rank(c(scores_occ, scores_all), ties.method = "average")
  n1 <- as.double(length(scores_occ))
  n0 <- as.double(length(scores_all))
  (sum(r[seq_len(n1)]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

.fit_eval_fold <- function(
    env_df, occ_1based, train_idx, test_idx, types, beta_mult, bias_weights,
    optimizer, scale_env, penalty, n_hinges, n_splines, max_iter,
    blocks = NULL, ...) {
  occ_train <- match(occ_1based[occ_1based %in% train_idx], train_idx) - 1L
  occ_test <- match(occ_1based[occ_1based %in% test_idx], test_idx) - 1L
  if (length(occ_train) == 0L || length(occ_test) == 0L) {
    return(list(converged = FALSE, test_loglik = NA_real_, test_loglik_mean = NA_real_,
                null_loglik_mean = NA_real_, gain_over_null = NA_real_, test_auc = NA_real_,
                frac_in_aoa = NA_real_, mean_di = NA_real_))
  }
  bw_tr <- if (is.null(bias_weights)) NULL else bias_weights[train_idx]
  bw_te <- if (is.null(bias_weights)) NULL else bias_weights[test_idx]
  sp <- xmaxent_space(
    env_df[train_idx, , drop = FALSE], occ_train,
    types = types, n_hinges = n_hinges, n_splines = n_splines,
    bias_weights = bw_tr, scale_env = scale_env
  )
  fit <- xmaxent_fit(
    sp, optimizer = optimizer, penalty = penalty,
    beta_multiplier = beta_mult, max_iter = max_iter, ...
  )
  if (!isTRUE(fit$converged)) {
    return(list(converged = FALSE, test_loglik = NA_real_, test_loglik_mean = NA_real_,
                null_loglik_mean = NA_real_, gain_over_null = NA_real_, test_auc = NA_real_,
                frac_in_aoa = NA_real_, mean_di = NA_real_))
  }
  ev <- xmaxent_heldout_loglik(sp, env_df[test_idx, , drop = FALSE], occ_test, fit = fit, bias_weights = bw_te)
  log_w <- if (is.null(bw_te)) rep(0, length(test_idx)) else log(bw_te)
  m_w <- max(log_w)
  null_mean <- mean(log_w[occ_test + 1L]) - (m_w + log(sum(exp(log_w - m_w))))
  eta_te <- xmaxent_predict(sp, env_df[test_idx, , drop = FALSE], fit = fit, type = "link")
  aoa_metrics <- if (length(train_idx) >= 4L) {
    tr_folds <- if (!is.null(blocks) && length(unique(blocks[train_idx])) >= 2L) blocks[train_idx] else NULL
    aoa_te <- xmaxent_aoa(sp, env_df[test_idx, , drop = FALSE], fit = fit, folds = tr_folds)
    list(frac = mean(aoa_te$aoa, na.rm = TRUE), mean_di = mean(aoa_te$di, na.rm = TRUE))
  } else {
    list(frac = NA_real_, mean_di = NA_real_)
  }
  list(
    converged = TRUE,
    test_loglik = ev$loglik,
    test_loglik_mean = ev$mean_log_score,
    null_loglik_mean = null_mean,
    gain_over_null = ev$mean_log_score - null_mean,
    test_auc = .wilcoxon_auc(eta_te[occ_test + 1L], eta_te),
    frac_in_aoa = aoa_metrics$frac,
    mean_di = aoa_metrics$mean_di,
    lambdas = fit$lambdas
  )
}

#' Spatial / Block Cross-Validation with Optional Exclusion Buffers
#'
#' Evaluates out-of-sample transfer by leaving out entire spatial blocks
#' (both occurrences and background), with optional Euclidean or great-circle
#' exclusion buffers and nested inner-block candidate tuning.
#'
#' @inheritParams xmaxent_space
#' @param blocks Integer or factor block ID of length `nrow(env)` (each block must contain >= 1 occurrence).
#' @param feature_sets Named list of feature-type character vectors.
#' @param betas Numeric vector of positive `beta_multiplier` candidates.
#' @param optimizer Optimizer name (default `"lkj_vine"`).
#' @param penalty `"lasso"` or `"group"`.
#' @param max_iter Maximum outer iterations per fit.
#' @param coords Optional 2-column matrix/data.frame of coordinates (required when `buffer > 0`).
#' @param buffer Non-negative exclusion width around held-out blocks (default `0`).
#' @param lonlat Logical; `TRUE` for Haversine km distances, `FALSE` (default) for Euclidean.
#' @param ... Additional arguments passed to [xmaxent_fit()].
#' @return Named list with `folds`, `mean_gain_over_null`, `lambdas`, and `tuning`.
#' @export
#' @examples
#' set.seed(1)
#' env <- data.frame(temp = rep(seq(0, 1, length.out = 10), 3))
#' cv <- xmaxent_spatial_cv(env, c(7L, 8L, 16L, 18L, 27L, 29L),
#'                          blocks = rep(1:3, each = 10),
#'                          feature_sets = list(linear = "linear"),
#'                          optimizer = "newton")
#' cv$folds
xmaxent_spatial_cv <- function(
    env,
    sample_indices,
    blocks,
    feature_sets = list(lqh = c("linear", "quadratic", "hinge")),
    betas = 1.0,
    bias_weights = NULL,
    optimizer = "lkj_vine",
    scale_env = "zscore",
    penalty = "lasso",
    n_hinges = 10L,
    n_splines = 6L,
    max_iter = 500L,
    coords = NULL,
    buffer = 0,
    lonlat = FALSE,
    ...) {
  env_df <- as.data.frame(env)
  n_pts <- nrow(env_df)
  if (length(blocks) != n_pts || anyNA(blocks)) {
    stop("`blocks` must have length nrow(env) without NA.", call. = FALSE)
  }
  if (!is.numeric(buffer) || length(buffer) != 1L || !is.finite(buffer) || buffer < 0) {
    stop("`buffer` must be a single finite non-negative number.", call. = FALSE)
  }
  occ_1 <- as.integer(sample_indices) + 1L
  if (anyNA(occ_1) || any(occ_1 < 1L | occ_1 > n_pts)) {
    stop("`sample_indices` must be valid 0-based row indices.", call. = FALSE)
  }
  ids <- sort(unique(blocks))
  if (length(ids) < 2L) stop("Need at least 2 blocks for spatial CV.", call. = FALSE)
  if (!all(ids %in% blocks[occ_1])) stop("Each block must contain at least one occurrence.", call. = FALSE)

  xy <- if (buffer > 0) {
    m <- as.matrix(coords)
    if (nrow(m) != n_pts || ncol(m) != 2L || any(!is.finite(m))) {
      stop("`coords` must be a finite n_pts x 2 matrix when buffer > 0.", call. = FALSE)
    }
    m
  } else {
    NULL
  }

  min_dist <- if (buffer > 0) .compute_block_min_dists(xy, blocks, ids, lonlat) else NULL

  fs_nms <- names(feature_sets)
  if (is.null(fs_nms)) {
    fs_nms <- paste0("fs_", seq_along(feature_sets))
  } else {
    empty_nm <- !nzchar(fs_nms)
    if (any(empty_nm)) fs_nms[empty_nm] <- paste0("fs_", which(empty_nm))
  }
  names(feature_sets) <- fs_nms
  grid <- expand.grid(
    feature_set = fs_nms,
    beta = as.numeric(betas),
    stringsAsFactors = FALSE
  )
  if (nrow(grid) > 1L && length(ids) < 3L) {
    stop("Need at least 3 blocks for nested hyperparameter tuning.", call. = FALSE)
  }

  .run_spatial_buffer(
    env_df, occ_1, blocks, ids, grid, feature_sets, bias_weights,
    optimizer, scale_env, penalty, n_hinges, n_splines, max_iter,
    buffer = buffer, min_dist = min_dist, include_buffer_col = FALSE, ...
  )
}

.run_spatial_buffer <- function(
    env_df, occ_1, blocks, ids, grid, feature_sets, bias_weights,
    optimizer, scale_env, penalty, n_hinges, n_splines, max_iter,
    buffer, min_dist, include_buffer_col, ...) {
  fold_rows <- vector("list", length(ids))
  lambdas_out <- vector("list", length(ids))
  tuning_out <- vector("list", length(ids))
  all_cells <- seq_along(blocks)

  for (fi in seq_along(ids)) {
    held <- ids[fi]
    test_idx <- which(blocks == held)
    pool_idx <- which(blocks != held)
    train_idx <- .train_cells_for_block(all_cells, blocks, held, buffer, min_dist)

    best_idx <- 1L
    if (nrow(grid) > 1L) {
      inner_ids <- sort(unique(blocks[train_idx]))
      inner_ids <- inner_ids[inner_ids %in% blocks[intersect(occ_1, train_idx)]]
      if (length(inner_ids) < 2L) {
        stop(sprintf("Fewer than two inner blocks retain occurrences at buffer %g for block %s.", buffer, held), call. = FALSE)
      }
      cand_scores <- rep(-Inf, nrow(grid))
      for (ci in seq_len(nrow(grid))) {
        fs_nm <- grid$feature_set[ci]
        types <- feature_sets[[fs_nm]]
        b_val <- grid$beta[ci]
        inner_sc <- numeric(length(inner_ids))
        ok_all <- TRUE
        for (ii in seq_along(inner_ids)) {
          in_te <- train_idx[blocks[train_idx] == inner_ids[ii]]
          in_tr <- .train_cells_for_block(train_idx, blocks, inner_ids[ii], buffer, min_dist)
          ev_in <- .fit_eval_fold(
            env_df, occ_1, in_tr, in_te, types, b_val, bias_weights,
            optimizer, scale_env, penalty, n_hinges, n_splines, max_iter,
            blocks = blocks, ...
          )
          if (!isTRUE(ev_in$converged)) { ok_all <- FALSE; break }
          inner_sc[ii] <- ev_in$test_loglik_mean
        }
        if (ok_all) cand_scores[ci] <- mean(inner_sc)
      }
      if (!any(is.finite(cand_scores))) stop(sprintf("No candidate converged in inner folds of block %s.", held), call. = FALSE)
      best_idx <- which.max(cand_scores)
      tuning_out[[fi]] <- transform(grid, inner_mean_loglik = cand_scores)
    }

    sel_fs <- grid$feature_set[best_idx]
    sel_beta <- grid$beta[best_idx]
    res <- .fit_eval_fold(
      env_df, occ_1, train_idx, test_idx, feature_sets[[sel_fs]], sel_beta, bias_weights,
      optimizer, scale_env, penalty, n_hinges, n_splines, max_iter,
      blocks = blocks, ...
    )
    lambdas_out[[fi]] <- res$lambdas
    row_df <- data.frame(
      block = held,
      feature_set = sel_fs,
      beta = sel_beta,
      n_train_cells = length(train_idx),
      n_excluded_cells = length(pool_idx) - length(train_idx),
      n_test_cells = length(test_idx),
      n_train_occ = sum(occ_1 %in% train_idx),
      n_test_occ = sum(occ_1 %in% test_idx),
      converged = isTRUE(res$converged),
      test_loglik = res$test_loglik,
      test_loglik_mean = res$test_loglik_mean,
      null_loglik_mean = res$null_loglik_mean,
      gain_over_null = res$gain_over_null,
      test_auc = res$test_auc,
      frac_in_aoa = res$frac_in_aoa,
      mean_di = res$mean_di,
      stringsAsFactors = FALSE
    )
    if (isTRUE(include_buffer_col)) {
      row_df <- cbind(data.frame(buffer = buffer, stringsAsFactors = FALSE), row_df)
    }
    fold_rows[[fi]] <- row_df
  }

  folds <- do.call(rbind, fold_rows)
  list(
    folds = folds,
    mean_gain_over_null = mean(folds$gain_over_null, na.rm = TRUE),
    lambdas = lambdas_out,
    tuning = tuning_out
  )
}

#' Evaluate Spatial Transfer Gain Across Exclusion Buffer Widths
#'
#' Holds every test block, its occurrences, and its exposure-only null fixed
#' while sweeping `buffers` around each held-out block.
#'
#' @inheritParams xmaxent_spatial_cv
#' @param buffers Non-negative numeric vector of exclusion buffer widths.
#' @return Named list with `folds`, `summary`, `lambdas`, and `tuning`.
#' @export
#' @examples
#' xy <- cbind(x = seq_len(30), y = rep(0, 30))
#' env <- data.frame(temp = sin(seq_len(30) / 5) + seq(0, 1, length.out = 30))
#' blocks <- rep(1:3, each = 10)
#' occ <- c(7L, 8L, 9L, 17L, 18L, 19L, 27L, 28L, 29L)
#' td <- xmaxent_transfer_distance(env, occ, blocks, xy, buffers = c(0, 3),
#'                                 feature_sets = list(lin = "linear"),
#'                                 optimizer = "newton")
#' td$summary
xmaxent_transfer_distance <- function(
    env,
    sample_indices,
    blocks,
    coords,
    buffers,
    lonlat = FALSE,
    feature_sets = list(lqh = c("linear", "quadratic", "hinge")),
    betas = 1.0,
    bias_weights = NULL,
    optimizer = "lkj_vine",
    scale_env = "zscore",
    penalty = "lasso",
    n_hinges = 10L,
    n_splines = 6L,
    max_iter = 500L,
    ...) {
  env_df <- as.data.frame(env)
  n_pts <- nrow(env_df)
  if (!is.numeric(buffers) || !length(buffers) || anyNA(buffers) || any(!is.finite(buffers)) || any(buffers < 0)) {
    stop("`buffers` must contain finite non-negative numbers.", call. = FALSE)
  }
  buffers <- sort(unique(as.double(buffers)))
  occ_1 <- as.integer(sample_indices) + 1L
  ids <- sort(unique(blocks))
  if (length(ids) < 2L) stop("Need at least 2 blocks for spatial transfer.", call. = FALSE)
  if (!all(ids %in% blocks[occ_1])) stop("Each block must contain at least one occurrence.", call. = FALSE)
  xy <- as.matrix(coords)
  if (nrow(xy) != n_pts || ncol(xy) != 2L || any(!is.finite(xy))) {
    stop("`coords` must be a finite n_pts x 2 matrix.", call. = FALSE)
  }
  fs_nms <- names(feature_sets)
  if (is.null(fs_nms)) {
    fs_nms <- paste0("fs_", seq_along(feature_sets))
  } else {
    empty_nm <- !nzchar(fs_nms)
    if (any(empty_nm)) fs_nms[empty_nm] <- paste0("fs_", which(empty_nm))
  }
  names(feature_sets) <- fs_nms
  grid <- expand.grid(feature_set = fs_nms, beta = as.numeric(betas), stringsAsFactors = FALSE)
  if (nrow(grid) > 1L && length(ids) < 3L) {
    stop("Need at least 3 blocks for nested hyperparameter tuning.", call. = FALSE)
  }
  min_dist <- if (any(buffers > 0)) .compute_block_min_dists(xy, blocks, ids, lonlat) else NULL

  runs <- lapply(buffers, function(buf) {
    .run_spatial_buffer(
      env_df, occ_1, blocks, ids, grid, feature_sets, bias_weights,
      optimizer, scale_env, penalty, n_hinges, n_splines, max_iter,
      buffer = buf, min_dist = min_dist, include_buffer_col = TRUE, ...
    )
  })
  names(runs) <- format(buffers, trim = TRUE, scientific = FALSE)
  folds <- do.call(rbind, unname(lapply(runs, `[[`, "folds")))
  rownames(folds) <- NULL
  sum_df <- data.frame(
    buffer = buffers,
    mean_gain_over_null = vapply(runs, `[[`, numeric(1), "mean_gain_over_null"),
    mean_test_auc = vapply(runs, function(r) mean(r$folds$test_auc, na.rm = TRUE), numeric(1)),
    mean_frac_in_aoa = vapply(runs, function(r) mean(r$folds$frac_in_aoa, na.rm = TRUE), numeric(1)),
    mean_di = vapply(runs, function(r) mean(r$folds$mean_di, na.rm = TRUE), numeric(1)),
    stringsAsFactors = FALSE
  )
  list(
    folds = folds,
    summary = sum_df,
    lambdas = lapply(runs, `[[`, "lambdas"),
    tuning = lapply(runs, `[[`, "tuning")
  )
}
