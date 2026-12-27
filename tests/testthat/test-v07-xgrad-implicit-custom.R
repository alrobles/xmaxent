test_that("xmaxent_implicit_sensitivity matches finite differences across hyperpar, background_ij, and presence_ij", {
  set.seed(505)
  n <- 70L
  env <- list(
    bio1 = seq(-1.5, 1.5, length.out = n),
    bio2 = sin(seq(0, 3.5, length.out = n))
  )
  occ <- seq(45L, 64L, by = 1L)
  sp <- xmaxent_space(env, occ, types = c("linear", "quadratic"))

  fit <- xmaxent_fit(
    sp,
    optimizer = "pseudo_huber",
    homotopy = FALSE,
    polish_cd = FALSE,
    smoothing_eps = 1e-3,
    beta_multiplier = 0.5,
    gradient_tolerance = 1e-10,
    convergence = 1e-12
  )
  target <- c(1.0, -0.4, 0.3, -0.2)

  # 1. Global hyperpar sensitivity
  s_hyp <- xmaxent_implicit_sensitivity(
    sp, fit, mode = "hyperpar",
    grad_target = target,
    beta_multiplier = 0.5, smoothing_eps = 1e-3,
    solver = "cg", tol = 1e-10
  )
  eps_bm <- 1e-4
  eval_bm <- function(bm) {
    sp_l <- xmaxent_space(env, occ, types = c("linear", "quadratic"))
    f_l <- xmaxent_fit(
      sp_l, optimizer = "pseudo_huber", homotopy = FALSE, polish_cd = FALSE,
      smoothing_eps = 1e-3, beta_multiplier = bm,
      gradient_tolerance = 1e-10, convergence = 1e-12
    )
    sum(f_l$lambdas * target)
  }
  fd_bm <- (eval_bm(0.5 * (1 + eps_bm)) - eval_bm(0.5 * (1 - eps_bm))) / (2 * eps_bm)
  expect_lte(abs(s_hyp$grad_phi[1L] - fd_bm), 5e-4)

  # 2. Validation NLL multi-group hyperpar sensitivity
  s_val <- xmaxent_implicit_sensitivity(
    sp, fit, mode = "hyperpar",
    val_env = env, val_indices = 48L:58L,
    hyper_groups = c(1L, 1L, 2L, 2L),
    beta_multiplier = 0.5, smoothing_eps = 1e-3,
    solver = "cholesky"
  )
  expect_equal(length(s_val$grad_phi), 2L)
  expect_true(all(is.finite(s_val$grad_phi)))

  # 3. Background IJ & Presence IJ exact central finite differences
  occ_int <- 20L:42L
  sp_int <- xmaxent_space(env, occ_int, types = c("linear", "quadratic"))
  f_int_ph <- xmaxent_fit(
    sp_int, optimizer = "pseudo_huber", homotopy = FALSE, polish_cd = FALSE,
    smoothing_eps = 1e-3, beta_multiplier = 0.5, precondition = FALSE,
    gradient_tolerance = 1e-11, convergence = 1e-13
  )
  s_bg <- xmaxent_implicit_sensitivity(
    sp_int, f_int_ph, mode = "background_ij",
    grad_target = target, beta_multiplier = 0.5, smoothing_eps = 1e-3, tol = 1e-11
  )
  expect_equal(length(s_bg$grad_phi), n)
  expect_true(all(is.finite(s_bg$grad_phi)))

  eps_bg <- 1e-4
  eval_bg <- function(d) {
    bw <- rep(1.0, n)
    bw[10L] <- exp(d)
    sp_b <- xmaxent_space(env, occ_int, types = c("linear", "quadratic"), bias_weights = bw)
    fb <- xmaxent_fit(
      sp_b, optimizer = "pseudo_huber", homotopy = FALSE, polish_cd = FALSE,
      smoothing_eps = 1e-3, beta_multiplier = 0.5, precondition = FALSE,
      gradient_tolerance = 1e-11, convergence = 1e-13
    )
    sum(fb$lambdas * target)
  }
  fd_bg <- (eval_bg(eps_bg) - eval_bg(-eps_bg)) / (2 * eps_bg)
  expect_lte(abs(s_bg$grad_phi[10L] - fd_bg), 1e-6)

  occ_big <- rep(occ_int, each = 50L)
  sp_big <- xmaxent_space(env, occ_big, types = c("linear", "quadratic"))
  ref_big <- xmaxent_refit(sp_big, xmaxent_fit(sp_big, optimizer = "newton", beta_multiplier = 0.05))
  expect_true(ref_big$converged)
  s_pr <- xmaxent_implicit_sensitivity(
    sp_big, ref_big, mode = "presence_ij",
    grad_target = target, beta_multiplier = 0.0, smoothing_eps = 0.0, tol = 1e-11
  )
  expect_equal(length(s_pr$grad_phi), length(occ_big))
  expect_lte(abs(sum(s_pr$grad_phi)), 1e-10)

  sp_p <- xmaxent_space(env, c(occ_big, occ_int[1L]), types = c("linear", "quadratic"))
  ref_p <- xmaxent_refit(sp_p, xmaxent_fit(sp_p, optimizer = "newton", beta_multiplier = 0.05))
  sp_m <- xmaxent_space(env, occ_big[-1L], types = c("linear", "quadratic"))
  ref_m <- xmaxent_refit(sp_m, xmaxent_fit(sp_m, optimizer = "newton", beta_multiplier = 0.05))
  fd_pr <- 0.5 * sum((ref_p$lambdas - ref_m$lambdas) * target)
  expect_lte(abs(s_pr$grad_phi[1L] - fd_pr), 1e-5)
})

test_that("xmaxent_custom_feature compiles xgrad graphs, matches Dual derivatives, fits, predicts, and weights AOA", {
  set.seed(606)
  cf <- xmaxent_custom_feature(
    ~ exp(-0.5 * ((bio1 - t_opt) / width)^2) * plogis(2 * (t_max - bio1)),
    vars = "bio1",
    params = c(t_opt = 0.3, width = 0.6, t_max = 1.1),
    name = "tpc_bio1"
  )

  xs <- seq(-1.2, 1.5, length.out = 9L)
  ev <- xmaxent_custom_feature_eval(cf, list(bio1 = xs))
  h <- 1e-6
  ev_p <- xmaxent_custom_feature_eval(cf, list(bio1 = xs + h), derivatives = FALSE)$values
  ev_m <- xmaxent_custom_feature_eval(cf, list(bio1 = xs - h), derivatives = FALSE)$values
  fd_x <- (ev_p - ev_m) / (2 * h)
  expect_lte(max(abs(ev$d_vars[, "bio1"] - fd_x)), 1e-8)

  n <- 120L
  env <- list(bio1 = seq(-1.5, 1.5, length.out = n), bio2 = cos(seq(0, 3, length.out = n)))
  occ <- seq(65L, 95L, by = 2L)
  sp <- xmaxent_space(env, occ, types = "linear", custom_features = cf)
  inf <- xmaxent_space_info(sp)
  expect_true("tpc_bio1" %in% inf$feature_names)
  expect_true("custom_xgrad" %in% inf$feature_kinds)

  fit <- xmaxent_fit(sp, optimizer = "xsolver_prox", beta_multiplier = 0.2)
  expect_true(fit$converged)

  pred <- xmaxent_predict(sp, env, fit = fit, type = "cloglog", clamp = FALSE)
  expect_equal(length(pred), n)
  expect_true(all(is.finite(pred) & pred >= 0 & pred <= 1))

  aoa <- xmaxent_aoa(sp, env, fit = fit, weights = "model")
  expect_true(all(is.finite(aoa$weights)))
})
