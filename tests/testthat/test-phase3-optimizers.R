test_that("Phase 3: solver polishes (irls_ridge, pseudo_huber monotone boundary, subset reuse)", {
  set.seed(41)
  n <- 100L
  env <- list(
    bio1 = seq(-1, 1, length.out = n),
    bio2 = sin(seq(0, 4, length.out = n)),
    noise = rnorm(n)
  )
  occ <- seq(70L, 98L, by = 2L)
  sp <- xmaxent_space(env, occ, types = c("linear", "quadratic", "hinge"), n_hinges = 4L)

  tab <- xmaxent_benchmark_solvers(
    sp,
    optimizers = c("newton", "lkj_vine", "irls_ridge", "owlqn", "tmpn_orthant", "pseudo_huber", "fista_bb")
  )
  expect_true(all(tab$converged[tab$optimizer %in% c("newton", "lkj_vine", "irls_ridge", "owlqn", "tmpn_orthant", "pseudo_huber")]))
  expect_true(all(tab$kl_to_ref[tab$optimizer == "irls_ridge"] < 1e-8))

  # Subset reuse with hessian_refresh = 4L matches hessian_refresh = 1L
  for (opt in c("newton", "lkj_vine")) {
    xmaxent_set_lambdas(sp, rep(0, xmaxent_space_info(sp)$num_features))
    f1 <- xmaxent_fit(sp, optimizer = opt, hessian_refresh = 1L)
    xmaxent_set_lambdas(sp, rep(0, xmaxent_space_info(sp)$num_features))
    f4 <- xmaxent_fit(sp, optimizer = opt, hessian_refresh = 4L)
    expect_true(f4$converged, info = opt)
    expect_lte(abs(f4$loss - f1$loss), 1e-8)
  }

  # pseudo_huber smooth mode respects monotone boundary constraints
  sp_mono <- xmaxent_space(env, occ, types = "linear", monotone = c(bio1 = "decreasing"))
  f_ph <- xmaxent_fit(
    sp_mono,
    optimizer = "pseudo_huber",
    homotopy = FALSE,
    polish_cd = FALSE,
    smoothing_eps = 1e-3,
    beta_multiplier = 0.5
  )
  mono_idx <- which(xmaxent_space_info(sp_mono)$sign_constraints == -1L)
  expect_true(all(f_ph$lambdas[mono_idx] <= 1e-12))
})

test_that("Phase 3 Route A: Group-Lasso works natively in lkj_vine, newton (Hebden), and fista_bb", {
  set.seed(77)
  n <- 120L
  env <- list(
    bio1 = seq(-2, 2, length.out = n),
    bio2 = cos(seq(0, 5, length.out = n))
  )
  occ <- c(10L, 22L, 38L, 48L, 52L, 56L, 62L, 74L, 88L, 105L)

  for (tp in c("bspline", "nspline")) {
    sp <- xmaxent_space(env, occ, types = tp, n_splines = 5L)
    tab <- xmaxent_benchmark_solvers(
      sp,
      optimizers = c("newton", "lkj_vine", "fista_bb"),
      penalty = "group",
      beta_multiplier = 0.8
    )
    expect_true(all(tab$converged), info = tp)
    expect_true(all(tab$kl_to_ref < 1e-8), info = tp)
    expect_true(all(abs(tab$primal_gap) < 1e-6), info = tp)
  }
})

test_that("Phase 3 Route B: Scale-invariant Elastic-Net agrees across solvers and stabilizes separation", {
  set.seed(15)
  n <- 120L
  x <- rnorm(n)
  z <- rnorm(n)
  env <- list(tiny = 1e-4 * x, huge = 1e4 * z + 1e5, col = 1e-4 * x + 1e-10 * rnorm(n))
  env$tiny[91:120] <- env$tiny[91:120] + 1.5e-4
  sp <- xmaxent_space(env, 90:119, types = c("linear", "quadratic"))

  tab <- xmaxent_benchmark_solvers(
    sp,
    optimizers = c("newton", "lkj_vine", "fista_bb", "owlqn", "tmpn_orthant", "pseudo_huber", "irls_ridge"),
    alpha = 0.5,
    beta_multiplier = 0.8
  )
  expect_true(all(tab$converged))
  expect_true(all(tab$kl_to_ref < 1e-8))
  expect_true(all(abs(tab$primal_gap) < 1e-6))

  # Complete separation stabilized by Elastic-Net alpha = 0.5
  sp_sep <- xmaxent_space(list(x = seq(0, 1, length.out = 50)), c(49L, 49L, 49L), types = "linear")
  f_en <- xmaxent_fit(sp_sep, optimizer = "newton", beta_multiplier = 0.1, alpha = 0.5)
  expect_true(f_en$converged)
  expect_true(all(is.finite(f_en$lambdas)))
})

test_that("Phase 3 Route C: Folded MCP and SCAD via LLA reduce bias while preserving sparsity", {
  set.seed(88)
  n <- 150L
  sig <- seq(-2, 2, length.out = n)
  noise1 <- rnorm(n)
  noise2 <- rnorm(n)
  p_true <- exp(-0.5 * (sig / 0.8)^2)
  occ <- sample.int(n, size = 120L, replace = TRUE, prob = p_true) - 1L
  env <- list(sig = sig, noise1 = noise1, noise2 = noise2)

  sp <- xmaxent_space(env, occ, types = c("linear", "quadratic"), scale_env = "zscore")
  f_lasso <- xmaxent_fit(sp, optimizer = "newton", penalty = "lasso", beta_multiplier = 1.5)
  xmaxent_set_lambdas(sp, rep(0, xmaxent_space_info(sp)$num_features))
  f_mcp <- xmaxent_fit(sp, optimizer = "newton", penalty = "mcp", beta_multiplier = 1.5, lla_steps = 3L)
  xmaxent_set_lambdas(sp, rep(0, xmaxent_space_info(sp)$num_features))
  f_scad <- xmaxent_fit(sp, optimizer = "lkj_vine", penalty = "scad", beta_multiplier = 1.5, lla_steps = 3L)

  expect_true(f_mcp$converged && f_scad$converged)
  expect_lt(f_mcp$unpenalized_loss, f_lasso$unpenalized_loss + 1e-6)
  expect_lt(f_scad$unpenalized_loss, f_lasso$unpenalized_loss + 1e-6)

  # Group-MCP on bspline
  sp_b <- xmaxent_space(list(sig = sig, noise1 = noise1), occ, types = "bspline", n_splines = 5L)
  f_gmcp <- xmaxent_fit(sp_b, optimizer = "lkj_vine", penalty = "group_mcp", beta_multiplier = 1.0)
  expect_true(f_gmcp$converged)
})

test_that("Phase 3 Route D & E: Anderson AA(5), xmaxent_beta_max, and Strong-Rule path match exact oracle", {
  set.seed(123)
  n <- 100L
  env <- list(
    bio1 = seq(-1, 1, length.out = n),
    bio2 = 0.7 * seq(-1, 1, length.out = n) + 0.3 * rnorm(n),
    noise1 = rnorm(n),
    noise2 = rnorm(n)
  )
  occ <- 70:98L
  sp <- xmaxent_space(env, occ, types = c("linear", "quadratic", "hinge"), n_hinges = 4L)

  # Anderson AA(5) vs AA(0)
  xmaxent_set_lambdas(sp, rep(0, xmaxent_space_info(sp)$num_features))
  f_aa0 <- xmaxent_fit(sp, optimizer = "fista_bb", anderson_memory = 0L, max_iter = 400L)
  xmaxent_set_lambdas(sp, rep(0, xmaxent_space_info(sp)$num_features))
  f_aa5 <- xmaxent_fit(sp, optimizer = "fista_bb", anderson_memory = 5L, max_iter = 400L)
  expect_true(f_aa5$converged)
  expect_lte(abs(f_aa5$loss - f_aa0$loss), 1e-6)

  # Closed-form beta_max threshold
  bmax <- xmaxent_beta_max(sp)
  expect_true(is.finite(bmax) && bmax > 0)
  xmaxent_set_lambdas(sp, rep(0, xmaxent_space_info(sp)$num_features))
  f_above <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = bmax * 1.0001)
  expect_equal(f_above$df, 0L)
  expect_true(all(f_above$lambdas == 0))

  xmaxent_set_lambdas(sp, rep(0, xmaxent_space_info(sp)$num_features))
  f_below <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = bmax * 0.98)
  expect_gte(f_below$df, 1L)

  # Strong-rule path matches unscreened path across all steps
  p_sr <- xmaxent_path(sp, n_betas = 8L, beta_min_ratio = 0.05, optimizer = "newton",
                       type = "penalized", strong_rule = TRUE)
  p_no <- xmaxent_path(sp, betas = p_sr$table$beta[p_sr$table$status == "fit"],
                       optimizer = "newton", type = "penalized", strong_rule = FALSE)
  expect_equal(p_sr$table$df, p_no$table$df)
  expect_equal(p_sr$table$loglik, p_no$table$loglik, tolerance = 1e-6)
  lam_diffs <- vapply(seq_along(p_sr$fits), function(k) {
    max(abs(p_sr$fits[[k]]$lambdas - p_no$fits[[k]]$lambdas))
  }, numeric(1))
  expect_lte(max(lam_diffs), 1e-6)
})
