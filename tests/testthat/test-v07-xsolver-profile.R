test_that("xsolver_prox and xsolver_newton_cg match newton across L1, Elastic-Net, monotone, MCP/SCAD, and Group-Lasso", {
  set.seed(101)
  n <- 120L
  env <- list(
    bio1 = seq(-1.5, 1.5, length.out = n),
    bio2 = sin(seq(0, 4, length.out = n)),
    noise = rnorm(n)
  )
  occ <- seq(82L, 118L, by = 2L)
  sp <- xmaxent_space(env, occ, types = c("linear", "quadratic", "hinge"), n_hinges = 4L)

  tab <- xmaxent_benchmark_solvers(
    sp,
    optimizers = c("newton", "xsolver_prox", "xsolver_newton_cg")
  )
  expect_true(all(tab$converged))
  expect_true(all(tab$kl_to_ref < 1e-8))
  expect_true(all(abs(tab$primal_gap) < 1e-6))
  expect_true(all(tab$kkt_residual < 1e-6))

  # Elastic-Net (alpha = 0.5)
  tab_en <- xmaxent_benchmark_solvers(
    sp,
    optimizers = c("newton", "xsolver_prox", "xsolver_newton_cg"),
    alpha = 0.5,
    beta_multiplier = 0.8
  )
  expect_true(all(tab_en$converged))
  expect_true(all(tab_en$kl_to_ref < 1e-8))
  expect_true(all(abs(tab_en$primal_gap) < 1e-6))

  # Non-convex MCP
  tab_mcp <- xmaxent_benchmark_solvers(
    sp,
    optimizers = c("newton", "xsolver_prox", "xsolver_newton_cg"),
    penalty = "mcp",
    beta_multiplier = 0.8
  )
  expect_true(all(tab_mcp$converged))
  expect_true(all(tab_mcp$kl_to_ref < 1e-7))

  # Monotone I-spline constraints
  sp_iso <- xmaxent_space(env, occ, types = "ispline", n_splines = 5L)
  for (opt in c("xsolver_prox", "xsolver_newton_cg")) {
    xmaxent_set_lambdas(sp_iso, rep(0, xmaxent_space_info(sp_iso)$num_features))
    fit_iso <- xmaxent_fit(sp_iso, optimizer = opt)
    expect_true(fit_iso$converged, info = opt)
    expect_true(all(fit_iso$lambdas >= -1e-12), info = opt)
  }

  # Group-Lasso on bspline/nspline via xsolver_prox
  sp_grp <- xmaxent_space(env, occ, types = "bspline", n_splines = 5L)
  tab_grp <- xmaxent_benchmark_solvers(
    sp_grp,
    optimizers = c("newton", "xsolver_prox"),
    penalty = "group",
    beta_multiplier = 0.8
  )
  expect_true(all(tab_grp$converged))
  expect_true(all(tab_grp$kl_to_ref < 1e-8))
  expect_error(xmaxent_fit(sp_grp, optimizer = "xsolver_newton_cg", penalty = "group"), "group")
})

test_that("pure-Rust xmaxent_profile_likelihood matches analytical MLE, curvature, and ecological CIs", {
  set.seed(202)
  env <- list(temp = seq(10, 26, length.out = 100L))
  vsp <- xmaxent_vsp(env, optimum = c(temp = 18), breadth = c(temp = 2.5), n = 80L)
  sp <- xmaxent_space(vsp$env_vals, vsp$sample_indices, types = c("linear", "quadratic"))
  fit <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.05)
  mle <- xmaxent_refit(sp, fit)

  pl_coef <- xmaxent_profile_likelihood(sp, mle, target = "temp_linear", parameter = "coefficient")
  expect_equal(pl_coef$estimate, mle$lambdas[1L], tolerance = 1e-12)
  expect_true(all(pl_coef$table$converged))
  expect_equal(min(abs(pl_coef$table$relative)), 0, tolerance = 1e-12)
  expect_true(all(pl_coef$table$relative <= 1e-10))

  niche <- xmaxent_niche(sp, mle)
  pl_opt <- xmaxent_profile_likelihood(niche, target = "temp", parameter = "optimum")
  expect_equal(pl_opt$status, "interior_peak")
  expect_true(pl_opt$ci[1L] < pl_opt$estimate && pl_opt$estimate < pl_opt$ci[2L])

  pl_br <- xmaxent_profile_likelihood(niche, target = "temp", parameter = "breadth")
  expect_true(pl_br$ci[1L] < pl_br$estimate)
  expect_true(all(pl_br$table$relative <= 1e-10))
})
