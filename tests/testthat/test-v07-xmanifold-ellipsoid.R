test_that("xmaxent_ellipsoid_fit enforces SPD where unconstrained LQP turns indefinite", {
  set.seed(303)
  n <- 160L
  env <- list(
    bio1 = seq(-2, 2, length.out = n),
    bio2 = cos(seq(0, 5, length.out = n)) * 1.5
  )
  # Skewed tail sample where unconstrained quadratic term can turn convex/indefinite
  occ <- c(140L:158L)
  sp <- xmaxent_space(env, occ, types = c("linear", "quadratic", "product"))

  f_free <- xmaxent_fit(sp, optimizer = "newton", beta_multiplier = 0.05)
  el_free <- xmaxent_maxent_to_ellipsoid(sp, f_free)
  expect_false(el_free$is_spd)
  expect_equal(el_free$status, "indefinite_or_boundary")

  for (geom in c("spd_log_chol", "corr_phc")) {
    efit <- xmaxent_ellipsoid_fit(
      sp,
      geometry = geom,
      method = "rlbfgs",
      reg_tau = 5e-2,
      reg_nu = 5e-2,
      max_iter = 600L
    )
    expect_s3_class(efit, "xmaxent_ellipsoid_fit")
    expect_true(efit$ellipsoid$is_spd, info = geom)
    expect_equal(efit$ellipsoid$status, "ellipsoid", info = geom)
    expect_true(efit$rgrad_norm < 1e-4, info = geom)

    # Bounded spatial extrapolation under clamp = FALSE around fitted center
    mu_hat <- efit$ellipsoid$mu
    ext <- list(
      bio1 = c(mu_hat[1L] - 20, mu_hat[1L], mu_hat[1L] + 20),
      bio2 = c(mu_hat[2L] - 20, mu_hat[2L], mu_hat[2L] + 20)
    )
    lp <- xmaxent_predict(sp, ext, fit = efit, type = "link", clamp = FALSE)
    expect_true(lp[1L] < lp[2L] && lp[3L] < lp[2L], info = geom)
  }
})

test_that("xmaxent_ellipsoid_fit recovers correlated virtual ellipsoid including extreme rho = 0.995", {
  set.seed(404)
  cor_true <- matrix(c(1, 0.7, 0.7, 1), 2, 2)
  env <- xmaxent_virtual_env(n = 2000L, k = 2L, design = "lkj_gaussian", seed = 9L)
  set.seed(11L)
  vsp <- xmaxent_vsp(
    env,
    optimum = c(env1 = 0.1, env2 = -0.15),
    breadth = c(env1 = 0.8, env2 = 1.0),
    cor = cor_true,
    n = 120L
  )
  sp <- xmaxent_space(vsp$env_vals, vsp$sample_indices, types = c("linear", "quadratic", "product"))

  for (geom in c("spd_log_chol", "corr_phc")) {
    efit <- xmaxent_ellipsoid_fit(sp, geometry = geom, reg_tau = 1e-4, n_starts = 2L)
    eq <- xmaxent_ellipsoid_equiv(
      sp, efit,
      mu = c(env1 = 0.1, env2 = -0.15),
      breadth = c(env1 = 0.8, env2 = 1.0),
      cor = cor_true
    )
    expect_true(efit$ellipsoid$is_spd, info = geom)
    expect_gt(eq$schoener_d, 0.88)
  }

  # Extreme collinearity rho = 0.995 via PHC bijection and corr_phc
  cor_ext <- matrix(c(1, 0.995, 0.995, 1), 2, 2)
  phc <- xmaxent_phc_cor(2L, cor = cor_ext)
  back <- xmaxent_phc_cor(2L, w = phc$w)
  expect_lte(max(abs(back$cor - cor_ext)), 1e-11)
  expect_lte(max(abs(tcrossprod(back$cholesky) - cor_ext)), 1e-11)

  # B_p^+ canonicalization removes 90-degree rotation + mirror ambiguity
  rot <- matrix(c(0, 1, -1, 0), 2, 2)
  c1 <- xmaxent_canonicalize_ellipsoid(c(0, 0), c(1, 3), c(1.5, 2), rot)
  c2 <- xmaxent_canonicalize_ellipsoid(c(0, 0), c(2, 1), c(3, 1.5), diag(2))
  expect_equal(c1$breadth_plus, c2$breadth_plus, tolerance = 1e-12)
  expect_equal(c1$breadth_minus, c2$breadth_minus, tolerance = 1e-12)
})
