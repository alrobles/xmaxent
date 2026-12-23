test_that("Classic MaxEnt superset: auto types, java schedule, .lambdas I/O, and jackknife", {
  skip_if_not_installed("xmaxentrust")
  skip_if_not_installed("maxentrust")

  gdir <- system.file("extdata", "golden", "asym", package = "maxentrust")
  skip_if(!nzchar(gdir) || !dir.exists(gdir))

  # 10x10 asymmetric grid matching maxentrust golden fixture
  r_b1 <- as.numeric(t(as.matrix(utils::read.table(file.path(gdir, "bio1.asc"), skip = 6))))
  r_b2 <- as.numeric(t(as.matrix(utils::read.table(file.path(gdir, "bio2.asc"), skip = 6))))
  prescale <- function(v) (v - min(v)) / (max(v) - min(v))
  env_asym <- list(bio1 = prescale(r_b1), bio2 = prescale(r_b2))
  occ_asym <- as.integer(c(68L, 77L, 78L, 79L, 87L, 88L, 89L, 97L, 98L, 99L))

  traj_lqp <- utils::read.csv(file.path(gdir, "trajectory_java_lqp.csv"))
  last_row <- traj_lqp[nrow(traj_lqp), ]

  sp_j <- xmaxent_space(
    env_asym, occ_asym,
    types = c("linear", "quadratic", "product"),
    n_hinges = 0L, n_thresholds = 0L, scale_env = "maxent"
  )
  fit_seq <- xmaxent_fit(
    sp_j, optimizer = "sequential", max_iter = 500L,
    convergence = 0.0, reg_schedule = "java"
  )
  expect_lt(abs(fit_seq$loss - last_row$loss), 1e-10)
  expect_lt(abs(fit_seq$entropy - last_row$entropy), 1e-9)

  fit_nwt <- xmaxent_fit(
    sp_j, optimizer = "newton", reg_schedule = "java",
    gradient_tolerance = 1e-11, convergence = 1e-12
  )
  expect_lte(fit_nwt$loss, fit_seq$loss + 1e-10)
})

test_that("Classic MaxEnt auto types, .lambdas I/O with non-zero bounds, and jackknife work standalone", {
  skip_if_not_installed("xmaxentrust")

  # .lambdas export/import round-trip with non-[0, 1] physical bounds (LQP basis conversion)
  set.seed(11)
  env_phys <- list(
    bio1 = seq(10, 26, length.out = 60),
    bio2 = seq(-5, 15, length.out = 60) + sin(seq(0, 4, length.out = 60))
  )
  sp_phys <- xmaxent_space(
    env_phys, 35:54, types = c("linear", "quadratic", "product"),
    n_hinges = 0L, n_thresholds = 0L, scale_env = "maxent"
  )
  fit_phys <- xmaxent_fit(sp_phys, optimizer = "newton", reg_schedule = "java", beta_multiplier = 0.2)
  tmp <- tempfile(fileext = ".lambdas")
  xmaxent_write_lambdas(sp_phys, tmp, fit = fit_phys)
  expect_true(file.exists(tmp))
  lam_loaded <- xmaxent_read_lambdas(sp_phys, tmp)
  expect_equal(lam_loaded, fit_phys$lambdas, tolerance = 1e-11)

  # auto & auto_3.3 feature selection + xmaxent_classic() wrapper
  set.seed(12)
  env <- list(bio1 = rnorm(120), bio2 = rnorm(120))
  sp_l <- xmaxent_space(env, 0:6, types = "auto", scale_env = "maxent")
  expect_true(all(xmaxent_space_info(sp_l)$feature_kinds == "linear"))

  sp_lq <- xmaxent_space(env, 0:11, types = "auto", scale_env = "maxent")
  expect_setequal(unique(xmaxent_space_info(sp_lq)$feature_kinds), c("linear", "quadratic"))

  sp_33 <- xmaxent_space(env, 0:89, types = "auto_3.3", scale_env = "maxent")
  expect_true("threshold" %in% xmaxent_space_info(sp_33)$feature_kinds)

  cl <- xmaxent_classic(
    env, 70:119, optimizer = "newton", reg_schedule = "java",
    scale_env = "maxent", jackknife = TRUE, importance = TRUE
  )
  expect_s3_class(cl, "xmaxent_classic")
  expect_gte(cl$evaluation$auc, 0.5)
  expect_true(is.finite(cl$evaluation$max_tss))
  expect_true(is.finite(cl$evaluation$partial_roc_ratio))
  expect_equal(nrow(cl$jackknife), 2L)
})

test_that("Virtual worlds and virtual response families work (backward-compatible)", {
  skip_if_not_installed("xmaxentrust")

  for (des in c("lkj_gaussian", "uniform", "grid", "spatial_field")) {
    ve <- xmaxent_virtual_env(n = 300L, k = 2L, design = des, nrows = 15L, ncols = 15L, seed = 11L)
    expect_s3_class(ve, "data.frame")
    expect_equal(ncol(ve), 2L)
    expect_false(is.null(attr(ve, "virtual_meta")))
  }

  env <- xmaxent_virtual_env(n = 600L, k = 2L, lkj_eta = 1.0, seed = 21L)
  R_rot <- matrix(c(1, 0.6, 0.6, 1), 2, 2)
  for (fam in c("ellipsoid", "skewed", "bimodal", "trapezoid")) {
    v <- xmaxent_vsp(
      env, optimum = c(env1 = 0.2, env2 = -0.3),
      breadth = c(env1 = 1.0, env2 = 1.3),
      cor = if (fam == "ellipsoid") R_rot else NULL,
      family = fam, n = 80L
    )
    expect_equal(length(v$sample_indices), 80L)
    expect_equal(sum(v$truth), 1.0, tolerance = 1e-12)
    expect_equal(v$family, fam)
  }

  vc <- xmaxent_vsp(
    env, n = 40L, family = "custom",
    fun = function(X) -0.5 * (X[, 1]^2 + 0.5 * X[, 2]^2)
  )
  expect_equal(length(vc$sample_indices), 40L)

  # Backward compatibility of classic xmaxent_vsp(env, optimum, breadth, n)
  v_old <- xmaxent_vsp(list(temp = seq(10, 26, length.out = 50)),
                       optimum = c(temp = 18), breadth = c(temp = 2.5), n = 25L)
  expect_equal(length(v_old$sample_indices), 25L)
  expect_equal(sum(v_old$truth), 1.0, tolerance = 1e-12)
})

test_that("Exact algebraic bijection between ellipsoids and MaxEnt across all 4 scale_env modes", {
  skip_if_not_installed("xmaxentrust")

  set.seed(101)
  env <- xmaxent_virtual_env(
    n = 800L, k = 3L, means = c(15, 1200, 0.5), sds = c(4, 300, 0.2),
    lkj_eta = 1.2, seed = 101L
  )
  mu_true <- c(env1 = 16.2, env2 = 1150.0, env3 = 0.45)
  R_true <- matrix(c(1, 0.5, -0.3, 0.5, 1, 0.2, -0.3, 0.2, 1), 3, 3)
  sd_true <- c(env1 = 3.2, env2 = 240.0, env3 = 0.18)
  cov_true <- diag(sd_true) %*% R_true %*% diag(sd_true)

  for (sm in c("zscore", "maxent", "center", "robust")) {
    sp <- xmaxent_space(
      env, 0:49, types = c("linear", "quadratic", "product"), scale_env = sm
    )
    m <- xmaxent_ellipsoid_to_maxent(sp, mu = mu_true, cov = cov_true)
    inv <- xmaxent_maxent_to_ellipsoid(sp, fit = m$lambdas)
    expect_true(inv$is_spd)
    expect_equal(inv$status, "ellipsoid")
    expect_lt(max(abs(inv$mu - mu_true)), 1e-10)
    expect_lt(max(abs(inv$cov - cov_true)) / max(abs(cov_true)), 1e-10)
    expect_lt(max(abs(inv$cor - R_true)), 1e-10)

    eq <- xmaxent_ellipsoid_equiv(sp, m$lambdas, mu = mu_true, cov = cov_true)
    expect_lt(eq$kl_true_to_fit, 1e-13)
    expect_gt(eq$schoener_d, 1 - 1e-12)
  }

  # Indefinite / saddle precision matrix detection & SPD projection
  sp_indef <- xmaxent_space(env, 0:49, types = c("linear", "quadratic", "product"))
  lam_saddle <- numeric(xmaxent_space_info(sp_indef)$num_features)
  lam_saddle[2] <- 0.5 # positive quadratic -> non-concave
  el_sad <- xmaxent_maxent_to_ellipsoid(sp_indef, fit = lam_saddle, project_spd = FALSE)
  expect_false(el_sad$is_spd)
  expect_equal(el_sad$status, "indefinite_or_boundary")
  el_proj <- xmaxent_maxent_to_ellipsoid(sp_indef, fit = lam_saddle, project_spd = TRUE)
  expect_equal(el_proj$status, "projected_spd")
  expect_true(all(is.finite(el_proj$cov)))
})

test_that("Virtual rotated ellipsoid recovery and non-ellipsoidal superiority of smooth_hinge", {
  skip_if_not_installed("xmaxentrust")

  set.seed(2026)
  env <- xmaxent_virtual_env(n = 1500L, k = 2L, means = c(10, 500), sds = c(3, 120),
                             lkj_eta = 1.5, seed = 2026L)
  mu_t <- c(env1 = 10.5, env2 = 480)
  cor_t <- matrix(c(1, 0.55, 0.55, 1), 2, 2)
  v_ell <- xmaxent_vsp(
    env, optimum = mu_t, breadth = c(env1 = 2.2, env2 = 90), cor = cor_t, n = 1000L
  )
  sp_lqp <- xmaxent_space(v_ell$env_vals, v_ell$sample_indices,
                          types = c("linear", "quadratic", "product"))
  fit_lqp <- xmaxent_fit(sp_lqp, optimizer = "newton", beta_multiplier = 0.02)
  mle_lqp <- xmaxent_refit(sp_lqp, fit_lqp)
  eq_lqp <- xmaxent_ellipsoid_equiv(
    sp_lqp, mle_lqp, mu = mu_t, breadth = c(env1 = 2.2, env2 = 90), cor = cor_t
  )
  expect_gt(eq_lqp$schoener_d, 0.96)
  expect_lt(eq_lqp$kl_true_to_fit, 0.02)

  # Bimodal niche: smooth_hinge beats LQP ellipsoid
  v_bi <- xmaxent_vsp(
    env, family = "bimodal", optimum = c(env1 = 7.5, env2 = 420),
    optimum2 = c(env1 = 13.5, env2 = 580), breadth = c(env1 = 1.2, env2 = 55), n = 350L
  )
  sp_bi_lqp <- xmaxent_space(v_bi$env_vals, v_bi$sample_indices,
                             types = c("linear", "quadratic", "product"))
  fit_bi_lqp <- xmaxent_fit(sp_bi_lqp, optimizer = "newton", beta_multiplier = 0.02)
  q_lqp <- sp_bi_lqp$weights()

  sp_bi_sh <- xmaxent_space(v_bi$env_vals, v_bi$sample_indices,
                            types = c("linear", "product", "smooth_hinge"), n_hinges = 8L)
  fit_bi_sh <- xmaxent_fit(sp_bi_sh, optimizer = "lkj_vine", beta_multiplier = 0.02)
  q_sh <- sp_bi_sh$weights()

  d_lqp <- 1 - 0.5 * sum(abs(v_bi$truth - q_lqp))
  d_sh <- 1 - 0.5 * sum(abs(v_bi$truth - q_sh))
  expect_gt(d_sh, d_lqp)
})
