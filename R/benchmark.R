#' Benchmark All Gradient Optimization Routes on an `XMaxentSpace`
#'
#' Evaluates each solver from zero lambdas and compares wall-clock time,
#' primal gap, KKT sup-norm residual, moment residual, density KL divergence
#' against a tight `newton` (`1e-11` KKT) oracle, support size (`df`), and
#' support Jaccard similarity.
#'
#' @param space An `XMaxentSpace` object.
#' @param optimizers Character vector of optimizers to benchmark.
#' @param penalty Penalty family: `"lasso"` (default), `"group"`, `"mcp"`,
#'   `"scad"`, `"group_mcp"`, or `"group_scad"`.
#' @param groups Optional integer vector of group IDs.
#' @param max_iter Maximum iterations per solver (default `500L`).
#' @param convergence Objective tolerance (default `1e-5`).
#' @param beta_multiplier Regularization multiplier (default `1.0`).
#' @param min_deviation Minimum sample deviation floor (default `0.001`).
#' @param gradient_tolerance KKT residual tolerance (default `1e-6`).
#' @param smoothing_eps Smoothing epsilon for `pseudo_huber` (default `1e-4`).
#' @param homotopy Use `eps -> 0` continuation in `pseudo_huber` (default `TRUE`).
#' @param polish_cd Apply CD polish in `pseudo_huber` (default `TRUE`).
#' @param precondition Equilibrate feature variance scales internally (default `TRUE`).
#' @param vine_rank Maximum pivoted C-vine rank for `lkj_vine` (default `32L`).
#' @param lkj_eta LKJ partial-correlation shrinkage parameter (default `1.05`).
#' @param alpha Elastic-Net mixing parameter in `[0, 1]` (default `1.0`).
#' @param gamma Concavity parameter for MCP/SCAD (`NULL` uses default).
#' @param lla_steps Number of LLA stages for MCP/SCAD (default `12L`).
#' @param nonconvex_tau Tail penalty floor for MCP/SCAD (default `0.02`).
#' @param anderson_memory Anderson acceleration history for `fista_bb` (default `5L`).
#' @param reg_schedule Regularization schedule: `"uniform"` (default) or `"java"`.
#' @return A `data.frame` with one row per optimizer.
#' @export
#' @examples
#' env <- list(x = seq(0, 1, length.out = 40), z = cos(seq(0, 3, length.out = 40)))
#' sp <- xmaxent_space(env, 28:37, types = c("linear", "quadratic"))
#' tab <- xmaxent_benchmark_solvers(sp, optimizers = c("newton", "owlqn", "tmpn_orthant"))
#' tab[, c("optimizer", "primal_gap", "kl_to_ref")]
xmaxent_benchmark_solvers <- function(
    space,
    optimizers = xmaxent_available_optimizers(),
    penalty = c("lasso", "group", "mcp", "scad", "group_mcp", "group_scad"),
    groups = NULL,
    max_iter = 500L,
    convergence = 1e-5,
    beta_multiplier = 1.0,
    min_deviation = 0.001,
    gradient_tolerance = 1e-6,
    smoothing_eps = 1e-4,
    homotopy = TRUE,
    polish_cd = TRUE,
    precondition = TRUE,
    vine_rank = 32L,
    lkj_eta = 1.05,
    alpha = 1.0,
    gamma = NULL,
    lla_steps = 12L,
    nonconvex_tau = 0.02,
    anderson_memory = 5L,
    reg_schedule = c("uniform", "java")) {
  penalty <- match.arg(penalty)
  reg_schedule <- match.arg(reg_schedule)
  alp <- .scalar_double(alpha, "alpha")
  inf <- space$info()
  if (missing(optimizers) && (
    !identical(inf$scale_env, "maxent") ||
      penalty != "lasso" ||
      alp < 1.0 ||
      any(inf$sign_constraints != 0L) ||
      any(inf$requires_group)
  )) {
    optimizers <- setdiff(xmaxent_available_optimizers(), "sequential")
  }
  if (missing(optimizers) && (penalty %in% c("group", "group_mcp", "group_scad") || any(inf$requires_group))) {
    optimizers <- setdiff(optimizers, c("owlqn", "tmpn_orthant", "pseudo_huber", "irls_ridge", "hadamard", "xsolver_newton_cg"))
  }
  grp_vec <- .resolve_groups(penalty, groups, inf)
  res <- space$benchmark_solvers(
    as.character(optimizers),
    as.character(penalty)[1L],
    grp_vec,
    .scalar_int(max_iter, "max_iter"),
    .scalar_double(convergence, "convergence"),
    .scalar_double(beta_multiplier, "beta_multiplier"),
    .scalar_double(min_deviation, "min_deviation"),
    .scalar_double(gradient_tolerance, "gradient_tolerance"),
    .scalar_double(smoothing_eps, "smoothing_eps"),
    .scalar_bool(homotopy, "homotopy"),
    .scalar_bool(polish_cd, "polish_cd"),
    .scalar_bool(precondition, "precondition"),
    .scalar_int(vine_rank, "vine_rank"),
    .scalar_double(lkj_eta, "lkj_eta"),
    alp,
    .resolve_nonconvex_gamma(gamma),
    .scalar_int(lla_steps, "lla_steps"),
    .scalar_double(nonconvex_tau, "nonconvex_tau"),
    .scalar_int(anderson_memory, "anderson_memory"),
    identical(reg_schedule, "java")
  )
  as.data.frame(res, stringsAsFactors = FALSE)
}
