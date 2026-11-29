#!/usr/bin/env Rscript
# Benchmark: sequential / owlqn / newton at package defaults.
# Usage:  Rscript benchmarks/run_benchmarks.R small
#         Rscript benchmarks/run_benchmarks.R all
# Requires the package to be installed (run after `R CMD INSTALL .`).
# Writes benchmarks/results.md; exits non-zero if any threshold fails.

suppressMessages(library(xmaxent))

args    <- commandArgs(trailingOnly = TRUE)
mode    <- if (length(args)) args[[1]] else "small"
datasets <- switch(mode,
                   small = c("small"),
                   all   = c("small", "medium"),
                   stop("usage: run_benchmarks.R small|all"))

# ---- synthetic data generator (fixed seeds; same design as diagnostics) ----
mk_data <- function(n_bg, n_occ, n_vars, seed) {
    set.seed(seed)
    env <- lapply(seq_len(n_vars), function(i) rnorm(n_bg + n_occ))
    names(env) <- paste0("bio", seq_len(n_vars))
    # bias presences so lambdas are non-trivial
    env$bio1[(n_bg + 1):(n_bg + n_occ)] <-
        env$bio1[(n_bg + 1):(n_bg + n_occ)] + 1.5
    env$bio2[(n_bg + 1):(n_bg + n_occ)] <-
        env$bio2[(n_bg + 1):(n_bg + n_occ)] - 1.0
    list(env = env, idx = as.integer(n_bg + seq_len(n_occ) - 1L))
}

# Fresh feature objects per run — Feature objects are mutated by training
# (lambdas), so they must be rebuilt for every timed/fit call.
fresh_fs <- function(env, idx) {
    feats <- maxent_generate_features(
        env, types = c("linear", "quadratic", "product", "hinge"),
        n_hinges = 5L)
    maxent_featured_space(as.integer(length(env[[1]])), idx, feats)
}

timed_fit <- function(env, idx, optimizer, ...) {
    fs <- fresh_fs(env, idx)
    t0 <- proc.time()[["elapsed"]]
    r  <- maxent_fit(fs, optimizer = optimizer, ...)
    list(r = r, wall = proc.time()[["elapsed"]] - t0)
}

# ---- dataset specs and thresholds ---------------------------------------
specc <- list(
    small  = list(n_bg = 10000L,  n_occ = 100L, n_vars = 8L,  seed = 42L,
                  time = c(sequential = 2.0, owlqn = 2.0, newton = 2.0)),
    medium = list(n_bg = 100000L, n_occ = 500L, n_vars = 15L, seed = 7L,
                  time = c(sequential = 20.0, owlqn = 30.0, newton = 20.0)))
gap_tol <- c(sequential = 1e-3, owlqn = 1e-3, newton = 1e-6)
optimizers <- c("sequential", "owlqn", "newton")

lines <- c(sprintf("# Benchmark results — %s (%s)",
                   R.version.string, R.version$platform), "")
failures <- 0L

for (ds_name in datasets) {
    spec <- specc[[ds_name]]
    dat  <- mk_data(spec$n_bg, spec$n_occ, spec$n_vars, spec$seed)

    # Reference optimum f* via tight newton on fresh features
    fref <- maxent_fit(fresh_fs(dat$env, dat$idx), optimizer = "newton",
                       gradient_tolerance = 1e-10, max_iter = 200L)
    fstar <- fref$loss
    if (!isTRUE(fref$converged)) {
        failures <- failures + 1L
        cat(sprintf("FAIL: f* run on %s did not converge\n", ds_name))
    }

    hdr <- sprintf("## %s (bg=%d, occ=%d, vars=%d, J=%d, f*=%.10f%s)",
                   ds_name, spec$n_bg, spec$n_occ, spec$n_vars,
                   length(fref$lambdas), fstar,
                   ifelse(fref$converged, "", ", NOT CONVERGED"))
    lines <- c(lines, hdr, "",
        "| optimizer | median time (s) | time tol | iters | objective | gap | gap tol | status |",
        "|-----------|-----------------|----------|-------|-----------|-----|---------|--------|")
    cat(hdr, "\n", sep = "")

    for (opt in optimizers) {
        walls <- sapply(1:3, function(i)
            timed_fit(dat$env, dat$idx, opt)$wall)
        res <- timed_fit(dat$env, dat$idx, opt)
        med <- stats::median(walls)
        gap <- res$r$loss - fstar
        ok  <- med < spec$time[[opt]] && gap < gap_tol[[opt]]
        if (!ok) failures <- failures + 1L
        row <- sprintf("| %s | %.3f | %.1f | %d | %.10f | %.2e | %.0e | %s |",
                       opt, med, spec$time[[opt]], res$r$iterations,
                       res$r$loss, gap, gap_tol[[opt]],
                       if (ok) "PASS" else "FAIL")
        lines <- c(lines, row)
        cat(row, "\n", sep = "")
    }
    lines <- c(lines, "")
}

writeLines(lines, file.path("benchmarks", "results.md"))
cat("\nwrote benchmarks/results.md; failures =", failures, "\n")
quit(status = if (failures) 1L else 0L)
