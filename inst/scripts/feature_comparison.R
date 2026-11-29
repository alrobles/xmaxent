#!/usr/bin/env Rscript
#
# feature_comparison.R -- honest, reproducible comparison of xmaxent feature
# classes (and of the two penalties) on (A) the Abeillia abeillei example
# data and (B) a simulation with a known truth.
#
# Usage (from the package root):
#
#     Rscript inst/scripts/feature_comparison.R [sim|real|all]
#
# Writes inst/extdata/feature_comparison.rds (a tidy data.frame) and prints
# the summary tables.  This is a plain script, not a test or a vignette, so
# R CMD check never runs it.
#
# Reference run (16-core/22-thread laptop, 11 workers): 113 s wall, 437 s
# CPU for all 36 tasks (6 feature sets x 5 seeds + 6 real-data fits).  The
# script sets OMP_NUM_THREADS=1 (re-exec once) and forces every loaded
# namespace before forking -- see the comments at those two points; without
# both, workers either oversubscribe the machine or die with "lazy-load
# database ... is corrupt".
#
# ---------------------------------------------------------------------------
# Protocol
#
# Every model is fitted with
#     maxent_path(fs, type = "relaxed", criterion = "AICc",
#                 optimizer = "newton", betas = 2^seq(3, -3, by = -0.5),
#                 penalty = "lasso" | "group")
# on the same background points and the same presences, so the multinomial
# log-likelihood (and therefore AICc) is comparable across models.
#
# If no path row is eligible (converged, no separation, finite criterion) --
# the relaxed MLE often does not exist with flexible bases -- the penalized
# fit at the smallest beta that converged is reported instead and
# selection = "fallback".  If nothing converged at all, selection = "none".
#
# Predictive performance uses the selected model's own lambdas (no extra
# refit): feature values are evaluated for the test points and
# maxent_predict() returns exp(lp - lp_normalizer); renormalising those
# scores over the test set gives p_model, a density on the test set.
#
# ---------------------------------------------------------------------------
# Simulation (the only way to score against the truth)
#
#   4 standardised variables, cor(bio1, bio2) = 0.4, others independent;
#   N_bg = 20000 background draws, 5000 fresh test draws from the same
#   distribution;
#   truth: eta = 2.0 * g(bio1) + 1.2 * h(bio2), g a smooth unimodal bump
#   exp(-((x - 0.5)/0.25)^2), h monotone increasing (x + 2)/4; bio3/bio4
#   have zero coefficients.
#   Presences: 300 draws obtained by rejection sampling *from the
#   background draws* (so presences are a subset of the background, as
#   Maxent requires), with acceptance probability w / max(w), w = exp(eta).
#   That samples the true density exactly.  The realised acceptance rate
#   ("prevalence") is ~0.10 for this truth; forcing it up to 0.3 would
#   require accepting the top ~7% of the landscape with probability 1,
#   which samples min(w, c) instead of w and would bias the presence
#   distribution away from the density used for scoring.  The realised
#   rate is recorded in the `prevalence` column instead.
#
#   Features are generated on the 20000 background rows only and the
#   FeaturedSpace support is exactly those rows; test rows never enter
#   training.  Test scores come from maxent_predict_env(), which evaluates
#   features at raw environmental values (Feature::eval_from_env), so
#   feature parameters (normalisation range, knot placement) are computed
#   on the background alone and the design is leakage-free.
#
# ---------------------------------------------------------------------------
# Metrics (simulation)
#
#   loglik_test : sum(log(p_model)) over N_OCC_TEST held-out occurrence
#                 events drawn from the true presence density on the test
#                 cells (a proper event likelihood: the uniform model
#                 scores n_occ * -log(N_TEST), better-calibrated models
#                 score higher)
#   kl_tm       : KL(true || model)  = sum p_true log(p_true / p_model)
#   kl_mt       : KL(model || true)  = sum p_model log(p_model / p_true)
#   auc         : held-out occurrence vs test-background discrimination
#                 (eval_auc); auc_oracle is the same AUC for the true
#                 density, i.e. the ceiling implied by the sampling design
#   df, nnz     : degrees of freedom of the selected row and its number of
#                 non-zero penalised lambdas
#   noise_selected : TRUE when any bio3/bio4 coefficient is non-zero in the
#                 selected model
#   sep_rows / sep_types : how many path rows were dropped for suspected
#                 separation of the relaxed MLE, and of which type
#   n_eligible  : path rows eligible for AICc selection (of length(BETAS))
#   path_monotone : TRUE when the penalized log-likelihood is
#                 non-decreasing as beta decreases, i.e. the path objective
#                 behaves as it should (FALSE would be a bug indicator)
#   time_s      : wall time of the whole maxent_path() call
#
# Real data: no truth, so only the in-sample metrics (loglik_train, AICc,
# df, nnz, selection) and the timing are meaningful; the test-set columns
# are NA.
# ---------------------------------------------------------------------------

# The package is compiled with OpenMP (-fopenmp), so Eigen starts one thread
# per core inside every fit.  With several tasks running in parallel that
# oversubscribes the machine badly (20 concurrent tasks were ~20x slower each
# than the same task run alone, i.e. slower in aggregate than a serial loop),
# so re-exec once with one thread per process unless the caller set it.
if (!nzchar(Sys.getenv("OMP_NUM_THREADS"))) {
    argv <- commandArgs(trailingOnly = FALSE)
    script <- sub("^--file=", "", argv[grep("^--file=", argv)])
    if (length(script) == 1L && basename(script) ==
        "feature_comparison.R") {
        status <- system2(file.path(R.home("bin"), "Rscript"),
                          c(shQuote(script), commandArgs(TRUE)),
                          env = c("OMP_NUM_THREADS=1",
                                  "OPENBLAS_NUM_THREADS=1"))
        quit(save = "no", status = status)
    }
}

suppressPackageStartupMessages(library(xmaxent))

N_BG   <- 20000L
N_TEST <- 5000L
N_OCC  <- 300L
N_OCC_TEST <- 500L
SEEDS  <- 1:5
BETAS  <- 2^seq(3, -3, by = -0.5)
RDS    <- file.path("inst", "extdata", "feature_comparison.rds")

# Feature sets.  `monotone_var` marks the model that constrains the second
# variable (bio2 in the simulation, bio12WH on the real data) to be
# increasing, matching h() in the simulation truth.
MODELS <- list(
    linear = list(types = "linear", penalty = "lasso"),
    lqh = list(types = c("linear", "quadratic", "hinge"),
               n_hinges = 8L, penalty = "lasso"),
    lqs = list(types = c("linear", "quadratic", "smooth_hinge"),
               n_hinges = 8L, penalty = "lasso"),
    lqi_mono = list(types = c("linear", "quadratic", "ispline"),
                    monotone_var = TRUE, penalty = "lasso"),
    bspline_grp = list(types = "bspline", n_spline_knots = 5L,
                       penalty = "group"),
    nspline_grp = list(types = "nspline", n_spline_knots = 5L,
                       penalty = "group")
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

g_bump <- function(x) exp(-((x - 0.5) / 0.25)^2)
h_mono <- function(x) (x + 2) / 4

# log intensity of the simulation truth, evaluated at the requested rows
sim_eta <- function(vars, rows) {
    2 * g_bump(vars[["bio1"]][rows]) + 1.2 * h_mono(vars[["bio2"]][rows])
}

# Draw the simulation environment, the presences and the test set for one
# seed.  Returns the pooled variable list (background rows first, then the
# test rows), the 1-based presence/test row indices and the true density on
# the test set.
sim_data <- function(seed) {
    set.seed(seed)
    sigma <- diag(4)
    sigma[1, 2] <- sigma[2, 1] <- 0.4
    z <- matrix(rnorm((N_BG + N_TEST) * 4), ncol = 4) %*% chol(sigma)
    colnames(z) <- paste0("bio", 1:4)
    bg <- z[seq_len(N_BG), , drop = FALSE]
    te <- z[N_BG + seq_len(N_TEST), , drop = FALSE]

    w_bg <- exp(sim_eta(list(bio1 = bg[, 1], bio2 = bg[, 2]),
                        seq_len(N_BG)))
    w_te <- exp(sim_eta(list(bio1 = te[, 1], bio2 = te[, 2]),
                        seq_len(N_TEST)))
    accept <- w_bg / max(w_bg)

    # rejection sampling from the background draws, unique cells only
    pres <- integer(0)
    n_draw <- 0L
    while (length(pres) < N_OCC) {
        cand <- sample.int(N_BG, size = 2000L, replace = TRUE)
        n_draw <- n_draw + length(cand)
        ok <- cand[runif(length(cand)) < accept[cand]]
        pres <- unique(c(pres, ok))
    }
    pres <- sort(pres[seq_len(N_OCC)])

    pooled <- rbind(bg, te)
    vars <- lapply(seq_len(ncol(pooled)), function(k) pooled[, k])
    names(vars) <- colnames(pooled)
    list(vars = vars,
         n_bg = N_BG,
         occ = pres,
         test = N_BG + seq_len(N_TEST),
         p_true = w_te / sum(w_te),
         prevalence = N_OCC / n_draw)
}

# Real data: background = non-NA raster cells, presences = the cells of the
# 73 Abeillia abeillei points (as in the maxent_path() example).
real_data <- function() {
    r <- terra::unwrap(readRDS(system.file(
        "extdata", "stack_1_12_crop.rds", package = "xmaxent")))
    env <- new.env(parent = emptyenv())
    utils::data("example_occ_df", package = "xmaxent", envir = env)
    occ_df <- env$example_occ_df
    vals <- terra::values(r)
    keep <- complete.cases(vals)
    v <- vals[keep, , drop = FALSE]
    cells <- terra::cellFromXY(r, cbind(occ_df$long, occ_df$lat))
    occ <- unique(na.omit(match(cells, which(keep))))
    list(vars = list(bio1WH = v[, 1], bio12WH = v[, 2]),
         n_bg = length(v[, 1]),
         occ = occ,
         test = integer(0),
         p_true = NULL,
         prevalence = NA_real_)
}

# Map each feature to its source variable via the longest "<var>_" prefix.
feature_variable <- function(feats, vars) {
    nms <- vapply(feats, function(f) maxent_feature_info(f)$name,
                  character(1))
    cand <- vars[order(nchar(vars), decreasing = TRUE)]
    vapply(nms, function(nm) {
        hit <- cand[startsWith(nm, paste0(cand, "_"))]
        if (length(hit)) hit[1] else NA_character_
    }, character(1), USE.NAMES = FALSE)
}

build_features <- function(vars, spec, mono_var) {
    args <- list(data = vars, types = spec$types)
    if (!is.null(spec$n_hinges)) args$n_hinges <- spec$n_hinges
    if (!is.null(spec$n_spline_knots))
        args$n_spline_knots <- spec$n_spline_knots
    if (!is.null(mono_var)) {
        args$monotone <- c(mono_var)
        names(args$monotone) <- mono_var
        args$monotone[] <- "increasing"
    }
    do.call(maxent_generate_features, args)
}

# Log-likelihood and both KL divergences of p_model against p_true.
density_metrics <- function(scores, p_true) {
    p_model <- scores / sum(scores)
    if (any(p_model <= 0)) {
        return(c(loglik_test = -Inf, kl_tm = Inf, kl_mt = Inf))
    }
    c(loglik_test = sum(log(p_model)),
      kl_tm = sum(p_true * log(p_true / p_model)),
      kl_mt = sum(p_model * log(p_model / p_true)))
}

empty_row <- function(dataset, seed, model, selection, notes = "") {
    data.frame(
        dataset = dataset, seed = seed, model = model,
        selection = selection, beta = NA_real_, df = NA_integer_,
        nnz = NA_integer_, AICc = NA_real_, loglik_train = NA_real_,
        loglik_test = NA_real_, kl_tm = NA_real_, kl_mt = NA_real_,
        auc = NA_real_, auc_oracle = NA_real_, noise_selected = NA,
        n_features = NA_integer_, n_eligible = NA_integer_,
        path_monotone = NA, sep_rows = NA_integer_,
        sep_types = "", prevalence = NA_real_, time_s = NA_real_,
        notes = notes, stringsAsFactors = FALSE)
}

# ---------------------------------------------------------------------------
# one (dataset, seed, model) task
# ---------------------------------------------------------------------------
run_task <- function(dataset, seed, model, dat) {
    spec <- MODELS[[model]]
    vars <- names(dat$vars)
    mono_var <- if (isTRUE(spec$monotone_var)) vars[2] else NULL
    # features and support use the background rows only; the test rows
    # never enter training (see protocol notes)
    vars_fit <- lapply(dat$vars, function(v) v[seq_len(dat$n_bg)])
    feats <- build_features(vars_fit, spec, mono_var)
    fs <- maxent_featured_space(dat$n_bg,
                               as.integer(dat$occ - 1L), feats)

    t0 <- proc.time()[["elapsed"]]
    path <- suppressWarnings(
        maxent_path(fs, type = "relaxed", criterion = "AICc",
                    optimizer = "newton", betas = BETAS,
                    penalty = spec$penalty))
    time_s <- proc.time()[["elapsed"]] - t0

    tab <- path$table
    res <- empty_row(dataset, seed, model, "AICc")
    res$time_s <- time_s
    res$n_features <- length(feats)
    res$prevalence <- dat$prevalence
    res$sep_rows <- sum(tab$separation_suspected)
    res$sep_types <- paste(
        unique(tab$separation_type[tab$separation_suspected]),
        collapse = ";")
    res$n_eligible <- sum(tab$converged & !tab$separation_suspected &
                          !is.na(tab$AICc))
    # the *penalized* objective must be non-decreasing as beta decreases
    # (betas are sorted descending); a violation is a bug indicator
    pen_loglik <- vapply(path$fits, function(f) f$loglik, numeric(1))
    res$path_monotone <- all(diff(pen_loglik) >= -1e-6)

    # selection: the AICc row, else the penalized fit at the smallest
    # converged beta (fallback), else nothing
    row <- path$selected
    if (is.na(row)) {
        conv <- which(tab$converged)
        if (!length(conv)) {
            res$selection <- "none"
            res$notes <- "no converged path row"
            return(res)
        }
        row <- conv[which.min(tab$beta[conv])]
        res$selection <- "fallback"
    }

    res$beta <- tab$beta[row]
    if (res$selection == "AICc") {
        fit <- maxent_path_select(path, fs)
        res$df <- tab$df[row]
        res$nnz <- tab$nnz[row]
        res$AICc <- tab$AICc[row]
        res$loglik_train <- tab$loglik[row]
    } else {
        # fallback: predictions come from the penalized fit, so the
        # reported metadata must be the penalized fit's own (the table
        # row describes the relaxed refit at that beta, not this model)
        fit <- path$fits[[row]]
        maxent_set_lambdas(fs, fit$lambdas)
        res$df <- fit$df
        res$nnz <- sum(fit$lambdas != 0)
        res$AICc <- NA_real_
        res$loglik_train <- fit$loglik
    }

    used <- feature_variable(feats, vars)
    noise <- setdiff(vars, vars[seq_len(2)])
    if (length(noise)) {
        res$noise_selected <- any(used %in% noise & fit$lambdas != 0)
    }

    if (!length(dat$test)) return(res)  # real data: in-sample only

    # held-out occurrence events drawn from the true presence density
    # on the test cells -- independent of the training presences, so the
    # event log-likelihood and the AUC below measure transfer, not fit
    set.seed(seed * 7919L)
    occ_te <- sample.int(length(dat$test), N_OCC_TEST, replace = TRUE,
                         prob = dat$p_true)
    env_te <- do.call(cbind, lapply(dat$vars,
                                    function(v) v[dat$test]))
    colnames(env_te) <- names(dat$vars)

    # predictive performance on the test set, from the fitted lambdas;
    # eval_from_env evaluates features at raw values (leakage-free)
    s_te <- maxent_predict_env(fs, env_te)
    dm <- density_metrics(s_te, dat$p_true)
    p_model <- s_te / sum(s_te)
    res$loglik_test <- sum(log(p_model[occ_te]))
    res$kl_tm <- dm[["kl_tm"]]
    res$kl_mt <- dm[["kl_mt"]]
    res$auc <- eval_auc(s_te[occ_te], s_te)$auc
    eta_te <- exp(sim_eta(dat$vars, dat$test))
    res$auc_oracle <- eval_auc(eta_te[occ_te], eta_te)$auc
    res
}

# Force every binding of every loaded namespace.  R's lazy-load databases
# are read through a file connection with seek(); a forked child inherits
# the file descriptor *and its shared offset*, so two workers that force an
# as-yet-unforced binding at the same time corrupt each other's reads and R
# reports "lazy-load database ... is corrupt".  Forcing everything here, in
# the parent, before any fork, removes the re-reads from the workers.
force_namespace <- function(pkg) {
    ns <- tryCatch(asNamespace(pkg), error = function(e) NULL)
    if (is.null(ns)) return(invisible(NULL))
    for (nm in ls(ns, all.names = TRUE)) {
        tryCatch(get(nm, envir = ns), error = function(e) NULL)
    }
    invisible(NULL)
}

# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
main <- function(mode = "all") {
    stopifnot(mode %in% c("sim", "real", "all"))
    t_start <- proc.time()[["elapsed"]]

    models <- names(MODELS)
    sel <- Sys.getenv("XMAXENT_FC_MODELS", "")
    if (nzchar(sel)) {
        models <- intersect(strsplit(sel, ",")[[1]], models)
        stopifnot(length(models) > 0)
    }

    tasks <- data.frame(dataset = character(0), seed = integer(0),
                        model = character(0), stringsAsFactors = FALSE)
    if (mode %in% c("sim", "all")) {
        tasks <- rbind(tasks, expand.grid(
            dataset = "sim", seed = SEEDS, model = models,
            stringsAsFactors = FALSE))
    }
    if (mode %in% c("real", "all")) {
        tasks <- rbind(tasks, data.frame(
            dataset = "real", seed = NA_integer_, model = models,
            stringsAsFactors = FALSE))
    }

    # XMAXENT_FC_RETRY=1 re-runs only the tasks whose stored row failed
    if (nzchar(Sys.getenv("XMAXENT_FC_RETRY")) && file.exists(RDS)) {
        old <- readRDS(RDS)
        bad <- old$selection %in% "error" | is.na(old$selection)
        key <- paste(tasks$dataset, tasks$seed, tasks$model)
        good <- paste(old$dataset[!bad], old$seed[!bad], old$model[!bad])
        tasks <- tasks[!key %in% good, , drop = FALSE]
        rownames(tasks) <- NULL
        if (!nrow(tasks)) {
            cat("nothing to retry\n")
            return(invisible(readRDS(RDS)))
        }
    }

    # the data are rebuilt inside each task (cheap) so that tasks are
    # independent and the run is reproducible under any scheduling
    one <- function(k) {
        d <- tasks[k, ]
        dat <- if (d$dataset == "sim") sim_data(d$seed) else real_data()
        out <- tryCatch(
            run_task(d$dataset, d$seed, d$model, dat),
            error = function(e) {
                cat(sprintf("  FAILED %-4s seed %-2s %-12s: %s\n",
                            d$dataset, d$seed, d$model,
                            conditionMessage(e)))
                empty_row(d$dataset, d$seed, d$model, "error",
                          notes = conditionMessage(e))
            })
        cat(sprintf("  done %-4s seed %-2s %-12s %-8s %6.1fs\n",
                    out$dataset, out$seed, out$model, out$selection,
                    out$time_s))
        out
    }

    # The fits are memory-bandwidth bound and this laptop is power limited:
    # on the 16-core/22-thread box used for the reference run, 8 concurrent
    # tasks cost ~1.5x each (5.3x aggregate) while 20 concurrent tasks were
    # ~20x slower each, i.e. slower in aggregate than a serial loop.  So the
    # default is half the logical cores, and the work is batched per feature
    # set (<= 6 concurrent tasks) with a checkpoint after each batch.
    cores <- suppressWarnings(as.integer(Sys.getenv("XMAXENT_FC_CORES", "")))
    if (is.na(cores)) {
        cores <- if (.Platform$OS.type == "windows") 1L
                 else max(1L, parallel::detectCores() %/% 2L)
    }
    cat(sprintf("feature_comparison: mode=%s tasks=%d models=%s cores=%d\n",
                mode, nrow(tasks), paste(models, collapse = ","), cores))

    if (cores > 1L) {
        invisible(lapply(loadedNamespaces(), force_namespace))
    }

    res <- NULL
    for (m in models) {
        idx <- which(tasks$model == m)
        if (!length(idx)) next
        run_batch <- function(which_rows) {
            if (cores > 1L && length(which_rows) > 1L) {
                parallel::mclapply(which_rows, one,
                                   mc.cores = min(cores, length(which_rows)),
                                   mc.preschedule = FALSE)
            } else {
                lapply(which_rows, one)
            }
        }
        out <- do.call(rbind, run_batch(idx))
        # one retry of failed tasks in a fresh set of forks
        if (any(out$selection == "error")) {
            cat(sprintf("[%s] retrying %d failed task(s)\n", m,
                        sum(out$selection == "error")))
            out[out$selection == "error", ] <- do.call(
                rbind, run_batch(idx[out$selection == "error"]))
        }
        # checkpoint after every feature set so a crash keeps the rest
        res <- merge_artifact(out)
        cat(sprintf("[%s] checkpoint written: %d rows so far\n",
                    m, nrow(res)))
    }

    print_summaries(res)
    cat(sprintf("\nwrote %s (%d rows)\ntotal wall time: %.1f s\n",
                RDS, nrow(res), proc.time()[["elapsed"]] - t_start))
    invisible(res)
}

# Replace the rows of the datasets present in `new` and write the artifact.
merge_artifact <- function(new) {
    if (file.exists(RDS)) {
        old <- readRDS(RDS)
        keep <- !(old$dataset %in% unique(new$dataset) &
                  old$model %in% unique(new$model) &
                  paste(old$dataset, old$seed, old$model) %in%
                      paste(new$dataset, new$seed, new$model))
        old <- old[keep, , drop = FALSE]
        new <- rbind(old, new)
    }
    new <- new[order(new$dataset, new$seed, new$model), , drop = FALSE]
    rownames(new) <- NULL
    dir.create(dirname(RDS), showWarnings = FALSE, recursive = TRUE)
    saveRDS(new, RDS)
    new
}

# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
fmt_ms <- function(x) {
    if (all(is.na(x))) return("NA")
    sprintf("%.3f +- %.3f", mean(x, na.rm = TRUE), stats::sd(x, na.rm = TRUE))
}

print_summaries <- function(res) {
    sim <- res[res$dataset == "sim", , drop = FALSE]
    if (nrow(sim)) {
        cat("\n=== simulation: mean +- sd across seeds ===\n")
        out <- do.call(rbind, lapply(names(MODELS), function(m) {
            d <- sim[sim$model == m, , drop = FALSE]
            data.frame(
                model = m,
                df = fmt_ms(d$df),
                nnz = fmt_ms(d$nnz),
                loglik_test = fmt_ms(d$loglik_test),
                kl_tm = fmt_ms(d$kl_tm),
                kl_mt = fmt_ms(d$kl_mt),
                auc = fmt_ms(d$auc),
                time_s = fmt_ms(d$time_s),
                stringsAsFactors = FALSE)
        }))
        print(out, row.names = FALSE)
        cat(sprintf("oracle AUC of the true density: %s\n",
                    fmt_ms(sim$auc_oracle)))

        cat("\n=== simulation: selection / separation / noise ===\n")
        out <- do.call(rbind, lapply(names(MODELS), function(m) {
            d <- sim[sim$model == m, , drop = FALSE]
            data.frame(
                model = m,
                AICc = sum(d$selection == "AICc"),
                fallback = sum(d$selection == "fallback"),
                none = sum(d$selection == "none"),
                sep_rows = sum(d$sep_rows, na.rm = TRUE),
                sep_types = paste(unique(d$sep_types[nzchar(d$sep_types)]),
                                  collapse = ";"),
                eligible = sprintf("%.1f/%d", mean(d$n_eligible, na.rm = TRUE),
                                   length(BETAS)),
                monotone = sprintf("%d/%d", sum(d$path_monotone, na.rm = TRUE),
                                   sum(!is.na(d$path_monotone))),
                noise_kept = sprintf("%d/%d",
                                     sum(d$noise_selected, na.rm = TRUE),
                                     sum(!is.na(d$noise_selected))),
                stringsAsFactors = FALSE)
        }))
        print(out, row.names = FALSE)
    }

    real <- res[res$dataset == "real", , drop = FALSE]
    if (nrow(real)) {
        cat("\n=== real data (Abeillia abeillei): in-sample ===\n")
        out <- real[, c("model", "selection", "beta", "df", "nnz", "AICc",
                        "loglik_train", "n_features", "sep_rows",
                        "sep_types", "time_s")]
        out$beta <- round(out$beta, 4)
        out$AICc <- round(out$AICc, 2)
        out$loglik_train <- round(out$loglik_train, 3)
        out$time_s <- round(out$time_s, 2)
        print(out, row.names = FALSE)
    }

    cat("\n=== head of the tidy data frame ===\n")
    print(utils::head(res, 5))
    invisible(res)
}

if (sys.nframe() == 0L) {
    args <- commandArgs(trailingOnly = TRUE)
    mode <- if (length(args)) args[1] else "all"
    main(mode)
}
