#' @importFrom methods slotNames slot
NULL

# Internal helper: plan row-wise blocks for streaming a SpatRaster.
#
# Returns a list with elements:
#   $n      integer, number of blocks
#   $row    integer vector of 1-based starting rows per block
#   $nrows  integer vector of row counts per block
#
# Tries `terra::blocks()` first (terra >= 1.6), falls back to
# `terra::blockSize()` (terra 1.5), and finally to a single-block plan
# that reads the entire raster in one shot.
.maxent_plan_blocks <- function(rast) {
    nr <- terra::nrow(rast)
    if (exists("blocks", where = asNamespace("terra"), inherits = FALSE)) {
        blocks_fn <- get("blocks", envir = asNamespace("terra"),
                         inherits = FALSE)
        bk <- tryCatch(blocks_fn(rast), error = function(e) NULL)
        if (!is.null(bk) && !is.null(bk$n) && bk$n > 0L) {
            return(list(n     = as.integer(bk$n),
                        row   = as.integer(bk$row),
                        nrows = as.integer(bk$nrows)))
        }
    }
    if (exists("blockSize", where = asNamespace("terra"), inherits = FALSE)) {
        block_size_fn <- get("blockSize", envir = asNamespace("terra"),
                             inherits = FALSE)
        bk <- tryCatch(block_size_fn(rast), error = function(e) NULL)
        if (!is.null(bk) && !is.null(bk$n) && bk$n > 0L) {
            return(list(n     = as.integer(bk$n),
                        row   = as.integer(bk$row),
                        nrows = as.integer(bk$nrows)))
        }
    }
    list(n = 1L, row = 1L, nrows = as.integer(nr))
}

.maxent_get_spatraster_xptr <- function(rast) {
    slots <- methods::slotNames(rast)
    for (nm in c("ptr", "pntr", "pnt", "cpp")) {
        if (nm %in% slots) {
            xp <- methods::slot(rast, nm)
            if (typeof(xp) == "externalptr") return(xp)
            # The slot can hold an Rcpp module object (S4) whose
            # .xData environment contains the real external pointer as
            # ".pointer".
            if (isS4(xp)) {
                env <- tryCatch(methods::slot(xp, ".xData"), error = function(e) NULL)
                if (is.environment(env) && exists(".pointer", envir = env, inherits = FALSE)) {
                    inner <- get(".pointer", envir = env, inherits = FALSE)
                    if (typeof(inner) == "externalptr") return(inner)
                }
            }
        }
    }
    stop("Could not locate SpatRaster external pointer slot ('ptr'/'pntr'/'pnt'/'cpp').")
}

.maxent_make_spatraster_stream <- function(rast) {
    blocks <- .maxent_plan_blocks(rast)
    n_layers <- terra::nlyr(rast)

    terra::readStart(rast)
    on.exit(try(terra::readStop(rast), silent = TRUE), add = TRUE)
    num_points <- 0L
    for (i in seq_len(blocks$n)) {
        m <- terra::readValues(rast,
                               row   = blocks$row[i],
                               nrows = blocks$nrows[i],
                               mat   = TRUE)
        num_points <- num_points + sum(stats::complete.cases(m))
    }
    terra::readStop(rast)

    state <- new.env(parent = emptyenv())
    state$block_idx <- 0L
    state$open      <- FALSE
    state$blocks    <- blocks

    open_stream <- function() {
        if (!state$open) {
            terra::readStart(rast)
            state$open <- TRUE
        }
    }
    close_stream <- function() {
        if (state$open) {
            try(terra::readStop(rast), silent = TRUE)
            state$open <- FALSE
        }
    }
    reset_fn <- function() {
        close_stream()
        state$block_idx <- 0L
        open_stream()
        invisible(NULL)
    }
    next_tile_fn <- function() {
        while (state$open && state$block_idx < state$blocks$n) {
            state$block_idx <- state$block_idx + 1L
            i <- state$block_idx
            m <- terra::readValues(rast,
                                   row   = state$blocks$row[i],
                                   nrows = state$blocks$nrows[i],
                                   mat   = TRUE)
            keep <- stats::complete.cases(m)
            if (any(keep)) return(m[keep, , drop = FALSE])
        }
        close_stream()
        matrix(numeric(0), nrow = 0L, ncol = n_layers)
    }

    list(
        num_points = as.integer(num_points),
        num_layers = as.integer(n_layers),
        layer_names = names(rast),
        next_tile_fn = next_tile_fn,
        reset_fn = reset_fn,
        close_stream = close_stream
    )
}

#' Create a FeaturedSpace directly from a terra SpatRaster
#'
#' Streams a \code{terra::SpatRaster} block-by-block into the C++
#' \code{FeaturedSpace} streaming constructor, filtering NA cells on the fly
#' and handing the concatenated (\code{num_points} x \code{nlyr(rast)})
#' matrix to \code{\link{maxent_generate_features}} so feature objects are
#' built inside C++ without the R caller having to materialise the full
#' raster stack first.
#'
#' This is the Phase E.2 entry point described in
#' \code{docs/ARCHITECTURE_terra_raster.md} (sections 3.1 and 3.2). The
#' result is bit-for-bit identical to the dense path
#' (\code{\link{maxent_generate_features}} -> \code{\link{maxent_featured_space}})
#' when the same data, sample indices, and feature configuration are used.
#'
#' @details
#' All \emph{continuous} feature types are supported: \code{"linear"},
#' \code{"quadratic"}, \code{"product"}, \code{"threshold"}, \code{"hinge"},
#' \code{"smooth_hinge"}, \code{"ispline"}, \code{"bspline"} and
#' \code{"nspline"}, together with the knot options (\code{n_thresholds},
#' \code{n_hinges}, \code{n_isplines}, \code{n_spline_knots},
#' \code{smooth_width}) and per-layer \code{monotone} sign constraints.
#' Feature type strings and knot options are parsed by the same C++ helper as
#' \code{\link{maxent_generate_features}}, so the streaming and dense paths
#' cannot disagree; an unknown type string raises an error listing the valid
#' types.
#'
#' \strong{Categorical layers are rejected by default.}
#' Factor-flagged layers (see \code{terra::is.factor}) raise an error:
#' they carry level codes, not continuous values, and the streaming path
#' would otherwise silently build continuous features on those codes.
#' Fit such models on an extracted \code{data.frame} with
#' \code{\link{maxent_generate_features}(categorical = ...)} and
#' \code{\link{maxent_featured_space}} instead, or pass
#' \code{allow_categorical = TRUE} to force continuous treatment (with a
#' warning).  Integer-coded layers without a factor flag cannot be
#' detected and still pass through as continuous.
#'
#' @param rast A \code{terra::SpatRaster} with one layer per environmental
#'   variable. Layers must be named; names are passed through to
#'   \code{\link{maxent_generate_features}} so generated features carry the
#'   same identifiers as the layer names (e.g. \code{bio1^2}, \code{bio1*bio2}).
#' @param sample_indices Integer vector: 0-based indices of occurrence
#'   samples in the concatenated stream of finite background cells. See
#'   \code{\link{maxent_raster_sample_indices}} for a helper that converts
#'   occurrence \code{data.frame}s into these indices.
#' @param feature_types Character vector of feature types to generate.
#'   Any subset of \code{c("linear", "quadratic", "product", "threshold",
#'   "hinge", "smooth_hinge", "ispline", "bspline", "nspline")}. Defaults to
#'   the five original types.
#' @param n_thresholds Integer; number of threshold knots per variable.
#' @param n_hinges Integer; number of hinge knots per variable.
#' @param n_isplines Integer; number of interior I-spline knots per variable
#'   (default 5, giving \code{n_isplines + 4} monotone bases per layer).
#' @param n_spline_knots Integer; number of interior knots per variable for
#'   \code{"bspline"} / \code{"nspline"} features (default 5).
#' @param smooth_width Numeric; half-width of the \code{"smooth_hinge"}
#'   smoothing window in units of half the knot spacing (default 1).
#' @param monotone Optional named character vector, e.g.
#'   \code{c(bio1 = "increasing")}.  Names must be layer names of
#'   \code{rast}; values are \code{"increasing"} or \code{"decreasing"}.  A
#'   listed layer gets only sign-constrained I-spline features (its fitted
#'   response is then monotone) and is dropped from product features.  The
#'   resulting model must be fitted with \code{optimizer = "newton"} or
#'   \code{"owlqn"}; \code{"sequential"} refuses sign constraints.
#' @param allow_categorical Logical; when \code{TRUE}, factor-flagged
#'   layers are treated as continuous level codes (with a warning)
#'   instead of being rejected.  Default \code{FALSE}.
#' @param enable_streaming_eval Logical; when \code{TRUE}, enables
#'   streaming-evaluation mode after object construction.
#' @return External pointer to a \code{FeaturedSpace} object.
#' @seealso \code{\link{maxent_featured_space}},
#'   \code{\link{maxent_featured_space_from_callback}},
#'   \code{\link{maxent_generate_features}}.
#' @export
#' @examples
#' \dontrun{
#' library(terra)
#' r <- rast(system.file("ex/elev.tif", package = "terra"))
#' # Pretend the first 3 finite cells are presences:
#' fs <- maxent_featured_space_from_rast(
#'     r,
#'     sample_indices = c(0L, 1L, 2L),
#'     feature_types  = c("linear", "quadratic")
#' )
#' res <- maxent_train(fs)
#' }
maxent_featured_space_from_rast <- function(
    rast,
    sample_indices,
    feature_types = c("linear", "quadratic", "product", "threshold", "hinge"),
    n_thresholds  = 10L,
    n_hinges      = 10L,
    enable_streaming_eval = TRUE,
    n_isplines    = 5L,
    n_spline_knots = 5L,
    smooth_width  = 1,
    monotone      = NULL,
    allow_categorical = FALSE) {
    if (!requireNamespace("terra", quietly = TRUE)) {
        stop("maxent_featured_space_from_rast requires the 'terra' package.")
    }
    if (!inherits(rast, "SpatRaster")) {
        stop("`rast` must be a terra::SpatRaster.")
    }
    .maxent_check_rast_categorical(rast, allow_categorical)

    layer_names <- names(rast)
    n_layers    <- length(layer_names)
    if (n_layers == 0L) {
        stop("`rast` has 0 layers.")
    }

    feature_types <- .maxent_check_feature_types(feature_types,
                                                arg = "feature_types")
    mono <- .maxent_monotone_codes(monotone, layer_names)

    stream <- .maxent_make_spatraster_stream(rast)
    num_points <- stream$num_points

    if (num_points == 0L) {
        stop("`rast` contains no finite background cells.")
    }

    sample_indices <- as.integer(sample_indices)
    if (length(sample_indices) == 0L) {
        stop("`sample_indices` must contain at least one occurrence index.")
    }
    if (any(sample_indices < 0L | sample_indices >= num_points)) {
        stop(sprintf(
            "All sample_indices must lie in [0, %d); got range [%d, %d].",
            num_points, min(sample_indices), max(sample_indices)))
    }

    on.exit(stream$close_stream(), add = TRUE)
    maxent_featured_space_from_spatraster_callback(
        preserved_rast  = rast,
        rast_xptr       = .maxent_get_spatraster_xptr(rast),
        num_points      = stream$num_points,
        num_layers      = stream$num_layers,
        layer_names     = stream$layer_names,
        sample_indices  = sample_indices,
        feature_types   = as.character(feature_types),
        n_thresholds    = as.integer(n_thresholds),
        n_hinges        = as.integer(n_hinges),
        next_tile_fn    = stream$next_tile_fn,
        reset_fn        = stream$reset_fn,
        enable_streaming_eval = isTRUE(enable_streaming_eval),
        use_cache = TRUE,
        n_isplines      = as.integer(n_isplines),
        smooth_width    = as.numeric(smooth_width),
        n_spline_knots  = as.integer(n_spline_knots),
        monotone        = as.integer(mono))
}

# Guard: categorical (factor-flagged) raster layers would be silently
# treated as continuous codes by the streaming path.  Reject them unless
# the caller explicitly opts in, in which case warn loudly.
.maxent_check_rast_categorical <- function(rast, allow_categorical = FALSE) {
    is_cat <- tryCatch(terra::is.factor(rast),
                       error = function(e) rep(FALSE, terra::nlyr(rast)))
    if (!any(is_cat)) return(invisible())
    bad <- names(rast)[is_cat]
    msg <- sprintf(paste0(
        "categorical raster layer(s) %s carry level codes, not continuous ",
        "values; treating them as continuous produces meaningless features. ",
        "Extract values and use maxent_generate_features(categorical = ...) ",
        "instead, or pass allow_categorical = TRUE to force continuous ",
        "treatment."),
        paste(sQuote(bad), collapse = ", "))
    if (isTRUE(allow_categorical)) warning(msg, call. = FALSE)
    else stop(msg, call. = FALSE)
    invisible()
}

# Resolve an `occurrences` argument (1-based cell indices, a 2-column x/y
# matrix, or a data.frame with lon/lat columns) into 1-based cell indices.
# A matrix is checked before the numeric branch because `is.numeric()` is
# TRUE for matrices, which used to flatten an (n x 2) coordinate matrix into
# a 2n-long cell index vector.
.maxent_occurrence_cells <- function(rast, occurrences, lon_col, lat_col) {
    cells <- NULL
    if (is.matrix(occurrences) && ncol(occurrences) >= 2L) {
        cells <- terra::cellFromXY(rast, occurrences[, 1:2, drop = FALSE])
    } else if (is.data.frame(occurrences)) {
        if (!(lon_col %in% names(occurrences) &&
              lat_col %in% names(occurrences))) {
            stop("occurrences data.frame must contain lon_col and lat_col.")
        }
        xy <- cbind(occurrences[[lon_col]], occurrences[[lat_col]])
        cells <- terra::cellFromXY(rast, xy)
    } else if (is.numeric(occurrences) || is.integer(occurrences)) {
        return(as.integer(occurrences))
    } else {
        stop("`occurrences` must be cells, a 2-column matrix, or a data.frame.")
    }
    # Spatial guard: coordinates that fall outside the raster extent come
    # back NA.  All-NA means a likely CRS mismatch; partial NA deserves a
    # warning rather than silent dropping.
    n_na <- sum(is.na(cells))
    if (n_na == length(cells)) {
        stop("No occurrence coordinates fall inside the raster extent; ",
             "check that occurrences are in the raster CRS ",
             "(raster CRS: ", terra::crs(rast, proj = TRUE), ").")
    }
    if (n_na > 0L) {
        warning(sprintf(
            "%d occurrence point(s) fall outside the raster extent and are dropped; check CRS alignment.",
            n_na), call. = FALSE)
    }
    cells
}

#' Convert occurrence coordinates to 0-based stream indices
#'
#' Maps occurrence cell indices (as produced by \code{terra::cellFromXY})
#' into 0-based indices within the concatenated stream of finite
#' (non-NA) background cells emitted by
#' \code{\link{maxent_featured_space_from_rast}}.
#'
#' @param rast A \code{terra::SpatRaster}.
#' @param cells Integer vector of 1-based cell indices
#'   (as returned by \code{terra::cellFromXY}).
#' @return Integer vector of 0-based indices within the finite-cell stream.
#'   Occurrence cells that fall on NA raster values (and therefore never
#'   appear in the stream) are silently dropped and a warning is emitted.
#' @export
maxent_raster_sample_indices <- function(rast, cells) {
    if (!requireNamespace("terra", quietly = TRUE)) {
        stop("maxent_raster_sample_indices requires the 'terra' package.")
    }
    if (!inherits(rast, "SpatRaster")) {
        stop("`rast` must be a terra::SpatRaster.")
    }
    cells <- as.integer(cells)
    # Build the finite-cell mask by streaming blocks once.
    blocks <- .maxent_plan_blocks(rast)
    terra::readStart(rast)
    on.exit(try(terra::readStop(rast), silent = TRUE), add = TRUE)
    n_cells <- as.integer(terra::ncell(rast))
    is_finite <- logical(n_cells)
    row_offset <- 0L
    ncol_r <- terra::ncol(rast)
    for (i in seq_len(blocks$n)) {
        m <- terra::readValues(rast,
                               row   = blocks$row[i],
                               nrows = blocks$nrows[i],
                               mat   = TRUE)
        block_finite <- stats::complete.cases(m)
        start <- (blocks$row[i] - 1L) * ncol_r + 1L
        end   <- start + length(block_finite) - 1L
        is_finite[start:end] <- block_finite
    }
    terra::readStop(rast)

    # Convert 1-based full-grid cell index -> 0-based finite-cell-stream index.
    finite_prefix <- cumsum(is_finite) - 1L   # 0-based position within finite stream
    valid <- !is.na(cells) & cells >= 1L & cells <= n_cells
    valid[valid] <- is_finite[cells[valid]]
    if (!all(valid)) {
        warning(sprintf(
            "%d occurrence cell(s) fall on NA raster values; they are dropped.",
            sum(!valid)))
    }
    finite_prefix[cells[valid]]
}

#' Extract environmental values for occurrences from a terra SpatRaster
#'
#' Streams finite raster rows through the same callback-backed provider path
#' used by \code{\link{maxent_featured_space_from_rast}}, then returns values
#' at occurrence locations.
#'
#' @param rast A \code{terra::SpatRaster}.
#' @param occurrences Either a two-column matrix/data.frame (x,y) or a vector
#'   of 1-based raster cell indices.
#' @param lon_col Longitude column name when \code{occurrences} is a data.frame.
#' @param lat_col Latitude column name when \code{occurrences} is a data.frame.
#' @return Numeric matrix with one row per retained occurrence and one column
#'   per raster layer.
#' @export
maxent_extract_occurrence_env_terra <- function(
    rast,
    occurrences,
    lon_col = "longitude",
    lat_col = "latitude") {
    if (!requireNamespace("terra", quietly = TRUE)) {
        stop("maxent_extract_occurrence_env_terra requires the 'terra' package.")
    }
    if (!inherits(rast, "SpatRaster")) {
        stop("`rast` must be a terra::SpatRaster.")
    }
    cells <- .maxent_occurrence_cells(rast, occurrences, lon_col, lat_col)

    idx <- maxent_raster_sample_indices(rast, cells)
    if (length(idx) == 0L) {
        return(matrix(numeric(0), nrow = 0L, ncol = terra::nlyr(rast)))
    }
    stream <- .maxent_make_spatraster_stream(rast)
    on.exit(stream$close_stream(), add = TRUE)
    out <- maxent_extract_occurrence_from_callback(
        num_points = stream$num_points,
        num_layers = stream$num_layers,
        occurrence_indices = idx,
        next_tile_fn = stream$next_tile_fn,
        reset_fn = stream$reset_fn,
        preserved_rast = rast)
    colnames(out) <- names(rast)
    out
}

#' Train MaxEnt directly from a terra SpatRaster
#'
#' High-level convenience wrapper that builds a streaming FeaturedSpace from
#' \code{rast}, maps occurrence locations to finite-stream sample indices, and
#' trains with \code{\link{maxent_fit}}.
#'
#' @details
#' Supports the same continuous feature classes and options as
#' \code{\link{maxent_featured_space_from_rast}} (\code{"linear"},
#' \code{"quadratic"}, \code{"product"}, \code{"threshold"}, \code{"hinge"},
#' \code{"smooth_hinge"}, \code{"ispline"}, \code{"bspline"},
#' \code{"nspline"} plus the knot options and per-layer \code{monotone}
#' constraints), and forwards \code{penalty} / \code{groups} to
#' \code{\link{maxent_fit}} so group-penalised spline fits work on rasters.
#' Note that \code{penalty = "group"} requires \code{optimizer = "newton"},
#' and \code{monotone} constraints require \code{"newton"} or \code{"owlqn"}
#' (\code{"sequential"} refuses sign constraints).
#'
#' Categorical layers are rejected by default: a factor-flagged layer
#' carries level codes, not continuous values, and treating it as
#' continuous would silently produce meaningless features.  Extract the
#' values and use \code{\link{maxent_generate_features}(categorical = ...)}
#' instead, or pass \code{allow_categorical = TRUE} to force continuous
#' treatment (with a warning).
#'
#' @param rast A \code{terra::SpatRaster}.
#' @param occurrences Either a two-column matrix/data.frame (x,y) or a vector
#'   of 1-based raster cell indices.
#' @param lon_col Longitude column name when \code{occurrences} is a data.frame.
#' @param lat_col Latitude column name when \code{occurrences} is a data.frame.
#' @param feature_types Feature type set passed to feature generation.  Any
#'   subset of \code{c("linear", "quadratic", "product", "threshold",
#'   "hinge", "smooth_hinge", "ispline", "bspline", "nspline")}.
#' @param n_thresholds Number of threshold knots.
#' @param n_hinges Number of hinge knots.
#' @param max_iter Maximum training iterations.
#' @param convergence Convergence threshold.
#' @param beta_multiplier Regularization multiplier.
#' @param min_deviation Minimum deviation floor.
#' @param optimizer Optimizer backend passed to \code{\link{maxent_fit}}:
#'   \code{"sequential"} (default, Java-parity), \code{"owlqn"} or
#'   \code{"newton"}.
#' @param penalty Penalty passed to \code{\link{maxent_fit}}: \code{"lasso"}
#'   (default) or \code{"group"} (group lasso per variable; requires
#'   \code{optimizer = "newton"}).
#' @param groups Optional integer vector of group memberships (length =
#'   number of features; \code{NA} = ungrouped L1) passed to
#'   \code{\link{maxent_fit}}.  \code{NULL} (default) groups by source layer.
#' @param n_isplines Number of interior I-spline knots per layer.
#' @param n_spline_knots Number of interior knots per layer for
#'   \code{"bspline"} / \code{"nspline"} features.
#' @param smooth_width Smooth-hinge window width in knot spacings.
#' @param monotone Optional named character vector of layer names with values
#'   \code{"increasing"} / \code{"decreasing"}; see
#'   \code{\link{maxent_featured_space_from_rast}}.
#' @param allow_categorical Logical; when \code{TRUE}, factor-flagged
#'   layers are treated as continuous level codes (with a warning) instead
#'   of being rejected.  Default \code{FALSE}.
#' @param ... Further backend options passed through to
#'   \code{\link{maxent_fit}} (e.g. \code{gradient_tolerance},
#'   \code{disable_convergence_test}).
#' @return A named list with training results plus \code{model} and
#'   \code{sample_indices}.
#' @export
maxent_train_terra <- function(
    rast,
    occurrences,
    lon_col = "longitude",
    lat_col = "latitude",
    feature_types = c("linear", "quadratic", "product", "threshold", "hinge"),
    n_thresholds = 10L,
    n_hinges = 10L,
    max_iter = 500L,
    convergence = 1e-5,
    beta_multiplier = 1.0,
    min_deviation = 0.001,
    optimizer = "sequential",
    penalty = c("lasso", "group"),
    groups = NULL,
    n_isplines = 5L,
    n_spline_knots = 5L,
    smooth_width = 1,
    monotone = NULL,
    allow_categorical = FALSE,
    ...) {
    cells <- .maxent_occurrence_cells(rast, occurrences, lon_col, lat_col)
    # NA cells can only come from out-of-extent coordinates, already
    # warned about above; dropping them here avoids a duplicate warning
    # from maxent_raster_sample_indices().
    cells <- cells[!is.na(cells)]
    sample_indices <- maxent_raster_sample_indices(rast, cells)
    if (length(sample_indices) == 0L) {
        stop("No valid occurrence points remain after finite-cell filtering.")
    }
    fs <- maxent_featured_space_from_rast(
        rast = rast,
        sample_indices = sample_indices,
        feature_types = feature_types,
        n_thresholds = n_thresholds,
        n_hinges = n_hinges,
        enable_streaming_eval = TRUE,
        n_isplines = n_isplines,
        n_spline_knots = n_spline_knots,
        smooth_width = smooth_width,
        monotone = monotone,
        allow_categorical = allow_categorical)
    fit <- maxent_fit(
        featured_space = fs,
        max_iter = max_iter,
        convergence = convergence,
        beta_multiplier = beta_multiplier,
        min_deviation = min_deviation,
        optimizer = optimizer,
        penalty = penalty,
        groups = groups,
        ...)
    fit$model <- fs
    fit$sample_indices <- sample_indices
    fit
}
