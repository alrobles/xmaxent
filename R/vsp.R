#' Simulate Presence-Only Events from a Known Environmental Niche
#'
#' Place a Gaussian niche in a raster landscape. Conditional on the event
#' count, draw cells independently with replacement, with mass proportional
#' to \eqn{\exp(-\frac12\sum_j ((x_j-\mu_j)/s_j)^2)} on the finite cells.
#' This is a distribution of event locations, not a probability of occupancy.
#'
#' @param env A \code{terra::SpatRaster} with uniquely named continuous layers.
#' @param optimum Named numeric vector of niche centers, in layer units.
#' @param breadth Named numeric vector of positive niche widths, in layer units.
#' @param n Positive number of occurrence records to draw. Use \code{set.seed}
#'   before calling for a reproducible draw.
#' @return A list with \code{truth} (per-cell event mass as a SpatRaster;
#'   invalid cells are NA), \code{env_vals} (a named data frame on finite
#'   support), \code{cells} (one-based raster cells corresponding to its rows),
#'   \code{sample_indices} (zero-based event indices into that support) and
#'   \code{occurrences} (raster cell and x/y coordinates in the input CRS).
#' @details Each finite cell has equal baseline exposure. With longitude and
#'   latitude rasters, equal cell exposure need not mean equal area. Repeated
#'   events are intentional. No pseudo-absences or detection threshold are used.
#' @export
#' @examples
#' r <- terra::rast(nrows = 4, ncols = 5, vals = 1:20)
#' names(r) <- "temp"
#' set.seed(4)
#' sp <- maxent_vsp(r, optimum = c(temp = 12), breadth = c(temp = 3), n = 10)
#' sp$occurrences
maxent_vsp <- function(env, optimum, breadth, n = 100L) {
    nm <- .vsp_layer_names(env)
    center <- .vsp_parameter(optimum, nm)
    width <- .vsp_parameter(breadth, nm)
    if (any(width <= 0)) stop("breadth must be positive")
    if (length(n) != 1L || !.spatial_whole(n, 1L)) stop("n must be a positive integer")

    values <- terra::values(env, mat = TRUE)
    cells <- which(rowSums(!is.finite(values)) == 0)
    if (!length(cells)) stop("no finite support cells")
    x <- values[cells, , drop = FALSE]
    z <- sweep(sweep(x, 2L, center, "-"), 2L, width, "/")
    log_mass <- -0.5 * rowSums(z^2)
    if (!any(is.finite(log_mass))) stop("no representable niche mass; check layer units and breadth")
    mass <- exp(log_mass - max(log_mass))
    mass <- mass / sum(mass)
    draw <- sample.int(length(mass), n, replace = TRUE, prob = mass)
    map <- rep(NA_real_, nrow(values))
    map[cells] <- mass
    truth <- terra::setValues(env[[1L]], map)
    names(truth) <- "event_mass"
    xy <- terra::xyFromCell(env, cells[draw])
    list(truth = truth, env_vals = as.data.frame(x), cells = cells,
         sample_indices = draw - 1L, occurrences = data.frame(cell = cells[draw], xy))
}

.vsp_layer_names <- function(env) {
    if (!inherits(env, "SpatRaster") || any(terra::is.factor(env)))
        stop("env must be a continuous SpatRaster")
    nm <- names(env)
    if (anyNA(nm) || any(!nzchar(nm)) || anyDuplicated(nm))
        stop("env layers must have unique, nonempty names")
    nm
}

.vsp_parameter <- function(x, nm) {
    if (!is.numeric(x) || length(x) != length(nm) || !setequal(names(x), nm) ||
        !all(is.finite(x))) stop("optimum and breadth must have one finite value named for each layer")
    x[nm]
}
