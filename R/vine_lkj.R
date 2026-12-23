#' Generate LKJ Correlation Matrices via C-Vine or Extended Onion (LKJ 2009)
#'
#' Pure-Rust implementation of Lewandowski, Kurowicka & Joe (2009,
#' \emph{J. Multivariate Analysis} 100(9):1989--2001) generating a
#' \eqn{d \times d} positive-definite correlation matrix \eqn{R = W W^\top}
#' and its spherical lower-triangular factor \eqn{W} without Cholesky
#' decomposition.
#'
#' @param d Matrix dimension (`>= 1L`).
#' @param eta Shape parameter `> 0` (`eta < 1` induces stronger collinearity,
#'   `eta = 1` is uniform over correlation matrices, `eta > 1` concentrates near `I`).
#' @param method `"cvine"` (Section 2 partial-correlation vine) or `"onion"`
#'   (Section 3.2 extended onion in spherical factor form).
#' @param seed Integer random seed.
#' @return A list with `cor` (`d x d` matrix), `cholesky` (`d x d` lower-triangular
#'   factor `W`), `log_det`, `eta`, and `method`.
#' @export
#' @examples
#' lk <- xmaxent_lkj_cor(5L, eta = 0.5, method = "cvine", seed = 1L)
#' max(abs(tcrossprod(lk$cholesky) - lk$cor))
xmaxent_lkj_cor <- function(d, eta = 1.0, method = c("cvine", "onion"), seed = 42L) {
  method <- match.arg(method)
  d_int <- .scalar_int(d, "d")
  if (d_int < 1L) {
    stop("`d` must be >= 1.", call. = FALSE)
  }
  eta_num <- .scalar_double(eta, "eta")
  if (eta_num <= 0) {
    stop("`eta` must be > 0.", call. = FALSE)
  }
  seed_int <- .scalar_int(seed, "seed")
  raw <- xmaxent_lkj_cor_ffi(d_int, eta_num, identical(method, "onion"), seed_int)
  list(
    cor = matrix(raw$cor, nrow = d_int, ncol = d_int),
    cholesky = matrix(raw$cholesky, nrow = d_int, ncol = d_int),
    log_det = raw$log_det,
    eta = eta_num,
    method = method
  )
}
