\name{xmaxent_lkj_cor}
\alias{xmaxent_lkj_cor}
\title{Generate LKJ Correlation Matrices via C-Vine or Extended Onion (LKJ 2009)}
\usage{
xmaxent_lkj_cor(d, eta = 1, method = c("cvine", "onion"), seed = 42L)
}
\arguments{
\item{d}{Matrix dimension (\code{>= 1L}).}

\item{eta}{Shape parameter \code{> 0} (\code{eta < 1} induces stronger collinearity,
\code{eta = 1} is uniform over correlation matrices, \code{eta > 1} concentrates near \code{I}).}

\item{method}{\code{"cvine"} (Section 2 partial-correlation vine) or \code{"onion"}
(Section 3.2 extended onion in spherical factor form).}

\item{seed}{Integer random seed.}
}
\value{
A list with \code{cor} (\code{d x d} matrix), \code{cholesky} (\code{d x d} lower-triangular
factor \code{W}), \code{log_det}, \code{eta}, and \code{method}.
}
\description{
Pure-Rust implementation of Lewandowski, Kurowicka & Joe (2009,
\emph{J. Multivariate Analysis} 100(9):1989--2001) generating a
\eqn{d \times d} positive-definite correlation matrix \eqn{R = W W^\top}
and its spherical lower-triangular factor \eqn{W} without Cholesky
decomposition.
}
\examples{
lk <- xmaxent_lkj_cor(5L, eta = 0.5, method = "cvine", seed = 1L)
max(abs(tcrossprod(lk$cholesky) - lk$cor))
}
