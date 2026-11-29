/*
Copyright (c) 2026 Maxent Contributors

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*/

#ifndef MAXENT_LIKELIHOOD_HPP
#define MAXENT_LIKELIHOOD_HPP

// =============================================================================
// maxent — likelihood machinery for model selection.
//
// Maxent is a discrete distribution over the N background points:
// w_i = density_i / density_normalizer (density includes bias weights).
// The exact multinomial log-likelihood at the presences is
//   ℓ(λ) = Σ_{k ∈ sample_indices} log w_k      (FeaturedSpace::log_likelihood)
//
// - Penalized fit:  df = # nonzero λ (lasso df estimate; Zou, Hastie &
//   Tibshirani 2007).
// - Relaxed (unpenalized) refit on the active set A = {j : λ_j ≠ 0}:  MLE
//   with β = 0 and λ_j ≡ 0 for j ∉ A.  df = numerical rank of the Hessian
//   of −ℓ on A:  H_A = n · Cov_w(f_A).  vcov = H_A⁻¹ when full rank.
//   (multinomial–Poisson equivalence, Baker 1994; Fithian & Hastie 2013.)
// =============================================================================

#include "featured_space.hpp"
#include "maxent_objective.hpp"
#include "newton.hpp"
#include "optimizer.hpp"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <vector>

namespace maxent {

/// Fisher information of −ℓ restricted to `active` feature indices:
///   n · (F_Aᵀ diag(w) F_A − μ_A μ_Aᵀ)   (dense or streaming via
///   smooth_hessian in maxent_objective.hpp).
/// Writes into the top-left |A|×|A| block of H (preallocated ≥ |A|).
inline void fisher_information(const FeaturedSpace& X,
                               const std::vector<int>& active,
                               Eigen::MatrixXd& H,
                               Eigen::MatrixXd& G,
                               Eigen::VectorXd& fvec,
                               Eigen::VectorXd& mu) {
    const int na = static_cast<int>(active.size());
    FeaturedSpace& Xnc = const_cast<FeaturedSpace&>(X);
    smooth_hessian(Xnc, active, na, fvec, G, mu, H);
    H.topLeftCorner(na, na) *= static_cast<double>(X.num_samples());
}

struct RefitResult {
    OptimizerResult     fit;
    Eigen::MatrixXd     information;   ///< n · Cov_w(f_A), size |A|×|A|
    Eigen::MatrixXd     vcov;          ///< inverse when full rank, else 0×0
    Eigen::VectorXd     se;            ///< sqrt(diag(vcov)); NaN if singular
    int                 rank = 0;      ///< numerical rank of information
    std::vector<int>    active;        ///< active-set feature indices
    // Separation diagnostics (Barndorff-Nielsen 1978; Albert & Anderson
    // 1984): the exponential-family MLE exists iff the presence mean μ̂ of
    // the active features lies in the relative interior of the convex
    // hull of the background feature vectors.
    //   "coordinate": an active feature has all presences at a background
    //                 extreme  (exact sufficient condition);
    //   "boundary":   the fitted direction leaves a hull gap < 1e-6;
    //   "divergent":  a 1000x tighter continuation still moves the fitted
    //                 log-density by > 0.5  (λ is still drifting — the
    //                 reported solution was premature convergence on a
    //                 recession path, not a flat collinear direction).
    //   max_log_ratio is informational only and never triggers a flag.
    bool   separation_suspected = false;
    std::string separation_type = "none";
    double boundary_gap = std::numeric_limits<double>::quiet_NaN();
    double max_log_ratio = 0.0;
    double max_dlogw1 = 0.0;
    double max_dlogw2 = 0.0;
    bool   refined = false;   ///< true when the stage-2 solve is reported
    int    coordinate_feature = -1;
};

/// Unpenalized ("relaxed") refit on the active set of the current fit:
/// runs NewtonOptimizer with β = 0, λ_j ≡ 0 for j ∉ A, then computes the
/// information matrix, its eigendecomposition, numerical rank
/// (eigenvalues > 1e-10 · max), vcov (inverse if full rank) and SEs.
/// The caller is responsible for restoring lambdas afterwards if needed
/// (the refit leaves X in the refit state).
inline RefitResult refit_unpenalized(FeaturedSpace& X,
                                     const OptimizerOptions& base) {
    const int nfeat = X.num_features();
    const auto& feats = X.features();

    std::vector<int> active;
    std::vector<bool> fixed(static_cast<std::size_t>(nfeat), false);
    for (int j = 0; j < nfeat; ++j) {
        if (feats[j]->lambda() == 0.0)
            fixed[static_cast<std::size_t>(j)] = true;
        else
            active.push_back(j);
    }

    RefitResult r;
    r.active = active;
    if (active.empty()) {
        // empty active set: the (bias-weighted) uniform model; no
        // Newton run needed and the information matrix is empty.
        r.fit.lambdas   = std::vector<double>(nfeat, 0.0);
        r.fit.iterations = 0;
        r.fit.converged = true;
        r.fit.optimizer = "refit-uniform";
        finalize_optimizer_result(r.fit, X);
        r.fit.df = 0;
        r.information = Eigen::MatrixXd(0, 0);
        r.vcov        = Eigen::MatrixXd(0, 0);
        r.se          = Eigen::VectorXd(0);
        r.rank        = 0;
        return r;
    }

    OptimizerOptions o = base;
    o.beta_multiplier = 0.0;
    o.fixed_at_zero   = fixed;

    NewtonOptimizer nw, nw2_;
    r.fit = nw.minimize(X, o);

    // Two-stage settle test (run before the diagnostics/fisher blocks so a
    // refined solution feeds them): a finite MLE settles under tighter
    // tolerances; a separating one keeps moving log w without bound.
    // Stage 1 at max(gt*1e-3, 1e-12); if log w moves > 0.5, stage 2 at
    // max(gt*1e-6, 1e-13).  Divergent iff stage 2 still moves > 0.5.
    bool divergent_pending = false, refined_pending = false;
    double settle_d1 = 0.0;
    OptimizerResult rc2;
    const std::vector<double> first_lambdas = r.fit.lambdas;
    if (r.fit.converged && !active.empty()) {
        auto logw = [](const FeaturedSpace& Xc) {
            std::vector<double> lw(Xc.num_points());
            const auto& wv = Xc.get_weights();
            for (size_t i = 0; i < lw.size(); ++i)
                lw[i] = (wv[i] > 0.0) ? std::log(wv[i]) : -1e300;
            return lw;
        };
        const std::vector<double> w0 = logw(X);
        OptimizerOptions oc1 = o;
        oc1.gradient_tolerance =
            std::max(base.gradient_tolerance * 1e-3, 1e-12);
        oc1.max_iter += 200;
        const OptimizerResult rc1 = nw2_.minimize(X, oc1);
        const std::vector<double> w1 = logw(X);
        double d1 = 0.0;
        for (size_t i = 0; i < w1.size(); ++i) {
            // compare only where both solves have support; -1e300 sentinels
            // would otherwise report a spurious 1e300 move
            if (w0[i] <= -1e300 || w1[i] <= -1e300) continue;
            d1 = std::max(d1, std::abs(w1[i] - w0[i]));
        }
        r.max_dlogw1 = d1;
        settle_d1 = d1;
        if (d1 > 0.5) {
            OptimizerOptions oc2 = o;
            oc2.gradient_tolerance =
                std::max(base.gradient_tolerance * 1e-6, 1e-13);
            oc2.max_iter += 200;
            rc2 = nw2_.minimize(X, oc2);
            const std::vector<double> w2 = logw(X);
            double d2 = 0.0;
            for (size_t i = 0; i < w2.size(); ++i)
                d2 = std::max(d2, std::abs(w2[i] - w1[i]));
            r.max_dlogw2 = d2;
            // a stalled stage 2 (line-search failure / max_iter) also moves
            // little: only a *converged* settle counts as refined
            if (d2 > 0.5 || !rc2.converged) divergent_pending = true;
            else                            refined_pending  = true;
        }
        // state to report: first solve (divergent) or stage 2 (refined)
        if (divergent_pending) {
            Eigen::VectorXd lam(nfeat);
            for (int j = 0; j < nfeat; ++j) lam[j] = first_lambdas[j];
            for (int j = 0; j < nfeat; ++j) feats[j]->set_lambda(lam[j]);
            X.set_linear_predictor();
            X.set_density();
        } else if (refined_pending) {
            r.fit = rc2;
            r.refined = true;
        } else if (settle_d1 > 0.0) {
            // settled in stage 1: report stage 1 (it is the solve that is
            // currently in X) so fit and density always describe the same λ
            r.fit = rc1;
            r.refined = true;
        }
    }

    const int na = static_cast<int>(active.size());
    r.information = Eigen::MatrixXd::Zero(na, na);
    if (na > 0) {
        Eigen::MatrixXd H(nfeat, nfeat), G(X.num_points(), nfeat);
        Eigen::VectorXd fvec(nfeat), mu(nfeat);
        fisher_information(X, active, H, G, fvec, mu);
        r.information = H.topLeftCorner(na, na);
    }

    // eigendecomposition, rank, vcov (full-rank only), se
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(r.information);
    const double lam_max = na > 0 ? es.eigenvalues().maxCoeff() : 0.0;
    int rank = 0;
    for (int k = 0; k < na; ++k)
        if (es.eigenvalues()[k] > 1e-10 * lam_max) ++rank;
    r.rank = rank;
    r.se = Eigen::VectorXd::Constant(na,
        std::numeric_limits<double>::quiet_NaN());
    if (rank == na && na > 0) {
        r.vcov = r.information.inverse();
        r.se   = r.vcov.diagonal().cwiseMax(0.0).cwiseSqrt();
    } else {
        r.vcov = Eigen::MatrixXd(0, 0);
    }

    // --- separation diagnostics --------------------------------------------
    // 1. Boundary check:  d = λ_A/||λ_A||, s_i = d·f_{i,A};
    //    gap = (max s − d·μ̂) / (max s − min s);  < 1e-6 ⇒ suspected.
    // 2. Magnitude check: max_j |λ_j|·range(f_j) > 20 ⇒ suspected (a single
    //    feature alone would imply a density ratio > e^20).
    if (na > 0) {
        Eigen::VectorXd lam(na), muhat(na), fw(na), fminv(na), fmaxv(na);
        for (int w = 0; w < na; ++w) {
            lam[w] = feats[active[w]]->lambda();
            muhat[w] = 0.0;
            fminv[w] =  std::numeric_limits<double>::infinity();
            fmaxv[w] = -std::numeric_limits<double>::infinity();
        }
        const double nlam = lam.norm();
        if (nlam > 0.0) {
            const auto& idx = X.sample_indices();
            for (int w = 0; w < na; ++w) {
                for (int k : idx) muhat[w] += feats[active[w]]->eval(k);
                muhat[w] /= static_cast<double>(idx.size());
            }
            const Eigen::VectorXd d = lam / nlam;
            double smin =  std::numeric_limits<double>::infinity();
            double smax = -std::numeric_limits<double>::infinity();
            const int npts = X.num_points();
            for (int i = 0; i < npts; ++i) {
                double si = 0.0;
                for (int w = 0; w < na; ++w) {
                    const double v = feats[active[w]]->eval(i);
                    fw[w] = v;
                    si += d[w] * v;
                    if (v < fminv[w]) fminv[w] = v;
                    if (v > fmaxv[w]) fmaxv[w] = v;
                }
                if (si < smin) smin = si;
                if (si > smax) smax = si;
            }
            const double range = smax - smin;
            if (range > 0.0)
                r.boundary_gap = (smax - d.dot(muhat)) / range;
            for (int w = 0; w < na; ++w)
                r.max_log_ratio =
                    std::max(r.max_log_ratio,
                             std::abs(lam[w]) * (fmaxv[w] - fminv[w]));
        }
    }
    // 1. Coordinate separation: every presence within 1e-12*range of a
    //    background extreme ⇒ the unit direction is a recession direction.
    {
        const auto& idx = X.sample_indices();
        const int npts = X.num_points();
        for (int a = 0; a < na && r.separation_type == "none"; ++a) {
            const int j = active[a];
            double lo =  std::numeric_limits<double>::infinity();
            double hi = -std::numeric_limits<double>::infinity();
            for (int i = 0; i < npts; ++i) {
                const double v = feats[j]->eval(i);
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            const double range = hi - lo;
            if (!(range > 0.0)) continue;
            bool at_min = true, at_max = true;
            for (int k : idx) {
                const double v = feats[j]->eval(k);
                if (v > lo + 1e-12 * range) at_min = false;
                if (v < hi - 1e-12 * range) at_max = false;
            }
            if (at_min || at_max) {
                r.separation_type = "coordinate";
                r.coordinate_feature = j;
            }
        }
    }

    // 2. Boundary gap.
    if (r.separation_type == "none" &&
        !std::isnan(r.boundary_gap) && r.boundary_gap < 1e-6)
        r.separation_type = "boundary";

    // 3. Divergence (settle test run above).
    if (r.separation_type == "none" && divergent_pending)
        r.separation_type = "divergent";

    r.separation_suspected = r.separation_type != "none";
    return r;
}

} // namespace maxent

#endif // MAXENT_LIKELIHOOD_HPP
