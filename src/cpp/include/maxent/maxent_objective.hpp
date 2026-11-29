/*
Copyright (c) 2025 Maxent Contributors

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

#ifndef MAXENT_MAXENT_OBJECTIVE_HPP
#define MAXENT_MAXENT_OBJECTIVE_HPP

// =============================================================================
// maxent::MaxentObjective
//
// Smooth/pseudo-smooth view of the regularised MaxEnt objective used by the
// pluggable optimizers (optimizer.hpp / owlqn.hpp):
//
//     f(λ) = X.get_loss() + Σ_j β_j |λ_j|
//
// where β_j = feature->sample_deviation() as computed by
// X.set_sample_expectations(beta_multiplier, min_deviation).  The smooth
// gradient of the unpenalised loss is
//
//     g_j = expectation_j − sample_expectation_j
//
// with expectations refreshed by X.set_density() after each set_lambdas().
// Works in both dense (feature_matrix) and streaming_eval modes: all
// lp/density updates go through FeaturedSpace's dispatching methods.
//
// Features whose sample_expectation == -1.0 (the "inactive" sentinel used by
// Sequential::delta_loss_bound) are held at λ = 0: their lambdas are forced
// to zero on every set_lambdas() and their gradients are reported as zero so
// no direction ever moves them.
// =============================================================================

#include "featured_space.hpp"

#include <algorithm>
#include <stdexcept>
#include <map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <Eigen/Dense>

namespace maxent {

class MaxentObjective {
public:
    explicit MaxentObjective(
            FeaturedSpace& X,
            const std::vector<bool>& fixed_at_zero = {},
            const std::vector<int>&  groups = {}) : X_(X) {
        const int nf = X_.num_features();
        active_.resize(static_cast<std::size_t>(nf), true);
        const auto& feats = X_.features();
        for (int j = 0; j < nf; ++j)
            if (feats[j]->sample_expectation() == -1.0)
                active_[static_cast<std::size_t>(j)] = false;
        if (!groups.empty()) {
            if (groups.size() != static_cast<std::size_t>(nf))
                throw std::invalid_argument(
                    "groups size must equal number of features");
            groups_ = groups;
            for (int j = 0; j < nf; ++j)
                if (groups_[j] >= 0 && feats[j]->sign_constraint() != 0)
                    throw std::invalid_argument(
                        "sign-constrained features must stay ungrouped "
                        "(groups = -1)");
            // group weights: w_g = sqrt(sum_{j in g} beta_j^2)
            std::map<int, double> ssq;
            for (int j = 0; j < nf; ++j)
                if (groups_[j] >= 0)
                    ssq[groups_[j]] +=
                        feats[j]->sample_deviation()
                        * feats[j]->sample_deviation();
            for (auto& [g, s2] : ssq) gw_[g] = std::sqrt(s2);
        }
        if (!fixed_at_zero.empty()) {
            if (fixed_at_zero.size() != static_cast<std::size_t>(nf))
                throw std::invalid_argument(
                    "fixed_at_zero size must equal number of features");
            for (int j = 0; j < nf; ++j)
                if (fixed_at_zero[static_cast<std::size_t>(j)])
                    active_[static_cast<std::size_t>(j)] = false;
        }
    }

    int dim() const { return X_.num_features(); }

    Eigen::VectorXd lambdas() const {
        Eigen::VectorXd lam(dim());
        const auto& feats = X_.features();
        for (int j = 0; j < dim(); ++j) lam[j] = feats[j]->lambda();
        return lam;
    }

    /// Set all feature lambdas (inactive features pinned to 0), refresh the
    /// linear predictor + density (+ feature expectations) and count one
    /// objective evaluation.
    void set_lambdas(const Eigen::VectorXd& lam) {
        apply_lambdas(lam);
        X_.set_density();
        ++n_evals_;
    }

    /// Set all feature lambdas and refresh the linear predictor + density
    /// only: the per-feature expectations (an O(J·N) pass over the feature
    /// matrix) are left stale, because loss()/objective() only need the
    /// density normaliser and the *sample* expectations.  This is what a
    /// line search needs; call set_lambdas() (or refresh_expectations())
    /// before gradient().  Counts one objective evaluation.
    void set_lambdas_loss_only(const Eigen::VectorXd& lam) {
        apply_lambdas(lam);
        X_.set_density({});
        ++n_evals_;
    }

    /// Recompute the per-feature model expectations for the current lambdas
    /// (density is already current).  Does not count as an evaluation.
    void refresh_expectations() { X_.set_density(); }

    /// Unpenalised (smooth) negative log-likelihood.
    double loss() const { return X_.get_loss(); }

    /// Smooth gradient of loss(): g_j = expectation_j − sample_expectation_j.
    /// Inactive features report 0.
    Eigen::VectorXd gradient() const {
        Eigen::VectorXd g = Eigen::VectorXd::Zero(dim());
        const auto& feats = X_.features();
        for (int j = 0; j < dim(); ++j) {
            if (!active_[static_cast<std::size_t>(j)]) continue;
            g[j] = feats[j]->expectation() - feats[j]->sample_expectation();
        }
        return g;
    }

    /// Per-feature L1 regularization weights β_j = sample_deviation_j.
    Eigen::VectorXd l1_weights() const {
        Eigen::VectorXd b = Eigen::VectorXd::Zero(dim());
        const auto& feats = X_.features();
        for (int j = 0; j < dim(); ++j)
            b[j] = feats[j]->sample_deviation();
        return b;
    }

    /// Σ_j β_j |λ_j|.
    /// Penalty: ungrouped L1 + group-lasso norms.
    double penalty() const {
        const auto& feats = X_.features();
        double pen = 0.0;
        if (groups_.empty())
            return X_.get_l1_reg();
        std::map<int, double> sq;
        for (int j = 0; j < dim(); ++j) {
            const double l = feats[j]->lambda();
            if (groups_[j] < 0)
                pen += std::abs(l) * feats[j]->sample_deviation();
            else
                sq[groups_[j]] += l * l;
        }
        for (auto& [g, s2] : sq) pen += gw_.at(g) * std::sqrt(s2);
        return pen;
    }

    /// Group id of coordinate j (-1 = ungrouped L1).
    int group_of(int j) const {
        return groups_.empty() ? -1 : groups_[static_cast<std::size_t>(j)];
    }
    /// Group weight w_g (0 for ungrouped coords).
    double group_weight(int g) const {
        auto it = gw_.find(g);
        return it == gw_.end() ? 0.0 : it->second;
    }
    bool has_groups() const { return !groups_.empty(); }
    /// Group-id -> weight map (for pseudo_gradient / newton).
    const std::map<int, double>& gw() const { return gw_; }

    /// Full regularised objective: loss() + penalty().
    double objective() const { return loss() + penalty(); }

    int n_evals() const { return n_evals_; }

    /// Is feature j optimisable?  (sample_expectation != -1 sentinel)
    bool active(int j) const { return active_[static_cast<std::size_t>(j)]; }

    /// Per-feature sign constraint vector (0 / +1 / -1).
    Eigen::VectorXi signs() const {
        Eigen::VectorXi s = Eigen::VectorXi::Zero(dim());
        const auto& feats = X_.features();
        for (int j = 0; j < dim(); ++j)
            s[j] = feats[j]->sign_constraint();
        return s;
    }

private:
    /// Store lambdas (inactive features pinned to 0) and refresh the linear
    /// predictor.  Shared by set_lambdas() / set_lambdas_loss_only().
    void apply_lambdas(const Eigen::VectorXd& lam) {
        const auto& feats = X_.features();
        for (int j = 0; j < dim(); ++j)
            feats[j]->set_lambda(active_[static_cast<std::size_t>(j)]
                                 ? lam[j] : 0.0);
        X_.set_linear_predictor();
    }

    FeaturedSpace&      X_;
    std::vector<bool>   active_;
    std::vector<int>    groups_;
    std::map<int, double> gw_;
    int                 n_evals_ = 0;
};

/// Pseudo-gradient of f = smooth + Σβ_j|λ_j| at x (Andrew & Gao 2007),
/// shared by the owlqn and newton backends.
inline Eigen::VectorXd pseudo_gradient(const Eigen::VectorXd& x,
                                       const Eigen::VectorXd& g,
                                       const Eigen::VectorXd& beta,
                                       const Eigen::VectorXi& sign = {},
                                       const std::vector<int>& groups = {},
                                       const std::map<int, double>& gw = {}) {
    const int n = x.size();
    const bool has_sign = sign.size() == n;
    Eigen::VectorXd pg = Eigen::VectorXd::Zero(n);
    for (int j = 0; j < n; ++j) {
        if (!groups.empty() && groups[static_cast<std::size_t>(j)] >= 0)
            continue;              // group coords filled below
        const int sj = has_sign ? sign[j] : 0;
        if (x[j] < 0.0) {
            pg[j] = g[j] - beta[j];
        } else if (x[j] > 0.0) {
            pg[j] = g[j] + beta[j];
        } else if (sj > 0) {
            // constrained to lambda >= 0: a negative (g + beta) still
            // descends in the allowed direction; otherwise no violation.
            if (g[j] + beta[j] < 0.0) pg[j] = g[j] + beta[j];
        } else if (sj < 0) {
            if (g[j] - beta[j] > 0.0) pg[j] = g[j] - beta[j];
        } else {
            if (g[j] + beta[j] < 0.0)      pg[j] = g[j] + beta[j];
            else if (g[j] - beta[j] > 0.0) pg[j] = g[j] - beta[j];
        }
    }
    if (!groups.empty()) {
        // group rule: x_g != 0 => pg_g = g_g + w_g x_g/||x_g||
        //             x_g == 0 => pg_g = max(0, ||g_g|| - w_g) g_g/||g_g||
        std::map<int, std::vector<int>> members;
        for (int j = 0; j < n; ++j)
            if (groups[static_cast<std::size_t>(j)] >= 0)
                members[groups[static_cast<std::size_t>(j)]].push_back(j);
        for (auto& [gid, mem] : members) {
            const double w = gw.at(gid);
            double nx = 0.0, ng = 0.0;
            for (int j : mem) { nx += x[j] * x[j]; ng += g[j] * g[j]; }
            nx = std::sqrt(nx); ng = std::sqrt(ng);
            for (int j : mem) {
                if (nx > 0.0) {
                    pg[j] = g[j] + w * x[j] / nx;
                } else if (ng > w) {
                    pg[j] = g[j] * (ng - w) / ng;
                }
            }
        }
    }
    return pg;
}

/// Smooth-loss Hessian restricted to an index set W:
///   H_W = Σ_i p_i f_i f_iᵀ − μ_W μ_Wᵀ,   p_i = density_i / dn,
/// written into H.topLeftCorner(nw, nw).
///
/// Dense mode gathers G = diag(√p) F(:, W) / √dn into the preallocated
/// buffer and forms H_W = GᵀG with a symmetric rank-k update (syrk: only the
/// lower triangle is accumulated, then mirrored).  Streaming mode accumulates
/// rank-1 updates via feature eval(i).
///
/// Both modes are OpenMP-parallel when the work (≈ N·|W|² multiply-adds)
/// is large enough to amortise a fork-join: the gather is split by feature
/// column and the accumulation by contiguous point chunks with one private
/// |W|x|W| accumulator per thread, reduced in a fixed order at the end.
/// Eigen's own GEMM is deliberately not used for the product: with OpenMP
/// enabled it busy-waits inside its parallel gemm, which costs 10-35x more
/// wall time than this chunked syrk at these shapes (see benchmarks/).
/// `nthreads` overrides the automatic thread count (0 = auto; tests use it
/// to compare the serial and parallel paths).
///
/// Fisher information of −ℓ on the set is num_samples() × this matrix.
inline void smooth_hessian(FeaturedSpace& X,
                           const std::vector<int>& Widx, int nw,
                           Eigen::VectorXd& fvec,
                           Eigen::MatrixXd& G,
                           Eigen::VectorXd& mu,
                           Eigen::MatrixXd& H,
                           int nthreads = 0) {
    const double dn = X.get_density_normalizer();
    const auto& F = X.feature_matrix();
    const auto& dvec = X.density_vector();
    const auto& feats = X.features();
    const bool dense = F.size() > 0;
    const int npts = dense ? static_cast<int>(F.rows()) : X.num_points();

    // ---- thread count ---------------------------------------------------
    int nth = 1;
#ifdef _OPENMP
    // Below kParallelMinWork the fork-join costs more than it saves.
    constexpr double kParallelMinWork = 1e7;
    const int max_threads = omp_get_max_threads();
    if (nthreads > 0)
        nth = std::min(nthreads, max_threads);
    else if (static_cast<double>(npts) * nw * nw >= kParallelMinWork)
        nth = max_threads;
    nth = std::min(nth, std::max(1, npts / 256));   // ≥ 256 points/thread
    // Each thread holds a private nw x nw accumulator: cap the total at
    // kAccumulatorBudget bytes so a wide working set cannot exhaust memory.
    {
        constexpr double kAccumulatorBudget = 128.0 * 1024 * 1024;
        const double per_thread = 8.0 * nw * nw;
        if (per_thread > 0.0)
            nth = std::min(nth, std::max(1, static_cast<int>(
                kAccumulatorBudget / per_thread)));
    }
#endif
    (void) nthreads;
    (void) npts;

    for (int w = 0; w < nw; ++w)
        mu[w] = feats[Widx[w]]->expectation();
    auto muW = mu.head(nw);

    auto Hw = H.topLeftCorner(nw, nw);

    // Reduce per-thread lower-triangle accumulators and mirror to full.
    auto finish = [&](const std::vector<Eigen::MatrixXd>& loc) {
        Hw.setZero();
        for (const auto& L : loc) Hw += L;
        Hw.triangularView<Eigen::Upper>() =
            Hw.triangularView<Eigen::Lower>().transpose();
    };

    if (dense) {
        auto Gw = G.leftCols(nw);
        const Eigen::VectorXd sq = dvec.cwiseSqrt() / std::sqrt(dn);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1)
#endif
        for (int w = 0; w < nw; ++w)
            Gw.col(w) = sq.cwiseProduct(F.col(Widx[w]));
        if (nth > 1) {
            std::vector<Eigen::MatrixXd> loc(
                static_cast<std::size_t>(nth),
                Eigen::MatrixXd::Zero(nw, nw));
            const int chunk = (npts + nth - 1) / nth;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
            for (int t = 0; t < nth; ++t) {
                const int b = t * chunk;
                const int e = std::min(npts, b + chunk);
                if (e > b)
                    loc[static_cast<std::size_t>(t)]
                        .selfadjointView<Eigen::Lower>()
                        .rankUpdate(Gw.block(b, 0, e - b, nw).transpose());
            }
            finish(loc);
        } else {
            Hw.setZero();
            Hw.selfadjointView<Eigen::Lower>().rankUpdate(Gw.transpose());
            Hw.triangularView<Eigen::Upper>() =
                Hw.triangularView<Eigen::Lower>().transpose();
        }
    } else if (nth > 1) {
        std::vector<Eigen::MatrixXd> loc(
            static_cast<std::size_t>(nth), Eigen::MatrixXd::Zero(nw, nw));
        const int chunk = (npts + nth - 1) / nth;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
        for (int t = 0; t < nth; ++t) {
            Eigen::VectorXd fv(nw);
            const int b = t * chunk;
            const int e = std::min(npts, b + chunk);
            auto L = loc[static_cast<std::size_t>(t)]
                         .selfadjointView<Eigen::Lower>();
            for (int i = b; i < e; ++i) {
                const double p = X.get_density(i) / dn;
                if (p == 0.0) continue;
                for (int w = 0; w < nw; ++w) fv[w] = feats[Widx[w]]->eval(i);
                L.rankUpdate(fv, p);
            }
        }
        finish(loc);
    } else {
        Hw.setZero();
        for (int i = 0; i < npts; ++i) {
            const double p = X.get_density(i) / dn;
            if (p == 0.0) continue;
            for (int w = 0; w < nw; ++w) fvec[w] = feats[Widx[w]]->eval(i);
            Hw.selfadjointView<Eigen::Lower>()
                .rankUpdate(fvec.head(nw), p);
        }
        Hw.triangularView<Eigen::Upper>() =
            Hw.triangularView<Eigen::Lower>().transpose();
    }
    Hw.noalias() -= muW * muW.transpose();
}

} // namespace maxent

#endif // MAXENT_MAXENT_OBJECTIVE_HPP
