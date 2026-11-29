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

#ifndef MAXENT_NEWTON_HPP
#define MAXENT_NEWTON_HPP

// =============================================================================
// maxent::NewtonOptimizer
//
// Proximal Newton optimizer for the L1-regularised MaxEnt objective
// (newGLMNET-style; Yuan, Ho & Lin, JMLR 2012) via MaxentObjective.
//
// At this problem scale (J ~ 10^2-10^3 features) the exact Hessian of the
// smooth loss is cheap and near-singular, so we use a damped exact Hessian
// (H + νI) and solve each L1-quadratic subproblem by cyclic coordinate
// descent with soft-thresholding — converging in a handful of outer
// iterations where L-BFGS tails crawl.
//
// Per outer iteration k:
//   1. H = Hessian of the smooth loss:  Fᵀ diag(p) F − μ μᵀ  (p = density/dn,
//      μ = feature expectations).  Dense mode gathers diag(√p) F(:, W) and
//      accumulates its Gram matrix (syrk, OpenMP-chunked over points);
//      streaming mode accumulates rank-1 updates over feature->eval(i).
//      Inactive features (MaxentObjective-pinned) get zero rows/cols.
//      H is only rebuilt when the working set changed or after
//      OptimizerOptions::hessian_refresh outer iterations: it only needs to
//      be a PSD majoriser for the subproblem (see step 1b below).
//   2. Damping ν = max(1e-6 * max(diag H), 1e-12);  Hν = H + νI.
//   3. Subproblem  d = argmin gᵀd + ½ dᵀHν d + Σ β_j |x_j + d_j|  by cyclic
//      CD maintaining Hd incrementally; per coordinate
//          z = x_j + d_j,  c = z − (g_j + (Hν d)_j) / a,
//          z* = soft(c, β_j / a),  delta = z* − z
//      with a = (Hν)_jj.  Active-set shrinking after the first full sweep
//      (x_j = 0, d_j = 0, |g_j| < β_j), plus a verifying full sweep before
//      inner convergence.  inner_tol adapts: 0.1·||pg||∞·min(1,||pg||∞),
//      floored at 1e-12 (superlinear tail).
//   4. Tseng–Yun line search: Δ = gᵀd + Σβ_j(|x_j+d_j|−|x_j|); accept the
//      first t ∈ {1, 0.5, …} (≤30) with f(x+td) ≤ f + σ t Δ, σ = 0.01.
//      Δ ≥ −1e-16 → converged; no acceptance in 30 tries → converged=false.
//   5. Stop when ||pg||∞ < gradient_tolerance (converged), or
//      f_prev − f < convergence·1e-3 with ||pg||∞ < 100·gradient_tolerance
//      (converged; guards roundoff stalls; skipped when
//      disable_convergence_test), or max_iter (converged = false).
//
// The observer receives one snapshot per completed outer iteration
// (1-based, loss = regularised objective).  inner_iterations in the result
// is the total number of CD sweeps executed across outer iterations.
// =============================================================================

#include "featured_space.hpp"
#include "maxent_objective.hpp"
#include "optimizer.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <map>
#include <limits>
#include <vector>

namespace maxent {

class NewtonOptimizer : public Optimizer {
public:
    std::string name() const override { return "newton"; }

    OptimizerResult minimize(FeaturedSpace& X,
                             const OptimizerOptions& o,
                             TrajectoryObserver obs = {}) override {
        X.set_sample_expectations(o.beta_multiplier, o.min_deviation);

        MaxentObjective obj(X, o.fixed_at_zero, o.groups);
        const int n = obj.dim();

        Eigen::VectorXd x = obj.lambdas();
        obj.set_lambdas(x);                    // refresh lp/density; eval 1
        const Eigen::VectorXd beta = obj.l1_weights();

        double f = obj.objective();
        Eigen::VectorXd g = obj.gradient();
        const Eigen::VectorXi sgn = obj.signs();
        Eigen::VectorXd pg = pseudo_gradient(x, g, beta, sgn,
                                             o.groups, obj.gw());

        // --- preallocated workspaces (no heap allocs in hot loops) ---------
        const int npts = X.num_points();
        Eigen::MatrixXd H(n, n);              // uses top-left |W|x|W| block
        Eigen::MatrixXd G(npts, n);           // sqrt(p) * F(:, W) columns
        Eigen::VectorXd d(n), Hd(n), step_x(n);
        Eigen::VectorXd fvec(n);              // streaming: per-point feature row
        Eigen::VectorXd mu(n);                // feature expectations on W
        std::vector<int>  Widx;               // W-index -> feature index
        std::vector<int>  Widx_prev;          // working set of the cached H
        std::vector<int>  pos_in_H;           // feature -> position in H (-1)
        Eigen::MatrixXd   Htmp(n, n);         // gather buffer for H compaction
        bool              H_valid = false;    // H holds the Widx_prev block
        int               iters_since_hessian = 0;
        std::vector<bool> eligible(static_cast<std::size_t>(n), true);
        pos_in_H.assign(static_cast<std::size_t>(n), -1);
        auto refresh_pos = [&]() {
            std::fill(pos_in_H.begin(), pos_in_H.end(), -1);
            for (int w = 0; w < static_cast<int>(Widx_prev.size()); ++w)
                pos_in_H[static_cast<std::size_t>(Widx_prev[w])] = w;
        };

        int iters = 0, inner_total = 0;
        bool converged = false, ls_failed = false;
        double f_prev = std::numeric_limits<double>::infinity();

        emit_snapshot(obs, 0, f, X);

        for (int k = 0; k < o.max_iter; ++k) {
            const double pg_inf = pg.cwiseAbs().maxCoeff();
            if (pg_inf < o.gradient_tolerance) { converged = true; break; }

            // ---- 1. Working set + Hessian of the smooth loss -------------
            // newGLMNET-style shrinking: only coords that are non-zero or
            // violate (nearly) the L1 stationarity bound enter the
            // subproblem; the full pseudo-gradient still gates convergence.
            Widx.clear();
            const bool full_set = !o.newton_working_set;
            // group norms for the working-set rule and KKT bookkeeping
            std::map<int, double> gnrm, xnrm;
            std::map<int, std::vector<int>> gmem;
            if (obj.has_groups())
                for (int j = 0; j < n; ++j) {
                    const int gid = obj.group_of(j);
                    if (gid >= 0 && obj.active(j)) {
                        gmem[gid].push_back(j);
                        gnrm[gid] += g[j] * g[j];
                        xnrm[gid] += x[j] * x[j];
                    }
                }
            for (auto& [gid, v] : gnrm) v = std::sqrt(v);
            for (auto& [gid, v] : xnrm) v = std::sqrt(v);
            for (int j = 0; j < n; ++j) {
                if (obj.group_of(j) >= 0) continue;   // groups below
                const int sj = sgn[j];
                const bool blocked = x[j] == 0.0 && sj != 0 &&
                    (sj > 0 ? g[j] + beta[j] >= 0.0 : g[j] - beta[j] <= 0.0);
                if (obj.active(j) && !blocked &&
                    (full_set ||
                     x[j] != 0.0 || std::abs(g[j]) > 0.9 * beta[j]))
                    Widx.push_back(j);
            }
            // groups enter whole: x_g != 0 or ||g_g|| > 0.9 w_g
            for (auto& [gid, mem] : gmem) {
                const double w_g = obj.group_weight(gid);
                if (full_set || xnrm[gid] > 0.0 || gnrm[gid] > 0.9 * w_g)
                    for (int j : mem) Widx.push_back(j);
            }
            if (Widx.empty()) {                // shouldn't happen
                for (int j = 0; j < n; ++j)
                    if (obj.active(j)) Widx.push_back(j);
            }
            const int nw = static_cast<int>(Widx.size());

            // ---- 1b. Hessian refresh policy ------------------------------
            // The exact Hessian only has to act as a PSD majoriser for the
            // CD subproblem, and a principal submatrix of a PSD matrix is
            // PSD, so the cached H stays valid whenever the new working set
            // is contained in the cached one (it normally shrinks).  A stale
            // H cannot accept a bad step — the Tseng–Yun line search always
            // evaluates the true objective — but it can cost extra
            // backtracking, so reuse is capped at `hessian_refresh` outer
            // iterations (default 1 = rebuild every iteration).
            ++iters_since_hessian;
            const int refresh = o.hessian_refresh > 0 ? o.hessian_refresh : 1;
            bool reuse = H_valid && iters_since_hessian < refresh;
            for (int w = 0; reuse && w < nw; ++w)
                if (pos_in_H[static_cast<std::size_t>(Widx[w])] < 0)
                    reuse = false;               // W ⊄ cached working set
            if (reuse) {
                if (Widx != Widx_prev) {         // compact to the new W
                    for (int a = 0; a < nw; ++a)
                        for (int b = 0; b <= a; ++b) {
                            const double v =
                                H(pos_in_H[static_cast<std::size_t>(Widx[a])],
                                  pos_in_H[static_cast<std::size_t>(Widx[b])]);
                            Htmp(a, b) = v;
                            Htmp(b, a) = v;
                        }
                    H.topLeftCorner(nw, nw) = Htmp.topLeftCorner(nw, nw);
                    Widx_prev = Widx;
                    refresh_pos();
                }
            } else {
                smooth_hessian(X, Widx, nw, fvec, G, mu, H);
                Widx_prev = Widx;
                refresh_pos();
                iters_since_hessian = 0;
                H_valid = true;
            }

            // ---- 2. Damped Hessian ---------------------------------------
            double max_diag = 0.0;
            for (int w = 0; w < nw; ++w)
                if (H(w, w) > max_diag) max_diag = H(w, w);
            const double nu = std::max(1e-6 * max_diag, 1e-12);
            auto Hnu = H.topLeftCorner(nw, nw);
            Hnu.diagonal().array() += nu;

            // ---- 3. CD subproblem solve ----------------------------------
            const double inner_tol =
                std::max(1e-12, 0.1 * pg_inf * std::min(1.0, pg_inf));
            d.setZero();
            Hd.setZero();   // Hd holds Hν_W * d_W (size nw)
            std::fill(eligible.begin(), eligible.end(), true);
            bool verify_full = false;
            for (int sweep = 0; sweep < 500; ++sweep) {
                ++inner_total;
                const bool full = (sweep == 0) || verify_full;
                double max_delta = 0.0;
                // ---- group blocks: majorize with L_g = lambda_max(Hν_gg)
                for (auto& [gid, mem] : gmem) {
                    // W-space indices of this group's members
                    // mw holds working-set positions, mfull the matching
                    // full-space feature indices: they differ when the
                    // group is only partially inside the working set.
                    std::vector<int> mw, mfull;
                    for (int j : mem) {
                        auto it = std::find(Widx.begin(), Widx.end(), j);
                        if (it != Widx.end()) {
                            mw.push_back(static_cast<int>(it - Widx.begin()));
                            mfull.push_back(j);
                        }
                    }
                    if (mw.empty()) continue;
                    if (!full) {
                        bool any_eligible = false;
                        for (int w : mw)
                            if (eligible[static_cast<std::size_t>(w)])
                                any_eligible = true;
                        if (!any_eligible) continue;
                    }
                    const int gs = static_cast<int>(mw.size());
                    Eigen::MatrixXd Hg(gs, gs);
                    for (int a = 0; a < gs; ++a)
                        for (int b = 0; b < gs; ++b)
                            Hg(a, b) = Hnu(mw[a], mw[b]);
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Hg);
                    const double L = std::max(es.eigenvalues().maxCoeff(),
                                              1e-12);
                    const double w_g = obj.group_weight(gid);
                    for (int step = 0; step < 20; ++step) {
                        Eigen::VectorXd z(gs), u(gs);
                        for (int a = 0; a < gs; ++a)
                            z[a] = x[mfull[a]] + d[mw[a]];
                        for (int a = 0; a < gs; ++a)
                            u[a] = z[a] - (g[mfull[a]] + Hd[mw[a]]) / L;
                        const double nu2 = u.norm();
                        const double shrink = std::max(0.0, 1.0 - (w_g / L) / nu2);
                        double md = 0.0;
                        for (int a = 0; a < gs; ++a) {
                            const double delta = u[a] * shrink - z[a];
                            if (delta != 0.0) {
                                d[mw[a]] += delta;
                                Hd.head(nw).noalias() +=
                                    delta * Hnu.col(mw[a]);
                                md = std::max(md, std::abs(delta));
                            }
                        }
                        if (md < std::max(max_delta, 1.0) * inner_tol ||
                            md < inner_tol)
                            break;
                        if (md > max_delta) max_delta = md;
                    }
                }
                for (int w = 0; w < nw; ++w) {
                    const int j = Widx[w];
                    if (obj.group_of(j) >= 0) continue;
                    if (!full && !eligible[static_cast<std::size_t>(w)])
                        continue;
                    const double a = Hnu(w, w);
                    if (a <= 0.0) continue;          // cannot happen post-damping
                    const double z   = x[j] + d[w];
                    const double c   = z - (g[j] + Hd[w]) / a;
                    double zst = soft(c, beta[j] / a);
                    const int sj = sgn[j];
                    if (sj > 0 && zst < 0.0)      zst = 0.0;
                    else if (sj < 0 && zst > 0.0) zst = 0.0;
                    const double delta = zst - z;
                    if (delta != 0.0) {
                        d[w] += delta;
                        Hd.head(nw).noalias() += delta * Hnu.col(w);
                        if (std::abs(delta) > max_delta)
                            max_delta = std::abs(delta);
                    }
                }
                if (full) {
                    // active-set shrinking for subsequent sweeps
                    for (int w = 0; w < nw; ++w) {
                        const int j = Widx[w];
                        eligible[static_cast<std::size_t>(w)] =
                            !(x[j] == 0.0 && d[w] == 0.0 &&
                              std::abs(g[j]) < beta[j] - 1e-12);
                    }
                    // a whole group drops out only when x_g == 0,
                    // d_g == 0 and ||g_g|| stays inside the w_g ball
                    for (auto& [gid, mem] : gmem) {
                        double g2 = 0.0; bool allz = true;
                        for (int j : mem) {
                            g2 += g[j] * g[j];
                            if (x[j] != 0.0) {
                                allz = false;   // not at zero regardless of W
                            } else {
                                auto it = std::find(Widx.begin(), Widx.end(), j);
                                if (it != Widx.end() &&
                                    d[static_cast<int>(it - Widx.begin())] != 0.0)
                                    allz = false;
                            }
                        }
                        const bool drop = allz &&
                            std::sqrt(g2) < obj.group_weight(gid) - 1e-12;
                        if (drop)
                            for (int j : mem) {
                                auto it = std::find(Widx.begin(),
                                                    Widx.end(), j);
                                if (it != Widx.end())
                                    eligible[static_cast<std::size_t>(
                                        it - Widx.begin())] = false;
                            }
                    }
                    verify_full = false;
                    if (max_delta < inner_tol) break;
                } else if (max_delta < inner_tol) {
                    verify_full = true;   // confirm with a full sweep
                }
            }

            // Scatter the W-space direction back to full coordinates.
            {
                Eigen::VectorXd dW = d.head(nw);
                d.setZero();
                for (int w = 0; w < nw; ++w) d[Widx[w]] = dW[w];
            }

            // ---- 4. Tseng–Yun sufficient-decrease line search ------------
            double delta_v = g.dot(d);
            for (int j = 0; j < n; ++j)
                if (obj.group_of(j) < 0)
                    delta_v += beta[j] * (std::abs(x[j] + d[j]) -
                                          std::abs(x[j]));
            for (auto& [gid, mem] : gmem) {
                double s1 = 0.0, s0 = 0.0;
                for (int j : mem) {
                    s1 += (x[j] + d[j]) * (x[j] + d[j]);
                    s0 += x[j] * x[j];
                }
                delta_v += obj.group_weight(gid) *
                           (std::sqrt(s1) - std::sqrt(s0));
            }

            if (delta_v >= -1e-16) { converged = true; break; }

            double t = 1.0, f_new = f;
            bool accepted = false;
            for (int ls = 0; ls < 30; ++ls) {
                step_x = x + t * d;
                // loss-only evaluation: the line search needs f(step_x), not
                // the model expectations (the O(J·N) expectation refresh is
                // deferred to the accepted step below).
                obj.set_lambdas_loss_only(step_x);
                f_new = obj.objective();
                if (std::isfinite(f_new) && f_new <= f + 0.01 * t * delta_v) {
                    accepted = true;
                    break;
                }
                t *= 0.5;
            }
            if (!accepted) {
                // Every trial was rejected: the space currently holds the last
                // rejected step, so restore x before reporting (otherwise the
                // result lambdas and the density/entropy disagree).
                obj.set_lambdas(x);
                ls_failed = true;
                break;
            }

            x = step_x;
            f_prev = f;
            f = f_new;
            obj.refresh_expectations();   // gradient() reads expectations
            g = obj.gradient();
            pg = pseudo_gradient(x, g, beta, sgn, o.groups, obj.gw());
            iters = k + 1;

            emit_snapshot(obs, iters, f, X);

            if (!o.disable_convergence_test &&
                f_prev - f < o.convergence * 1e-3 &&
                pg.cwiseAbs().maxCoeff() < 100.0 * o.gradient_tolerance) {
                converged = true;
                break;
            }
        }

        (void) ls_failed;

        OptimizerResult r;
        r.loss       = f;
        r.entropy    = X.get_entropy();
        r.iterations = iters;
        r.converged  = converged;
        r.lambdas.assign(x.data(), x.data() + x.size());
        r.optimizer        = name();
        r.n_evals          = obj.n_evals();
        r.inner_iterations = inner_total;
        finalize_optimizer_result(r, X);
        r.unpenalized_loss = obj.loss();
        r.penalty          = obj.penalty();
        return r;
    }

private:
    static double soft(double v, double thresh) {
        if (v > thresh)  return v - thresh;
        if (v < -thresh) return v + thresh;
        return 0.0;
    }

    static void emit_snapshot(const TrajectoryObserver& obs,
                              int iter, double f, const FeaturedSpace& X) {
        if (!obs) return;
        OptimizerSnapshot s;
        s.iteration = iter;
        s.loss      = f;
        s.entropy   = X.get_entropy();
        s.lambdas.reserve(static_cast<std::size_t>(X.num_features()));
        for (const auto& feat : X.features())
            s.lambdas.push_back(feat->lambda());
        obs(s);
    }
};

/// Factory hook used by make_optimizer() in optimizer.hpp.
inline std::unique_ptr<Optimizer> make_newton_optimizer() {
    return std::unique_ptr<Optimizer>(new NewtonOptimizer());
}

} // namespace maxent

#endif // MAXENT_NEWTON_HPP
