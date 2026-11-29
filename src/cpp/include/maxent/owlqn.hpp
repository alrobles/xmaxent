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

#ifndef MAXENT_OWLQN_HPP
#define MAXENT_OWLQN_HPP

// =============================================================================
// maxent::OwlqnOptimizer
//
// OWL-QN (Orthant-Wise Limited-memory Quasi-Newton; Andrew & Gao, ICML 2007)
// applied to the L1-regularised MaxEnt objective
//
//     f(λ) = X.get_loss() + Σ_j β_j |λ_j|
//
// via MaxentObjective (maxent_objective.hpp).  Dependency-free, Eigen only.
//
// Algorithm (per outer iteration k):
//   1. pseudo-gradient pg of f at x_k:
//        pg_j = g_j + β_j          if x_j > 0
//             = g_j − β_j          if x_j < 0
//             = g_j + β_j          if x_j = 0 and g_j + β_j < 0
//             = g_j − β_j          if x_j = 0 and g_j − β_j > 0
//             = 0                  otherwise (coordinate stuck at the kink)
//      where g is the smooth gradient of the unpenalised loss.
//   2. descent direction d from the L-BFGS two-loop recursion on −pg,
//      then projected so every nonzero component sign-agrees with −pg
//      (d_j = 0 where d_j * pg_j >= 0).
//   3. orthant ξ: ξ_j = sign(x_j) when x_j != 0 else sign(−pg_j).
//   4. backtracking line search on t (halving, max 30 tries):
//      trial x_t = orthant_project(x + t·d, ξ) — coordinates whose sign
//      flips relative to ξ are clamped to 0; accept on the Armijo
//      sufficient-decrease condition f(x_t) <= f + c1·pgᵀ(x_t − x) with
//      c1 = 1e-4.
//   5. on success, s = x_t − x, y = g_t − g (smooth gradients); the pair is
//      stored only if sᵀy > 1e-10.
//
// Stopping: ||pg||∞ < gradient_tolerance, or (f_prev − f) < convergence on
// two consecutive iterations (skipped when disable_convergence_test), or
// max_iter, or a failed line search (converged = false in that case).
//
// The observer (if any) receives one snapshot per completed outer iteration
// (1-based) with loss = regularised objective, matching the
// SequentialSnapshot convention.
// =============================================================================

#include "featured_space.hpp"
#include "maxent_objective.hpp"
#include "optimizer.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <deque>
#include <limits>
#include <vector>

namespace maxent {

class OwlqnOptimizer : public Optimizer {
public:
    std::string name() const override { return "owlqn"; }

    OptimizerResult minimize(FeaturedSpace& X,
                             const OptimizerOptions& o,
                             TrajectoryObserver obs = {}) override {
        // Same pre-step as Sequential::run(): compute sample expectations and
        // regularization deviations before optimising.
        X.set_sample_expectations(o.beta_multiplier, o.min_deviation);

        for (int gr : o.groups)
            if (gr >= 0)
                throw std::invalid_argument(
                    "group penalty requires optimizer = 'newton'");
        MaxentObjective obj(X, o.fixed_at_zero);
        const int n = obj.dim();
        const int m = std::max(1, o.lbfgs_memory);

        Eigen::VectorXd x = obj.lambdas();
        const Eigen::VectorXi sgn = obj.signs();
        // A warm-started point that violates a sign constraint is
        // projected onto the constraint cone before iterating.
        for (int j = 0; j < n; ++j)
            if (sgn[j] != 0 && x[j] * sgn[j] < 0.0) x[j] = 0.0;
        obj.set_lambdas(x);                    // refresh lp/density; eval 1
        const Eigen::VectorXd beta = obj.l1_weights();

        double f = obj.objective();
        Eigen::VectorXd g = obj.gradient();
        Eigen::VectorXd pg = pseudo_gradient(x, g, beta, sgn);

        std::deque<Eigen::VectorXd> S, Y;
        std::deque<double> rho;

        int iters = 0;
        bool converged = false;
        bool ls_failed = false;
        int consecutive_small = 0;
        double f_prev = std::numeric_limits<double>::infinity();

        emit_snapshot(obs, 0, f, X);

        for (int k = 0; k < o.max_iter; ++k) {
            if (pg.cwiseAbs().maxCoeff() < o.gradient_tolerance) {
                converged = true;
                break;
            }

            // --- direction: L-BFGS two-loop on -pg, then orthant projection
            Eigen::VectorXd d = two_loop(pg, S, Y, rho);
            for (int j = 0; j < n; ++j)
                if (d[j] * pg[j] >= 0.0) d[j] = 0.0;
            if (d.cwiseAbs().maxCoeff() == 0.0) {
                // No admissible descent direction: at optimum w.r.t. the
                // current orthant.
                converged = true;
                break;
            }

            // --- orthant
            Eigen::VectorXd xi(n);
            for (int j = 0; j < n; ++j)
                xi[j] = (x[j] != 0.0) ? sign(x[j]) : -sign(pg[j]);

            // --- backtracking line search with orthant projection
            double t = (k == 0)
                     ? 1.0 / pg.norm()
                     : 1.0;
            Eigen::VectorXd x_new(n), g_new(n);
            double f_new = f;
            bool accepted = false;
            const double c1 = 1e-4;
            for (int ls = 0; ls < 30; ++ls) {
                x_new = x + t * d;
                for (int j = 0; j < n; ++j)
                    if (sign(x_new[j]) != xi[j]) x_new[j] = 0.0;
                obj.set_lambdas(x_new);
                f_new = obj.objective();
                const Eigen::VectorXd step_vec = x_new - x;
                if (std::isfinite(f_new)
                        && f_new <= f + c1 * pg.dot(step_vec)) {
                    accepted = true;
                    break;
                }
                t *= 0.5;
            }
            if (!accepted) {
                // Every trial was rejected: the space currently holds the
                // last rejected step, so restore the accepted iterate
                // (otherwise returned lambdas and density/entropy disagree).
                obj.set_lambdas(x);
                ls_failed = true;
                break;
            }

            g_new = obj.gradient();

            // --- L-BFGS update
            const Eigen::VectorXd s = x_new - x;
            const Eigen::VectorXd y = g_new - g;
            const double sty = s.dot(y);
            if (sty > 1e-10) {
                if (static_cast<int>(S.size()) == m) {
                    S.pop_front(); Y.pop_front(); rho.pop_front();
                }
                S.push_back(s); Y.push_back(y); rho.push_back(1.0 / sty);
            }

            x = x_new;
            f_prev = f;
            f = f_new;
            g = g_new;
            pg = pseudo_gradient(x, g, beta, sgn);
            iters = k + 1;

            emit_snapshot(obs, iters, f, X);

            // consecutive-iterations convergence on objective improvement
            if (!o.disable_convergence_test) {
                const double improvement = f_prev - f;
                if (improvement < o.convergence) ++consecutive_small;
                else consecutive_small = 0;
                if (consecutive_small >= 2) { converged = true; break; }
            }
        }
        OptimizerResult r;
        r.loss       = f;
        r.entropy    = X.get_entropy();
        r.iterations = iters;
        r.converged  = converged;
        r.lambdas.assign(x.data(), x.data() + x.size());
        r.optimizer        = name();
        r.n_evals          = obj.n_evals();
        finalize_optimizer_result(r, X);
        r.unpenalized_loss = obj.loss();
        r.penalty          = obj.penalty();
        return r;
    }

private:
    static double sign(double v) {
        return (v > 0.0) - (v < 0.0);
    }

    /// L-BFGS two-loop recursion producing a descent direction for −pg.
    /// S/Y hold the most-recent curvature pairs (oldest first).
    static Eigen::VectorXd two_loop(const Eigen::VectorXd& pg,
                                    const std::deque<Eigen::VectorXd>& S,
                                    const std::deque<Eigen::VectorXd>& Y,
                                    const std::deque<double>& rho) {
        const int n = pg.size();
        if (S.empty()) return -pg;

        const int k = static_cast<int>(S.size());
        std::vector<double> alpha(k);
        Eigen::VectorXd q = -pg;
        for (int i = k - 1; i >= 0; --i) {
            alpha[i] = rho[i] * S[i].dot(q);
            q -= alpha[i] * Y[i];
        }
        // H0 scaling: gamma = sᵀy / yᵀy from the most recent pair.
        const double sty  = S.back().dot(Y.back());
        const double yty  = Y.back().dot(Y.back());
        const double gam  = (yty > 0.0) ? sty / yty : 1.0;
        Eigen::VectorXd d = gam * q;
        for (int i = 0; i < k; ++i) {
            const double b = rho[i] * Y[i].dot(d);
            d += S[i] * (alpha[i] - b);
        }
        (void) n;
        return d;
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
inline std::unique_ptr<Optimizer> make_owlqn_optimizer() {
    return std::unique_ptr<Optimizer>(new OwlqnOptimizer());
}

} // namespace maxent

#endif // MAXENT_OWLQN_HPP
