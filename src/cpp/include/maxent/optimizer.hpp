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

#ifndef MAXENT_OPTIMIZER_HPP
#define MAXENT_OPTIMIZER_HPP

// =============================================================================
// maxent::Optimizer — pluggable optimizer interface.
//
// Two backends:
//   "sequential" — maxent::Sequential, the Java-parity optimiser (default;
//                  bit-identical to calling Sequential directly).
//   "owlqn"      — OWL-QN (Andrew & Gao 2007), L-BFGS for the L1-regularised
//                  objective; see owlqn.hpp.
//
// OptimizerSnapshot reuses SequentialSnapshot and TrajectoryObserver so
// existing trajectory-capture plumbing works unchanged for any backend.
// =============================================================================

#include "featured_space.hpp"
#include "sequential.hpp"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace maxent {

using OptimizerSnapshot = SequentialSnapshot;

// -----------------------------------------------------------------------------
// Options shared across backends.  Backend-specific knobs are ignored by
// backends that do not use them.
// -----------------------------------------------------------------------------
struct OptimizerOptions {
    int    max_iter                  = 500;
    double convergence               = 1e-5;
    double beta_multiplier           = 1.0;
    double min_deviation             = 0.001;
    // sequential
    int    parallel_update_frequency = 10;
    bool   disable_convergence_test  = false;
    // owlqn
    int    lbfgs_memory              = 10;
    double gradient_tolerance        = 1e-6;
    // newton
    bool   newton_working_set        = true;
    /// newton: recompute the exact Hessian at least every `hessian_refresh`
    /// outer iterations (1 = every iteration).  The Hessian is always
    /// recomputed when the working set changes; in between it is reused as
    /// the (PSD) majoriser of the CD subproblem.  > 1 trades a slightly
    /// staler curvature model for fewer Hessian builds.
    int    hessian_refresh           = 1;
    // relaxed-fit support: features fixed at λ = 0 (empty = none, else size J).
    // Honored by the newton and owlqn backends; sequential throws.
    std::vector<bool> fixed_at_zero;
    /// Group ids for a group-lasso penalty: -1 = ungrouped L1, >= 0 =
    /// group id.  Empty = no groups.  Honored by the newton backend only.
    std::vector<int>  groups;
};

// -----------------------------------------------------------------------------
// TrainResult plus optimizer bookkeeping.
// -----------------------------------------------------------------------------
struct OptimizerResult : TrainResult {
    std::string optimizer;
    int         n_evals          = 0; ///< objective evaluations (backend-defined for sequential)
    int         inner_iterations = 0; ///< inner solver sweeps (newton; 0 elsewhere)
    double      unpenalized_loss = 0.0; ///< smooth NLL without the L1 term
    double      penalty          = 0.0; ///< Σ_j β_j|λ_j|
    // likelihood bookkeeping (see FeaturedSpace::log_likelihood / Zou et al.)
    double      loglik = 0.0;  ///< ℓ = Σ_k log w_{i_k} (exact multinomial)
    int         nobs   = 0;    ///< number of presence records
    int         df     = 0;    ///< number of non-zero lambdas (lasso df estimate)
};

/// Fill the loglik/nobs/df fields shared by every backend.
inline void finalize_optimizer_result(OptimizerResult& r,
                                      const FeaturedSpace& X) {
    r.loglik = X.log_likelihood();
    r.nobs   = X.num_samples();
    int d = 0;
    for (double v : r.lambdas) if (v != 0.0) ++d;
    r.df = d;
}

class Optimizer {
public:
    virtual ~Optimizer() = default;
    virtual std::string name() const = 0;
    virtual OptimizerResult minimize(FeaturedSpace& X,
                                     const OptimizerOptions& o,
                                     TrajectoryObserver obs = {}) = 0;
};

// -----------------------------------------------------------------------------
// Sequential backend — thin adapter over maxent::Sequential.  No changes to
// the Sequential algorithm; results are bit-identical to calling it directly.
// -----------------------------------------------------------------------------
class SequentialOptimizer : public Optimizer {
public:
    std::string name() const override { return "sequential"; }

    OptimizerResult minimize(FeaturedSpace& X,
                             const OptimizerOptions& o,
                             TrajectoryObserver obs = {}) override {
        SequentialParams p;
        p.max_iter                  = o.max_iter;
        p.convergence_threshold     = o.convergence;
        p.beta_multiplier           = o.beta_multiplier;
        p.min_deviation             = o.min_deviation;
        p.parallel_update_frequency = o.parallel_update_frequency;
        p.disable_convergence_test  = o.disable_convergence_test;

        for (bool fz : o.fixed_at_zero)
            if (fz)
                throw std::invalid_argument(
                    "optimizer 'sequential' does not support fixed_at_zero");
        for (const auto& f : X.features())
            if (f->sign_constraint() != 0)
                throw std::invalid_argument(
                    "optimizer 'sequential' does not support sign "
                    "constraints (monotone features); use optimizer "
                    "'newton' or 'owlqn'");
        for (int gr : o.groups)
            if (gr >= 0)
                throw std::invalid_argument(
                    "group penalty requires optimizer = 'newton'");

        Sequential opt(X, p);
        if (obs) opt.set_observer(std::move(obs));
        opt.run();
        TrainResult tr = opt.result();

        OptimizerResult r;
        static_cast<TrainResult&>(r) = tr;
        r.optimizer        = name();
        r.n_evals          = tr.iterations;
        finalize_optimizer_result(r, X);
        r.unpenalized_loss = X.get_loss();
        r.penalty          = X.get_l1_reg();
        return r;
    }
};

inline std::vector<std::string> available_optimizers() {
    return {"sequential", "owlqn", "newton"};
}

/// Defined in owlqn.hpp — declared here so optimizer.hpp stays
/// backend-agnostic.  Translation units that call make_optimizer("owlqn")
/// must include owlqn.hpp.
std::unique_ptr<Optimizer> make_owlqn_optimizer();

/// Defined in newton.hpp — same pattern as make_owlqn_optimizer().
std::unique_ptr<Optimizer> make_newton_optimizer();

inline std::unique_ptr<Optimizer> make_optimizer(const std::string& name) {
    if (name == "sequential")
        return std::unique_ptr<Optimizer>(new SequentialOptimizer());
    if (name == "owlqn")
        return make_owlqn_optimizer();
    if (name == "newton")
        return make_newton_optimizer();
    std::string avail;
    for (const auto& n : available_optimizers()) {
        if (!avail.empty()) avail += ", ";
        avail += n;
    }
    throw std::invalid_argument(
        "make_optimizer: unknown optimizer '" + name +
        "' (available: " + avail + ")");
}

} // namespace maxent

#endif // MAXENT_OPTIMIZER_HPP
