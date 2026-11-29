/*
 * Unit test for the pluggable optimizer interface (optimizer.hpp /
 * owlqn.hpp / maxent_objective.hpp).
 *
 * Coverage:
 *   a. make_optimizer("sequential") is bit-identical to running
 *      maxent::Sequential directly on a fresh identical FeaturedSpace.
 *   b. MaxentObjective::gradient() matches central finite differences of
 *      loss() (h = 1e-6) at a random non-zero lambda vector.
 *   c. OWL-QN vs Sequential on the LQP and LH (hinge) fixtures: objective
 *      within 1e-4 of a tight Sequential run and OWL-QN KKT residual < 1e-4.
 *   d. make_optimizer("bogus") throws std::invalid_argument.
 *   e. OWL-QN with streaming_eval enabled matches the dense OWL-QN result:
 *      ~1e-10 in objective and <1e-8 relative error in the fitted
 *      distribution weights (raw lambdas are not identifiable — see the
 *      check's comment).
 *
 * Fixtures mirror test_sequential_lq/lqp/lh.cpp: 10x10 raster, bio1/bio2
 * raw ranges, same 10 occurrence points.
 */

#include "maxent/featured_space.hpp"
#include "maxent/feature.hpp"
#include "maxent/sequential.hpp"
#include "maxent/maxent_objective.hpp"
#include "maxent/optimizer.hpp"
#include "maxent/owlqn.hpp"
#include "maxent/newton.hpp"
#include "maxent/likelihood.hpp"
#include "maxent/background_provider.hpp"
#include "maxent/caching_background_provider.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

namespace {

constexpr int kRows = 10;
constexpr int kCols = 10;
constexpr int kN    = kRows * kCols;

double bio1_at(int row, int col) { return 10.0 + col + 2.0 * row; }
double bio2_at(int row, int col) { return 100.0 + 50.0 * col + 10.0 * row; }

std::vector<int> sample_indices() {
    return {
        6 * kCols + 8, 7 * kCols + 7, 7 * kCols + 8, 7 * kCols + 9,
        8 * kCols + 7, 8 * kCols + 8, 8 * kCols + 9, 9 * kCols + 7,
        9 * kCols + 8, 9 * kCols + 9,
    };
}

std::shared_ptr<std::vector<double>> make_prescaled(double(*raw_at)(int, int)) {
    auto out = std::make_shared<std::vector<double>>(kN);
    double mn = raw_at(0, 0), mx = mn;
    for (int r = 0; r < kRows; ++r)
        for (int c = 0; c < kCols; ++c) {
            double v = raw_at(r, c);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    double sc = (mx == mn) ? 1.0 : (mx - mn);
    for (int r = 0; r < kRows; ++r)
        for (int c = 0; c < kCols; ++c)
            (*out)[r * kCols + c] = (raw_at(r, c) - mn) / sc;
    return out;
}

// --- linear-only fixture (2 features) --------------------------------------
std::vector<std::shared_ptr<maxent::Feature>> make_linear_features() {
    auto sv0 = make_prescaled(&bio1_at);
    auto sv1 = make_prescaled(&bio2_at);
    return {
        std::make_shared<maxent::LinearFeature>(sv0, "bio1", 0.0, 1.0),
        std::make_shared<maxent::LinearFeature>(sv1, "bio2", 0.0, 1.0),
    };
}

// --- LQP fixture (5 features), mirrors test_sequential_lqp.cpp -------------
std::vector<std::shared_ptr<maxent::Feature>> make_lqp_features() {
    auto sv0 = make_prescaled(&bio1_at);
    auto sv1 = make_prescaled(&bio2_at);
    return {
        std::make_shared<maxent::LinearFeature>   (sv0, "bio1",      0.0, 1.0),
        std::make_shared<maxent::QuadraticFeature>(sv0, "bio1^2",    0.0, 1.0),
        std::make_shared<maxent::LinearFeature>   (sv1, "bio2",      0.0, 1.0),
        std::make_shared<maxent::QuadraticFeature>(sv1, "bio2^2",    0.0, 1.0),
        std::make_shared<maxent::ProductFeature>  (sv0, sv1, "bio1*bio2",
                                                 0.0, 1.0, 0.0, 1.0),
    };
}

// --- LH fixture (10 features), mirrors test_sequential_lh.cpp --------------
std::vector<std::shared_ptr<maxent::Feature>> make_lh_features() {
    auto sv0 = make_prescaled(&bio1_at);
    auto sv1 = make_prescaled(&bio2_at);
    return {
        std::make_shared<maxent::LinearFeature>(sv0, "bio1",          0.0, 1.0),
        std::make_shared<maxent::HingeFeature> (sv0, "h:b1:0.2-1.0",  0.2, 1.0, false),
        std::make_shared<maxent::HingeFeature> (sv0, "h:b1:0.5-1.0",  0.5, 1.0, false),
        std::make_shared<maxent::HingeFeature> (sv0, "h:b1:0.0-0.5r", 0.0, 0.5, true),
        std::make_shared<maxent::HingeFeature> (sv0, "h:b1:0.0-0.8r", 0.0, 0.8, true),
        std::make_shared<maxent::LinearFeature>(sv1, "bio2",          0.0, 1.0),
        std::make_shared<maxent::HingeFeature> (sv1, "h:b2:0.17-1.0", 0.17, 1.0, false),
        std::make_shared<maxent::HingeFeature> (sv1, "h:b2:0.53-1.0", 0.53, 1.0, false),
        std::make_shared<maxent::HingeFeature> (sv1, "h:b2:0.0-0.47r",0.0, 0.47, true),
        std::make_shared<maxent::HingeFeature> (sv1, "h:b2:0.0-0.77r",0.0, 0.77, true),
    };
}

// --- streaming LQP fixture --------------------------------------------------
Eigen::MatrixXd build_background() {
    Eigen::MatrixXd bg(kN, 2);
    for (int r = 0; r < kRows; ++r)
        for (int c = 0; c < kCols; ++c) {
            bg(r * kCols + c, 0) = bio1_at(r, c);
            bg(r * kCols + c, 1) = bio2_at(r, c);
        }
    return bg;
}

std::vector<std::shared_ptr<maxent::Feature>>
lqp_feature_factory(const Eigen::MatrixXd& bg) {
    const int n = static_cast<int>(bg.rows());
    auto make_raw = [&](int col, double& mn, double& mx) {
        auto v = std::make_shared<std::vector<double>>(n);
        mn = bg(0, col); mx = mn;
        for (int i = 0; i < n; ++i) {
            double x = bg(i, col);
            (*v)[i] = x;
            if (x < mn) mn = x;
            if (x > mx) mx = x;
        }
        return v;
    };
    double mn0, mx0, mn1, mx1;
    auto v0 = make_raw(0, mn0, mx0);
    auto v1 = make_raw(1, mn1, mx1);
    auto lf0  = std::make_shared<maxent::LinearFeature>   (v0, "bio1",   mn0, mx0);
    auto sqf0 = std::make_shared<maxent::QuadraticFeature>(v0, "bio1^2", mn0, mx0);
    auto lf1  = std::make_shared<maxent::LinearFeature>   (v1, "bio2",   mn1, mx1);
    auto sqf1 = std::make_shared<maxent::QuadraticFeature>(v1, "bio2^2", mn1, mx1);
    auto pf01 = std::make_shared<maxent::ProductFeature>(
        v0, v1, "bio1*bio2", mn0, mx0, mn1, mx1);
    lf0 ->set_var_index(0);
    sqf0->set_var_index(0);
    lf1 ->set_var_index(1);
    sqf1->set_var_index(1);
    pf01->set_var_index(0);
    pf01->set_var_index2(1);
    return {lf0, sqf0, lf1, sqf1, pf01};
}

int failures = 0;
void check(bool cond, const char* msg) {
    if (!cond) { std::fprintf(stderr, "FAIL: %s\n", msg); ++failures; }
}

// KKT residual of the L1-regularised objective at the lambdas stored in X.
// λ_j != 0 → |g_j + β_j·sign(λ_j)| ; λ_j == 0 → max(0, |g_j| − β_j).
double kkt_residual(maxent::FeaturedSpace& X) {
    maxent::MaxentObjective obj(X);
    obj.set_lambdas(obj.lambdas());          // refresh expectations
    const Eigen::VectorXd g  = obj.gradient();
    const Eigen::VectorXd b  = obj.l1_weights();
    const Eigen::VectorXd lam = obj.lambdas();
    double worst = 0.0;
    for (int j = 0; j < lam.size(); ++j) {
        double r;
        if (lam[j] != 0.0)
            r = std::abs(g[j] + b[j] * ((lam[j] > 0.0) ? 1.0 : -1.0));
        else
            r = std::max(0.0, std::abs(g[j]) - b[j]);
        if (r > worst) worst = r;
    }
    return worst;
}

double objective_at(maxent::FeaturedSpace& X) {
    maxent::MaxentObjective obj(X);
    obj.set_lambdas(obj.lambdas());
    return obj.objective();
}

} // namespace

int main() {
    // =========================================================================
    // a. "sequential" backend == direct Sequential, bit-identical.
    // =========================================================================
    {
        maxent::FeaturedSpace X1(kN, sample_indices(), make_linear_features());
        maxent::SequentialParams p;
        p.max_iter              = 500;
        p.beta_multiplier       = 0.5;
        maxent::Sequential direct(X1, p);
        direct.run();
        maxent::TrainResult tr = direct.result();

        maxent::FeaturedSpace X2(kN, sample_indices(), make_linear_features());
        maxent::OptimizerOptions o;
        o.max_iter        = 500;
        o.beta_multiplier = 0.5;
        auto opt = maxent::make_optimizer("sequential");
        maxent::OptimizerResult r = opt->minimize(X2, o);

        check(tr.lambdas.size() == r.lambdas.size(), "a: size mismatch");
        for (std::size_t j = 0; j < tr.lambdas.size(); ++j)
            check(tr.lambdas[j] == r.lambdas[j], "a: lambda not bit-identical");
        check(tr.loss == r.loss, "a: loss not identical");
        check(r.optimizer == "sequential", "a: optimizer name");
        check(r.n_evals == r.iterations, "a: n_evals");
        check(std::abs(r.loss - (r.unpenalized_loss + r.penalty)) < 1e-12,
              "a: loss != unpenalized + penalty");
    }

    // =========================================================================
    // b. gradient() vs central finite differences of loss().
    // =========================================================================
    {
        maxent::FeaturedSpace X(kN, sample_indices(), make_lqp_features());
        X.set_sample_expectations(1.6, 0.001);
        maxent::MaxentObjective obj(X);

        std::mt19937 rng(42);
        std::uniform_real_distribution<double> u(-0.5, 0.5);
        Eigen::VectorXd lam(obj.dim());
        for (int j = 0; j < obj.dim(); ++j) lam[j] = u(rng);
        obj.set_lambdas(lam);
        const Eigen::VectorXd g = obj.gradient();

        const double h = 1e-6;
        double max_err = 0.0;
        for (int j = 0; j < obj.dim(); ++j) {
            Eigen::VectorXd lp = lam, lm = lam;
            lp[j] += h; lm[j] -= h;
            obj.set_lambdas(lp);
            const double fp = obj.loss();
            obj.set_lambdas(lm);
            const double fm = obj.loss();
            const double fd = (fp - fm) / (2.0 * h);
            max_err = std::max(max_err, std::abs(fd - g[j]));
        }
        std::fprintf(stderr, "b: max |fd - grad| = %.3e\n", max_err);
        check(max_err < 1e-5, "b: gradient vs finite differences");
    }

    // =========================================================================
    // c. OWL-QN vs tight Sequential on LQP and LH fixtures.
    // =========================================================================
    struct FixtureCase {
        const char* name;
        std::vector<std::shared_ptr<maxent::Feature>> (*factory)();
        double beta_multiplier;
    };
    const FixtureCase cases[] = {
        { "LQP", &make_lqp_features, 1.6 },
        { "LH",  &make_lh_features,  0.1 },
    };
    for (const auto& fc : cases) {
        // Sequential, tight
        maxent::FeaturedSpace Xs(kN, sample_indices(), fc.factory());
        maxent::OptimizerOptions os;
        os.max_iter                 = 5000;
        os.convergence              = 1e-12;
        os.beta_multiplier          = fc.beta_multiplier;
        auto seq = maxent::make_optimizer("sequential");
        const maxent::OptimizerResult rs = seq->minimize(Xs, os);
        const double seq_obj = objective_at(Xs);

        // OWL-QN
        maxent::FeaturedSpace Xo(kN, sample_indices(), fc.factory());
        maxent::OptimizerOptions oo;
        oo.max_iter           = 2000;
        oo.gradient_tolerance = 1e-8;
        oo.convergence        = 1e-15;   // rely on gradient tol; keep f-test tight
        oo.beta_multiplier    = fc.beta_multiplier;
        auto ow = maxent::make_optimizer("owlqn");
        const maxent::OptimizerResult ro = ow->minimize(Xo, oo);

        const double kkt = kkt_residual(Xo);
        std::fprintf(stderr,
            "c[%s]: seq_obj=%.12f owlqn_obj=%.12f diff=%.3e kkt=%.3e "
            "owlqn iters=%d evals=%d converged=%d\n",
            fc.name, seq_obj, ro.loss, ro.loss - seq_obj, kkt,
            ro.iterations, ro.n_evals, (int) ro.converged);

        check(ro.loss <= seq_obj + 1e-6,
              "c: owlqn objective not <= sequential + 1e-6");
        check(std::abs(ro.loss - seq_obj) < 1e-4,
              "c: |owlqn - seq| >= 1e-4");
        check(kkt < 1e-4, "c: owlqn KKT residual >= 1e-4");
        check(ro.optimizer == "owlqn", "c: optimizer name");
        check(ro.n_evals > 0, "c: n_evals");
        check(std::abs(ro.loss - (ro.unpenalized_loss + ro.penalty)) < 1e-12,
              "c: loss != unpenalized + penalty");
    }

    // =========================================================================
    // c2. Newton backend vs tight Sequential on LQP and LH fixtures.
    // =========================================================================
    for (const auto& fc : cases) {
        maxent::FeaturedSpace Xs(kN, sample_indices(), fc.factory());
        maxent::OptimizerOptions os;
        os.max_iter        = 5000;
        os.convergence     = 1e-12;
        os.beta_multiplier = fc.beta_multiplier;
        auto seq = maxent::make_optimizer("sequential");
        const maxent::OptimizerResult rs = seq->minimize(Xs, os);
        const double seq_obj = objective_at(Xs);

        maxent::FeaturedSpace Xn(kN, sample_indices(), fc.factory());
        maxent::OptimizerOptions on;
        on.max_iter           = 50;
        on.gradient_tolerance = 1e-9;
        on.beta_multiplier    = fc.beta_multiplier;
        on.convergence        = 1e-15;
        auto nw = maxent::make_optimizer("newton");
        const maxent::OptimizerResult rn = nw->minimize(Xn, on);

        const double kkt = kkt_residual(Xn);
        std::fprintf(stderr,
            "c2[%s]: seq_obj=%.12f newton_obj=%.12f diff=%.3e kkt=%.3e "
            "iters=%d sweeps=%d evals=%d converged=%d\n",
            fc.name, seq_obj, rn.loss, rn.loss - seq_obj, kkt,
            rn.iterations, rn.inner_iterations, rn.n_evals,
            (int) rn.converged);

        check(rn.loss <= seq_obj + 1e-8, "c2: newton not <= seq + 1e-8");
        check(std::abs(rn.loss - seq_obj) < 1e-6, "c2: |newton - seq| >= 1e-6");
        check(kkt < 1e-6, "c2: newton KKT >= 1e-6");
        check(rn.iterations <= 50, "c2: newton used > 50 outer iterations");
        check(rn.converged, "c2: newton did not converge");
        check(rn.inner_iterations > 0, "c2: inner_iterations not counted");
    }

    // =========================================================================
    // c3. Hessian of the smooth loss (the formula newton uses) vs central
    //     finite differences of gradient().
    // =========================================================================
    {
        maxent::FeaturedSpace X(kN, sample_indices(), make_lqp_features());
        X.set_sample_expectations(1.6, 0.001);
        maxent::MaxentObjective obj(X);

        std::mt19937 rng(7);
        std::uniform_real_distribution<double> u(-0.5, 0.5);
        Eigen::VectorXd lam(obj.dim());
        for (int j = 0; j < obj.dim(); ++j) lam[j] = u(rng);
        obj.set_lambdas(lam);

        // H = Fᵀdiag(p)F − μμᵀ (same formula as newton.hpp)
        const auto& F = X.feature_matrix();
        const auto& dvec = X.density_vector();
        const double dn = X.get_density_normalizer();
        const int n = obj.dim();
        const auto& feats = X.features();
        Eigen::VectorXd mu(n);
        for (int j = 0; j < n; ++j) mu[j] = feats[j]->expectation();
        Eigen::VectorXd p = dvec / dn;
        Eigen::MatrixXd H = F.transpose() * (p.asDiagonal() * F)
                          - mu * mu.transpose();

        const double h = 1e-6;
        double max_err = 0.0;
        for (int j = 0; j < n; ++j) {
            Eigen::VectorXd lp = lam, lm = lam;
            lp[j] += h; lm[j] -= h;
            obj.set_lambdas(lp);
            const Eigen::VectorXd gp = obj.gradient();
            obj.set_lambdas(lm);
            const Eigen::VectorXd gm = obj.gradient();
            for (int jj = 0; jj < n; ++jj) {
                const double fd = (gp[jj] - gm[jj]) / (2.0 * h);
                max_err = std::max(max_err, std::abs(fd - H(jj, j)));
            }
        }
        std::fprintf(stderr, "c3: max |fd(g) - H| = %.3e\n", max_err);
        check(max_err < 1e-5, "c3: Hessian vs finite-diff gradient");
    }

    // =========================================================================
    // c4. Working-set solve matches the full-set solve (hinge fixture).
    //     newton_working_set=false bypasses working-set shrinking.
    // =========================================================================
    {
        maxent::OptimizerOptions o;
        o.max_iter           = 50;
        o.gradient_tolerance = 1e-9;
        o.beta_multiplier    = 0.1;
        o.convergence        = 1e-15;

        maxent::FeaturedSpace Xw(kN, sample_indices(), make_lh_features());
        const maxent::OptimizerResult rw =
            maxent::make_optimizer("newton")->minimize(Xw, o);

        maxent::FeaturedSpace Xf(kN, sample_indices(), make_lh_features());
        maxent::OptimizerOptions o_full = o;
        o_full.newton_working_set = false;
        const maxent::OptimizerResult rf =
            maxent::make_optimizer("newton")->minimize(Xf, o_full);

        std::fprintf(stderr,
            "c4: ws f=%.12f full f=%.12f diff=%.3e iters=%d/%d\n",
            rw.loss, rf.loss, rw.loss - rf.loss, rw.iterations, rf.iterations);
        check(std::abs(rw.loss - rf.loss) < 1e-10,
              "c4: working-set vs full-set objective");
    }

    // =========================================================================
    // e2. Newton streaming_eval == dense (objective < 1e-10, lambdas < 1e-8).
    // =========================================================================
    {
        maxent::OptimizerOptions o;
        o.max_iter           = 50;
        o.gradient_tolerance = 1e-10;
        o.beta_multiplier    = 1.6;
        o.convergence        = 0.0;
        o.disable_convergence_test = true;

        maxent::FeaturedSpace Xd(kN, sample_indices(), make_lqp_features());
        auto nw = maxent::make_optimizer("newton");
        const maxent::OptimizerResult rd = nw->minimize(Xd, o);

        Eigen::MatrixXd bg = build_background();
        auto dense_prov =
            std::make_unique<maxent::DenseMatrixBackgroundProvider>(bg);
        auto caching = std::make_unique<maxent::CachingBackgroundProvider>(
            std::move(dense_prov));
        maxent::FeaturedSpace Xstr(std::move(caching), sample_indices(),
                                   &lqp_feature_factory);
        Xstr.set_streaming_eval(true);
        auto nw2 = maxent::make_optimizer("newton");
        const maxent::OptimizerResult rstr = nw2->minimize(Xstr, o);

        double max_dl = 0.0;
        for (std::size_t j = 0; j < rd.lambdas.size(); ++j)
            max_dl = std::max(max_dl,
                              std::abs(rd.lambdas[j] - rstr.lambdas[j]));
        std::fprintf(stderr,
            "e2: dense f=%.12f str f=%.12f max|dl|=%.3e iters=%d/%d\n",
            rd.loss, rstr.loss, max_dl, rd.iterations, rstr.iterations);
        check(std::abs(rd.loss - rstr.loss) < 1e-10,
              "e2: newton streaming vs dense objective");
        check(max_dl < 1e-8, "e2: newton streaming vs dense lambdas");
    }

    // =========================================================================
    // d. make_optimizer("bogus") throws std::invalid_argument.
    // =========================================================================
    {
        bool threw = false;
        try {
            maxent::make_optimizer("bogus");
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "d: bogus optimizer did not throw invalid_argument");
    }

    // =========================================================================
    // e. OWL-QN streaming_eval == dense: same objective (~1e-10) and same
    //    fitted distribution (relative weight error < 1e-8).
    //    Raw-lambda equality is NOT asserted: the smooth Hessian is
    //    near-singular (roughly a third of its eigenvalues are ~0), so the
    //    penalised optimum is not identifiable along the null directions and
    //    dense vs streaming reduction orders legitimately land on different
    //    lambda vectors that fit the same distribution (see CI failure on
    //    PR #2).  The lambda gap is printed for information only.
    // =========================================================================
    {
        maxent::OptimizerOptions o;
        o.max_iter           = 500;
        o.gradient_tolerance = 1e-9;
        o.beta_multiplier    = 1.6;
        o.convergence        = 0.0;
        o.disable_convergence_test = false;

        // dense
        maxent::FeaturedSpace Xd(kN, sample_indices(), make_lqp_features());
        // Dense fixture for streaming parity must use RAW values + raw min/max
        // so eval() matches eval_from_env() — build via the same factory.
        auto ow = maxent::make_optimizer("owlqn");
        const maxent::OptimizerResult rd = ow->minimize(Xd, o);

        // streaming
        Eigen::MatrixXd bg = build_background();
        auto dense_prov =
            std::make_unique<maxent::DenseMatrixBackgroundProvider>(bg);
        auto caching = std::make_unique<maxent::CachingBackgroundProvider>(
            std::move(dense_prov));
        maxent::FeaturedSpace Xstr(std::move(caching), sample_indices(),
                                   &lqp_feature_factory);
        Xstr.set_streaming_eval(true);
        auto ow2 = maxent::make_optimizer("owlqn");
        const maxent::OptimizerResult rstr = ow2->minimize(Xstr, o);

        check(rd.lambdas.size() == rstr.lambdas.size(), "e: size mismatch");
        std::fprintf(stderr, "e: dense iters=%d evals=%d | str iters=%d evals=%d\n",
                     rd.iterations, rd.n_evals, rstr.iterations, rstr.n_evals);
        double max_dl = 0.0;
        for (std::size_t j = 0; j < rd.lambdas.size(); ++j)
            max_dl = std::max(max_dl, std::abs(rd.lambdas[j] - rstr.lambdas[j]));
        const auto& wd  = Xd.get_weights();
        const auto& wst = Xstr.get_weights();
        double max_wd = 0.0, max_dw = 0.0;
        for (std::size_t i = 0; i < wd.size(); ++i) {
            max_wd = std::max(max_wd, std::abs(wd[i]));
            max_dw = std::max(max_dw, std::abs(wd[i] - wst[i]));
        }
        std::fprintf(stderr, "e: max|d_lambda|=%.3e (info) dloss=%.3e "
                     "max_w=%.3e max|dw|=%.3e\n",
                     max_dl, std::abs(rd.loss - rstr.loss), max_wd, max_dw);
        check(std::abs(rd.loss - rstr.loss) < 1e-10, "e: streaming vs dense loss");
        check(max_dw / max_wd < 1e-8, "e: streaming vs dense weights");
    }

    // =========================================================================
    // f. Likelihood machinery (ROADMAP §2).
    // =========================================================================
    // f1. log_likelihood() == sum(log(w[sample_indices])), dense, no bias.
    {
        maxent::FeaturedSpace X(kN, sample_indices(), make_lqp_features());
        X.set_sample_expectations(1.6, 0.001);
        auto w = X.get_weights();
        double ll = 0.0;
        for (int k : sample_indices()) ll += std::log(w[static_cast<size_t>(k)]);
        check(std::abs(X.log_likelihood() - ll) < 1e-12,
              "f1: log_likelihood vs get_weights");
        check(X.log_likelihood() == X.log_likelihood(),
              "f1: log_likelihood finite");
    }
    // f1b. same, with bias weights.
    {
        std::vector<double> bw(kN, 1.0);
        for (int i = 0; i < kN; ++i) bw[i] = 1.0 + 0.5 * (i % 3);
        maxent::FeaturedSpace X(kN, sample_indices(), make_lqp_features(), bw);
        X.set_sample_expectations(1.6, 0.001);
        auto w = X.get_weights();
        double ll = 0.0;
        for (int k : sample_indices()) ll += std::log(w[static_cast<size_t>(k)]);
        check(std::abs(X.log_likelihood() - ll) < 1e-12,
              "f1b: log_likelihood with bias");
    }
    // f2. beta=0 ⇒ all sample_deviation == 0.
    {
        maxent::FeaturedSpace X(kN, sample_indices(), make_lqp_features());
        X.set_sample_expectations(0.0, 0.001);
        bool allz = true;
        for (const auto& f : X.features())
            if (f->sample_deviation() != 0.0) allz = false;
        check(allz, "f2: beta=0 zeroes sample_deviation");
    }
    // f3. refit on LQ 2-var fixture: |g_A| < 1e-8, lambda_j == 0 for j !in A.
    {
        maxent::FeaturedSpace X(kN, sample_indices(), make_lqp_features());
        maxent::OptimizerOptions o;
        o.max_iter = 200; o.gradient_tolerance = 1e-9; o.beta_multiplier = 1.6;
        maxent::make_optimizer("newton")->minimize(X, o);
        maxent::RefitResult rr = maxent::refit_unpenalized(X, o);
        maxent::MaxentObjective obj(X);
        obj.set_lambdas(obj.lambdas());
        auto g = obj.gradient();
        double gmax = 0.0;
        for (int j : rr.active)
            gmax = std::max(gmax, std::abs(g[j]));
        bool zeros_ok = true;
        const auto& feats = X.features();
        for (int j = 0; j < X.num_features(); ++j)
            if (std::find(rr.active.begin(), rr.active.end(), j) == rr.active.end()
                && feats[j]->lambda() != 0.0) zeros_ok = false;
        std::fprintf(stderr, "f3: rank=%d/%zu gmax=%.3e zeros_ok=%d conv=%d\n",
                     rr.rank, rr.active.size(), gmax, (int)zeros_ok,
                     (int)rr.fit.converged);
        check(gmax < 1e-8, "f3: gradient on active set");
        check(zeros_ok, "f3: inactive lambdas exactly 0");
    }
    // f4. fixed_at_zero honored by newton and owlqn; sequential throws.
    {
        maxent::FeaturedSpace Xn(kN, sample_indices(), make_lqp_features());
        maxent::OptimizerOptions o;
        o.max_iter = 50; o.gradient_tolerance = 1e-9; o.beta_multiplier = 1.6;
        o.fixed_at_zero.assign(
            static_cast<size_t>(Xn.num_features()), true);
        o.fixed_at_zero[0] = false;
        const maxent::OptimizerResult rn =
            maxent::make_optimizer("newton")->minimize(Xn, o);
        int nz = 0;
        for (double v : rn.lambdas) if (v != 0.0) ++nz;
        check(nz == 1, "f4: newton honors fixed_at_zero");
        maxent::FeaturedSpace Xo(kN, sample_indices(), make_lqp_features());
        const maxent::OptimizerResult ro =
            maxent::make_optimizer("owlqn")->minimize(Xo, o);
        int nz2 = 0;
        for (double v : ro.lambdas) if (v != 0.0) ++nz2;
        check(nz2 == 1, "f4: owlqn honors fixed_at_zero");
        bool threw = false;
        try {
            maxent::FeaturedSpace Xs(kN, sample_indices(), make_lqp_features());
            maxent::make_optimizer("sequential")->minimize(Xs, o);
        } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "f4: sequential throws on fixed_at_zero");
        check(rn.df == 1 && rn.nobs == (int)sample_indices().size() &&
              std::abs(rn.loglik - Xn.log_likelihood()) < 1e-12,
              "f4: finalize fills loglik/nobs/df");
    }
    // f5. fisher_information == n × newton Hessian on A; symmetric PSD.
    {
        maxent::FeaturedSpace X(kN, sample_indices(), make_lqp_features());
        maxent::OptimizerOptions o;
        o.max_iter = 50; o.gradient_tolerance = 1e-9; o.beta_multiplier = 1.6;
        maxent::make_optimizer("newton")->minimize(X, o);
        std::vector<int> act;
        const auto& feats = X.features();
        for (int j = 0; j < X.num_features(); ++j)
            if (feats[j]->lambda() != 0.0) act.push_back(j);
        const int na = (int)act.size();
        const int nf = X.num_features();
        Eigen::MatrixXd H(nf, nf), G(kN, nf);
        Eigen::VectorXd fv(nf), mu(nf);
        maxent::fisher_information(X, act, H, G, fv, mu);
        Eigen::MatrixXd Ha = H.topLeftCorner(na, na);
        // independent n*Cov via smooth_hessian
        Eigen::MatrixXd Hs(nf, nf), Gs(kN, nf);
        Eigen::VectorXd fvs(nf), mus(nf);
        maxent::smooth_hessian(X, act, na, fvs, Gs, mus, Hs);
        Eigen::MatrixXd expect = Hs.topLeftCorner(na, na) * X.num_samples();
        double dmax = (Ha - expect).cwiseAbs().maxCoeff();
        check(dmax < 1e-12 * X.num_samples(), "f5: fisher == n x hessian");
        check((Ha - Ha.transpose()).cwiseAbs().maxCoeff() < 1e-14,
              "f5: fisher symmetric");
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Ha);
        check(es.eigenvalues().minCoeff() > -1e-8,
              "f5: fisher PSD");
    }

    // f6. Separation detection on a separator feature (1 at all presences,
    //     0 at most background): boundary_gap < 1e-6 => suspected.
    {
        const int nb = 200, no = 15;
        std::vector<double> sep(nb + no, 0.0);
        for (int i = nb; i < nb + no; ++i) sep[i] = 1.0;
        auto sv = std::make_shared<std::vector<double>>(sep);
        auto feats = std::vector<std::shared_ptr<maxent::Feature>>{
            std::make_shared<maxent::LinearFeature>(sv, "sep", 0.0, 1.0)};
        std::vector<int> idx(no);
        for (int i = 0; i < no; ++i) idx[i] = nb + i;
        maxent::FeaturedSpace X(nb + no, idx, feats);
        maxent::OptimizerOptions o;
        o.max_iter = 200; o.gradient_tolerance = 1e-9;
        o.beta_multiplier = 0.05;
        maxent::make_optimizer("newton")->minimize(X, o);
        maxent::RefitResult rr = maxent::refit_unpenalized(X, o);
        std::fprintf(stderr,
            "f6: type=%s gap=%.3e dlogw=%.3e lam=%.3f\n",
            rr.separation_type.c_str(), rr.boundary_gap,
            rr.max_dlogw1, rr.fit.lambdas[0]);
        check(rr.separation_type == "coordinate", "f6: coordinate sep");
        check(rr.separation_suspected, "f6: separation flagged");
    }

    // f7. Empty active set: refit on all-zero lambdas returns the
    //     uniform model with df = 0 and does not crash.
    {
        maxent::FeaturedSpace X(kN, sample_indices(), make_lqp_features());
        X.set_sample_expectations(1.0, 0.001);
        maxent::OptimizerOptions o;
        maxent::RefitResult rr = maxent::refit_unpenalized(X, o);
        std::fprintf(stderr,
            "f7: df=%d rank=%d conv=%d ll=%.6f unif=%.6f\n",
            rr.fit.df, rr.rank, (int)rr.fit.converged,
            rr.fit.loglik,
            (double)X.num_samples() * std::log(1.0 / kN));
        check(rr.fit.df == 0 && rr.rank == 0, "f7: empty active df=0");
        check(rr.fit.converged, "f7: empty active converged");
        check(std::abs(rr.fit.loglik -
                       X.num_samples() * std::log(1.0 / kN)) < 1e-10,
              "f7: uniform loglik");
    }

    // f8. Multi-feature separation that is NOT coordinate: background
    //     f1+f2 <= 1, presences all on the f1+f2=1 edge, each presence
    //     interior in each coordinate.
    {
        const int nb = 200, no = 20;
        auto x1 = std::make_shared<std::vector<double>>(nb + no),
             x2 = std::make_shared<std::vector<double>>(nb + no);
        std::mt19937 mt(9);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        for (int i = 0; i < nb; ++i) {
            double a = U(mt); (*x1)[i] = a; (*x2)[i] = (1.0 - a) * U(mt);
        }
        std::vector<int> idx(no);
        for (int i = 0; i < no; ++i) {
            double a = 0.2 + 0.6 * i / (no - 1);
            (*x1)[nb + i] = a; (*x2)[nb + i] = 1.0 - a;
            idx[i] = nb + i;
        }
        auto feats = std::vector<std::shared_ptr<maxent::Feature>>{
            std::make_shared<maxent::LinearFeature>(x1, "f1", 0.0, 1.0),
            std::make_shared<maxent::LinearFeature>(x2, "f2", 0.0, 1.0)};
        maxent::FeaturedSpace X(nb + no, idx, feats);
        // loose first tolerance -> the 1000x-tighter continuation run
        // should still see the log-density move (recession direction).
        maxent::OptimizerOptions o;
        o.max_iter = 300; o.gradient_tolerance = 1e-3;
        o.beta_multiplier = 0.05;
        maxent::make_optimizer("newton")->minimize(X, o);
        maxent::RefitResult rr = maxent::refit_unpenalized(X, o);
        std::fprintf(stderr,
            "f8: type=%s gap=%.3e dlogw=%.3e lam=(%.2f,%.2f)\n",
            rr.separation_type.c_str(), rr.boundary_gap,
            rr.max_dlogw1, rr.fit.lambdas[0], rr.fit.lambdas[1]);
        std::fprintf(stderr, "f8: dlogw1=%.3e dlogw2=%.3e\n",
                     rr.max_dlogw1, rr.max_dlogw2);
        check(rr.separation_suspected, "f8: edge separation flagged");
        check(rr.separation_type != "coordinate",
              "f8: not coordinate (interior per-feature)");
    }
    // f9. Collinearity guard: duplicate linear features on a normal
    //     problem must NOT be flagged (flat lambda directions don't move w).
    {
        const int nb = 200;
        auto x1 = std::make_shared<std::vector<double>>(nb);
        std::mt19937 mt(7);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        for (auto& v : *x1) v = U(mt);
        auto feats = std::vector<std::shared_ptr<maxent::Feature>>{
            std::make_shared<maxent::LinearFeature>(x1, "a", 0.0, 1.0),
            std::make_shared<maxent::LinearFeature>(x1, "b", 0.0, 1.0)};
        std::vector<int> idx(30);
        for (int i = 0; i < 30; ++i) idx[i] = nb - 30 + i;
        maxent::FeaturedSpace X(nb, idx, feats);
        maxent::OptimizerOptions o;
        o.max_iter = 200; o.gradient_tolerance = 1e-9;
        o.beta_multiplier = 0.3;
        maxent::make_optimizer("newton")->minimize(X, o);
        maxent::RefitResult rr = maxent::refit_unpenalized(X, o);
        std::fprintf(stderr, "f9: type=%s dlogw=%.3e rank=%d\n",
                     rr.separation_type.c_str(), rr.max_dlogw1, rr.rank);
        check(rr.separation_type == "none", "f9: collinear not flagged");
        check(rr.max_dlogw1 < 1e-3, "f9: dlogw small");
    }

    if (failures == 0) std::fprintf(stderr, "PASS\n");
    return failures == 0 ? 0 : 1;
}
