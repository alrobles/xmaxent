// Smooth hinge, I-spline, and sign-constraint tests (ROADMAP §3a).
#include "maxent/feature.hpp"
#include "maxent/featured_space.hpp"
#include "maxent/optimizer.hpp"
#include "maxent/owlqn.hpp"
#include "maxent/newton.hpp"
#include "maxent/maxent_objective.hpp"
#include "maxent/background_provider.hpp"
#include "maxent/caching_background_provider.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <cstdio>
#include <memory>
#include <map>
#include <vector>
using namespace maxent;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}

static std::shared_ptr<std::vector<double>> ramp(int n, double lo, double hi) {
    auto v = std::make_shared<std::vector<double>>(n);
    for (int i = 0; i < n; ++i) (*v)[i] = lo + (hi - lo) * i / (n - 1);
    return v;
}

// --- small LQP fixture for the group-lasso tests --------------------------
static constexpr int kNO = 300;
static std::vector<int> sample_indices_opt() {
    std::vector<int> v(30);
    for (int i = 0; i < 30; ++i) v[i] = i;
    return v;
}
static std::vector<std::shared_ptr<Feature>> make_lqp_opt() {
    auto x1 = ramp(kNO, 0.0, 10.0);
    auto x2 = ramp(kNO, -5.0, 5.0);
    return {
        std::make_shared<LinearFeature>(x1, "v1", 0.0, 10.0),
        std::make_shared<QuadraticFeature>(x1, "v1^2", 0.0, 10.0),
        std::make_shared<LinearFeature>(x2, "v2", -5.0, 5.0),
        std::make_shared<QuadraticFeature>(x2, "v2^2", -5.0, 5.0),
        std::make_shared<ProductFeature>(x1, x2, "v1*v2",
                                         0.0, 10.0, -5.0, 5.0),
    };
}



int main() {
    // a. smooth hinge vs HingeFeature outside window + C1/C2 edges
    {
        const int n = 2001; double vmin = 0, vmax = 10;
        auto vals = ramp(n, vmin, vmax);
        double k = 5.0, h = 0.5;
        SmoothHingeFeature sf(vals, "sh", k, h, vmin, vmax, false);
        HingeFeature       hf(vals, "h",  k, vmax, false);
        SmoothHingeFeature sr(vals, "sr", k, h, vmin, vmax, true);
        HingeFeature       hr(vals, "h2", vmin, k, true);
        for (int i = 0; i < n; ++i) {
            double x = (*vals)[i];
            check(sf.eval(i) >= 0 && sf.eval(i) <= 1, "sh range");
            if (x <= k - h - 1e-9 || x >= k + h + 1e-9)
                check(std::abs(sf.eval(i) - hf.eval(i)) < 1e-12,
                      "sh == hinge outside window");
            if (x <= k - h - 1e-9 || x >= k + h + 1e-9)
                check(std::abs(sr.eval(i) - hr.eval(i)) < 1e-12,
                      "rev sh == hinge outside window");
        }
        // C1 at k±h via one-sided FD
        double fd_h = 1e-7 * (vmax - vmin);
        auto fH = [&](double x){ return SmoothHingeFeature::H(x, k, h); };
        for (double edge : {k - h, k + h}) {
            double dL = (fH(edge) - fH(edge - fd_h)) / fd_h;
            double dR = (fH(edge + fd_h) - fH(edge)) / fd_h;
            check(std::abs(dL - dR) < 1e-5, "sh C1 at edge");
            double c2 = std::abs(fH(edge + fd_h) - 2*fH(edge) + fH(edge - fd_h)) / (fd_h*fd_h);
            check(c2 < 1e3, "sh C2 finite");
        }
        bool threw = false;
        try { SmoothHingeFeature bad(vals, "x", k, 5.5, vmin, vmax, false); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "sh throws when h too large");
    }

    // b. B-spline partition of unity on 1001 points incl. endpoints
    {
        std::vector<double> interior{2.5, 5.0, 7.5};
        auto bs = BSplineBasis::make(4, 0.0, 10.0, interior);
        const int nb = bs.nbasis();
        std::vector<double> out(nb);
        for (int i = 0; i <= 1000; ++i) {
            double x = 10.0 * i / 1000.0;
            bs.eval(x, out.data());
            double s = 0; bool neg = false;
            for (double v : out) { s += v; if (v < -1e-15) neg = true; }
            check(std::abs(s - 1.0) < 1e-12, "bspline partition of unity");
            check(!neg, "bspline nonnegative");
        }
    }

    // c. I-splines: nondecreasing, I(vmin)=0, I(vmax)=1, count = K + 3
    {
        const int K = 5;
        std::vector<double> interior;
        for (int m = 1; m <= K; ++m) interior.push_back(10.0 * m / (K + 1));
        auto ib = ISplineBasis::make(3, 0.0, 10.0, interior);
        check(ib.nbasis() == K + 4, "ispline count K+d+1");
        const int nb = ib.nbasis();
        std::vector<double> out(nb);
        for (int j = 0; j < nb; ++j) {
            check(std::abs(ib.eval_one(0.0, j)) < 1e-12, "I(vmin)=0");
            check(std::abs(ib.eval_one(10.0, j) - 1.0) < 1e-12, "I(vmax)=1");
            double prev = -1;
            for (int i = 0; i <= 200; ++i) {
                double x = 10.0 * i / 200.0, v = ib.eval_one(x, j);
                check(v >= prev - 1e-12, "ispline nondecreasing");
                prev = v;
            }
        }
    }

    // d. sign constraints: true response decreasing, monotone "increasing"
    //    must keep all lambdas >= 0 (newton) and monotone curve.
    {
        const int n = 400, nocc = 60;
        auto x = ramp(n, 0, 10);
        auto d = ramp(n, 0, 10);            // decreasing env
        for (auto& v : *d) v = 10 - v;      // presences at low d end
        std::vector<int> idx(nocc);
        for (int i = 0; i < nocc; ++i) idx[i] = i;   // lowest-x indices
        std::vector<std::pair<std::string,std::vector<double>>> data{
            {"d", *d}};
        FeatureConfig cfg;
        cfg.linear = cfg.quadratic = cfg.product = cfg.threshold =
            cfg.hinge = cfg.smooth_hinge = false;
        cfg.ispline = true; cfg.n_isplines = 5;
        cfg.monotone = {1};   // force increasing
        auto feats_u = FeatureGenerator::generate(data, cfg);
        std::vector<std::shared_ptr<Feature>> feats;
        for (auto& f : feats_u) feats.emplace_back(std::move(f));
        FeaturedSpace X(n, idx, feats);
        OptimizerOptions o; o.max_iter = 200; o.gradient_tolerance = 1e-8;
        auto r = make_optimizer("newton")->minimize(X, o);
        bool allpos = true;
        for (double l : r.lambdas) if (l < -1e-10) allpos = false;
        check(allpos, "mono incr: all lambdas >= 0");
        check(r.converged, "mono incr: newton converged");
        // fitted curve nondecreasing in d; data vector d = 10 - x
        // decreases along the index, so lp is nonincreasing in i.
        double prev = 1e300;
        for (int i = 0; i < n; ++i) {
            double lp = 0;
            for (size_t j = 0; j < feats.size(); ++j)
                lp += feats[j]->lambda() * feats[j]->eval(i);
            check(lp <= prev + 1e-9, "mono incr: lp nondecreasing in x");
            prev = lp;
        }
        // owlqn also honors constraints — on FRESH feature objects: sharing
        // the newton-fitted features would start owlqn at the solution and
        // never exercise the constraint handling.
        auto feats2_u = FeatureGenerator::generate(data, cfg);
        std::vector<std::shared_ptr<Feature>> feats2;
        for (auto& f : feats2_u) feats2.emplace_back(std::move(f));
        FeaturedSpace X2(n, idx, feats2);
        auto r2 = make_optimizer("owlqn")->minimize(X2, o);
        bool allpos2 = true;
        for (double l : r2.lambdas) if (l < -1e-10) allpos2 = false;
        check(allpos2, "mono incr: owlqn lambdas >= 0");
        check(std::abs(r.loss - r2.loss) < 1e-4, "mono: newton==owlqn obj");
        // sequential throws
        bool threw = false;
        try { FeaturedSpace X3(n, idx, feats);
              make_optimizer("sequential")->minimize(X3, o); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "sequential throws on sign constraint");
    }

    // d2. OWL-QN sign persistence: the data OPPOSES the constraint while a
    //     second, unconstrained variable keeps the iteration running past
    //     step 1.  Regression test for the pseudo-gradient being recomputed
    //     without the sign vector from iteration 2 onward (monotone fits
    //     returned lambdas of the forbidden sign).
    for (int dir : {1, -1}) {
        const int n = 400, nocc = 60;
        auto x = ramp(n, 0, 10);
        auto dvec = ramp(n, 0, 10);
        for (auto& v : *dvec) v = 10 - v;   // d = 10 - x
        // dir = +1: presences at low d (decreasing truth) + increasing
        //           constraint.  dir = -1: presences at high d + decreasing.
        std::vector<int> idx(nocc);
        for (int i = 0; i < nocc; ++i)
            idx[i] = (dir > 0) ? (n - 1 - i) : i;
        std::vector<std::pair<std::string,std::vector<double>>> data{
            {"d", *dvec}, {"s", *x}};        // s: free variable with signal
        FeatureConfig cfg;
        cfg.linear = true;
        cfg.ispline = true; cfg.n_isplines = 5;
        cfg.monotone = {dir, 0};             // constrain d, leave s free
        OptimizerOptions o; o.max_iter = 300; o.gradient_tolerance = 1e-8;

        auto run = [&](const char* opt) {
            auto fu = FeatureGenerator::generate(data, cfg);
            std::vector<std::shared_ptr<Feature>> feats;
            for (auto& f : fu) feats.emplace_back(std::move(f));
            FeaturedSpace Xs(n, idx, feats);
            auto rr = make_optimizer(opt)->minimize(Xs, o);
            return std::make_pair(rr, feats);
        };
        auto rn = run("newton");
        auto ro = run("owlqn");

        // every sign-constrained coefficient must respect its constraint
        bool ok_n = true, ok_o = true;
        for (size_t j = 0; j < rn.first.lambdas.size(); ++j) {
            const int sc = rn.second[j]->sign_constraint();
            if (sc != 0 && rn.first.lambdas[j] * sc < -1e-10) ok_n = false;
        }
        for (size_t j = 0; j < ro.first.lambdas.size(); ++j) {
            const int sc = ro.second[j]->sign_constraint();
            if (sc != 0 && ro.first.lambdas[j] * sc < -1e-10) ok_o = false;
        }
        check(ok_n, dir > 0 ? "d2 incr: newton respects constraint"
                            : "d2 decr: newton respects constraint");
        check(ok_o, dir > 0 ? "d2 incr: owlqn respects constraint"
                            : "d2 decr: owlqn respects constraint");

        // the space must be left at the returned iterate: feature lambdas
        // on the space equal r.lambdas (guards the failed-line-search
        // restore branch as well as normal termination).
        bool synced = true;
        for (size_t j = 0; j < ro.first.lambdas.size(); ++j)
            if (std::abs(ro.second[j]->lambda() - ro.first.lambdas[j]) > 1e-12)
                synced = false;
        check(synced, dir > 0 ? "d2 incr: owlqn space/lambdas consistent"
                              : "d2 decr: owlqn space/lambdas consistent");
    }

    // =========================================================================
    // g. B-spline / natural-spline values vs R splines::bs / splines::ns
    //    (x = 0,2,4,6,8,10; knots 1.67..8.33; degree 3; intercept = FALSE).
    // =========================================================================
    {
        std::vector<double> interior{10.0/6, 20.0/6, 30.0/6, 40.0/6, 50.0/6};
        auto bs = BSplineBasis::make(4, 0.0, 10.0, interior);
        const double bs_ref[48] = {
            0,
                             0,
                             0,
                             0,
                             0,
                             0,
                             0,
                             0,
            0.12800000000000003,
            0.58799999999999986,
            0.28266666666666662,
            0.0013333333333333324,
                             0,
                             0,
                             0,
                             0,
                             0,
            0.036000000000000011,
            0.53866666666666674,
            0.41466666666666657,
            0.010666666666666659,
                             0,
                             0,
                             0,
                             0,
                             0,
            0.010666666666666678,
            0.41466666666666674,
            0.53866666666666663,
            0.03599999999999999,
                             0,
                             0,
                             0,
                             0,
                             0,
            0.0013333333333333398,
            0.28266666666666673,
            0.58799999999999986,
            0.12799999999999989,
                             0,
                             0,                  0,                  0,                  0,                  0,                  0,                  0,                  1
        };
        std::vector<double> out(bs.nbasis());
        bool ok = true;
        for (int r = 0; r < 6; ++r) {
            bs.eval(2.0 * r, out.data());
            for (int c = 0; c < 8; ++c)
                if (std::abs(out[c + 1] - bs_ref[r * 8 + c]) > 1e-12)
                    ok = false;   // basis col c+1 (intercept dropped)
        }
        check(ok, "g: bspline == splines::bs");

        auto nb = NSplineBasis::make(0.0, 10.0, interior);
        const double ns_ref[36] = {
            0,
                             0,
                             0,
                             0,
                             0,
                             0,
            0.28266666666666662,
            0.0013333333333333324,
                             0,
            -0.15990318499463524,
            0.47970955498390583,
            -0.31980636998927053,
            0.53866666666666674,
            0.41466666666666657,
            0.010666666666666659,
            -0.0091276659510679779,
            0.027382997853203941,
            -0.018255331902135959,
            0.010666666666666678,
            0.41466666666666674,
            0.53866666666666663,
            0.033428571428571419,
            0.0077142857142857083,
            -0.0051428571428571383,
                             0,
            0.0013333333333333398,
            0.28266666666666673,
            0.57342857142857129,
            0.1717142857142856,
            -0.029142857142857137,
                             0,                  0,                  0, -0.14285714285714279, 0.42857142857142844, 0.71428571428571441
        };
        check(nb.nbasis() == 6, "g: nspline count K+1");
        std::vector<double> nout(nb.nbasis());
        ok = true;
        for (int r = 0; r < 6; ++r) {
            nb.eval(2.0 * r, nout.data());
            for (int c = 0; c < 6; ++c)
                if (std::abs(nout[c] - ns_ref[r * 6 + c]) > 1e-10) ok = false;
        }
        check(ok, "g: nspline == splines::ns");
    }

    // =========================================================================
    // h. Group lasso in newton.
    // =========================================================================
    // helper: objective with group penalty
    auto group_obj = [](FeaturedSpace& X, const Eigen::VectorXd& lam,
                        const std::vector<int>& grp) {
        double obj = X.get_loss();
        const auto& feats = X.features();
        std::map<int, double> sq, ssq;
        for (int j = 0; j < (int)lam.size(); ++j) {
            if (grp[j] < 0)
                obj += std::abs(lam[j]) * feats[j]->sample_deviation();
            else
                sq[grp[j]] += lam[j] * lam[j],
                ssq[grp[j]] += feats[j]->sample_deviation()
                              * feats[j]->sample_deviation();
        }
        for (auto& [gg, s] : sq) obj += std::sqrt(ssq[gg]) * std::sqrt(s);
        return obj;
    };

    // h1. singleton groups == lasso (same objective, same lambdas).
    {
        FeaturedSpace X1(kNO, sample_indices_opt(), make_lqp_opt());
        FeaturedSpace X2(kNO, sample_indices_opt(), make_lqp_opt());
        OptimizerOptions o; o.max_iter = 200; o.gradient_tolerance = 1e-9;
        o.beta_multiplier = 1.6;
        auto r1 = make_optimizer("newton")->minimize(X1, o);
        o.groups.assign(X2.num_features(), 0);
        for (int j = 0; j < X2.num_features(); ++j) o.groups[j] = j;
        auto r2 = make_optimizer("newton")->minimize(X2, o);
        double dl = 0.0;
        for (size_t j = 0; j < r1.lambdas.size(); ++j)
            dl = std::max(dl, std::abs(r1.lambdas[j] - r2.lambdas[j]));
        std::fprintf(stderr, "h1: dobj=%.3e dlam=%.3e\n",
                     std::abs(r1.loss - r2.loss), dl);
        check(std::abs(r1.loss - r2.loss) < 1e-10, "h1: singleton = lasso obj");
        check(dl < 1e-8, "h1: singleton = lasso lambda");
    }

    // h2. Group KKT on a 2-var L+Q fixture grouped by variable.
    {
        FeaturedSpace X(kNO, sample_indices_opt(), make_lqp_opt());
        OptimizerOptions o; o.max_iter = 200; o.gradient_tolerance = 1e-10;
        o.beta_multiplier = 1.6;
        const int nf = X.num_features();
        o.groups.assign(nf, -1);
        o.groups[0] = o.groups[1] = 0;   // bio1 linear+quad
        o.groups[2] = o.groups[3] = 1;   // bio2 linear+quad
        // feature 4 (product) ungrouped
        auto r = make_optimizer("newton")->minimize(X, o);
        X.set_sample_expectations(1.6, 0.001);
        MaxentObjective obj(X);
        obj.set_lambdas(Eigen::VectorXd::Map(r.lambdas.data(), nf));
        auto g = obj.gradient();
        const auto& feats = X.features();
        for (int gid : {0, 1}) {
            double nx = 0, w = 0;
            std::vector<int> mem;
            for (int j = 0; j < nf; ++j)
                if (o.groups[j] == gid) {
                    mem.push_back(j); nx += r.lambdas[j]*r.lambdas[j];
                    w += feats[j]->sample_deviation()
                        * feats[j]->sample_deviation();
                }
            nx = std::sqrt(nx); w = std::sqrt(w);
            if (nx > 0) {
                double viol = 0;
                for (int j : mem)
                    viol = std::max(viol,
                        std::abs(g[j] + w * r.lambdas[j] / nx));
                check(viol < 1e-6, "h2: active group KKT");
            } else {
                double ng = 0;
                for (int j : mem) ng += g[j] * g[j];
                check(std::sqrt(ng) <= w * (1 + 1e-6),
                      "h2: zero group KKT");
            }
        }
        std::fprintf(stderr, "h2: lam = %.4f %.4f | %.4f %.4f | %.4f\n",
                     r.lambdas[0], r.lambdas[1], r.lambdas[2],
                     r.lambdas[3], r.lambdas[4]);
        check(r.converged, "h2: grouped newton converged");
        (void)group_obj;
    }

    // h3. throws: owlqn/sequential with groups; sign-constrained grouped.
    {
        FeaturedSpace X(kNO, sample_indices_opt(), make_lqp_opt());
        OptimizerOptions o; o.max_iter = 50;
        o.groups.assign(X.num_features(), 0);
        bool t1 = false, t2 = false, t3 = false;
        try { FeaturedSpace Xo(kNO, sample_indices_opt(), make_lqp_opt());
              make_optimizer("owlqn")->minimize(Xo, o); }
        catch (const std::invalid_argument&) { t1 = true; }
        try { FeaturedSpace Xs(kNO, sample_indices_opt(), make_lqp_opt());
              make_optimizer("sequential")->minimize(Xs, o); }
        catch (const std::invalid_argument&) { t2 = true; }
        check(t1 && t2, "h3: owlqn/sequential throw on groups");
        auto feats = make_lqp_opt();
        feats[0]->set_sign_constraint(1);
        FeaturedSpace Xc(kNO, sample_indices_opt(), feats);
        try { make_optimizer("newton")->minimize(Xc, o); }
        catch (const std::invalid_argument&) { t3 = true; }
        check(t3, "h3: constrained feature in group throws");
    }

    // h4. huge beta zeroes whole groups.
    {
        FeaturedSpace X(kNO, sample_indices_opt(), make_lqp_opt());
        OptimizerOptions o; o.max_iter = 200; o.gradient_tolerance = 1e-9;
        o.beta_multiplier = 1e4;
        o.groups.assign(X.num_features(), -1);
        o.groups[0] = o.groups[1] = 0;
        auto r = make_optimizer("newton")->minimize(X, o);
        check(r.lambdas[0] == 0.0 && r.lambdas[1] == 0.0,
              "h4: whole group exactly zero");
    }

    // h5. Partial working set: a group member that is zero with a tiny
    // gradient stays out of W while its siblings are active.  Exercises the
    // full-space vs working-set index alignment in the group block update.
    {
        const int N = 2000;
        std::vector<double> a(N), b(N), c(N);
        std::vector<int> idx;
        for (int i = 0; i < N; ++i) {
            a[i] = std::sin(0.01 * i);
            b[i] = std::cos(0.013 * i);
            c[i] = std::sin(0.007 * i) * std::cos(0.003 * i);
        }
        for (int i = N - 120; i < N; ++i) idx.push_back(i);
        auto v = [](const std::vector<double>& x) {
            return std::make_shared<std::vector<double>>(x);
        };
        std::vector<std::shared_ptr<Feature>> feats;
        feats.push_back(std::make_shared<LinearFeature>(v(a), "a", -1.0, 1.0));
        feats.push_back(std::make_shared<LinearFeature>(v(b), "b", -1.0, 1.0));
        feats.push_back(std::make_shared<LinearFeature>(v(c), "c", -1.0, 1.0));
        for (auto& f : feats) f->set_var_index(0);
        FeaturedSpace X(N, idx, feats);
        OptimizerOptions o; o.max_iter = 300; o.gradient_tolerance = 1e-10;
        o.beta_multiplier = 1.2;
        o.groups = {0, 0, 0};
        auto r = make_optimizer("newton")->minimize(X, o);
        X.set_sample_expectations(1.2, 0.001);
        MaxentObjective obj(X, {}, o.groups);
        obj.set_lambdas(Eigen::VectorXd::Map(r.lambdas.data(), 3));
        const Eigen::VectorXd g = obj.gradient();
        const double w = obj.group_weight(0);
        const double nx = std::sqrt(r.lambdas[0] * r.lambdas[0] +
                                    r.lambdas[1] * r.lambdas[1] +
                                    r.lambdas[2] * r.lambdas[2]);
        double viol = 0.0;
        for (int j = 0; j < 3; ++j) {
            const double kkt = (nx > 0.0) ? std::abs(g[j] + w * r.lambdas[j] / nx)
                                          : std::max(0.0, std::abs(g[j]) - w);
            viol = std::max(viol, kkt);
        }
        std::fprintf(stderr, "h5: lam = %.4f %.4f %.4f kkt=%.2e conv=%d\n",
                     r.lambdas[0], r.lambdas[1], r.lambdas[2], viol,
                     (int)r.converged);
        check(viol < 1e-6, "h5: group KKT with partial working set");
    }

    // =========================================================================
    // i. hessian_refresh > 1 reproduces the always-refresh solution.
    //    Only the objective is compared: this fixture is degenerate (5
    //    features, 30 samples) so the L1 optimum is not unique and the
    //    lambdas can differ along the flat valley.
    // =========================================================================
    {
        FeaturedSpace X1(kNO, sample_indices_opt(), make_lqp_opt());
        FeaturedSpace X2(kNO, sample_indices_opt(), make_lqp_opt());
        OptimizerOptions o;
        o.max_iter = 200; o.gradient_tolerance = 1e-9; o.beta_multiplier = 1.6;
        auto r1 = make_optimizer("newton")->minimize(X1, o);
        o.hessian_refresh = 3;
        auto r2 = make_optimizer("newton")->minimize(X2, o);
        double dlam = 0.0;
        for (std::size_t j = 0; j < r1.lambdas.size(); ++j)
            dlam = std::max(dlam, std::abs(r1.lambdas[j] - r2.lambdas[j]));
        std::fprintf(stderr, "i: refresh3 dobj=%.3e dlam=%.3e iters=%d/%d\n",
                     std::abs(r1.loss - r2.loss), dlam, r1.iterations,
                     r2.iterations);
        check(std::abs(r1.loss - r2.loss) < 1e-6,
              "i: hessian_refresh=3 matches refresh=1 objective");
        check(r1.converged && r2.converged, "i: hessian_refresh converged");
    }

    // =========================================================================
    // j. Hessian accumulation: serial == OpenMP == naive definition.
    // =========================================================================
    {
        const int N = 8000;
        std::vector<double> v1(N), v2(N), v3(N), v4(N);
        for (int i = 0; i < N; ++i) {
            v1[i] = std::sin(0.01 * i);
            v2[i] = std::cos(0.013 * i);
            v3[i] = std::sin(0.007 * i) * std::cos(0.003 * i);
            v4[i] = std::fmod(0.37 * i, 3.0);
        }
        std::vector<int> idx;
        for (int i = N - 400; i < N; ++i) idx.push_back(i);
        auto vv = [](const std::vector<double>& x) {
            return std::make_shared<std::vector<double>>(x);
        };
        std::vector<std::shared_ptr<Feature>> feats;
        feats.push_back(std::make_shared<LinearFeature>(vv(v1), "a", -1, 1));
        feats.push_back(std::make_shared<LinearFeature>(vv(v2), "b", -1, 1));
        feats.push_back(std::make_shared<LinearFeature>(vv(v3), "c", -1, 1));
        feats.push_back(std::make_shared<LinearFeature>(vv(v4), "d", 0, 3));
        feats.push_back(std::make_shared<QuadraticFeature>(vv(v1), "a2", -1, 1));
        feats.push_back(std::make_shared<QuadraticFeature>(vv(v2), "b2", -1, 1));
        feats.push_back(std::make_shared<ProductFeature>(vv(v1), vv(v2), "ab",
                                                        -1, 1, -1, 1));
        feats.push_back(std::make_shared<HingeFeature>(vv(v3), "c_h",
                                                       0.0, 1.0, false));
        feats.push_back(std::make_shared<HingeFeature>(vv(v4), "d_h",
                                                       1.0, 3.0, false));
        FeaturedSpace X(N, idx, feats);
        X.set_sample_expectations(1.0, 0.001);
        const int n = X.num_features();
        MaxentObjective obj(X);
        Eigen::VectorXd lam(n);
        for (int j = 0; j < n; ++j) lam[j] = 0.08 * std::sin(0.7 * j + 1.0);
        obj.set_lambdas(lam);

        std::vector<int> Widx(static_cast<std::size_t>(n));
        for (int j = 0; j < n; ++j) Widx[static_cast<std::size_t>(j)] = j;
        Eigen::VectorXd fvec(n), mu(n);
        Eigen::MatrixXd G(N, n), H1(n, n), H2(n, n);
        smooth_hessian(X, Widx, n, fvec, G, mu, H1, 1);   // serial
        smooth_hessian(X, Widx, n, fvec, G, mu, H2, 4);   // 4 OpenMP threads
        const double dpar =
            (H1.topLeftCorner(n, n) - H2.topLeftCorner(n, n))
                .cwiseAbs().maxCoeff();
        // naive reference: H = sum_i p_i f_i f_i^T - mu mu^T
        Eigen::MatrixXd Href = Eigen::MatrixXd::Zero(n, n);
        Eigen::VectorXd f(n);
        const double dn = X.get_density_normalizer();
        for (int i = 0; i < N; ++i) {
            const double p = X.get_density(i) / dn;
            if (p == 0.0) continue;
            for (int w = 0; w < n; ++w)
                f[w] = X.features()[static_cast<std::size_t>(w)]->eval(i);
            Href.noalias() += p * (f * f.transpose());
        }
        Href.noalias() -= mu * mu.transpose();
        const double dref = (H1.topLeftCorner(n, n) - Href).cwiseAbs().maxCoeff();
        const double scale = Href.cwiseAbs().maxCoeff();
        std::fprintf(stderr, "j: N=%d J=%d |H|=%.3e serial-vs-omp=%.3e "
                             "serial-vs-naive=%.3e\n",
                     N, n, scale, dpar, dref);
        check(dpar < 1e-10, "j: serial and OpenMP Hessian agree to 1e-10");
        check(dref < 1e-10 * std::max(1.0, scale),
              "j: Hessian matches the naive rank-1 definition");
    }

    // =========================================================================
    // k. Hessian on a streaming-enabled (provider-backed) space: serial ==
    //    OpenMP.  Note a provider-backed space still materialises
    //    feature_matrix(), so this covers the dense accumulation path in the
    //    streaming_eval configuration used by raster training.
    // =========================================================================
    {
        const int N = 600, L = 2;
        Eigen::MatrixXd bg(N, L);
        for (int i = 0; i < N; ++i) {
            bg(i, 0) = std::sin(0.013 * i);
            bg(i, 1) = std::cos(0.009 * i);
        }
        std::vector<int> idx;
        for (int i = N - 60; i < N; ++i) idx.push_back(i);
        auto factory = [](const Eigen::MatrixXd& bgm) {
            const int n = static_cast<int>(bgm.rows());
            auto c0 = std::make_shared<std::vector<double>>(n);
            auto c1 = std::make_shared<std::vector<double>>(n);
            double mn0 = bgm(0, 0), mx0 = mn0, mn1 = bgm(0, 1), mx1 = mn1;
            for (int i = 0; i < n; ++i) {
                (*c0)[i] = bgm(i, 0);
                (*c1)[i] = bgm(i, 1);
                mn0 = std::min(mn0, bgm(i, 0));
                mx0 = std::max(mx0, bgm(i, 0));
                mn1 = std::min(mn1, bgm(i, 1));
                mx1 = std::max(mx1, bgm(i, 1));
            }
            std::vector<std::shared_ptr<Feature>> fs;
            auto f0 = std::make_shared<LinearFeature>(c0, "a", mn0, mx0);
            auto f1 = std::make_shared<LinearFeature>(c1, "b", mn1, mx1);
            auto f2 = std::make_shared<QuadraticFeature>(c0, "a2", mn0, mx0);
            auto f3 = std::make_shared<ProductFeature>(c0, c1, "ab",
                                                       mn0, mx0, mn1, mx1);
            f0->set_var_index(0);
            f1->set_var_index(1);
            f2->set_var_index(0);
            f3->set_var_index(0);
            f3->set_var_index2(1);
            fs = {f0, f1, f2, f3};
            return fs;
        };
        auto prov = std::make_unique<DenseMatrixBackgroundProvider>(bg);
        auto caching =
            std::make_unique<CachingBackgroundProvider>(std::move(prov));
        FeaturedSpace X(std::move(caching), idx, factory);
        X.set_streaming_eval(true);
        X.set_sample_expectations(1.0, 0.001);
        const int n = X.num_features();
        MaxentObjective obj(X);
        Eigen::VectorXd lam(n);
        for (int j = 0; j < n; ++j) lam[j] = 0.1 * std::cos(0.9 * j);
        obj.set_lambdas(lam);
        std::vector<int> Widx(static_cast<std::size_t>(n));
        for (int j = 0; j < n; ++j) Widx[static_cast<std::size_t>(j)] = j;
        Eigen::VectorXd fvec(n), mu(n);
        Eigen::MatrixXd G(N, n), H1(n, n), H2(n, n);
        smooth_hessian(X, Widx, n, fvec, G, mu, H1, 1);   // serial
        smooth_hessian(X, Widx, n, fvec, G, mu, H2, 4);   // 4 OpenMP threads
        const double dstr =
            (H1.topLeftCorner(n, n) - H2.topLeftCorner(n, n))
                .cwiseAbs().maxCoeff();
        std::fprintf(stderr, "k: streaming-eval J=%d serial-vs-omp=%.3e\n",
                     n, dstr);
        check(dstr < 1e-10,
              "k: streaming_eval serial and OpenMP Hessian agree");
    }

    if (failures == 0) std::fprintf(stderr, "PASS\n");
    return failures ? 1 : 0;
}
