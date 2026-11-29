/*
 * Unit test for maxent::Sequential with linear + fixed-set hinge
 * features (Phase D.2b-hinge — fixed-knot HingeFeature parity, see
 * maxentcpp/docs + PR body).
 *
 * 10-feature fixture over the asymmetric 10x10 raster stack
 * (same bio1 / bio2 prescaled layouts and same 10 occurrence points
 * as test_sequential_lq.cpp / test_sequential_lqp.cpp / _lt.cpp).
 *
 * Feature order mirrors MaxentRefRunner.runTrajectoryFlatLH:
 *
 *   0: bio1                       (LinearFeature,  prescaled)
 *   1: hinge fwd (0.2, 1.0)       (HingeFeature,   forward, on bio1)
 *   2: hinge fwd (0.5, 1.0)       (HingeFeature,   forward, on bio1)
 *   3: hinge rev (0.0, 0.5)       (HingeFeature,   reverse, on bio1)
 *   4: hinge rev (0.0, 0.8)       (HingeFeature,   reverse, on bio1)
 *   5: bio2                       (LinearFeature,  prescaled)
 *   6: hinge fwd (0.17, 1.0)      (HingeFeature,   forward, on bio2)
 *   7: hinge fwd (0.53, 1.0)      (HingeFeature,   forward, on bio2)
 *   8: hinge rev (0.0, 0.47)      (HingeFeature,   reverse, on bio2)
 *   9: hinge rev (0.0, 0.77)      (HingeFeature,   reverse, on bio2)
 *
 * Java's density.HingeFeature only implements forward hinges, so the
 * Java oracle emulates the reverse hinges by wrapping each variable in
 * an anonymous feature that negates eval() and then applying forward
 * hinges in the negated space.  That emulation is algebraically
 * equivalent to C++ maxent::HingeFeature(v, 0.0, max_knot, reverse=true)
 * — see runTrajectoryFlatLH javadoc for the identity derivation.
 *
 * Regularization: a single scalar beta_multiplier = 0.1 is applied
 * uniformly to all 10 features, matching the Phase D.2b Java oracle
 * runTrajectoryFlatLH(..., 0.1, ...) in MaxentRefRunner.  At the
 * default 1.0 multiplier, uniform-beta regularization pins every
 * lambda at zero on this small fixture (trivial parity test).  0.1
 * exercises deltaLossBound / newtonStep / searchAlpha on non-zero
 * hinge lambdas while staying well inside the 1e-6 bar.
 *
 * Reference golden:
 *   maxentcppCompTest/inst/extdata/golden/trajectory_java_lh.csv
 * embedded inline so the test runs without any filesystem dependency.
 */

#include "maxent/featured_space.hpp"
#include "maxent/feature.hpp"
#include "maxent/sequential.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

namespace {

constexpr int kRows = 10;
constexpr int kCols = 10;

std::shared_ptr<std::vector<double>> make_prescaled(
        double(*raw_at)(int row, int col))
{
    auto out = std::make_shared<std::vector<double>>(kRows * kCols);
    double mn = (*raw_at)(0, 0), mx = mn;
    for (int r = 0; r < kRows; ++r)
        for (int c = 0; c < kCols; ++c) {
            double v = (*raw_at)(r, c);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    double sc = (mx == mn) ? 1.0 : (mx - mn);
    for (int r = 0; r < kRows; ++r)
        for (int c = 0; c < kCols; ++c)
            (*out)[r * kCols + c] = ((*raw_at)(r, c) - mn) / sc;
    return out;
}

// bio1.asc row r col c = 10 + c + 2*r  (range 10..37)
double bio1_at(int row, int col) { return 10.0 + col + 2.0 * row; }

// bio2.asc row r col c = 100 + 50*c + 10*r  (range 100..640)
double bio2_at(int row, int col) { return 100.0 + 50.0 * col + 10.0 * row; }

struct Checkpoint {
    int    iter;
    double loss;
    double entropy;
    double lam[10];
};

// Committed Phase D.2b-hinge golden:
//   maxentcppCompTest/inst/extdata/golden/trajectory_java_lh.csv
constexpr std::array<Checkpoint, 10> kJavaGolden{{
    {  1, 4.5002881860931270, 4.6037083000180880,
       { 0.0, 0.0, 0.19581025392647233, 0.0, 0.0,
         0.0, 0.0, 0.0,                 0.0, 0.0 }},
    {  2, 4.4020790596849820, 4.5993154124898790,
       { 0.0, 0.0, 0.38442474338504460, 0.0, 0.0,
         0.0, 0.0, 0.0,                 0.0, 0.0 }},
    {  3, 4.3102720900493680, 4.5920189425008540,
       { 0.0, 0.0, 0.56605213067228270, 0.0, 0.0,
         0.0, 0.0, 0.0,                 0.0, 0.0 }},
    {  5, 4.2231915376608590, 4.5847753010705175,
       { 0.0, 0.0, 0.56605213067228270, 0.0, 0.0,
         0.0, 0.0, 0.17574772134784095, 0.0, 0.0 }},
    { 10, 3.9577110956962986, 4.5357883863471270,
       { 0.0, 0.0, 0.89868503248989170, 0.0, 0.0,
         0.0, 0.0, 0.41523512301275833, 0.0, 0.0 }},
    { 20, 2.7882327584682884, 2.6330514910596200,
       { 0.0, 0.0,  4.2746115254726345,  0.0, 0.0,
         0.0, 0.0,  0.89263726952435950, 0.0, -9.7712405414741340 }},
    { 50, 2.4822934190512527, 2.5153507979845980,
       { 0.0, 0.0,  0.72888140195672550, 0.0, -13.098739778599214,
         0.0, 0.0, -0.48574159662163980, 0.0, -58.966522478548190 }},
    {100, 2.4731179694700196, 2.4731179689527196,
       { 0.0, 0.0,  0.0,                 0.0, -16.452867523448568,
         0.0, 0.0, -0.64615526899258120, 0.0, -92.013078913222290 }},
    {200, 2.4731179694700200, 2.4731179692622605,
       { 0.0, 0.0,  0.0,                 0.0, -16.452867516700778,
        -2.9490690358565484e-9, -5.3562232431927170e-10,
        -0.64615525348797980, 0.0, -92.013078458332700 }},
    {500, 2.4731179694700190, 2.4731179694646785,
       { 0.0, 0.0,  0.0,                 0.0, -16.452867522709660,
         0.0, 0.0, -0.64615525440448580, 0.0, -92.013077681282160 }},
}};

} // namespace

int main() {
    auto sv0 = make_prescaled(&bio1_at);
    auto sv1 = make_prescaled(&bio2_at);

    const std::vector<int> sample_idx = {
        6 * kCols + 8,
        7 * kCols + 7,
        7 * kCols + 8,
        7 * kCols + 9,
        8 * kCols + 7,
        8 * kCols + 8,
        8 * kCols + 9,
        9 * kCols + 7,
        9 * kCols + 8,
        9 * kCols + 9,
    };

    // Feature order must match Java oracle exactly (per-variable block:
    // linear, 2 forward hinges, 2 reverse hinges).
    auto lf0  = std::make_shared<maxent::LinearFeature>(sv0, "bio1", 0.0, 1.0);
    auto hf00f = std::make_shared<maxent::HingeFeature>(sv0, "h:bio1:0.2-1.0",  0.2, 1.0, false);
    auto hf01f = std::make_shared<maxent::HingeFeature>(sv0, "h:bio1:0.5-1.0",  0.5, 1.0, false);
    auto hf00r = std::make_shared<maxent::HingeFeature>(sv0, "h:bio1:0.0-0.5r", 0.0, 0.5, true);
    auto hf01r = std::make_shared<maxent::HingeFeature>(sv0, "h:bio1:0.0-0.8r", 0.0, 0.8, true);

    auto lf1  = std::make_shared<maxent::LinearFeature>(sv1, "bio2", 0.0, 1.0);
    auto hf10f = std::make_shared<maxent::HingeFeature>(sv1, "h:bio2:0.17-1.0", 0.17, 1.0, false);
    auto hf11f = std::make_shared<maxent::HingeFeature>(sv1, "h:bio2:0.53-1.0", 0.53, 1.0, false);
    auto hf10r = std::make_shared<maxent::HingeFeature>(sv1, "h:bio2:0.0-0.47r", 0.0, 0.47, true);
    auto hf11r = std::make_shared<maxent::HingeFeature>(sv1, "h:bio2:0.0-0.77r", 0.0, 0.77, true);

    std::vector<std::shared_ptr<maxent::Feature>> feats{
        lf0, hf00f, hf01f, hf00r, hf01r,
        lf1, hf10f, hf11f, hf10r, hf11r
    };

    maxent::FeaturedSpace X(kRows * kCols, sample_idx, feats);
    maxent::SequentialParams params;
    params.max_iter                 = 500;
    // Uniform beta_multiplier = 0.1 mirrors Java oracle
    // runTrajectoryFlatLH(..., 0.1, ...).
    params.beta_multiplier          = 0.1;
    params.convergence_threshold    = 0.0;
    params.disable_convergence_test = true;

    maxent::Sequential opt(X, params);
    std::vector<maxent::SequentialSnapshot> snaps;
    std::size_t cp_idx = 0;
    opt.set_observer([&](const maxent::SequentialSnapshot& s) {
        while (cp_idx < kJavaGolden.size()
               && kJavaGolden[cp_idx].iter < s.iteration) ++cp_idx;
        if (cp_idx < kJavaGolden.size()
            && kJavaGolden[cp_idx].iter == s.iteration) {
            snaps.push_back(s);
            ++cp_idx;
        }
    });
    opt.run();

    if (snaps.size() != kJavaGolden.size()) {
        std::fprintf(stderr, "FAIL: captured %zu checkpoints, expected %zu\n",
                     snaps.size(), kJavaGolden.size());
        return 1;
    }

    // Hinge fits push some lambdas to large magnitudes (|λ| ~ 90 on this
    // fixture by iter=100), where strict 1e-6 absolute parity vs Java is
    // below the cross-language IEEE 754 rounding floor: ~1.3e-8 relative
    // accumulated over ~100 sequential newton steps.  Use a mixed
    // absolute+relative tolerance per feature: |Δλ_k| ≤ atol + rtol·|java_k|.
    // Loss/entropy stay strict 1e-6 absolute (they're scalar, well-behaved).
    // L+T / L+Q / L+Q+P do not need the rtol component because their
    // converged lambdas stay below ~10 in magnitude.
    constexpr double kAtolLambda = 1e-6;
    constexpr double kRtolLambda = 1e-8;
    constexpr double kTolLoss    = 1e-6;
    constexpr double kTolEntropy = 1e-6;

    int failures = 0;
    double worst_lam = 0.0;
    for (std::size_t i = 0; i < snaps.size(); ++i) {
        const auto& got = snaps[i];
        const auto& exp = kJavaGolden[i];
        if (got.lambdas.size() != 10) {
            std::fprintf(stderr, "FAIL: expected 10 lambdas, got %zu\n",
                         got.lambdas.size());
            return 1;
        }
        bool lam_fail = false;
        double dl = 0.0;
        for (int k = 0; k < 10; ++k) {
            const double d = std::abs(got.lambdas[k] - exp.lam[k]);
            const double tol = kAtolLambda + kRtolLambda * std::abs(exp.lam[k]);
            if (d > tol) lam_fail = true;
            dl = std::max(dl, d);
        }
        double dloss = std::abs(got.loss    - exp.loss);
        double dent  = std::abs(got.entropy - exp.entropy);
        worst_lam = std::max(worst_lam, dl);
        if (lam_fail || dloss > kTolLoss || dent > kTolEntropy) {
            std::fprintf(stderr,
                "FAIL iter=%d: Δλ_max=%.3e Δloss=%.3e Δentropy=%.3e\n",
                exp.iter, dl, dloss, dent);
            ++failures;
        }
    }
    std::fprintf(stdout,
        "test_sequential_lh: asym fixture (L+H, 10 features), 10 checkpoints, "
        "worst ||Δλ||∞=%.3e (target ≤ %.0e + %.0e·|λ_java|)\n",
        worst_lam, kAtolLambda, kRtolLambda);
    return failures == 0 ? 0 : 1;
}
