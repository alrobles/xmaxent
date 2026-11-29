/*
 * Unit test for maxent::Sequential with linear + fixed-set threshold
 * features (Phase D.2b-threshold — fixed-breakpoint ThresholdFeature
 * parity, see maxentcpp/docs + PR body).
 *
 * 8-feature fixture over the asymmetric 10x10 raster stack
 * (same bio1 / bio2 prescaled layouts and same 10 occurrence points
 * as test_sequential_lq.cpp / test_sequential_lqp.cpp):
 *
 *   0: bio1                        (LinearFeature,    prescaled)
 *   1: (0.78 < bio1)               (ThresholdFeature on prescaled bio1)
 *   2: (0.85 < bio1)
 *   3: (0.92 < bio1)
 *   4: bio2                        (LinearFeature,    prescaled)
 *   5: (0.80 < bio2)               (ThresholdFeature on prescaled bio2)
 *   6: (0.88 < bio2)
 *   7: (0.95 < bio2)
 *
 * Threshold positions are hand-picked strictly inside the sample range
 * so every indicator has a non-degenerate Y/N split across the 10
 * occurrences.  This avoids Java's setSampleExpectations BINARY special
 * case (sampleExpectation==1 → 1/(2m), not min_deviation) that C++
 * maxent::Sequential does not implement — keeping samples mixed lets
 * the 1e-6 parity bar pass on the default set_sample_expectations
 * path.  Positions also never coincide with any prescaled sample value
 * (so Java strict ">" and C++ ">=" agree pair-wise — see
 * density/ThresholdFeature.java:38 vs maxentcpp/feature.hpp:389).
 *
 * Regularization: a single scalar beta_multiplier = 0.1 is applied
 * uniformly to all 8 features, matching the Phase D.2b Java oracle
 * runTrajectoryFlatLT(..., 0.1, ...) in MaxentRefRunner. At the default
 * 1.0 multiplier, the uniform-beta regularization pins every lambda at
 * zero on this small fixture, making the parity test trivial. 0.1
 * exercises deltaLossBound / newtonStep / searchAlpha on non-zero
 * threshold-feature lambdas while staying well inside the 1e-6 bar.
 *
 * Reference golden:
 *   maxentcppCompTest/inst/extdata/golden/trajectory_java_lt.csv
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
    double lam[8];
};

// Committed Phase D.2b-threshold golden:
//   maxentcppCompTest/inst/extdata/golden/trajectory_java_lt.csv
constexpr std::array<Checkpoint, 10> kJavaGolden{{
    {  1, 4.5614386324035240, 4.6049327910869575,
       { 0.0, 0.065947577727122900, 0.0, 0.0,
         0.0, 0.0, 0.0, 0.0 }},
    {  2, 4.5190498718790940, 4.6042090034274710,
       { 0.0, 0.13057620389970330, 0.0, 0.0,
         0.0, 0.0, 0.0, 0.0 }},
    {  3, 4.4779804859254170, 4.6029831318709280,
       { 0.0, 0.19391225754883215, 0.0, 0.0,
         0.0, 0.0, 0.0, 0.0 }},
    {  5, 4.3997041396233210, 4.5989743045401720,
       { 0.0, 0.31680953604960177, 0.0, 0.0,
         0.0, 0.0, 0.0, 0.0 }},
    { 10, 4.2253881484207710, 4.5795388862639080,
       { 0.0, 0.60318026430939600, 0.0, 0.0,
         0.0, 0.0, 0.0, 0.0 }},
    { 20, 3.4172099695065500, 4.1027000409811050,
       { 0.0, 1.6079128158623320, 0.0, 0.0,
         0.0, 0.80591682945622840, 0.0, 0.0 }},
    { 50, 2.9493983421020390, 3.0372275963780140,
       { 3.3711968319086300, 1.3081980925715555, 0.0, -0.083549762543800400,
         2.5473965149387980, 1.1409568506819523, -0.49957039466151054, 0.0 }},
    {100, 2.7563314918419826, 2.8152852711943632,
       { 9.2015183322205640, 0.0, 0.26702191497092204, -0.83436469382004500,
         9.9374603135382320, 0.24639390877577440, -1.5438951280830098, -0.31123551742925040 }},
    {200, 2.7488648689283800, 2.7492673836357495,
       { 9.7527452263130800, 0.0, 0.26382260105562720, -0.86893179578224760,
         12.788456339479980, 0.0, -1.7234178226846857, -0.65705307125583460 }},
    {500, 2.7488647382359988, 2.7488647680692204,
       { 9.7567588899348610, 0.0, 0.26407066747286073, -0.86982152747728380,
         12.798419439237160, 0.0, -1.7246129690194503, -0.65782628286151970 }},
}};

} // namespace

int main() {
    auto sv0 = make_prescaled(&bio1_at);
    auto sv1 = make_prescaled(&bio2_at);

    // Same 10 occurrences as Phase D.1 / D.2 (rows 6..9, cols 7..9).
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

    // Feature order: per-variable L then 3 thresholds (matches
    // MaxentRefRunner.runTrajectoryFlatLT).
    auto lf0 = std::make_shared<maxent::LinearFeature>(sv0, "bio1", 0.0, 1.0);
    auto tf00 = std::make_shared<maxent::ThresholdFeature>(sv0, "(0.78<bio1)", 0.78);
    auto tf01 = std::make_shared<maxent::ThresholdFeature>(sv0, "(0.85<bio1)", 0.85);
    auto tf02 = std::make_shared<maxent::ThresholdFeature>(sv0, "(0.92<bio1)", 0.92);
    auto lf1 = std::make_shared<maxent::LinearFeature>(sv1, "bio2", 0.0, 1.0);
    auto tf10 = std::make_shared<maxent::ThresholdFeature>(sv1, "(0.80<bio2)", 0.80);
    auto tf11 = std::make_shared<maxent::ThresholdFeature>(sv1, "(0.88<bio2)", 0.88);
    auto tf12 = std::make_shared<maxent::ThresholdFeature>(sv1, "(0.95<bio2)", 0.95);
    std::vector<std::shared_ptr<maxent::Feature>> feats{
        lf0, tf00, tf01, tf02,
        lf1, tf10, tf11, tf12
    };

    maxent::FeaturedSpace X(kRows * kCols, sample_idx, feats);
    maxent::SequentialParams params;
    params.max_iter                 = 500;
    // Uniform beta_multiplier = 0.1 mirrors Java oracle
    // runTrajectoryFlatLT(..., 0.1, ...). At 1.0 the LT parity test is
    // trivial (all lambdas pinned at 0 by regularization).
    params.beta_multiplier          = 0.1;
    params.convergence_threshold    = 0.0;
    params.disable_convergence_test = true;

    maxent::Sequential opt(X, params);
    std::vector<maxent::SequentialSnapshot> snaps;
    std::size_t cp_idx = 0;
    opt.set_observer([&](const maxent::SequentialSnapshot& s) {
        if (std::getenv("DBG_LT")) {
            std::fprintf(stderr, "[CPP] it=%d loss=%.10f lam=[",
                         s.iteration, s.loss);
            for (double l : s.lambdas) std::fprintf(stderr, " %.8e", l);
            std::fprintf(stderr, " ]\n");
        }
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

    constexpr double kTolLambda  = 1e-6;
    constexpr double kTolLoss    = 1e-6;
    constexpr double kTolEntropy = 1e-6;

    int failures = 0;
    double worst_lam = 0.0;
    for (std::size_t i = 0; i < snaps.size(); ++i) {
        const auto& got = snaps[i];
        const auto& exp = kJavaGolden[i];
        if (got.lambdas.size() != 8) {
            std::fprintf(stderr, "FAIL: expected 8 lambdas, got %zu\n",
                         got.lambdas.size());
            return 1;
        }
        double dl = 0.0;
        for (int k = 0; k < 8; ++k)
            dl = std::max(dl, std::abs(got.lambdas[k] - exp.lam[k]));
        double dloss = std::abs(got.loss    - exp.loss);
        double dent  = std::abs(got.entropy - exp.entropy);
        worst_lam = std::max(worst_lam, dl);
        if (dl > kTolLambda || dloss > kTolLoss || dent > kTolEntropy) {
            std::fprintf(stderr,
                "FAIL iter=%d: Δλ_max=%.3e Δloss=%.3e Δentropy=%.3e\n",
                exp.iter, dl, dloss, dent);
            std::fprintf(stderr,
                "  cpp:  [% .6e % .6e % .6e % .6e % .6e % .6e % .6e % .6e]\n",
                got.lambdas[0], got.lambdas[1], got.lambdas[2], got.lambdas[3],
                got.lambdas[4], got.lambdas[5], got.lambdas[6], got.lambdas[7]);
            std::fprintf(stderr,
                "  java: [% .6e % .6e % .6e % .6e % .6e % .6e % .6e % .6e]\n",
                exp.lam[0], exp.lam[1], exp.lam[2], exp.lam[3],
                exp.lam[4], exp.lam[5], exp.lam[6], exp.lam[7]);
            ++failures;
        }
    }
    std::fprintf(stdout,
        "test_sequential_lt: asym fixture (L+T, 8 features), 10 checkpoints, "
        "worst ||Δλ||∞=%.3e (target ≤ %.0e)\n", worst_lam, kTolLambda);
    return failures == 0 ? 0 : 1;
}
