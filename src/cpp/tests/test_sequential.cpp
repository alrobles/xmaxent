/*
 * Unit test for maxent::Sequential (Phase C).
 *
 * Rebuilds the exact asymmetric fixture used by the Java oracle in
 *   maxentcppCompTest/inst/extdata/asym/{bio1,bio2}.asc + occurrences.csv
 * (10×10 grid with a linear gradient, 4 occurrences clustered in the
 * bottom-right quadrant), runs maxent::Sequential for 500 iterations with
 * convergence suppressed, and asserts that the per-iteration trajectory
 * matches the real Java Sequential optimizer to within 1e-6 ||Δλ||∞ at
 * every checkpoint in {1, 2, 3, 5, 10, 20, 50, 100, 200, 500}.
 *
 * The expected Java trajectory below is the committed Phase B golden
 *   maxentcppCompTest/inst/extdata/golden/asym/trajectory_java.csv
 * embedded inline so this test runs without any filesystem dependency,
 * which lets it pass on any CI matrix without needing maxentcppCompTest
 * installed alongside maxentcpp.
 */

#include "maxent/featured_space.hpp"
#include "maxent/feature.hpp"
#include "maxent/sequential.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

namespace {

// --- Asymmetric fixture, bio1.asc (10x10) -----------------------------------
// Values match inst/extdata/asym/bio1.asc.  bio1 is a linear gradient
// starting at 10 in the top-left and increasing by 1 per column and by
// 2 per row (so bottom-right cell = 10 + 9 + 18 = 37).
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
    double lam0;
    double lam1;
};

// Committed Phase B golden: inst/extdata/golden/asym/trajectory_java.csv.
constexpr std::array<Checkpoint, 10> kJavaGolden{{
    {  1, 4.5534670404943647, 4.6043911168777019, 0.0000000000000000, 0.14557239069988340},
    {  2, 4.5044834711287370, 4.6021307223743895, 0.0000000000000000, 0.28771862438045490},
    {  3, 4.4580810114815135, 4.5985044305670746, 0.0000000000000000, 0.42652212318552490},
    {  5, 4.3720945694427646, 4.5902747732142490, 0.13045194323897974, 0.56206675272495440},
    { 10, 4.1835670471368118, 4.5581876611341912, 0.50462215463779610, 0.81416830898974410},
    { 20, 3.2037850143863942, 3.4675596532919681, 4.1326468050985640, 4.120385194201846 },
    { 50, 3.1709389711531495, 3.1705613150634631, 5.8805050188416480, 4.014764966097649 },
    {100, 3.1709389280031175, 3.1709389276298126, 5.8795313549995200, 4.01351879751422 },
    {200, 3.1709389280031170, 3.1709389281312537, 5.8795313516019400, 4.013518798047604 },
    {500, 3.1709389280031170, 3.1709389281312537, 5.8795313516019400, 4.013518798047604 },
}};

} // namespace

int main() {
    auto sv0 = make_prescaled(&bio1_at);
    auto sv1 = make_prescaled(&bio2_at);

    // occurrences.csv (asym fixture): species,lon,lat — 10 occurrences
    // clustered in rows 6..9, cols 7..9.  Grid origin: xll=0, yll=0,
    // cell=1.  row = floor((10 - lat)/1), col = floor(lon).
    const std::vector<int> sample_idx = {
        /* 8.5,3.5 */ 6 * kCols + 8,
        /* 7.5,2.5 */ 7 * kCols + 7,
        /* 8.5,2.5 */ 7 * kCols + 8,
        /* 9.5,2.5 */ 7 * kCols + 9,
        /* 7.5,1.5 */ 8 * kCols + 7,
        /* 8.5,1.5 */ 8 * kCols + 8,
        /* 9.5,1.5 */ 8 * kCols + 9,
        /* 7.5,0.5 */ 9 * kCols + 7,
        /* 8.5,0.5 */ 9 * kCols + 8,
        /* 9.5,0.5 */ 9 * kCols + 9,
    };

    auto lf0 = std::make_shared<maxent::LinearFeature>(sv0, "bio1", 0.0, 1.0);
    auto lf1 = std::make_shared<maxent::LinearFeature>(sv1, "bio2", 0.0, 1.0);
    std::vector<std::shared_ptr<maxent::Feature>> feats{lf0, lf1};

    maxent::FeaturedSpace X(kRows * kCols, sample_idx, feats);
    maxent::SequentialParams params;
    params.max_iter                 = 500;
    params.beta_multiplier          = 1.0;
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

    // 1e-6 parity gate from issue #36.  The observed worst-case at the
    // time of landing Phase C is ~5e-9 on the asymmetric fixture; a 1e-6
    // tolerance is the published milestone and leaves ample headroom for
    // platform-dependent FP drift (see the Phase B platform-drift note in
    // maxentcppCompTest/tests/testthat/test-optimizer-trajectory.R).
    constexpr double kTolLambda  = 1e-6;
    constexpr double kTolLoss    = 1e-6;
    constexpr double kTolEntropy = 1e-6;

    int failures = 0;
    double worst_lam = 0.0;
    for (std::size_t i = 0; i < snaps.size(); ++i) {
        const auto& got = snaps[i];
        const auto& exp = kJavaGolden[i];
        double dl0 = std::abs(got.lambdas[0] - exp.lam0);
        double dl1 = std::abs(got.lambdas[1] - exp.lam1);
        double dl  = std::max(dl0, dl1);
        double dloss = std::abs(got.loss    - exp.loss);
        double dent  = std::abs(got.entropy - exp.entropy);
        worst_lam = std::max(worst_lam, dl);
        if (dl > kTolLambda || dloss > kTolLoss || dent > kTolEntropy) {
            std::fprintf(stderr,
                "FAIL iter=%d: Δλ=%.3e  Δloss=%.3e  Δentropy=%.3e\n",
                exp.iter, dl, dloss, dent);
            ++failures;
        }
    }
    std::fprintf(stdout,
        "test_sequential: asym fixture, 10 checkpoints, worst ||Δλ||∞=%.3e "
        "(target ≤ %.0e)\n", worst_lam, kTolLambda);
    return failures == 0 ? 0 : 1;
}
