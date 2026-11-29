/*
 * Unit test for maxent::Sequential with linear + quadratic features
 * (Phase D — richer feature set parity).
 *
 * Rebuilds the asymmetric fixture used by test_sequential.cpp (10×10
 * grid, 10 occurrences clustered in rows 6..9 / cols 7..9) but now with
 * 4 features in the Runner.java feature-construction order:
 *
 *   0: bio1          (LinearFeature,   scaled)
 *   1: bio1^2        (QuadraticFeature)
 *   2: bio2          (LinearFeature)
 *   3: bio2^2        (QuadraticFeature)
 *
 * Runs maxent::Sequential for 500 iterations with convergence suppressed
 * and asserts that the per-iteration trajectory matches the real Java
 * Sequential optimizer (density.MaxentRefRunner.runTrajectoryFlatLQ) to
 * within 1e-6 ||Δλ||∞ at every checkpoint in
 *   {1, 2, 3, 5, 10, 20, 50, 100, 200, 500}.
 *
 * Java-side regularization: autoSetBeta applies beta_lqp uniformly to
 * both linear and quadratic when product=false (density/Runner.java:
 * 2260-2263 schedule {0,10,17,30,100} → {1.3,0.8,0.5,0.25,0.05}).
 * For n=10 samples this yields beta_lqp = 0.8.  On the C++ side
 * sample_deviation = beta_multiplier * std/sqrt(n), so we drive
 * Sequential with beta_multiplier = 0.8 to mirror Java exactly.
 *
 * Expected trajectory below is the committed Phase D golden
 *   maxentcppCompTest/inst/extdata/golden/asym/trajectory_java_lq.csv
 * embedded inline so this test runs without any filesystem dependency.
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
    double lam0;   // bio1
    double lam1;   // bio1^2
    double lam2;   // bio2
    double lam3;   // bio2^2
};

// Committed Phase D golden: inst/extdata/golden/asym/trajectory_java_lq.csv.
constexpr std::array<Checkpoint, 10> kJavaGolden{{
    {  1, 4.5421182033281940, 4.6042914838480070,
         0.0000000000000000, 0.0000000000000000,
         0.0000000000000000, 0.14854864986374924},
    {  2, 4.4821067643752470, 4.6027068726461810,
         0.0000000000000000, 0.14408268085256518,
         0.0000000000000000, 0.14854864986374924},
    {  3, 4.4247504414752160, 4.5998290427816150,
         0.0000000000000000, 0.28483882065064636,
         0.0000000000000000, 0.14854864986374924},
    {  5, 4.3158369946915425, 4.5903933898033730,
         0.0000000000000000, 0.41998919999591570,
         0.0000000000000000, 0.28834962567349490},
    { 10, 4.0820758340185614, 4.5483808348650310,
         0.0000000000000000, 0.79734457419518620,
         0.0000000000000000, 0.54702488440259380},
    { 20, 3.2325401364872697, 3.1735804811921800,
         0.18406863965575018, 3.8763474799751347,
         0.19189022115372770, 2.4854448484169174},
    { 50, 3.1617709439417760, 3.1469676964979194,
         1.6527633458811182, 2.6166075278309027,
         4.4453724246267360, 0.0000000000000000},
    {100, 3.1197924344039323, 3.1197924344050634,
         6.0624645573901740, 0.0000000000000000,
         4.1317372609637160, 0.0000000000000000},
    {200, 3.1197924344039314, 3.1197924344039296,
         6.0624645574787560, 0.0000000000000000,
         4.1317372608782830, 0.0000000000000000},
    {500, 3.1197924344039314, 3.1197924344039296,
         6.0624645574787560, 0.0000000000000000,
         4.1317372608782830, 0.0000000000000000},
}};

} // namespace

int main() {
    auto sv0 = make_prescaled(&bio1_at);
    auto sv1 = make_prescaled(&bio2_at);

    // Same 10 occurrences as test_sequential.cpp (rows 6..9, cols 7..9).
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

    // Feature order matches Runner.java:2177-2180 when quadratic=true:
    //   for each continuous variable: linear, then quadratic.
    auto lf0  = std::make_shared<maxent::LinearFeature>   (sv0, "bio1",   0.0, 1.0);
    auto sqf0 = std::make_shared<maxent::QuadraticFeature>(sv0, "bio1^2", 0.0, 1.0);
    auto lf1  = std::make_shared<maxent::LinearFeature>   (sv1, "bio2",   0.0, 1.0);
    auto sqf1 = std::make_shared<maxent::QuadraticFeature>(sv1, "bio2^2", 0.0, 1.0);
    std::vector<std::shared_ptr<maxent::Feature>> feats{lf0, sqf0, lf1, sqf1};

    maxent::FeaturedSpace X(kRows * kCols, sample_idx, feats);
    maxent::SequentialParams params;
    params.max_iter                 = 500;
    // beta_lqp for n=10 with quadratic=true (density/Runner.java:2260-2263).
    // Exactly 0.8 because n=10 is a breakpoint of {0,10,17,30,100} → {1.3,0.8,0.5,0.25,0.05}.
    params.beta_multiplier          = 0.8;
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

    constexpr double kTolLambda  = 1e-6;
    constexpr double kTolLoss    = 1e-6;
    constexpr double kTolEntropy = 1e-6;

    int failures = 0;
    double worst_lam = 0.0;
    for (std::size_t i = 0; i < snaps.size(); ++i) {
        const auto& got = snaps[i];
        const auto& exp = kJavaGolden[i];
        if (got.lambdas.size() != 4) {
            std::fprintf(stderr, "FAIL: expected 4 lambdas, got %zu\n",
                         got.lambdas.size());
            return 1;
        }
        double dl0 = std::abs(got.lambdas[0] - exp.lam0);
        double dl1 = std::abs(got.lambdas[1] - exp.lam1);
        double dl2 = std::abs(got.lambdas[2] - exp.lam2);
        double dl3 = std::abs(got.lambdas[3] - exp.lam3);
        double dl  = std::max(std::max(dl0, dl1), std::max(dl2, dl3));
        double dloss = std::abs(got.loss    - exp.loss);
        double dent  = std::abs(got.entropy - exp.entropy);
        worst_lam = std::max(worst_lam, dl);
        if (dl > kTolLambda || dloss > kTolLoss || dent > kTolEntropy) {
            std::fprintf(stderr,
                "FAIL iter=%d: Δλ=(%.3e, %.3e, %.3e, %.3e) "
                "Δλ_max=%.3e Δloss=%.3e Δentropy=%.3e\n",
                exp.iter, dl0, dl1, dl2, dl3, dl, dloss, dent);
            ++failures;
        }
    }
    std::fprintf(stdout,
        "test_sequential_lq: asym fixture (L+Q, 4 features), 10 checkpoints, "
        "worst ||Δλ||∞=%.3e (target ≤ %.0e)\n", worst_lam, kTolLambda);
    return failures == 0 ? 0 : 1;
}
