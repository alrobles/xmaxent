/*
 * Unit test for maxent::Sequential with linear + quadratic + product
 * features (Phase D.2 — richer feature set parity, cross-term product).
 *
 * Extends test_sequential_lq.cpp's 4-feature asymmetric fixture with a
 * single bio1*bio2 cross-term ProductFeature, matching Runner.java's
 * product-on feature-construction branch (density/Runner.java:2184-2188):
 *
 *   0: bio1          (LinearFeature,    scaled)
 *   1: bio1^2        (QuadraticFeature)
 *   2: bio2          (LinearFeature)
 *   3: bio2^2        (QuadraticFeature)
 *   4: bio1*bio2     (ProductFeature    of the two ScaledVecs)
 *
 * Runs maxent::Sequential for 500 iterations with convergence suppressed
 * and asserts that the per-iteration trajectory matches the real Java
 * Sequential optimizer (density.MaxentRefRunner.runTrajectoryFlatLQP) to
 * within 1e-6 ||Δλ||∞ at every checkpoint in
 *   {1, 2, 3, 5, 10, 20, 50, 100, 200, 500}.
 *
 * Java-side regularization: with product=true the autoSetBeta schedule
 * becomes (density/Runner.java:2256-2258):
 *   thresholds = {  0,  10,  17,   30,  100 }
 *   betas      = {2.6, 1.6, 0.9, 0.55, 0.05 }
 * and beta_lqp is applied uniformly to linear, quadratic AND product
 * (ProductFeature is not Binary / ThrGenerator / HingeGenerator so it
 * falls through to the beta_lqp branch in Runner.autoSetBeta at
 * density/Runner.java:2291-2299).  For n=10 samples this yields
 * beta_lqp = 1.6 exactly.  On the C++ side sample_deviation =
 * beta_multiplier * std/sqrt(n), so we drive Sequential with
 * beta_multiplier = 1.6 to mirror Java.
 *
 * Expected trajectory below is the committed Phase D.2 golden
 *   maxentcppCompTest/inst/extdata/golden/asym/trajectory_java_lqp.csv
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
    double lam4;   // bio1*bio2
};

// Committed Phase D.2 golden: inst/extdata/golden/asym/trajectory_java_lqp.csv.
constexpr std::array<Checkpoint, 10> kJavaGolden{{
    {  1, 4.5445471190472690, 4.6045625322128485,
         0.0000000000000000, 0.0000000000000000,
         0.0000000000000000, 0.0000000000000000,
         0.14459461252607540},
    {  2, 4.4864626474063850, 4.6027457807404190,
         0.0000000000000000, 0.0000000000000000,
         0.0000000000000000, 0.0000000000000000,
         0.28596487906938910},
    {  3, 4.4308592054085090, 4.5997345788713020,
         0.0000000000000000, 0.0000000000000000,
         0.0000000000000000, 0.0000000000000000,
         0.42413849825412075},
    {  5, 4.3268492682186140, 4.5902214481545150,
         0.0000000000000000, 0.0000000000000000,
         0.0000000000000000, 0.0000000000000000,
         0.69102265006872430},
    { 10, 4.1056844205583840, 4.5477752860752190,
         0.0000000000000000, 0.0000000000000000,
         0.0000000000000000, 0.0000000000000000,
         1.3048083334902638},
    { 20, 3.3687650148865110, 3.3074182965897080,
         0.28714958030781180, 0.0000000000000000,
         0.0000000000000000, 0.0000000000000000,
         5.7652180937050250},
    { 50, 3.3161976479591400, 3.3152035092852740,
         5.6095976837979840, 0.0000000000000000,
         3.4527918072852968, 0.0000000000000000,
         0.0000000000000000},
    {100, 3.3156340906479533, 3.3156340904802220,
         5.3733744303312730, 0.0000000000000000,
         3.6925604260961236, 0.0000000000000000,
         0.0000000000000000},
    {200, 3.3156340906479533, 3.3156340904802220,
         5.3733744303312730, 0.0000000000000000,
         3.6925604260961236, 0.0000000000000000,
         0.0000000000000000},
    {500, 3.3156340906479533, 3.3156340904802220,
         5.3733744303312730, 0.0000000000000000,
         3.6925604260961236, 0.0000000000000000,
         0.0000000000000000},
}};

} // namespace

int main() {
    auto sv0 = make_prescaled(&bio1_at);
    auto sv1 = make_prescaled(&bio2_at);

    // Same 10 occurrences as test_sequential_lq.cpp (rows 6..9, cols 7..9).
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

    // Feature order (per-variable L+Q, then cross-term product appended):
    //   lf0, sqf0, lf1, sqf1, pf01   — matches MaxentRefRunner.runTrajectoryFlatLQP.
    auto lf0  = std::make_shared<maxent::LinearFeature>   (sv0, "bio1",   0.0, 1.0);
    auto sqf0 = std::make_shared<maxent::QuadraticFeature>(sv0, "bio1^2", 0.0, 1.0);
    auto lf1  = std::make_shared<maxent::LinearFeature>   (sv1, "bio2",   0.0, 1.0);
    auto sqf1 = std::make_shared<maxent::QuadraticFeature>(sv1, "bio2^2", 0.0, 1.0);
    // ProductFeature min/max = [0,1] for both operands (pre-scaled).
    auto pf01 = std::make_shared<maxent::ProductFeature>(
        sv0, sv1, "bio1*bio2", 0.0, 1.0, 0.0, 1.0);
    std::vector<std::shared_ptr<maxent::Feature>> feats{lf0, sqf0, lf1, sqf1, pf01};

    maxent::FeaturedSpace X(kRows * kCols, sample_idx, feats);
    maxent::SequentialParams params;
    params.max_iter                 = 500;
    // beta_lqp for n=10 with product=true (density/Runner.java:2256-2258).
    // Exactly 1.6 because n=10 is a breakpoint of {0,10,17,30,100} → {2.6,1.6,0.9,0.55,0.05}.
    params.beta_multiplier          = 1.6;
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
        if (got.lambdas.size() != 5) {
            std::fprintf(stderr, "FAIL: expected 5 lambdas, got %zu\n",
                         got.lambdas.size());
            return 1;
        }
        double dl0 = std::abs(got.lambdas[0] - exp.lam0);
        double dl1 = std::abs(got.lambdas[1] - exp.lam1);
        double dl2 = std::abs(got.lambdas[2] - exp.lam2);
        double dl3 = std::abs(got.lambdas[3] - exp.lam3);
        double dl4 = std::abs(got.lambdas[4] - exp.lam4);
        double dl  = std::max({dl0, dl1, dl2, dl3, dl4});
        double dloss = std::abs(got.loss    - exp.loss);
        double dent  = std::abs(got.entropy - exp.entropy);
        worst_lam = std::max(worst_lam, dl);
        if (dl > kTolLambda || dloss > kTolLoss || dent > kTolEntropy) {
            std::fprintf(stderr,
                "FAIL iter=%d: Δλ=(%.3e, %.3e, %.3e, %.3e, %.3e) "
                "Δλ_max=%.3e Δloss=%.3e Δentropy=%.3e\n",
                exp.iter, dl0, dl1, dl2, dl3, dl4, dl, dloss, dent);
            ++failures;
        }
    }
    std::fprintf(stdout,
        "test_sequential_lqp: asym fixture (L+Q+P, 5 features), 10 checkpoints, "
        "worst ||Δλ||∞=%.3e (target ≤ %.0e)\n", worst_lam, kTolLambda);
    return failures == 0 ? 0 : 1;
}
