/*
 * Phase E: Fidelity tests for all feature types.
 *
 * This test verifies that maxent::FeaturedSpace training and prediction
 * produce valid results for all feature types:
 *   - linear + threshold
 *   - linear + hinge (forward + reverse)
 *   - linear + quadratic + product + threshold + hinge (all types)
 *
 * For each configuration, the test checks:
 *   1. Training converges (iterations > 0)
 *   2. Loss is finite and non-increasing from initial
 *   3. Entropy is finite and non-negative
 *   4. Weights sum to ~1.0
 *   5. Predictions are finite and non-negative
 *   6. Lambda write/read round-trip preserves model
 *
 * The asymmetric fixture from test_sequential.cpp is reused:
 *   bio1_raw(r, c) = 10 + c + 2*r  (range 10..37, pre-scaled to [0,1])
 *   bio2_raw(r, c) = 100 + 50*c + 10*r  (range 100..640, pre-scaled to [0,1])
 *   10 occurrences clustered in rows 6..9, cols 7..9.
 */

#include <gtest/gtest.h>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "maxent/feature.hpp"
#include "maxent/featured_space.hpp"

using namespace maxent;

namespace {

constexpr int kRows = 10;
constexpr int kCols = 10;
constexpr int kN    = kRows * kCols;

// bio1_raw(r, c) = 10 + c + 2*r
std::shared_ptr<std::vector<double>> make_bio1() {
    auto out = std::make_shared<std::vector<double>>(kN);
    double mn = 10.0, mx = 10.0 + 9.0 + 18.0; // 37
    for (int r = 0; r < kRows; ++r)
        for (int c = 0; c < kCols; ++c)
            (*out)[r * kCols + c] = (10.0 + c + 2.0 * r - mn) / (mx - mn);
    return out;
}

// bio2_raw(r, c) = 100 + 50*c + 10*r
std::shared_ptr<std::vector<double>> make_bio2() {
    auto out = std::make_shared<std::vector<double>>(kN);
    double mn = 100.0, mx = 100.0 + 450.0 + 90.0; // 640
    for (int r = 0; r < kRows; ++r)
        for (int c = 0; c < kCols; ++c)
            (*out)[r * kCols + c] = (100.0 + 50.0 * c + 10.0 * r - mn) / (mx - mn);
    return out;
}

std::vector<int> make_sample_idx() {
    return {
        6 * kCols + 8,
        7 * kCols + 7, 7 * kCols + 8, 7 * kCols + 9,
        8 * kCols + 7, 8 * kCols + 8, 8 * kCols + 9,
        9 * kCols + 7, 9 * kCols + 8, 9 * kCols + 9,
    };
}

// --- Feature builders -------------------------------------------------------

std::vector<std::shared_ptr<Feature>> make_linear_threshold_features(
        std::shared_ptr<std::vector<double>> sv0,
        std::shared_ptr<std::vector<double>> sv1)
{
    auto lf0 = std::make_shared<LinearFeature>(sv0, "bio1", 0.0, 1.0);
    auto lf1 = std::make_shared<LinearFeature>(sv1, "bio2", 0.0, 1.0);
    // Threshold at midpoint for each variable
    auto tf0 = std::make_shared<ThresholdFeature>(sv0, "bio1'0.5", 0.5);
    auto tf1 = std::make_shared<ThresholdFeature>(sv1, "bio2'0.5", 0.5);
    auto tf2 = std::make_shared<ThresholdFeature>(sv0, "bio1'0.25", 0.25);
    auto tf3 = std::make_shared<ThresholdFeature>(sv1, "bio2'0.75", 0.75);

    lf0->set_var_index(0); lf1->set_var_index(1);
    tf0->set_var_index(0); tf1->set_var_index(1);
    tf2->set_var_index(0); tf3->set_var_index(1);

    return {lf0, lf1, tf0, tf1, tf2, tf3};
}

std::vector<std::shared_ptr<Feature>> make_linear_hinge_features(
        std::shared_ptr<std::vector<double>> sv0,
        std::shared_ptr<std::vector<double>> sv1)
{
    auto lf0  = std::make_shared<LinearFeature>(sv0, "bio1", 0.0, 1.0);
    auto lf1  = std::make_shared<LinearFeature>(sv1, "bio2", 0.0, 1.0);
    // Forward hinges
    auto hf0  = std::make_shared<HingeFeature>(sv0, "bio1_hinge_fwd", 0.2, 0.8, false);
    auto hf1  = std::make_shared<HingeFeature>(sv1, "bio2_hinge_fwd", 0.2, 0.8, false);
    // Reverse hinges
    auto rhf0 = std::make_shared<HingeFeature>(sv0, "bio1_hinge_rev", 0.2, 0.8, true);
    auto rhf1 = std::make_shared<HingeFeature>(sv1, "bio2_hinge_rev", 0.2, 0.8, true);

    lf0->set_var_index(0);  lf1->set_var_index(1);
    hf0->set_var_index(0);  hf1->set_var_index(1);
    rhf0->set_var_index(0); rhf1->set_var_index(1);

    return {lf0, lf1, hf0, hf1, rhf0, rhf1};
}

std::vector<std::shared_ptr<Feature>> make_all_type_features(
        std::shared_ptr<std::vector<double>> sv0,
        std::shared_ptr<std::vector<double>> sv1)
{
    auto lf0  = std::make_shared<LinearFeature>(sv0, "bio1", 0.0, 1.0);
    auto lf1  = std::make_shared<LinearFeature>(sv1, "bio2", 0.0, 1.0);
    auto qf0  = std::make_shared<QuadraticFeature>(sv0, "bio1^2", 0.0, 1.0);
    auto qf1  = std::make_shared<QuadraticFeature>(sv1, "bio2^2", 0.0, 1.0);
    auto pf01 = std::make_shared<ProductFeature>(sv0, sv1, "bio1*bio2", 0.0, 1.0, 0.0, 1.0);
    auto tf0  = std::make_shared<ThresholdFeature>(sv0, "bio1'0.5", 0.5);
    auto tf1  = std::make_shared<ThresholdFeature>(sv1, "bio2'0.5", 0.5);
    auto hf0  = std::make_shared<HingeFeature>(sv0, "bio1_hinge_fwd", 0.2, 0.8, false);
    auto hf1  = std::make_shared<HingeFeature>(sv1, "bio2_hinge_fwd", 0.2, 0.8, false);
    auto rhf0 = std::make_shared<HingeFeature>(sv0, "bio1_hinge_rev", 0.2, 0.8, true);
    auto rhf1 = std::make_shared<HingeFeature>(sv1, "bio2_hinge_rev", 0.2, 0.8, true);

    lf0->set_var_index(0);  lf1->set_var_index(1);
    qf0->set_var_index(0);  qf1->set_var_index(1);
    pf01->set_var_index(0);
    auto pf = std::dynamic_pointer_cast<ProductFeature>(pf01);
    if (pf) pf->set_var_index2(1);
    tf0->set_var_index(0);  tf1->set_var_index(1);
    hf0->set_var_index(0);  hf1->set_var_index(1);
    rhf0->set_var_index(0); rhf1->set_var_index(1);

    return {lf0, lf1, qf0, qf1, pf01, tf0, tf1, hf0, hf1, rhf0, rhf1};
}

} // namespace

// ===========================================================================
// Linear + Threshold training
// ===========================================================================

TEST(FidelityAllFeaturesTest, LinearThresholdTrainingConverges) {
    auto sv0 = make_bio1();
    auto sv1 = make_bio2();
    auto idx = make_sample_idx();

    auto feats = make_linear_threshold_features(sv0, sv1);
    FeaturedSpace fs(kN, idx, feats);
    auto result = fs.train(500, 1e-5, 1.0);

    EXPECT_GT(result.iterations, 0);
    EXPECT_TRUE(std::isfinite(result.loss));
    EXPECT_TRUE(std::isfinite(result.entropy));
    EXPECT_GE(result.entropy, 0.0);
    EXPECT_EQ(result.lambdas.size(), feats.size());
}

TEST(FidelityAllFeaturesTest, LinearThresholdWeightsSumToOne) {
    auto sv0 = make_bio1();
    auto sv1 = make_bio2();
    auto idx = make_sample_idx();

    auto feats = make_linear_threshold_features(sv0, sv1);
    FeaturedSpace fs(kN, idx, feats);
    fs.train(500, 1e-5, 1.0);

    auto w = fs.get_weights();
    double wsum = std::accumulate(w.begin(), w.end(), 0.0);
    EXPECT_NEAR(wsum, 1.0, 1e-9);
}

TEST(FidelityAllFeaturesTest, LinearThresholdPredictionsFiniteNonNeg) {
    auto sv0 = make_bio1();
    auto sv1 = make_bio2();
    auto idx = make_sample_idx();

    auto feats = make_linear_threshold_features(sv0, sv1);
    FeaturedSpace fs(kN, idx, feats);
    fs.train(500, 1e-5, 1.0);

    // Predict using eval_from_env with in-range values
    std::vector<std::vector<double>> points = {{0.0, 0.0}, {0.5, 0.5}, {1.0, 1.0}};
    auto preds = fs.predict_from_env(points);
    EXPECT_EQ(preds.size(), 3u);
    for (double p : preds) {
        EXPECT_TRUE(std::isfinite(p));
        EXPECT_GE(p, 0.0);
    }
}

// ===========================================================================
// Linear + Hinge training
// ===========================================================================

TEST(FidelityAllFeaturesTest, LinearHingeTrainingConverges) {
    auto sv0 = make_bio1();
    auto sv1 = make_bio2();
    auto idx = make_sample_idx();

    auto feats = make_linear_hinge_features(sv0, sv1);
    FeaturedSpace fs(kN, idx, feats);
    auto result = fs.train(500, 1e-5, 1.0);

    EXPECT_GT(result.iterations, 0);
    EXPECT_TRUE(std::isfinite(result.loss));
    EXPECT_TRUE(std::isfinite(result.entropy));
    EXPECT_GE(result.entropy, 0.0);
    EXPECT_EQ(result.lambdas.size(), feats.size());
}

TEST(FidelityAllFeaturesTest, LinearHingeWeightsSumToOne) {
    auto sv0 = make_bio1();
    auto sv1 = make_bio2();
    auto idx = make_sample_idx();

    auto feats = make_linear_hinge_features(sv0, sv1);
    FeaturedSpace fs(kN, idx, feats);
    fs.train(500, 1e-5, 1.0);

    auto w = fs.get_weights();
    double wsum = std::accumulate(w.begin(), w.end(), 0.0);
    EXPECT_NEAR(wsum, 1.0, 1e-9);
}

TEST(FidelityAllFeaturesTest, LinearHingePredictionsFiniteNonNeg) {
    auto sv0 = make_bio1();
    auto sv1 = make_bio2();
    auto idx = make_sample_idx();

    auto feats = make_linear_hinge_features(sv0, sv1);
    FeaturedSpace fs(kN, idx, feats);
    fs.train(500, 1e-5, 1.0);

    std::vector<std::vector<double>> points = {{0.0, 0.0}, {0.5, 0.5}, {1.0, 1.0}};
    auto preds = fs.predict_from_env(points);
    EXPECT_EQ(preds.size(), 3u);
    for (double p : preds) {
        EXPECT_TRUE(std::isfinite(p));
        EXPECT_GE(p, 0.0);
    }
}

// ===========================================================================
// All feature types combined
// ===========================================================================

TEST(FidelityAllFeaturesTest, AllTypesTrainingConverges) {
    auto sv0 = make_bio1();
    auto sv1 = make_bio2();
    auto idx = make_sample_idx();

    auto feats = make_all_type_features(sv0, sv1);
    FeaturedSpace fs(kN, idx, feats);
    auto result = fs.train(500, 1e-5, 1.0);

    EXPECT_GT(result.iterations, 0);
    EXPECT_TRUE(std::isfinite(result.loss));
    EXPECT_TRUE(std::isfinite(result.entropy));
    EXPECT_GE(result.entropy, 0.0);
    EXPECT_EQ(result.lambdas.size(), feats.size());
}

TEST(FidelityAllFeaturesTest, AllTypesWeightsSumToOne) {
    auto sv0 = make_bio1();
    auto sv1 = make_bio2();
    auto idx = make_sample_idx();

    auto feats = make_all_type_features(sv0, sv1);
    FeaturedSpace fs(kN, idx, feats);
    fs.train(500, 1e-5, 1.0);

    auto w = fs.get_weights();
    double wsum = std::accumulate(w.begin(), w.end(), 0.0);
    EXPECT_NEAR(wsum, 1.0, 1e-9);
}

TEST(FidelityAllFeaturesTest, AllTypesPredictionsFiniteNonNeg) {
    auto sv0 = make_bio1();
    auto sv1 = make_bio2();
    auto idx = make_sample_idx();

    auto feats = make_all_type_features(sv0, sv1);
    FeaturedSpace fs(kN, idx, feats);
    fs.train(500, 1e-5, 1.0);

    std::vector<std::vector<double>> points = {
        {0.0, 0.0}, {0.25, 0.75}, {0.5, 0.5}, {0.75, 0.25}, {1.0, 1.0}
    };
    auto preds = fs.predict_from_env(points);
    EXPECT_EQ(preds.size(), 5u);
    for (double p : preds) {
        EXPECT_TRUE(std::isfinite(p));
        EXPECT_GE(p, 0.0);
    }
}

TEST(FidelityAllFeaturesTest, AllTypesLossDecreasesFromInitial) {
    auto sv0 = make_bio1();
    auto sv1 = make_bio2();
    auto idx = make_sample_idx();

    // Initial loss (uniform distribution)
    auto feats0 = make_all_type_features(sv0, sv1);
    FeaturedSpace fs0(kN, idx, feats0);
    fs0.set_sample_expectations(1.0);
    double initial_loss = fs0.get_loss();

    // Trained loss
    auto feats1 = make_all_type_features(sv0, sv1);
    FeaturedSpace fs1(kN, idx, feats1);
    auto result = fs1.train(500, 1e-5, 1.0);

    EXPECT_LE(result.loss, initial_loss + 1e-9);
}

// ===========================================================================
// Lambda write/read round-trip for all-type model
// ===========================================================================

TEST(FidelityAllFeaturesTest, AllTypesLambdaRoundTrip) {
    auto sv0 = make_bio1();
    auto sv1 = make_bio2();
    auto idx = make_sample_idx();

    auto feats1 = make_all_type_features(sv0, sv1);
    FeaturedSpace fs1(kN, idx, feats1);
    fs1.train(500, 1e-5, 1.0);

    auto tmpdir = std::filesystem::temp_directory_path();
    std::string tmpfile = (tmpdir / "test_fidelity_all_features_lambdas.csv").string();
    fs1.write_lambdas(tmpfile);

    auto feats2 = make_all_type_features(sv0, sv1);
    FeaturedSpace fs2(kN, idx, feats2);
    fs2.read_lambdas(tmpfile);

    // Check that lambda values are exactly preserved by write/read round-trip.
    for (std::size_t j = 0; j < feats1.size(); ++j) {
        EXPECT_NEAR(feats1[j]->lambda(), feats2[j]->lambda(), 1e-12)
            << "Lambda mismatch at feature " << j << " (" << feats1[j]->name() << ")";
    }

    // Check that loaded model produces valid outputs.
    EXPECT_TRUE(std::isfinite(fs2.get_entropy()));
    EXPECT_GE(fs2.get_entropy(), 0.0);
    EXPECT_TRUE(fs2.get_density_normalizer() > 0.0);

    // Predictions from the loaded model should be valid (finite, non-negative).
    std::vector<std::vector<double>> points = {{0.3, 0.7}, {0.8, 0.2}};
    auto preds2 = fs2.predict_from_env(points);
    EXPECT_EQ(preds2.size(), 2u);
    for (double p : preds2) {
        EXPECT_TRUE(std::isfinite(p));
        EXPECT_GE(p, 0.0);
    }

    // Weights should sum to ~1.0 after loading.
    auto w2 = fs2.get_weights();
    double wsum = std::accumulate(w2.begin(), w2.end(), 0.0);
    EXPECT_NEAR(wsum, 1.0, 1e-9);

    std::remove(tmpfile.c_str());
}

// ===========================================================================
// Feature-level eval_from_env clamping
// ===========================================================================

TEST(FidelityAllFeaturesTest, ThresholdEvalFromEnvClamps) {
    auto sv0 = make_bio1();
    ThresholdFeature tf(sv0, "bio1'0.5", 0.5);
    tf.set_var_index(0);

    // Below threshold
    EXPECT_NEAR(tf.eval_from_env({0.3}), 0.0, 1e-12);
    // At threshold (>=)
    EXPECT_NEAR(tf.eval_from_env({0.5}), 1.0, 1e-12);
    // Above threshold
    EXPECT_NEAR(tf.eval_from_env({0.8}), 1.0, 1e-12);
    // Extreme values: threshold features don't clamp the env value itself,
    // they just compare against the threshold
    EXPECT_NEAR(tf.eval_from_env({-100.0}), 0.0, 1e-12);
    EXPECT_NEAR(tf.eval_from_env({100.0}), 1.0, 1e-12);
}

TEST(FidelityAllFeaturesTest, HingeForwardEvalFromEnvClamps) {
    auto sv0 = make_bio1();
    HingeFeature hf(sv0, "bio1_hinge_fwd", 0.2, 0.8, false);
    hf.set_var_index(0);

    // Below min_knot → 0
    EXPECT_NEAR(hf.eval_from_env({0.0}), 0.0, 1e-12);
    EXPECT_NEAR(hf.eval_from_env({0.2}), 0.0, 1e-12);
    // In range
    EXPECT_NEAR(hf.eval_from_env({0.5}), 0.5, 1e-9);
    // At max_knot
    EXPECT_NEAR(hf.eval_from_env({0.8}), 1.0, 1e-9);
    // Above max_knot → clamped to 1.0
    EXPECT_NEAR(hf.eval_from_env({10.0}), 1.0, 1e-9);
    // Far below → 0
    EXPECT_NEAR(hf.eval_from_env({-100.0}), 0.0, 1e-12);
}

TEST(FidelityAllFeaturesTest, HingeReverseEvalFromEnvClamps) {
    auto sv0 = make_bio1();
    HingeFeature rhf(sv0, "bio1_hinge_rev", 0.2, 0.8, true);
    rhf.set_var_index(0);

    // At or above max_knot → 0
    EXPECT_NEAR(rhf.eval_from_env({0.8}), 0.0, 1e-12);
    EXPECT_NEAR(rhf.eval_from_env({10.0}), 0.0, 1e-12);
    // In range
    EXPECT_NEAR(rhf.eval_from_env({0.5}), 0.5, 1e-9);
    // At min_knot
    EXPECT_NEAR(rhf.eval_from_env({0.2}), 1.0, 1e-9);
    // Below min_knot → clamped to 1.0
    EXPECT_NEAR(rhf.eval_from_env({-100.0}), 1.0, 1e-9);
}

TEST(FidelityAllFeaturesTest, QuadraticEvalFromEnvClamps) {
    auto sv0 = make_bio1();
    QuadraticFeature qf(sv0, "bio1^2", 0.0, 1.0);
    qf.set_var_index(0);

    // In range
    EXPECT_NEAR(qf.eval_from_env({0.0}), 0.0, 1e-12);
    EXPECT_NEAR(qf.eval_from_env({0.5}), 0.25, 1e-9);
    EXPECT_NEAR(qf.eval_from_env({1.0}), 1.0, 1e-9);
    // Below 0 → clamped to 0 → eval = 0
    EXPECT_NEAR(qf.eval_from_env({-10.0}), 0.0, 1e-9);
    // Above 1 → clamped to 1 → eval = 1
    EXPECT_NEAR(qf.eval_from_env({10.0}), 1.0, 1e-9);
}

TEST(FidelityAllFeaturesTest, ProductEvalFromEnvClamps) {
    auto sv0 = make_bio1();
    auto sv1 = make_bio2();
    auto pf = std::make_shared<ProductFeature>(sv0, sv1, "bio1*bio2", 0.0, 1.0, 0.0, 1.0);
    pf->set_var_index(0);
    pf->set_var_index2(1);

    // In range
    EXPECT_NEAR(pf->eval_from_env({0.5, 0.5}), 0.25, 1e-9);
    EXPECT_NEAR(pf->eval_from_env({1.0, 1.0}), 1.0, 1e-9);
    EXPECT_NEAR(pf->eval_from_env({0.0, 0.5}), 0.0, 1e-9);
    // Both below → clamped to 0 → product = 0
    EXPECT_NEAR(pf->eval_from_env({-10.0, -10.0}), 0.0, 1e-9);
    // Both above → clamped to 1 → product = 1
    EXPECT_NEAR(pf->eval_from_env({10.0, 10.0}), 1.0, 1e-9);
}
