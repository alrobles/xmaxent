#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <vector>
#include <memory>
#include <numeric>
#include <string>
#include <unistd.h>
#include "maxent/feature.hpp"
#include "maxent/featured_space.hpp"

using namespace maxent;

static std::vector<std::shared_ptr<Feature>> make_features(
        const std::vector<double>& env1,
        const std::vector<double>& env2)
{
    auto v1 = std::make_shared<std::vector<double>>(env1);
    auto v2 = std::make_shared<std::vector<double>>(env2);

    double min1 = *std::min_element(env1.begin(), env1.end());
    double max1 = *std::max_element(env1.begin(), env1.end());
    double min2 = *std::min_element(env2.begin(), env2.end());
    double max2 = *std::max_element(env2.begin(), env2.end());

    std::vector<std::shared_ptr<Feature>> features;
    auto f1 = std::make_shared<LinearFeature>(v1, "env1_linear", min1, max1);
    f1->set_var_index(0);
    features.push_back(f1);

    auto f2 = std::make_shared<LinearFeature>(v2, "env2_linear", min2, max2);
    f2->set_var_index(1);
    features.push_back(f2);
    return features;
}

static const int N = 100;
static const int S = 10;

static std::vector<double> make_env1() {
    std::vector<double> env1(N);
    for (int i = 0; i < N; ++i)
        env1[i] = static_cast<double>(i) / (N - 1);
    return env1;
}

static std::vector<double> make_env2() {
    auto env1 = make_env1();
    std::vector<double> env2(N);
    for (int i = 0; i < N; ++i)
        env2[i] = 1.0 - env1[i];
    return env2;
}

static std::vector<int> make_sample_idx() {
    std::vector<int> sample_idx(S);
    for (int k = 0; k < S; ++k) sample_idx[k] = 90 + k;
    return sample_idx;
}

TEST(FeaturedSpaceTest, InitialUniformDistribution) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    auto features = make_features(env1, env2);
    FeaturedSpace fs(N, sample_idx, features);

    auto weights = fs.get_weights();
    EXPECT_EQ(static_cast<int>(weights.size()), N);

    double wsum = 0.0;
    for (double w : weights) wsum += w;
    EXPECT_NEAR(wsum, 1.0, 1e-12);

    for (double w : weights) {
        EXPECT_NEAR(w, 1.0 / N, 1e-9);
    }

    double H = fs.get_entropy();
    EXPECT_TRUE(H >= 0.0);
    EXPECT_NEAR(H, std::log(N), 1e-9);
}

TEST(FeaturedSpaceTest, LinearPredictorDensityConsistency) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    auto features = make_features(env1, env2);
    features[0]->set_lambda(1.0);

    FeaturedSpace fs(N, sample_idx, features);

    double dsum = 0.0;
    for (int i = 0; i < N; ++i) dsum += fs.get_density(i);
    EXPECT_NEAR(dsum, fs.get_density_normalizer(), 1e-9);

    auto w = fs.get_weights();
    double wsum = 0.0;
    for (double wi : w) wsum += wi;
    EXPECT_NEAR(wsum, 1.0, 1e-9);
}

TEST(FeaturedSpaceTest, LogScoreSurvivesRawUnderflow) {
    auto features = make_features(make_env1(), make_env2());
    features[0]->set_lambda(1000.0);
    FeaturedSpace fs(N, make_sample_idx(), features);
    const std::vector<std::vector<double>> env{{0.0, 1.0}, {1.0, 0.0}};
    const auto raw = fs.predict_from_env(env);
    const auto lp = fs.predict_from_env(env, true);
    EXPECT_DOUBLE_EQ(raw[0], 0.0);
    EXPECT_DOUBLE_EQ(lp[0] - lp[1], -1000.0);
    EXPECT_DOUBLE_EQ(std::exp(lp[1]), raw[1]);
}

TEST(FeaturedSpaceTest, IncreaseLambdaUpdatesDensity) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    auto features = make_features(env1, env2);
    FeaturedSpace fs(N, sample_idx, features);

    fs.set_sample_expectations(1.0);
    fs.increase_lambda(0, 0.5);

    double dsum = 0.0;
    for (int i = 0; i < N; ++i) dsum += fs.get_density(i);
    EXPECT_NEAR(dsum, fs.get_density_normalizer(), 1e-6);

    auto w = fs.get_weights();
    double wsum = 0.0;
    for (double wi : w) wsum += wi;
    EXPECT_NEAR(wsum, 1.0, 1e-9);
}

TEST(FeaturedSpaceTest, GetWeightsSumsToOne) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    auto features = make_features(env1, env2);
    features[0]->set_lambda(2.0);
    features[1]->set_lambda(-0.5);
    FeaturedSpace fs(N, sample_idx, features);

    auto w = fs.get_weights();
    double wsum = std::accumulate(w.begin(), w.end(), 0.0);
    EXPECT_NEAR(wsum, 1.0, 1e-9);
}

TEST(FeaturedSpaceTest, EntropyNonNegativeAndBounded) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    auto features = make_features(env1, env2);
    features[0]->set_lambda(2.0);
    FeaturedSpace fs(N, sample_idx, features);

    double H = fs.get_entropy();
    EXPECT_TRUE(H >= 0.0);
    EXPECT_TRUE(H <= std::log(N) + 1e-9);
}

TEST(FeaturedSpaceTest, TrainingDecreasesLoss) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    auto features = make_features(env1, env2);
    FeaturedSpace fs(N, sample_idx, features);

    fs.set_sample_expectations(1.0);
    double initial_loss = fs.get_loss();

    auto features2 = make_features(env1, env2);
    FeaturedSpace fs2(N, sample_idx, features2);
    auto result = fs2.train(200, 1e-5, 1.0);

    EXPECT_TRUE(result.loss <= initial_loss + 1e-9);
    EXPECT_TRUE(result.iterations > 0);
    EXPECT_EQ(result.lambdas.size(), 2u);

    auto w = fs2.get_weights();
    double wsum = std::accumulate(w.begin(), w.end(), 0.0);
    EXPECT_NEAR(wsum, 1.0, 1e-9);

    EXPECT_TRUE(result.entropy >= 0.0);
}

TEST(FeaturedSpaceTest, LossIsFinite) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    auto features = make_features(env1, env2);
    FeaturedSpace fs(N, sample_idx, features);
    fs.set_sample_expectations(1.0);

    double loss = fs.get_loss();
    EXPECT_TRUE(std::isfinite(loss));
}

TEST(FeaturedSpaceTest, WritReadLambdasRoundTrip) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    auto features = make_features(env1, env2);
    FeaturedSpace fs(N, sample_idx, features);
    fs.train(100, 1e-5, 1.0);

    std::string tmpfile = "test_maxent_lambdas_" + std::to_string(getpid()) + ".csv";
    fs.write_lambdas(tmpfile);

    auto features2 = make_features(env1, env2);
    FeaturedSpace fs2(N, sample_idx, features2);
    fs2.read_lambdas(tmpfile);

    for (int j = 0; j < 2; ++j) {
        EXPECT_NEAR(features[j]->lambda(), features2[j]->lambda(), 1e-12);
    }

    EXPECT_NEAR(fs.get_density_normalizer(), fs2.get_density_normalizer(), 1e-6);

    std::remove(tmpfile.c_str());
}

TEST(FeaturedSpaceTest, BatchIncreaseLambda) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    auto features = make_features(env1, env2);
    FeaturedSpace fs(N, sample_idx, features);
    fs.set_sample_expectations(1.0);

    std::vector<double> alphas = {0.1, -0.1};
    fs.increase_lambda(alphas);

    auto w = fs.get_weights();
    double wsum = std::accumulate(w.begin(), w.end(), 0.0);
    EXPECT_NEAR(wsum, 1.0, 1e-9);
}

TEST(FeaturedSpaceTest, PredictOutputRange) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    auto features = make_features(env1, env2);
    FeaturedSpace fs(N, sample_idx, features);
    fs.train(100, 1e-5, 1.0);

    std::vector<std::vector<double>> newdata = {{0.5, 0.5}};
    auto preds = fs.predict(newdata);

    EXPECT_EQ(preds.size(), 1u);
    EXPECT_TRUE(std::isfinite(preds[0]));
    EXPECT_TRUE(preds[0] >= 0.0);
}

TEST(FeaturedSpaceTest, PredictFromEnvRowWidthValidation) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    auto features = make_features(env1, env2);
    FeaturedSpace fs(N, sample_idx, features);

    EXPECT_THROW(fs.predict_from_env({{0.5}}), std::invalid_argument);

    auto preds = fs.predict_from_env({{0.5, 0.5}});
    EXPECT_EQ(preds.size(), 1u);
    EXPECT_TRUE(std::isfinite(preds[0]));
}

// =========================================================================
// Bias weights tests
// =========================================================================

TEST(FeaturedSpaceTest, NoBiasMatchesUniformBias) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    auto features1 = make_features(env1, env2);
    FeaturedSpace fs_no_bias(N, sample_idx, features1);

    // Uniform bias weights (all 1.0) should produce identical results
    std::vector<double> uniform_bias(N, 1.0);
    auto features2 = make_features(env1, env2);
    FeaturedSpace fs_uniform_bias(N, sample_idx, features2, uniform_bias);

    EXPECT_FALSE(fs_no_bias.has_bias());
    EXPECT_TRUE(fs_uniform_bias.has_bias());
    EXPECT_DOUBLE_EQ(fs_no_bias.background_weight(3), 1.0);

    auto w1 = fs_no_bias.get_weights();
    auto w2 = fs_uniform_bias.get_weights();
    ASSERT_EQ(w1.size(), w2.size());
    for (std::size_t i = 0; i < w1.size(); ++i)
        EXPECT_NEAR(w1[i], w2[i], 1e-12);

    EXPECT_NEAR(fs_no_bias.get_entropy(), fs_uniform_bias.get_entropy(), 1e-12);
}

TEST(FeaturedSpaceTest, BiasWeightsAffectDensity) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    // Create bias that heavily weights the first half of points
    std::vector<double> bias(N, 1.0);
    for (int i = 0; i < N / 2; ++i) bias[i] = 10.0;

    auto features1 = make_features(env1, env2);
    FeaturedSpace fs_no_bias(N, sample_idx, features1);

    auto features2 = make_features(env1, env2);
    FeaturedSpace fs_biased(N, sample_idx, features2, bias);

    // With uniform lambdas (all zero), biased density should give more
    // weight to points 0..49 compared to the unbiased case.
    auto w_unbiased = fs_no_bias.get_weights();
    auto w_biased   = fs_biased.get_weights();
    EXPECT_DOUBLE_EQ(fs_biased.background_weight(3), 10.0);
    EXPECT_DOUBLE_EQ(fs_biased.background_weight(N - 1), 1.0);

    // Sum of weights in first half should be higher for biased
    double sum_first_unbiased = 0.0, sum_first_biased = 0.0;
    for (int i = 0; i < N / 2; ++i) {
        sum_first_unbiased += w_unbiased[i];
        sum_first_biased   += w_biased[i];
    }
    EXPECT_GT(sum_first_biased, sum_first_unbiased);

    // Weights should still sum to 1
    double wsum = std::accumulate(w_biased.begin(), w_biased.end(), 0.0);
    EXPECT_NEAR(wsum, 1.0, 1e-9);
}

TEST(FeaturedSpaceTest, BiasWeightsTrainingProducesDifferentLambdas) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    // Create non-uniform bias
    std::vector<double> bias(N);
    for (int i = 0; i < N; ++i) bias[i] = 1.0 + static_cast<double>(i);

    auto features1 = make_features(env1, env2);
    FeaturedSpace fs_no_bias(N, sample_idx, features1);
    auto r1 = fs_no_bias.train(200, 1e-5, 1.0);

    auto features2 = make_features(env1, env2);
    FeaturedSpace fs_biased(N, sample_idx, features2, bias);
    auto r2 = fs_biased.train(200, 1e-5, 1.0);

    // Trained lambdas should differ when bias is applied
    bool any_different = false;
    for (std::size_t j = 0; j < r1.lambdas.size(); ++j) {
        if (std::abs(r1.lambdas[j] - r2.lambdas[j]) > 1e-6)
            any_different = true;
    }
    EXPECT_TRUE(any_different);

    // Both results should still be valid
    EXPECT_TRUE(std::isfinite(r1.loss));
    EXPECT_TRUE(std::isfinite(r2.loss));
    EXPECT_TRUE(r1.iterations > 0);
    EXPECT_TRUE(r2.iterations > 0);
}

TEST(FeaturedSpaceTest, BiasWeightsLengthMismatch) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    std::vector<double> wrong_size(N + 5, 1.0);
    auto features = make_features(env1, env2);

    EXPECT_THROW(FeaturedSpace(N, sample_idx, features, wrong_size),
                 std::invalid_argument);
}

TEST(FeaturedSpaceTest, BiasWeightsNegativeRejected) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    std::vector<double> bad_bias(N, 1.0);
    bad_bias[5] = -0.5;
    auto features = make_features(env1, env2);

    EXPECT_THROW(FeaturedSpace(N, sample_idx, features, bad_bias),
                 std::invalid_argument);
}

TEST(FeaturedSpaceTest, BiasWeightsAfterIncreaseLambda) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    std::vector<double> bias(N);
    for (int i = 0; i < N; ++i) bias[i] = 1.0 + static_cast<double>(i);

    auto features = make_features(env1, env2);
    FeaturedSpace fs(N, sample_idx, features, bias);
    fs.set_sample_expectations(1.0);
    fs.increase_lambda(0, 0.5);

    // Density normalizer should still be consistent
    double dsum = 0.0;
    for (int i = 0; i < N; ++i) dsum += fs.get_density(i);
    EXPECT_NEAR(dsum, fs.get_density_normalizer(), 1e-6);

    // Weights should still sum to 1
    auto w = fs.get_weights();
    double wsum = std::accumulate(w.begin(), w.end(), 0.0);
    EXPECT_NEAR(wsum, 1.0, 1e-9);
}

TEST(FeaturedSpaceTest, BiasWeightsRejectsNonFiniteAndZeroTotal) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    std::vector<double> nan_bw(N, 1.0);
    nan_bw[7] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(FeaturedSpace(N, sample_idx,
                             make_features(env1, env2), nan_bw),
                 std::invalid_argument);

    std::vector<double> inf_bw(N, 1.0);
    inf_bw[7] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(FeaturedSpace(N, sample_idx,
                             make_features(env1, env2), inf_bw),
                 std::invalid_argument);

    std::vector<double> zero_bw(N, 0.0);
    EXPECT_THROW(FeaturedSpace(N, sample_idx,
                             make_features(env1, env2), zero_bw),
                 std::invalid_argument);

    // some zeros are fine as long as the total is positive
    std::vector<double> ok_bw(N, 1.0);
    ok_bw[0] = 0.0;
    EXPECT_NO_THROW(FeaturedSpace(N, sample_idx,
                                make_features(env1, env2), ok_bw));
}

TEST(FeaturedSpaceTest, ExperimentKeyIdentifiesTheExperiment) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    FeaturedSpace a(N, sample_idx, make_features(env1, env2));
    FeaturedSpace b(N, sample_idx, make_features(env1, env2));
    EXPECT_EQ(a.experiment_key(), b.experiment_key());

    // different presences -> different experiment
    auto other_idx = make_sample_idx();
    other_idx[0] = 5;
    FeaturedSpace c(N, other_idx, make_features(env1, env2));
    EXPECT_NE(a.experiment_key(), c.experiment_key());

    // a permutation of the same presences is the same experiment
    auto perm_idx = make_sample_idx();
    std::swap(perm_idx[0], perm_idx[S - 1]);
    FeaturedSpace d(N, perm_idx, make_features(env1, env2));
    EXPECT_EQ(a.experiment_key(), d.experiment_key());

    // bias weights enter the fingerprint
    std::vector<double> bw(N, 1.0);
    FeaturedSpace e(N, sample_idx, make_features(env1, env2), bw);
    EXPECT_NE(a.experiment_key(), e.experiment_key());

    std::vector<double> bw2(N, 2.0);
    FeaturedSpace f(N, sample_idx, make_features(env1, env2), bw2);
    EXPECT_NE(e.experiment_key(), f.experiment_key());
    // ... but identical weights reproduce the key
    FeaturedSpace g(N, sample_idx, make_features(env1, env2), bw2);
    EXPECT_EQ(f.experiment_key(), g.experiment_key());
}
