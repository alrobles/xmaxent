#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <cmath>
#include <vector>
#include <memory>
#include <numeric>
#include "maxent/background_provider.hpp"
#include "maxent/feature.hpp"
#include "maxent/featured_space.hpp"

using namespace maxent;

// =============================================================================
// DenseMatrixBackgroundProvider unit tests
// =============================================================================

TEST(BackgroundProviderTest, DenseProviderBasicProperties) {
    Eigen::MatrixXd data(5, 3);
    data << 1, 2, 3,
            4, 5, 6,
            7, 8, 9,
            10, 11, 12,
            13, 14, 15;

    DenseMatrixBackgroundProvider provider(data);

    EXPECT_EQ(provider.num_points(), 5);
    EXPECT_EQ(provider.num_layers(), 3);
}

TEST(BackgroundProviderTest, DenseProviderSingleTile) {
    Eigen::MatrixXd data(4, 2);
    data << 0.1, 0.2,
            0.3, 0.4,
            0.5, 0.6,
            0.7, 0.8;

    DenseMatrixBackgroundProvider provider(data);

    // First call returns the full matrix
    TileMatrix tile = provider.next_tile();
    EXPECT_EQ(tile.rows(), 4);
    EXPECT_EQ(tile.cols(), 2);

    // Verify data matches
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 2; ++c)
            EXPECT_DOUBLE_EQ(tile(r, c), data(r, c));

    // Second call returns empty
    TileMatrix empty = provider.next_tile();
    EXPECT_EQ(empty.rows(), 0);
}

TEST(BackgroundProviderTest, DenseProviderReset) {
    Eigen::MatrixXd data(3, 2);
    data << 1.0, 2.0,
            3.0, 4.0,
            5.0, 6.0;

    DenseMatrixBackgroundProvider provider(data);

    // Exhaust
    provider.next_tile();
    TileMatrix empty = provider.next_tile();
    EXPECT_EQ(empty.rows(), 0);

    // Reset and read again
    provider.reset();
    TileMatrix tile = provider.next_tile();
    EXPECT_EQ(tile.rows(), 3);
    EXPECT_EQ(tile.cols(), 2);
    EXPECT_DOUBLE_EQ(tile(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(tile(2, 1), 6.0);
}

TEST(BackgroundProviderTest, DenseProviderFork) {
    Eigen::MatrixXd data(3, 2);
    data << 1.0, 2.0,
            3.0, 4.0,
            5.0, 6.0;

    DenseMatrixBackgroundProvider provider(data);

    // Exhaust the original
    provider.next_tile();
    TileMatrix empty = provider.next_tile();
    EXPECT_EQ(empty.rows(), 0);

    // Fork creates a fresh iterator
    auto forked = provider.fork();
    EXPECT_EQ(forked->num_points(), 3);
    EXPECT_EQ(forked->num_layers(), 2);

    TileMatrix tile = forked->next_tile();
    EXPECT_EQ(tile.rows(), 3);
    EXPECT_EQ(tile.cols(), 2);
    EXPECT_DOUBLE_EQ(tile(0, 0), 1.0);
}

TEST(BackgroundProviderTest, DenseProviderEmptyMatrix) {
    Eigen::MatrixXd data(0, 0);
    DenseMatrixBackgroundProvider provider(data);

    EXPECT_EQ(provider.num_points(), 0);
    EXPECT_EQ(provider.num_layers(), 0);

    TileMatrix tile = provider.next_tile();
    EXPECT_EQ(tile.rows(), 0);
}

// =============================================================================
// Streaming vs Dense equivalence tests
// =============================================================================

// Helper: build features from two environmental vectors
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

// Build a DenseMatrixBackgroundProvider from the env vectors
static std::unique_ptr<DenseMatrixBackgroundProvider> make_dense_provider(
        const std::vector<double>& env1,
        const std::vector<double>& env2)
{
    int n = static_cast<int>(env1.size());
    Eigen::MatrixXd data(n, 2);
    for (int i = 0; i < n; ++i) {
        data(i, 0) = env1[i];
        data(i, 1) = env2[i];
    }
    return std::make_unique<DenseMatrixBackgroundProvider>(std::move(data));
}

TEST(BackgroundProviderTest, StreamingConstructorInitialDistribution) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    // Create via streaming constructor
    auto provider = make_dense_provider(env1, env2);
    auto features_stream = make_features(env1, env2);
    FeaturedSpace fs_stream(std::move(provider), sample_idx, std::move(features_stream));

    // Create via dense constructor
    auto features_dense = make_features(env1, env2);
    FeaturedSpace fs_dense(N, sample_idx, features_dense);

    // Verify weights match
    auto w_stream = fs_stream.get_weights();
    auto w_dense  = fs_dense.get_weights();
    ASSERT_EQ(w_stream.size(), w_dense.size());
    for (std::size_t i = 0; i < w_stream.size(); ++i)
        EXPECT_NEAR(w_stream[i], w_dense[i], 1e-12);

    // Verify entropy matches
    EXPECT_NEAR(fs_stream.get_entropy(), fs_dense.get_entropy(), 1e-12);
}

TEST(BackgroundProviderTest, StreamingConstructorAccessors) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    auto provider = make_dense_provider(env1, env2);
    auto features = make_features(env1, env2);
    FeaturedSpace fs(std::move(provider), sample_idx, std::move(features));

    EXPECT_EQ(fs.num_points(), N);
    EXPECT_EQ(fs.num_samples(), S);
    EXPECT_EQ(fs.num_features(), 2);
}

TEST(BackgroundProviderTest, StreamingTrainMatchesDense) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    // Train via streaming
    auto provider = make_dense_provider(env1, env2);
    auto features_stream = make_features(env1, env2);
    FeaturedSpace fs_stream(std::move(provider), sample_idx, std::move(features_stream));
    auto result_stream = fs_stream.train(200, 1e-5, 1.0);

    // Train via dense
    auto features_dense = make_features(env1, env2);
    FeaturedSpace fs_dense(N, sample_idx, features_dense);
    auto result_dense = fs_dense.train(200, 1e-5, 1.0);

    // Loss, entropy, iteration count, and lambdas should be identical
    EXPECT_NEAR(result_stream.loss, result_dense.loss, 1e-12);
    EXPECT_NEAR(result_stream.entropy, result_dense.entropy, 1e-12);
    EXPECT_EQ(result_stream.iterations, result_dense.iterations);
    EXPECT_EQ(result_stream.converged, result_dense.converged);

    ASSERT_EQ(result_stream.lambdas.size(), result_dense.lambdas.size());
    for (std::size_t j = 0; j < result_stream.lambdas.size(); ++j)
        EXPECT_NEAR(result_stream.lambdas[j], result_dense.lambdas[j], 1e-12);

    // Post-training weights must match
    auto w_stream = fs_stream.get_weights();
    auto w_dense  = fs_dense.get_weights();
    ASSERT_EQ(w_stream.size(), w_dense.size());
    for (std::size_t i = 0; i < w_stream.size(); ++i)
        EXPECT_NEAR(w_stream[i], w_dense[i], 1e-12);
}

TEST(BackgroundProviderTest, StreamingLossIsFinite) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    auto provider = make_dense_provider(env1, env2);
    auto features = make_features(env1, env2);
    FeaturedSpace fs(std::move(provider), sample_idx, std::move(features));
    fs.set_sample_expectations(1.0);

    double loss = fs.get_loss();
    EXPECT_TRUE(std::isfinite(loss));
}

TEST(BackgroundProviderTest, StreamingPredictFromEnv) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    // Streaming path
    auto provider = make_dense_provider(env1, env2);
    auto features_stream = make_features(env1, env2);
    FeaturedSpace fs_stream(std::move(provider), sample_idx, std::move(features_stream));
    fs_stream.train(100, 1e-5, 1.0);

    // Dense path
    auto features_dense = make_features(env1, env2);
    FeaturedSpace fs_dense(N, sample_idx, features_dense);
    fs_dense.train(100, 1e-5, 1.0);

    // Predict from env
    std::vector<std::vector<double>> newdata = {{0.5, 0.5}, {0.0, 1.0}, {1.0, 0.0}};

    auto preds_stream = fs_stream.predict_from_env(newdata);
    auto preds_dense  = fs_dense.predict_from_env(newdata);

    ASSERT_EQ(preds_stream.size(), preds_dense.size());
    for (std::size_t i = 0; i < preds_stream.size(); ++i)
        EXPECT_NEAR(preds_stream[i], preds_dense[i], 1e-12);
}

// =============================================================================
// FeatureFactory constructor tests (Phase E.1 enhancement)
//
// These tests exercise the FeatureFactory overload of the streaming
// FeaturedSpace constructor, which is the signature specified in
// docs/ARCHITECTURE_terra_raster.md §3.2. Unlike the pre-built-Feature
// overload above, this constructor actually drains the provider
// (reset → next_tile loop → empty sentinel) and hands the concatenated
// background matrix to the factory. These tests cannot be expressed
// against the pre-built-Feature overload — that overload requires the
// user to construct features before FeaturedSpace ever sees the
// provider, so the provider's next_tile/reset/fork methods are dead
// code when using it.
// =============================================================================

// Test helper: splits a dense matrix into N equal-sized tiles and
// returns them one tile per next_tile() call. Proves that the
// streaming constructor actually iterates the provider, because
// behaviour must be identical whether the data arrives in 1 tile or N.
class ChunkedMatrixProvider : public BackgroundProvider {
public:
    ChunkedMatrixProvider(Eigen::MatrixXd data, int num_chunks)
        : data_(std::move(data))
        , num_chunks_(num_chunks)
        , next_chunk_(0)
        , next_tile_calls_(0)
    {
        if (num_chunks_ <= 0)
            throw std::invalid_argument("num_chunks must be positive");
    }

    int num_points() const override {
        return static_cast<int>(data_.rows());
    }
    int num_layers() const override {
        return static_cast<int>(data_.cols());
    }

    TileMatrix next_tile() override {
        ++next_tile_calls_;
        if (next_chunk_ >= num_chunks_) return TileMatrix();
        int n = num_points();
        int start = (n * next_chunk_) / num_chunks_;
        int end   = (n * (next_chunk_ + 1)) / num_chunks_;
        ++next_chunk_;
        return data_.middleRows(start, end - start);
    }

    void reset() override {
        next_chunk_ = 0;
    }

    std::unique_ptr<BackgroundProvider> fork() const override {
        return std::make_unique<ChunkedMatrixProvider>(data_, num_chunks_);
    }

    int next_tile_calls() const { return next_tile_calls_; }

private:
    Eigen::MatrixXd data_;
    int num_chunks_;
    int next_chunk_;
    int next_tile_calls_;
};

// Build a factory closure that constructs two LinearFeatures from
// the first two columns of a concatenated background matrix.
static FeatureFactory two_linear_factory()
{
    return [](const Eigen::MatrixXd& background)
        -> std::vector<std::shared_ptr<Feature>>
    {
        std::vector<std::shared_ptr<Feature>> features;
        for (int col = 0; col < 2; ++col) {
            auto values = std::make_shared<std::vector<double>>(
                background.rows());
            double min_v =  std::numeric_limits<double>::infinity();
            double max_v = -std::numeric_limits<double>::infinity();
            for (Eigen::Index r = 0; r < background.rows(); ++r) {
                double v = background(r, col);
                (*values)[r] = v;
                if (v < min_v) min_v = v;
                if (v > max_v) max_v = v;
            }
            std::string name = (col == 0 ? "env1_linear" : "env2_linear");
            auto f = std::make_shared<LinearFeature>(
                values, name, min_v, max_v);
            f->set_var_index(col);
            features.push_back(f);
        }
        return features;
    };
}

TEST(BackgroundProviderTest, FactoryConstructorSingleTileMatchesDense) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    // Streaming via FeatureFactory
    auto provider = make_dense_provider(env1, env2);
    FeaturedSpace fs_stream(std::move(provider), sample_idx,
                            two_linear_factory());
    auto result_stream = fs_stream.train(200, 1e-5, 1.0);

    // Dense reference
    auto features_dense = make_features(env1, env2);
    FeaturedSpace fs_dense(N, sample_idx, features_dense);
    auto result_dense = fs_dense.train(200, 1e-5, 1.0);

    EXPECT_NEAR(result_stream.loss, result_dense.loss, 1e-14);
    EXPECT_NEAR(result_stream.entropy, result_dense.entropy, 1e-14);
    EXPECT_EQ(result_stream.iterations, result_dense.iterations);
    ASSERT_EQ(result_stream.lambdas.size(), result_dense.lambdas.size());
    for (std::size_t j = 0; j < result_stream.lambdas.size(); ++j)
        EXPECT_NEAR(result_stream.lambdas[j], result_dense.lambdas[j], 1e-14);
}

TEST(BackgroundProviderTest, FactoryConstructorMultiTileMatchesDense) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto sample_idx = make_sample_idx();

    // Pack into a matrix and serve as 7 tiles
    Eigen::MatrixXd data(N, 2);
    for (int i = 0; i < N; ++i) {
        data(i, 0) = env1[i];
        data(i, 1) = env2[i];
    }
    auto provider = std::make_unique<ChunkedMatrixProvider>(data, 7);
    const ChunkedMatrixProvider* provider_raw = provider.get();

    FeaturedSpace fs_stream(std::move(provider), sample_idx,
                            two_linear_factory());
    auto result_stream = fs_stream.train(200, 1e-5, 1.0);

    // The provider must have been iterated: 7 non-empty calls + 1 empty sentinel.
    EXPECT_EQ(provider_raw->next_tile_calls(), 8);

    // Numerical equivalence vs the dense reference
    auto features_dense = make_features(env1, env2);
    FeaturedSpace fs_dense(N, sample_idx, features_dense);
    auto result_dense = fs_dense.train(200, 1e-5, 1.0);

    EXPECT_NEAR(result_stream.loss, result_dense.loss, 1e-14);
    EXPECT_NEAR(result_stream.entropy, result_dense.entropy, 1e-14);
    EXPECT_EQ(result_stream.iterations, result_dense.iterations);
    ASSERT_EQ(result_stream.lambdas.size(), result_dense.lambdas.size());
    for (std::size_t j = 0; j < result_stream.lambdas.size(); ++j)
        EXPECT_NEAR(result_stream.lambdas[j], result_dense.lambdas[j], 1e-14);
}

TEST(BackgroundProviderTest, FactoryConstructorRejectsNullProvider) {
    std::unique_ptr<BackgroundProvider> null_provider;
    std::vector<int> sample_idx = {0};
    EXPECT_THROW(
        FeaturedSpace(std::move(null_provider), sample_idx,
                      two_linear_factory()),
        std::invalid_argument);
}

TEST(BackgroundProviderTest, FactoryConstructorRejectsNullFactory) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto provider = make_dense_provider(env1, env2);
    FeatureFactory null_factory;
    EXPECT_THROW(
        FeaturedSpace(std::move(provider), make_sample_idx(),
                      null_factory),
        std::invalid_argument);
}

TEST(BackgroundProviderTest, FactoryConstructorRejectsEmptyFactoryOutput) {
    auto env1 = make_env1();
    auto env2 = make_env2();
    auto provider = make_dense_provider(env1, env2);
    FeatureFactory empty_factory =
        [](const Eigen::MatrixXd&) {
            return std::vector<std::shared_ptr<Feature>>{};
        };
    EXPECT_THROW(
        FeaturedSpace(std::move(provider), make_sample_idx(),
                      empty_factory),
        std::runtime_error);
}

// A provider that claims more rows than it actually emits.  Proves
// the constructor validates the provider's contract.
class ShortProvider : public BackgroundProvider {
public:
    ShortProvider(int declared_rows, int cols, Eigen::MatrixXd actual)
        : declared_rows_(declared_rows)
        , cols_(cols)
        , actual_(std::move(actual))
        , exhausted_(false)
    {}
    int num_points() const override { return declared_rows_; }
    int num_layers() const override { return cols_; }
    TileMatrix next_tile() override {
        if (exhausted_) return TileMatrix();
        exhausted_ = true;
        return actual_;
    }
    void reset() override { exhausted_ = false; }
    std::unique_ptr<BackgroundProvider> fork() const override {
        return std::make_unique<ShortProvider>(
            declared_rows_, cols_, actual_);
    }
private:
    int declared_rows_;
    int cols_;
    Eigen::MatrixXd actual_;
    bool exhausted_;
};

TEST(BackgroundProviderTest, FactoryConstructorDetectsShortProvider) {
    Eigen::MatrixXd actual(5, 2);
    actual.setZero();
    // Declares 10 rows, only emits 5
    auto provider = std::make_unique<ShortProvider>(10, 2, actual);
    std::vector<int> sample_idx = {0, 1};
    EXPECT_THROW(
        FeaturedSpace(std::move(provider), sample_idx,
                      two_linear_factory()),
        std::runtime_error);
}
