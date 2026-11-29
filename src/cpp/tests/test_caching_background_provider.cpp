#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <atomic>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "maxent/background_provider.hpp"
#include "maxent/caching_background_provider.hpp"

using namespace maxent;

// =============================================================================
// Test helpers
// =============================================================================

// ChunkedMatrixProvider — emits a precomputed dense matrix in fixed-size
// row chunks, one tile per next_tile() call.  Used to prove that the
// cache preserves tile boundaries and data bit-for-bit across passes.
class ChunkedMatrixProvider : public BackgroundProvider {
public:
    ChunkedMatrixProvider(Eigen::MatrixXd data, int chunk_rows)
        : data_(std::move(data))
        , chunk_rows_(chunk_rows)
        , cursor_(0)
    {}

    int num_points() const override { return static_cast<int>(data_.rows()); }
    int num_layers() const override { return static_cast<int>(data_.cols()); }

    TileMatrix next_tile() override {
        if (cursor_ >= data_.rows()) return TileMatrix();
        const int n = std::min(chunk_rows_,
                               static_cast<int>(data_.rows() - cursor_));
        TileMatrix tile = data_.block(cursor_, 0, n, data_.cols());
        cursor_ += n;
        return tile;
    }

    void reset() override { cursor_ = 0; }

    std::unique_ptr<BackgroundProvider> fork() const override {
        return std::unique_ptr<BackgroundProvider>(
            new ChunkedMatrixProvider(data_, chunk_rows_));
    }

private:
    Eigen::MatrixXd data_;
    int              chunk_rows_;
    int              cursor_;
};

// CountingProvider — wraps an inner provider and tallies every inbound
// call.  Lets tests assert that the cache short-circuits the inner
// provider after the first full drain.
class CountingProvider : public BackgroundProvider {
public:
    struct Counts {
        std::atomic<int> next_tile_calls{0};
        std::atomic<int> reset_calls{0};
        std::atomic<int> fork_calls{0};
    };

    CountingProvider(std::unique_ptr<BackgroundProvider> inner,
                     std::shared_ptr<Counts>             counts)
        : inner_(std::move(inner))
        , counts_(std::move(counts))
    {}

    int num_points() const override { return inner_->num_points(); }
    int num_layers() const override { return inner_->num_layers(); }

    TileMatrix next_tile() override {
        counts_->next_tile_calls.fetch_add(1);
        return inner_->next_tile();
    }

    void reset() override {
        counts_->reset_calls.fetch_add(1);
        inner_->reset();
    }

    std::unique_ptr<BackgroundProvider> fork() const override {
        counts_->fork_calls.fetch_add(1);
        return std::unique_ptr<BackgroundProvider>(
            new CountingProvider(inner_->fork(), counts_));
    }

private:
    std::unique_ptr<BackgroundProvider> inner_;
    std::shared_ptr<Counts>             counts_;
};

// SingleShotProvider — emits the wrapped matrix as chunks on the first
// pass, then throws on reset().  Used to prove that the cache never
// re-touches the inner provider after full population.
class SingleShotProvider : public BackgroundProvider {
public:
    SingleShotProvider(Eigen::MatrixXd data, int chunk_rows)
        : inner_(std::move(data), chunk_rows)
        , reset_allowed_(true)
    {}

    int num_points() const override { return inner_.num_points(); }
    int num_layers() const override { return inner_.num_layers(); }

    TileMatrix next_tile() override { return inner_.next_tile(); }

    void reset() override {
        if (!reset_allowed_) {
            throw std::runtime_error("SingleShotProvider: reset() forbidden");
        }
        reset_allowed_ = false;   // allow at most one reset, as the
                                  // initial constructor state is already
                                  // at cursor=0.
        inner_.reset();
    }

    std::unique_ptr<BackgroundProvider> fork() const override {
        throw std::runtime_error("SingleShotProvider: fork() forbidden");
    }

private:
    ChunkedMatrixProvider inner_;
    bool                   reset_allowed_;
};

static Eigen::MatrixXd make_test_matrix(int rows = 12, int cols = 3) {
    Eigen::MatrixXd m(rows, cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            m(r, c) = static_cast<double>(r) * 100.0
                    + static_cast<double>(c) * 0.125;
        }
    }
    return m;
}

static TileMatrix drain_to_matrix(BackgroundProvider& provider) {
    provider.reset();
    std::vector<TileMatrix> tiles;
    std::int64_t total_rows = 0;
    const int cols = provider.num_layers();
    while (true) {
        TileMatrix tile = provider.next_tile();
        if (tile.rows() == 0) break;
        total_rows += tile.rows();
        tiles.push_back(std::move(tile));
    }
    TileMatrix out(total_rows, cols);
    std::int64_t r = 0;
    for (const auto& t : tiles) {
        out.block(r, 0, t.rows(), cols) = t;
        r += t.rows();
    }
    return out;
}

// =============================================================================
// Basic construction
// =============================================================================

TEST(CachingBackgroundProviderTest, RejectsNullInner) {
    EXPECT_THROW(CachingBackgroundProvider(nullptr), std::invalid_argument);
}

TEST(CachingBackgroundProviderTest, ForwardsMetadata) {
    Eigen::MatrixXd m = make_test_matrix(7, 4);
    CachingBackgroundProvider cache(
        std::make_unique<ChunkedMatrixProvider>(m, 3));
    EXPECT_EQ(cache.num_points(), 7);
    EXPECT_EQ(cache.num_layers(), 4);
    EXPECT_FALSE(cache.fully_populated());
    EXPECT_EQ(cache.cached_tile_count(), 0u);
    EXPECT_EQ(cache.cached_row_count(), 0);
}

// =============================================================================
// First-pass correctness — the wrapper must behave like the inner provider.
// =============================================================================

TEST(CachingBackgroundProviderTest, FirstPassMirrorsInnerProvider) {
    Eigen::MatrixXd m = make_test_matrix(12, 3);

    CachingBackgroundProvider cache(
        std::make_unique<ChunkedMatrixProvider>(m, 5));

    // First pass: read through the cache.
    TileMatrix observed = drain_to_matrix(cache);

    // Independent direct drain of the same data for reference.
    ChunkedMatrixProvider reference(m, 5);
    TileMatrix expected = drain_to_matrix(reference);

    ASSERT_EQ(observed.rows(), expected.rows());
    ASSERT_EQ(observed.cols(), expected.cols());
    EXPECT_TRUE(observed.isApprox(expected, 0.0));

    // After one full drain the cache should be populated with the correct
    // tile count (ceil(12 / 5) = 3) and the row total should match.
    EXPECT_TRUE(cache.fully_populated());
    EXPECT_EQ(cache.cached_tile_count(), 3u);
    EXPECT_EQ(cache.cached_row_count(), 12);
}

// =============================================================================
// Multi-pass bit-for-bit determinism — subsequent drains must byte-match
// the first.
// =============================================================================

TEST(CachingBackgroundProviderTest, MultiplePassesAreBitForBit) {
    Eigen::MatrixXd m = make_test_matrix(20, 2);
    CachingBackgroundProvider cache(
        std::make_unique<ChunkedMatrixProvider>(m, 4));

    TileMatrix pass1 = drain_to_matrix(cache);
    TileMatrix pass2 = drain_to_matrix(cache);
    TileMatrix pass3 = drain_to_matrix(cache);

    ASSERT_EQ(pass1.rows(), 20);
    ASSERT_EQ(pass2.rows(), 20);
    ASSERT_EQ(pass3.rows(), 20);
    EXPECT_TRUE(pass1.isApprox(pass2, 0.0));
    EXPECT_TRUE(pass1.isApprox(pass3, 0.0));
    // Exact (not approx) equality.
    for (int r = 0; r < pass1.rows(); ++r) {
        for (int c = 0; c < pass1.cols(); ++c) {
            EXPECT_EQ(pass1(r, c), pass2(r, c));
            EXPECT_EQ(pass1(r, c), pass3(r, c));
        }
    }
}

// =============================================================================
// After full population the inner provider must not be touched again.
// =============================================================================

TEST(CachingBackgroundProviderTest, InnerProviderNotReentered) {
    Eigen::MatrixXd m = make_test_matrix(9, 2);
    auto counts = std::make_shared<CountingProvider::Counts>();

    CachingBackgroundProvider cache(std::make_unique<CountingProvider>(
        std::make_unique<ChunkedMatrixProvider>(m, 3),
        counts));

    // First drain: inner provider is called.  Expect 4 calls (3 chunks +
    // 1 empty sentinel).
    TileMatrix pass1 = drain_to_matrix(cache);
    EXPECT_EQ(pass1.rows(), 9);
    EXPECT_EQ(counts->next_tile_calls.load(), 4);
    const int reset_after_first = counts->reset_calls.load();

    // Second drain: inner must not be called at all.
    TileMatrix pass2 = drain_to_matrix(cache);
    EXPECT_EQ(pass2.rows(), 9);
    EXPECT_EQ(counts->next_tile_calls.load(), 4);
    EXPECT_EQ(counts->reset_calls.load(), reset_after_first);

    // And again, to be thorough.
    TileMatrix pass3 = drain_to_matrix(cache);
    EXPECT_EQ(pass3.rows(), 9);
    EXPECT_EQ(counts->next_tile_calls.load(), 4);
    EXPECT_EQ(counts->reset_calls.load(), reset_after_first);
}

TEST(CachingBackgroundProviderTest, SurvivesInnerThatForbidsReset) {
    // Proof that the cache fully severs the inner provider after one
    // drain: SingleShotProvider throws on a second reset(), so any code
    // path that still tried to re-drive the inner would fail here.
    Eigen::MatrixXd m = make_test_matrix(6, 2);
    CachingBackgroundProvider cache(
        std::make_unique<SingleShotProvider>(m, 2));

    // First pass drains the inner and populates the cache.
    TileMatrix pass1 = drain_to_matrix(cache);
    ASSERT_EQ(pass1.rows(), 6);

    // Two more passes served entirely from the cache — no throw.
    TileMatrix pass2 = drain_to_matrix(cache);
    TileMatrix pass3 = drain_to_matrix(cache);
    EXPECT_TRUE(pass1.isApprox(pass2, 0.0));
    EXPECT_TRUE(pass1.isApprox(pass3, 0.0));
}

// =============================================================================
// reset() during the populating pass should rewind both the inner
// provider and the cache, so a partial drain followed by reset() yields
// a fresh full drain.
// =============================================================================

TEST(CachingBackgroundProviderTest, ResetDuringPopulationRewindsCleanly) {
    Eigen::MatrixXd m = make_test_matrix(10, 2);
    CachingBackgroundProvider cache(
        std::make_unique<ChunkedMatrixProvider>(m, 3));

    // Read one tile then abandon the pass.
    TileMatrix partial = cache.next_tile();
    ASSERT_EQ(partial.rows(), 3);
    EXPECT_FALSE(cache.fully_populated());
    EXPECT_EQ(cache.cached_tile_count(), 1u);

    // Full drain after reset must produce the complete matrix.
    TileMatrix full = drain_to_matrix(cache);
    EXPECT_EQ(full.rows(), 10);
    EXPECT_TRUE(cache.fully_populated());
    // ceil(10/3) = 4 tiles, not 1 + 4.
    EXPECT_EQ(cache.cached_tile_count(), 4u);
}

// =============================================================================
// fork() — before and after full population.
// =============================================================================

TEST(CachingBackgroundProviderTest, ForkBeforePopulationDelegatesToInner) {
    Eigen::MatrixXd m = make_test_matrix(8, 2);
    auto counts = std::make_shared<CountingProvider::Counts>();

    CachingBackgroundProvider cache(std::make_unique<CountingProvider>(
        std::make_unique<ChunkedMatrixProvider>(m, 4),
        counts));

    // Fork before any drain: expects the inner provider's fork() to be
    // invoked exactly once.
    auto forked = cache.fork();
    EXPECT_EQ(counts->fork_calls.load(), 1);

    TileMatrix fork_data = drain_to_matrix(*forked);
    TileMatrix parent_data = drain_to_matrix(cache);
    EXPECT_TRUE(fork_data.isApprox(parent_data, 0.0));
}

TEST(CachingBackgroundProviderTest, ForkAfterPopulationSharesStorage) {
    Eigen::MatrixXd m = make_test_matrix(8, 2);
    CachingBackgroundProvider cache(
        std::make_unique<ChunkedMatrixProvider>(m, 4));

    // Populate the cache.
    TileMatrix parent_data = drain_to_matrix(cache);
    ASSERT_TRUE(cache.fully_populated());

    // Fork once the cache is stable; the fork must be fully_populated on
    // arrival and must serve the same bytes.
    auto forked = cache.fork();
    auto* cached_fork = dynamic_cast<CachingBackgroundProvider*>(forked.get());
    ASSERT_NE(cached_fork, nullptr);
    EXPECT_TRUE(cached_fork->fully_populated());
    EXPECT_EQ(cached_fork->num_points(), cache.num_points());
    EXPECT_EQ(cached_fork->num_layers(), cache.num_layers());

    TileMatrix fork_data = drain_to_matrix(*forked);
    EXPECT_TRUE(fork_data.isApprox(parent_data, 0.0));
}

TEST(CachingBackgroundProviderTest, ForkedCursorsIndependentAfterPopulation) {
    // Two forks consumed in interleaved fashion must still each see the
    // full tile stream in the correct order.
    Eigen::MatrixXd m = make_test_matrix(12, 3);
    CachingBackgroundProvider cache(
        std::make_unique<ChunkedMatrixProvider>(m, 5));

    (void) drain_to_matrix(cache);   // populate
    auto a = cache.fork();
    auto b = cache.fork();

    // Interleave: read 1 tile from a, 2 from b, then exhaust both.
    TileMatrix a0 = a->next_tile();
    TileMatrix b0 = b->next_tile();
    TileMatrix b1 = b->next_tile();
    ASSERT_GT(a0.rows(), 0);
    ASSERT_GT(b0.rows(), 0);
    ASSERT_GT(b1.rows(), 0);
    EXPECT_TRUE(a0.isApprox(b0, 0.0));   // both see tile 0 first

    // Finish draining each and verify the concatenation equals m.
    TileMatrix a_rest(0, 3);
    {
        std::vector<TileMatrix> tiles;
        tiles.push_back(a0);
        while (true) {
            TileMatrix t = a->next_tile();
            if (t.rows() == 0) break;
            tiles.push_back(std::move(t));
        }
        std::int64_t total = 0;
        for (const auto& t : tiles) total += t.rows();
        a_rest.resize(total, 3);
        std::int64_t r = 0;
        for (const auto& t : tiles) {
            a_rest.block(r, 0, t.rows(), 3) = t;
            r += t.rows();
        }
    }
    EXPECT_TRUE(a_rest.isApprox(m, 0.0));

    std::vector<TileMatrix> b_tiles{b0, b1};
    while (true) {
        TileMatrix t = b->next_tile();
        if (t.rows() == 0) break;
        b_tiles.push_back(std::move(t));
    }
    std::int64_t total = 0;
    for (const auto& t : b_tiles) total += t.rows();
    TileMatrix b_rest(total, 3);
    std::int64_t r = 0;
    for (const auto& t : b_tiles) {
        b_rest.block(r, 0, t.rows(), 3) = t;
        r += t.rows();
    }
    EXPECT_TRUE(b_rest.isApprox(m, 0.0));
}

// =============================================================================
// Edge cases
// =============================================================================

TEST(CachingBackgroundProviderTest, EmptyStreamPopulatesWithZeroTiles) {
    Eigen::MatrixXd m(0, 3);
    CachingBackgroundProvider cache(
        std::make_unique<ChunkedMatrixProvider>(m, 4));

    EXPECT_EQ(cache.num_points(), 0);
    EXPECT_EQ(cache.num_layers(), 3);

    // Draining an empty stream should not throw and must leave the cache
    // fully populated with zero tiles.
    TileMatrix out = drain_to_matrix(cache);
    EXPECT_EQ(out.rows(), 0);
    EXPECT_TRUE(cache.fully_populated());
    EXPECT_EQ(cache.cached_tile_count(), 0u);

    // Subsequent drains remain consistent.
    TileMatrix out2 = drain_to_matrix(cache);
    EXPECT_EQ(out2.rows(), 0);
}
