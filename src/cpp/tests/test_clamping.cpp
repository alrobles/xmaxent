/*
 * Unit tests for Clamping (Phase 6).
 */

#include "maxent/clamping.hpp"
#include "maxent/grid.hpp"
#include "maxent/grid_dimension.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <vector>

using namespace maxent;

TEST(ClampingTest, test_no_clamping_needed) {
    GridDimension dim(2, 2, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "temp");
    g0.setValue(0, 0, 10.0f);
    g0.setValue(0, 1, 15.0f);
    g0.setValue(1, 0, 20.0f);
    g0.setValue(1, 1, 25.0f);

    std::vector<const Grid<float>*> grids = {&g0};
    std::vector<double> mins = {5.0};
    std::vector<double> maxs = {30.0};

    auto result = Clamping::clamp(grids, mins, maxs);

    EXPECT_EQ(result.clamped_grids.size(), 1u);
    EXPECT_NEAR(result.clamped_grids[0].getValue(0, 0), 10.0, 1e-4);
    EXPECT_NEAR(result.clamped_grids[0].getValue(1, 1), 25.0, 1e-4);

    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c)
            EXPECT_NEAR(result.clamp_grid.getValue(r, c), 0.0, 1e-4);
}

TEST(ClampingTest, test_clamp_below_min) {
    GridDimension dim(1, 2, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "temp");
    g0.setValue(0, 0, -5.0f);
    g0.setValue(0, 1, 10.0f);

    std::vector<const Grid<float>*> grids = {&g0};
    std::vector<double> mins = {0.0};
    std::vector<double> maxs = {20.0};

    auto result = Clamping::clamp(grids, mins, maxs);

    EXPECT_NEAR(result.clamped_grids[0].getValue(0, 0), 0.0, 1e-4);
    EXPECT_NEAR(result.clamped_grids[0].getValue(0, 1), 10.0, 1e-4);
    EXPECT_NEAR(result.clamp_grid.getValue(0, 0), 5.0, 1e-4);
    EXPECT_NEAR(result.clamp_grid.getValue(0, 1), 0.0, 1e-4);
}

TEST(ClampingTest, test_clamp_above_max) {
    GridDimension dim(1, 2, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "temp");
    g0.setValue(0, 0, 25.0f);
    g0.setValue(0, 1, 15.0f);

    std::vector<const Grid<float>*> grids = {&g0};
    std::vector<double> mins = {0.0};
    std::vector<double> maxs = {20.0};

    auto result = Clamping::clamp(grids, mins, maxs);

    EXPECT_NEAR(result.clamped_grids[0].getValue(0, 0), 20.0, 1e-4);
    EXPECT_NEAR(result.clamped_grids[0].getValue(0, 1), 15.0, 1e-4);
    EXPECT_NEAR(result.clamp_grid.getValue(0, 0), 5.0, 1e-4);
    EXPECT_NEAR(result.clamp_grid.getValue(0, 1), 0.0, 1e-4);
}

TEST(ClampingTest, test_multi_variable_clamping) {
    GridDimension dim(1, 1, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "temp"), g1(dim, "precip");
    g0.setValue(0, 0, -3.0f);
    g1.setValue(0, 0, 200.0f);

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<double> mins = {0.0, 0.0};
    std::vector<double> maxs = {30.0, 100.0};

    auto result = Clamping::clamp(grids, mins, maxs);

    EXPECT_NEAR(result.clamped_grids[0].getValue(0, 0), 0.0, 1e-4);
    EXPECT_NEAR(result.clamped_grids[1].getValue(0, 0), 100.0, 1e-4);
    EXPECT_NEAR(result.clamp_grid.getValue(0, 0), 103.0, 1e-4);
}

TEST(ClampingTest, test_nodata_preserved) {
    GridDimension dim(1, 2, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "temp");
    g0.setValue(0, 0, g0.getNodataValue());
    g0.setValue(0, 1, 10.0f);

    std::vector<const Grid<float>*> grids = {&g0};
    std::vector<double> mins = {0.0};
    std::vector<double> maxs = {20.0};

    auto result = Clamping::clamp(grids, mins, maxs);

    EXPECT_TRUE(!result.clamp_grid.hasData(0, 0));
    EXPECT_TRUE(result.clamp_grid.hasData(0, 1));
}

TEST(ClampingTest, test_compute_ranges) {
    GridDimension dim(2, 2, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "temp"), g1(dim, "precip");
    g0.setValue(0, 0, 5.0f);  g0.setValue(0, 1, 15.0f);
    g0.setValue(1, 0, 10.0f); g0.setValue(1, 1, 25.0f);
    g1.setValue(0, 0, 100.0f); g1.setValue(0, 1, 200.0f);
    g1.setValue(1, 0, 50.0f);  g1.setValue(1, 1, 300.0f);

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<double> mins, maxs;
    Clamping::compute_ranges(grids, mins, maxs);

    EXPECT_NEAR(mins[0], 5.0, 1e-4);
    EXPECT_NEAR(maxs[0], 25.0, 1e-4);
    EXPECT_NEAR(mins[1], 50.0, 1e-4);
    EXPECT_NEAR(maxs[1], 300.0, 1e-4);
}

TEST(ClampingTest, test_empty_grids_throw) {
    std::vector<const Grid<float>*> grids;
    std::vector<double> mins, maxs;

    EXPECT_THROW(Clamping::clamp(grids, mins, maxs), std::invalid_argument);
}

TEST(ClampingTest, test_size_mismatch_throws) {
    GridDimension dim(2, 2, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "temp");
    std::vector<const Grid<float>*> grids = {&g0};
    std::vector<double> mins = {0.0, 1.0};
    std::vector<double> maxs = {10.0};

    EXPECT_THROW(Clamping::clamp(grids, mins, maxs), std::invalid_argument);
}
