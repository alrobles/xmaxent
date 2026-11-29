/*
 * Unit tests for Novelty / MESS (Phase 6).
 */

#include "maxent/novelty.hpp"
#include "maxent/grid.hpp"
#include "maxent/grid_dimension.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <vector>

using namespace maxent;

TEST(NoveltyTest, test_within_range_positive) {
    GridDimension dim(2, 2, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "temp");
    g0.setValue(0, 0, 10.0f);
    g0.setValue(0, 1, 15.0f);
    g0.setValue(1, 0, 12.0f);
    g0.setValue(1, 1, 18.0f);

    std::vector<const Grid<float>*> grids = {&g0};
    std::vector<std::vector<double>> refs = {{5.0, 10.0, 15.0, 20.0, 25.0}};
    std::vector<std::string> names = {"temp"};

    auto result = Novelty::mess(grids, refs, names);

    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c)
            EXPECT_TRUE(result.mess_grid.getValue(r, c) >= 0.0f);
}

TEST(NoveltyTest, test_below_min_negative) {
    GridDimension dim(1, 1, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "temp");
    g0.setValue(0, 0, -10.0f);

    std::vector<const Grid<float>*> grids = {&g0};
    std::vector<std::vector<double>> refs = {{0.0, 5.0, 10.0, 15.0, 20.0}};
    std::vector<std::string> names = {"temp"};

    auto result = Novelty::mess(grids, refs, names);

    EXPECT_TRUE(result.mess_grid.getValue(0, 0) < 0.0f);
}

TEST(NoveltyTest, test_above_max_negative) {
    GridDimension dim(1, 1, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "temp");
    g0.setValue(0, 0, 30.0f);

    std::vector<const Grid<float>*> grids = {&g0};
    std::vector<std::vector<double>> refs = {{0.0, 5.0, 10.0, 15.0, 20.0}};
    std::vector<std::string> names = {"temp"};

    auto result = Novelty::mess(grids, refs, names);

    EXPECT_TRUE(result.mess_grid.getValue(0, 0) < 0.0f);
}

TEST(NoveltyTest, test_mod_identification) {
    GridDimension dim(1, 1, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "temp"), g1(dim, "precip");
    g0.setValue(0, 0, 10.0f);
    g1.setValue(0, 0, -50.0f);

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::vector<double>> refs = {
        {5.0, 10.0, 15.0, 20.0},
        {0.0, 50.0, 100.0, 150.0}
    };
    std::vector<std::string> names = {"temp", "precip"};

    auto result = Novelty::mess(grids, refs, names);

    EXPECT_NEAR(result.mod_grid.getValue(0, 0), 2.0, 1e-4);
}

TEST(NoveltyTest, test_nodata_propagation) {
    GridDimension dim(1, 2, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "temp");
    g0.setValue(0, 0, g0.getNodataValue());
    g0.setValue(0, 1, 10.0f);

    std::vector<const Grid<float>*> grids = {&g0};
    std::vector<std::vector<double>> refs = {{0.0, 10.0, 20.0}};
    std::vector<std::string> names = {"temp"};

    auto result = Novelty::mess(grids, refs, names);

    EXPECT_TRUE(!result.mess_grid.hasData(0, 0));
    EXPECT_TRUE(result.mess_grid.hasData(0, 1));
}

TEST(NoveltyTest, test_mess_range) {
    GridDimension dim(1, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "temp");
    g0.setValue(0, 0, -5.0f);
    g0.setValue(0, 1, 10.0f);
    g0.setValue(0, 2, 25.0f);

    std::vector<const Grid<float>*> grids = {&g0};
    std::vector<double> mins = {0.0};
    std::vector<double> maxs = {20.0};

    auto result = Novelty::mess_range(grids, mins, maxs);

    EXPECT_TRUE(result.mess_grid.getValue(0, 0) < 0.0f);
    EXPECT_TRUE(result.mess_grid.getValue(0, 1) >= 0.0f);
    EXPECT_TRUE(result.mess_grid.getValue(0, 2) < 0.0f);
}

TEST(NoveltyTest, test_empty_inputs_throw) {
    std::vector<const Grid<float>*> grids;
    std::vector<std::vector<double>> refs;
    std::vector<std::string> names;

    EXPECT_THROW(Novelty::mess(grids, refs, names), std::invalid_argument);
}

TEST(NoveltyTest, test_size_mismatch_throws) {
    GridDimension dim(1, 1, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "temp");

    std::vector<const Grid<float>*> grids = {&g0};
    std::vector<std::vector<double>> refs = {{1.0}, {2.0}};
    std::vector<std::string> names = {"temp"};

    EXPECT_THROW(Novelty::mess(grids, refs, names), std::invalid_argument);
}
