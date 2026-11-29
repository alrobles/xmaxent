/*
 * Unit tests for VariableImportance (Phase 6).
 */

#include "maxent/variable_importance.hpp"
#include "maxent/feature.hpp"
#include "maxent/grid.hpp"
#include "maxent/grid_dimension.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <vector>
#include <memory>

using namespace maxent;

static FeaturedSpace make_model() {
    int n_bg = 9;
    std::vector<double> env0(n_bg), env1(n_bg);
    for (int i = 0; i < n_bg; ++i) env0[i] = i / 8.0;
    for (int i = 0; i < n_bg; ++i) env1[i] = 0.5;

    std::vector<int> presence_idx = {6, 7, 8};

    auto v0 = std::make_shared<std::vector<double>>(env0);
    auto v1 = std::make_shared<std::vector<double>>(env1);

    std::vector<std::shared_ptr<Feature>> features;
    auto f0 = std::make_shared<LinearFeature>(v0, "env0", 0.0, 1.0);
    f0->set_var_index(0);
    features.push_back(f0);
    auto f1 = std::make_shared<LinearFeature>(v1, "env1", 0.5, 0.5);
    f1->set_var_index(1);
    features.push_back(f1);

    FeaturedSpace fs(n_bg, presence_idx, features);
    fs.train(100, 0.001, 1.0);
    return fs;
}

static void make_grids(Grid<float>& g0, Grid<float>& g1) {
    int idx = 0;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) {
            g0.setValue(r, c, static_cast<float>(idx / 8.0));
            g1.setValue(r, c, 0.5f);
            ++idx;
        }
}

TEST(VariableImportanceTest, test_perm_importance_size) {
    auto model = make_model();
    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0"), g1(dim, "env1");
    make_grids(g0, g1);

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0", "env1"};
    std::vector<int> pres_r = {2, 2, 2}, pres_c = {0, 1, 2};
    std::vector<int> abs_r = {0, 0, 0},  abs_c = {0, 1, 2};

    auto results = VariableImportance::permutation_importance(
        model, grids, names, pres_r, pres_c, abs_r, abs_c);

    EXPECT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].name, "env0");
    EXPECT_EQ(results[1].name, "env1");
}

TEST(VariableImportanceTest, test_perm_importance_sums) {
    auto model = make_model();
    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0"), g1(dim, "env1");
    make_grids(g0, g1);

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0", "env1"};
    std::vector<int> pres_r = {2, 2, 2}, pres_c = {0, 1, 2};
    std::vector<int> abs_r = {0, 0, 0},  abs_c = {0, 1, 2};

    auto results = VariableImportance::permutation_importance(
        model, grids, names, pres_r, pres_c, abs_r, abs_c);

    double total = 0.0;
    for (const auto& r : results) total += r.permutation_importance;

    bool sums_to_100 = std::fabs(total - 100.0) < 1e-4;
    bool sums_to_0   = std::fabs(total - 0.0) < 1e-4;
    EXPECT_TRUE(sums_to_100 || sums_to_0);
}

TEST(VariableImportanceTest, test_perm_importance_ranking) {
    auto model = make_model();
    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0"), g1(dim, "env1");
    make_grids(g0, g1);

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0", "env1"};
    std::vector<int> pres_r = {2, 2, 2}, pres_c = {0, 1, 2};
    std::vector<int> abs_r = {0, 0, 0},  abs_c = {0, 1, 2};

    auto results = VariableImportance::permutation_importance(
        model, grids, names, pres_r, pres_c, abs_r, abs_c);

    EXPECT_TRUE(results[0].permutation_importance >= results[1].permutation_importance);
}

TEST(VariableImportanceTest, test_percent_contribution_size) {
    auto model = make_model();
    std::vector<std::string> names = {"env0", "env1"};

    auto results = VariableImportance::percent_contribution(model, names);
    EXPECT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].name, "env0");
    EXPECT_EQ(results[1].name, "env1");
}

TEST(VariableImportanceTest, test_percent_contribution_sums) {
    auto model = make_model();
    std::vector<std::string> names = {"env0", "env1"};

    auto results = VariableImportance::percent_contribution(model, names);
    double total = 0.0;
    for (const auto& r : results) total += r.contribution;

    bool sums_to_100 = std::fabs(total - 100.0) < 1e-4;
    bool sums_to_0   = std::fabs(total - 0.0) < 1e-4;
    EXPECT_TRUE(sums_to_100 || sums_to_0);
}

TEST(VariableImportanceTest, test_invalid_inputs) {
    auto model = make_model();
    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0");

    std::vector<const Grid<float>*> grids = {&g0};
    std::vector<std::string> names = {"env0", "env1"};
    std::vector<int> pr = {0}, pc = {0}, ar = {1}, ac = {1};

    EXPECT_THROW(
        VariableImportance::permutation_importance(
            model, grids, names, pr, pc, ar, ac),
        std::invalid_argument);
}
