/*
 * Unit tests for ResponseCurve (Phase 6).
 */

#include "maxent/response_curve.hpp"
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

TEST(ResponseCurveTest, test_marginal_size) {
    auto model = make_model();
    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0"), g1(dim, "env1");
    make_grids(g0, g1);

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0", "env1"};

    auto curve = ResponseCurve::marginal(model, grids, names, 0, 50);
    EXPECT_EQ(static_cast<int>(curve.size()), 50);
}

TEST(ResponseCurveTest, test_marginal_range) {
    auto model = make_model();
    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0"), g1(dim, "env1");
    make_grids(g0, g1);

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0", "env1"};

    auto curve = ResponseCurve::marginal(model, grids, names, 0, 50);

    EXPECT_NEAR(curve.front().value, 0.0, 1e-4);
    EXPECT_NEAR(curve.back().value, 1.0, 1e-4);
}

TEST(ResponseCurveTest, test_marginal_prediction_range) {
    auto model = make_model();
    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0"), g1(dim, "env1");
    make_grids(g0, g1);

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0", "env1"};

    auto curve = ResponseCurve::marginal(model, grids, names, 0, 50);

    for (const auto& pt : curve) {
        EXPECT_TRUE(pt.prediction >= 0.0);
        EXPECT_TRUE(pt.prediction <= 1.0);
    }
}

TEST(ResponseCurveTest, test_marginal_increasing) {
    auto model = make_model();
    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0"), g1(dim, "env1");
    make_grids(g0, g1);

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0", "env1"};

    auto curve = ResponseCurve::marginal(model, grids, names, 0, 10);

    EXPECT_TRUE(curve.back().prediction > curve.front().prediction);
}

TEST(ResponseCurveTest, test_marginal_fixed) {
    auto model = make_model();
    std::vector<double> fixed = {0.5, 0.5};
    std::vector<std::string> names = {"env0", "env1"};

    auto curve = ResponseCurve::marginal_fixed(
        model, fixed, names, 0, 0.0, 1.0, 20);

    EXPECT_EQ(static_cast<int>(curve.size()), 20);
    EXPECT_NEAR(curve.front().value, 0.0, 1e-4);
    EXPECT_NEAR(curve.back().value, 1.0, 1e-4);
    for (const auto& pt : curve) {
        EXPECT_TRUE(pt.prediction >= 0.0 && pt.prediction <= 1.0);
    }
}

TEST(ResponseCurveTest, test_invalid_var_index) {
    auto model = make_model();
    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0"), g1(dim, "env1");
    make_grids(g0, g1);

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0", "env1"};

    EXPECT_THROW(ResponseCurve::marginal(model, grids, names, 5, 10), std::invalid_argument);
}

TEST(ResponseCurveTest, test_invalid_nsteps) {
    auto model = make_model();
    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0"), g1(dim, "env1");
    make_grids(g0, g1);

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0", "env1"};

    EXPECT_THROW(ResponseCurve::marginal(model, grids, names, 0, 1), std::invalid_argument);
}
