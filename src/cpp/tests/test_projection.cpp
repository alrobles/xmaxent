/*
 * Unit tests for Projection (Phase 5).
 */

#include "maxent/projection.hpp"
#include "maxent/model_evaluation.hpp"
#include "maxent/feature.hpp"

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
    auto f0 = std::make_shared<LinearFeature>(v0, "env0_linear", 0.0, 1.0);
    f0->set_var_index(0);
    features.push_back(f0);
    auto f1 = std::make_shared<LinearFeature>(v1, "env1_linear", 0.5, 0.5);
    f1->set_var_index(1);
    features.push_back(f1);

    FeaturedSpace fs(n_bg, presence_idx, features);
    fs.train(100, 0.001, 1.0);
    return fs;
}

TEST(ProjectionTest, test_project_raw) {
    auto model = make_model();

    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0_linear");
    Grid<float> g1(dim, "env1_linear");
    int idx = 0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            g0.setValue(r, c, static_cast<float>(idx / 8.0));
            g1.setValue(r, c, 0.5f);
            ++idx;
        }
    }

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0_linear", "env1_linear"};

    Grid<float> raw = Projection::project_raw(model, grids, names);
    EXPECT_EQ(raw.getDimension().nrows, 3);
    EXPECT_EQ(raw.getDimension().ncols, 3);

    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            EXPECT_TRUE(raw.getValue(r, c) > 0.0f);
}

TEST(ProjectionTest, test_project_cloglog) {
    auto model = make_model();

    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0_linear");
    Grid<float> g1(dim, "env1_linear");
    int idx = 0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            g0.setValue(r, c, static_cast<float>(idx / 8.0));
            g1.setValue(r, c, 0.5f);
            ++idx;
        }
    }

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0_linear", "env1_linear"};

    Grid<float> out = Projection::project_cloglog(model, grids, names);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) {
            float v = out.getValue(r, c);
            EXPECT_TRUE(v >= 0.0f && v <= 1.0f);
        }
}

TEST(ProjectionTest, test_project_logistic) {
    auto model = make_model();

    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0_linear");
    Grid<float> g1(dim, "env1_linear");
    int idx = 0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            g0.setValue(r, c, static_cast<float>(idx / 8.0));
            g1.setValue(r, c, 0.5f);
            ++idx;
        }
    }

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0_linear", "env1_linear"};

    Grid<float> out = Projection::project_logistic(model, grids, names);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) {
            float v = out.getValue(r, c);
            EXPECT_TRUE(v >= 0.0f && v <= 1.0f);
        }
}

TEST(ProjectionTest, test_nodata_handling) {
    auto model = make_model();

    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0_linear");
    Grid<float> g1(dim, "env1_linear");
    int idx = 0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            g0.setValue(r, c, static_cast<float>(idx / 8.0));
            g1.setValue(r, c, 0.5f);
            ++idx;
        }
    }
    g0.setValue(1, 1, g0.getNodataValue());

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0_linear", "env1_linear"};

    Grid<float> out = Projection::project_raw(model, grids, names);

    EXPECT_TRUE(!out.hasData(1, 1));
    EXPECT_TRUE(out.hasData(0, 0));
    EXPECT_TRUE(out.hasData(2, 2));
}

TEST(ProjectionTest, test_extract_predictions) {
    auto model = make_model();

    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0_linear");
    Grid<float> g1(dim, "env1_linear");
    int idx = 0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            g0.setValue(r, c, static_cast<float>(idx / 8.0));
            g1.setValue(r, c, 0.5f);
            ++idx;
        }
    }

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0_linear", "env1_linear"};

    std::vector<int> rows = {0, 1, 2};
    std::vector<int> cols = {0, 1, 2};

    auto preds = Projection::extract_predictions(model, grids, names, rows, cols);
    EXPECT_EQ(preds.size(), 3u);

    for (double p : preds)
        EXPECT_TRUE(p > 0.0);
}

TEST(ProjectionTest, test_dimension_mismatch) {
    auto model = make_model();

    GridDimension dim1(3, 3, 0.0, 0.0, 1.0);
    GridDimension dim2(4, 4, 0.0, 0.0, 1.0);
    Grid<float> g0(dim1, "env0_linear");
    Grid<float> g1(dim2, "env1_linear");

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0_linear", "env1_linear"};

    EXPECT_THROW(Projection::project_raw(model, grids, names), std::invalid_argument);
}

TEST(ProjectionTest, test_empty_grids_throws) {
    auto model = make_model();

    std::vector<const Grid<float>*> grids;
    std::vector<std::string> names;

    EXPECT_THROW(Projection::project_raw(model, grids, names), std::invalid_argument);
}

TEST(ProjectionTest, test_prediction_gradient) {
    auto model = make_model();

    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0_linear");
    Grid<float> g1(dim, "env1_linear");
    int idx = 0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            g0.setValue(r, c, static_cast<float>(idx / 8.0));
            g1.setValue(r, c, 0.5f);
            ++idx;
        }
    }

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0_linear", "env1_linear"};

    Grid<float> raw = Projection::project_raw(model, grids, names);

    EXPECT_TRUE(raw.getValue(2, 2) > raw.getValue(0, 0));
}

TEST(ProjectionTest, test_cloglog_entropy_scaling) {
    auto model = make_model();

    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0_linear");
    Grid<float> g1(dim, "env1_linear");
    int idx = 0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            g0.setValue(r, c, static_cast<float>(idx / 8.0));
            g1.setValue(r, c, 0.5f);
            ++idx;
        }
    }

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0_linear", "env1_linear"};

    Grid<float> raw     = Projection::project_raw(model, grids, names);
    Grid<float> cloglog = Projection::project_cloglog(model, grids, names);

    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double raw_val  = static_cast<double>(raw.getValue(r, c));
            double expected = 1.0 - std::exp(-raw_val);
            double actual   = static_cast<double>(cloglog.getValue(r, c));
            EXPECT_NEAR(actual, expected, 1e-5);
        }
    }
}

TEST(ProjectionTest, test_cloglog_java_entropy_scaling) {
    auto model = make_model();

    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0_linear");
    Grid<float> g1(dim, "env1_linear");
    int idx = 0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            g0.setValue(r, c, static_cast<float>(idx / 8.0));
            g1.setValue(r, c, 0.5f);
            ++idx;
        }
    }

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0_linear", "env1_linear"};

    Grid<float> raw_java     = Projection::project_raw_java(model, grids, names);
    Grid<float> cloglog_java = Projection::project_cloglog_java(model, grids, names);

    double entropy = model.get_entropy();
    double scale   = std::exp(entropy);

    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double raw_val  = static_cast<double>(raw_java.getValue(r, c));
            double expected = 1.0 - std::exp(-scale * raw_val);
            double actual   = static_cast<double>(cloglog_java.getValue(r, c));
            EXPECT_NEAR(actual, expected, 1e-5);
        }
    }
}

TEST(ProjectionTest, test_logistic_entropy_scaling) {
    auto model = make_model();

    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0_linear");
    Grid<float> g1(dim, "env1_linear");
    int idx = 0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            g0.setValue(r, c, static_cast<float>(idx / 8.0));
            g1.setValue(r, c, 0.5f);
            ++idx;
        }
    }

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0_linear", "env1_linear"};

    Grid<float> raw      = Projection::project_raw(model, grids, names);
    Grid<float> logistic = Projection::project_logistic(model, grids, names);

    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double raw_val  = static_cast<double>(raw.getValue(r, c));
            double expected = raw_val / (1.0 + raw_val);
            double actual   = static_cast<double>(logistic.getValue(r, c));
            EXPECT_NEAR(actual, expected, 1e-5);
        }
    }
}

TEST(ProjectionTest, test_logistic_java_entropy_scaling) {
    auto model = make_model();

    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "env0_linear");
    Grid<float> g1(dim, "env1_linear");
    int idx = 0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            g0.setValue(r, c, static_cast<float>(idx / 8.0));
            g1.setValue(r, c, 0.5f);
            ++idx;
        }
    }

    std::vector<const Grid<float>*> grids = {&g0, &g1};
    std::vector<std::string> names = {"env0_linear", "env1_linear"};

    Grid<float> raw_java      = Projection::project_raw_java(model, grids, names);
    Grid<float> logistic_java = Projection::project_logistic_java(model, grids, names);

    double entropy = model.get_entropy();
    double scale   = std::exp(entropy);

    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double raw_val  = static_cast<double>(raw_java.getValue(r, c));
            double scaled   = scale * raw_val;
            double expected = scaled / (1.0 + scaled);
            double actual   = static_cast<double>(logistic_java.getValue(r, c));
            EXPECT_NEAR(actual, expected, 1e-5);
        }
    }
}

TEST(ProjectionTest, test_variable_name_identity) {
    // Features built by FeatureGenerator freeze the source variable
    // names; projection must reject grids whose names do not match in
    // order — a silent re-ordering would project the wrong model.
    std::vector<std::pair<std::string, std::vector<double>>> data = {
        {"bio1", {0.1, 0.2, 0.8, 0.9}},
        {"bio2", {0.9, 0.8, 0.2, 0.1}},
    };
    FeatureConfig cfg;
    cfg.quadratic = false; cfg.product = false;
    cfg.threshold = false; cfg.hinge   = false;
    auto gen = FeatureGenerator::generate(data, cfg);
    ASSERT_EQ(gen.size(), 2u);

    std::vector<std::shared_ptr<Feature>> features;
    for (auto& f : gen)
        features.push_back(std::shared_ptr<Feature>(std::move(f)));

    FeaturedSpace model(4, {0, 1}, features);
    model.train(100, 0.001, 1.0);

    auto names = model.env_variable_names();
    ASSERT_EQ(names.size(), 2u);
    EXPECT_EQ(names[0], "bio1");
    EXPECT_EQ(names[1], "bio2");

    GridDimension dim(2, 2, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "g0"), g1(dim, "g1");
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c) {
            g0.setValue(r, c, 0.4f);
            g1.setValue(r, c, 0.6f);
        }
    std::vector<const Grid<float>*> grids = {&g0, &g1};

    // correct names -> works
    EXPECT_NO_THROW(Projection::project_raw(
        model, grids, {"bio1", "bio2"}));
    // swapped names -> rejected, not reordered
    EXPECT_THROW(Projection::project_raw(
        model, grids, {"bio2", "bio1"}), std::invalid_argument);
    // renamed -> rejected
    EXPECT_THROW(Projection::project_raw(
        model, grids, {"bio1", "precip"}), std::invalid_argument);
}

TEST(ProjectionTest, test_unnamed_features_skip_identity_check) {
    // Manually built features carry no var_name: identity cannot be
    // established, so projection falls back to count validation only.
    auto model = make_model();
    EXPECT_TRUE(model.env_variable_names().empty());

    GridDimension dim(2, 2, 0.0, 0.0, 1.0);
    Grid<float> g0(dim, "a"), g1(dim, "b");
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c) {
            g0.setValue(r, c, 0.5f);
            g1.setValue(r, c, 0.5f);
        }
    std::vector<const Grid<float>*> grids = {&g0, &g1};
    EXPECT_NO_THROW(Projection::project_raw(model, grids, {"x", "y"}));
}
