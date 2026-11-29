#include <gtest/gtest.h>
#include <vector>
#include <memory>
#include "maxent/feature.hpp"

using namespace maxent;

TEST(FeatureTest, LinearFeature) {
    auto vals = std::make_shared<std::vector<double>>(
        std::vector<double>{0.0, 5.0, 10.0, 3.0});
    LinearFeature lf(vals, "temp_linear", 0.0, 10.0);

    EXPECT_EQ(lf.type(), "linear");
    EXPECT_EQ(lf.name(), "temp_linear");
    EXPECT_EQ(lf.size(), 4);

    EXPECT_NEAR(lf.eval(0), 0.0, 1e-9);
    EXPECT_NEAR(lf.eval(1), 0.5, 1e-9);
    EXPECT_NEAR(lf.eval(2), 1.0, 1e-9);
    EXPECT_NEAR(lf.eval(3), 0.3, 1e-9);
}

TEST(FeatureTest, LinearFeatureFlat) {
    auto vals = std::make_shared<std::vector<double>>(
        std::vector<double>{0.0, 5.0, 10.0, 3.0});
    LinearFeature lf_flat(vals, "flat", 5.0, 5.0);
    EXPECT_NEAR(lf_flat.eval(0), 0.0, 1e-9);
    EXPECT_NEAR(lf_flat.eval(1), 0.0, 1e-9);
}

TEST(FeatureTest, QuadraticFeature) {
    auto vals = std::make_shared<std::vector<double>>(
        std::vector<double>{0.0, 5.0, 10.0});
    QuadraticFeature qf(vals, "temp_quadratic", 0.0, 10.0);

    EXPECT_EQ(qf.type(), "quadratic");
    EXPECT_NEAR(qf.eval(0), 0.0, 1e-9);
    EXPECT_NEAR(qf.eval(1), 0.25, 1e-9);
    EXPECT_NEAR(qf.eval(2), 1.0, 1e-9);
}

TEST(FeatureTest, QuadraticFeatureFlat) {
    auto vals = std::make_shared<std::vector<double>>(
        std::vector<double>{0.0, 5.0, 10.0});
    QuadraticFeature qf_flat(vals, "flat", 5.0, 5.0);
    EXPECT_NEAR(qf_flat.eval(0), 0.0, 1e-9);
}

TEST(FeatureTest, ProductFeature) {
    auto v1 = std::make_shared<std::vector<double>>(
        std::vector<double>{0.0, 5.0, 10.0});
    auto v2 = std::make_shared<std::vector<double>>(
        std::vector<double>{0.0, 2.0, 4.0});
    ProductFeature pf(v1, v2, "temp_x_prec", 0.0, 10.0, 0.0, 4.0);

    EXPECT_EQ(pf.type(), "product");
    EXPECT_NEAR(pf.eval(0), 0.0, 1e-9);
    EXPECT_NEAR(pf.eval(1), 0.25, 1e-9);
    EXPECT_NEAR(pf.eval(2), 1.0, 1e-9);
}

TEST(FeatureTest, ThresholdFeature) {
    auto vals = std::make_shared<std::vector<double>>(
        std::vector<double>{1.0, 5.0, 10.0, 5.0});
    ThresholdFeature tf(vals, "temp_threshold", 5.0);

    EXPECT_EQ(tf.type(), "threshold");
    EXPECT_NEAR(tf.eval(0), 0.0, 1e-9);
    EXPECT_NEAR(tf.eval(1), 1.0, 1e-9);
    EXPECT_NEAR(tf.eval(2), 1.0, 1e-9);
    EXPECT_NEAR(tf.eval(3), 1.0, 1e-9);
    EXPECT_NEAR(tf.threshold(), 5.0, 1e-9);
}

TEST(FeatureTest, HingeForward) {
    auto vals = std::make_shared<std::vector<double>>(
        std::vector<double>{0.0, 5.0, 10.0, 3.0});
    HingeFeature hf(vals, "temp_hinge", 2.0, 8.0, false);

    EXPECT_EQ(hf.type(), "hinge");
    EXPECT_FALSE(hf.is_reverse());
    EXPECT_NEAR(hf.min_knot(), 2.0, 1e-9);
    EXPECT_NEAR(hf.max_knot(), 8.0, 1e-9);

    EXPECT_NEAR(hf.eval(0), 0.0, 1e-9);
    EXPECT_NEAR(hf.eval(1), 0.5, 1e-9);
    EXPECT_NEAR(hf.eval(2), 8.0 / 6.0, 1e-9);
    EXPECT_NEAR(hf.eval(3), 1.0 / 6.0, 1e-9);
}

TEST(FeatureTest, HingeReverse) {
    auto vals = std::make_shared<std::vector<double>>(
        std::vector<double>{0.0, 5.0, 10.0, 8.0});
    HingeFeature rhf(vals, "temp_rev_hinge", 2.0, 8.0, true);

    EXPECT_EQ(rhf.type(), "reverse_hinge");
    EXPECT_TRUE(rhf.is_reverse());

    EXPECT_NEAR(rhf.eval(0), 8.0 / 6.0, 1e-9);
    EXPECT_NEAR(rhf.eval(1), 0.5, 1e-9);
    EXPECT_NEAR(rhf.eval(2), 0.0, 1e-9);
    EXPECT_NEAR(rhf.eval(3), 0.0, 1e-9);
}

TEST(FeatureTest, HingeInvalidKnots) {
    auto vals = std::make_shared<std::vector<double>>(
        std::vector<double>{1.0, 2.0});
    EXPECT_THROW(HingeFeature(vals, "bad", 5.0, 3.0), std::invalid_argument);
}

TEST(FeatureTest, FeatureGenerator) {
    std::vector<std::pair<std::string, std::vector<double>>> data = {
        {"temp",  {0.0, 5.0, 10.0, 3.0, 7.0}},
        {"prec",  {100.0, 200.0, 150.0, 50.0, 300.0}}
    };

    FeatureGenerator::Config cfg;
    cfg.linear    = true;
    cfg.quadratic = true;
    cfg.product   = true;
    cfg.threshold = true;
    cfg.hinge     = true;
    cfg.n_thresholds = 3;
    cfg.n_hinges     = 2;

    auto features = FeatureGenerator::generate(data, cfg);

    std::size_t expected = 9 * 2 + 1;
    EXPECT_EQ(features.size(), expected);

    bool has_linear = false, has_quad = false, has_product = false;
    bool has_threshold = false, has_hinge = false, has_rev_hinge = false;
    for (const auto& f : features) {
        if (f->type() == "linear")        has_linear    = true;
        if (f->type() == "quadratic")     has_quad      = true;
        if (f->type() == "product")       has_product   = true;
        if (f->type() == "threshold")     has_threshold = true;
        if (f->type() == "hinge")         has_hinge     = true;
        if (f->type() == "reverse_hinge") has_rev_hinge = true;
    }
    EXPECT_TRUE(has_linear);
    EXPECT_TRUE(has_quad);
    EXPECT_TRUE(has_product);
    EXPECT_TRUE(has_threshold);
    EXPECT_TRUE(has_hinge);
    EXPECT_TRUE(has_rev_hinge);
}

TEST(FeatureTest, FeatureGeneratorLinearOnly) {
    std::vector<std::pair<std::string, std::vector<double>>> data = {
        {"elev", {100.0, 200.0, 300.0}}
    };
    FeatureGenerator::Config cfg;
    cfg.linear    = true;
    cfg.quadratic = false;
    cfg.product   = false;
    cfg.threshold = false;
    cfg.hinge     = false;

    auto features = FeatureGenerator::generate(data, cfg);
    EXPECT_EQ(features.size(), 1);
    EXPECT_EQ(features[0]->type(), "linear");
}

TEST(FeatureTest, FeatureGeneratorConstantVariable) {
    std::vector<std::pair<std::string, std::vector<double>>> data = {
        {"const", {5.0, 5.0, 5.0}}
    };
    FeatureGenerator::Config cfg;
    cfg.linear    = true;
    cfg.quadratic = true;
    cfg.product   = false;
    cfg.threshold = true;
    cfg.hinge     = true;
    cfg.n_thresholds = 5;
    cfg.n_hinges     = 5;

    auto features = FeatureGenerator::generate(data, cfg);
    EXPECT_EQ(features.size(), 2);
}
