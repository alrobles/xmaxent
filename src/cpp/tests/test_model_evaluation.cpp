/*
 * Unit tests for ModelEvaluation (Phase 5).
 */

#include "maxent/model_evaluation.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <vector>

using namespace maxent;

TEST(ModelEvaluationTest, test_basic_stats) {
    std::vector<double> x = {2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0};
    double m = ModelEvaluation::mean(x);
    EXPECT_NEAR(m, 5.0, 1e-6);

    double v = ModelEvaluation::variance(x);
    EXPECT_NEAR(v, 4.0, 1e-6);

    double s = ModelEvaluation::stddev(x);
    EXPECT_NEAR(s, 2.0, 1e-6);

    EXPECT_EQ(ModelEvaluation::mean({}), 0.0);
    EXPECT_EQ(ModelEvaluation::variance({}), 0.0);
    EXPECT_EQ(ModelEvaluation::stddev({}), 0.0);
}

TEST(ModelEvaluationTest, test_correlation) {
    std::vector<double> x = {1, 2, 3, 4, 5};
    std::vector<double> y = {2, 4, 6, 8, 10};
    double r = ModelEvaluation::correlation(x, y);
    EXPECT_NEAR(r, 1.0, 1e-9);

    std::vector<double> yn = {10, 8, 6, 4, 2};
    r = ModelEvaluation::correlation(x, yn);
    EXPECT_NEAR(r, -1.0, 1e-9);

    std::vector<double> yc = {5, 5, 5, 5, 5};
    r = ModelEvaluation::correlation(x, yc);
    EXPECT_NEAR(r, 0.0, 1e-9);
}

TEST(ModelEvaluationTest, test_correlation_mismatch) {
    std::vector<double> x = {1, 2, 3};
    std::vector<double> y = {1, 2};
    EXPECT_THROW(ModelEvaluation::correlation(x, y), std::invalid_argument);
}

TEST(ModelEvaluationTest, test_auc_perfect) {
    std::vector<double> presence = {0.8, 0.9, 1.0};
    std::vector<double> absence  = {0.1, 0.2, 0.3};
    double max_k, max_kt;
    double auc = ModelEvaluation::auc(presence, absence, &max_k, &max_kt);
    EXPECT_NEAR(auc, 1.0, 1e-6);
}

TEST(ModelEvaluationTest, test_auc_random) {
    std::vector<double> presence = {0.5, 0.5, 0.5};
    std::vector<double> absence  = {0.5, 0.5, 0.5};
    double auc = ModelEvaluation::auc(presence, absence);
    EXPECT_NEAR(auc, 0.5, 1e-6);
}

TEST(ModelEvaluationTest, test_auc_empty) {
    double auc = ModelEvaluation::auc({}, {0.1, 0.2});
    EXPECT_NEAR(auc, 0.5, 1e-6);
    auc = ModelEvaluation::auc({0.9}, {});
    EXPECT_NEAR(auc, 0.5, 1e-6);
}

TEST(ModelEvaluationTest, test_auc_partial) {
    std::vector<double> presence = {0.6, 0.7, 0.8};
    std::vector<double> absence  = {0.3, 0.5, 0.65};
    double mk, mkt;
    double auc = ModelEvaluation::auc(presence, absence, &mk, &mkt);
    EXPECT_TRUE(auc > 0.5 && auc < 1.0);
    EXPECT_TRUE(mk >= 0.0);
}

TEST(ModelEvaluationTest, test_logloss) {
    std::vector<double> p = {1.0, 1.0};
    std::vector<double> a = {0.0, 0.0};
    double ll = ModelEvaluation::logloss(p, a);
    EXPECT_NEAR(ll, 0.0, 1e-9);

    std::vector<double> p2 = {0.0};
    std::vector<double> a2 = {1.0};
    double ll2 = ModelEvaluation::logloss(p2, a2);
    EXPECT_TRUE(ll2 > 0.0);
    EXPECT_NEAR(ll2, 20.0, 1e-6);
}

TEST(ModelEvaluationTest, test_square_error) {
    std::vector<double> p = {1.0, 1.0};
    std::vector<double> a = {0.0, 0.0};
    double se = ModelEvaluation::square_error(p, a);
    EXPECT_NEAR(se, 0.0, 1e-6);

    std::vector<double> p2 = {0.0, 0.0};
    std::vector<double> a2 = {1.0, 1.0};
    double se2 = ModelEvaluation::square_error(p2, a2);
    EXPECT_NEAR(se2, 1.0, 1e-6);

    std::vector<double> p3 = {0.5};
    std::vector<double> a3 = {0.5};
    double se3 = ModelEvaluation::square_error(p3, a3);
    EXPECT_NEAR(se3, 0.25, 1e-6);
}

TEST(ModelEvaluationTest, test_misclassification) {
    std::vector<double> p = {0.8, 0.9};
    std::vector<double> a = {0.1, 0.2};
    double mc = ModelEvaluation::misclassification(p, a);
    EXPECT_NEAR(mc, 0.0, 1e-6);

    std::vector<double> p2 = {0.1, 0.2};
    std::vector<double> a2 = {0.8, 0.9};
    double mc2 = ModelEvaluation::misclassification(p2, a2);
    EXPECT_NEAR(mc2, 1.0, 1e-6);
}

TEST(ModelEvaluationTest, test_kappa) {
    double k = ModelEvaluation::kappa(0, 5, 5, 5);
    EXPECT_NEAR(k, 1.0, 1e-6);

    double k2 = ModelEvaluation::kappa(0, 0, 5, 5);
    EXPECT_NEAR(k2, 0.0, 1e-6);
}

TEST(ModelEvaluationTest, test_evaluate) {
    std::vector<double> presence = {0.9, 0.85, 0.95};
    std::vector<double> absence  = {0.1, 0.15, 0.2};

    EvalResult res = ModelEvaluation::evaluate(presence, absence);

    EXPECT_NEAR(res.auc, 1.0, 1e-6);
    EXPECT_TRUE(res.correlation > 0.0);
    EXPECT_TRUE(res.square_error < 0.1);
    EXPECT_TRUE(res.logloss > 0.0);
    EXPECT_EQ(res.misclassification, 0.0);
    EXPECT_NEAR(res.prevalence, 0.5, 1e-6);
    EXPECT_TRUE(res.max_kappa >= 0.0);
}
