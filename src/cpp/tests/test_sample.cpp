#include <gtest/gtest.h>
#include "maxent/sample.hpp"

using namespace maxent;

TEST(SampleTest, BasicProperties) {
    Sample sample(0, 50, 50, 36.5, -118.5, "test_sample");

    EXPECT_EQ(sample.getPoint(), 0);
    EXPECT_EQ(sample.getRow(), 50);
    EXPECT_EQ(sample.getCol(), 50);
    EXPECT_EQ(sample.getLat(), 36.5);
    EXPECT_EQ(sample.getLon(), -118.5);
    EXPECT_EQ(sample.getName(), "test_sample");
}

TEST(SampleTest, FeatureMap) {
    Sample sample(0, 50, 50, 36.5, -118.5, "test_sample");

    sample.setFeature("temperature", 25.5);
    sample.setFeature("precipitation", 100.0);

    EXPECT_TRUE(sample.hasFeature("temperature"));
    EXPECT_EQ(sample.getFeature("temperature"), 25.5);
    EXPECT_EQ(sample.getFeature("precipitation"), 100.0);
    EXPECT_FALSE(sample.hasFeature("elevation"));
    EXPECT_EQ(sample.getFeature("elevation", -999.0), -999.0);
}

TEST(SampleTest, RowColFromCoordinates) {
    GridDimension dim(100, 100, -120.0, 35.0, 0.1);
    Sample sample(0, 50, 50, 36.5, -118.5, "test_sample");

    int calc_row = sample.getRow(dim);
    int calc_col = sample.getCol(dim);
    // Verify calculated values are reasonable (within grid bounds)
    EXPECT_GE(calc_row, 0);
    EXPECT_GE(calc_col, 0);
}
