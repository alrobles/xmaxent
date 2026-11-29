#include <gtest/gtest.h>
#include "maxent/grid.hpp"

using namespace maxent;

TEST(GridTest, BasicProperties) {
    GridDimension dim(10, 10, -120.0, 35.0, 0.1);
    GridFloat grid(dim, "test_grid");

    EXPECT_EQ(grid.getRows(), 10);
    EXPECT_EQ(grid.getCols(), 10);
    EXPECT_EQ(grid.size(), 100);
    EXPECT_EQ(grid.getName(), "test_grid");
}

TEST(GridTest, SetGetValues) {
    GridDimension dim(10, 10, -120.0, 35.0, 0.1);
    GridFloat grid(dim, "test_grid");

    grid.setValue(5, 5, 42.5f);
    EXPECT_EQ(grid.getValue(5, 5), 42.5f);
    EXPECT_TRUE(grid.hasData(5, 5));
}

TEST(GridTest, NodataHandling) {
    GridDimension dim(10, 10, -120.0, 35.0, 0.1);
    GridFloat grid(dim, "test_grid");

    float nodata = grid.getNodataValue();
    grid.setValue(3, 3, nodata);
    EXPECT_FALSE(grid.hasData(3, 3));
}

TEST(GridTest, GeographicCoordinates) {
    GridDimension dim(10, 10, -120.0, 35.0, 0.1);
    GridFloat grid(dim, "test_grid");

    double lon = dim.toLon(5);
    double lat = dim.toLat(5);
    grid.setValue(5, 5, 100.0f);
    EXPECT_EQ(grid.eval(lon, lat), 100.0f);
}
