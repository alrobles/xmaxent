#include <gtest/gtest.h>
#include <fstream>
#include <string>
#include <vector>
#include <cstdio>
#include "maxent/grid_io.hpp"

using namespace maxent;

// Helper: write a simple ASC file
static void write_sample_asc(const std::string& path,
                              int nrows, int ncols,
                              double xll, double yll, double cellsize,
                              int nodata,
                              const std::vector<std::vector<float>>& data) {
    std::ofstream out(path);
    out << "ncols         " << ncols << "\n";
    out << "nrows         " << nrows << "\n";
    out << "xllcorner     " << xll << "\n";
    out << "yllcorner     " << yll << "\n";
    out << "cellsize      " << cellsize << "\n";
    out << "NODATA_value  " << nodata << "\n";
    for (int i = 0; i < nrows; ++i) {
        for (int j = 0; j < ncols; ++j) {
            if (j > 0) out << " ";
            out << data[i][j];
        }
        out << "\n";
    }
    out.close();
}

class GridIOTest : public ::testing::Test {
protected:
    std::vector<std::string> temp_files_;

    std::string tempPath(const std::string& name) {
        std::string path = "test_tmp_gridio_" + name;
        temp_files_.push_back(path);
        return path;
    }

    void TearDown() override {
        for (const auto& f : temp_files_) {
            std::remove(f.c_str());
        }
    }
};

TEST_F(GridIOTest, ReadASC) {
    int nrows = 3, ncols = 4;
    std::vector<std::vector<float>> data = {
        {1.0f, 2.0f, 3.0f, -9999.0f},
        {5.0f, 6.0f, -9999.0f, 8.0f},
        {9.0f, 10.0f, 11.0f, 12.0f}
    };
    std::string path = tempPath("asc1.asc");
    write_sample_asc(path, nrows, ncols, -120.0, 35.0, 0.5, -9999, data);

    auto grid = GridIO::read_asc(path);

    EXPECT_EQ(grid.getRows(), 3);
    EXPECT_EQ(grid.getCols(), 4);
    EXPECT_NEAR(grid.getDimension().xll, -120.0, 1e-4);
    EXPECT_NEAR(grid.getDimension().yll, 35.0, 1e-4);
    EXPECT_NEAR(grid.getDimension().cellsize, 0.5, 1e-4);
    EXPECT_NEAR(grid.getNodataValue(), -9999.0f, 1e-4);

    EXPECT_NEAR(grid.getValue(0, 0), 1.0f, 1e-4);
    EXPECT_NEAR(grid.getValue(0, 1), 2.0f, 1e-4);
    EXPECT_NEAR(grid.getValue(1, 1), 6.0f, 1e-4);
    EXPECT_NEAR(grid.getValue(2, 3), 12.0f, 1e-4);

    EXPECT_FALSE(grid.hasData(0, 3));
    EXPECT_FALSE(grid.hasData(1, 2));
    EXPECT_TRUE(grid.hasData(0, 0));

    EXPECT_EQ(grid.getName(), "test_tmp_gridio_asc1");
}

TEST_F(GridIOTest, WriteReadRoundTrip) {
    GridDimension dim(5, 4, -118.0, 34.0, 0.25);
    GridFloat grid(dim, "temperature", -9999.0f);

    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 4; ++j) {
            grid.setValue(i, j, static_cast<float>(i * 10 + j));
        }
    }
    grid.setValue(2, 2, -9999.0f);

    std::string path = tempPath("asc2.asc");
    GridIO::write_asc(grid, path, false);

    auto grid2 = GridIO::read_asc(path);

    EXPECT_EQ(grid2.getRows(), 5);
    EXPECT_EQ(grid2.getCols(), 4);
    EXPECT_NEAR(grid2.getDimension().xll, -118.0, 1e-4);
    EXPECT_NEAR(grid2.getDimension().yll, 34.0, 1e-4);
    EXPECT_NEAR(grid2.getDimension().cellsize, 0.25, 1e-4);

    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (i == 2 && j == 2) {
                EXPECT_FALSE(grid2.hasData(i, j));
            } else {
                EXPECT_NEAR(grid2.getValue(i, j), grid.getValue(i, j), 1e-4);
            }
        }
    }
}

TEST_F(GridIOTest, GridDoubleWriteRead) {
    GridDimension dim(3, 3, 0.0, 0.0, 1.0);
    GridDouble grid(dim, "elevation", -9999.0);

    grid.setValue(0, 0, 100.123456789);
    grid.setValue(0, 1, 200.987654321);
    grid.setValue(0, 2, -9999.0);
    grid.setValue(1, 0, 300.0);
    grid.setValue(1, 1, 400.5);
    grid.setValue(1, 2, 500.75);
    grid.setValue(2, 0, 600.0);
    grid.setValue(2, 1, 700.0);
    grid.setValue(2, 2, 800.0);

    std::string path = tempPath("asc3.asc");
    GridIO::write_asc(grid, path, false);

    auto grid2 = GridIO::read_asc_double(path);
    EXPECT_EQ(grid2.getRows(), 3);
    EXPECT_EQ(grid2.getCols(), 3);
    EXPECT_NEAR(grid2.getValue(0, 0), 100.1235, 0.01);
    EXPECT_FALSE(grid2.hasData(0, 2));
    EXPECT_NEAR(grid2.getValue(1, 1), 400.5, 1e-4);
}

TEST_F(GridIOTest, GridIntWriteRead) {
    GridDimension dim(2, 3, 0.0, 0.0, 1.0);
    GridInt grid(dim, "landcover", -9999);

    grid.setValue(0, 0, 1);
    grid.setValue(0, 1, 2);
    grid.setValue(0, 2, 3);
    grid.setValue(1, 0, -9999);
    grid.setValue(1, 1, 5);
    grid.setValue(1, 2, 6);

    std::string path = tempPath("asc4.asc");
    GridIO::write_asc(grid, path);

    auto grid2 = GridIO::read_asc(path);
    EXPECT_EQ(grid2.getRows(), 2);
    EXPECT_EQ(grid2.getCols(), 3);
    EXPECT_NEAR(grid2.getValue(0, 0), 1.0f, 1e-4);
    EXPECT_NEAR(grid2.getValue(0, 2), 3.0f, 1e-4);
    EXPECT_FALSE(grid2.hasData(1, 0));
    EXPECT_NEAR(grid2.getValue(1, 1), 5.0f, 1e-4);
}

TEST_F(GridIOTest, ReadGridAutoDetect) {
    int nrows = 2, ncols = 2;
    std::vector<std::vector<float>> data = {
        {1.0f, 2.0f},
        {3.0f, 4.0f}
    };
    std::string path = tempPath("asc5.asc");
    write_sample_asc(path, nrows, ncols, 0.0, 0.0, 1.0, -9999, data);

    auto grid = GridIO::read_grid(path);
    EXPECT_EQ(grid.getRows(), 2);
    EXPECT_NEAR(grid.getValue(0, 0), 1.0f, 1e-4);
    EXPECT_NEAR(grid.getValue(1, 1), 4.0f, 1e-4);
}

TEST_F(GridIOTest, DecimalCommaHandling) {
    std::string path = tempPath("asc6.asc");
    std::ofstream out(path);
    out << "ncols         2\n";
    out << "nrows         2\n";
    out << "xllcorner     0,0\n";
    out << "yllcorner     0,0\n";
    out << "cellsize      1,0\n";
    out << "NODATA_value  -9999\n";
    out << "1,5 2,5\n";
    out << "3,5 4,5\n";
    out.close();

    auto grid = GridIO::read_asc(path);
    EXPECT_NEAR(grid.getValue(0, 0), 1.5f, 1e-4);
    EXPECT_NEAR(grid.getValue(0, 1), 2.5f, 1e-4);
    EXPECT_NEAR(grid.getValue(1, 0), 3.5f, 1e-4);
    EXPECT_NEAR(grid.getValue(1, 1), 4.5f, 1e-4);
}

TEST_F(GridIOTest, CountData) {
    int nrows = 2, ncols = 3;
    std::vector<std::vector<float>> data = {
        {1.0f, -9999.0f, 3.0f},
        {-9999.0f, 5.0f, 6.0f}
    };
    std::string path = tempPath("asc7.asc");
    write_sample_asc(path, nrows, ncols, 0.0, 0.0, 1.0, -9999, data);

    auto grid = GridIO::read_asc(path);
    EXPECT_EQ(grid.countData(), 4);
}

TEST_F(GridIOTest, MissingFileError) {
    EXPECT_THROW(GridIO::read_asc("nonexistent_grid_file.asc"), std::runtime_error);
}

TEST_F(GridIOTest, UnsupportedFormatError) {
    EXPECT_THROW(GridIO::read_grid("test.xyz"), std::runtime_error);
}

TEST_F(GridIOTest, ScientificNotation) {
    GridDimension dim(2, 2, 0.0, 0.0, 1.0);
    GridFloat grid(dim, "sci", -9999.0f);
    grid.setValue(0, 0, 0.000123f);
    grid.setValue(0, 1, 1.5e6f);
    grid.setValue(1, 0, -0.0042f);
    grid.setValue(1, 1, 99.99f);

    std::string path = tempPath("asc10.asc");
    GridIO::write_asc(grid, path, true);

    auto grid2 = GridIO::read_asc(path);
    EXPECT_NEAR(grid2.getValue(0, 0), 0.000123f, 1e-6);
    EXPECT_NEAR(grid2.getValue(0, 1), 1.5e6f, 100.0);
    EXPECT_NEAR(grid2.getValue(1, 0), -0.0042f, 1e-5);
    EXPECT_NEAR(grid2.getValue(1, 1), 99.99f, 0.01);
}
