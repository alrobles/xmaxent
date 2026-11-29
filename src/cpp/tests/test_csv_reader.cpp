#include <gtest/gtest.h>
#include <fstream>
#include <string>
#include <vector>
#include <cstdio>
#include "maxent/csv_reader.hpp"

using namespace maxent;

// Helper: write a temporary file and return its path
static std::string write_temp(const std::string& name, const std::string& content) {
    std::string path = "test_tmp_" + name;
    std::ofstream out(path);
    out << content;
    out.close();
    return path;
}

class CsvReaderTest : public ::testing::Test {
protected:
    std::vector<std::string> temp_files_;

    std::string createTemp(const std::string& name, const std::string& content) {
        auto path = write_temp(name, content);
        temp_files_.push_back(path);
        return path;
    }

    void TearDown() override {
        for (const auto& f : temp_files_) {
            std::remove(f.c_str());
        }
    }
};

TEST_F(CsvReaderTest, BasicCSV) {
    std::string csv =
        "species,longitude,latitude\n"
        "oak,-118.5,36.5\n"
        "pine,-119.0,37.0\n"
        "fir,-120.1,38.2\n";
    auto path = createTemp("test_csv1.csv", csv);
    CsvReader reader(path);

    EXPECT_EQ(reader.headers().size(), 3);
    EXPECT_EQ(reader.headers()[0], "species");
    EXPECT_EQ(reader.headers()[1], "longitude");
    EXPECT_EQ(reader.headers()[2], "latitude");
    EXPECT_TRUE(reader.has_field("species"));
    EXPECT_TRUE(reader.has_field("longitude"));
    EXPECT_FALSE(reader.has_field("nonexistent"));
    EXPECT_EQ(reader.field_index("latitude"), 2);

    ASSERT_TRUE(reader.next_record());
    EXPECT_EQ(reader.get("species"), "oak");
    EXPECT_NEAR(reader.get_double("longitude"), -118.5, 1e-6);
    EXPECT_NEAR(reader.get_double("latitude"), 36.5, 1e-6);

    ASSERT_TRUE(reader.next_record());
    EXPECT_EQ(reader.get(0), "pine");

    ASSERT_TRUE(reader.next_record());
    EXPECT_EQ(reader.get("species"), "fir");

    EXPECT_FALSE(reader.next_record());
}

TEST_F(CsvReaderTest, QuotedFields) {
    std::string csv =
        "name,description,value\n"
        "\"test, item\",\"has, commas\",42.5\n"
        "normal,simple,10.0\n";
    auto path = createTemp("test_csv2.csv", csv);
    CsvReader reader(path);

    ASSERT_TRUE(reader.next_record());
    EXPECT_EQ(reader.get("name"), "test, item");
    EXPECT_EQ(reader.get("description"), "has, commas");
    EXPECT_NEAR(reader.get_double("value"), 42.5, 1e-6);

    ASSERT_TRUE(reader.next_record());
    EXPECT_EQ(reader.get("name"), "normal");
}

TEST_F(CsvReaderTest, EuropeanMode) {
    std::string csv =
        "species;lon;lat\n"
        "oak;-118,5;36,5\n"
        "pine;-119,0;37,0\n";
    auto path = createTemp("test_csv3.csv", csv);
    CsvReader reader(path);

    EXPECT_EQ(reader.headers().size(), 3);
    ASSERT_TRUE(reader.next_record());
    EXPECT_NEAR(reader.get_double("lon"), -118.5, 1e-6);
    EXPECT_NEAR(reader.get_double("lat"), 36.5, 1e-6);

    ASSERT_TRUE(reader.next_record());
    EXPECT_NEAR(reader.get_double("lon"), -119.0, 1e-6);
}

TEST_F(CsvReaderTest, ReadDoubleColumn) {
    std::string csv =
        "x,y,temperature\n"
        "1.0,2.0,25.5\n"
        "3.0,4.0,26.0\n"
        "5.0,6.0,27.5\n";
    auto path = createTemp("test_csv4.csv", csv);
    CsvReader reader(path);

    auto temps = reader.read_double_column("temperature");
    ASSERT_EQ(temps.size(), 3);
    EXPECT_NEAR(temps[0], 25.5, 1e-6);
    EXPECT_NEAR(temps[1], 26.0, 1e-6);
    EXPECT_NEAR(temps[2], 27.5, 1e-6);
}

TEST_F(CsvReaderTest, ReadAllDoubles) {
    std::string csv =
        "species,bio1,bio12\n"
        "oak,20.5,500.0\n"
        "pine,15.3,800.0\n";
    auto path = createTemp("test_csv5.csv", csv);
    CsvReader reader(path);

    auto data = reader.read_all_doubles(1);
    ASSERT_EQ(data.size(), 2);
    ASSERT_EQ(data[0].size(), 2);
    EXPECT_NEAR(data[0][0], 20.5, 1e-6);
    EXPECT_NEAR(data[0][1], 500.0, 1e-6);
    EXPECT_NEAR(data[1][0], 15.3, 1e-6);
    EXPECT_NEAR(data[1][1], 800.0, 1e-6);
}

TEST_F(CsvReaderTest, AutoCsvExtension) {
    std::string csv = "a,b\n1,2\n";
    auto path = createTemp("test_csv6.csv", csv);
    // Strip .csv to test auto-append
    std::string base = path.substr(0, path.size() - 4);

    CsvReader reader(base);
    EXPECT_EQ(reader.headers().size(), 2);
    ASSERT_TRUE(reader.next_record());
    EXPECT_EQ(reader.get(0), "1");
}

TEST_F(CsvReaderTest, SkipMalformedLines) {
    std::string csv =
        "a,b,c\n"
        "1,2,3\n"
        "4,5\n"
        "7,8,9\n";
    auto path = createTemp("test_csv7.csv", csv);
    CsvReader reader(path);

    ASSERT_TRUE(reader.next_record());
    EXPECT_EQ(reader.get(0), "1");

    ASSERT_TRUE(reader.next_record());
    EXPECT_EQ(reader.get(0), "7");

    EXPECT_FALSE(reader.next_record());
}

TEST_F(CsvReaderTest, ScientificNotation) {
    std::string csv =
        "val\n"
        "1.5e2\n"
        "-3.14e-1\n";
    auto path = createTemp("test_csv8.csv", csv);
    CsvReader reader(path);

    ASSERT_TRUE(reader.next_record());
    EXPECT_NEAR(reader.get_double(0), 150.0, 1e-6);

    ASSERT_TRUE(reader.next_record());
    EXPECT_NEAR(reader.get_double(0), -0.314, 1e-6);
}
