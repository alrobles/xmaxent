#include <gtest/gtest.h>
#include <fstream>
#include <string>
#include <cstdio>
#include "maxent/csv_writer.hpp"
#include "maxent/csv_reader.hpp"

using namespace maxent;

class CsvWriterTest : public ::testing::Test {
protected:
    std::vector<std::string> temp_files_;

    std::string tempPath(const std::string& name) {
        std::string path = "test_tmp_csvw_" + name;
        temp_files_.push_back(path);
        return path;
    }

    void TearDown() override {
        for (const auto& f : temp_files_) {
            std::remove(f.c_str());
        }
    }
};

TEST_F(CsvWriterTest, BasicWriteRead) {
    std::string path = tempPath("1.csv");
    {
        CsvWriter writer(path);
        writer.print("species", "oak");
        writer.print("longitude", -118.5);
        writer.print("latitude", 36.5);
        writer.println();

        writer.print("species", "pine");
        writer.print("longitude", -119.0);
        writer.print("latitude", 37.0);
        writer.println();
        writer.close();
    }

    CsvReader reader(path);
    EXPECT_EQ(reader.headers().size(), 3);
    EXPECT_EQ(reader.headers()[0], "species");

    ASSERT_TRUE(reader.next_record());
    EXPECT_EQ(reader.get("species"), "oak");
    EXPECT_NEAR(reader.get_double("longitude"), -118.5, 1e-4);

    ASSERT_TRUE(reader.next_record());
    EXPECT_EQ(reader.get("species"), "pine");
    EXPECT_NEAR(reader.get_double("latitude"), 37.0, 1e-4);

    EXPECT_FALSE(reader.next_record());
}

TEST_F(CsvWriterTest, IntegerValues) {
    std::string path = tempPath("2.csv");
    {
        CsvWriter writer(path);
        writer.print("id", 1);
        writer.print("count", 42);
        writer.println();

        writer.print("id", 2);
        writer.print("count", 100);
        writer.println();
        writer.close();
    }

    CsvReader reader(path);
    ASSERT_TRUE(reader.next_record());
    EXPECT_EQ(reader.get("id"), "1");
    EXPECT_EQ(reader.get("count"), "42");

    ASSERT_TRUE(reader.next_record());
    EXPECT_EQ(reader.get("id"), "2");
    EXPECT_EQ(reader.get("count"), "100");
}

TEST_F(CsvWriterTest, CommaQuoting) {
    std::string path = tempPath("3.csv");
    {
        CsvWriter writer(path);
        writer.print("name", std::string("has, comma"));
        writer.print("val", 1.0);
        writer.println();
        writer.close();
    }

    CsvReader reader(path);
    ASSERT_TRUE(reader.next_record());
    EXPECT_EQ(reader.get("name"), "has, comma");
}

TEST_F(CsvWriterTest, EmptyRowsSkipped) {
    std::string path = tempPath("4.csv");
    {
        CsvWriter writer(path);
        writer.print("a", 1);
        writer.println();
        writer.println();  // empty row - should be skipped
        writer.print("a", 2);
        writer.println();
        writer.close();
    }

    CsvReader reader(path);
    ASSERT_TRUE(reader.next_record());
    EXPECT_EQ(reader.get(0), "1");
    ASSERT_TRUE(reader.next_record());
    EXPECT_EQ(reader.get(0), "2");
    EXPECT_FALSE(reader.next_record());
}

TEST_F(CsvWriterTest, ColumnAccess) {
    std::string path = tempPath("5.csv");
    CsvWriter writer(path);
    writer.print("x", 1.0);
    writer.print("y", 2.0);
    writer.println();
    writer.close();

    EXPECT_EQ(writer.columns().size(), 2);
    EXPECT_EQ(writer.columns()[0], "x");
    EXPECT_EQ(writer.columns()[1], "y");
}
