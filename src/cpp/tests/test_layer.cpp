#include <gtest/gtest.h>
#include <string>
#include "maxent/layer.hpp"

using namespace maxent;

TEST(LayerTest, DefaultConstruction) {
    Layer l;
    EXPECT_TRUE(l.name().empty());
    EXPECT_EQ(l.type(), Layer::UNKNOWN);
    EXPECT_EQ(l.type_name(), "Unknown");
}

TEST(LayerTest, NameAndIntType) {
    Layer l("bio1", Layer::CONTINUOUS);
    EXPECT_EQ(l.name(), "bio1");
    EXPECT_EQ(l.type(), Layer::CONTINUOUS);
    EXPECT_EQ(l.type_name(), "Continuous");
}

TEST(LayerTest, NameAndStringType) {
    Layer l("precip", "Categorical");
    EXPECT_EQ(l.name(), "precip");
    EXPECT_EQ(l.type(), Layer::CATEGORICAL);
}

TEST(LayerTest, CaseInsensitiveType) {
    Layer l("mask_layer", "MASK");
    EXPECT_EQ(l.type(), Layer::MASK);

    l.set_type("bias");
    EXPECT_EQ(l.type(), Layer::BIAS);

    l.set_type("Probability");
    EXPECT_EQ(l.type(), Layer::PROBABILITY);

    l.set_type("cumulative");
    EXPECT_EQ(l.type(), Layer::CUMULATIVE);

    l.set_type("debiasavg");
    EXPECT_EQ(l.type(), Layer::DEBIAS_AVG);
}

TEST(LayerTest, UnknownTypeString) {
    Layer l("unknown", "SomethingElse");
    EXPECT_EQ(l.type(), Layer::UNKNOWN);
}

TEST(LayerTest, AllTypeNames) {
    EXPECT_EQ(Layer::type_name(0), "Unknown");
    EXPECT_EQ(Layer::type_name(1), "Continuous");
    EXPECT_EQ(Layer::type_name(2), "Categorical");
    EXPECT_EQ(Layer::type_name(3), "Bias");
    EXPECT_EQ(Layer::type_name(4), "Mask");
    EXPECT_EQ(Layer::type_name(5), "Probability");
    EXPECT_EQ(Layer::type_name(6), "Cumulative");
    EXPECT_EQ(Layer::type_name(7), "DebiasAvg");
    EXPECT_EQ(Layer::type_name(99), "Unknown");
}

TEST(LayerTest, NameFromPath) {
    EXPECT_EQ(Layer::name_from_path("/data/bio1.asc"), "bio1");
    EXPECT_EQ(Layer::name_from_path("C:\\data\\precip.grd"), "precip");
    EXPECT_EQ(Layer::name_from_path("temperature.tif"), "temperature");
    EXPECT_EQ(Layer::name_from_path("noext"), "noext");
    EXPECT_EQ(Layer::name_from_path("/path/to/elev.bil"), "elev");
}

TEST(LayerTest, SetName) {
    Layer l("old", Layer::CONTINUOUS);
    l.set_name("new_name");
    EXPECT_EQ(l.name(), "new_name");
}
