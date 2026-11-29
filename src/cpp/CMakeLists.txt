cmake_minimum_required(VERSION 3.15)
project(MaxentCPP VERSION 0.1.0 LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Options
option(BUILD_TESTS "Build unit tests" ON)
option(BUILD_SHARED_LIBS "Build shared libraries" ON)

# Find dependencies
if(DEFINED EIGEN3_INCLUDE_DIR)
    message(STATUS "Using EIGEN3_INCLUDE_DIR: ${EIGEN3_INCLUDE_DIR}")
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    set_target_properties(Eigen3::Eigen PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${EIGEN3_INCLUDE_DIR}")
else()
    find_package(Eigen3 REQUIRED NO_MODULE)
endif()

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

# Source files
set(MAXENT_SOURCES
    src/sample.cpp
    src/grid.cpp
    src/grid_dimension.cpp
    src/featured_space.cpp
    src/layer.cpp
    src/csv_reader.cpp
    src/csv_writer.cpp
    src/grid_io.cpp
    src/model_evaluation.cpp
    src/projection.cpp
    src/variable_importance.cpp
    src/response_curve.cpp
    src/clamping.cpp
    src/novelty.cpp
)

# Create library
add_library(maxent ${MAXENT_SOURCES})
target_link_libraries(maxent PUBLIC Eigen3::Eigen)

# Set include directories for the library
target_include_directories(maxent PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Tests
if(BUILD_TESTS)
    enable_testing()

    # Fetch GoogleTest
    include(FetchContent)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
    )
    # Prevent GoogleTest from overriding our compiler/linker options
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    add_subdirectory(tests)
endif()

# Tools — Phase C stepwise-proof CLI for maxent::Sequential.
# Emits a per-iteration (loss, entropy, lambdas) CSV matching the schema of
# maxentcppCompTest/inst/extdata/{,asym/}trajectory_java.csv so that the
# stepwise numerical-equivalence claim can be verified offline via
# maxentcppCompTest/tools/compare_trajectories.py.
add_executable(trajectory_cpp_seq tools/trajectory_cpp_seq.cpp)
target_link_libraries(trajectory_cpp_seq PRIVATE maxent)
target_include_directories(trajectory_cpp_seq PRIVATE include)

# Installation
install(TARGETS maxent
    EXPORT MaxentTargets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY include/ DESTINATION include)
