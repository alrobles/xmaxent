# GoogleTest-based unit tests

# Helper function to add a GTest test executable
function(add_gtest_executable test_name source_file)
    add_executable(${test_name} ${source_file})
    target_link_libraries(${test_name} maxent GTest::gtest_main)
    add_test(NAME ${test_name} COMMAND ${test_name})
endfunction()

add_gtest_executable(test_grid test_grid.cpp)
add_gtest_executable(test_sample test_sample.cpp)
add_gtest_executable(test_feature test_feature.cpp)
add_gtest_executable(test_featured_space test_featured_space.cpp)
add_gtest_executable(test_layer test_layer.cpp)
add_gtest_executable(test_csv_reader test_csv_reader.cpp)
add_gtest_executable(test_csv_writer test_csv_writer.cpp)
add_gtest_executable(test_grid_io test_grid_io.cpp)
add_gtest_executable(test_model_evaluation test_model_evaluation.cpp)
add_gtest_executable(test_projection test_projection.cpp)
add_gtest_executable(test_variable_importance test_variable_importance.cpp)
add_gtest_executable(test_response_curve test_response_curve.cpp)
add_gtest_executable(test_clamping test_clamping.cpp)
add_gtest_executable(test_novelty test_novelty.cpp)
add_gtest_executable(test_background_provider test_background_provider.cpp)
add_gtest_executable(test_caching_background_provider test_caching_background_provider.cpp)
add_gtest_executable(test_fidelity_all_features test_fidelity_all_features.cpp)

# Consistency test (standalone, not GTest-based)
add_executable(consistency_test consistency_test.cpp)
target_link_libraries(consistency_test maxent)

add_executable(test_sequential test_sequential.cpp)
target_link_libraries(test_sequential maxent)

add_executable(test_sequential_streaming test_sequential_streaming.cpp)
target_link_libraries(test_sequential_streaming maxent)

add_executable(test_sequential_lq test_sequential_lq.cpp)
target_link_libraries(test_sequential_lq maxent)

add_executable(test_sequential_streaming_lq test_sequential_streaming_lq.cpp)
target_link_libraries(test_sequential_streaming_lq maxent)

add_executable(test_sequential_lqp test_sequential_lqp.cpp)
target_link_libraries(test_sequential_lqp maxent)

add_executable(test_sequential_streaming_lqp test_sequential_streaming_lqp.cpp)
target_link_libraries(test_sequential_streaming_lqp maxent)

add_executable(test_sequential_lt test_sequential_lt.cpp)
target_link_libraries(test_sequential_lt maxent)

add_executable(test_sequential_streaming_lt test_sequential_streaming_lt.cpp)
target_link_libraries(test_sequential_streaming_lt maxent)

add_executable(test_sequential_lh test_sequential_lh.cpp)
target_link_libraries(test_sequential_lh maxent)

add_executable(test_sequential_streaming_lh test_sequential_streaming_lh.cpp)
target_link_libraries(test_sequential_streaming_lh maxent)

add_executable(test_optimizer test_optimizer.cpp)
target_link_libraries(test_optimizer maxent)

# Add tests
add_test(NAME GridTest COMMAND test_grid)
add_test(NAME SampleTest COMMAND test_sample)
add_test(NAME FeatureTest COMMAND test_feature)
add_test(NAME FeaturedSpaceTest COMMAND test_featured_space)
add_test(NAME LayerTest COMMAND test_layer)
add_test(NAME CsvReaderTest COMMAND test_csv_reader)
add_test(NAME CsvWriterTest COMMAND test_csv_writer)
add_test(NAME GridIOTest COMMAND test_grid_io)
add_test(NAME ModelEvaluationTest COMMAND test_model_evaluation)
add_test(NAME ProjectionTest COMMAND test_projection)
add_test(NAME VariableImportanceTest COMMAND test_variable_importance)
add_test(NAME ResponseCurveTest COMMAND test_response_curve)
add_test(NAME ClampingTest COMMAND test_clamping)
add_test(NAME NoveltyTest COMMAND test_novelty)
add_test(NAME BackgroundProviderTest COMMAND test_background_provider)
add_test(NAME CachingBackgroundProviderTest COMMAND test_caching_background_provider)
add_test(NAME FidelityAllFeaturesTest COMMAND test_fidelity_all_features)
add_test(NAME SequentialTest COMMAND test_sequential)
add_test(NAME SequentialStreamingTest COMMAND test_sequential_streaming)
add_test(NAME SequentialLQTest COMMAND test_sequential_lq)
add_test(NAME SequentialStreamingLQTest COMMAND test_sequential_streaming_lq)
add_test(NAME SequentialLQPTest COMMAND test_sequential_lqp)
add_test(NAME SequentialStreamingLQPTest COMMAND test_sequential_streaming_lqp)
add_test(NAME SequentialLTTest COMMAND test_sequential_lt)
add_test(NAME SequentialStreamingLTTest COMMAND test_sequential_streaming_lt)
add_test(NAME SequentialLHTest COMMAND test_sequential_lh)
add_test(NAME SequentialStreamingLHTest COMMAND test_sequential_streaming_lh)
add_test(NAME OptimizerTest COMMAND test_optimizer)

add_executable(test_smooth_features test_smooth_features.cpp)
target_link_libraries(test_smooth_features PRIVATE maxent GTest::gtest GTest::gtest_main)
add_test(NAME SmoothFeaturesTest COMMAND test_smooth_features)
