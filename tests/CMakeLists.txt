# Minimum CMake version 3.25.2 for CUDA --std=c++20
cmake_minimum_required(VERSION 3.25.2...4.3.0 FATAL_ERROR)


# Option to enable GTEST_DISCOVER if tests or tests_dev are enabled. Defaults to off due to runtime increase
cmake_dependent_option(FLAMEGPU_ENABLE_GTEST_DISCOVER "Enable GTEST_DISCOVER for more detailed ctest output without -VV. This dramatically increases test suite runtime to CUDA context initialisation." OFF "FLAMEGPU_BUILD_TESTS OR FLAMEGPU_BUILD_TESTS_DEV" OFF)

# Only Do anything if FLAMEGPU_BUILD_TESTS or FLAMEGPU_BUILD_TESTS_DEV is set.
if(NOT (FLAMEGPU_BUILD_TESTS OR FLAMEGPU_BUILD_TESTS_DEV))
    message(FATAL_ERROR "${CMAKE_CURRENT_LIST_FILE} requires FLAMEGPU_BUILD_TESTS or FLAMEGPU_BUILD_TESTS_DEV to be ON")
endif()

# Define the source files early, prior to projects.
# Prepare source files for the tests target
SET(TESTS_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/detail/gpu/test_device_name.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/detail/gpu/cuda/test_compute_capability.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/detail/test_cuda.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/detail/test_wddm.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/detail/test_dependency_versions.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/detail/test_multi_thread_device.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/detail/test_numeric.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/detail/test_CUDAEventTimer.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/detail/test_GPUEventTimer.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/detail/test_SteadyClockTimer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/detail/test_cxxname.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/detail/test_rtc_multi_thread_device.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/exception/test_flamegpu_exception.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/exception/test_device_exception.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/exception/test_rtc_device_exception.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/io/test_io.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/io/test_logging.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/io/test_logging_exceptions.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/io/test_telemetry.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/model/test_environment_description.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/model/test_model.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/model/test_agent.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/model/test_message.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/model/test_agent_function.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/model/test_dependency_graph.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/model/test_layer.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/model/test_subagent.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/model/test_subenvironment.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/simulation/test_cuda_simulation.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/simulation/test_cuda_simulation_concurrency.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/simulation/test_cuda_ensemble.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/simulation/test_gpu_validation.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/simulation/detail/test_cuda_subagent.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/simulation/detail/test_cuda_submacroenvironment.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/simulation/test_agent_vector.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/simulation/test_agent_instance.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/simulation/test_host_functions.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/simulation/test_RunPlan.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/simulation/test_RunPlanVector.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/test_agent_function_conditions.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/test_device_api.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/test_host_api.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/test_rtc_device_api.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/environment/test_host_environment.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/environment/test_host_macro_property.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/environment/test_subenvironment_manager.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/environment/test_device_environment.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/environment/test_device_macro_property.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/environment/test_environment_manager.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/environment/test_environment_directed_graph.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/random/test_agent_random.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/random/test_host_random.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/agent/test_device_agent_vector.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/agent/test_host_agent_sort.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/agent/test_host_agent_creation.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/agent/test_device_agent_creation.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/agent/detail/test_spatial_agent_sort.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/agent/detail/test_agent_state_transition.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/agent/host_reduction/test_min.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/agent/host_reduction/test_max.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/agent/host_reduction/test_sum.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/agent/host_reduction/test_reduce.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/agent/host_reduction/test_count.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/agent/host_reduction/test_transform_reduce.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/agent/host_reduction/test_histogram_even.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/agent/host_reduction/test_mean_standarddeviation.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/agent/host_reduction/test_misc.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/messaging/test_messaging.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/messaging/test_spatial_2d.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/messaging/test_spatial_3d.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/messaging/test_brute_force.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/messaging/test_array.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/messaging/test_array_2d.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/messaging/test_array_3d.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/messaging/test_bucket.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/runtime/messaging/test_append_truncate.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/util/test_cleanup.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/util/test_nvtx.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/test_namespaces/test_namespaces.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/test_namespaces/test_rtc_namespaces.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/test_version.cpp
)
# Source files for the tests_mpi target (distinct suite only created in the presence of FLAMEGPU_ENABLE_MPI)
SET(TESTS_MPI_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cases/simulation/test_mpi_ensemble.cu
)
# Source files for the tests_dev target 
SET(TESTS_DEV_SRC
)
# Common source files for tests and test_dev
SET(HELPERS_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/helpers/host_reductions_common.h
    ${CMAKE_CURRENT_SOURCE_DIR}/helpers/host_reductions_common.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/helpers/device_initialisation.h
    ${CMAKE_CURRENT_SOURCE_DIR}/helpers/device_initialisation.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/helpers/main.cu
)

# Set the location of the ROOT flame gpu project relative to this CMakeList.txt
get_filename_component(FLAMEGPU_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/.. REALPATH)

# Include googletest as a dependency.
include(${FLAMEGPU_ROOT}/cmake/dependencies/googletest.cmake)

# If CTest's GoogleTest integration is required, include GoogleTest.
if((FLAMEGPU_BUILD_TESTS OR FLAMEGPU_BUILD_TESTS_DEV) AND FLAMEGPU_ENABLE_GTEST_DISCOVER)
    include(GoogleTest)
endif()

# Define a macro for creating a named test project/executable
# create_test_suite(suite_name, suite_src)
macro(create_test_project)
    enable_testing()
    # Name the project and set languages
    project(${ARGV0} LANGUAGES NONE)
    # Include common rules.
    include(${FLAMEGPU_ROOT}/cmake/common.cmake)
    # Set the source for this project
    SET(ALL_SRC
        ${${ARGV1}}
        ${HELPERS_SRC}
    )
    # Define output location of binary files
    SET(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/${CMAKE_BUILD_TYPE}/)
    # Add the executable and set required flags for the target
    flamegpu_add_executable("${PROJECT_NAME}" "${ALL_SRC}" "${FLAMEGPU_ROOT}" "${PROJECT_BINARY_DIR}" FALSE)
    # Add the tests directory to the include path,
    target_include_directories("${PROJECT_NAME}" PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    # Add the targets we depend on (this does link and include)
    target_link_libraries("${PROJECT_NAME}" PRIVATE GTest::gtest)
    # Put Within Tests filter
    flamegpu_set_target_folder("${PROJECT_NAME}" "Tests")
    # Set the default (visual studio) debugger configure_file
    set_target_properties("${PROJECT_NAME}" PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    VS_DEBUGGER_COMMAND_ARGUMENTS "$<$<CONFIG:Debug>:--gtest_catch_exceptions=0> --gtest_filter=*")
    
    # Add the tests target as to ctest, optionally using the gtest_discover integration.
    if(FLAMEGPU_ENABLE_GTEST_DISCOVER)
        # If GTEST_DISCOVER is enabled, add the unit test executable using it. This results in very long test execution times due to CUDA context initialisation per test
        gtest_discover_tests(
            "${PROJECT_NAME}"
            WORKING_DIRECTORY
            ${PROJECT_DIR}
        )
    else()
        # Otherwise add the whole test suite as a single test. Use ctest -VV to view per-test results in this case.
        add_test(
            NAME ${PROJECT_NAME} 
            COMMAND "${PROJECT_NAME}"
            WORKING_DIRECTORY ${PROJECT_DIR}
        )
    endif()
endmacro()

if(FLAMEGPU_BUILD_TESTS)
    # Create main test suite
    create_test_project(tests TESTS_SRC)
    # If the tests_mpi target is required, create it.
    if(FLAMEGPU_ENABLE_MPI)
        create_test_project(tests_mpi TESTS_MPI_SRC)
    endif()
endif()
# If the tests_dev target is required, create it.
if(FLAMEGPU_BUILD_TESTS_DEV)
    create_test_project(tests_dev TESTS_DEV_SRC)
endif()


# Add CTest(s) which checks if find_package(flamegpu) works once installed
# Uses a sequence of tests which depend on one another via fixtures to:
#   - test_cmake_install_clean: Clean up any old attempts
#   - test_cmake_install_build: Ensure that the flamegpu target has been built in the current build directory
#   - test_cmake_install_install: cmake --install from the build directory into a temporary prefix
#   - test_cmake_install_find_package_build: Configure and build a standalone test case which uses find_package(flamegpu) 
#   - test_cmake_install_find_package_run Run the standalone find_package test case
# invoke on CI / non GPU systems via: 
#   - ctest --test-dir build -R test_cmake_install_find_package_build -V
# Or for systems with a GPU present also run the binary: 
#   - ctest --test-dir build -R test_cmake_install_find_package_run -V
if(FLAMEGPU_BUILD_TESTS AND FLAMEGPU_ENABLE_INSTALL)
    include(CTest)
    set(INSTALL_TEST_PREFIX "${CMAKE_CURRENT_BINARY_DIR}/install_test_prefix")
    set(INSTALL_TEST_BUILD  "${CMAKE_CURRENT_BINARY_DIR}/install_test_build")

    set(install_test_arch_args "")
    if(FLAMEGPU_BACKEND STREQUAL "CUDA" AND DEFINED CMAKE_CUDA_ARCHITECTURES)
        list(APPEND install_test_arch_args "-DFLAMEGPU_BACKEND=CUDA" "-DCMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}")
    elseif(FLAMEGPU_BACKEND STREQUAL "HIP" AND DEFINED CMAKE_HIP_ARCHITECTURES)
        list(APPEND install_test_arch_args "-DFLAMEGPU_BACKEND=HIP" "-DCMAKE_HIP_ARCHITECTURES=${CMAKE_HIP_ARCHITECTURES}")
    endif()

    # Ctest which Clean up any previous install/find tests
    add_test(
        NAME test_cmake_install_clean
        COMMAND ${CMAKE_COMMAND} -E rm -rf "${INSTALL_TEST_PREFIX}" "${INSTALL_TEST_BUILD}"
    )
    set_tests_properties(test_cmake_install_clean PROPERTIES
        FIXTURES_SETUP flamegpu_fixture_cmake_install_clean
    )

    # Ctest which Ensure that the flamegpu target has been built in the current build directory
    add_test(
        NAME test_cmake_install_build
        COMMAND ${CMAKE_COMMAND} --build "${CMAKE_BINARY_DIR}"
                                 --target flamegpu
                                 --config $<CONFIG>
    )
    # Requires the clean test to have ran
    set_tests_properties(test_cmake_install_build PROPERTIES
        FIXTURES_REQUIRED flamegpu_fixture_cmake_install_clean
        FIXTURES_SETUP    flamegpu_fixture_cmake_install_build
    )

    # Ctest which cmake --install from the build directory into a temporary prefix
    add_test(
        NAME test_cmake_install_install
        COMMAND ${CMAKE_COMMAND} --install "${CMAKE_BINARY_DIR}"
                                 --prefix "${INSTALL_TEST_PREFIX}"
                                 --config $<CONFIG>
    )
    # Requires the flamegpu target to have been built
    set_tests_properties(test_cmake_install_install PROPERTIES
        FIXTURES_REQUIRED flamegpu_fixture_cmake_install_build
        FIXTURES_SETUP    flamegpu_fixture_cmake_install_install
    )

    if(CMAKE_CONFIGURATION_TYPES)
        set(install_test_binary "${INSTALL_TEST_BUILD}/$<CONFIG>/test_find_package${CMAKE_EXECUTABLE_SUFFIX}")
    else()
        set(install_test_binary "${INSTALL_TEST_BUILD}/test_find_package${CMAKE_EXECUTABLE_SUFFIX}")
    endif()

    # CTest which configures and build a standalone test case which uses find_package(flamegpu) 
    add_test(
        NAME test_cmake_install_find_package_build
        COMMAND ${CMAKE_CTEST_COMMAND}
            --build-and-test "${CMAKE_CURRENT_SOURCE_DIR}/cmake/test_find_package"
                             "${INSTALL_TEST_BUILD}"
            --build-generator "${CMAKE_GENERATOR}"
            --build-config $<CONFIG>
            --build-options
                "-DCMAKE_PREFIX_PATH=${INSTALL_TEST_PREFIX}"
                "-DCMAKE_BUILD_TYPE=$<CONFIG>"
                ${install_test_arch_args}
    )
    # Requires the flamegpu target to have been cmake --install ed
    set_tests_properties(test_cmake_install_find_package_build PROPERTIES
        FIXTURES_REQUIRED flamegpu_fixture_cmake_install_install
        FIXTURES_SETUP    flamegpu_fixture_cmake_install_find_package_build
    )

    # CTest which runs and the standalone find_package(flamegpu) test case
    add_test(
        NAME test_cmake_install_find_package_run
        COMMAND "${install_test_binary}"
    )
    # Requires the standalone find_package project to have been configured and built
    set_tests_properties(test_cmake_install_find_package_run PROPERTIES
        FIXTURES_REQUIRED flamegpu_fixture_cmake_install_find_package_build
        LABELS "GPU"
    )
    unset(install_test_binary)
    unset(install_test_arch_args)
endif()
