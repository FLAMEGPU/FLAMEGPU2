# Minimum CMake version 3.25.2 for CUDA --std=c++20
cmake_minimum_required(VERSION 3.25.2...4.3.0 FATAL_ERROR)

# Todo: add lint-only support by moving file lists early (previously possible for the vis) 

# Set the location of the ROOT flame gpu project relative to this CMakeList.txt
get_filename_component(FLAMEGPU_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/.. REALPATH)

# Include versioning CMake logic, to set the project version 
include(${FLAMEGPU_ROOT}/cmake/version.cmake)

# Set the project with no languages initially, in case of doxygen only builds.
project(flamegpu LANGUAGES NONE VERSION ${FLAMEGPU_VERSION})

# Include sources.cmake which contains the ~400 lines of source file definitions
include(${CMAKE_CURRENT_SOURCE_DIR}/sources.cmake)

# Todo: Could define lint targets here to enable lint-only builds without the need for CUDA/HIP (when the rest of the CMake project opts-in too)

# Enable C/CXX/CUDA/HIP as required, and set the GPU architectures to use
include(${FLAMEGPU_ROOT}/cmake/enable_languages.cmake)
flamegpu_enable_languages()

# If no CUDA or HIP compiler, it must be a docs only build and early exit
if(NOT (CMAKE_CUDA_COMPILER_LOADED OR CMAKE_HIP_COMPILER_LOADED))
    include(${FLAMEGPU_ROOT}/cmake/dependencies/doxygen.cmake)
    if(${FLAMEGPU_BUILD_API_DOCUMENTATION})
        flamegpu_create_doxygen_target("${FLAMEGPU_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}" "")
    endif()
    return()
endif()

# Ensure this is not an in-source build
include(${FLAMEGPU_ROOT}/cmake/OutOfSourceOnly.cmake)

# Define relevant CMake Options for the src target
# include for dependent options
include(CMakeDependentOption)

# option to opt-out of sharing usage statistics, reads from the env var FLAMEGPU_SHARE_USAGE_STATISTICS_DEFAULT first which is treated as a cmake bool if it is defined.
set (FLAMEGPU_SHARE_USAGE_STATISTICS_DEFAULT ON)
# If the environment variable is defined and not truth-y, turn it off.
if (DEFINED ENV{FLAMEGPU_SHARE_USAGE_STATISTICS} AND NOT "$ENV{FLAMEGPU_SHARE_USAGE_STATISTICS}")
    set (FLAMEGPU_SHARE_USAGE_STATISTICS_DEFAULT OFF)
endif()
# Option to opt-in to sharing usage statistics
option(FLAMEGPU_SHARE_USAGE_STATISTICS "Support for academic software is dependant on evidence of impact. Enabling this sends anonymous usage statistics so that we can continue to develop it under a free license." ${FLAMEGPU_SHARE_USAGE_STATISTICS_DEFAULT})
unset(FLAMEGPU_SHARE_USAGE_STATISTICS_DEFAULT)

# dependent option to suppress the telemetry notice if telemetry is off.
set (FLAMEGPU_TELEMETRY_SUPPRESS_NOTICE_DEFAULT OFF)
# If the environment variable is defined and is truth-y, turn it on.
if (DEFINED ENV{FLAMEGPU_TELEMETRY_SUPPRESS_NOTICE} AND "$ENV{FLAMEGPU_TELEMETRY_SUPPRESS_NOTICE}")
    set (FLAMEGPU_TELEMETRY_SUPPRESS_NOTICE_DEFAULT ON)
endif()
cmake_dependent_option(FLAMEGPU_TELEMETRY_SUPPRESS_NOTICE "Suppress notice encouraging telemetry to be enabled, which is emitted once per binary execution if telemetry is disabled." ${FLAMEGPU_TELEMETRY_SUPPRESS_NOTICE_DEFAULT} "NOT FLAMEGPU_SHARE_USAGE_STATISTICS" ${FLAMEGPU_TELEMETRY_SUPPRESS_NOTICE_DEFAULT} )
unset(FLAMEGPU_TELEMETRY_SUPPRESS_NOTICE_DEFAULT)

# advanced developer option to switch telemetry to a test mode, which is reported separately on telemetry hub.
set (FLAMEGPU_TELEMETRY_TEST_MODE_DEFAULT OFF)
# If the environment variable is defined and is truth-y, turn it on.
if (DEFINED ENV{FLAMEGPU_TELEMETRY_TEST_MODE} AND "$ENV{FLAMEGPU_TELEMETRY_TEST_MODE}")
    set (FLAMEGPU_TELEMETRY_TEST_MODE_DEFAULT ON)
endif()
cmake_dependent_option(FLAMEGPU_TELEMETRY_TEST_MODE "Intended for use during development of FLAMEGPU rather than use" ${FLAMEGPU_TELEMETRY_TEST_MODE_DEFAULT} "FLAMEGPU_SHARE_USAGE_STATISTICS" ${FLAMEGPU_TELEMETRY_TEST_MODE_DEFAULT} )
mark_as_advanced(FLAMEGPU_TELEMETRY_TEST_MODE)
unset(FLAMEGPU_TELEMETRY_TEST_MODE_DEFAULT)

# Option to enable/disable runtime checks which may impact performance
# This will primarily prevent device code from reporting errors
option(FLAMEGPU_SEATBELTS "Enable runtime checks which harm performance for release/profile builds.\nThis should only be disabled after a model is known to be correct." ON)

# Option to enable/disable building the flamegpu visualiser into the flamegpu
option(FLAMEGPU_VISUALISATION "Enable FLAMEGPU visualisation support" OFF)
if (FLAMEGPU_VISUALISATION)
    # FLAMEGPU_VISUALISATION is not currently compatible with FLAMEGPU_BACKEND=HIP
    if (FLAMEGPU_BACKEND STREQUAL "HIP")
        message(FATAL_ERROR
            "  FLAMEGPU_VISUALISATION is not currently compatible with FLAMEGPU_BACKEND=${FLAMEGPU_BACKEND}.\n"
            "  See https://github.com/FLAMEGPU/FLAMEGPU2/issues/1369 for more information.\n"
        )
    endif()
    message(STATUS "FLAMEGPU_VISUALISATION enabled")
endif()

# Option to enable/disable the default status of JitifyCache
option(FLAMEGPU_RTC_DISK_CACHE "Enable caching of RTC kernels to disk by default (this can still be overridden programatically)." ON)

# Option to enable/disable logging of dynamic RTC files to disk
option(FLAMEGPU_RTC_EXPORT_SOURCES "Export RTC source files to disk at runtime" OFF)

# Option to enable / disable linting of the flamegpu target by default, so repos which consume this repository via add_subdir do not create the lint_flamegpu target or include it in all_lint by default.
# Defaults to OFF unless this, or FLAMEGPU_ROOT is the top level project.
# cmake_dependent option wouldn't cooperate.
set(FLAMEGPU_ENABLE_LINT_FLAMEGPU_DEFAULT OFF)
if ("${CMAKE_SOURCE_DIR}" STREQUAL "${CMAKE_CURRENT_LIST_DIR}" OR "${CMAKE_SOURCE_DIR}" STREQUAL "${FLAMEGPU_ROOT}")
    set(FLAMEGPU_ENABLE_LINT_FLAMEGPU_DEFAULT ON)
endif()
option(FLAMEGPU_ENABLE_LINT_FLAMEGPU "Enable creation of the lint_flamegpu target" ${FLAMEGPU_ENABLE_LINT_FLAMEGPU_DEFAULT})
unset(FLAMEGPU_ENABLE_LINT_FLAMEGPU_DEFAULT)

# Option to enable/disable MPI support
option(FLAMEGPU_ENABLE_MPI "Enable MPI support for distributed ensembles" OFF)
# FLAMEGPU_ENABLE_MPI is not currently compatible with FLAMEGPU_BACKEND=HIP
if (FLAMEGPU_ENABLE_MPI AND FLAMEGPU_BACKEND STREQUAL "HIP")
    message(FATAL_ERROR
        "  FLAMEGPU_ENABLE_MPI is not currently compatible with FLAMEGPU_BACKEND=${FLAMEGPU_BACKEND}.\n"
        "  See https://github.com/FLAMEGPU/FLAMEGPU2/issues/1371 for more information.\n"
    )
endif()

# Option to enable GLM support and put GLM on the include path
option(FLAMEGPU_ENABLE_GLM "Experimental: Make GLM available to flamegpu2 projects on the include path" OFF)
mark_as_advanced(FLAMEGPU_ENABLE_GLM)

# Option to enable the "advanced API" - access to high performance internals that may break at any time 
option(FLAMEGPU_ENABLE_ADVANCED_API "Enable advanced API functionality (C++ only), providing access to internal sim components for high-performance extensions." OFF)
mark_as_advanced(FLAMEGPU_ENABLE_ADVANCED_API)

# Include common rules.
include(${FLAMEGPU_ROOT}/cmake/common.cmake)
# Include the doxygen cmake logic.
include(${FLAMEGPU_ROOT}/cmake/dependencies/doxygen.cmake)

# Output the full FLAMEGPU version
if(FLAMEGPU_VERSION_FULL)
    message(STATUS "flamegpu version ${FLAMEGPU_VERSION_FULL}")
endif()

# Configure the version source file, which embeds some build info which is not present in the version.h (our single source of version truth)
set(DYNAMIC_VERSION_SRC_IN "${FLAMEGPU_ROOT}/cmake/version.cpp.in")
set(DYNAMIC_VERSION_SRC_DEST "${CMAKE_CURRENT_BINARY_DIR}/src/flamegpu/version.cpp")
configure_file(${DYNAMIC_VERSION_SRC_IN} ${DYNAMIC_VERSION_SRC_DEST} @ONLY)
list(APPEND SRC_DYNAMIC ${DYNAMIC_VERSION_SRC_DEST})

# Define output location of static library
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    # If top level project
    SET(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/lib/${CMAKE_BUILD_TYPE}/)
    if(${FLAMEGPU_BUILD_API_DOCUMENTATION})
        flamegpu_create_doxygen_target("${FLAMEGPU_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}" "")
    endif()
else()
    # If called via add_subdirectory()
    SET(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/../lib/${CMAKE_BUILD_TYPE}/)
    if(${FLAMEGPU_BUILD_API_DOCUMENTATION})
        flamegpu_create_doxygen_target("${FLAMEGPU_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/.." "")
    endif()
endif()

# Build the combined lists of source files 
# Todo: rather than precompute lists, define the library first then specify target_sources (which are relative to this file)
#     : Use a file set for the different lists, and gets on well with install()
# If visualisation is enabled, the the visualiser inc/src files must be in the appropriate lists
set(SRC_INCLUDE
    ${FLAMEGPU_HEADERS}
)
set(SRC_FLAMEGPU
    ${FLAMEGPU_SOURCES}
    ${SRC_DYNAMIC}
)
if (FLAMEGPU_VISUALISATION)
    list(APPEND SRC_INCLUDE
        ${FLAMEGPU_VISUALISER_HEADERS_PUBLIC}
        ${FLAMEGPU_VISUALISER_HEADERS_INTERNAL}
    )
    list(APPEND SRC_FLAMEGPU
        ${FLAMEGPU_VISUALISER_SOURCES}
        ${FLAMEGPU_VISUALISER_SOURCES_INTERNAL}
    )
endif()

# Build the list of all source files.
# TODO: Rename from ALL_SRC / replace with file sets anyway (multiple changes required)
SET(ALL_SRC
    ${SRC_INCLUDE}
    ${SRC_FLAMEGPU}
)
# Todo: This can be replaced by file sets too (as a way to forward values onto swig)
SET(FLAMEGPU_INCLUDE ${SRC_INCLUDE} CACHE INTERNAL "Include files required by FLAMEGPU RTC")

# Setup Visual Studio (and eclipse) filters, using the TREE variant separating header and source files.
# Potentially the build directory is not a child of the repository,
# in which case dynamic files (version.cpp) cannot use the tree component, so we must account for that still.

# Get a regex escaped represenatation of the FLAMEGPU_ROOT dir, for paths containg + etc.
escape_regex("${FLAMEGPU_ROOT}" FLAMEGPU_ROOT_ESCAPE)

# Convert all paths to abs paths, to remove any ../ components
set(ABS_ALL_SRC "")
foreach(FILEPATH IN LISTS ALL_SRC)
    get_filename_component(ABS_FILEPATH ${FILEPATH} REALPATH)
    list(APPEND ABS_ALL_SRC ${ABS_FILEPATH})
    unset(ABS_FILEPATH)
endforeach()

# Filter files which cannot be used with source_group(TREE) into separate lists.
set(SRC_GROUP_TREE_COMPATIBLE "${ABS_ALL_SRC}")
set(SRC_GROUP_MANUAL "${ABS_ALL_SRC}")
list(FILTER SRC_GROUP_TREE_COMPATIBLE INCLUDE REGEX "^${FLAMEGPU_ROOT_ESCAPE}/")
list(FILTER SRC_GROUP_MANUAL EXCLUDE REGEX "^${FLAMEGPU_ROOT_ESCAPE}/")
unset(ABS_ALL_SRC)

# Filter out header and source files separately for those which can use TREE
set(SRC_GROUP_TREE_COMPATIBLE_HEADERS "${SRC_GROUP_TREE_COMPATIBLE}")
list(FILTER SRC_GROUP_TREE_COMPATIBLE_HEADERS INCLUDE REGEX ".*\.(h|hpp|cuh|inl)$")
set(SRC_GROUP_TREE_COMPATIBLE_SOURCES "${SRC_GROUP_TREE_COMPATIBLE}")
list(FILTER SRC_GROUP_TREE_COMPATIBLE_SOURCES EXCLUDE REGEX ".*\.(h|hpp|cuh|inl)$")
# Apply source group filters with TREE, using CMake's default "Header Files" and "Source Files" for consistency
source_group(TREE ${FLAMEGPU_ROOT} PREFIX "Header Files" FILES ${SRC_GROUP_TREE_COMPATIBLE_HEADERS})
source_group(TREE ${FLAMEGPU_ROOT} PREFIX "Source Files" FILES ${SRC_GROUP_TREE_COMPATIBLE_SOURCES})
# Clean up variables
unset(SRC_GROUP_TREE_COMPATIBLE_HEADERS)
unset(SRC_GROUP_TREE_COMPATIBLE_SOURCES)
unset(SRC_GROUP_TREE_COMPATIBLE)

# Filter out header and source files which CANNOT use TREE (dynamic files if build is not a child of the repo, i.e. model template)
set(SRC_GROUP_MANUAL_HEADERS "${SRC_GROUP_MANUAL}")
list(FILTER SRC_GROUP_MANUAL_HEADERS INCLUDE REGEX ".*\.(h|hpp|cuh|inl)$")
set(SRC_GROUP_MANUAL_SOURCES "${SRC_GROUP_MANUAL}")
list(FILTER SRC_GROUP_MANUAL_SOURCES EXCLUDE REGEX ".*\.(h|hpp|cuh|inl)$")
# Apply source group filters WITHOUT TREE, using CMake's default "Header Files" and "Source Files" for consistency
# These will just be placed in the root of the folder, as we cannot have a ../ type setup in sources, so no point bothering with directories
source_group("Header Files" FILES ${SRC_GROUP_MANUAL_HEADERS})
source_group("Source Files" FILES ${SRC_GROUP_MANUAL_SOURCES})
# Clean up variables
unset(SRC_GROUP_MANUAL_HEADERS)
unset(SRC_GROUP_MANUAL_SOURCES)
unset(SRC_GROUP_MANUAL)

# Ensure that .cu files are treated as hip if using hip
if(CMAKE_HIP_COMPILER)
    foreach(source_file IN LISTS ALL_SRC)
        if(source_file MATCHES "\\.cu$")
            set_source_files_properties(${source_file} PROPERTIES LANGUAGE HIP)
        endif()
    endforeach()
endif()

# Create the linter target for flamegpu2, which will always include visualisation headers (even if not enabled)
if(FLAMEGPU_ENABLE_LINT_FLAMEGPU)
    # Always lint all sources, even if FLAMEGPU_VISUALISATION is not enabled
    set(LINT_FLAMEGPU_FILES "${ALL_SRC}")
    if (NOT FLAMEGPU_VISUALISATION)
        list(APPEND LINT_FLAMEGPU_FILES
        ${FLAMEGPU_VISUALISER_HEADERS_PUBLIC}
        ${FLAMEGPU_VISUALISER_HEADERS_INTERNAL}
        ${FLAMEGPU_VISUALISER_SOURCES}
        ${FLAMEGPU_VISUALISER_SOURCES_INTERNAL}
    )
    endif()

    flamegpu_new_linter_target(flamegpu "${LINT_FLAMEGPU_FILES}")
endif()

# Create the library target and set various properties
add_library(flamegpu STATIC ${ALL_SRC})

# Require C++20 as a public target property for C++ & CUDA/HIP
target_compile_features(flamegpu PUBLIC cxx_std_20)
set_property(TARGET flamegpu PROPERTY CXX_EXTENSIONS OFF)
set_property(TARGET flamegpu PROPERTY CXX_STANDARD_REQUIRED ON)
if(CMAKE_CUDA_COMPILER_LOADED)
    target_compile_features(flamegpu PUBLIC cuda_std_20)
    set_property(TARGET flamegpu PROPERTY CUDA_EXTENSIONS OFF)
    set_property(TARGET flamegpu PROPERTY CUDA_STANDARD_REQUIRED ON)
endif()
if(CMAKE_HIP_COMPILER_LOADED)
    target_compile_features(flamegpu PUBLIC hip_std_20)
    set_property(TARGET flamegpu PROPERTY HIP_EXTENSIONS OFF)
    set_property(TARGET flamegpu PROPERTY HIP_STANDARD_REQUIRED ON)
endif()

# Add compiler definitions to identify if CUDA or HIP are in use.
if(CMAKE_CUDA_COMPILER_LOADED)
    target_compile_definitions(flamegpu PUBLIC "FLAMEGPU_USE_CUDA")
endif()
if(CMAKE_HIP_COMPILER_LOADED)
    target_compile_definitions(flamegpu PUBLIC "FLAMEGPU_USE_HIP")
endif()

# Add the library headers as public so they are forwarded on.
target_include_directories(flamegpu PUBLIC "${FLAMEGPU_ROOT}/include")
# Add any private headers.
target_include_directories(flamegpu PRIVATE "${FLAMEGPU_ROOT}/src")

# Set target level warnings.
flamegpu_enable_compiler_warnings(TARGET flamegpu)
# Apply common compiler settings
flamegpu_common_compiler_settings(TARGET flamegpu)

# Ensure that DEBUG macros and -G are set for debug NVCC builds, as public properties so they are inherited by consumers. Used in include files.
target_compile_options(flamegpu PUBLIC "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>")
target_compile_definitions(flamegpu PUBLIC $<$<CONFIG:Debug>:DEBUG>)
target_compile_definitions(flamegpu PUBLIC $<$<CONFIG:Debug>:_DEBUG>)

# Prevent windows.h from defining max and min, this can be private as windows.h is only included in src files (directly, or via nvrtc/jitify)
# Must check for the platform (windows) not MSVC so that this applies to HIP/ROCm (i.e. clang)
if(WIN32)
    target_compile_definitions(flamegpu PRIVATE NOMINMAX)
endif()

# If FLAMEGPU_SEATBELTS is enabled, set it as a public compile defition (i.e it's in the headers)
if (FLAMEGPU_SEATBELTS)
    # If on, all build configs have  seatbelts
    target_compile_definitions(flamegpu PUBLIC FLAMEGPU_SEATBELTS=1)
else()
    # If off, debug builds have seatbelts, non debug builds do not.
    target_compile_definitions(flamegpu PUBLIC $<IF:$<CONFIG:Debug>,FLAMEGPU_SEATBELTS=1,FLAMEGPU_SEATBELTS=0>)
endif()

# Select the cu/hiprand engine to use for FLAMEGPU, used in include, so must match the library build (PUBLIC)
string(TOUPPER "${FLAMEGPU_GPURAND_ENGINE}" FLAMEGPU_GPURAND_ENGINE_UPPER)
if(${FLAMEGPU_GPURAND_ENGINE_UPPER} STREQUAL "MRG")
    target_compile_definitions(flamegpu PUBLIC FLAMEGPU_GPURAND_MRG32k3a)
elseif(${FLAMEGPU_GPURAND_ENGINE_UPPER} STREQUAL "PHILOX")
    target_compile_definitions(flamegpu PUBLIC FLAMEGPU_GPURAND_Philox4_32_10)
elseif(${FLAMEGPU_GPURAND_ENGINE_UPPER} STREQUAL "XORWOW")
    target_compile_definitions(flamegpu PUBLIC FLAMEGPU_GPURAND_XORWOW)
elseif(DEFINED FLAMEGPU_GPURAND_ENGINE)
    message(FATAL_ERROR "${FLAMEGPU_GPURAND_ENGINE} is not a suitable value of FLAMEGPU_GPURAND_ENGINE\nOptions: \"MRG\", \"PHILOX\", \"XORWOW\"")
endif()
unset(FLAMEGPU_GPURAND_ENGINE_UPPER)

# Telemetry (perform this check here are not in common as it only effects the library build)
if (FLAMEGPU_SHARE_USAGE_STATISTICS)
    target_compile_definitions(flamegpu PRIVATE FLAMEGPU_SHARE_USAGE_STATISTICS=1)
else()
    message(STATUS "FLAMEGPU_SHARE_USAGE_STATISTICS is not selected. \n\n"
    "   Support for academic software is dependant on evidence of impact. \n"
    "   Enabling this option sends minimal anonymous usage statistics so \n"
    "   that we can continue to develop the software under a FOSS license.\n"
    "   See our documentation for more information of what we collect and \n"
    "   why: https://docs.flamegpu.com/guide/telemetry")
endif()

# If telemetry notice suppression is enabled, forward it to the compiler. 
if (FLAMEGPU_TELEMETRY_SUPPRESS_NOTICE)
    target_compile_definitions(flamegpu PRIVATE FLAMEGPU_TELEMETRY_SUPPRESS_NOTICE=1)
endif()

# If telemetry test mode is enabled, forward it to the compiler. 
if (FLAMEGPU_TELEMETRY_TEST_MODE)
    target_compile_definitions(flamegpu PRIVATE FLAMEGPU_TELEMETRY_TEST_MODE=1)
endif()

# Enable "fpic" for linux to allow shared libraries to be build from the static library (required for swig)
set_property(TARGET flamegpu PROPERTY POSITION_INDEPENDENT_CODE ON)

# Activate MPI support (distributed ensembles)
if (FLAMEGPU_ENABLE_MPI)
    find_package(MPI REQUIRED)
    if (MPI_CXX_FOUND)
        # If the MPI installation brings in -flto (i.e. Ubuntu 22.04 libmpich-dev), warn about it and suggest a reconfiguration.
        if(MPI_CXX_COMPILE_OPTIONS MATCHES ".*\-flto.*")
            message(WARNING
                " MPI_CXX_COMPILE_OPTIONS contains '-flto' which is likely to result in linker errors. \n"
                " Consider an alternate MPI implementation which does not embed -flto,\n"
                " Or reconfiguring CMake with -DMPI_CXX_COMPILE_OPTIONS=\"\" if linker error occur.")
        endif()
        # This sets up include directories and lib
        target_link_libraries(flamegpu PUBLIC MPI::MPI_CXX)
        target_compile_definitions(flamegpu PUBLIC FLAMEGPU_ENABLE_MPI)
    else()
        message(FATAL_ERROR "MPI C++ Support was not found!")
    endif()
endif()

# Make GLM accessible via include
if (FLAMEGPU_ENABLE_GLM)
    if(TARGET glm::glm)
        # Get the interface include directories property from the glm target to forward onto nvrtc, which is a bit grim (i.e. not portable/installable)
        # Todo: FLAMEGPU_GLM_PATH will need fixing for cmake --install
        target_link_libraries(flamegpu PUBLIC glm::glm)
        target_compile_definitions(flamegpu PUBLIC FLAMEGPU_USE_GLM)
        get_target_property(glm_inc_path glm::glm INTERFACE_INCLUDE_DIRECTORIES)
        target_compile_definitions(flamegpu PUBLIC FLAMEGPU_GLM_PATH="${glm_inc_path}")
        unset(glm_inc_path)
    else()
        message(WARNING "FLAMEGPU_ENABLE_GLM enabled, but glm was not found")
    endif()
endif() 

# Activate advanced API macro
if (FLAMEGPU_ENABLE_ADVANCED_API)
    target_compile_definitions(flamegpu PUBLIC FLAMEGPU_ADVANCED_API)
endif()  

if (NOT FLAMEGPU_RTC_DISK_CACHE)
    # Only used in source files, so can be private
    target_compile_definitions(flamegpu PRIVATE FLAMEGPU_DISABLE_RTC_DISK_CACHE)
endif()    
if (FLAMEGPU_RTC_EXPORT_SOURCES)
    # Only used in source files, so can be private
    target_compile_definitions(flamegpu PRIVATE FLAMEGPU_OUTPUT_RTC_DYNAMIC_FILES)
endif ()

# Enable RDC
if(CMAKE_CUDA_COMPILER_LOADED)
    set_property(TARGET flamegpu PROPERTY CUDA_SEPARABLE_COMPILATION ON)
endif()
if(CMAKE_HIP_COMPILER_LOADED)
    target_compile_options(flamegpu PUBLIC $<$<COMPILE_LANGUAGE:HIP>:-fgpu-rdc>)
    target_link_options(flamegpu PUBLIC -fgpu-rdc --hip-link)
endif()

# Link against dependency targets / directories.

# tinyxml2 static library
target_link_libraries(flamegpu PRIVATE Tinyxml2::tinyxml2)

# If nlohmann_json was found, add it to the include dirs.
target_link_libraries(flamegpu PRIVATE nlohmann_json::nlohmann_json)

if(CMAKE_CUDA_COMPILER_LOADED)
    # Todo: public link cudart (shared) here? This may resolve windows CUDA 13+ shared vs hybrid warnings.
    target_link_libraries(flamegpu PUBLIC CUDA::cuda_driver)
    # CCCL for Cub and thrust (and libcudacxx) targets are not imported targets, so they do not use -isystem, so warnings must be suppressed as pragmas if required. This is due to nvcc magic implicit include directory search ordering
    target_link_libraries(flamegpu PUBLIC CCCL::CCCL)
    target_link_libraries(flamegpu PUBLIC CUDA::curand)
    target_link_libraries(flamegpu PUBLIC CUDA::nvrtc)
endif()

if(CMAKE_HIP_COMPILER_LOADED)
    target_link_libraries(flamegpu PUBLIC hip::host)
    # hip::device infects the CXX compiler with -x hip via INTERFACE_COMPILE_OPTIONS. Transitive vai roc::rocthrust and hip::hipcub. I.e. eveything must go through hip.
    target_link_libraries(flamegpu PUBLIC hip::device)
    set_target_properties(flamegpu PROPERTIES LINKER_LANGUAGE HIP)
    # cccl equivalents
    target_link_libraries(flamegpu PUBLIC roc::rocthrust)
    target_link_libraries(flamegpu PUBLIC hip::hipcub)
    target_link_libraries(flamegpu PUBLIC hip::hiprand)
endif()

# Link against nvtx/roctx dependencies if needed
if(CMAKE_CUDA_COMPILER_LOADED)
    if(FLAMEGPU_ENABLE_PROFILING AND TARGET NVTX::nvtx)
        target_link_libraries(flamegpu PUBLIC NVTX::nvtx)
        target_compile_definitions(flamegpu PUBLIC "FLAMEGPU_USE_NVTX")
    endif()
endif()
if(CMAKE_HIP_COMPILER_LOADED)
    if(FLAMEGPU_ENABLE_PROFILING AND TARGET rocprofiler-sdk-roctx::rocprofiler-sdk-roctx)
        target_link_libraries(flamegpu PUBLIC rocprofiler-sdk-roctx::rocprofiler-sdk-roctx)
        target_compile_definitions(flamegpu PUBLIC "FLAMEGPU_USE_NVTX")
    endif()
endif()

if(CMAKE_CUDA_COMPILER_LOADED)
    # Jitify2 requires separate compilation options for older linux kernels (i.e. manylinux2014).
    # This is detected in cmake/enable_languages.cmake and a boolean internal cache variable is stores if this is required or not.
    if(FLAMEGPU__FILE_OFFSET_BITS_64_REQUIRED)
        target_compile_definitions(flamegpu PUBLIC "_FILE_OFFSET_BITS=64")
    endif()
    target_link_libraries(flamegpu PUBLIC Jitify::jitify)
    # jitify is included in public headers, so this definiition must be public too.
    target_compile_definitions(flamegpu PUBLIC "JITIFY_PRINT_LOG")
endif()

# Link against dl if available
if(CMAKE_DL_LIBS)
    target_link_libraries(flamegpu PUBLIC ${CMAKE_DL_LIBS})
endif()

# Ensure we link against pthread / windows equilvalent
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
target_link_libraries(flamegpu PRIVATE Threads::Threads)

# Also set as startup project (if top level project)
set_property(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"  PROPERTY VS_STARTUP_PROJECT flamegpu)

# Visualiser (optional)
if(FLAMEGPU_VISUALISATION)
    # OpenGL is required for visualisation
    find_package(OpenGL REQUIRED)
    # Output status message confirming which opengl is being used. 
    if (UNIX AND OPENGL_FOUND)
        # Under linux, glnvd is preferred, unless building portable binaries (i.e. manylinux2014) in which case the legacy must be used. Control via -DOpenGL_GL_PREFERENCE:STRING=LEGACY 
        # Use the OpenGL::GL target, and check OPENGL_gl_LIBRARY to determine if using legacy or not.
        if(OPENGL_gl_LIBRARY STREQUAL "")
            message(STATUS "Using GLVND OpenGL (libOpenGL.so)")
        else()
            message(STATUS "Using Legacy OpenGL (libGL.so)")
        endif()
    endif()

    # Find third party dependencies. Downloading them if required. 
    # glm is always required for vis, regardless of optional GLM modelling support
    include(${FLAMEGPU_ROOT}/cmake/dependencies/glm.cmake)
    # visualisation-only dependencies
    include(${FLAMEGPU_ROOT}/cmake/dependencies/glew.cmake)
    include(${FLAMEGPU_ROOT}/cmake/dependencies/sdl2.cmake)
    include(${FLAMEGPU_ROOT}/cmake/dependencies/fontconfig.cmake)
    include(${FLAMEGPU_ROOT}/cmake/dependencies/freetype.cmake)
    include(${FLAMEGPU_ROOT}/cmake/dependencies/devil.cmake)
    include(${FLAMEGPU_ROOT}/cmake/dependencies/imgui.cmake)

    # Prevent fscanf warnings for msvc
    if (WIN32)
        target_compile_definitions(flamegpu PRIVATE _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_WARNINGS)
    endif()

    # Specify include directories which are not implicit from link interfaces
    target_include_directories(flamegpu SYSTEM PRIVATE ${IL_INCLUDE_DIR})
    target_include_directories(flamegpu SYSTEM PRIVATE "${FLAMEGPU_ROOT}/external")

    # Fix for linking against freetype build with vs2013. Can be removed if a newer build of freetype is linked against
    if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        target_link_libraries(flamegpu PRIVATE "legacy_stdio_definitions")
    endif()

    # We may (or may not) already link against glm publicly. This will not override an already public link
    target_link_libraries(flamegpu PRIVATE glm::glm)
    # Must enable experimental parts of GLM (for gml > 1.0?) used in the vis
    target_compile_definitions(flamegpu PRIVATE "GLM_ENABLE_EXPERIMENTAL")

    # Use GLEW::GLEW if available, otherwise fallback to the variables only (i.e. custom windows fetching)
    if(TARGET GLEW::GLEW)
        target_link_libraries(flamegpu PRIVATE GLEW::GLEW)
    elseif(GLEW_INCLUDE_DIRS)
        target_include_directories(flamegpu SYSTEM PRIVATE ${GLEW_INCLUDE_DIRS})
        target_link_libraries(flamegpu PRIVATE "${GLEW_LIBRARIES}")
    endif()

    # Use SDL2::SDL2 if available, otherwise fallback to the variables only (i.e. custom windows fetching)
    if(TARGET SDL2::SDL2)
        target_link_libraries(flamegpu PRIVATE SDL2::SDL2)
    elseif(SDL2_INCLUDE_DIRS)
        target_include_directories(flamegpu SYSTEM PRIVATE ${SDL2_INCLUDE_DIRS})
        # Ubuntu 16.04 workaround
        string(STRIP "${SDL2_LIBRARIES}" SDL2_LIBRARIES)
        target_link_libraries(flamegpu PRIVATE "${SDL2_LIBRARIES}")
    endif()

    # Use DevIL::IL if available, otherwise fallback to the variables only (i.e. custom windows fetching)
    if(TARGET DevIL::IL)
        target_link_libraries(flamegpu PRIVATE DevIL::IL)
    elseif(IL_INCLUDE_DIR)
        target_include_directories(flamegpu SYSTEM PRIVATE ${IL_INCLUDE_DIR})
        target_link_libraries(flamegpu PRIVATE "${IL_LIBRARIES}")
    endif()
    # imgui must be public as the headers are visible in flamegpu/FLAMEGPU2
    target_link_libraries(flamegpu PUBLIC ImGui::ImGui)
    # GL required
    target_link_libraries(flamegpu PRIVATE OpenGL::GL)
    # std::threads support
    target_link_libraries(flamegpu PRIVATE Threads::Threads)
    # Link against freetype, via Freetype::Freetype if imported, or just freetype otherwise
    if(TARGET Freetype::Freetype)
        target_link_libraries(flamegpu PRIVATE Freetype::Freetype)
    elseif(TARGET freetype)
        target_link_libraries(flamegpu PRIVATE freetype)
    endif()
    # Fontconfig is only required  under linux, so not always linked against
    if(TARGET Fontconfig::Fontconfig)
        target_link_libraries(flamegpu PRIVATE Fontconfig::Fontconfig)
    endif()
    # dwrite.lib required on windows
    if(WIN32)
        target_link_libraries(flamegpu PRIVATE "dwrite.lib")
    endif()

    # Define a cmrc resource library which embeds images, shaders and object files into the binary
    # NOTE: The build step for resources embeds them as base64, this should not be used for large files.
    include(${FLAMEGPU_ROOT}/cmake/dependencies/cmakerc.cmake)
    cmrc_add_resource_library(flamegpu_resources ${FLAMEGPU_VISUALISER_RESOURCES_ALL} WHENCE ${CMAKE_CURRENT_SOURCE_DIR}/flamegpu/visualiser)
    # Enable fPIC for resources (for wheel packaging)
    set_property(TARGET "flamegpu_resources" PROPERTY POSITION_INDEPENDENT_CODE ON)

    # Link resources and the static lib
    target_link_libraries(flamegpu PRIVATE flamegpu_resources)

    # Define a function to list the runtime libraries for the visualiser static lib, for downstream targets to copy to any required locations (i.e. pyflamegpu). This reduces the amount of overlap.
    # Todo: Rename this? May be possible to replace during cmake --install
    # Todo: Rather than having this function, we should be able to define imported shared libraries and extract them from the target rather than a separate list.
    if (NOT COMMAND flamegpu_visualiser_get_runtime_depenencies)
        function(flamegpu_visualiser_get_runtime_depenencies runtime_dependencies)
            # windows only, and only with non-target dependencies. Fancier CMake based dependency stuff might be possible, but might require newer cmake or an install phase
            if(WIN32)
                if(SDL2_RUNTIME_LIBRARIES)
                    LIST(APPEND runtime_libs ${SDL2_RUNTIME_LIBRARIES})
                endif()
                if(GLEW_RUNTIME_LIBRARIES)
                    LIST(APPEND runtime_libs ${GLEW_RUNTIME_LIBRARIES})
                endif()
                if(IL_RUNTIME_LIBRARIES)
                    LIST(APPEND runtime_libs ${IL_RUNTIME_LIBRARIES})
                endif()
            endif()
            # Return the value to the calling scope
            set(${runtime_dependencies} "${runtime_libs}" PARENT_SCOPE)
        endfunction()
    endif()

    # Ensure dependencies are put int he correct visual studio folders
    # Todo: Double check how this now appears in visual studio. Vis sources should just be mixed in.
    flamegpu_set_target_folder("flamegpu_resources" "FLAMEGPU/Dependencies")
    flamegpu_set_target_folder("freetype" "FLAMEGPU/Dependencies")
    flamegpu_set_target_folder("imgui" "FLAMEGPU/Dependencies")

    # Set the definition on the library target
    target_compile_definitions(flamegpu PUBLIC FLAMEGPU_VISUALISATION) 
endif()

# Put within FLAMEGPU filter
flamegpu_set_target_folder(flamegpu FLAMEGPU)
# Put the tinyxml2 in the folder
flamegpu_set_target_folder("tinyxml2" "FLAMEGPU/Dependencies")
