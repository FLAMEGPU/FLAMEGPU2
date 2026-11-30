##############
# GOOGLETEST #
##############

set(CMAKE_MODULE_PATH ${CMAKE_CURRENT_LIST_DIR}/modules/ ${CMAKE_MODULE_PATH})
include(FetchContent)

if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
    list(APPEND DEPENDENCY_ARGS EXCLUDE_FROM_ALL)
endif()

FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG        v1.14.0
  PATCH_COMMAND git reset --hard HEAD
    COMMAND git clean -fd
    COMMAND git apply "${CMAKE_CURRENT_LIST_DIR}/patches/googletest-cmake-4-5-0.patch"
  UPDATE_DISCONNECTED 1
  ${DEPENDENCY_ARGS}
  SYSTEM
  FIND_PACKAGE_ARGS NAMES GTest
)
FetchContent_GetProperties(googletest)
# Suppress installation target, as this makes a warning
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
mark_as_advanced(FORCE INSTALL_GTEST)
set(BUILD_GMOCK OFF CACHE BOOL "Builds the googlemock subproject" FORCE)
mark_as_advanced(FORCE BUILD_GMOCK)
# Prevent overriding the parent project's compiler/linker settings on Windows
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
# Download and add_subdirectory
FetchContent_MakeAvailable(googletest)
# Setup the visual studio project filter
flamegpu_set_target_folder("gtest" "Tests/Dependencies")

# Mark some CACHE vars advanced for a cleaner GUI
mark_as_advanced(
  FETCHCONTENT_SOURCE_DIR_GOOGLETEST
  FETCHCONTENT_QUIET
  FETCHCONTENT_BASE_DIR
  FETCHCONTENT_FULLY_DISCONNECTED
  FETCHCONTENT_UPDATES_DISCONNECTED
  FETCHCONTENT_UPDATES_DISCONNECTED_GOOGLETEST
)
