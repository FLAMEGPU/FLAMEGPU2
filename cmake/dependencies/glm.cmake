#######
# glm #
#######
set(CMAKE_MODULE_PATH ${CMAKE_CURRENT_LIST_DIR}/modules/ ${CMAKE_MODULE_PATH})
include(FetchContent)

# Try to prevent GLM CMakeLists.txt from adding unwanted cmake targets / install rules
set(GLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLM_BUILD_INSTALL OFF CACHE BOOL "" FORCE)

# Bumped to latest release as of 2026-04-30 for HIP support
# Specify an invalid SOURCE_SUBDIR to prevent FetchContent_MakeAvailable from adding the CMakeLists.txt
# Find compatible GLMs with 1.0.3 as the minimum version, else fetch and add_subdirectory
FetchContent_Declare(
    glm
    URL            "https://github.com/g-truc/glm/releases/download/1.0.3/glm-1.0.3.zip"
    SYSTEM
    FIND_PACKAGE_ARGS 1.0.3 CONFIG
)
FetchContent_MakeAvailable(glm)

# Mark some CACHE vars advanced for a cleaner GUI
mark_as_advanced(
    FETCHCONTENT_QUIET
    FETCHCONTENT_BASE_DIR
    FETCHCONTENT_FULLY_DISCONNECTED
    FETCHCONTENT_UPDATES_DISCONNECTED
    FETCHCONTENT_SOURCE_DIR_GLM
    FETCHCONTENT_UPDATES_DISCONNECTED_GLM
    GLM_BUILD_TESTS
    GLM_BUILD_INSTALL
)
