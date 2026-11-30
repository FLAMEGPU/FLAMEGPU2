#################
# nlohmann/json #
#################

include(FetchContent)

if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
    list(APPEND DEPENDENCY_ARGS EXCLUDE_FROM_ALL)
endif()

FetchContent_Declare(
    nlohmann_json
    URL            "https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz"
    ${DEPENDENCY_ARGS}
    SYSTEM
    FIND_PACKAGE_ARGS 3.11.3 CONFIG
)

# Download and add_subdirectory
FetchContent_MakeAvailable(nlohmann_json)

# Mark some CACHE vars advanced for a cleaner GUI
mark_as_advanced(
    FETCHCONTENT_QUIET
    FETCHCONTENT_BASE_DIR
    FETCHCONTENT_FULLY_DISCONNECTED
    FETCHCONTENT_UPDATES_DISCONNECTED
    FETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON
    FETCHCONTENT_UPDATES_DISCONNECTED_NLOHMANN_JSON
    JSON_BuildTests
    JSON_CI
    JSON_Diagnostics
    JSON_DisableEnumSerialization
    JSON_GlobalUDLs
    JSON_ImplicitConversions
    JSON_Install
    JSON_LegacyDiscardedValueComparison
    JSON_MultipleHeaders
    JSON_SystemInclude
)