############
# Tinyxml2 #
############

include(FetchContent)

# Exclude tinyxml2 from all (explicitly) if CMake >= 3.28 is used.
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
    list(APPEND DEPENDENCY_ARGS EXCLUDE_FROM_ALL)
endif()

# Declare the tinyxml2 dependency via FetchContent
# Including FIND_PACKAGE_ARGS (CMake 3.24+) if found rather than fetching. However, tinyxml2 config uses SameMajorVersion so we cannot accept a range here
# This also no longer re-packages into a custom directory via SOURCE_DIR (tinyxml2/) to support upstream targets.
FetchContent_Declare(
    tinyxml2
    GIT_REPOSITORY https://github.com/leethomason/tinyxml2.git
    GIT_TAG        9.0.0
    GIT_SHALLOW    1
    GIT_PROGRESS   ON
    ${DEPENDENCY_ARGS}
    SYSTEM
    FIND_PACKAGE_ARGS CONFIG
)

# Prevent tinyxml2/CMakeList.txt from adding text/example targets if add_subdirectory() is used (via FetchContent_MakeAvailable(tinyxml2))
set(tinyxml2_BUILD_TESTING OFF CACHE BOOL "" FORCE)

# tinyxml2/CMakeList.txt always executes include(CTest) creating a lot of unwanted targets. Use a workaround to prevent this.
get_property(_ctest_already_added GLOBAL PROPERTY CTEST_TARGETS_ADDED)
set_property(GLOBAL PROPERTY CTEST_TARGETS_ADDED 1)

# Find/Fetch tinyxml2 and make it available to CMake
FetchContent_MakeAvailable(tinyxml2)

# If tinyxml2 was found, and is less than 9.0.0 emit an error
# Tinyxml2 config files use SameMajorVersion, so FIND_PACKAGE_ARGS 9.0.0...12.0.0 will only ever find 9.0.0, but we are OK with 9, 10, 11 (at least) 
# We can error if an out of bounds version is found, but cannot un-find and then fetch tinyxml2 in this case
if(DEFINED tinyxml2_VERSION AND (tinyxml2_VERSION VERSION_LESS "9.0.0"))
    message(FATAL_ERROR "Found unsupported tinyxml2 version ${tinyxml2_VERSION} (expected 9.0.0 <= version)")
endif()

# Undo the ctest workaround
# Restore CTest target generation state in case the parent project includes CTest later
if(NOT _ctest_already_added)
    set_property(GLOBAL PROPERTY CTEST_TARGETS_ADDED 0)
endif()

# Mark some CACHE vars advanced for a cleaner CMake GUI
mark_as_advanced(
    FETCHCONTENT_SOURCE_DIR_TINYXML2
    FETCHCONTENT_QUIET
    FETCHCONTENT_BASE_DIR
    FETCHCONTENT_FULLY_DISCONNECTED
    FETCHCONTENT_UPDATES_DISCONNECTED
    FETCHCONTENT_UPDATES_DISCONNECTED_TINYXML2
)
