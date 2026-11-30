############
# Tinyxml2 #
############

include(FetchContent)

# Try and find known good major versions of tinyxml2, due to tinyxml2 config using SameMajorVersion
foreach(tinyxml2_major IN ITEMS 11 10 9)
    find_package(tinyxml2 ${tinyxml2_major} CONFIG QUIET)
    if(tinyxml2_FOUND)
        break()
    endif()
endforeach()
unset(tinyxml2_major)

# If still not found, declare the fetch content target and fetch a specific version of tinyxml2
if (NOT tinyxml2_FOUND)
    # Exclude tinyxml2 from all (explicitly) if CMake >= 3.28 is used.
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
        list(APPEND DEPENDENCY_ARGS EXCLUDE_FROM_ALL)
    endif()

    FetchContent_Declare(
        tinyxml2
        GIT_REPOSITORY https://github.com/leethomason/tinyxml2.git
        GIT_TAG        9.0.0
        GIT_SHALLOW    1
        GIT_PROGRESS   ON
        ${DEPENDENCY_ARGS}
        SYSTEM
    )

    # Prevent tinyxml2/CMakeList.txt from adding text/example targets if add_subdirectory() is used (via FetchContent_MakeAvailable(tinyxml2))
    set(tinyxml2_BUILD_TESTING OFF CACHE BOOL "" FORCE)

    # tinyxml2/CMakeList.txt always executes include(CTest) creating a lot of unwanted targets. Use a workaround to prevent this.
    get_property(_ctest_already_added GLOBAL PROPERTY CTEST_TARGETS_ADDED)
    set_property(GLOBAL PROPERTY CTEST_TARGETS_ADDED 1)

    # Find/Fetch tinyxml2 and make it available to CMake
    FetchContent_MakeAvailable(tinyxml2)

    # Undo the ctest workaround
    # Restore CTest target generation state in case the parent project includes CTest later
    if(NOT _ctest_already_added)
        set_property(GLOBAL PROPERTY CTEST_TARGETS_ADDED 0)
    endif()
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
