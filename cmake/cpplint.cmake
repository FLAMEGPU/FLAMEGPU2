# Only include this once
include_guard(GLOBAL)

include(${CMAKE_CURRENT_LIST_DIR}/SetTargetFolder.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/EscapeRegex.cmake)

# Find CPPLINT, storing in a variable CPPLINT_EXECUTABLE
find_file(CPPLINT_EXECUTABLE NAMES cpplint cpplint.exe)
# find_file sets a cache var, so mark as advanced to hide from the GUI by default
mark_as_advanced(CPPLINT_EXECUTABLE)

# If CPPLINT_EXECUTABLE was not found, emit a warning. This should only be once due to the include guard.
if(NOT CPPLINT_EXECUTABLE)
    # Only raises a STATUS not a WARNING/AUTHOR_WARNING for CI's benefit
    message(STATUS
    " cpplint: NOT FOUND!\n"
    " Lint projects will not be generated.\n"
    " Please install cpplint as described on https://pypi.python.org/pypi/cpplint.\n"
    " In most cases command 'pip install cpplint' should be sufficient.")
endif()

# Declare a function to create the all_lint target, if cpplint was found.
function(flamegpu_create_all_lint_target)
    if(CPPLINT_EXECUTABLE AND NOT TARGET all_lint)
        # Add a custom target to lint all child projects. Dependencies are specified in child projects.
        add_custom_target(all_lint)
        # Don't trigger this target on ALL_BUILD or Visual Studio 'Rebuild Solution'
        set_target_properties(all_lint PROPERTIES EXCLUDE_FROM_ALL TRUE)
        # set_target_properties(all_lint PROPERTIES EXCLUDE_FROM_DEFAULT_BUILD TRUE)
        # Put all_lint within Lint filter
        flamegpu_set_target_folder(all_lint "Lint")
    endif()
endfunction()

# Define a function to add a lint target.
function(flamegpu_new_linter_target NAME SRC)
    # if cpplint has not been found, do nothing
    if(NOT CPPLINT_EXECUTABLE)
        return()
    endif()
    # Create the all_lint meta target if it does not exist
    flamegpu_create_all_lint_target()
    # Define a cmake function for adding a new lint target.
    cmake_parse_arguments(
        NEW_LINTER_TARGET
        ""
        ""
        "EXCLUDE_FILTERS"
        ${ARGN})
    # Don't lint external files
    escape_regex("${FLAMEGPU_ROOT}" FLAMEGPU_ROOT_ESCAPE)
    list(FILTER SRC EXCLUDE REGEX "^${FLAMEGPU_ROOT_ESCAPE}/externals/.*")
    # Don't lint user provided list of regular expressions.
    foreach(EXCLUDE_FILTER ${NEW_LINTER_TARGET_EXCLUDE_FILTERS})
        list(FILTER SRC EXCLUDE REGEX "${EXCLUDE_FILTER}")
    endforeach()

    # Only lint accepted file type extensions h++, hxx, cuh, cu, c, c++, cxx, cc, hpp, h, cpp, hh
    list(FILTER SRC INCLUDE REGEX ".*\\.(h\\+\\+|hxx|cuh|cu|c|c\\+\\+|cxx|cc|hpp|h|cpp|hh|inl)$")

    # Build a list of arguments to pass to CPPLINT
    LIST(APPEND CPPLINT_ARGS "")

    # Specify output format for msvc highlighting
    if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        LIST(APPEND CPPLINT_ARGS "--output" "vs7")
    endif()
    # Set the --repository argument if included as a sub project.
    if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
        # Use find the repository root via git, to pass to cpplint.
        execute_process(COMMAND git rev-parse --show-toplevel
        WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}"
        RESULT_VARIABLE git_repo_found
        OUTPUT_VARIABLE abs_repo_root
        OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(git_repo_found EQUAL 0)
            LIST(APPEND CPPLINT_ARGS "--repository=${abs_repo_root}")
        endif()
    endif()
    # Add the lint_ target
    add_custom_target(
        "lint_${NAME}"
        COMMAND ${CPPLINT_EXECUTABLE} ${CPPLINT_ARGS}
        ${SRC}
    )

    # Don't trigger this target on ALL_BUILD or Visual Studio 'Rebuild Solution'
    set_target_properties("lint_${NAME}" PROPERTIES EXCLUDE_FROM_ALL TRUE)
    # Add the custom target as a dependency of the global lint target
    if(TARGET all_lint)
        add_dependencies(all_lint lint_${NAME})
    endif()
    # Put within Lint filter
    if (CMAKE_USE_FOLDERS)
        set_property(GLOBAL PROPERTY USE_FOLDERS ON)
        set_property(TARGET "lint_${NAME}" PROPERTY FOLDER "Lint")
    endif ()
endfunction()

# Define a function which creates a target to lint all files known to git, making it part of lint_all
# This is for CUDA-less linting CI. 
function(flamegpu_create_lint__everything)
    # Hopefully no one will name a model _everything and configure FLAMEGPU_BACKEND=OFF
    if(CPPLINT_EXECUTABLE AND NOT TARGET lint__everything)
        # If available, use git to find tracked files with certain extensions
        find_package(Git QUIET)
        if(GIT_FOUND AND EXISTS "${FLAMEGPU_ROOT}/.git")
            execute_process(
                COMMAND "${GIT_EXECUTABLE}" ls-files -- "*.cpp" "*.cu" "*.h" "*.cuh" "*.inl" ":(exclude)external/**"
                WORKING_DIRECTORY "${FLAMEGPU_ROOT}"
                OUTPUT_VARIABLE _git_ls_files_output
                OUTPUT_STRIP_TRAILING_WHITESPACE)
            string(REPLACE "\n" ";" _git_ls_files_output "${_git_ls_files_output}")
            list(TRANSFORM _git_ls_files_output PREPEND "${FLAMEGPU_ROOT}/")

            # If the list is not empty, create a new lint target.
            if (_git_ls_files_output)
                flamegpu_new_linter_target(_everything "${_git_ls_files_output}")
                message(STATUS "all_lint enabled with FLAMEGPU_BACKEND=OFF")
            endif()
        endif()
    endif()
endfunction()