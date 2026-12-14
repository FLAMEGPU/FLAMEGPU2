###################################
# Flamegpu2 Visualisation Library #
###################################

set(CMAKE_MODULE_PATH ${CMAKE_CURRENT_LIST_DIR}/modules/ ${CMAKE_MODULE_PATH})
include(FetchContent)

# Set a VISUSLAITION_ROOT cache entry so it is available in the GUI to override the location if required
if(NOT DEFINED CACHE{FLAMEGPU_VISUALISATION_ROOT})
    set(FLAMEGPU_VISUALISATION_ROOT "" CACHE STRING "Path to local copy of the FLAMEGPU2-visualiser repository, rather than CMake-based fetching")
endif()

# Detect if the user provided the visualisation root or ot, by comparing to the fetch content source dir.
if (FLAMEGPU_VISUALISATION_ROOT)
    # @todo - we should make the visualisation package find_package() compatible, and check it exists if FLAMEGPU_VISUALISATION_ROOT is set. 
    # Look for the main visualisation header to get the abs path, but only look relative to the hints/paths, no cmake defaults (for now)
    set(FLAMEGPU_VISUALISATION_INCLUDE_HEADER_FILE include/flamegpu/visualiser/FLAMEGPU_Visualisation.h)
    find_path(FLAMEGPU_VISUALISATION_ROOT_ABS
        NAMES
            ${FLAMEGPU_VISUALISATION_INCLUDE_HEADER_FILE}
        HINTS
            ${FLAMEGPU_VISUALISATION_ROOT}
        PATHS
            ${FLAMEGPU_VISUALISATION_ROOT}
        NO_DEFAULT_PATH
    )
    # If found, use the local vis, otherwise error.
    if(FLAMEGPU_VISUALISATION_ROOT_ABS)
        # If the correct visualtiion root was found, output a successful status message
        message(STATUS "Found FLAMEGPU_VISUALISATION_ROOT: ${FLAMEGPU_VISUALISATION_ROOT_ABS} (${FLAMEGPU_VISUALISATION_ROOT})")
        # update the value to the non abs version, in local and parent scope.
        set(FLAMEGPU_VISUALISATION_ROOT "${FLAMEGPU_VISUALISATION_ROOT_ABS}")
        set(FLAMEGPU_VISUALISATION_ROOT "${FLAMEGPU_VISUALISATION_ROOT_ABS}" PARENT_SCOPE)
        # And set up the visualisation build 
        add_subdirectory(${FLAMEGPU_VISUALISATION_ROOT_ABS} ${CMAKE_CURRENT_BINARY_DIR}/_deps/flamegpu_visualiser-build EXCLUDE_FROM_ALL)
        # Set the cache var too, to ensure it appears in the GUI.
        set(FLAMEGPU_VISUALISATION_ROOT "${FLAMEGPU_VISUALISATION_ROOT}" CACHE STRING "Path to local copy of the FLAMEGPU2-visualiser repository, rather than CMake-based fetching")

    else()
        # Send a fatal error if the visualstion root passed is invalid.
        message(FATAL_ERROR "Invalid FLAMEGPU_VISUALISATION_ROOT '${FLAMEGPU_VISUALISATION_ROOT}'.\nFLAMEGPU_VISUALISATION_ROOT must be a valid directory containing '${FLAMEGPU_VISUALISATION_INCLUDE_HEADER_FILE}'")
    endif()
else()
    # Short-term minimal change to use local visualiser copy instead of fetching, with minimal changes 
    add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../../visualiser ${CMAKE_CURRENT_BINARY_DIR}/_deps/flamegpu_visualiser-build EXCLUDE_FROM_ALL)
    message(STATUS "using flamegpu_visualiser from this repo (${CMAKE_CURRENT_LIST_DIR}/../../visualiser)")
endif()
# Mark some CACHE vars advanced for a cleaner GUI
mark_as_advanced(FLAMEGPU_VISUALISATION_ROOT_ABS)
