# Minimum CMake version 3.25.2 for CUDA --std=c++20
cmake_minimum_required(VERSION 3.25.2...4.3.0 FATAL_ERROR)

# Find git which is a hard dependency
find_package(Git)
if (NOT GIT_FOUND)
  message(FATAL_ERROR "git is required for building")
endif ()

# Set the project name, but do not specify languages yet
project(flamegpu_visualiser LANGUAGES NONE)

# Enable C/CXX/CUDA/HIP as required, and set the GPU architectures to use
include(${FLAMEGPU_ROOT}/cmake/enable_languages.cmake)
flamegpu_enable_languages()

# Emit a fatal error if HIP is attempted to be used yet - it is not implemented. This should already be covered when built as part of /src/CMakeLists.txt
if (FLAMEGPU_VISUALISATION AND FLAMEGPU_BACKEND STREQUAL "HIP")
    message(FATAL_ERROR
        "  FLAMEGPU_VISUALISATION is not currently compatible with FLAMEGPU_BACKEND=${FLAMEGPU_BACKEND}.\n"
        "  See https://github.com/FLAMEGPU/FLAMEGPU2/issues/1369 for more information.\n"
    )
endif()

# Define the list of source files early, for lint-only configurations
# Prepare list of include files
SET(VISUALISER_INCLUDE
    ${FLAMEGPU_ROOT}/include/flamegpu/visualiser/FLAMEGPU_Visualisation.h
    ${FLAMEGPU_ROOT}/include/flamegpu/visualiser/config/AgentStateConfig.h
    ${FLAMEGPU_ROOT}/include/flamegpu/visualiser/config/ModelConfig.h
    ${FLAMEGPU_ROOT}/include/flamegpu/visualiser/config/LineConfig.h
    ${FLAMEGPU_ROOT}/include/flamegpu/visualiser/config/PanelConfig.h
    ${FLAMEGPU_ROOT}/include/flamegpu/visualiser/config/Stock.h
    ${FLAMEGPU_ROOT}/include/flamegpu/visualiser/config/TexBufferConfig.h
    ${FLAMEGPU_ROOT}/include/flamegpu/visualiser/config/ImGuiWidgets.h
)
# Prepare list of source files
SET(VISUALISER_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/Visualiser.h
    ${CMAKE_CURRENT_SOURCE_DIR}/util/VisException.h
    ${CMAKE_CURRENT_SOURCE_DIR}/util/Resources.h
    ${CMAKE_CURRENT_SOURCE_DIR}/FLAMEGPU_Visualisation.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/Visualiser.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/config/AgentStateConfig.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/config/ModelConfig.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/util/VisException.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/util/Resources.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/util/warnings.h
    ${CMAKE_CURRENT_SOURCE_DIR}/util/fonts.h
    ${CMAKE_CURRENT_SOURCE_DIR}/util/fonts.cpp
    # .h from sdl_exp
    ${CMAKE_CURRENT_SOURCE_DIR}/camera/NoClipCamera.h
    ${CMAKE_CURRENT_SOURCE_DIR}/interface/Camera.h
    ${CMAKE_CURRENT_SOURCE_DIR}/interface/FBuffer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/interface/Reloadable.h
    ${CMAKE_CURRENT_SOURCE_DIR}/interface/Renderable.h
    ${CMAKE_CURRENT_SOURCE_DIR}/interface/RenderTarget.h
    ${CMAKE_CURRENT_SOURCE_DIR}/interface/Viewport.h
    ${CMAKE_CURRENT_SOURCE_DIR}/model/Material.h
    ${CMAKE_CURRENT_SOURCE_DIR}/multipass/BackBuffer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/multipass/FrameBuffer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/multipass/FrameBufferAttachment.h
    ${CMAKE_CURRENT_SOURCE_DIR}/multipass/RenderBuffer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/multipass/RenderPass.h
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/buffer/BufferCore.h
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/buffer/ShaderStorageBuffer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/buffer/UniformBuffer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/lights/DirectionalLight.h
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/lights/DirectionalLight.inl
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/lights/LightsBuffer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/lights/PointLight.h
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/lights/PointLight.inl
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/lights/SpotLight.h
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/lights/SpotLight.inl
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/ShaderCore.h
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/ShaderHeader.h
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/Shaders.h
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/ShadersVec.h
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/PositionFunction.h
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/DirectionFunction.h
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/ScaleFunction.h
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/VertexFunction.h
    ${CMAKE_CURRENT_SOURCE_DIR}/texture/Texture.h
    ${CMAKE_CURRENT_SOURCE_DIR}/texture/Texture2D.h
    ${CMAKE_CURRENT_SOURCE_DIR}/texture/Texture2D_Multisample.h
    ${CMAKE_CURRENT_SOURCE_DIR}/texture/TextureBuffer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/texture/TextureCubeMap.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/ImGuiPanel.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/Overlay.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/SplashScreen.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/Sprite2D.h
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/Text.h
    ${CMAKE_CURRENT_SOURCE_DIR}/util/cuda.h
    ${CMAKE_CURRENT_SOURCE_DIR}/util/GLcheck.h
    ${CMAKE_CURRENT_SOURCE_DIR}/util/StringUtils.h
    ${CMAKE_CURRENT_SOURCE_DIR}/Axis.h
    ${CMAKE_CURRENT_SOURCE_DIR}/Draw.h
    ${CMAKE_CURRENT_SOURCE_DIR}/Entity.h
    ${CMAKE_CURRENT_SOURCE_DIR}/HUD.h
    # .cpp from sdl_exp
    ${CMAKE_CURRENT_SOURCE_DIR}/camera/NoClipCamera.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/model/Material.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/multipass/BackBuffer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/multipass/FrameBuffer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/multipass/RenderBuffer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/multipass/RenderPass.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/buffer/BufferCore.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/buffer/ShaderStorageBuffer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/buffer/UniformBuffer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/lights/LightsBuffer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/ShaderCore.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/Shaders.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/PositionFunction.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/DirectionFunction.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/ScaleFunction.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/shader/VertexFunction.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/texture/Texture.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/texture/Texture2D.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/texture/Texture2D_Multisample.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/texture/TextureBuffer.cu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/texture/TextureCubeMap.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/ImGuiPanel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/Overlay.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/SplashScreen.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/Sprite2D.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ui/Text.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/util/cuda.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/Axis.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/Draw.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/Entity.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/HUD.cpp
)
SET(VISUALISER_ALL
    ${VISUALISER_INCLUDE}
    ${VISUALISER_SRC}
)

# Add the lint target (transitive include from common.cmake)
flamegpu_new_linter_target("${PROJECT_NAME}" "${VISUALISER_ALL}")

# OpenGL is required, unless doing a lint only build.
# Under linux, glnvd is preferred, unless building portable binaries (i.e. manylinux2014) in which case the legacy must be used. Control via -DOpenGL_GL_PREFERENCE:STRING=LEGACY 
# Use the OpenGL::GL target, and check OPENGL_gl_LIBRARY to determine if using legacy or not.
find_package(OpenGL REQUIRED)
# Output status message confirming which opengl is being used. 
if (UNIX AND OPENGL_FOUND)
    if(OPENGL_gl_LIBRARY STREQUAL "")
        message(STATUS "Using GLVND OpenGL (libOpenGL.so)")
    else()
        message(STATUS "Using Legacy OpenGL (libGL.so)")
    endif()
endif()

# Todo: re-add lint-only support, prevented by where this is added in the flamegpu target (Which is docs-only not lint-only)
# Only support when FLAMEGPU_BACKEND is explicitly OFF. 
# if(LINT_ONLY_BUILD AND CPPLINT_EXECUTABLE)
#     if (NOT CPPLINT_EXECUTABLE)
#         message(FATAL_ERROR "Cpplint is required for lint-only builds.")
#     endif()
#     # All should include all_lint if lint only build.
#     set_target_properties(all_lint PROPERTIES EXCLUDE_FROM_ALL FALSE)
#     message(STATUS "Lint-only build configuraiton due to missing dependencies")
#     if (NOT OPENGL_FOUND)
#         message(STATUS "OpenGL is required for building")
#     endif ()
#     if (NOT CMAKE_CUDA_COMPILER OR CMAKE_CUDA_COMPILER_VERSION VERSION_LESS ${MINIMUM_CUDA_VERSION})
#         message(STATUS "CUDA >= ${MINIMUM_CUDA_VERSION} is required for building")
#     endif ()
#     # return from the file.
#     return()
# endif()

# Include common rules.
include(${FLAMEGPU_ROOT}/cmake/common.cmake)

# Find third party dependencies. Downloading them if required. 
# glm
include(${FLAMEGPU_ROOT}/cmake/dependencies/glm.cmake)
# glew
include(${FLAMEGPU_ROOT}/cmake/dependencies/glew.cmake)
# sdl
include(${FLAMEGPU_ROOT}/cmake/dependencies/sdl2.cmake)
# fontconfig (linux)    
include(${FLAMEGPU_ROOT}/cmake/dependencies/fontconfig.cmake)
# freetype    
include(${FLAMEGPU_ROOT}/cmake/dependencies/freetype.cmake)
# DevIL
include(${FLAMEGPU_ROOT}/cmake/dependencies/devil.cmake)
# imgui
include(${FLAMEGPU_ROOT}/cmake/dependencies/imgui.cmake)

# GCC requires -lpthreads for std::thread
set(CMAKE_THREAD_PREFER_PTHREAD TRUE)
set(THREADS_PREFER_PTHREAD_FLAG TRUE)
find_package(Threads REQUIRED)

# Define output
add_library("${PROJECT_NAME}" STATIC ${VISUALISER_ALL})

# Require C++20 as a public target property for C++ and CUDA, with no extensions, and the standard is required
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_20)
set_property(TARGET ${PROJECT_NAME} PROPERTY CXX_EXTENSIONS OFF)
set_property(TARGET ${PROJECT_NAME} PROPERTY CXX_STANDARD_REQUIRED ON)

if(CMAKE_CUDA_COMPILER_LOADED)
    target_compile_features(${PROJECT_NAME} PUBLIC cuda_std_20)
    set_property(TARGET ${PROJECT_NAME} PROPERTY CUDA_EXTENSIONS OFF)
    set_property(TARGET ${PROJECT_NAME} PROPERTY CUDA_STANDARD_REQUIRED ON)
endif()
if(CMAKE_HIP_COMPILER_LOADED)
    target_compile_features(${PROJECT_NAME} PUBLIC hip_std_20)
    set_property(TARGET ${PROJECT_NAME} PROPERTY HIP_EXTENSIONS OFF)
    set_property(TARGET ${PROJECT_NAME} PROPERTY HIP_STANDARD_REQUIRED ON)
endif()

# Set target level warnings.
flamegpu_enable_compiler_warnings(TARGET "${PROJECT_NAME}")

# Apply common compiler settings
flamegpu_common_compiler_settings(TARGET "${PROJECT_NAME}")

# Todo: HIP variant (and in flamegpu/src). Why is this not flamegpu_common_compiler_settings?
# Ensure that DEBUG macros and -G are set for debug NVCC builds, as public properties so they are inherited by consumers. Used in include files.
target_compile_options(${PROJECT_NAME} PUBLIC "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>")
target_compile_definitions(${PROJECT_NAME} PUBLIC $<$<CONFIG:Debug>:DEBUG>)
target_compile_definitions(${PROJECT_NAME} PUBLIC $<$<CONFIG:Debug>:_DEBUG>)

# Prevent windows.h from defining max and min, this can be private as windows.h is only included in src files (directly, or via nvrtc/jitify)
# Must check for the platform (windows) not MSVC so that this applies to HIP/ROCm (i.e. clang)
if(WIN32)
    target_compile_definitions(${PROJECT_NAME} PRIVATE NOMINMAX)
endif()

# Prevent fscanf warnings for msvc. 
if (WIN32)
  target_compile_definitions("${PROJECT_NAME}" PRIVATE _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_WARNINGS)
endif()

# Specify include directories which are not implicit from link interfaces
target_include_directories("${PROJECT_NAME}" SYSTEM PRIVATE ${IL_INCLUDE_DIR})
target_include_directories("${PROJECT_NAME}" SYSTEM PRIVATE "${FLAMEGPU_ROOT}/external")
# The main include directory should be public.
target_include_directories("${PROJECT_NAME}" PUBLIC "${FLAMEGPU_ROOT}/include")
# The source directory should be private, but with relative includes from the top level? (while still a separate CMakeLists.txt)
target_include_directories("${PROJECT_NAME}" PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/")
target_include_directories("${PROJECT_NAME}" PRIVATE "${FLAMEGPU_ROOT}/src")


# Enable fPIC for linux shared library linking
set_property(TARGET "${PROJECT_NAME}" PROPERTY POSITION_INDEPENDENT_CODE ON)

# Add the targets we depend on (this does link and include)
# This propagates to any project that uses this as a dependency
if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    target_link_libraries("${PROJECT_NAME}" PRIVATE "legacy_stdio_definitions") # This won't be required if we rebuild freetype with newer than vs2013
endif()

target_link_libraries("${PROJECT_NAME}" PRIVATE glm::glm)
# Visualiser uses GLM features which are guarded behind an expermental flag (no required in prev commit we referenced from 2021)
target_compile_definitions(${PROJECT_NAME} PRIVATE "GLM_ENABLE_EXPERIMENTAL")

# Use GLEW::GLEW if available, otherwise fallback to the variables only (i.e. custom windows fetching)
if(TARGET GLEW::GLEW)
    target_link_libraries("${PROJECT_NAME}" PRIVATE GLEW::GLEW)
elseif(GLEW_INCLUDE_DIRS)
    target_include_directories("${PROJECT_NAME}" SYSTEM PRIVATE ${GLEW_INCLUDE_DIRS})
    target_link_libraries("${PROJECT_NAME}" PRIVATE "${GLEW_LIBRARIES}")
endif()
# Use SDL2::SDL2 if available, otherwise fallback to the variables only (i.e. custom windows fetching)
if(TARGET SDL2::SDL2)
    target_link_libraries("${PROJECT_NAME}" PRIVATE SDL2::SDL2)
elseif(SDL2_INCLUDE_DIRS)
    target_include_directories("${PROJECT_NAME}" SYSTEM PRIVATE ${SDL2_INCLUDE_DIRS})
    # Ubuntu 16.04 workaround
    string(STRIP "${SDL2_LIBRARIES}" SDL2_LIBRARIES)
    target_link_libraries("${PROJECT_NAME}" PRIVATE "${SDL2_LIBRARIES}")
endif()
# Use DevIL::IL if available, otherwise fallback to the variables only (i.e. custom windows fetching)
if(TARGET DevIL::IL)
    target_link_libraries("${PROJECT_NAME}" PRIVATE DevIL::IL)
elseif(IL_INCLUDE_DIR)
    target_include_directories("${PROJECT_NAME}" SYSTEM PRIVATE ${IL_INCLUDE_DIR})
    target_link_libraries("${PROJECT_NAME}" PRIVATE "${IL_LIBRARIES}")
endif()
# imgui must be public as the headers are visible in flamegpu/FLAMEGPU2
target_link_libraries("${PROJECT_NAME}" PUBLIC ImGui::ImGui)
# GL required
target_link_libraries("${PROJECT_NAME}" PRIVATE OpenGL::GL)
# std::threads support
target_link_libraries("${PROJECT_NAME}" PRIVATE Threads::Threads)
# Link against freetype, via Freetype::Freetype if imported, or just freetype otherwise
if(TARGET Freetype::Freetype)
    target_link_libraries("${PROJECT_NAME}" PRIVATE Freetype::Freetype)
elseif(TARGET freetype)
    target_link_libraries("${PROJECT_NAME}" PRIVATE freetype)
endif()
# Fontconfig is only required  under linux, so not always linked against
if(TARGET Fontconfig::Fontconfig)
    target_link_libraries("${PROJECT_NAME}" PRIVATE Fontconfig::Fontconfig)
endif()
# dwrite.lib required on windows
if(WIN32)
    target_link_libraries("${PROJECT_NAME}" PRIVATE "dwrite.lib")
endif()

# Resources
# NOTE: The build step for resources embeds them as base64, this should not be used for large files.
include(${FLAMEGPU_ROOT}/cmake/dependencies/cmakerc.cmake)
SET(RESOURCES_ALL
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/flamegpu_icon.png
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/pyflamegpu_icon.png
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/flamegpu.png
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/pyflamegpu.png
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/material_flat.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/material_phong.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/default.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/text.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/sprite2d.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/color.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/color_noshade.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/icosphere.obj
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/sphere.obj
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/cube.obj
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/teapot.obj
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/stuntplane.obj
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/pyramid.obj
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/arrowhead.obj
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/pedestrian_a.obj
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/pedestrian_b.obj
    # Tdir: These shaders are setup to receive an appended rotation function
    # Tcolor: These shaders are setup to receive an appended color function
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/instanced_default_Tpos_Tdir_Tscale.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/instanced_default_Tcolor_Tpos_Tdir_Tscale.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/resources/material_flat_Tcolor.frag
)
cmrc_add_resource_library(resources ${RESOURCES_ALL} WHENCE ${CMAKE_CURRENT_SOURCE_DIR})
# Enable fPIC for resources (for wheel packaging)
set_property(TARGET "resources" PROPERTY POSITION_INDEPENDENT_CODE ON)

# Link resources and the visualiser static lib
target_link_libraries("${PROJECT_NAME}" PUBLIC resources)

# Define a function to list the runtime libraries for the visualiser static lib, for downstream targets to copy to any required locations (i.e. pyflamegpu). This reduces the amount of overlap.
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

if (CMAKE_USE_FOLDERS)
    # Setup Visual Studio (and eclipse) filters
    set_property(GLOBAL PROPERTY USE_FOLDERS ON)
    #src/.h
    set(T_SRC "${VISUALISER_SRC}")
    list(FILTER T_SRC INCLUDE REGEX ".*\.(h|hpp|cuh)$")
    source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR} PREFIX src/headers FILES ${T_SRC})
    #src/.cpp
    set(T_SRC "${VISUALISER_SRC}")
    list(FILTER T_SRC EXCLUDE REGEX ".*\.(h|hpp|cuh)$")
    source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR} PREFIX src/src FILES ${T_SRC})
    #include/*
    set(T_SRC "${VISUALISER_INCLUDE}")
    source_group(TREE ${FLAMEGPU_ROOT}/include/flamegpu/visualiser PREFIX include FILES ${T_SRC})

    # Place the visualiser target in the FLAMEGPU folder (for consistency)
    if (TARGET "${PROJECT_NAME}")
        set_property(TARGET "${PROJECT_NAME}" PROPERTY FOLDER "FLAMEGPU")
    endif()
    # The all_lint target blongs in the Lint folder.
    if (TARGET all_lint)
        set_property(TARGET all_lint PROPERTY FOLDER "Lint")
    endif()
    # Place dependency targets in a folder.
    if (TARGET freetype)
        set_property(TARGET "freetype" PROPERTY FOLDER "FLAMEGPU/Dependencies")
    endif()
    if (TARGET resources)
        set_property(TARGET "resources" PROPERTY FOLDER "FLAMEGPU/Dependencies")
    endif()
    if (TARGET imgui)
        set_property(TARGET "imgui" PROPERTY FOLDER "FLAMEGPU/Dependencies")
    endif()
endif()
