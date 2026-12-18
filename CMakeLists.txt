cmake_minimum_required(VERSION 3.24)

# ============================================================================
# GPU Backend Selection: AUTO (default) | ROCM (AMD HIP) | CUDA (NVIDIA)
#   AMD ROCm build   : cmake -B build -G Ninja
#   NVIDIA CUDA build: cmake -B build -G Ninja -DQTGMC_BACKEND=CUDA
#                      (optional: -DCMAKE_CUDA_ARCHITECTURES="89" or "native")
# ============================================================================
set(QTGMC_BACKEND "AUTO" CACHE STRING "GPU backend: AUTO, ROCM, or CUDA")
set_property(CACHE QTGMC_BACKEND PROPERTY STRINGS AUTO ROCM CUDA)

# Build targets: the FFmpeg-based CLI and (VS-2) the VapourSynth plugin share the FFmpeg-free,
# position-independent static core library qtgmc_core.
option(QTGMC_BUILD_CLI "Build the qtgmc-hip CLI (requires FFmpeg)" ON)
set(QTGMC_BUILD_VS_PLUGIN "AUTO" CACHE STRING "Build VapourSynth plugin: AUTO|ON|OFF")
set_property(CACHE QTGMC_BUILD_VS_PLUGIN PROPERTY STRINGS AUTO ON OFF)

# CUDA: link exactly one, shared CUDA runtime (libcudart.so). CMake's default (Static) would add
# -lcudart_static next to CUDA::cudart -> two runtimes in one process (fatal for a plugin .so).
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
string(TOUPPER "${QTGMC_BACKEND}" QTGMC_BACKEND_UPPER)

if(QTGMC_BACKEND_UPPER STREQUAL "AUTO")
    if(DEFINED CMAKE_CUDA_COMPILER OR DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(QTGMC_ACTIVE_BACKEND "CUDA")
    elseif(EXISTS "/opt/rocm/bin/amdclang++" OR EXISTS "/opt/rocm/lib/llvm/bin/amdclang++" OR DEFINED CMAKE_HIP_COMPILER)
        set(QTGMC_ACTIVE_BACKEND "ROCM")
    else()
        find_program(_QTGMC_NVCC nvcc)
        find_program(_QTGMC_HIPCC hipcc)
        if(_QTGMC_HIPCC)
            set(QTGMC_ACTIVE_BACKEND "ROCM")
        elseif(_QTGMC_NVCC)
            set(QTGMC_ACTIVE_BACKEND "CUDA")
        else()
            set(QTGMC_ACTIVE_BACKEND "ROCM")
        endif()
    endif()
elseif(QTGMC_BACKEND_UPPER STREQUAL "CUDA" OR QTGMC_BACKEND_UPPER STREQUAL "NVIDIA")
    set(QTGMC_ACTIVE_BACKEND "CUDA")
elseif(QTGMC_BACKEND_UPPER STREQUAL "ROCM" OR QTGMC_BACKEND_UPPER STREQUAL "HIP" OR QTGMC_BACKEND_UPPER STREQUAL "AMD")
    set(QTGMC_ACTIVE_BACKEND "ROCM")
else()
    message(FATAL_ERROR "Unsupported QTGMC_BACKEND='${QTGMC_BACKEND}'. Use AUTO, ROCM, or CUDA.")
endif()

if(QTGMC_ACTIVE_BACKEND STREQUAL "ROCM")
    # Use ROCm amdclang++ for HIP if not already specified
    if(NOT DEFINED CMAKE_HIP_COMPILER)
        if(EXISTS "/opt/rocm/bin/amdclang++")
            set(CMAKE_HIP_COMPILER "/opt/rocm/bin/amdclang++")
        elseif(EXISTS "/opt/rocm/lib/llvm/bin/amdclang++")
            set(CMAKE_HIP_COMPILER "/opt/rocm/lib/llvm/bin/amdclang++")
        endif()
    endif()

    # Default fat binary covers ALL RDNA generations (RDNA 1, 2, 3, 4) + native gfx1201 tuning.
    # Override with -DCMAKE_HIP_ARCHITECTURES="gfx1201" for fast single-GPU local builds.
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES "gfx10-1-generic;gfx10-3-generic;gfx11-generic;gfx12-generic;gfx1201")
    endif()

    project(qtgmc-hip LANGUAGES CXX HIP)
    set(CMAKE_HIP_STANDARD 17)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
else()
    # Default NVIDIA fat binary covers Turing (75), Ampere (80/86), Ada (89), Hopper (90),
    # and Blackwell (120) with PTX forward-compatibility.
    # Override with -DCMAKE_CUDA_ARCHITECTURES="native" or e.g. "89" for fast local builds.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90-virtual")
    endif()

    project(qtgmc-hip LANGUAGES CXX CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# FFmpeg-free core host sources (src/qtgmc_io.cpp + FFmpeg belong to the CLI only)
set(QTGMC_CORE_HOST_SOURCES
    src/qtgmc_config.cpp
    src/qtgmc_nnedi3.cpp
    src/qtgmc_pipeline.cpp
)

set(QTGMC_KERNEL_NAMES
    io_convert
    spatial_interp
    prefilter_morph
    motion_est
    motion_comp
    postprocess
    denoise
    me_fusion
)

set(QTGMC_KERNEL_SOURCES "")
if(QTGMC_ACTIVE_BACKEND STREQUAL "ROCM")
    list(APPEND CMAKE_PREFIX_PATH "/opt/rocm")
    find_package(hip REQUIRED)
    message(STATUS "QTGMC-HIP Backend: ROCm/HIP | Targets: ${CMAKE_HIP_ARCHITECTURES}")

    foreach(_k IN LISTS QTGMC_KERNEL_NAMES)
        set(_kpath "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/${_k}.hip")
        set_source_files_properties("${_kpath}" PROPERTIES LANGUAGE HIP)
        list(APPEND QTGMC_KERNEL_SOURCES "${_kpath}")
    endforeach()
else()
    find_package(CUDAToolkit REQUIRED)
    message(STATUS "QTGMC-HIP Backend: NVIDIA CUDA | Targets: ${CMAKE_CUDA_ARCHITECTURES}")

    # Generate lightweight .cu wrapper stubs at configure time so Ninja, Make, and Visual Studio
    # compile the shared src/kernels/*.hip files natively with nvcc without duplicating code.
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/cuda_stubs")
    foreach(_k IN LISTS QTGMC_KERNEL_NAMES)
        set(_stub "${CMAKE_CURRENT_BINARY_DIR}/cuda_stubs/${_k}.cu")
        set(_orig "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/${_k}.hip")
        set(_stub_content "// Auto-generated CUDA stub\n#include \"${_orig}\"\n")
        if(EXISTS "${_stub}")
            file(READ "${_stub}" _existing)
            if(NOT _existing STREQUAL _stub_content)
                file(WRITE "${_stub}" "${_stub_content}")
            endif()
        else()
            file(WRITE "${_stub}" "${_stub_content}")
        endif()
        list(APPEND QTGMC_KERNEL_SOURCES "${_stub}")
    endforeach()
endif()

# ----------------------------------------------------------------------------
# qtgmc_core: static, position-independent (CLI + MODULE plugin), hidden visibility, no RDC
# ----------------------------------------------------------------------------
add_library(qtgmc_core STATIC ${QTGMC_CORE_HOST_SOURCES} ${QTGMC_KERNEL_SOURCES})
set_target_properties(qtgmc_core PROPERTIES
    POSITION_INDEPENDENT_CODE  ON     # GCC .cpp, amdclang .hip, nvcc -Xcompiler=-fPIC
    CXX_VISIBILITY_PRESET      hidden
    HIP_VISIBILITY_PRESET      hidden
    CUDA_VISIBILITY_PRESET     hidden
    VISIBILITY_INLINES_HIDDEN  ON
    CUDA_SEPARABLE_COMPILATION OFF    # no device linking step (RDC) -> plain MODULE linking
    CUDA_RUNTIME_LIBRARY       Shared
)
target_include_directories(qtgmc_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(QTGMC_ACTIVE_BACKEND STREQUAL "ROCM")
    target_include_directories(qtgmc_core PUBLIC /opt/rocm/include)
    target_link_libraries(qtgmc_core PUBLIC hip::host)
    target_compile_options(qtgmc_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
        $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffast-math -munsafe-fp-atomics>
    )
else()
    target_compile_definitions(qtgmc_core PUBLIC QTGMC_BACKEND_CUDA=1)
    target_link_libraries(qtgmc_core PUBLIC CUDA::cudart)
    target_compile_options(qtgmc_core PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3 -Wall -Wextra>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr>
    )
endif()

# ----------------------------------------------------------------------------
# qtgmc-hip CLI (FFmpeg I/O)
# ----------------------------------------------------------------------------
if(QTGMC_BUILD_CLI)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
        libavformat
        libavcodec
        libavutil
    )

    add_executable(qtgmc-hip src/main.cpp src/qtgmc_io.cpp)
    set_target_properties(qtgmc-hip PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    target_link_libraries(qtgmc-hip PRIVATE qtgmc_core PkgConfig::FFMPEG)
    target_compile_options(qtgmc-hip PRIVATE
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -Wall -Wextra>
    )
endif()

# ----------------------------------------------------------------------------
# VapourSynth plugin (libqtgmc_hip.so, API 4.0 base -> loads in VapourSynth R55+)
# ----------------------------------------------------------------------------
string(TOUPPER "${QTGMC_BUILD_VS_PLUGIN}" QTGMC_BUILD_VS_PLUGIN_UPPER)
if(NOT QTGMC_BUILD_VS_PLUGIN_UPPER MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "Unsupported QTGMC_BUILD_VS_PLUGIN='${QTGMC_BUILD_VS_PLUGIN}'. Use AUTO, ON, or OFF.")
endif()

set(QTGMC_HAVE_VS_PLUGIN OFF)
if(NOT QTGMC_BUILD_VS_PLUGIN_UPPER STREQUAL "OFF")
    # Header detection: pkg-config (vapoursynth >= 55) first, then a plain VapourSynth4.h search.
    # Plugins never link against libvapoursynth; only the headers are needed.
    find_package(PkgConfig QUIET)
    if(PKG_CONFIG_FOUND)
        pkg_check_modules(VAPOURSYNTH QUIET vapoursynth>=55)
    endif()
    if(VAPOURSYNTH_FOUND)
        find_path(VS_INCLUDE_DIR VapourSynth4.h
            HINTS ${VAPOURSYNTH_INCLUDE_DIRS}
            PATH_SUFFIXES vapoursynth
        )
    else()
        find_path(VS_INCLUDE_DIR VapourSynth4.h PATH_SUFFIXES vapoursynth)
    endif()

    if(VS_INCLUDE_DIR AND EXISTS "${VS_INCLUDE_DIR}/VSHelper4.h")
        set(QTGMC_HAVE_VS_PLUGIN ON)
        if(VAPOURSYNTH_FOUND)
            message(STATUS "QTGMC-HIP VapourSynth plugin: ON (vapoursynth ${VAPOURSYNTH_VERSION}, headers: ${VS_INCLUDE_DIR})")
        else()
            message(STATUS "QTGMC-HIP VapourSynth plugin: ON (headers: ${VS_INCLUDE_DIR})")
        endif()
    elseif(QTGMC_BUILD_VS_PLUGIN_UPPER STREQUAL "ON")
        message(FATAL_ERROR "QTGMC_BUILD_VS_PLUGIN=ON but the VapourSynth API 4 headers "
                            "(VapourSynth4.h + VSHelper4.h, VapourSynth R55+) were not found. "
                            "Install VapourSynth or pass -DVS_INCLUDE_DIR=<dir>.")
    else()
        message(STATUS "QTGMC-HIP VapourSynth plugin: skipped (VapourSynth4.h / VSHelper4.h not found; "
                       "set -DVS_INCLUDE_DIR=<dir> or -DQTGMC_BUILD_VS_PLUGIN=ON to require it)")
    endif()
endif()

if(QTGMC_HAVE_VS_PLUGIN)
    add_library(qtgmc_hip_vs MODULE src/vs_plugin.cpp)
    set_target_properties(qtgmc_hip_vs PROPERTIES
        OUTPUT_NAME               qtgmc_hip     # -> libqtgmc_hip.so (namespace core.qtgmc_hip)
        PREFIX                    "lib"
        CXX_VISIBILITY_PRESET     hidden        # only VapourSynthPluginInit2 (VS_EXTERNAL_API) is exported
        VISIBILITY_INLINES_HIDDEN ON
        CUDA_RUNTIME_LIBRARY      Shared
    )
    target_include_directories(qtgmc_hip_vs PRIVATE ${VS_INCLUDE_DIR})
    target_link_libraries(qtgmc_hip_vs PRIVATE qtgmc_core ${CMAKE_DL_LIBS})
    target_compile_options(qtgmc_hip_vs PRIVATE
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -Wall -Wextra>
    )
    if(NOT APPLE AND NOT WIN32)
        target_link_options(qtgmc_hip_vs PRIVATE
            "LINKER:--exclude-libs,ALL"     # never re-export symbols of the static core / runtimes
            "LINKER:--no-undefined"
            "LINKER:-z,nodelete"            # survive dlclose (core teardown): GPU runtimes dislike unload
            "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/vs_plugin.map"
        )
        set_property(TARGET qtgmc_hip_vs APPEND PROPERTY
            LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/vs_plugin.map")
    endif()
endif()

# ----------------------------------------------------------------------------
# nnedi3_weights.bin next to qtgmc-hip / libqtgmc_hip.so (both live in the build dir), copied
# from the sibling znedi3 repo by ONE custom command: per-target POST_BUILD copies raced under -j.
# ----------------------------------------------------------------------------
set(QTGMC_WEIGHTS_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../znedi3/nnedi3_weights.bin")
if(EXISTS "${QTGMC_WEIGHTS_SRC}" AND (QTGMC_BUILD_CLI OR QTGMC_HAVE_VS_PLUGIN))
    add_custom_command(
        OUTPUT  "${CMAKE_CURRENT_BINARY_DIR}/nnedi3_weights.bin"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${QTGMC_WEIGHTS_SRC}"
                "${CMAKE_CURRENT_BINARY_DIR}/nnedi3_weights.bin"
        DEPENDS "${QTGMC_WEIGHTS_SRC}"
        COMMENT "Copying nnedi3_weights.bin into the build directory"
        VERBATIM
    )
    add_custom_target(qtgmc_copy_weights DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/nnedi3_weights.bin")
    if(QTGMC_BUILD_CLI)
        add_dependencies(qtgmc-hip qtgmc_copy_weights)
    endif()
    if(QTGMC_HAVE_VS_PLUGIN)
        add_dependencies(qtgmc_hip_vs qtgmc_copy_weights)
    endif()
endif()

# ----------------------------------------------------------------------------
# Install (cmake --install build [--prefix <dir>]):
#   <prefix>/bin/qtgmc-hip, <prefix>/lib/vapoursynth/libqtgmc_hip.so,
#   <prefix>/share/qtgmc-hip/nnedi3_weights.bin
# ----------------------------------------------------------------------------
include(GNUInstallDirs)
if(QTGMC_BUILD_CLI)
    install(TARGETS qtgmc-hip RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
if(QTGMC_HAVE_VS_PLUGIN)
    install(TARGETS qtgmc_hip_vs LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/vapoursynth)
endif()
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../znedi3/nnedi3_weights.bin"
        DESTINATION ${CMAKE_INSTALL_DATADIR}/qtgmc-hip
        OPTIONAL)
