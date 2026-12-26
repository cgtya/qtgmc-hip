cmake_minimum_required(VERSION 3.24)

# ============================================================================
# GPU Backend Selection: AUTO (default) | ROCM (AMD HIP) | CUDA (NVIDIA)
#   AMD ROCm build   : cmake -B build -G Ninja
#   NVIDIA CUDA build: cmake -B build -G Ninja -DQTGMC_BACKEND=CUDA
#                      (optional: -DCMAKE_CUDA_ARCHITECTURES="89" or "native")
#
# Windows (run inside a "x64 Native Tools Command Prompt for VS" / vcvars64 environment):
#   AMD HIP SDK / ROCm: cmake -B build -G Ninja -DQTGMC_BACKEND=ROCM
#                         -DCMAKE_CXX_COMPILER="%HIP_PATH%/bin/clang++.exe" (or lib/llvm/bin)
#                         -DCMAKE_HIP_COMPILER="%HIP_PATH%/bin/clang++.exe"
#   NVIDIA CUDA       : cmake -B build -G Ninja -DQTGMC_BACKEND=CUDA   (cl.exe host compiler)
#   Multi-config generators (Visual Studio, Ninja Multi-Config): cmake --build build --config Release
# ============================================================================
set(QTGMC_BACKEND "AUTO" CACHE STRING "GPU backend: AUTO, ROCM, or CUDA")
set_property(CACHE QTGMC_BACKEND PROPERTY STRINGS AUTO ROCM CUDA)

# Build targets: the CLI (FFmpeg I/O optional, Y4M always) and the VapourSynth plugin share the
# FFmpeg-free, position-independent static core library qtgmc_core.
option(QTGMC_BUILD_CLI "Build the qtgmc-hip CLI" ON)
set(QTGMC_CLI_FFMPEG "AUTO" CACHE STRING "CLI FFmpeg support: AUTO|ON|OFF (OFF = Y4M-only CLI)")
set_property(CACHE QTGMC_CLI_FFMPEG PROPERTY STRINGS AUTO ON OFF)
set(QTGMC_BUILD_VS_PLUGIN "AUTO" CACHE STRING "Build VapourSynth plugin: AUTO|ON|OFF")
set_property(CACHE QTGMC_BUILD_VS_PLUGIN PROPERTY STRINGS AUTO ON OFF)
set(QTGMC_WEIGHTS_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../znedi3/nnedi3_weights.bin"
    CACHE FILEPATH "nnedi3_weights.bin copied next to the built binaries and installed")

string(TOUPPER "${QTGMC_CLI_FFMPEG}" QTGMC_CLI_FFMPEG_UPPER)
if(NOT QTGMC_CLI_FFMPEG_UPPER MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "Unsupported QTGMC_CLI_FFMPEG='${QTGMC_CLI_FFMPEG}'. Use AUTO, ON, or OFF.")
endif()

# Build type: a single-config default of Release; multi-config generators (Visual Studio,
# Ninja Multi-Config) would otherwise default to Debug (/MDd -> msvcp140d.dll on Windows).
get_property(_QTGMC_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(_QTGMC_MULTI_CONFIG)
    if(NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_CONFIGURATION_TYPES "Release;RelWithDebInfo" CACHE STRING "Build configurations" FORCE)
    endif()
elseif(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# CUDA runtime, exactly one per module:
#   Linux  : Shared (CUDA::cudart -> libcudart.so). CMake's default (Static) would add
#            -lcudart_static next to CUDA::cudart -> two runtimes in one process (fatal for a plugin).
#   Windows: Static (CUDA::cudart_static). VapourSynth never searches PATH for plugin imports, so a
#            shared cudart64_*.dll would have to ship next to qtgmc_hip.dll; nvcuda.dll comes from
#            the driver and is loaded at runtime by cudart_static.
if(WIN32)
    set(QTGMC_CUDART_KIND Static)
else()
    set(QTGMC_CUDART_KIND Shared)
endif()
set(CMAKE_CUDA_RUNTIME_LIBRARY ${QTGMC_CUDART_KIND})
string(TOUPPER "${QTGMC_BACKEND}" QTGMC_BACKEND_UPPER)

# Windows HIP SDK / ROCm root (HIP_PATH, else ROCM_PATH), as a CMake path without trailing slash
set(_QTGMC_WIN_HIP_ROOT "")
if(WIN32)
    foreach(_v IN ITEMS HIP_PATH ROCM_PATH)
        if(NOT _QTGMC_WIN_HIP_ROOT AND NOT "$ENV{${_v}}" STREQUAL "")
            file(TO_CMAKE_PATH "$ENV{${_v}}" _QTGMC_WIN_HIP_ROOT)
            string(REGEX REPLACE "/+$" "" _QTGMC_WIN_HIP_ROOT "${_QTGMC_WIN_HIP_ROOT}")
        endif()
    endforeach()
endif()

if(QTGMC_BACKEND_UPPER STREQUAL "AUTO")
    if(DEFINED CMAKE_CUDA_COMPILER OR DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(QTGMC_ACTIVE_BACKEND "CUDA")
    elseif(WIN32)
        if(DEFINED CMAKE_HIP_COMPILER)
            set(QTGMC_ACTIVE_BACKEND "ROCM")
        elseif(_QTGMC_WIN_HIP_ROOT AND NOT "$ENV{CUDA_PATH}" STREQUAL "")
            message(FATAL_ERROR "QTGMC_BACKEND=AUTO: both an AMD HIP SDK / ROCm (HIP_PATH/ROCM_PATH="
                                "'${_QTGMC_WIN_HIP_ROOT}') and an NVIDIA CUDA Toolkit (CUDA_PATH="
                                "'$ENV{CUDA_PATH}') are installed. Pass -DQTGMC_BACKEND=ROCM or "
                                "-DQTGMC_BACKEND=CUDA.")
        elseif(_QTGMC_WIN_HIP_ROOT)
            set(QTGMC_ACTIVE_BACKEND "ROCM")
        elseif(NOT "$ENV{CUDA_PATH}" STREQUAL "")
            set(QTGMC_ACTIVE_BACKEND "CUDA")
        else()
            find_program(_QTGMC_HIPCC hipcc)
            find_program(_QTGMC_NVCC nvcc)
            if(_QTGMC_HIPCC)
                set(QTGMC_ACTIVE_BACKEND "ROCM")
            elseif(_QTGMC_NVCC)
                set(QTGMC_ACTIVE_BACKEND "CUDA")
            else()
                set(QTGMC_ACTIVE_BACKEND "ROCM")
            endif()
        endif()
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
    # HIP compiler: ROCm amdclang++ (Linux) / HIP SDK clang++.exe (Windows) unless already specified
    if(NOT DEFINED CMAKE_HIP_COMPILER)
        if(WIN32)
            if(_QTGMC_WIN_HIP_ROOT)
                # ROCm 10.2 / TheRock layout first, then the legacy HIP SDK 5.x/6.x layout
                foreach(_cand IN ITEMS "${_QTGMC_WIN_HIP_ROOT}/lib/llvm/bin/clang++.exe"
                                       "${_QTGMC_WIN_HIP_ROOT}/bin/clang++.exe")
                    if(NOT DEFINED CMAKE_HIP_COMPILER AND EXISTS "${_cand}")
                        set(CMAKE_HIP_COMPILER "${_cand}")
                    endif()
                endforeach()
            endif()
        elseif(EXISTS "/opt/rocm/bin/amdclang++")
            set(CMAKE_HIP_COMPILER "/opt/rocm/bin/amdclang++")
        elseif(EXISTS "/opt/rocm/lib/llvm/bin/amdclang++")
            set(CMAKE_HIP_COMPILER "/opt/rocm/lib/llvm/bin/amdclang++")
        endif()
    endif()

    # Default fat binary. Override with -DCMAKE_HIP_ARCHITECTURES="gfx1201" for fast local builds.
    #   Linux  : ALL RDNA generations (RDNA 1, 2, 3, 4) as COV6 generic targets + native gfx1201 tuning.
    #   Windows: explicit RDNA 2/3/3.5/4 targets. Windows ROCm has no RDNA1 (gfx101x) runtime and
    #            loading generic (COV6) code objects on Windows is unverified.
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
        if(WIN32)
            set(CMAKE_HIP_ARCHITECTURES "gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201")
        else()
            set(CMAKE_HIP_ARCHITECTURES "gfx10-1-generic;gfx10-3-generic;gfx11-generic;gfx12-generic;gfx1201")
        endif()
    endif()

    project(qtgmc-hip LANGUAGES CXX HIP)
    set(CMAKE_HIP_STANDARD 17)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)

    if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        message(WARNING "QTGMC-HIP: the ROCm/HIP backend on Windows is built and tested with the HIP SDK "
                        "clang++ for BOTH C++ and HIP (Ninja generator, vcvars64 environment). The C++ "
                        "compiler is MSVC (${CMAKE_CXX_COMPILER}); reconfigure a fresh build directory with "
                        "-G Ninja -DCMAKE_CXX_COMPILER=\"${CMAKE_HIP_COMPILER}\" "
                        "-DCMAKE_HIP_COMPILER=\"${CMAKE_HIP_COMPILER}\".")
    endif()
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

if(WIN32)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS
                            _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
endif()

# Host C++ flags by compiler frontend (cl.exe / clang-cl vs GCC / Clang / amdclang / HIP clang++).
# CMAKE_CXX_COMPILER_FRONTEND_VARIANT (the $<CXX_COMPILER_FRONTEND_VARIANT> genex needs CMake 3.30).
function(qtgmc_apply_host_flags tgt)
    if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        target_compile_options(${tgt} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:/W3;/utf-8;/permissive-;/Zc:__cplusplus;/Zc:preprocessor;/EHsc>")
    else()
        # -O3 also for RelWithDebInfo (-O2 -g); Debug keeps the compiler default (-O0)
        target_compile_options(${tgt} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>"
            "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-O3>")
    endif()
endfunction()

# Single per-config output directory for qtgmc-hip, the plugin and nnedi3_weights.bin
if(_QTGMC_MULTI_CONFIG)
    # A genex in *_OUTPUT_DIRECTORY suppresses the generator's own per-config subdir (no Release/Release)
    set(QTGMC_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>")
else()
    set(QTGMC_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}")
endif()

# FFmpeg-free core host sources (src/qtgmc_io.cpp + FFmpeg belong to the CLI only)
set(QTGMC_CORE_HOST_SOURCES
    src/qtgmc_autotune.cpp      # source analysis and trial runs for --auto / core.qtgmc_hip.AutoTune
    src/qtgmc_config.cpp
    src/qtgmc_nnedi3.cpp
    src/qtgmc_pipeline.cpp
    src/qtgmc_platform.cpp      # the only TU with OS headers (<windows.h> / <dlfcn.h> / <unistd.h>)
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
    if(WIN32)
        if(_QTGMC_WIN_HIP_ROOT)
            list(APPEND CMAKE_PREFIX_PATH "${_QTGMC_WIN_HIP_ROOT}")
        endif()
        if(NOT "$ENV{ROCM_PATH}" STREQUAL "")
            file(TO_CMAKE_PATH "$ENV{ROCM_PATH}" _QTGMC_ROCM_ENV)
            list(APPEND CMAKE_PREFIX_PATH "${_QTGMC_ROCM_ENV}")
        endif()
    else()
        if(NOT "$ENV{ROCM_PATH}" STREQUAL "")
            list(APPEND CMAKE_PREFIX_PATH "$ENV{ROCM_PATH}")
        endif()
        list(APPEND CMAKE_PREFIX_PATH "/opt/rocm")
    endif()
    list(REMOVE_DUPLICATES CMAKE_PREFIX_PATH)
    find_package(hip REQUIRED)
    message(STATUS "QTGMC-HIP Backend: ROCm/HIP | Targets: ${CMAKE_HIP_ARCHITECTURES}")

    foreach(_k IN LISTS QTGMC_KERNEL_NAMES)
        set(_kpath "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/${_k}.hip")
        set_source_files_properties("${_kpath}" PROPERTIES LANGUAGE HIP)
        list(APPEND QTGMC_KERNEL_SOURCES "${_kpath}")
    endforeach()
else()
    find_package(CUDAToolkit REQUIRED)
    message(STATUS "QTGMC-HIP Backend: NVIDIA CUDA | Targets: ${CMAKE_CUDA_ARCHITECTURES} | cudart: ${QTGMC_CUDART_KIND}")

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
    CUDA_RUNTIME_LIBRARY       ${QTGMC_CUDART_KIND}
)
target_include_directories(qtgmc_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
# dladdr() in src/qtgmc_platform.cpp (empty on Windows / glibc >= 2.34)
target_link_libraries(qtgmc_core PRIVATE ${CMAKE_DL_LIBS})
# std::thread in src/qtgmc_autotune.cpp (no extra library on Windows / glibc >= 2.34)
find_package(Threads REQUIRED)
target_link_libraries(qtgmc_core PRIVATE Threads::Threads)
qtgmc_apply_host_flags(qtgmc_core)

if(QTGMC_ACTIVE_BACKEND STREQUAL "ROCM")
    # hip::host -> hip::amdhip64 carries <rocm>/include (no hard-coded /opt/rocm/include)
    target_link_libraries(qtgmc_core PUBLIC hip::host)
    # -ffast-math implies -ffinite-math-only, under which clang deletes the isfinite() guards of the
    # motion-vector samplers. nvcc's --use_fast_math only selects FTZ, approximate div/sqrt and FMA
    # and keeps them. Kernels stay at -O3 in Debug builds too.
    target_compile_options(qtgmc_core PRIVATE
        "$<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only;-munsafe-fp-atomics>"
    )
else()
    target_compile_definitions(qtgmc_core PUBLIC QTGMC_BACKEND_CUDA=1)
    if(QTGMC_CUDART_KIND STREQUAL "Static")
        target_link_libraries(qtgmc_core PUBLIC CUDA::cudart_static)
    else()
        target_link_libraries(qtgmc_core PUBLIC CUDA::cudart)
    endif()
    target_compile_options(qtgmc_core PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-O3;--use_fast_math;--expt-relaxed-constexpr>"
        # nvcc's Windows host pass is cl.exe (-allow-unsupported-compiler is deliberately not enabled)
        "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${MSVC}>>:-Xcompiler=/utf-8;-Xcompiler=/Zc:__cplusplus;-Xcompiler=/W3>"
    )
endif()

# ----------------------------------------------------------------------------
# qtgmc-hip CLI (Y4M always; FFmpeg I/O when QTGMC_HAVE_FFMPEG)
#   FFmpeg discovery: pkg-config (Linux, MSYS2, vcpkg) -> find_path/find_library with
#   -DFFMPEG_ROOT=<dir> or $ENV{FFMPEG_ROOT} (BtbN "win64-...-shared" builds, vcpkg installed dir)
# ----------------------------------------------------------------------------
set(QTGMC_HAVE_FFMPEG OFF)
if(QTGMC_BUILD_CLI)
    if(NOT QTGMC_CLI_FFMPEG_UPPER STREQUAL "OFF")
        find_package(PkgConfig QUIET)
        if(PKG_CONFIG_FOUND)
            pkg_check_modules(FFMPEG QUIET IMPORTED_TARGET
                libavformat
                libavcodec
                libavutil
            )
        endif()
        if(FFMPEG_FOUND)
            set(QTGMC_HAVE_FFMPEG ON)
            set(QTGMC_FFMPEG_TARGET PkgConfig::FFMPEG)
            message(STATUS "QTGMC-HIP CLI FFmpeg: ON (pkg-config libavformat ${FFMPEG_libavformat_VERSION})")
        else()
            set(FFMPEG_ROOT "$ENV{FFMPEG_ROOT}" CACHE PATH "FFmpeg root (include/, lib/, bin/) for the CLI")
            find_path(FFMPEG_INCLUDE_DIR libavformat/avformat.h
                HINTS ${FFMPEG_ROOT} ENV FFMPEG_ROOT
                PATH_SUFFIXES include
            )
            set(_QTGMC_FFMPEG_LIBS "")
            set(_QTGMC_FFMPEG_ALL ON)
            foreach(_l IN ITEMS avformat avcodec avutil)
                find_library(FFMPEG_${_l}_LIBRARY NAMES ${_l} lib${_l}
                    HINTS ${FFMPEG_ROOT} ENV FFMPEG_ROOT
                    PATH_SUFFIXES lib lib64
                )
                if(FFMPEG_${_l}_LIBRARY)
                    list(APPEND _QTGMC_FFMPEG_LIBS "${FFMPEG_${_l}_LIBRARY}")
                else()
                    set(_QTGMC_FFMPEG_ALL OFF)
                endif()
            endforeach()
            if(FFMPEG_INCLUDE_DIR AND _QTGMC_FFMPEG_ALL)
                add_library(qtgmc_ffmpeg INTERFACE)
                target_include_directories(qtgmc_ffmpeg INTERFACE "${FFMPEG_INCLUDE_DIR}")
                target_link_libraries(qtgmc_ffmpeg INTERFACE ${_QTGMC_FFMPEG_LIBS})
                set(QTGMC_HAVE_FFMPEG ON)
                set(QTGMC_FFMPEG_TARGET qtgmc_ffmpeg)
                # Runtime DLLs of shared Windows builds: <root>/bin next to <root>/include
                get_filename_component(_QTGMC_FFMPEG_PREFIX "${FFMPEG_INCLUDE_DIR}" DIRECTORY)
                if(NOT FFMPEG_BIN_DIR AND EXISTS "${_QTGMC_FFMPEG_PREFIX}/bin")
                    set(FFMPEG_BIN_DIR "${_QTGMC_FFMPEG_PREFIX}/bin" CACHE PATH "FFmpeg runtime DLL directory")
                endif()
                message(STATUS "QTGMC-HIP CLI FFmpeg: ON (headers: ${FFMPEG_INCLUDE_DIR})")
            endif()
        endif()
        if(NOT QTGMC_HAVE_FFMPEG)
            if(QTGMC_CLI_FFMPEG_UPPER STREQUAL "ON")
                message(FATAL_ERROR "QTGMC_CLI_FFMPEG=ON but FFmpeg (libavformat, libavcodec, libavutil) was "
                                    "not found via pkg-config or FFMPEG_ROOT. Install FFmpeg development "
                                    "files, pass -DFFMPEG_ROOT=<dir>, or use -DQTGMC_CLI_FFMPEG=OFF.")
            endif()
            message(STATUS "QTGMC-HIP CLI FFmpeg: OFF (FFmpeg not found; building a Y4M-only CLI - "
                           "pass -DFFMPEG_ROOT=<dir> or -DQTGMC_CLI_FFMPEG=ON to require it)")
        endif()
    else()
        message(STATUS "QTGMC-HIP CLI FFmpeg: OFF (QTGMC_CLI_FFMPEG=OFF, Y4M-only CLI)")
    endif()

    add_executable(qtgmc-hip src/main.cpp src/qtgmc_io.cpp)
    set_target_properties(qtgmc-hip PROPERTIES CUDA_RUNTIME_LIBRARY ${QTGMC_CUDART_KIND})
    target_link_libraries(qtgmc-hip PRIVATE qtgmc_core)
    if(QTGMC_HAVE_FFMPEG)
        target_link_libraries(qtgmc-hip PRIVATE ${QTGMC_FFMPEG_TARGET})
        target_compile_definitions(qtgmc-hip PRIVATE QTGMC_HAVE_FFMPEG=1)
    else()
        target_compile_definitions(qtgmc-hip PRIVATE QTGMC_HAVE_FFMPEG=0)
    endif()
    qtgmc_apply_host_flags(qtgmc-hip)
    if(_QTGMC_MULTI_CONFIG)
        set_target_properties(qtgmc-hip PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${QTGMC_OUT_DIR}"
            LIBRARY_OUTPUT_DIRECTORY "${QTGMC_OUT_DIR}"
        )
    endif()
endif()

# ----------------------------------------------------------------------------
# VapourSynth plugin (API 4.0 base -> loads in VapourSynth R55+)
#   Linux: libqtgmc_hip.so | Windows: qtgmc_hip.dll
# ----------------------------------------------------------------------------
string(TOUPPER "${QTGMC_BUILD_VS_PLUGIN}" QTGMC_BUILD_VS_PLUGIN_UPPER)
if(NOT QTGMC_BUILD_VS_PLUGIN_UPPER MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "Unsupported QTGMC_BUILD_VS_PLUGIN='${QTGMC_BUILD_VS_PLUGIN}'. Use AUTO, ON, or OFF.")
endif()

set(QTGMC_HAVE_VS_PLUGIN OFF)
if(NOT QTGMC_BUILD_VS_PLUGIN_UPPER STREQUAL "OFF")
    # Header discovery (plugins never link against libvapoursynth; only the headers are needed):
    #   1. explicit -DVS_INCLUDE_DIR=<dir> (cached, so every find_path below is then a no-op)
    #   2. pkg-config vapoursynth >= 55 hints + the default search paths
    #   3. Python probe: vapoursynth.get_include() (R7x+ pip / wheel installs, all OSes)
    #   4. Windows: $VAPOURSYNTH_SDK, %ProgramFiles% / %LOCALAPPDATA% installs, registry
    set(_QTGMC_VS_SUFFIXES vapoursynth include/vapoursynth sdk/include/vapoursynth sdk/include)
    if(NOT VS_INCLUDE_DIR)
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
    endif()
    if(NOT VS_INCLUDE_DIR)
        find_package(Python3 COMPONENTS Interpreter QUIET)   # -DPython3_EXECUTABLE=<python> to pick one
        if(Python3_Interpreter_FOUND)
            execute_process(
                COMMAND "${Python3_EXECUTABLE}" -c
                        "import vapoursynth, sys; sys.stdout.write(vapoursynth.get_include())"
                RESULT_VARIABLE _QTGMC_VS_PY_RC
                OUTPUT_VARIABLE _QTGMC_VS_PY_INC
                ERROR_QUIET
                OUTPUT_STRIP_TRAILING_WHITESPACE
                TIMEOUT 60
            )
            if(_QTGMC_VS_PY_RC EQUAL 0 AND _QTGMC_VS_PY_INC)
                file(TO_CMAKE_PATH "${_QTGMC_VS_PY_INC}" _QTGMC_VS_PY_INC)
                find_path(VS_INCLUDE_DIR VapourSynth4.h
                    HINTS "${_QTGMC_VS_PY_INC}"
                    PATH_SUFFIXES ${_QTGMC_VS_SUFFIXES}
                    NO_DEFAULT_PATH
                )
            endif()
        endif()
    endif()
    if(NOT VS_INCLUDE_DIR AND WIN32)
        file(TO_CMAKE_PATH "$ENV{VAPOURSYNTH_SDK}" _QTGMC_VS_SDK)
        file(TO_CMAKE_PATH "$ENV{ProgramFiles}" _QTGMC_PF)
        file(TO_CMAKE_PATH "$ENV{LOCALAPPDATA}" _QTGMC_LAD)
        find_path(VS_INCLUDE_DIR VapourSynth4.h
            HINTS
                "${_QTGMC_VS_SDK}"
                "${_QTGMC_PF}/VapourSynth"
                "${_QTGMC_LAD}/Programs/VapourSynth"
                "[HKEY_LOCAL_MACHINE\\SOFTWARE\\VapourSynth;Path]"
                "[HKEY_CURRENT_USER\\SOFTWARE\\VapourSynth;Path]"
            PATH_SUFFIXES ${_QTGMC_VS_SUFFIXES}
        )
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
    elseif(WIN32)
        # A silently skipped plugin is the most likely Windows support question: be loud
        message(WARNING "QTGMC-HIP VapourSynth plugin: skipped (VapourSynth4.h / VSHelper4.h not found via "
                        "-DVS_INCLUDE_DIR, pkg-config, 'python -c \"import vapoursynth\"', VAPOURSYNTH_SDK or "
                        "the VapourSynth install / registry). Pass -DVS_INCLUDE_DIR=<dir> (or "
                        "-DPython3_EXECUTABLE=<python with vapoursynth>) or -DQTGMC_BUILD_VS_PLUGIN=ON "
                        "to require it.")
    else()
        message(STATUS "QTGMC-HIP VapourSynth plugin: skipped (VapourSynth4.h / VSHelper4.h not found; "
                       "set -DVS_INCLUDE_DIR=<dir> or -DQTGMC_BUILD_VS_PLUGIN=ON to require it)")
    endif()
endif()

if(QTGMC_HAVE_VS_PLUGIN)
    add_library(qtgmc_hip_vs MODULE src/vs_plugin.cpp)
    if(WIN32)
        set(_QTGMC_VS_PREFIX "")        # -> qtgmc_hip.dll
    else()
        set(_QTGMC_VS_PREFIX "lib")     # -> libqtgmc_hip.so
    endif()
    set_target_properties(qtgmc_hip_vs PROPERTIES
        OUTPUT_NAME               qtgmc_hip     # namespace core.qtgmc_hip (from configPlugin)
        PREFIX                    "${_QTGMC_VS_PREFIX}"
        CXX_VISIBILITY_PRESET     hidden        # only VapourSynthPluginInit2 (VS_EXTERNAL_API) is exported
        VISIBILITY_INLINES_HIDDEN ON
        CUDA_RUNTIME_LIBRARY      ${QTGMC_CUDART_KIND}
    )
    if(_QTGMC_MULTI_CONFIG)
        set_target_properties(qtgmc_hip_vs PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${QTGMC_OUT_DIR}"
            RUNTIME_OUTPUT_DIRECTORY "${QTGMC_OUT_DIR}"
        )
    endif()
    target_include_directories(qtgmc_hip_vs PRIVATE ${VS_INCLUDE_DIR})
    target_compile_definitions(qtgmc_hip_vs PRIVATE
        "QTGMC_VS_PLUGIN_FILENAME=\"$<TARGET_FILE_NAME:qtgmc_hip_vs>\"")
    target_link_libraries(qtgmc_hip_vs PRIVATE qtgmc_core)
    qtgmc_apply_host_flags(qtgmc_hip_vs)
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
# nnedi3_weights.bin next to qtgmc-hip / the plugin (both live in QTGMC_OUT_DIR: the build dir, or
# build/<Config> for multi-config generators), copied by ONE custom command: per-target POST_BUILD
# copies raced under -j.
# ----------------------------------------------------------------------------
if(EXISTS "${QTGMC_WEIGHTS_SRC}" AND (QTGMC_BUILD_CLI OR QTGMC_HAVE_VS_PLUGIN))
    add_custom_command(
        OUTPUT  "${QTGMC_OUT_DIR}/nnedi3_weights.bin"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${QTGMC_WEIGHTS_SRC}"
                "${QTGMC_OUT_DIR}/nnedi3_weights.bin"
        DEPENDS "${QTGMC_WEIGHTS_SRC}"
        COMMENT "Copying nnedi3_weights.bin into the build directory"
        VERBATIM
    )
    add_custom_target(qtgmc_copy_weights DEPENDS "${QTGMC_OUT_DIR}/nnedi3_weights.bin")
    if(QTGMC_BUILD_CLI)
        add_dependencies(qtgmc-hip qtgmc_copy_weights)
    endif()
    if(QTGMC_HAVE_VS_PLUGIN)
        add_dependencies(qtgmc_hip_vs qtgmc_copy_weights)
    endif()
endif()

# ----------------------------------------------------------------------------
# Install (cmake --install build [--config Release] [--prefix <dir>]):
#   Linux  : <prefix>/bin/qtgmc-hip, <prefix>/lib/vapoursynth/libqtgmc_hip.so,
#            <prefix>/share/qtgmc-hip/nnedi3_weights.bin
#   Windows: flat portable package (VapourSynth autoload is not recursive):
#            <prefix>/vapoursynth/qtgmc_hip.dll + vapoursynth/qtgmc_hip/nnedi3_weights.bin,
#            <prefix>/cli/qtgmc-hip.exe + cli/nnedi3_weights.bin (+ FFmpeg DLLs)
# ----------------------------------------------------------------------------
if(WIN32)
    if(QTGMC_HAVE_VS_PLUGIN)
        install(TARGETS qtgmc_hip_vs LIBRARY DESTINATION vapoursynth)   # MODULE => LIBRARY on DLL platforms
        install(FILES "${QTGMC_WEIGHTS_SRC}" DESTINATION vapoursynth/qtgmc_hip OPTIONAL)
    endif()
    if(QTGMC_BUILD_CLI)
        if(QTGMC_HAVE_FFMPEG AND FFMPEG_BIN_DIR AND IS_DIRECTORY "${FFMPEG_BIN_DIR}")
            # FFmpeg DLLs (+ their transitive deps) next to qtgmc-hip.exe; system / GPU driver DLLs excluded
            install(TARGETS qtgmc-hip
                RUNTIME_DEPENDENCIES
                    PRE_EXCLUDE_REGEXES "^api-ms-.*" "^ext-ms-.*" "^amdhip64.*" "^nvcuda.*"
                    POST_EXCLUDE_REGEXES ".*[Ss][Yy][Ss][Tt][Ee][Mm]32/.*"
                    DIRECTORIES "${FFMPEG_BIN_DIR}"
                RUNTIME DESTINATION cli
            )
        else()
            install(TARGETS qtgmc-hip RUNTIME DESTINATION cli)
            if(QTGMC_HAVE_FFMPEG)
                message(STATUS "QTGMC-HIP: FFmpeg runtime DLLs are not installed automatically "
                               "(set -DFFMPEG_BIN_DIR=<dir with avformat-*.dll> or use vcpkg app-local deps)")
            endif()
        endif()
        install(FILES "${QTGMC_WEIGHTS_SRC}" DESTINATION cli OPTIONAL)
    endif()
else()
    include(GNUInstallDirs)
    if(QTGMC_BUILD_CLI)
        install(TARGETS qtgmc-hip RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
    if(QTGMC_HAVE_VS_PLUGIN)
        install(TARGETS qtgmc_hip_vs LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/vapoursynth)
    endif()
    install(FILES "${QTGMC_WEIGHTS_SRC}"
            DESTINATION ${CMAKE_INSTALL_DATADIR}/qtgmc-hip
            OPTIONAL)
endif()
