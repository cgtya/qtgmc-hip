cmake_minimum_required(VERSION 3.24)

# ============================================================================
# GPU Backend Selection: AUTO (default) | ROCM (AMD HIP) | CUDA (NVIDIA)
#   AMD ROCm build   : cmake -B build -G Ninja
#   NVIDIA CUDA build: cmake -B build -G Ninja -DQTGMC_BACKEND=CUDA
#                      (optional: -DCMAKE_CUDA_ARCHITECTURES="89" or "native")
# ============================================================================
set(QTGMC_BACKEND "AUTO" CACHE STRING "GPU backend: AUTO, ROCM, or CUDA")
set_property(CACHE QTGMC_BACKEND PROPERTY STRINGS AUTO ROCM CUDA)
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

find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
    libavformat
    libavcodec
    libavutil
)

set(QTGMC_HOST_SOURCES
    src/qtgmc_config.cpp
    src/qtgmc_nnedi3.cpp
    src/qtgmc_pipeline.cpp
    src/qtgmc_io.cpp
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

add_library(qtgmc_hip_core STATIC ${QTGMC_HOST_SOURCES} ${QTGMC_KERNEL_SOURCES})
target_include_directories(qtgmc_hip_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(qtgmc_hip_core PUBLIC
    PkgConfig::FFMPEG
)

if(QTGMC_ACTIVE_BACKEND STREQUAL "ROCM")
    target_include_directories(qtgmc_hip_core PUBLIC /opt/rocm/include)
    target_link_libraries(qtgmc_hip_core PUBLIC hip::host)
    target_compile_options(qtgmc_hip_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
        $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffast-math -munsafe-fp-atomics>
    )
else()
    target_compile_definitions(qtgmc_hip_core PUBLIC QTGMC_BACKEND_CUDA=1)
    target_link_libraries(qtgmc_hip_core PUBLIC CUDA::cudart)
    target_compile_options(qtgmc_hip_core PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3 -Wall -Wextra>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr>
    )
endif()

add_executable(qtgmc-hip src/main.cpp)
target_link_libraries(qtgmc-hip PRIVATE qtgmc_hip_core)
target_compile_options(qtgmc-hip PRIVATE
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -Wall -Wextra>
)

# Copy nnedi3_weights.bin next to the binary if available in the sibling znedi3 repo
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../znedi3/nnedi3_weights.bin")
    add_custom_command(TARGET qtgmc-hip POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/../znedi3/nnedi3_weights.bin"
            "$<TARGET_FILE_DIR:qtgmc-hip>/nnedi3_weights.bin"
        COMMENT "Copying nnedi3_weights.bin next to qtgmc-hip"
    )
endif()
