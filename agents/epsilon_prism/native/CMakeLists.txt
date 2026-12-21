# SPDX-License-Identifier: GPL-3.0-or-later
cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  message(FATAL_ERROR "Set CMAKE_CUDA_ARCHITECTURES to the CUDA target architecture (e.g. 86, 89, 120)")
endif()
if(NOT DEFINED PRISM_EPSILON_DIR)
  message(FATAL_ERROR "Set PRISM_EPSILON_DIR to the KoutaChan/Epsilon checkout path")
endif()

project(prism_native LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

set(PRISM_COMMON "${PRISM_EPSILON_DIR}/epsilon-prism-kernel/common/src/main/native")
set(PRISM_CUDA_DIR "${PRISM_EPSILON_DIR}/epsilon-prism-kernel/cuda/src/main/native")

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(shared_sources "${PRISM_COMMON}/cache/candidate_offset_cache.cc")
set(manifest "${PRISM_COMMON}/inference/inference_sources.txt")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${manifest}")
file(STRINGS "${manifest}" files)
foreach(file IN LISTS files)
  list(APPEND shared_sources "${PRISM_COMMON}/inference/${file}")
endforeach()
set_source_files_properties(${shared_sources} PROPERTIES LANGUAGE CUDA)

add_library(prism_native SHARED ${shared_sources} prism_native_c.cu)
target_include_directories(prism_native PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${PRISM_CUDA_DIR}"
  "${PRISM_COMMON}"
  "${PRISM_COMMON}/inference"
  "${PRISM_COMMON}/collection"
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_definitions(prism_native PRIVATE PRISM_CHECKED=0 PRISM_NATIVE_BUILD=1)
target_compile_options(prism_native PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
  "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>"
)
target_link_libraries(prism_native PRIVATE CUDA::cudart)
if(WIN32)
  target_compile_options(prism_native PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>"
  )
  target_compile_definitions(prism_native PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
else()
  target_link_libraries(prism_native PRIVATE ${CMAKE_DL_LIBS})
  target_link_options(prism_native PRIVATE "LINKER:--no-undefined")
endif()
