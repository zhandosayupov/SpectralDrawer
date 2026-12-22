cmake_minimum_required(VERSION 3.18)
project(SpectralDrawer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(SPECTRAL_CUDA "Build the CUDA backend (needs the CUDA toolkit)" OFF)
option(SPECTRAL_NATIVE "Optimise for the build machine's CPU (-march=native)" OFF)

add_library(spectral
  src/graph.cpp src/backend.cpp src/backend_cpu.cpp src/eigen.cpp src/layout.cpp
  src/partition.cpp src/svg.cpp)
target_include_directories(spectral PUBLIC include)
if(NOT MSVC)
  target_compile_options(spectral PRIVATE -Wall -Wextra)
  if(SPECTRAL_NATIVE)
    target_compile_options(spectral PRIVATE -march=native)
  endif()
endif()

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(spectral PUBLIC OpenMP::OpenMP_CXX)
endif()

if(SPECTRAL_CUDA)
  # The backend calls only host APIs (cuSPARSE, cuBLAS), so no CUDA compiler is needed.
  find_path(CUDA_INCLUDE_DIR cuda_runtime.h HINTS ENV CUDA_PATH /usr/local/cuda PATH_SUFFIXES include REQUIRED)
  foreach(lib cudart cublas cusparse)
    find_library(CUDA_${lib}_LIBRARY ${lib} HINTS ENV CUDA_PATH /usr/local/cuda PATH_SUFFIXES lib64 lib lib/x64 REQUIRED)
    target_link_libraries(spectral PUBLIC ${CUDA_${lib}_LIBRARY})
  endforeach()
  target_sources(spectral PRIVATE src/backend_cuda.cpp)
  target_include_directories(spectral SYSTEM PRIVATE ${CUDA_INCLUDE_DIR})
  target_compile_definitions(spectral PRIVATE SPECTRAL_HAS_CUDA)
endif()

add_executable(spectral_draw src/main.cpp)
target_link_libraries(spectral_draw PRIVATE spectral)

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
