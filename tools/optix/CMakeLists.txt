cmake_minimum_required(VERSION 3.20)
project(bob_optix LANGUAGES CXX)

find_package(CUDAToolkit REQUIRED)
find_path(OPTIX_INCLUDE_DIR optix.h HINTS ENV OPTIX_ROOT PATH_SUFFIXES include REQUIRED)
if(NOT CUDAToolkit_NVCC_EXECUTABLE)
    message(FATAL_ERROR "Install a CUDA toolkit with nvcc to build pathtrace.ptx")
endif()

add_library(bob_optix SHARED host.cpp)
target_compile_features(bob_optix PRIVATE cxx_std_17)
target_include_directories(bob_optix PRIVATE "${OPTIX_INCLUDE_DIR}")
target_link_libraries(bob_optix PRIVATE CUDA::cuda_driver ${CMAKE_DL_LIBS})
if(WIN32)
    target_link_libraries(bob_optix PRIVATE advapi32)
endif()

# Keep both files together, including for multi-configuration generators.
set_target_properties(bob_optix PROPERTIES
    PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}>"
    RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}>")

# OptiX compiles PTX for the selected GPU at runtime.
add_custom_command(OUTPUT pathtrace.ptx
    COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" --ptx --std=c++17 --use_fast_math
        --gpu-architecture=compute_75 "-I${OPTIX_INCLUDE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/pathtrace.cu" -o pathtrace.ptx
    DEPENDS pathtrace.cu scene.h
    VERBATIM)
add_custom_target(bob_ptx DEPENDS pathtrace.ptx)
add_dependencies(bob_optix bob_ptx)
