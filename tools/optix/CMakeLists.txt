cmake_minimum_required(VERSION 3.20)
project(bob_optix LANGUAGES CXX)

find_package(CUDAToolkit REQUIRED)
find_path(OPTIX_INCLUDE_DIR optix.h HINTS ENV OPTIX_ROOT PATH_SUFFIXES include REQUIRED)
if(NOT CUDAToolkit_NVCC_EXECUTABLE)
    message(FATAL_ERROR "Install a CUDA toolkit with nvcc to build the GPU programs")
endif()

# The native executable and Python library share exactly the same implementation.
add_library(bob_device OBJECT host.cpp terrain.cpp pattern.cpp box_csg.cpp drill.cpp gear.cpp tee.cpp
                              mesh_csg.cpp mesh_query.cpp mesh_assemble.cpp mesh_build.cpp mesh_validate.cpp)
set_target_properties(bob_device PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(bob_device PUBLIC cxx_std_17)
target_include_directories(bob_device PRIVATE "${OPTIX_INCLUDE_DIR}")
target_link_libraries(bob_device PUBLIC CUDA::cuda_driver ${CMAKE_DL_LIBS})
if(WIN32)
    target_link_libraries(bob_device PUBLIC advapi32)
endif()

# Emit portable PTX. Keep double precision and separate multiplies and adds for
# geometric predicates. Fast math is only used in the path tracer.
foreach(program IN ITEMS pathtrace terrain pattern box_csg drill gear tee mesh_query)
    if(program STREQUAL "pathtrace")
        set(math_flags --use_fast_math)
    else()
        set(math_flags --fmad=false)
    endif()
    set(extra_deps "")
    if(program STREQUAL "mesh_query")
        set(extra_deps mesh_tree.cuh mesh_build.cuh mesh_fill.cuh mesh_large.cuh mesh_validate.cuh)
    endif()
    add_custom_command(OUTPUT ${program}.ptx
        COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" --ptx --std=c++17 ${math_flags}
            --gpu-architecture=compute_75 "-I${OPTIX_INCLUDE_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/${program}.cu" -o ${program}.ptx
        DEPENDS ${program}.cu scene.h terrain.h ${extra_deps}
        VERBATIM)
    list(APPEND device_files "${CMAKE_CURRENT_BINARY_DIR}/${program}.ptx")
endforeach()
add_custom_target(bob_ptx DEPENDS ${device_files})
add_dependencies(bob_device bob_ptx)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}>")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}>")
add_library(bob_optix SHARED)
target_link_libraries(bob_optix PRIVATE bob_device)
set_target_properties(bob_optix PROPERTIES PREFIX "")

option(BOB_NATIVE "Build the Windows GPU edition of the Bob command" OFF)
if(BOB_NATIVE)
    if(NOT WIN32)
        message(FATAL_ERROR "BOB_NATIVE uses the Windows and WSL split. Use the shared library on Linux.")
    endif()
    find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter Development.Embed)
    add_executable(bob native.cpp)
    target_link_libraries(bob PRIVATE bob_device Python3::Python)
    foreach(module IN ITEMS animation bob_cli bob_command bob_gpu bob_scene boolean_model box_csg
                            curve curve_model drill gpu_runtime mesh_csg model_source modeling pattern setup_scene terrain)
        configure_file(${module}.py runtime/${module}.py COPYONLY)
        list(APPEND modules "${CMAKE_CURRENT_SOURCE_DIR}/${module}.py")
    endforeach()
    install(TARGETS bob RUNTIME DESTINATION .)
    install(FILES ${device_files} DESTINATION .)
    install(FILES ${modules} DESTINATION runtime)
endif()
