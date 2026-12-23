cmake_minimum_required(VERSION 3.20)
project(parallel_nms_morph LANGUAGES CXX)

# Use scripts/build.sh to choose the compiler (clang++ or g++) and the build.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Release by default: debug builds are not valid for measurements.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(PP_VECTORIZE "Compiler auto-vectorization and omp simd pragmas (vec build)" ON)
option(PP_VEC_REPORT "Print the compiler vectorization report" OFF)
set(PP_SANITIZER "" CACHE STRING "Sanitizer: empty, thread, address or undefined")
set_property(CACHE PP_SANITIZER PROPERTY STRINGS "" thread address undefined)

find_package(OpenMP REQUIRED)

set(PP_IS_CLANG $<CXX_COMPILER_ID:Clang>)
set(PP_IS_GCC $<CXX_COMPILER_ID:GNU>)

# Common flags and OpenMP: every executable links pp_flags.
add_library(pp_flags INTERFACE)
target_include_directories(pp_flags INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(pp_flags INTERFACE OpenMP::OpenMP_CXX)
target_compile_options(pp_flags INTERFACE
    -Wall -Wextra
    # No FMA, so parallel and sequential results can be compared bit by bit.
    -ffp-contract=off)
# No -ffast-math: it can change the order of floating-point operations.

target_compile_options(pp_flags INTERFACE -march=native)

if(PP_VECTORIZE)
    target_compile_definitions(pp_flags INTERFACE PP_VECTORIZE=1)
else()
    # These flags turn off auto-vectorization, but not omp simd.
    target_compile_definitions(pp_flags INTERFACE PP_VECTORIZE=0)
    target_compile_options(pp_flags INTERFACE
        $<${PP_IS_CLANG}:-fno-vectorize -fno-slp-vectorize>
        $<${PP_IS_GCC}:-fno-tree-vectorize -fno-tree-slp-vectorize>)
endif()

if(PP_VEC_REPORT)
    target_compile_options(pp_flags INTERFACE
        $<${PP_IS_CLANG}:-Rpass=loop-vectorize -Rpass-missed=loop-vectorize>
        $<${PP_IS_GCC}:-fopt-info-vec-optimized -fopt-info-vec-missed>)
endif()

if(PP_SANITIZER STREQUAL "thread")
    # With g++, TSan reports false races in OpenMP code.
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "PP_SANITIZER=thread needs clang++ (libgomp gives false races)")
    endif()
    target_compile_options(pp_flags INTERFACE -fsanitize=thread -g -fno-omit-frame-pointer)
    target_link_options(pp_flags INTERFACE -fsanitize=thread)
    # TSan needs libarcher to understand OpenMP, and ASLR disabled under WSL2.
    get_filename_component(pp_omp_dir "${OpenMP_omp_LIBRARY}" DIRECTORY)
    find_library(PP_ARCHER_LIBRARY archer HINTS "${pp_omp_dir}" REQUIRED)
    set(PP_TEST_ENV "OMP_TOOL_LIBRARIES=${PP_ARCHER_LIBRARY}"
                    "TSAN_OPTIONS=ignore_noninstrumented_modules=1")
    set(PP_TEST_LAUNCHER setarch x86_64 -R)
elseif(PP_SANITIZER STREQUAL "address")
    target_compile_options(pp_flags INTERFACE -fsanitize=address -g -fno-omit-frame-pointer)
    target_link_options(pp_flags INTERFACE -fsanitize=address)
elseif(PP_SANITIZER STREQUAL "undefined")
    # Stop at the first error, otherwise the test would pass.
    target_compile_options(pp_flags INTERFACE -fsanitize=undefined -fno-sanitize-recover=all
                                              -g -fno-omit-frame-pointer)
    target_link_options(pp_flags INTERFACE -fsanitize=undefined -fno-sanitize-recover=all)
elseif(NOT PP_SANITIZER STREQUAL "")
    message(FATAL_ERROR "Unknown PP_SANITIZER '${PP_SANITIZER}'")
endif()

# Write the build name and the compiler in a header, for the CSV files.
if(PP_VECTORIZE)
    set(PP_BUILD_NAME vec)
else()
    set(PP_BUILD_NAME novec)
endif()
# Measurements are valid only in Release, so any other build type is in the name.
string(TOLOWER "${CMAKE_BUILD_TYPE}" pp_build_type)
if(NOT pp_build_type STREQUAL "release")
    string(APPEND PP_BUILD_NAME "-${pp_build_type}")
endif()
if(PP_SANITIZER)
    string(APPEND PP_BUILD_NAME "-${PP_SANITIZER}")
endif()
configure_file(src/common/build_info.hpp.in generated/common/build_info.hpp @ONLY)
target_include_directories(pp_flags INTERFACE ${CMAKE_CURRENT_BINARY_DIR}/generated)

enable_testing()

# Adds a test that runs the program of a target with the given arguments, with the
# settings needed by the sanitizer.
function(pp_add_run name target)
    add_test(NAME ${name} COMMAND ${PP_TEST_LAUNCHER} $<TARGET_FILE:${target}> ${ARGN})
    if(PP_TEST_ENV)
        set_tests_properties(${name} PROPERTIES ENVIRONMENT "${PP_TEST_ENV}")
    endif()
endfunction()

# Adds a test program to ctest, under the name of its target.
function(pp_add_test target)
    pp_add_run(${target} ${target})
endfunction()

add_subdirectory(tests)
add_subdirectory(bench)

message(STATUS "pp: compiler ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}, "
               "build ${CMAKE_BUILD_TYPE}, vectorize ${PP_VECTORIZE}, "
               "sanitizer '${PP_SANITIZER}', OpenMP ${OpenMP_CXX_VERSION}")
