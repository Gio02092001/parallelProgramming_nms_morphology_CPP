cmake_minimum_required(VERSION 3.20)
project(parallel_nms_morph LANGUAGES CXX)

# The compiler is chosen at configure time (-DCMAKE_CXX_COMPILER=clang++ or g++),
# see scripts/build.sh. Measurements use clang++ with libomp; g++ is used for
# ASan, UBSan and for repeating the best variants.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Debug and release builds are never compared: Release unless asked otherwise.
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

# Every target links pp_flags and gets the same flags and OpenMP runtime.
add_library(pp_flags INTERFACE)
target_link_libraries(pp_flags INTERFACE OpenMP::OpenMP_CXX)
target_compile_options(pp_flags INTERFACE
    -Wall -Wextra
    # No FMA contraction: parallel and sequential results stay bit-identical.
    -ffp-contract=off)
# Release keeps CMake's -O3 -DNDEBUG; -ffast-math is never used.

target_compile_options(pp_flags INTERFACE -march=native)

if(PP_VECTORIZE)
    target_compile_definitions(pp_flags INTERFACE PP_VECTORIZE=1)
else()
    # omp simd vectorizes even with these flags, so the code also hides the
    # pragma behind PP_VECTORIZE=0.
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
    # TSan understands OpenMP barriers only with clang and libarcher.
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "PP_SANITIZER=thread needs clang++ (libgomp gives false races)")
    endif()
    target_compile_options(pp_flags INTERFACE -fsanitize=thread -g -fno-omit-frame-pointer)
    target_link_options(pp_flags INTERFACE -fsanitize=thread)
    # Without libarcher TSan reports false races inside libomp; under WSL2 it
    # may also need ASLR disabled (setarch -R). Tests get both via pp_add_test.
    get_filename_component(pp_omp_dir "${OpenMP_omp_LIBRARY}" DIRECTORY)
    find_library(PP_ARCHER_LIBRARY archer HINTS "${pp_omp_dir}" REQUIRED)
    set(PP_TEST_ENV "OMP_TOOL_LIBRARIES=${PP_ARCHER_LIBRARY}"
                    "TSAN_OPTIONS=ignore_noninstrumented_modules=1")
    set(PP_TEST_LAUNCHER setarch x86_64 -R)
elseif(PP_SANITIZER STREQUAL "address")
    target_compile_options(pp_flags INTERFACE -fsanitize=address -g -fno-omit-frame-pointer)
    target_link_options(pp_flags INTERFACE -fsanitize=address)
elseif(PP_SANITIZER STREQUAL "undefined")
    # Without -fno-sanitize-recover UBSan prints the error and exits 0, so
    # ctest would pass.
    target_compile_options(pp_flags INTERFACE -fsanitize=undefined -fno-sanitize-recover=all
                                              -g -fno-omit-frame-pointer)
    target_link_options(pp_flags INTERFACE -fsanitize=undefined -fno-sanitize-recover=all)
elseif(NOT PP_SANITIZER STREQUAL "")
    message(FATAL_ERROR "Unknown PP_SANITIZER '${PP_SANITIZER}'")
endif()

enable_testing()

# pp_add_test(<target>): registers a test executable with the sanitizer setup.
function(pp_add_test target)
    add_test(NAME ${target} COMMAND ${PP_TEST_LAUNCHER} $<TARGET_FILE:${target}>)
    if(PP_TEST_ENV)
        set_tests_properties(${target} PROPERTIES ENVIRONMENT "${PP_TEST_ENV}")
    endif()
endfunction()

message(STATUS "pp: compiler ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}, "
               "build ${CMAKE_BUILD_TYPE}, vectorize ${PP_VECTORIZE}, "
               "sanitizer '${PP_SANITIZER}', OpenMP ${OpenMP_CXX_VERSION}")
