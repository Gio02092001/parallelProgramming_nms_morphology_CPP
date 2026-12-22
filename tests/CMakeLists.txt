add_executable(test_check test_check.cpp)
target_link_libraries(test_check PRIVATE pp_flags)
pp_add_test(test_check)

add_executable(test_simd test_simd.cpp)
target_link_libraries(test_simd PRIVATE pp_flags)
pp_add_test(test_simd)
