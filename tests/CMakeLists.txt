add_executable(test_check test_check.cpp)
target_link_libraries(test_check PRIVATE pp_flags)
pp_add_test(test_check)

add_executable(test_simd test_simd.cpp)
target_link_libraries(test_simd PRIVATE pp_flags)
pp_add_test(test_simd)

add_executable(test_build_info test_build_info.cpp)
target_link_libraries(test_build_info PRIVATE pp_flags)
pp_add_test(test_build_info)

add_executable(test_thread_times test_thread_times.cpp)
target_link_libraries(test_thread_times PRIVATE pp_flags)
pp_add_test(test_thread_times)

add_executable(test_aligned test_aligned.cpp)
target_link_libraries(test_aligned PRIVATE pp_flags)
pp_add_test(test_aligned)

add_executable(test_timer test_timer.cpp)
target_link_libraries(test_timer PRIVATE pp_flags)
pp_add_test(test_timer)

add_executable(test_stats test_stats.cpp)
target_link_libraries(test_stats PRIVATE pp_flags)
pp_add_test(test_stats)

add_executable(test_omp_setup test_omp_setup.cpp)
target_link_libraries(test_omp_setup PRIVATE pp_flags)
pp_add_test(test_omp_setup)

add_executable(test_csv test_csv.cpp)
target_link_libraries(test_csv PRIVATE pp_flags)
pp_add_test(test_csv)

add_executable(test_cli test_cli.cpp)
target_link_libraries(test_cli PRIVATE pp_flags)
pp_add_test(test_cli)
