add_executable(test_check test_check.cpp)
target_link_libraries(test_check PRIVATE pp_flags)
pp_add_test(test_check)

add_executable(test_simd test_simd.cpp)
target_link_libraries(test_simd PRIVATE pp_flags)
pp_add_test(test_simd)

add_executable(test_build_info test_build_info.cpp)
target_link_libraries(test_build_info PRIVATE pp_flags)
# The argument is the sanitizer of the build, if any: the build name must end with it.
pp_add_run(test_build_info test_build_info ${PP_SANITIZER})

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

# The STREAM kernels are in bench/, next to the program that measures them.
add_executable(test_stream test_stream.cpp)
target_include_directories(test_stream PRIVATE ${PROJECT_SOURCE_DIR}/bench)
target_link_libraries(test_stream PRIVATE pp_flags)
pp_add_test(test_stream)

add_executable(test_box test_box.cpp)
target_link_libraries(test_box PRIVATE pp_flags)
pp_add_test(test_box)

add_executable(test_boxes test_boxes.cpp)
target_link_libraries(test_boxes PRIVATE pp_flags)
pp_add_test(test_boxes)

add_executable(test_order test_order.cpp)
target_link_libraries(test_order PRIVATE pp_flags)
pp_add_test(test_order)

add_executable(test_order_omp test_order_omp.cpp)
target_link_libraries(test_order_omp PRIVATE pp_flags)
pp_add_test(test_order_omp)

add_executable(test_greedy test_greedy.cpp)
target_link_libraries(test_greedy PRIVATE pp_flags)
pp_add_test(test_greedy)

add_executable(test_greedy_omp test_greedy_omp.cpp)
target_link_libraries(test_greedy_omp PRIVATE pp_flags)
pp_add_test(test_greedy_omp)
# If the threads find different kept boxes, they can wait for each other forever.
set_tests_properties(test_greedy_omp PROPERTIES TIMEOUT 120)

add_executable(test_greedy_blocks test_greedy_blocks.cpp)
target_link_libraries(test_greedy_blocks PRIVATE pp_flags)
pp_add_test(test_greedy_blocks)
set_tests_properties(test_greedy_blocks PROPERTIES TIMEOUT 120) # as for test_greedy_omp

add_executable(test_greedy_matrix test_greedy_matrix.cpp)
target_link_libraries(test_greedy_matrix PRIVATE pp_flags)
pp_add_test(test_greedy_matrix)

add_executable(test_optimistic_omp test_optimistic_omp.cpp)
target_link_libraries(test_optimistic_omp PRIVATE pp_flags)
pp_add_test(test_optimistic_omp)

add_executable(test_grid_omp test_grid_omp.cpp)
target_link_libraries(test_grid_omp PRIVATE pp_flags)
pp_add_test(test_grid_omp)

add_executable(test_cells_omp test_cells_omp.cpp)
target_link_libraries(test_cells_omp PRIVATE pp_flags)
pp_add_test(test_cells_omp)
set_tests_properties(test_cells_omp PROPERTIES TIMEOUT 120) # a lock not released blocks the threads

add_executable(test_soft test_soft.cpp)
target_link_libraries(test_soft PRIVATE pp_flags)
pp_add_test(test_soft)

add_executable(test_soft_omp test_soft_omp.cpp)
target_link_libraries(test_soft_omp PRIVATE pp_flags)
pp_add_test(test_soft_omp)
set_tests_properties(test_soft_omp PROPERTIES TIMEOUT 120) # as for test_greedy_omp

add_executable(test_classes test_classes.cpp)
target_link_libraries(test_classes PRIVATE pp_flags)
pp_add_test(test_classes)

add_executable(test_classes_omp test_classes_omp.cpp)
target_link_libraries(test_classes_omp PRIVATE pp_flags)
pp_add_test(test_classes_omp)

add_executable(test_images_omp test_images_omp.cpp)
target_link_libraries(test_images_omp PRIVATE pp_flags)
pp_add_test(test_images_omp)

add_executable(test_scene test_scene.cpp)
target_link_libraries(test_scene PRIVATE pp_flags)
pp_add_test(test_scene)

add_executable(test_box_file test_box_file.cpp)
target_link_libraries(test_box_file PRIVATE pp_flags)
pp_add_test(test_box_file)

add_executable(test_metrics test_metrics.cpp)
target_link_libraries(test_metrics PRIVATE pp_flags)
pp_add_test(test_metrics)

# Positive control of a sanitizer build: the program makes one deliberate bug. A run of the
# other tests without reports means something only if this bug is reported.
if(PP_SANITIZER)
    add_executable(sanitizer_control sanitizer_control.cpp)
    target_link_libraries(sanitizer_control PRIVATE pp_flags)
    if(PP_SANITIZER STREQUAL "thread")
        set(report "ThreadSanitizer: data race")
    elseif(PP_SANITIZER STREQUAL "address")
        set(report "AddressSanitizer: heap-buffer-overflow")
    else()
        set(report "runtime error: signed integer overflow")
    endif()
    # Two tests, because ctest ignores the exit status when it looks for a message.
    pp_add_run(sanitizer_report sanitizer_control ${PP_SANITIZER})
    set_tests_properties(sanitizer_report PROPERTIES PASS_REGULAR_EXPRESSION "${report}")
    pp_add_run(sanitizer_exit_status sanitizer_control ${PP_SANITIZER})
    set_tests_properties(sanitizer_exit_status PROPERTIES WILL_FAIL TRUE)
endif()
