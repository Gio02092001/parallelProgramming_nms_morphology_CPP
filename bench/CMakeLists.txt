add_executable(stream stream.cpp)
target_link_libraries(stream PRIVATE pp_flags)
# A short run with small arrays: the program fails if a kernel gives a wrong value.
pp_add_run(stream_smoke stream --n 1000 --max-threads 2 --reps 1)

add_executable(barrier barrier.cpp)
target_link_libraries(barrier PRIVATE pp_flags)
# A short run: the program fails if a loop does not execute all its iterations.
pp_add_run(barrier_smoke barrier --loops 100 --max-threads 4 --reps 1)

add_executable(false_sharing false_sharing.cpp)
target_link_libraries(false_sharing PRIVATE pp_flags)
# A short run: the program fails if the counters are not in the expected cache lines or if a
# thread misses an increment. 16 counters of 4 bytes fill a line of 64 bytes, so they are in two
# lines if the array does not start at the beginning of a line.
pp_add_run(false_sharing_smoke false_sharing --increments 1000 --max-threads 16 --reps 1)

add_executable(make_scenes make_scenes.cpp)
target_link_libraries(make_scenes PRIVATE pp_flags)
# A small run: the program fails if it cannot write the files.
pp_add_run(make_scenes_smoke make_scenes --boxes 100 --images 2 --out smoke_scene)
# ctest runs it before the tests that read its files, also when only one of them is chosen.
set_tests_properties(make_scenes_smoke PROPERTIES FIXTURES_SETUP smoke_scene)

add_executable(nms_bench nms_bench.cpp)
target_link_libraries(nms_bench PRIVATE pp_flags)
# A short run: the program fails if two versions keep different boxes. There are 1000 different
# scenes of 100 boxes, so this batch also repeats some of them.
pp_add_run(nms_bench_smoke nms_bench --boxes 100 --batch 1002 --reps 1)

add_executable(nms_blocks nms_blocks.cpp)
target_link_libraries(nms_blocks PRIVATE pp_flags)
# A short run: the program fails if a version keeps different boxes. The largest blocks have
# more boxes than the scene.
pp_add_run(nms_blocks_smoke nms_blocks --boxes 1000 --batch 2 --max-threads 2 --reps 1)

add_executable(sync_cost sync_cost.cpp)
target_link_libraries(sync_cost PRIVATE pp_flags)
# A short run: the program fails if a variant gives a wrong result.
pp_add_run(sync_cost_smoke sync_cost --boxes 1000 --batch 2 --max-threads 4 --reps 1)

add_executable(nms_matrix nms_matrix.cpp)
target_link_libraries(nms_matrix PRIVATE pp_flags)
# A short run: the program fails if one of the two orders keeps different boxes.
pp_add_run(nms_matrix_smoke nms_matrix --boxes 1000 --batch 2 --reps 1)

add_executable(nms_speedup nms_speedup.cpp)
target_link_libraries(nms_speedup PRIVATE pp_flags)
# A short run of each group: the program fails if a version keeps different boxes.
foreach(group inner blocks matrix soft)
    pp_add_run(nms_speedup_${group}_smoke nms_speedup
        --group ${group} --boxes 1000 --batch 2 --max-threads 2 --reps 1)
endforeach()

add_executable(nms_weak nms_weak.cpp)
target_link_libraries(nms_weak PRIVATE pp_flags)
# A short run of each group: the program fails if a version keeps different boxes.
foreach(group images scene)
    pp_add_run(nms_weak_${group}_smoke nms_weak
        --group ${group} --boxes 1000 --batch 2 --max-threads 2 --reps 1)
endforeach()

add_executable(nms_strategies nms_strategies.cpp)
target_link_libraries(nms_strategies PRIVATE pp_flags)
# A short run of each experiment: the program fails if a version keeps different boxes.
pp_add_run(nms_strategies_x7_smoke nms_strategies
    --exp X7 --boxes 1000 --images 4 --max-threads 2 --reps 1)
pp_add_run(nms_strategies_x8_smoke nms_strategies
    --exp X8 --boxes 1000 --images 2 --reps 1)
# The same with images read from a file: those that make_scenes_smoke writes.
foreach(exp X27 X28)
    string(TOLOWER ${exp} name)
    pp_add_run(nms_strategies_${name}_smoke nms_strategies
        --exp ${exp} --data smoke_scene --passes 2 --reps 1)
    set_tests_properties(nms_strategies_${name}_smoke PROPERTIES FIXTURES_REQUIRED smoke_scene)
endforeach()

add_executable(nms_locks nms_locks.cpp)
target_link_libraries(nms_locks PRIVATE pp_flags)
# A short run: the program fails if a version puts a box in a wrong cell.
pp_add_run(nms_locks_smoke nms_locks --boxes 1000 --batch 20 --max-threads 4 --reps 1)

add_executable(nms_quality nms_quality.cpp)
target_link_libraries(nms_quality PRIVATE pp_flags)
# A short run of all the versions. It only shows that the program works: the versions and the
# metrics have their own tests.
pp_add_run(nms_quality_smoke nms_quality --boxes 1000 --images 2 --reps 2)
# The same with images read from a file: those that make_scenes_smoke writes.
pp_add_run(nms_quality_data_smoke nms_quality --data smoke_scene --reps 2)
set_tests_properties(nms_quality_data_smoke PROPERTIES FIXTURES_REQUIRED smoke_scene)

add_executable(nms_relaxed nms_relaxed.cpp)
target_link_libraries(nms_relaxed PRIVATE pp_flags)
# A short run of each group: the program fails if a version gives a wrong result.
foreach(group optimistic grid matrix_nms)
    pp_add_run(nms_relaxed_${group}_smoke nms_relaxed
        --group ${group} --boxes 1000 --batch 2 --threads 2 --reps 1)
endforeach()

# Not a test: it prints which clock omp_get_wtime reads with this compiler.
add_executable(clock_check clock_check.cpp)
target_link_libraries(clock_check PRIVATE pp_flags)

# Not a test: with libomp 18 the nowait mode crashes in some of the runs.
add_executable(task_nowait task_nowait.cpp)
target_link_libraries(task_nowait PRIVATE pp_flags)
