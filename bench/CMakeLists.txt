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

add_executable(nms_bench nms_bench.cpp)
target_link_libraries(nms_bench PRIVATE pp_flags)
# A short run: the program fails if two versions keep different boxes. There are 1000 different
# scenes of 100 boxes, so this batch also repeats some of them.
pp_add_run(nms_bench_smoke nms_bench --boxes 100 --batch 1003 --reps 1)

# Not a test: it prints which clock omp_get_wtime reads with this compiler.
add_executable(clock_check clock_check.cpp)
target_link_libraries(clock_check PRIVATE pp_flags)
