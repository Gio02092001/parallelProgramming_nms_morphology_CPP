add_executable(stream stream.cpp)
target_link_libraries(stream PRIVATE pp_flags)
# A short run with small arrays: the program fails if a kernel gives a wrong value.
pp_add_run(stream_smoke stream --n 1000 --max-threads 2 --reps 1)
