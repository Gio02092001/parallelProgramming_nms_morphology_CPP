#include <chrono>
#include <ctime>
#include <thread>
#include <vector>

#include "check.hpp"
#include "common/timer.hpp"

/// Stops the calling thread without using the CPU.
/// @param ms how long, in milliseconds
void sleep_ms(const int ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

/// Reads a system clock without timer.hpp.
/// @param clock identifier of the clock, e.g. CLOCK_MONOTONIC
/// @return its time in seconds
double read_clock(const clockid_t clock) {
    timespec now;
    clock_gettime(clock, &now);
    return static_cast<double>(now.tv_sec) + 1e-9 * static_cast<double>(now.tv_nsec);
}

/// Checks the clocks and the number of runs of measure.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    // A sleeping thread uses wall time but almost no CPU time. This check comes
    // before any parallel region, because idle OpenMP threads can use the CPU.
    // The measured time cannot be longer than the time read around time_run.
    const double wall_before = read_clock(CLOCK_MONOTONIC);
    const RunTime sleeping = time_run([] { sleep_ms(50); });
    const double wall_around = read_clock(CLOCK_MONOTONIC) - wall_before;
    CHECK(sleeping.wall_s >= 0.05);
    CHECK(sleeping.wall_s <= wall_around);
    CHECK(sleeping.cpu_s < 0.025);

    // The first WARMUP_RUNS calls return at once. The recorded ones sleep 10,
    // 20 and 30 ms, so the times show which runs were recorded and their order.
    const int repetitions = 3;
    int calls = 0;
    const std::vector<RunTime> times = measure(repetitions, [&calls] {
        calls++;
        if (calls > WARMUP_RUNS) sleep_ms(10 * (calls - WARMUP_RUNS));
    });
    CHECK(WARMUP_RUNS == 2);
    CHECK(calls == WARMUP_RUNS + repetitions);
    CHECK(times.size() == 3);
    for (int i = 0; i < static_cast<int>(times.size()); i++) {
        CHECK(times[i].wall_s >= 0.01 * (i + 1));
    }

    // The CPU time is the sum of the threads: 4 threads that use 20 ms each
    // give at least 80 ms. The margin covers the resolution of std::clock.
    const double cpu_before = read_clock(CLOCK_PROCESS_CPUTIME_ID);
    const RunTime working = time_run([] {
#pragma omp parallel default(none) num_threads(4)
        {
            const double start = read_clock(CLOCK_THREAD_CPUTIME_ID);
            while (read_clock(CLOCK_THREAD_CPUTIME_ID) - start < 0.02) {
            }
        }
    });
    const double cpu_around = read_clock(CLOCK_PROCESS_CPUTIME_ID) - cpu_before;
    CHECK(working.cpu_s >= 0.079);
    CHECK(working.cpu_s <= cpu_around + 0.001);

    return check_status();
}
