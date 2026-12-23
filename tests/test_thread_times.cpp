#include <omp.h>

#include <chrono>
#include <thread>

#include "check.hpp"
#include "common/thread_times.hpp"
#include "common/timer.hpp"

/// Checks the times recorded for each thread.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    ThreadTimes times(4);
    CHECK(times.max() == 0.0);
    CHECK(times.mean() == 0.0);

    // Each thread adds two intervals. The totals are 2, 4, 6 and 8.
#pragma omp parallel default(none) shared(times) num_threads(4)
    {
        const double seconds = omp_get_thread_num() + 1.0;
        times.add(seconds);
        times.add(seconds);
    }
    CHECK(times.max() == 8.0);
    CHECK(times.mean() == 5.0);

    // A reset removes the times of the previous run.
    times.reset();
    CHECK(times.max() == 0.0);
    CHECK(times.mean() == 0.0);

    // Only thread 1 has work, 100 ms. With nowait the others do not count the
    // wait, so the mean is about 25 ms. With a barrier it would be 100 ms.
#pragma omp parallel default(none) shared(times) num_threads(4)
    {
        const double start = wall_time();
#pragma omp for schedule(static, 1) nowait
        for (int i = 0; i < 4; i++) {
            if (i == 1) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        times.add(wall_time() - start);
    }
    CHECK(times.max() >= 0.1);
    CHECK(times.mean() < 0.05);

    return check_status();
}
