#include <omp.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "common/omp_setup.hpp"

/// Checks that a wrong schedule is refused.
/// @param text the schedule as text
/// @return true if parse_schedule refuses it
bool is_rejected(const std::string &text) {
    try {
        parse_schedule(text);
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

/// Runs a loop with schedule(runtime) and records who executes each iteration.
/// @param n number of iterations
/// @return for each iteration, the number of the thread that executed it
std::vector<int> iteration_owners(const int n) {
    std::vector<int> owners(n);
#pragma omp parallel for default(none) shared(owners, n) schedule(runtime)
    for (int i = 0; i < n; i++) {
        owners[i] = omp_get_thread_num();
    }
    return owners;
}

/// Checks the setting and the reading of schedule and number of threads.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    // The schedule read from the runtime is the one that was set.
    const std::vector<std::string> kinds = {"static", "dynamic", "guided"};
    for (const std::string &kind: kinds) {
        set_schedule(parse_schedule(kind + ",16"));
        CHECK(get_schedule().kind == kind);
        CHECK(get_schedule().chunk == 16);
    }

    // Without a chunk, the runtime uses equal parts for static and 1 for the others.
    CHECK(parse_schedule("dynamic").chunk == 0);
    set_schedule(parse_schedule("static"));
    CHECK(get_schedule().kind == "static");
    CHECK(get_schedule().chunk == 0);
    set_schedule(parse_schedule("dynamic"));
    CHECK(get_schedule().kind == "dynamic");
    CHECK(get_schedule().chunk == 1);
    // The runtime is also asked directly: the same mistake in set_schedule and
    // get_schedule, e.g. dynamic and guided swapped, would not show above.
    omp_sched_t kind;
    int chunk;
    omp_get_schedule(&kind, &chunk);
    CHECK(kind == omp_sched_dynamic);

    // A schedule set by someone else is not reported as one of ours.
    omp_set_schedule(omp_sched_auto, 0);
    CHECK(get_schedule().kind == "other");

    // A Schedule written by hand with a wrong kind is not run as static.
    bool unknown_rejected = false;
    try {
        set_schedule({"Dynamic", 4});
    } catch (const std::invalid_argument &) {
        unknown_rejected = true;
    }
    CHECK(unknown_rejected);

    const std::vector<std::string> wrong = {"", "fast", "Static", "auto", "dynamic,", "dynamic,0",
                                            "dynamic,-4", "dynamic,4x", "dynamic, 4", "dynamic 4",
                                            "dynamic,4,4", "dynamic,9999999999"};
    for (const std::string &text: wrong) {
        CHECK(is_rejected(text));
    }

    // The returned number is counted, not the requested one: with 0 active
    // levels every parallel region has one thread.
    const int levels = omp_get_max_active_levels();
    omp_set_max_active_levels(0);
    CHECK(set_threads(4) == 1);
    omp_set_max_active_levels(levels);

    // The regions have the requested threads, also more than the processors
    // and also if the runtime was allowed to choose fewer.
    omp_set_dynamic(1);
    CHECK(set_threads(32) == 32);
    CHECK(set_threads(1) == 1);
    CHECK(set_threads(4) == 4);
    bool zero_rejected = false;
    try {
        set_threads(0);
    } catch (const std::invalid_argument &) {
        zero_rejected = true;
    }
    CHECK(zero_rejected);

    // The loops follow the schedule: with static,3 and 4 threads, iterations
    // 0-2 go to thread 0, 3-5 to thread 1 and so on, in turn.
    set_schedule(parse_schedule("static,3"));
    const std::vector<int> owners = iteration_owners(24);
    int wrong_owners = 0;
    for (int i = 0; i < 24; i++) {
        if (owners[i] != (i / 3) % 4) wrong_owners++;
    }
    CHECK(wrong_owners == 0);

    return check_status();
}
