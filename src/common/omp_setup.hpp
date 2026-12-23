#pragma once

#include <omp.h>

#include <stdexcept>
#include <string>

// How the iterations of an omp for are divided among the threads.
struct Schedule {
    std::string kind; // static, dynamic or guided
    int chunk;        // 0 leaves the choice to the OpenMP runtime
};

// Converts text such as "dynamic" or "dynamic,16" to a Schedule. Throws
// std::invalid_argument if the kind is unknown or the chunk is not a positive
// number of at most 9 digits.
inline Schedule parse_schedule(const std::string &text) {
    const std::size_t comma = text.find(',');
    const std::string kind = text.substr(0, comma);
    if (kind != "static" && kind != "dynamic" && kind != "guided") {
        throw std::invalid_argument("unknown schedule '" + text + "'");
    }
    if (comma == std::string::npos) return {kind, 0};

    const std::string digits = text.substr(comma + 1);
    const bool is_number = !digits.empty() && digits.size() <= 9 &&
                           digits.find_first_not_of("0123456789") == std::string::npos;
    if (!is_number || std::stoi(digits) == 0) {
        throw std::invalid_argument("wrong chunk in schedule '" + text + "'");
    }
    return {kind, std::stoi(digits)};
}

// Sets the schedule of the next loops. Only the loops with schedule(runtime)
// follow it. It must always be called before a measurement, because the default
// is static with libomp and dynamic with libgomp.
inline void set_schedule(const Schedule &schedule) {
    omp_sched_t kind = omp_sched_static;
    if (schedule.kind == "dynamic") kind = omp_sched_dynamic;
    if (schedule.kind == "guided") kind = omp_sched_guided;
    omp_set_schedule(kind, schedule.chunk);
}

// Returns the schedule that the runtime uses for schedule(runtime) loops. With
// dynamic and guided the chunk is 1 if it was left to the runtime. The kind is
// "other" if it is not one of those that set_schedule can set.
inline Schedule get_schedule() {
    omp_sched_t kind;
    int chunk;
    omp_get_schedule(&kind, &chunk);
    if (kind == omp_sched_static) return {"static", chunk};
    if (kind == omp_sched_dynamic) return {"dynamic", chunk};
    if (kind == omp_sched_guided) return {"guided", chunk};
    return {"other", chunk};
}

// Sets the number of threads of the next parallel regions and returns how many
// they really have, which is less if the system limits them. Throws
// std::invalid_argument if threads is not positive.
inline int set_threads(const int threads) {
    if (threads < 1) throw std::invalid_argument("the number of threads must be positive");
    // Without this call the runtime can choose fewer threads for each region.
    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    int actual = 0;
#pragma omp parallel default(none) shared(actual)
    {
#pragma omp single
        actual = omp_get_num_threads();
    }
    return actual;
}
