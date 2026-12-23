#pragma once

#include <omp.h>

#include <algorithm>
#include <vector>

#include "common/aligned.hpp"

// Working time of each thread in one run, to measure the load imbalance.
// Each thread writes only its own slot, so there is no race and no false sharing.
class ThreadTimes {
  public:
    // threads is the number of threads that the parallel region really has.
    explicit ThreadTimes(const int threads) : slots(threads) {}

    // Sets all the times to zero. Called before each run, outside the region.
    void reset() {
        for (Padded<double> &slot: slots) {
            slot.value = 0.0;
        }
    }

    // Adds seconds to the time of the calling thread. The time must be taken
    // before a barrier (omp for nowait): after it, the time also includes the
    // wait for the slowest thread and all the threads look equal.
    void add(const double seconds) { slots[omp_get_thread_num()].value += seconds; }

    // Returns the time of the slowest thread. Called after the region.
    double max() const {
        double result = 0.0;
        for (const Padded<double> &slot: slots) {
            result = std::max(result, slot.value);
        }
        return result;
    }

    // Returns the mean time of the threads. Called after the region.
    double mean() const {
        double sum = 0.0;
        for (const Padded<double> &slot: slots) {
            sum += slot.value;
        }
        return sum / slots.size();
    }

  private:
    std::vector<Padded<double>> slots;
};
