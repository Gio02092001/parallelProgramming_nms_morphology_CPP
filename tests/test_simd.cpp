#include <vector>

#include "check.hpp"
#include "common/simd.hpp"

// Returns the sum of the n elements of a. Without the pragma the compiler adds
// one element at a time, to keep the order of the float sums. In the vec build
// g++ still reports such a loop as vectorized, clang++ does not.
float sum_simd(const float* a, const int n) {
    float sum = 0.0f;
    PP_SIMD(reduction(+ : sum))
    for (int i = 0; i < n; i++) {
        sum += a[i];
    }
    return sum;
}

// Adds 1 to the n elements of a. Called by all the threads of a parallel region.
void increment_for_simd(int* a, const int n) {
    PP_FOR_SIMD(schedule(static, 16))
    for (int i = 0; i < n; i++) {
        a[i] += 1;
    }
}

int main() {
    const int n = 1003; // not a multiple of the vector length

    // Small integers, so the float sum is exact in any order.
    std::vector<float> values(n);
    for (int i = 0; i < n; i++) {
        values[i] = static_cast<float>(i % 10);
    }
    const float expected = 4503.0f; // 100 * 45 + (0 + 1 + 2)
    CHECK(sum_simd(values.data(), n) == expected);

    // PP_SIMD does not divide the loop: each thread computes the whole sum.
    int wrong = 0;
#pragma omp parallel default(none) shared(values, n, expected) reduction(+ : wrong) num_threads(4)
    {
        if (sum_simd(values.data(), n) != expected) wrong++;
    }
    CHECK(wrong == 0);

    // PP_FOR_SIMD divides the loop: each element is incremented exactly once.
    std::vector<int> counts(n, 0);
#pragma omp parallel default(none) shared(counts, n) num_threads(4)
    {
        increment_for_simd(counts.data(), n);
    }
    int wrong_counts = 0;
    for (int i = 0; i < n; i++) {
        if (counts[i] != 1) wrong_counts++;
    }
    CHECK(wrong_counts == 0);

    return check_status();
}
