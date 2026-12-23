#include <string>
#include <vector>

#include "check.hpp"
#include "common/omp_setup.hpp"
#include "stream_kernels.hpp"

/// Checks the kernels: names, bytes per element and results.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    // Names and bytes per element as in the STREAM reference page.
    const std::vector<std::string> names = {"copy", "scale", "add", "triad"};
    const std::vector<int> bytes = {16, 16, 24, 24};
    for (int k = 0; k < 4; k++) {
        CHECK(STREAM_KERNELS[k].name == names[k]);
        CHECK(STREAM_KERNELS[k].bytes_per_element == bytes[k]);
    }

    // Values computed by hand. 8 threads are more than the elements.
    const std::vector<double> a = {1.0, 2.0, 3.0, 4.0, 5.0};
    const std::vector<double> b = {10.0, 20.0, 30.0, 40.0, 50.0};
    const std::vector<std::vector<double>> expected = {
        {1.0, 2.0, 3.0, 4.0, 5.0},       // copy
        {3.0, 6.0, 9.0, 12.0, 15.0},     // scale
        {11.0, 22.0, 33.0, 44.0, 55.0},  // add
        {31.0, 62.0, 93.0, 124.0, 155.0} // triad
    };
    for (const int threads: {1, 2, 8}) {
        set_threads(threads);
        for (int k = 0; k < 4; k++) {
            std::vector<double> c(5, -1.0);
            STREAM_KERNELS[k].run(c.data(), a.data(), b.data(), 5);
            CHECK(c == expected[k]);
        }
    }

    // 1003 elements are not a multiple of the vector width or of the threads, so
    // the last parts are shorter. With x[i] = i and y[i] = 10 i, each kernel
    // gives a multiple of i.
    const int n = 1003;
    std::vector<double> x(n);
    std::vector<double> y(n);
    for (int i = 0; i < n; i++) {
        x[i] = i;
        y[i] = 10.0 * i;
    }
    const std::vector<double> factors = {1.0, 3.0, 11.0, 31.0};
    for (const int threads: {1, 3, 8}) {
        set_threads(threads);
        for (int k = 0; k < 4; k++) {
            std::vector<double> z(n, -1.0);
            STREAM_KERNELS[k].run(z.data(), x.data(), y.data(), n);
            int errors = 0;
            for (int i = 0; i < n; i++) {
                if (z[i] != factors[k] * i) errors++;
            }
            CHECK(errors == 0);
            // The check used by the benchmark agrees.
            CHECK(count_wrong(STREAM_KERNELS[k], z.data(), x.data(), y.data(), n) == 0);
        }
    }

    // The check used by the benchmark finds a changed element.
    std::vector<double> z(n, -1.0);
    const StreamKernel &triad = STREAM_KERNELS[3];
    triad.run(z.data(), x.data(), y.data(), n);
    z[n - 1] += 1.0;
    CHECK(count_wrong(triad, z.data(), x.data(), y.data(), n) == 1);

    return check_status();
}
