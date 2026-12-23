#pragma once

// The four kernels of the STREAM benchmark, written for this project. Each one
// reads a (and b) and writes c. The inputs are never written, so a kernel gives
// the same c at every run.

// Factor of scale and triad.
inline constexpr double STREAM_SCALAR = 3.0;

// Computes c = a. The unnamed parameter keeps one signature for all kernels.
inline void stream_copy_omp(double* __restrict__ c, const double* __restrict__ a, const double*,
                            const int n) {
#pragma omp parallel for default(none) shared(c, a, n) schedule(static)
    for (int i = 0; i < n; i++) {
        c[i] = a[i];
    }
}

// Computes c = STREAM_SCALAR * a.
inline void stream_scale_omp(double* __restrict__ c, const double* __restrict__ a, const double*,
                             const int n) {
#pragma omp parallel for default(none) shared(c, a, n) schedule(static)
    for (int i = 0; i < n; i++) {
        c[i] = STREAM_SCALAR * a[i];
    }
}

// Computes c = a + b.
inline void stream_add_omp(double* __restrict__ c, const double* __restrict__ a,
                           const double* __restrict__ b, const int n) {
#pragma omp parallel for default(none) shared(c, a, b, n) schedule(static)
    for (int i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

// Computes c = a + STREAM_SCALAR * b.
inline void stream_triad_omp(double* __restrict__ c, const double* __restrict__ a,
                             const double* __restrict__ b, const int n) {
#pragma omp parallel for default(none) shared(c, a, b, n) schedule(static)
    for (int i = 0; i < n; i++) {
        c[i] = a[i] + STREAM_SCALAR * b[i];
    }
}

// One kernel, with what is needed to measure it and to check it.
struct StreamKernel {
    const char* name;
    // Bytes read and written for each element of c, counted as STREAM does: the
    // read of c that the cache makes before writing it is not counted.
    int bytes_per_element;
    void (*run)(double* c, const double* a, const double* b, int n);
    // Returns the value that c[i] must have after run, from a[i] and b[i].
    double (*expected)(double a, double b);
};

// The kernels, in the order of STREAM.
inline const StreamKernel STREAM_KERNELS[] = {
    {"copy", 16, stream_copy_omp, [](const double a, const double) { return a; }},
    {"scale", 16, stream_scale_omp, [](const double a, const double) { return STREAM_SCALAR * a; }},
    {"add", 24, stream_add_omp, [](const double a, const double b) { return a + b; }},
    {"triad", 24, stream_triad_omp,
     [](const double a, const double b) { return a + STREAM_SCALAR * b; }},
};

// Returns how many elements of c differ from the expected value. The data of the
// benchmark and of the test are small integers, which double holds exactly, so
// the comparison with != is right.
inline int count_wrong(const StreamKernel &kernel, const double* c, const double* a,
                       const double* b, const int n) {
    int wrong = 0;
    for (int i = 0; i < n; i++) {
        if (c[i] != kernel.expected(a[i], b[i])) wrong++;
    }
    return wrong;
}
