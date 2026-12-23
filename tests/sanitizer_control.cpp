// Positive control of the sanitizer builds: each mode makes one deliberate bug, which the
// sanitizer of the build must report.
// Usage: sanitizer_control thread|address|undefined

#include <climits>
#include <cstdio>
#include <string>
#include <vector>

namespace {

// Returns a counter that four threads increment without synchronization: a data race.
int racy_count() {
    int count = 0;
#pragma omp parallel for default(none) shared(count) num_threads(4)
    for (int i = 0; i < 1000; ++i) {
        ++count;
    }
    return count;
}

// Returns the element after the last one of a heap array: an out-of-bounds read.
int read_past_end(const int size) {
    const std::vector<int> values(size, 1);
    return values[size];
}

// Returns the largest int plus a positive number: a signed overflow.
int overflow(const int positive) {
    return INT_MAX + positive;
}

}  // namespace

int main(int argc, char* argv[]) {
    const std::string bug = argc > 1 ? argv[1] : "";
    // The read and the overflow depend on argc, so the compiler cannot remove them.
    int result = 0;
    if (bug == "thread") {
        result = racy_count();
    } else if (bug == "address") {
        result = read_past_end(argc);
    } else if (bug == "undefined") {
        result = overflow(argc);
    } else {
        std::fprintf(stderr, "usage: %s thread|address|undefined\n", argv[0]);
        return 2;
    }
    std::printf("%d\n", result);
    return 0;
}
