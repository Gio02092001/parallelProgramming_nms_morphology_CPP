#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "check.hpp"
#include "common/aligned.hpp"

/// Checks an address.
/// @param p the address
/// @return true if p is at the beginning of a cache line
bool is_aligned(const void* p) {
    return reinterpret_cast<std::uintptr_t>(p) % CACHE_LINE_SIZE == 0;
}

/// Checks the start address of many vectors kept alive together, because a single one could be
/// aligned by chance.
/// @tparam T type of the elements of the vectors
template <typename T>
void check_aligned_vectors() {
    std::vector<AlignedVector<T>> vectors;
    int misaligned = 0;
    for (int n = 1; n <= 100; n++) {
        vectors.emplace_back(n);
        if (!is_aligned(vectors.back().data())) misaligned++;
    }
    CHECK(misaligned == 0);
}

/// Checks the padded values and the aligned vectors.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    // The size given by CMake is the one of the machine that runs the test. The
    // system can answer 0, which means that it does not know.
#ifdef _SC_LEVEL1_DCACHE_LINESIZE
    const long line_size = sysconf(_SC_LEVEL1_DCACHE_LINESIZE);
    CHECK(line_size <= 0 || CACHE_LINE_SIZE == static_cast<std::size_t>(line_size));
#endif

    // A padded value fills whole cache lines, also when it is larger than one.
    CHECK(sizeof(Padded<char>) == CACHE_LINE_SIZE);
    CHECK(sizeof(Padded<double>) == CACHE_LINE_SIZE);
    CHECK(sizeof(Padded<char[CACHE_LINE_SIZE + 1]>) == 2 * CACHE_LINE_SIZE);
    CHECK(alignof(Padded<char>) == CACHE_LINE_SIZE);

    // Neighbouring slots are in different cache lines.
    const std::vector<Padded<double>> slots(4);
    for (int i = 0; i < 4; i++) {
        CHECK(is_aligned(&slots[i].value));
    }

    // A padded value starts from zero, also without an initializer.
    const Padded<double> slot;
    CHECK(slot.value == 0.0);

    check_aligned_vectors<std::uint8_t>();
    check_aligned_vectors<float>();

    // The vector stays aligned and keeps its values when it grows.
    AlignedVector<float> values;
    for (int i = 0; i < 1000; i++) {
        values.push_back(static_cast<float>(i));
    }
    int wrong = 0;
    for (int i = 0; i < 1000; i++) {
        if (values[i] != static_cast<float>(i)) wrong++;
    }
    CHECK(is_aligned(values.data()));
    CHECK(wrong == 0);

    return check_status();
}
