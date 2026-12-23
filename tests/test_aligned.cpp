#include <cstddef>
#include <cstdint>
#include <vector>

#include "check.hpp"
#include "common/aligned.hpp"

// Returns true if p is at the beginning of a cache line.
bool is_aligned(const void* p) {
    return reinterpret_cast<std::uintptr_t>(p) % CACHE_LINE_SIZE == 0;
}

// Checks the start address of many vectors kept alive together, because a
// single one could be aligned by chance.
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

int main() {
    // A padded value fills whole cache lines, also when it is larger than one.
    CHECK(sizeof(Padded<char>) == 64);
    CHECK(sizeof(Padded<double>) == 64);
    CHECK(sizeof(Padded<char[65]>) == 128);
    CHECK(alignof(Padded<char>) == 64);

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
