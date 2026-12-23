#pragma once

#include <cstddef>
#include <new>
#include <vector>

// Size in bytes of a cache line, the block of memory that cores exchange.
// Only x86-64 is supported: on other machines it must be measured first.
#ifdef __x86_64__
inline constexpr std::size_t CACHE_LINE_SIZE = 64;
#else
#error "CACHE_LINE_SIZE is not known for this machine"
#endif

// Holds one value alone in its cache lines. An array with one Padded element
// per thread has no false sharing.
template <typename T>
struct alignas(CACHE_LINE_SIZE) Padded {
    T value{};
};

// Allocates memory that starts at the beginning of a cache line. It has only
// the members that std::vector requires.
template <typename T>
struct AlignedAllocator {
    using value_type = T;

    AlignedAllocator() = default;

    // Converts from the allocator of another type, as the standard requires.
    template <typename U>
    AlignedAllocator(const AlignedAllocator<U> &) {}

    // Returns memory for n elements, or throws std::bad_alloc.
    T* allocate(const std::size_t n) {
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(CACHE_LINE_SIZE)));
    }

    // Frees memory returned by allocate.
    void deallocate(T* p, std::size_t) {
        ::operator delete(p, std::align_val_t(CACHE_LINE_SIZE));
    }
};

// Any AlignedAllocator can free the memory allocated by another one.
template <typename T, typename U>
bool operator==(const AlignedAllocator<T> &, const AlignedAllocator<U> &) { return true; }

template <typename T, typename U>
bool operator!=(const AlignedAllocator<T> &, const AlignedAllocator<U> &) { return false; }

// A std::vector whose first element is at the beginning of a cache line.
template <typename T>
using AlignedVector = std::vector<T, AlignedAllocator<T>>;
