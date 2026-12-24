#pragma once

#include <cstddef>
#include <new>
#include <vector>

#ifndef PP_CACHE_LINE_SIZE
#error "PP_CACHE_LINE_SIZE is not defined: link the target to pp_flags"
#endif

// Size in bytes of a cache line, the block of memory that cores exchange. CMake
// reads it from the system, so the program must run where it was built.
inline constexpr std::size_t CACHE_LINE_SIZE = PP_CACHE_LINE_SIZE;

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

    /// Converts from the allocator of another type, as the standard requires.
    /// @tparam U type of the elements of the other allocator
    template <typename U>
    AlignedAllocator(const AlignedAllocator<U> &) {}

    /// Allocates memory that starts at the beginning of a cache line.
    /// @param n number of elements
    /// @return pointer to the first element, not initialized
    /// @throws std::bad_alloc if there is not enough memory
    T* allocate(const std::size_t n) {
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(CACHE_LINE_SIZE)));
    }

    /// Frees memory returned by allocate.
    /// The second parameter, required by the standard, is the number of elements and is not used.
    /// @param p pointer returned by allocate
    void deallocate(T* p, std::size_t) {
        ::operator delete(p, std::align_val_t(CACHE_LINE_SIZE));
    }
};

/// Compares two allocators.
/// @tparam T type of the elements of the first allocator
/// @tparam U type of the elements of the second allocator
/// @return always true: each one can free the memory allocated by the other
template <typename T, typename U>
bool operator==(const AlignedAllocator<T> &, const AlignedAllocator<U> &) { return true; }

/// Compares two allocators.
/// @tparam T type of the elements of the first allocator
/// @tparam U type of the elements of the second allocator
/// @return always false, the opposite of ==
template <typename T, typename U>
bool operator!=(const AlignedAllocator<T> &, const AlignedAllocator<U> &) { return false; }

// A std::vector whose first element is at the beginning of a cache line.
template <typename T>
using AlignedVector = std::vector<T, AlignedAllocator<T>>;
