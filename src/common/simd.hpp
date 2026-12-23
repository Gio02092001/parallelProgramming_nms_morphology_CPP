#pragma once

#ifndef PP_VECTORIZE
#error "PP_VECTORIZE is not defined: link the target to pp_flags"
#endif

/// Writes a pragma from inside a macro.
/// @param ... text of the pragma, without #pragma
#define PP_PRAGMA(...) _Pragma(#__VA_ARGS__)

/// PP_SIMD vectorizes the next loop. PP_FOR_SIMD also divides it among threads.
/// The novec build removes only the simd part: PP_FOR_SIMD still divides the loop.
/// @param ... OpenMP clauses, e.g. PP_SIMD(reduction(+ : sum)). Those of PP_FOR_SIMD must also
///        be valid for omp for
#if PP_VECTORIZE
#define PP_SIMD(...) PP_PRAGMA(omp simd __VA_ARGS__)
#define PP_FOR_SIMD(...) PP_PRAGMA(omp for simd __VA_ARGS__)
#else
#define PP_SIMD(...)
#define PP_FOR_SIMD(...) PP_PRAGMA(omp for __VA_ARGS__)
#endif
