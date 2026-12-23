# Parallel NMS and mathematical morphology with OpenMP and SIMD

Course project for Parallel Programming (University of Florence): sequential and
parallel (OpenMP + SIMD) C++ implementations of Non-Maximum Suppression and of
grayscale mathematical morphology, with a performance study.

Work in progress: this file grows with the code.

## Build

Requirements: Linux on x86-64 (tested on WSL2 Ubuntu 24.04), CMake 3.20 or newer,
clang++ with libomp (used for measurements) or g++ with libgomp.

```bash
bash scripts/build.sh clang vec      # clang++, auto-vectorization on
bash scripts/build.sh clang novec    # same code, vectorization off
bash scripts/build.sh gcc vec        # g++
```

Each call configures a Release build in `build-<compiler>-<mode>/`, builds it
and runs the tests. A sanitizer build goes to its own folder
(`build-<compiler>-<mode>-<sanitizer>/`). Extra CMake options go after the mode:

| Option | Values | Meaning |
|---|---|---|
| `PP_VECTORIZE` | `ON`, `OFF` | set by the mode: `vec` or `novec`; do not pass it |
| `PP_VEC_REPORT` | `ON`, `OFF` | print the compiler vectorization report |
| `PP_SANITIZER` | empty, `thread`, `address`, `undefined` | `thread` needs clang++ and libarcher |
| `PP_CACHE_LINE_SIZE` | empty, bytes | empty reads it from the system; pass it only if CMake cannot find it |

Example: `bash scripts/build.sh clang vec -DPP_SANITIZER=thread`.

## Checks

```bash
bash scripts/run_sanitizers.sh     # ThreadSanitizer, AddressSanitizer, UndefinedBehaviorSanitizer
bash scripts/vec_report.sh clang   # vectorized loops; fails if vec has none or novec has any
bash scripts/sysinfo.sh            # machine, caches, compilers and OpenMP runtimes
build-clang-vec/bench/clock_check  # which clock omp_get_wtime reads with this compiler
```

Each sanitizer build also runs a small program with a deliberate bug. The build
passes only if the sanitizer reports it, so a run without other reports means that
the sanitizer found nothing in the code run by the tests, not that it was off.

`run_sanitizers.sh` and `sysinfo.sh` need both clang++ and g++; ThreadSanitizer
also needs libarcher.

## Common tools

The headers of `src/common` are the tools for the measurements.

| Header | What it gives |
|---|---|
| `simd.hpp` | `PP_SIMD` and `PP_FOR_SIMD`, SIMD pragmas whose `simd` part is off in the `novec` build |
| `aligned.hpp` | vectors aligned to the cache line, padded values against false sharing |
| `timer.hpp` | wall and CPU time, warm-up runs and repetitions |
| `thread_times.hpp` | working time of each thread, for the load imbalance |
| `stats.hpp` | median with confidence interval, mean, standard deviation, min, max, CV |
| `omp_setup.hpp` | number of threads and schedule, read back from OpenMP |
| `cli.hpp` | `--name value` command line options |
| `csv.hpp` | one CSV row for each repetition |
| `build_info.hpp.in` | build and compiler names, filled in by CMake for the CSV files |

## Layout

Planned layout: a folder appears in the repository with its first file.

| Folder | Content |
|---|---|
| `src/common` | timing, statistics, CSV, options, OpenMP setup, SIMD macros, aligned memory |
| `src/nms` | Non-Maximum Suppression |
| `src/morph` | mathematical morphology |
| `tests` | tests of the common tools; correctness tests against the sequential versions |
| `bench` | benchmark programs, and the check of the OpenMP clock |
| `scripts` | build, data, experiment and plot scripts |
| `data` | generated input data; `data/raw` holds downloaded datasets and is not tracked |
| `results` | measurements (CSV) and plots |

Public datasets are not stored in the repository because of their size:
`scripts/` will hold the programs that download them.

Claude Code was used during development.
