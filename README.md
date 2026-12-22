# Parallel NMS and mathematical morphology with OpenMP and SIMD

Course project for Parallel Programming (University of Florence): sequential and
parallel (OpenMP + SIMD) C++ implementations of Non-Maximum Suppression and of
grayscale mathematical morphology, with a performance study.

Work in progress: this file grows with the code.

## Build

Requirements: Linux (tested on WSL2 Ubuntu 24.04), CMake 3.20 or newer,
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

Example: `bash scripts/build.sh clang vec -DPP_SANITIZER=thread`.

## Layout

Planned layout: a folder appears in the repository with its first file.

| Folder | Content |
|---|---|
| `src/common` | timing, statistics, CSV output, OpenMP setup, aligned memory |
| `src/nms` | Non-Maximum Suppression |
| `src/morph` | mathematical morphology |
| `tests` | correctness tests against the sequential versions |
| `bench` | benchmark programs |
| `scripts` | build, data, experiment and plot scripts |
| `data` | generated input data; `data/raw` holds downloaded datasets and is not tracked |
| `results` | measurements (CSV) and plots |

Public datasets are not stored in the repository because of their size:
`scripts/` will hold the programs that download them.

Claude Code was used during development.
