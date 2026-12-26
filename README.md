# Parallel NMS and mathematical morphology with OpenMP and SIMD

Course project for Parallel Programming (University of Florence): sequential and
parallel (OpenMP + SIMD) C++ implementations of Non-Maximum Suppression and of
grayscale mathematical morphology, with a performance study.

Work in progress: this file grows with the code.

## Build

Requirements: Linux on x86-64 (tested on WSL2 Ubuntu 24.04), CMake 3.20 or newer,
clang++ with libomp (used for measurements) or g++ with libgomp.
The plots need Python 3 with `matplotlib` and `pandas`.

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
build-clang-vec/bench/task_nowait nowait 4 8  # crashes in some of the runs with libomp 18
```

Each sanitizer build also runs a small program with a deliberate bug. The build
passes only if the sanitizer reports it, so a run without other reports means that
the sanitizer found nothing in the code run by the tests, not that it was off.

`run_sanitizers.sh` and `sysinfo.sh` need both clang++ and g++; ThreadSanitizer
also needs libarcher.

## Machine measurements

Three programs measure costs and limits of the machine that can hold back a parallel loop.

| Program | What it measures | Plot script | Official data |
|---|---|---|---|
| `stream` | memory bandwidth, with the kernels copy, scale, add and triad | `plot_stream.py` | `results/X1.csv` |
| `barrier` | time to start the threads and to synchronize them after a loop | `plot_barrier.py` | `results/X2.csv` |
| `false_sharing` | time of an increment when the counters of the threads share a cache line, and when they do not | `plot_false_sharing.py` | `results/X25.csv` |

```bash
build-clang-vec/bench/false_sharing                                  # only prints the times
build-clang-vec/bench/false_sharing --reps 30 --csv /tmp/fs.csv      # also writes one row per run
python3 scripts/plot_false_sharing.py /tmp/fs.csv /tmp/plots         # table and PDF plot
```

The other two work in the same way. `--csv` adds rows to an existing file, so use a
new file for a new series; the plots need at least 6 repetitions. Only the `vec` and
`novec` Release builds can write a CSV file.

Use an idle machine that is connected to mains power.

`--reps` and `--max-threads` are common to the three programs. The work of a run is
`--n` (elements of an array) for `stream`, `--loops` for `barrier` and `--increments`
for `false_sharing`.

## NMS programs

The input of the NMS programs is synthetic: scenes of boxes with known objects. The same
options and seed always give the same boxes, so the scenes are not stored in the repository.
`nms_quality` and `nms_strategies` can also read real boxes with `--data` (see "Real boxes").

| Program | What it does | Official data |
|---|---|---|
| `bench/make_scenes` | writes the boxes and the real objects of the scenes to CSV files | |
| `bench/nms_bench` | time of sequential greedy NMS, with the boxes as AoS and as SoA | `results/X4.csv`, `results/X12.csv` (`novec` build) |
| `bench/nms_blocks` | time of parallel greedy NMS on blocks of the sorted list, for each block size and number of threads | `results/X9.csv` |
| `scripts/run_nms_seq.sh` | runs `nms_bench` with 100, 1000, 10 000 and 100 000 boxes | `results/X4.csv` |
| `scripts/profile_nms.py` | share of time and instructions of each phase of sequential NMS | `results/X3.csv` |
| `scripts/cache_nms.sh` | cache misses simulated by callgrind, with the boxes as AoS and as SoA and with the suppression matrix read by rows and by columns | `results/X26.csv` |
| `bench/nms_locks` | time to put the boxes in the cells of a grid with one lock, with one lock for each cell and without locks, and wait of the threads | `results/X11.csv` |
| `bench/nms_matrix` | time of parallel greedy NMS with a suppression matrix, read by rows and by columns | `results/X13.csv` |
| `bench/nms_quality` | how much the result of the relaxed versions differs from the sequential one, and their precision, recall and AP | `results/X14.csv` |
| `bench/nms_relaxed` | time of the versions measured by `nms_quality`, with 1 and 4 threads | `results/X5.csv` |
| `bench/nms_speedup` | speedup of the exact parallel versions over the sequential one, for each number of threads and with other IoU thresholds (`--threshold`) | `results/X5.csv`, `results/X6.csv`, `results/X12.csv` (`novec` build) |
| `scripts/run_nms_grid.sh` | runs the long measurements one after the other, which takes a whole night; after an interruption the same command continues. The real boxes must be in `data/raw` | `results/X5.csv` to `X8.csv`, `X10.csv` to `X15.csv`, `X27.csv`, `X28.csv` |
| `bench/nms_weak` | weak scaling: time and scaled speedup when the work grows with the threads, with more images or with a larger scene | `results/X15.csv` |
| `bench/nms_strategies` | speedup and load imbalance when the threads share the inner loop, the classes or the images (`--exp X7`), and with each schedule (`--exp X8`); classes and images on real boxes (`--exp X27`), and time to prepare these boxes (`--exp X28`) | `results/X7.csv`, `results/X8.csv`, `results/X27.csv`, `results/X28.csv` |
| `bench/sync_cost` | time of one shared update with `reduction`, `atomic` and `critical` | `results/X10.csv` |
| `scripts/plot_nms_blocks.py` | table and plot of the times of `nms_blocks` | `results/plots/nms_blocks.pdf` |

```bash
build-clang-vec/bench/make_scenes --boxes 1000 --out /tmp/scene      # /tmp/scene_boxes.csv, /tmp/scene_objects.csv
build-clang-vec/bench/nms_bench --boxes 1000 --batch 1000 --reps 6   # only prints the times
bash scripts/run_nms_seq.sh /tmp/x4.csv 100                          # short trial; without 100 about half an hour
python3 scripts/profile_nms.py /tmp/x3.csv --boxes 1000 --reps 1     # needs gperftools and valgrind
bash scripts/run_nms_grid.sh 1000                                    # trial of the long measurements, not in results
```

`--batch` is the number of scenes in a measured run: small scenes need many of them to last
long enough. `nms_strategies` has `--images` and `--passes` instead: it elaborates the same images
many times. In `nms_weak --group images` `--batch` is the number of images for each thread.
In `sync_cost` `--batch` is the number of times that the loop is repeated, 100 times more with
`reduction`. Every benchmark that measures times checks its results and stops if one is wrong.

### Real boxes

Two scripts prepare real inputs: boxes of object detectors, saved before their final NMS, and the
real objects of the images. Nothing they write is in the repository.

```bash
python3 scripts/get_real_data.py               # downloads about 370 MB to data/raw
python scripts/make_real_boxes.py              # needs torch and torchvision; downloads 168 MB more
build-clang-vec/bench/nms_quality --data data/raw/coco_frcnn
build-clang-vec/bench/nms_strategies --exp X27 --data data/raw/coco_frcnn
```

`--data` is the beginning of the names of two files, which end with `_boxes.csv` and
`_objects.csv`. `bench/make_scenes` writes synthetic scenes in the same format.

| Name | Images | Boxes |
|---|---|---|
| `coco_frcnn` | COCO val2017 | Faster R-CNN, computed and published by Hosang et al. (CVPR 2017) |
| `voc_frcnn` | Pascal VOC 2007 test | Faster R-CNN of torchvision, trained on COCO |
| `voc_yolo` | Pascal VOC 2007 test | YOLOv3-tiny, trained on COCO |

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
| `bench` | benchmark programs, scene generator, checks of the OpenMP clock and tasks |
| `scripts` | build, data, experiment and plot scripts |
| `data` | generated input data; `data/raw` holds downloaded datasets and is not tracked |
| `results` | measurements (CSV) and plots |

Public datasets are not stored in the repository because of their size:
the programs in `scripts/` download them.

Claude Code was used during development.
