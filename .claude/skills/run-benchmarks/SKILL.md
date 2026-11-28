---
name: run-benchmarks
description: Run bench_curve_point and bench_precompute on an NVIDIA box, compare an old and a new build, and record results in docs/benchmarks.md. Use when asked to benchmark, measure, refresh benchmark results, or check that a change did not alter what or how fast the benchmarks measure.
---

# Running the benchmarks

## 1. Build

- A Release build with GCC 14 (the CMake default here is Release). Check the cached compiler with
  `grep CMAKE_CXX_COMPILER: build/CMakeCache.txt`; if it is not `g++-14`, configure a fresh build
  directory: `cmake -S . -B build -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_BUILD_TYPE=Release`
  (on the B300 box also `-DCMAKE_CUDA_ARCHITECTURES=100`). If `g++-14` is missing, install it.
- The output must not start with "WARNING: Debug build".
- Note the machine for the results heading: `nvidia-smi -L` and `grep -m1 "model name" /proc/cpuinfo`.
  `bench_precompute` prints the usable threads (a container's CPU quota, not `hardware_concurrency`).
- Nothing else heavy should run on the box at the same time.

## 2. Run

```
./build/bench_curve_point [--points N] [--degree P] [--knots K]
./build/bench_precompute [--degree P] [--knots K]
```

- The sizes in `docs/benchmarks.md` are 97, 9,997, 99,997 and 999,997 spans: K = spans + 2p + 1, so
  for p = 3 `--knots 104`, `10004`, `100004`, `1000004`.
- Run each program three times and report the median of the three for each value.
- Save the raw output outside the repo (the session's scratchpad), and run long ones in the background.

## 3. Compare an old and a new build

Use this to check that a change did not change the results.

- Copy the old binaries before rebuilding: `cp build/bench_* <scratchpad>/before/`.
- Run both with the same arguments, then check:
  - the same rows and text: diff the two outputs with the numbers masked,
    `diff <(sed 's/[0-9][0-9.,e+-]*/#/g' old.txt) <(sed 's/[0-9][0-9.,e+-]*/#/g' new.txt)`
    ("faster"/"slower" may flip where a ratio is close to 1.0);
  - the same agreement values: largest differences, "differ" counts of 0, checksums;
  - timings within noise. First-build rows are single runs and vary a lot.
- CPU timings of small, branchy loops shift 10-20% with code placement alone (see CLAUDE.md). Before
  crediting or blaming a change for a CPU difference: rerun both binaries at least three times; if it
  stays, time the old and new code in one program, and also two identical copies of the old code. If the
  identical copies differ as much, the change is not the cause.

## 4. Record in `docs/benchmarks.md`

- Each section says what one measurement measures and since when: `## <what> (`<program>`, since <date>)`.
  Add a run under the section it belongs to; a new kind of measurement gets a new section that explains
  its rows first.
- Run heading, as the existing ones:
  `### <YYYY-MM-DD>, <GPU> (sm_XX) and <CPU> (<threads>), g++-14 -O3, nvcc 12.8, p = <p>, <unit>`,
  then "Each value is the median of three program runs."
- Tables: one row per size; ratios as "Nx faster" / "Nx slower" against a named reference row.
- Observations: what the numbers show, with numbers, and what follows from them (what to try next).
- Refer to code by commit name, not by hash.
- Never change an earlier run's numbers. If the rows changed meaning, say above the old run that it was
  measured with earlier code, and add the new run.
- Findings that belong to a plan step go into that step's Findings in `docs/gpu-plan.md` too.
