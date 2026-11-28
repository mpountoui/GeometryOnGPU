---
name: gpu-step
description: Checklist for a step of docs/gpu-plan.md, or for any new or changed CUDA kernel in src/gpu/ (step 5, step 6, batched GPU queries, a new table on the GPU). Use when proposing, implementing, testing or finishing such a step.
---

# A GPU step

What lives where:

- `docs/gpu-plan.md` is the record: the agreed way of working, the status of each step, and each step's
  decisions and findings with their reasons and numbers. Read it first: the way of working, the status
  table, and the last step's decisions and findings.
- CLAUDE.md has the rules that always hold (the `src/gpu/` pattern, conventions, gotchas). They are
  not explained again here, only checked.
- This skill is the procedure: what to do, in what order. The step in parentheses, e.g. "(step 2)",
  names the step in `gpu-plan.md` whose decisions or findings explain why the rule exists.

## 1. Propose, then write in small parts

- Follow the way of working in `gpu-plan.md`: nothing is applied before the user agrees.
- A proposal contains: what the step builds, the CUDA idea it teaches, what one thread and one block do,
  the block size, which memory is read and written in what pattern, a code sketch, the open decisions,
  and how it will be tested and measured.
- Record the agreement in `gpu-plan.md` as `## Step N: agreed decisions`, and later changes as
  "Changed while implementing: ...".

## 2. Code

The `src/gpu/` pattern in CLAUDE.md (Architecture), checked item by item:

- [ ] The work of one item is a `GEOM_HD` function in `src/geom/`, called by the CPU loop and the kernel.
- [ ] `<name>_gpu.hpp` without CUDA syntax; a `Device<Name>` struct of `DeviceBuffer`s; the comments
      say which calls only launch.
- [ ] `<name>_gpu.cu`: `allocate` + `fill` (launch only, no allocation) = `build` (step 1b); explicit
      `float` and `double` instantiations; the file added to `add_library(gpu ...)`.
- [ ] `fill` checks the sizes and throws `std::invalid_argument`.
- [ ] Inputs arrive as `DeviceBuffer`s; results stay on the device (step 1).
- [ ] Index `blockIdx.x * blockDim.x + threadIdx.x` in `std::size_t`, spare threads return; the grid
      along x, since `gridDim.y` is capped at 65,535 (step 2).
- [ ] Neighbouring threads touch neighbouring addresses (coalescing; step 2, and step 1's kernel that
      did not).
- [ ] Every output value is written, also the zeros (CLAUDE.md, Gotchas; step 1).
- [ ] Every launch and CUDA call is checked; C++20 only in `.cu` files; no `viz` headers there.
- [ ] The code style rules of CLAUDE.md.

## 3. Test `tests/test_<name>_gpu.cpp`

- [ ] Registered with `geom_add_test(<name>_gpu gpu)` in the CUDA block of `CMakeLists.txt`.
- [ ] Against the CPU result: degrees 1, 2, 3, 5, 9; uniform and repeated knots (empty spans); a size
      that leaves the last block partly used (e.g. 100,000 spans); `float` and `double`.
- [ ] `test::dirtyDeviceMemory` before each GPU build (`tests/gpu_test_helpers.hpp`).
- [ ] Floating point: measure the largest difference first, then an ulp tolerance a few times above it
      with `test::checkWithin`, the measured value in a comment. If it is larger than expected, check
      with `--fmad=false` (CLAUDE.md, Gotchas). Integers and copies: exact.
- [ ] A refill test (allocate once, fill twice from different inputs) and a size mismatch that throws.
- [ ] Break the kernel on purpose (skip one value), see the test fail, revert.

## 4. Measure

- [ ] Follow the `run-benchmarks` skill.
- [ ] Each row uses the clock that matches what it claims (`benchmarks/bench_gpu.hpp` and
      `bench_common.hpp` say what each one includes; step 1b).
- [ ] Each GPU row is compared with the same kind of CPU work: rebuild with rebuild, build once with
      build once (step 2b).
- [ ] A warm-up before timing, and everything measured before anything is printed (the device query is
      a CUDA call too).

## 5. Finish

- [ ] `cmake --build build && ctest --test-dir build --output-on-failure`: everything passes.
- [ ] `python3 tools/check_style.py` reports nothing; the `cuda-reviewer` and `style-reviewer` agents
      have reviewed the changes and their findings are fixed or answered.
- [ ] `gpu-plan.md`: the status ("done <date>"), the decisions, and `Findings (<date>, <GPU>)` with numbers.
- [ ] CLAUDE.md: the new files in the `src/gpu/` part of Architecture; a gotcha if the step found one.
- [ ] `docs/algorithms/<name>.md`: a GPU section (thread mapping, what was measured).
- [ ] Commit only when the user asks.
