---
name: new-algorithm
description: Add a NURBS or geometry algorithm to src/geom/, usually one from The NURBS Book (knot insertion, derivatives, point inversion, ...): find and read the book pages, write docs/algorithms/<name>.md first, implement it as a free function on spans, and test it. Use when asked to add or implement such an algorithm.
---

# Adding an algorithm

## 1. Read the book

- Prefer the `book-reader` agent: it reads the page images in its own context and returns the pseudocode,
  equations, preconditions and worked example with page numbers. Read pages yourself only to check a
  place it marks as unclear. What it needs to know:
- `references/README.md` has the chapter index and the page mapping: PDF page = floor(book page / 2) + 4.
- The PDF (`references/TheNURBSBook.pdf`) is a scan with no text layer, and it is local only (gitignored).
  Read it as images with the Read tool's `pages` parameter, at most ~6 PDF pages per request; each PDF
  page is a two-page spread. If the file is missing on this machine, ask the user.
- Note the section, the algorithm number (`ALGORITHM A<chapter>.<n>`), the equations, the book page, and
  any worked example (like Ex2.3 or Ex4.1): its numbers become a test.
- When you find a section's pages, add them to the README's index.

## 2. Write `docs/algorithms/<name>.md` first

One file per algorithm, written before or while implementing. Follow the existing files:

- `# <What it does> (A<ch>.<n> <BookName>)`, then a line with the code, test and benchmark files.
- `## Book reference`: section, algorithm, book pages (and PDF pages), the worked example.
- `## Our version`: the signature and every difference from the book's pseudocode (spans instead of
  arrays, 0-based indices, homogeneous control points, what is precomputed).
- `## Preconditions`, `## Tests`, and `## GPU notes (for later)` if it may run in a kernel.
- If there are choices to make (precision, layout, what to precompute), discuss them before coding.

## 3. Implement in `src/geom/<name>.hpp`

- A template on `std::floating_point T`, header only.
- A free function on `std::span`s: no allocation and no exceptions, so it can move into a kernel;
  results go into memory the caller owns. Mark it `GEOM_HD` (`host_device.hpp`) if it may run on the GPU.
- Use what the library assumes: homogeneous control points Pw = (wx, wy, wz, w), clamped knots with
  interior multiplicity <= p, at most `kMaxDegree` (fixed-size local arrays). Check preconditions with
  `assert`.
- If a class owns data, follow the class layout rule; otherwise declarations first, then definitions in
  the same order, separated by the `/*---...---*/` line. All code style rules of CLAUDE.md apply.

## 4. Test `tests/test_<name>.cpp`

- `CHECK` from `tests/check.hpp`; register with `geom_add_test(<name>)` in `CMakeLists.txt`.
- The book's worked example, with its exact numbers.
- Edge cases: degree 1 and `kMaxDegree`, repeated knots (empty spans), the domain ends u = a and u = b.
- Where an existing slower method computes the same thing (e.g. `curvePoint`), compare against it on
  random curves (`tests/test_curves.hpp` has knot and curve helpers).

## 5. Finish

- Optional: a picture with `viz::SvgDocument`, as a demo of `geometry_on_gpu --svg`.
- `cmake --build build && ctest --test-dir build --output-on-failure`: everything passes.
- `python3 tools/check_style.py` reports nothing; the `style-reviewer` agent has reviewed the changes.
- CLAUDE.md, Architecture: one line for the new header and function, and what it is for.
- Commit only when the user asks.
