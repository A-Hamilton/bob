# rustc harness

Bob is written in Rattle (`src/*.rt`, `kernel/`). This folder only exists so the same sources can be
built with rustc while a Rattle compiler isn't at hand, for tests and benchmarks.

- `main.rs` includes each module of `src/` by `#[path]`. The modules are in Rattle's Rust dialect, so
  rustc reads them as ordinary Rust. Only `src/main.rt` carries `#![dialect(Rust)]`, and rustc never
  reads that file.
- `kernel/lib.rs` is a plain Rust copy of `kernel/src/lib.rt`, without the contracts. Nothing about it
  is proved.

Delete this folder once `bazel build //:bob` is the build that the benchmarks use.
