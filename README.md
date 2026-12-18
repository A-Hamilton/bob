# bob

## Building with Rattle

Bob is written in [Rattle](https://github.com/anthropics/rattle), Anthropic's verified systems
language. Every source file is `.rt`.

- `src/*.rt`: the modeller, booleans, exporters and path tracer. `src/main.rt` puts them in Rattle's
  Rust dialect (`#![dialect(Rust)]`), so every overflow, bad index and division by zero is checked and
  stops the program.
- `kernel/`: plain Rattle (`.rt`) with proved contracts, for the closed-solid check and the GLB
  container. See [kernel/README.md](kernel/README.md) for what is proved so far.

```sh
ln -s /path/to/rattle third_party/rattle   # a checkout of anthropics/rattle, with build/rattle bootstrapped
bazel build //:bob                         # optimized, proofs skipped
bazel build //:bob_proved                  # proves the kernel's contracts and the whole program safe
```

Until a Rattle compiler is at hand, `cargo build --release` builds the same `src/*.rt` files with
rustc through [tools/rustc](tools/rustc/README.md), with an unproved Rust copy of the kernel. The
benchmarks so far used that build.
