# bob

## Building with Rattle

Bob is written to be built by [Rattle](https://github.com/anthropics/rattle), Anthropic's verified
systems language.

- `src/*.rs`: the modeller, booleans, exporters and path tracer. Rattle compiles these as its Rust
  dialect, with run-time checks on every overflow and index.
- `kernel/`: plain Rattle (`.rt`) with proved contracts, for the closed-solid check and the GLB
  container. See [kernel/README.md](kernel/README.md) for what is proved so far.

```sh
ln -s /path/to/rattle third_party/rattle   # a checkout of anthropics/rattle, with build/rattle bootstrapped
bazel build //:bob                         # optimized, proofs skipped
bazel build //:bob_proved                  # proves the kernel's contracts and the whole program safe
```

`cargo build --release` still builds the same sources with rustc. That build swaps the kernel for
plain Rust versions of the two functions, and is the one the benchmarks above used.
