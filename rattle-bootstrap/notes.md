Prebuilt Rattle bootstrap compiler for building Bob from source, so you can skip bootstrapping Rattle yourself.

- Built from https://github.com/anthropics/rattle at 3237c1496bb7566637d2bacf51c67d8c984d4e56 (the `rattle/build/rattle` that `bootstrap.sh` makes).
- Static 64-bit Linux binary, xz-compressed. `SHA256SUMS` lists both the .xz and the unpacked `rattle`.
- Rattle is Apache-2.0, Copyright 2026 Anthropic PBC: see `LICENSE` and `NOTICE`. `rattle-licenses.tar.gz` holds every license and notice file from that source revision, for the third-party code built into the compiler.

To use it: check out anthropics/rattle at that revision as `third_party/rattle` in a Bob checkout, unpack this file to `third_party/rattle/rattle/build/rattle` and make it executable, then `bazel build //:bob`.

This is not a Bob release; the latest Bob is at https://github.com/bndrwe/bob/releases/latest.
