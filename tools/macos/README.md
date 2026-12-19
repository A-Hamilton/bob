# Native Bob on Apple Silicon (experimental)

Build a standalone CPU version of Bob directly from the Rattle sources in
`src/` and `kernel/`. It runs without Docker, Rosetta or QEMU. For GPU
rendering see [Bob on Metal](../metal/README.md).

## Prerequisites

Use a native arm64 Python 3.9+ on an Apple Silicon Mac. Supply an external
[Apple Silicon Rattle checkout](https://github.com/xymoxy/rattle/releases/tag/v0.1.3-arm64-macos)
with its matching compiler and standard library. The build script downloads
nothing. If you need the tested community toolchain, run these commands in
a directory outside Bob with no existing `rattle-mac` directory.

```sh
(
  set -eu
  tag=v0.1.3-arm64-macos
  git clone --depth 1 --branch "$tag" https://github.com/xymoxy/rattle.git rattle-mac
  cd rattle-mac
  test "$(git rev-parse HEAD)" = 0f74a55966aeb0c240383eca8dea049dc22af361
  mkdir build
  curl -fL "https://github.com/xymoxy/rattle/releases/download/$tag/rattle-$tag.tar.gz" -o compiler.tar.gz
  echo 'd9e568c10e820b5a668ec6dab0b3279d76e84242a28b14b96c6b6e0050ea1510  compiler.tar.gz' | shasum -a 256 -c -
  tar -xzf compiler.tar.gz -C build
)
```

## Build and test

From the Bob checkout, pass the path to the Rattle checkout as the argument.

```sh
python3 tools/macos/build.py ../rattle-mac
target/bob-macos eval --json bench/tasks/flange_plate.pipe
BOB="$PWD/target/bob-macos" python3 tools/mcp/test_mcp.py
```

The build verifies the ad hoc signature and exercises the bevel and cut
examples from [#34](https://github.com/Bndrwe/bob/issues/34) before replacing
`target/bob-macos`. No installer, PATH or Bazel changes are needed.

This is an **unproved** build. Rattle's direct `build` command requires
`--unproved`. The community ARM64 backend and its optimizations have no
formal machine-code proof. The smoke tests check behavior only. The separate
`//:bob_proved` target and Linux release are unchanged.

Based on the native build work in [#25](https://github.com/Bndrwe/bob/pull/25)
and [#36](https://github.com/Bndrwe/bob/pull/36). The released compiler
includes the ARM64 optimizations, so no local compiler patch is needed.
