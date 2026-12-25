# Bob for Windows and macOS

The sources in `src/` and `kernel/`, translated to Rust by [../metal/compat.py](../metal/compat.py) and compiled
with rustc. There is no second copy of Bob to look after. The proof covers the Rattle build for Linux only.

```sh
python3 tools/native/build.py windows      # target/bob-windows-x86_64.exe, on Linux or Windows
python3 tools/native/build.py macos        # target/bob-macos-arm64, with Metal, on a Mac
python3 tools/native/build.py macos-intel  # target/bob-macos-x86_64, on the processor alone, on a Mac
python3 tools/native/build.py windows-noavx  # target/bob-windows-x86_64-noavx.exe, see below
python3 tools/native/build.py linux-noavx    # target/bob-linux-x86_64-noavx
```

It needs Python 3.9 and Rust 1.97 with the target (`rustup target add x86_64-pc-windows-gnu`) and the source of its
standard library (`rustup component add rust-src`); on a Mac also Xcode's Command Line Tools. For Windows it needs
`llvm-dlltool` (in LLVM's package), and it fetches the import libraries (`rust-mingw`) from static.rust-lang.org and
checks their checksum.

The standard library is compiled along with Bob, without its parts that print a backtrace, which no panic of Bob's
shows. That takes about 150 KB off each program. Cargo does this only behind a `-Z` flag, which may change with the
version of Rust: the release workflow names the one it uses.

| File | What it is |
|---|---|
| [host.rs](host.rs) | What a system needs beyond Rust's library: more than 64 processors, `*.pipe`, UTF-16 scripts, the check for AVX2 |
| [sse2.rs](sse2.rs) | Multiply-add with one rounding, and rounding to whole numbers, for processors without the instructions |
| [elementary.rs](elementary.rs) | Rattle's sine, logarithm and so on in Rust, bit for bit; those of other systems differ in the last bit |
| [compare.py](compare.py) | Whether a program gives what the Linux file gives, byte for byte |
| [test_program.py](test_program.py) | Names of files, encodings, patterns, exit codes, Ctrl+C |
| [test_panic.py](test_panic.py) | A panic prints its line and ends with the exit code 101 |
| [test_install.py](test_install.py) | Both installers against a release in a local folder |

## Processors without AVX2

The usual programs are compiled for processors with AVX2 and fused multiply-add. Most since 2013 have them, but not
every Pentium, Celeron and Atom. `bob-linux-x86_64-noavx` and `bob-windows-x86_64-noavx.exe` are for the others:
every 64-bit processor from Intel and AMD, on Windows those that run Windows 10. They come from the same Rust build
and are not proved. The Linux one stands on musl and needs no library of the system.

- The models and pictures are the same, byte for byte. Rattle's sine, logarithm and so on rely on multiply-add with
  one rounding, so [sse2.rs](sse2.rs) works that out in plain steps.
- On one thread of a Xeon that has AVX2 and could run either file, the Linux one took 1.5 times as long as the
  proved file for the exports of all 255 scripts, and 1.9 to 2.2 times as long for four pictures.
- Compiling for processors with SSE4.2 instead, from about 2009 on, gained nothing that could be told from noise.
- Under qemu as SandyBridge (AVX, no AVX2), Nehalem (no AVX) and Opteron_G1 (the first with 64 bits), the 181 cases
  and two pictures were the same as from the usual file. It has not run on such a machine yet.

`bob.exe`, `bob-gpu` and `bob-fbx` look at the processor before anything else and name the file to take. The proved
Linux file does not: there it ends with "Illegal instruction".

## On a release

The [release workflow](../../.github/workflows/release.yml) publishes the Linux file and then builds the others and
`bob-gpu` on GitHub's machines. Each one is tested on a system of its own kind (Windows, a Mac with Apple Silicon, a
Mac with an Intel processor; an emulator plays the processors without AVX2, for the Linux program): the exports of
every case, task and example against those of the Linux file, two pictures by the processor, the regression cases, files and encodings, the MCP server, the live view and the installer.
A program that fails one of them is not attached; the others are. The log names the test, and the program is among
the artifacts of the run. `bob-fbx` comes last, when the others are
on the release: its tests are those of [FBX](../../docs/FBX.md), the exports and the MCP server. After a fix on `main`, start the workflow by hand with the tag of the release (Actions >
release > Run workflow): it does that part again.

The programs are experimental until people have used them. Please [report](https://github.com/Bndrwe/bob/issues) what
does not work.

## What has run elsewhere

| Program | Built | Run |
|---|---|---|
| `bob-windows-x86_64.exe` | on Linux | under Wine 9.0 on Linux, which is not Windows: the exports of all 247 cases, tasks and examples and two pictures are the same bytes as from the Linux file, and all 174 cases pass |
| `bob-macos-arm64` | without Metal, on Linux, against a list of macOS's names | not at all |
| `bob-macos-x86_64` | in the same way | not at all |

What one can expect to differ: the words of the system's errors, and pictures traced with Metal, which are close to
those of the processor but not the same bytes. `--cpu` gives the processor's.
