# Bob for Windows and macOS

The sources in `src/` and `kernel/`, translated to Rust by [../metal/compat.py](../metal/compat.py) and compiled
with rustc. There is no second copy of Bob to look after. The proof covers the Rattle build for Linux only.

```sh
python3 tools/native/build.py windows      # target/bob-windows-x86_64.exe, on Linux or Windows
python3 tools/native/build.py macos        # target/bob-macos-arm64, with Metal, on a Mac
python3 tools/native/build.py macos-intel  # target/bob-macos-x86_64, on the processor alone, on a Mac
```

It needs Python 3.9 and a stable Rust with the target (`rustup target add x86_64-pc-windows-gnu`); on a Mac also
Xcode's Command Line Tools. For Windows it fetches the import libraries (`rust-mingw`) from
static.rust-lang.org and checks their checksum.

| File | What it is |
|---|---|
| [host.rs](host.rs) | What a system needs beyond Rust's library: more than 64 processors, `*.pipe`, UTF-16 scripts, the check for AVX2 |
| [elementary.rs](elementary.rs) | Rattle's sine, logarithm and so on in Rust, bit for bit; those of other systems differ in the last bit |
| [compare.py](compare.py) | Whether a program gives what the Linux file gives, byte for byte |
| [test_program.py](test_program.py) | Names of files, encodings, patterns, exit codes, Ctrl+C |
| [test_install.py](test_install.py) | Both installers against a release in a local folder |
| [ci.yml](ci.yml) | Build and tests on GitHub's machines. Not switched on: copy it to `.github/workflows` and start it by hand |

## What has run where

| Program | Built | Run |
|---|---|---|
| `bob-windows-x86_64.exe` | on Linux | under Wine 9.0 on Linux, which is not Windows: the exports of all 247 cases, tasks and examples and two pictures are the same bytes as from the Linux file, and all 174 cases pass. Never on a Windows machine |
| `bob-macos-arm64` | not yet with Metal. Without it, it links on Linux against a list of macOS's names | never |
| `bob-macos-x86_64` | links on Linux in the same way | never |

What one can expect to differ: the words of the system's errors, and pictures traced with Metal, which are close to
those of the processor but not the same bytes. `--cpu` gives the processor's.
