#!/usr/bin/env python3
"""Build Bob as a program of its own for Windows, macOS or Linux, with rustc. Nothing is installed.

    python3 tools/native/build.py              for this system
    python3 tools/native/build.py windows      target/bob-windows-x86_64.exe, from any system
    python3 tools/native/build.py macos        target/bob-macos-arm64, with Metal; only on a Mac, with Xcode's Command Line Tools
    python3 tools/native/build.py macos-intel  target/bob-macos-x86_64, on the processor alone; only on a Mac
    python3 tools/native/build.py linux        target/bob-linux-rust: the same code on Linux, for tests

Needs rustc 1.97; for another system than this one also `rustup target add` of its target. Set RUSTC to name
another rustc, BOB_SYSROOT for a folder with other targets.
"""
import hashlib
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "target"
sys.path.insert(0, str(HERE.parent / "metal"))
from compat import translate  # noqa: E402

TARGETS = {
    "windows": ("x86_64-pc-windows-gnu", "bob-windows-x86_64.exe"),
    "macos": ("aarch64-apple-darwin", "bob-macos-arm64"),
    "macos-intel": ("x86_64-apple-darwin", "bob-macos-x86_64"),
    "linux": ("x86_64-unknown-linux-gnu", "bob-linux-rust"),
}
# Windows' own libraries as rustc's makers pack them for its GNU target: only names to link against.
MINGW = ("https://static.rust-lang.org/dist/2026-07-09/rust-mingw-1.97.0-x86_64-pc-windows-gnu.tar.xz",
         "5d0bb89c6652df6dd759247c3c5c92d8d681f0fe1d7650bc5db9f31f179844ee")


def edit(path, *changes):
    s = path.read_text(encoding="utf-8")
    for old, new in changes:
        if s.count(old) != 1:
            raise ValueError(f"{path.name}: expected once, found {s.count(old)} times: {old!r}")
        s = s.replace(old, new)
    path.write_text(s, encoding="utf-8", newline="\n")


def host(work):
    """Ties host.rs into the translated modules, for this build and those in ../gpu and ../metal."""
    shutil.copy(HERE / "host.rs", work)
    edit(work / "main.rs", ("mod kernel;", "mod kernel;\nmod host;"), ("    cli::run();", "    host::start(cli::run);"))
    edit(work / "cli.rs",
         ("        std::io::stdin().read_to_string(&mut s).map_err(|e| cat!(\"reading stdin: \", e))?;\n        Ok(s)",
          "        let mut b = Vec::new();\n        std::io::stdin().read_to_end(&mut b).and_then(|_| crate::host::text(b)).map_err(|e| cat!(\"reading stdin: \", e))"),
         ("        let mut s = String::new();\n        let mut b", "        let mut b"),
         ("std::fs::read_to_string(path).map_err(", "std::fs::read(path).and_then(crate::host::text).map_err("),
         ("""match std::thread::available_parallelism() {
            Ok(n) => n.get(),
            Err(_) => 4,
        };""", "crate::host::cores();"))
    edit(work / "render.rs", ("scope.spawn(move || {\n", "scope.spawn(move || {\n                crate::host::place(t);\n"))


def words(work):
    """The system's own words for its errors: those in text.rs are Linux's, by Linux's numbers."""
    edit(work / "text.rs", ("""Some(code) => put!(*out, errno_text(code), " (os error ", code, ')'),""", "Some(_) => out.push_str(&e.to_string()),"))


def windows(work):
    """Folders of Windows end in a backslash as well, and patterns such as *.pipe are left to the program."""
    edit(work / "cli.rs",
         ("b'/' => (lo, hi)", "b'/' | b'\\\\' => (lo, hi)"),
         (".contains('/')", ".contains(['/', '\\\\'])"),
         ("std::env::args().collect()", "crate::host::args()"))


def mingw(sysroot, target):
    """The folder with Windows' import libraries: rustup has it only where rustc itself is of the GNU kind."""
    libs = Path(sysroot) / "lib/rustlib" / target / "lib/self-contained"
    if (libs / "libkernel32.a").exists():
        return libs
    libs = OUT / "mingw"
    if not (libs / "libkernel32.a").exists():
        libs.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile() as f:
            with urllib.request.urlopen(MINGW[0]) as r:
                shutil.copyfileobj(r, f)
            f.seek(0)
            got = hashlib.sha256(f.read()).hexdigest()
            if got != MINGW[1]:
                raise ValueError(f"{MINGW[0]}: wrong checksum {got}")
            f.seek(0)
            with tarfile.open(fileobj=f) as t:
                for m in t:
                    if m.isfile() and "/self-contained/" in m.name and m.name.endswith((".a", ".o")):
                        (libs / Path(m.name).name).write_bytes(t.extractfile(m).read())
    return libs


def compile(work, target, out, *more):
    """rustc over main.rs in `work`: one program that needs no file beside it."""
    rustc = os.environ.get("RUSTC", "rustc")
    sysroot = os.environ.get("BOB_SYSROOT") or subprocess.check_output([rustc, "--print", "sysroot"], text=True).strip()
    cmd = [rustc, "--edition=2021", f"--target={target}", f"--sysroot={sysroot}", "-A", "warnings", "-C", "opt-level=3",
           "-C", "codegen-units=1", "-C", "lto=fat", "-C", "panic=abort", "-C", "strip=symbols"]
    if target.startswith("x86_64"):
        # As the Linux file: AVX2 and fused multiply-add. host.rs looks for them first.
        cmd += ["-C", "target-cpu=x86-64-v3"]
    if "windows" in target:
        # The stack of the first thread, 1 MB otherwise: a script may call itself, as on Linux.
        cmd += ["-C", "linker=rust-lld", "-C", "link-self-contained=yes", "-L", mingw(sysroot, target),
                "-C", "link-arg=--stack=16777216", "-C", "link-arg=--gc-sections"]
    # The oldest macOS that has all of Metal's ray tracing.
    env = {**os.environ, "MACOSX_DEPLOYMENT_TARGET": "13.0"} if "apple" in target else None
    subprocess.run([*cmd, *more, "main.rs", "-o", "bob.out"], cwd=work, check=True, env=env)
    if "apple" in target and platform.system() == "Darwin":
        # A signature without a name. Apple Silicon starts nothing without one, and the linker leaves it out for Intel.
        subprocess.run(["codesign", "--force", "--sign", "-", "bob.out"], cwd=work, check=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(work / "bob.out", out)
    out.chmod(0o755)


def build(name, out=None):
    target, file = TARGETS[name]
    out = out or OUT / file
    with tempfile.TemporaryDirectory(prefix="native-") as tmp:
        work, more = Path(tmp), []
        if name == "macos":
            spec = importlib.util.spec_from_file_location("metal", HERE.parent / "metal/build.py")
            metal = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(metal)
            metal.prepare(work)
            more = metal.objects(work)
        else:
            translate(work)
            (work / "render").mkdir()
            shutil.copy(HERE.parent / "metal/lanes.rs", work / "render")
        host(work)
        if name != "linux":
            words(work)
        if name == "windows":
            windows(work)
        compile(work, target, out, *more)
    print(f"Built {out}, {out.stat().st_size} bytes")


def main():
    here = {"Windows": "windows", "Linux": "linux"}.get(platform.system(), "macos" if platform.machine() == "arm64" else "macos-intel")
    name = sys.argv[1] if len(sys.argv) > 1 else here
    if name not in TARGETS:
        sys.exit(__doc__)
    if name.startswith("macos") and platform.system() != "Darwin":
        sys.exit("The programs for macOS are linked against Apple's SDK, so they are built on a Mac.")
    build(name)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Build failed: {error}")
