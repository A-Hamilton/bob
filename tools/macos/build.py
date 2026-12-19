#!/usr/bin/env python3
"""Build the original Bob sources with an external Apple Silicon Rattle toolchain."""
import argparse
import json
import platform
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "target/bob-macos"


def check(binary):
    subprocess.run(["codesign", "--verify", binary], check=True)
    subprocess.run([binary, "version"], check=True, timeout=10)
    # Both operations have failed under Rosetta (#34). Check topology and
    # bound the cut test so a regression cannot hang the build.
    script = binary.with_suffix(".pipe")
    for operation, genus in [("bevel(vertical, 0.3, segs=6)", 0),
                             ("cut(cyl(0.5, 0.6, segs=64))", 1)]:
        script.write_text(f"p = box(4,2,0.4) | {operation}\n")
        data = subprocess.check_output([binary, "eval", "--json", script], timeout=15)
        part = json.loads(data)["parts"]["p"]
        if not part["watertight"] or part["components"] != 1 or part["genus"] != genus:
            raise SystemExit(f"Unexpected geometry for {operation}: {part}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Apple Silicon Rattle checkout")
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("Run with a native arm64 Python on an Apple Silicon Mac.")
    checkout = args.checkout.resolve()
    compiler = checkout / "build/rattle"
    library = checkout / "rattle/library"
    if not compiler.is_file() or not (library / "std/src/lib.rt").is_file():
        parser.error("Expected build/rattle and rattle/library. See tools/macos/README.md.")

    OUTPUT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        binary = Path(tmp) / "bob"
        subprocess.run([
            compiler, "build", "--unproved", "--target", "arm64-macos",
            "-O3", "--whole-program", "--no-fallback", "--threads", "2",
            "--crate-name", "bob", "--output", binary,
            "--library-crates", "core,os,access,heap,global,alloc,std",
            f"core={library}/core/src/lib.rt",
            f"os={library}/os/src/lib.rt,core",
            f"global={library}/global/src/lib.rt,core",
            f"access={library}/access/src/lib.rt,core,os",
            f"alloc={library}/alloc/src/lib.rt,core,global",
            f"heap={library}/heap/src/lib.rt,core,os,access,alloc",
            f"std={library}/std/src/lib.rt,core,os,access,heap,global,alloc",
            f"kernel={ROOT}/kernel/src/lib.rt,core,std",
            f"bob={ROOT}/src/main.rt,core,std,kernel",
        ], check=True)
        check(binary)
        binary.replace(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
