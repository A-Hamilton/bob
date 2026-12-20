#!/usr/bin/env python3
"""Build the community ARM64 Rattle compiler from a fresh source checkout."""
import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

REVISION = "0f74a55966aeb0c240383eca8dea049dc22af361"
NIGHTLY = "nightly-2026-08-15"


def self_host(run, stage, jobs):
    # The fork copies AnTT's lockfile into a workspace with two extra local
    # packages. Resolve it offline before its locked build. Only a temporary
    # copy of the build driver changes, never the compiler or library sources.
    driver = Path("rattle/bootstrap/macos/build_rattle.py")
    source = driver.read_text()
    marker = '    target_dir = REPO_DIR / "build" / "cargo-macos-facade"'
    if source.count(marker) != 1:
        sys.exit("Unexpected Rattle facade build recipe.")
    prepare = """    subprocess.run(["cargo", "metadata", "--offline", "--format-version=1"],
                   cwd=ws, stdout=subprocess.DEVNULL, check=True)
    if sha256_file(ws / "Cargo.lock") != "f2d44987361e9520a6819e6151f524814a19629cfe34e87388adc62d2d3599bb":
        sys.exit("Unexpected facade dependency lock.")
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", dir=driver.parent) as tmp:
        tmp.write(source.replace(marker, prepare + marker))
        tmp.flush()
        run(Path(tmp.name).name, "self-host", stage, "-j", jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("-j", "--jobs", type=int, default=2)
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("Use a native arm64 Python on an Apple Silicon Mac.")
    root = args.checkout.resolve()
    if args.jobs < 1 or any(c.isspace() for c in str(root)):
        parser.error("Use a positive job count and a checkout path without whitespace.")
    os.chdir(root)
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != REVISION:
        parser.error(f"Expected Rattle revision {REVISION}. See tools/macos/README.md.")
    if subprocess.check_output(["git", "status", "--porcelain", "--ignored"]):
        parser.error("Use a fresh Rattle checkout without edits or build artifacts.")

    # Use the same Rust compiler for AnTT and the later facade dylib build.
    cargo = subprocess.check_output(["rustup", "which", "--toolchain", NIGHTLY, "cargo"], text=True)
    os.environ["PATH"] = str(Path(cargo.strip()).parent) + os.pathsep + os.environ["PATH"]
    os.environ.pop("CARGO_TARGET_DIR", None)
    os.environ["CARGO_BUILD_JOBS"] = str(args.jobs)
    subprocess.run(["cargo", "build", "--release", "--locked", "--manifest-path", "antt/Cargo.toml"],
                   check=True)

    def run(script, *options):
        subprocess.run([sys.executable, "-B", "rattle/bootstrap/macos/" + script, *options], check=True)

    jobs = str(args.jobs)
    stage = "build/stage1/bootstrap"
    run("generate_mounts.py")
    run("generate_sources.py")
    run("build_rattle.py", "write-manifest", "compiler/cli/bootstrap", stage + ".crates")
    run("compile.py", "-j", jobs, "--work", stage + ".work", stage + ".crates", stage)
    # self-host checks that stages 3 and 4 match before installing build/rattle.
    self_host(run, stage, jobs)
    run("rattle-macos", "self-test")
    run("check_native.py", "build/rattle")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.SubprocessError) as error:
        sys.exit(f"Rattle bootstrap failed: {error}")
