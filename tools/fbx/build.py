#!/usr/bin/env python3
"""Build a separate Bob with FBX support. The stock sources and builds stay unchanged."""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def prepare(work):
    """Apply the integration patch to disposable inputs, then regenerate the packed help."""
    for name in ("src", "kernel", "tools/metal", "tools/native", "tools/text"):
        shutil.copytree(ROOT / name, work / name, ignore=shutil.ignore_patterns("__pycache__"))
    for source in HERE.glob("*.rt"):
        shutil.copy(source, work / "src")
    # Do not let Git discover a parent checkout when TMPDIR is inside it.
    # Read as text so a Windows checkout also feeds LF patch lines to Git.
    patch = (HERE / "export.patch").read_text(encoding="utf-8").encode()
    subprocess.run(["git", "--git-dir=.git", "-c", "core.autocrlf=input", "apply", "--no-index"],
                   input=patch, cwd=work, check=True)
    subprocess.run([sys.executable, "tools/text/pack.py"], cwd=work, check=True)


def rattle(work, target):
    checkout = (ROOT / "third_party/rattle").resolve(strict=True)
    for name in ("BUILD.bazel", "MODULE.bazel", ".bazelrc", ".bazelversion"):
        shutil.copy(ROOT / name, work)
    shutil.copytree(ROOT / "tools/strip", work / "tools/strip")
    (work / "third_party").mkdir()
    (work / "third_party/rattle").symlink_to(checkout, target_is_directory=True)
    subprocess.run(["bazel", "--batch", "build", "//:" + target], cwd=work, check=True)
    return work / "bazel-bin" / target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["windows", "windows-msvc", "macos", "macos-intel", "linux", "bob", "bob_proved"],
                        help="native build platform, or bob / bob_proved for Linux with Rattle")
    target = parser.parse_args().target
    with tempfile.TemporaryDirectory(prefix="bob-fbx-") as tmp:
        work = Path(tmp)
        prepare(work)
        if target in ("bob", "bob_proved"):
            binary = rattle(work, target)
        else:
            subprocess.run([sys.executable, "tools/native/build.py", target], cwd=work, check=True)
            binary, = (work / "target").glob("bob-*")
        out = ROOT / "target" / binary.name.replace("bob", "bob-fbx", 1)
        out.parent.mkdir(exist_ok=True)
        shutil.copy2(binary, out)
        print(f"FBX build: {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"FBX build failed: {error}")
