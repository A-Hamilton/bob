"""Command selection for the optional Windows bob.exe build."""

import os
import subprocess
import sys
from pathlib import Path


def _wsl_arg(arg):
    """Bob runs in the default distro with the same working directory."""
    if arg.startswith(("-", "/")):
        return arg
    path = Path(arg)
    # A root-relative path (\Temp\out.stl) uses the current drive, and a
    # drive-relative path (C:out.stl) uses the current directory on that drive.
    # Both depend on the Windows process, not on WSL, so resolve them first.
    if (path.drive or path.root) and not path.is_absolute():
        arg = os.path.abspath(arg)
        path = Path(arg)
    if path.is_absolute():
        result = subprocess.run(
            ["wsl.exe", "--exec", "wslpath", "-a", "-u", path.as_posix()],
            check=False,
            capture_output=True,
            encoding="utf-8",
            timeout=30,
        )
        if result.returncode or not result.stdout.startswith("/"):
            raise ValueError(f"WSL cannot access {arg}")
        return result.stdout.rstrip("\r\n")
    return arg.replace("\\", "/")


def main():
    args = sys.argv[1:]
    if "--gpu" not in args:
        # No GPU, Python package imports or model rewriting on the stock path.
        from bob_command import bob_command

        try:
            return subprocess.call([*bob_command(), *map(_wsl_arg, args)])
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            print(f"Cannot run Bob in WSL: {exc}", file=sys.stderr)
            return 1
    if not args or args[0] not in {"render", "eval"}:
        print("Use bob render --gpu or bob eval --gpu.", file=sys.stderr)
        return 2
    try:
        import bob_gpu
    except ImportError as exc:
        print(
            f"Install the Python packages in tools/optix/requirements.txt: {exc}", file=sys.stderr
        )
        return 1
    return bob_gpu.main([a for a in args[1:] if a != "--gpu"], command=args[0])
