"""Locate the CPU Bob evaluator without loading GPU dependencies."""

import os
import shutil

_WINDOWS = os.name == "nt"


def bob_command():
    binary = os.environ.get("BOB")
    if _WINDOWS:
        cmd = ["wsl.exe", "--exec"]
        if binary:
            if not binary.startswith("/"):
                raise ValueError("On Windows set BOB to an absolute path inside WSL.")
            return [*cmd, binary]
        # Let the default distro resolve its home, passing only fixed text to sh.
        return [*cmd, "sh", "-c", 'exec "$HOME/.local/bin/bob" "$@"', "bob"]
    # Resolve relative paths before running the child in a private directory.
    executable = shutil.which(os.path.expanduser(binary or "bob"))
    if not executable:
        raise RuntimeError("Bob executable not found. Install bob on PATH or set BOB.")
    return [os.path.abspath(executable)]
