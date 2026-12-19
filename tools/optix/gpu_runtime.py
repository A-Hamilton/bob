"""Load trusted device programs from the local build or the native installation."""

import ctypes as C
import os
import sys
from pathlib import Path


def load_gpu(kernel):
    handle = getattr(sys, "_bob_gpu_handle", None)
    if handle:
        build = Path(__file__).resolve().parent.parent
        lib = C.CDLL(sys.executable, handle=handle)
    else:
        default = Path(__file__).resolve().parent / "build"
        build = Path(os.environ.get("BOB_OPTIX_BUILD_DIR", default)).resolve()
        library = build / ("bob_optix.dll" if os.name == "nt" else "bob_optix.so")
        if not library.is_file():
            raise RuntimeError(
                f"Build the OptiX renderer in {build} first. See tools/optix/README.md."
            )
        lib = C.CDLL(str(library))
    path = build / kernel
    if not path.is_file():
        raise RuntimeError(f"Missing {path}. Rebuild the GPU targets.")
    return lib, path.read_bytes()
