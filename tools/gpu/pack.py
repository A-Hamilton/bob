#!/usr/bin/env python3
"""Make target/bob-gpu-test.tar.xz: what a machine with a card needs for remote.py, and no more.

Run after `build.py --standin`. The scenes are packed here, because Bob itself does not go along."""
import io
import lzma
import os
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = ["tools/gpu/kernels.cpp", "tools/gpu/fur.h", "tools/gpu/air.h", "tools/gpu/fall.h", "tools/gpu/standin.cpp", "tools/gpu/bridge.rs", "tools/gpu/replay.rs", "tools/gpu/build.py",
         "tools/gpu/include/metal_stdlib", "tools/gpu/include/metal_raytracing",
         *(f"tools/metal/shaders/{n}.metal" for n in "Shared Random BSDF Materials Lights Intersect Trace Denoise Finish".split())]


def main():
    env = {**os.environ, "BOB_GPU_LIB": str(ROOT / "target/libstandin.so")}
    out = ROOT / "target/bob-gpu-test.tar.xz"
    with tempfile.TemporaryDirectory() as tmp, io.BytesIO() as raw, tarfile.open(fileobj=raw, mode="w") as tar:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for f in FILES:
            add(f, (ROOT / f).read_bytes())
        means = {}
        for scene in sorted((HERE / "scenes").glob("*.pipe")):
            packed = Path(tmp) / f"{scene.stem}.scene"
            subprocess.run([ROOT / "target/bob-gpu", "render", "--gpu", "--size", "64x36", "--spp", "1", "--out", Path(tmp) / "x.png", scene.name],
                           cwd=scene.parent, env={**env, "BOB_GPU_SAVE": str(packed)}, check=True, capture_output=True)
            add(f"scenes/{scene.stem}.scene", packed.read_bytes())
            means[scene.stem] = packed
        replay = Path(tmp) / "replay"
        for f in ("bridge.rs", "replay.rs"):
            (Path(tmp) / f).write_bytes((HERE / f).read_bytes())
        for f in ("kernels.ptx", "kernels.amd"):
            (Path(tmp) / f).write_text(".entry bob_trace")
        subprocess.run(["rustc", "--edition=2021", "-O", "-A", "warnings", "replay.rs", "-o", replay], cwd=tmp, check=True)
        text = subprocess.run([replay, "--size", "160x90", "--spp", "8", *means.values()], env=env, capture_output=True, text=True, check=True).stdout
        means = {m[1]: tuple(map(float, m[2].split())) for m in re.finditer(r"^(\w+): .*mean ([\d. ]+)$", text, re.M)}
        add("remote.py", (HERE / "remote.py").read_text().replace("EXPECTED = {}", f"EXPECTED = {means}").encode())
        tar.close()
        out.write_bytes(lzma.compress(raw.getvalue(), filters=[{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "lc": 4}]))
    print(f"{out}: {out.stat().st_size} bytes, as base64 {(out.stat().st_size + 2) // 3 * 4}")
    print(means)


if __name__ == "__main__":
    main()
