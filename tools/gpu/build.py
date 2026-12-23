#!/usr/bin/env python3
"""Build Bob for NVIDIA and AMD cards on 64-bit Linux, WSL included. Nothing is installed.

    python3 tools/gpu/build.py             target/bob-gpu, one program for both makers
    python3 tools/gpu/build.py --standin   and target/libstandin.so, for the checks without a card
    python3 tools/gpu/build.py --pack      and target/bob-gpu-test.tar.xz: all that check.py needs on another machine

Needs rustc, clang and lld (18 or later) and patch; no card, no CUDA, no ROCm. Set CLANG to name
another clang, BOB_AMD_ARCH to build for fewer kinds of AMD card.
"""
import lzma
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METAL = HERE.parent / "metal"
OUT = ROOT / "target"

# Every kind of AMD card clang 18 has a name for, from Vega on. RDNA 2 is gfx103x, RDNA 3 gfx110x,
# RDNA 4 gfx120x.
AMD = """gfx900 gfx902 gfx904 gfx906 gfx908 gfx909 gfx90a gfx90c gfx942 gfx1010 gfx1011 gfx1012 gfx1013
gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151
gfx1200 gfx1201""".split()

FLAGS = ["-std=c++17", f"-I{HERE / 'include'}", "-O3", "-Wall", "-Wno-unknown-attributes", "-Wno-unused-function",
         "-fno-strict-aliasing", "-fno-math-errno"]
# Unrolled and copied into every caller, the patterns alone make megabytes, which the driver has to
# compile on the first run. So those two are called, and loops stay loops. The step of a path is
# called too: inlined, its lanes lost the point where they meet, and water took twice as long. Simple
# scenes gain 10 to 20 % by it, so NVIDIA cards have a set with it for those.
CARD = ["--cuda-device-only", "-nogpulib", "-nogpuinc", "-fno-unroll-loops", "-ffp-contract=fast",
        "-DCALLED=__attribute__((__noinline__)) inline", "-mllvm", "-inline-threshold=20000"]
# The sets of kernels: `CODE` in bridge.rs.
SETS = {"kernels": [], "fur": ["-DBOB_FUR"], "air": ["-DBOB_FUR", "-DBOB_AIR"]}
# Division and square root to the last bit cost several times more on a card, and no picture needs them.
NVIDIA = ["-fcuda-flush-denormals-to-zero", "-mllvm", "-nvptx-prec-divf32=0"]


def clang():
    name = os.environ.get("CLANG") or next((c for c in ("clang++-18", "clang++") if shutil.which(c)), "clang++")
    return [name]


def ptx(out, *flags, arch="sm_52"):
    """PTX for sm_52 (2014) runs on every later card: the driver compiles it for the one it finds."""
    subprocess.run([*clang(), "-x", "cuda", *FLAGS, *CARD, *flags, *NVIDIA, f"--cuda-gpu-arch={arch}", "-S",
                    HERE / "kernels.cpp", "-o", out], check=True)


def amd(arch, out, *flags):
    # Code object version 4 is read by ROCm 4.5 and everything after it.
    subprocess.run([*clang(), "-x", "hip", *FLAGS, *CARD, *flags, f"--offload-arch={arch}", "-mcode-object-version=4",
                    "-fno-hip-fp32-correctly-rounded-divide-sqrt", "--no-gpu-bundle-output",
                    HERE / "kernels.cpp", "-o", out], check=True)


def bundle(codes, out):
    """clang's offload bundle, from which the HIP runtime takes the code for its card."""
    entries = [("host-x86_64-unknown-linux--", b"")] + [(f"hipv4-amdgcn-amd-amdhsa--{a}", c) for a, c in codes]
    head = b"__CLANG_OFFLOAD_BUNDLE__" + struct.pack("<Q", len(entries))
    size = len(head) + sum(24 + len(name) for name, _ in entries)
    body, at = b"", (size + 4095) & ~4095
    start = at
    for name, code in entries:
        head += struct.pack("<QQQ", at, len(code), len(name)) + name.encode()
        body += code + b"\0" * (-len(code) % 4096)
        at = start + len(body)
    out.write_bytes(head + b"\0" * (start - size) + body)


def kernels(work, jobs):
    arches = os.environ.get("BOB_AMD_ARCH", "").split() or AMD
    with ThreadPoolExecutor(jobs) as pool:
        waits = [pool.submit(ptx, work / "inline.ptx", "-DBOB_INLINE")]
        for name, flags in SETS.items():
            waits += [pool.submit(ptx, work / f"{name}.ptx", *flags)]
            waits += [pool.submit(amd, a, work / f"{name}.{a}.o", *flags) for a in arches]
        for w in waits:
            w.result()
    for name in SETS:
        bundle([(a, (work / f"{name}.{a}.o").read_bytes()) for a in arches], work / f"{name}.amd")
    for path in work.glob("*.ptx"):
        text = re.sub(r"^\s*//.*\n", "", path.read_text(), flags=re.M)
        # Names of functions that only the file itself uses.
        for i, name in enumerate(dict.fromkeys(re.findall(r"\b_ZN\w+", text))):
            text = re.sub(rf"\b{name}\b", f"f{i}", text)
        path.write_text(text)


def edit(path, *changes):
    s = path.read_text(encoding="utf-8")
    for old, new in changes:
        if s.count(old) != 1:
            raise ValueError(f"{path.name}: expected once, found {s.count(old)} times: {old!r}")
        s = s.replace(old, new)
    path.write_text(s, encoding="utf-8")


def prepare(work):
    """The Rust sources: Bob's modules, translated and patched as for Metal, then a few words for GPUs."""
    sys.path.insert(0, str(METAL))
    from compat import convert
    for path in [*(ROOT / "src").glob("*.rt"), ROOT / "kernel/src/lib.rt"]:
        name = "kernel" if path.name == "lib.rt" else path.stem
        (work / f"{name}.rs").write_text(convert(name, path.read_text(encoding="utf-8")), encoding="utf-8")
    for patch in ("dispatch.patch", "frames.patch"):
        subprocess.run(["patch", "-p0", "-f", "-F0", "-s", "-i", METAL / patch], cwd=work, check=True)
    for d in ("render", "cli"):
        (work / d).mkdir()
    shutil.copy(METAL / "lanes.rs", work / "render")
    shutil.copy(METAL / "frames.rs", work / "cli")
    shutil.copy(HERE / "bridge.rs", work / "render")
    shutil.copy(HERE / "select.rs", work / "render")

    # The packing of the scene is Metal's, with another name in its messages and no shader source.
    s = (METAL / "gpu.rs").read_text(encoding="utf-8")
    s, n = re.subn(r"const SOURCE: &str = concat!\(.*?\n\);", 'const SOURCE: &str = "\\\\0";', s, flags=re.S)
    if n != 1:
        raise ValueError("gpu.rs: no SOURCE")
    s = re.sub(r'"(?:[^"\\\n]|\\.)*"', lambda m: m[0].replace("Metal bridge", "GPU bridge").replace("Metal", "The GPU")
               .replace("bob-metal", "bob-gpu").replace("backend=metal", "backend=gpu"), s)
    (work / "render/gpu.rs").write_text(s, encoding="utf-8")

    edit(work / "render.rs",
         ("mod gpu;\npub use gpu::{device, program};", "mod bridge;\nmod gpu;\nmod select;\npub use gpu::program;\npub use select::{choose, devices, share, wanted};"),
         ("    // The CPU adds up the moments of motion blur.\n    let metal = metal && last && moment == 0;",
          "    let metal = metal && select::can(parts, moment, last);"),
         ("    if metal {\n        return gpu::render(",
          "    if metal {\n        if sc.air.much > rl(0.0) {\n"
          "            let open = if rs.shutter > rl(0.0) { rs.shutter } else { rl(if sc.air.rain { 0.5 } else { 0.25 }) } / sc.air.fps;\n"
          "            let n = (sc.air.much * if sc.air.rain { 200.0 } else { 600.0 }).to_usize().min(100000);\n"
          "            let (ctx_ref, cam_ref) = (&ctx, &cam);\n"
          "            let fall = par_rows(n, 1, threads, &|k: usize| vec![drift(ctx_ref, cam_ref, k.times(1024), 0, 0, open, w, h)]);\n"
          "            ctx.fall = fall;\n        }\n        return gpu::render("),
         # Without samples, where they are: `Flake` in fall.h. The card finds their light.
         ("        // Hidden, unless something of it may look out past what hides it.\n",
          "        if spp < 1 {\n"
          "            let gleam = 1.0 + 0.5 * round(pace * a.t * 1.3 + own.y * 40.0).1;\n"
          "            let odd = if a.rain { rl(0.0) } else { size / (size + blur + 1.0) };\n"
          "            for x in [x0, y0, x1, y1, rad, edge, thick, z / a.unit, at.x, at.y, at.z, odd + (own.x * 1000.0).floor(), gleam, rl(i.f64_in()), rl(0.0), rl(0.0)] {\n"
          "                out.put(x.to_f32());\n            }\n            continue;\n        }\n"
          "        // Hidden, unless something of it may look out past what hides it.\n"),
         # As the tree of the triangles, Bob's own of the strands is only for measuring the light.
         ("    c.hair = Bvh::build(tris, attrs, true);",
          "    c.hair = if c.bvh.quads.is_empty() {\n        Bvh { pairs: Vec::new(), quads: Vec::new(), root: (0, 0), tris, attrs, hair: true }\n"
          "    } else {\n        Bvh::build(tris, attrs, true)\n    };"))
    edit(work / "cli.rs",
         ("    let nset = o.sets.len();\n    let mut r = Ok(());\n",
          "    if o.metal && exts.iter().any(|e| e == \"png\") {\n        if let Some(r) = render::share(&scripts) {\n            return r;\n        }\n    }\n"
          "    let nset = o.sets.len();\n    let mut r = Ok(());\n"),
         ("Opts { metal: true,", "Opts { metal: render::wanted(),"),
         ('                    "metal" | "gpu" => true,\n                    "cpu" => false,\n                    _ => return Err(st("--device expects metal or cpu")),',
          '                    "gpu" => true,\n                    "cpu" => false,\n                    n => { render::choose(n)?; true }'),
         ('            "--gpu" => o.metal = true,', '            "--gpu" => { o.metal = true; render::choose("")?; }'),
         ("render and eval accept --gpu (default) or --cpu",
          "render and eval accept --gpu (the default when there is a card), --device N or --cpu"),
         ('            say(&format!("metal  {} (ray tracing)\\n", render::device()?));', "            say(&render::devices());"),
         ('    if o.metal && sc.has_coat_map() {\n        return Err(st("Metal does not support clearcoat_tex; use --cpu"));\n    }\n'
          '    if o.metal && sc.uv_maps() {\n        return Err(st("Metal does not support pictures on by UVs; use --cpu"));\n    }\n'
          '    if o.metal && sc.furry() {\n        return Err(st("Metal does not support fur; use --cpu"));\n    }\n'
          '    if o.metal && sc.air.fps > rl(0.0) {\n        return Err(st("Metal does not support snow, rain, lit fog and wind; use --cpu"));\n    }\n', ""))


def main():
    if not sys.platform.startswith("linux"):
        sys.exit("Run this build on Linux (on Windows, inside WSL).")
    for tool in ("rustc", "patch", *clang()):
        if not shutil.which(tool):
            sys.exit(f"Missing {tool}. See tools/gpu/README.md.")
    jobs = int(os.environ.get("JOBS", 0)) or os.cpu_count() or 1
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gpu-", dir=OUT) as tmp:
        work = Path(tmp)
        (work / "src").mkdir()
        prepare(work / "src")
        kernels(work, jobs)
        for f in [*work.glob("*.ptx"), *work.glob("*.amd")]:
            f.replace(work / "src/render" / f.name)
        if "--standin" in sys.argv:
            standin(OUT / "libstandin.so")
        subprocess.run(["rustc", "--edition=2021", "-O", "-C", "strip=symbols", "-C", f"codegen-units={min(jobs, 16)}",
                        "main.rs", "-o", "bob-gpu"], cwd=work / "src", check=True)
        (work / "src/bob-gpu").replace(OUT / "bob-gpu")
    print(f"Built {OUT / 'bob-gpu'}, {(OUT / 'bob-gpu').stat().st_size} bytes")
    if "--pack" in sys.argv:
        pack(OUT / "bob-gpu-test.tar.xz")


def pack(out):
    equal = ROOT / "docs/render_compare/equal_time"
    files = {"bob-gpu": OUT / "bob-gpu", "LICENSE": ROOT / "LICENSE", "README.md": HERE / "README.md", "check.py": HERE / "check.py",
             **{f"scenes/{p.name}": p for p in (HERE / "scenes").iterdir()},
             **{f"bench/{p.name}": p for p in equal.iterdir() if p.suffix in (".pipe", ".json") or p.name == "cycles_scene.py"},
             # From bench/photoreal/fetch_hdr.sh; without them two of the scenes of --bench are left out.
             **{f"bench/{p.name}": p for p in (ROOT / "bench/photoreal/hdr").glob("*.hdr") if p.name in ("venice_sunset_1k.hdr", "san_giuseppe_bridge_2k.hdr")}}
    with tarfile.open(out, "w:xz", preset=9 | lzma.PRESET_EXTREME, dereference=True) as tar:
        for name in sorted(files):
            tar.add(files[name], "bob-gpu-test/" + name)
    print(f"Packed {out}, {out.stat().st_size} bytes")


def standin(out):
    flags = [*clang(), *FLAGS, "-DCALLED=inline", "-fPIC", *os.environ.get("BOB_STANDIN_FLAGS", "").split()]
    with tempfile.TemporaryDirectory() as work:
        more = [Path(work) / f"{name}.o" for name in SETS if SETS[name]]
        for path in more:
            subprocess.run([*flags, *SETS[path.stem], "-c", HERE / "standin.cpp", "-o", path], check=True)
        subprocess.run([*flags, "-shared", HERE / "standin.cpp", *more, "-o", out], check=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"GPU build failed: {error}")
