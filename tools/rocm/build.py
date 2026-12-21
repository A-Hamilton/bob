#!/usr/bin/env python3
"""Build a standalone, experimental ROCm/HIP Bob for Linux x86-64. Nothing is installed."""
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "target" / "bob-rocm"

sys.path.insert(0, str(HERE.parent / "metal"))
from compat import convert  # noqa: E402


def edit(name: str, source: str, old: str, new: str, count: int = 1) -> str:
    found = source.count(old)
    if found != count:
        raise ValueError(f"{name}: expected {count} occurrence(s) of {old!r}, found {found}")
    return source.replace(old, new)


def patch_cli(source: str) -> str:
    source = edit("cli", source,
                  "struct Opts {\n    json: bool,",
                  "struct Opts {\n    gpu: bool,\n    json: bool,")
    source = edit("cli", source,
                  "let mut o = Opts { json: false,",
                  "let mut o = Opts { gpu: true, json: false,")
    source = edit("cli", source,
                  '        match a {\n            "--json" => o.json = true,',
                  '        match a {\n'
                  '            "--cpu" => o.gpu = false,\n'
                  '            "--gpu" => o.gpu = true,\n'
                  '            "--device" => {\n'
                  '                o.gpu = match next(i)?.as_str() {\n'
                  '                    "rocm" | "hip" | "gpu" => true,\n'
                  '                    "cpu" => false,\n'
                  '                    _ => return Err(st("--device expects rocm or cpu")),\n'
                  '                };\n'
                  '                i += 1;\n'
                  '            }\n'
                  '            "--json" => o.json = true,')
    source = edit("cli", source,
                  '    cat!("bob: 3D modeling and path tracing from a script; `bob spec` gives the language.", cli.span(4, n))',
                  '    cat!("bob: 3D modeling and path tracing from a script; `bob spec` gives the language.", cli.span(4, n))'
                  '.replace("bob ", "bob-rocm ") + "\\n  bob-rocm devices\\n  render and eval accept --gpu (default) or --cpu"')
    source = edit("cli", source,
                  "            say(&cat!(out, '\\n'));",
                  "            say(&cat!(out.replace(\"bob \", \"bob-rocm \"), '\\n'));")
    source = edit("cli", source,
                  '            say(&cat!("bob ", VERSION, \'\\n\'));',
                  '            say(&cat!("bob-rocm ", VERSION, \'\\n\'));')
    source = edit("cli", source,
                  '        "spec" => {\n            let t = if args.len() > 2 { args[2].as_str() } else { "" };',
                  '        "devices" => {\n'
                  '            say(&format!("cpu    {} threads\\n", std::thread::available_parallelism().map_or(1, |x| x.get())));\n'
                  '            say(&format!("rocm   {}\\n", render::device()?));\n'
                  '            Ok(())\n'
                  '        }\n'
                  '        "spec" => {\n            let t = if args.len() > 2 { args[2].as_str() } else { "" };')

    # Same frame pipeline as tools/metal: keep evaluation, rendering and writing on separate threads
    # for animations, so consecutive scenes overlap.
    source = edit("cli", source,
                  "/// Renders frame `k` of `n` (evaluating the script again for it when there are several) and\n"
                  "/// writes it to every picture and video the command line names; gives the render's statistics.\n"
                  "\n"
                  "#[inline(never)]\n"
                  "fn render_frame(it: &mut Interp, src: &str, o: &Opts, k: usize, n: usize, fps: usize, written: &mut Vec<String>) -> Result<String, String> {\n"
                  "    if n > 1 {",
                  "mod frames;\n"
                  "\n"
                  "#[inline(never)]\n"
                  "fn prepare_frame(it: &mut Interp, src: &str, o: &Opts, k: usize, n: usize, fps: usize) -> Result<(), String> {\n"
                  "    // The first evaluation already gave frame 0 unless the script changed frames or fps.\n"
                  "    if n > 1 && (k != 0 || it.time[1].0 != n as f64 || it.time[2].0 != fps as f64) {")
    source = edit("cli", source,
                  "    load_images(sc)?;\n    // Renders show every finished part. Parts that only fed another",
                  "    load_images(sc)\n}\n\nfn render_image(sc: &Scene, o: &Opts) -> Result<render::Image, String> {\n    // Renders show every finished part. Parts that only fed another")
    source = edit("cli", source,
                  "    let start = std::time::Instant::now();\n"
                  "    let img = render::render(sc, &all, || rl(start.elapsed().as_secs_f64()) * 1000.0);\n"
                  "    for path in &o.renders {",
                  "    let start = std::time::Instant::now();\n"
                  "    render::render(sc, &all, o.gpu, || rl(start.elapsed().as_secs_f64()) * 1000.0)\n"
                  "}\n\n"
                  "fn write_frame(img: render::Image, o: &Opts, k: usize, n: usize, fps: usize,\n"
                  "               written: &mut Vec<String>) -> Result<String, String> {\n"
                  "    for path in &o.renders {")
    source = edit("cli", source,
                  "    let mut render_stats = String::new();\n"
                  "    let mut k = 0;\n"
                  "    while k < n && !o.renders.is_empty() {\n"
                  "        render_stats = render_frame(&mut it, &src, o, k, n, fps, &mut written)?;\n"
                  "        k += 1;\n"
                  "    }",
                  "    let render_stats = frames::run(&mut it, &src, o, n, fps, &mut written)?;")
    return source


def patch_render(source: str) -> str:
    source = edit("render", source,
                  "use crate::export::shade;\n",
                  "use crate::export::shade;\n\nmod gpu;\npub use gpu::device;\n")
    source = edit("render", source,
                  "pub fn render<C: Fn() -> Real>(sc: &Scene, parts: &Vec<&Mesh>, clock: C) -> Image {\n    let rs = &sc.render;",
                  "pub fn render<C: Fn() -> Real>(sc: &Scene, parts: &Vec<&Mesh>, gpu: bool, clock: C) -> Result<Image, String> {\n"
                  "    let rs = &sc.render;\n"
                  "    // ROCm computes no alpha coverage: transparent frames use the CPU path.\n"
                  "    let gpu = gpu && !rs.transparent;")
    source = edit("render", source,
                  "        let (plo, phi) = m.bbox();\n        tex.push((plo.add(phi).mul(rl(0.5)), (phi.z - plo.z) * 0.5));",
                  "        let (plo, phi) = m.bbox();\n"
                  "        if gpu {\n"
                  "            gpu::check_bounds(plo, phi)?;\n"
                  "        }\n"
                  "        tex.push((plo.add(phi).mul(rl(0.5)), (phi.z - plo.z) * 0.5));")
    source = edit("render", source,
                  "    let ntris = tris.len();\n    let bvh = Bvh::build(tris, attrs);",
                  "    let ntris = tris.len();\n"
                  "    // ROCm traverses a single-precision BVH built in gpu.rs from the flat triangle list.\n"
                  "    let bvh = if gpu {\n"
                  "        Bvh { pairs: Vec::new(), quads: Vec::new(), root: (0, 0), tris, attrs }\n"
                  "    } else {\n"
                  "        Bvh::build(tris, attrs)\n"
                  "    };")
    source = edit("render", source,
                  "    let spp = if rs.spp < 1 { 1 } else { rs.spp };\n"
                  "    let threads = if rs.threads > 0 { rs.threads } else { 1 };",
                  "    let spp = if rs.spp < 1 { 1 } else { rs.spp };\n"
                  "    let exp = (2.0f64).powf(rs.exposure.get());\n"
                  "    // Bloom: auto turns on at night (a dark world with no sun).\n"
                  "    let bl = if rs.bloom >= rl(0.0) { rs.bloom } else if sc.world.sun_strength <= rl(0.0) && sc.world.horizon.max_comp() * sc.world.strength < rl(0.2) { rl(0.15) } else { rl(0.0) };\n"
                  "    if gpu {\n"
                  "        return gpu::render(&ctx, &cam, rs, [w, h, spp], exp, bl, nlights);\n"
                  "    }\n"
                  "    let threads = if rs.threads > 0 { rs.threads } else { 1 };")
    source = edit("render", source,
                  "    let t_dn = clock() - t_start;\n"
                  "    let exp = (2.0f64).powf(rs.exposure.get());\n"
                  "    // Bloom: auto turns on at night (a dark world with no sun).\n"
                  "    let bl = if rs.bloom >= rl(0.0) { rs.bloom } else if sc.world.sun_strength <= rl(0.0) && sc.world.horizon.max_comp() * sc.world.strength < rl(0.2) { rl(0.15) } else { rl(0.0) };\n",
                  "    let t_dn = clock() - t_start;\n")
    source = edit("render", source,
                  "    Image { w, h, rgb, a, stats }\n}",
                  '    Ok(Image { w, h, rgb, a, stats: cat!(stats, " backend=cpu") })\n}')
    return source


def rocm_arches() -> list[str]:
    raw = os.environ.get("BOB_ROCM_ARCH", "")
    if raw.strip():
        arches = [a for a in re.split(r"[,\s]+", raw.strip()) if a]
        if arches:
            return arches
    arches: list[str] = []
    if shutil.which("rocminfo"):
        out = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=60).stdout
        for token in re.findall(r"amdgcn-amd-amdhsa--([a-z0-9-]+)", out):
            if token.startswith("gfx") and "generic" not in token and token not in arches:
                arches.append(token)
    if not arches:
        raise ValueError('Cannot detect the ROCm GPU architecture. Set BOB_ROCM_ARCH, e.g. gfx1100 or "gfx1100 gfx1200".')
    return arches


def prepare(work: Path) -> None:
    # All edits apply to temporary Rust files. Bob's Rattle inputs and its
    # Bazel build, proofs and release binary are never modified.
    modules = {p.stem: p for p in (ROOT / "src").glob("*.rt")}
    modules["kernel"] = ROOT / "kernel/src/lib.rt"
    for name, path in modules.items():
        code = convert(name, path.read_text(encoding="utf-8"))
        if name == "main":
            code = "#![feature(portable_simd)]\n" + code
        if name == "cli":
            code = patch_cli(code)
        if name == "render":
            code = patch_render(code)
        (work / f"{name}.rs").write_text(code, encoding="utf-8")
    (work / "cli").symlink_to(HERE, target_is_directory=True)
    (work / "render").symlink_to(HERE, target_is_directory=True)


def main() -> None:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        sys.exit("Run this build on Linux x86-64 (on Windows, inside WSL).")
    for tool in ("rustc", "hipcc"):
        if not shutil.which(tool):
            sys.exit(f"Missing {tool}. See tools/rocm/README.md for prerequisites.")
    OUT.parent.mkdir(exist_ok=True)
    arches = rocm_arches()
    with tempfile.TemporaryDirectory(prefix="rocm-", dir=OUT.parent) as tmp:
        work = Path(tmp)
        prepare(work)
        subprocess.run(["hipcc", "-O3", "-funsafe-math-optimizations", "-fPIC", "-std=c++17",
                        *[f"--offload-arch={a}" for a in arches],
                        "-c", str(HERE / "bridge.hip"), "-o", str(work / "bridge.o")],
                       cwd=work, check=True)
        env = {**os.environ, "RUSTC_BOOTSTRAP": "1"}
        subprocess.run(["rustc", "--edition=2021", "-O", "-C", "strip=symbols",
                        "-C", "link-arg=bridge.o",
                        "-L", "native=/opt/rocm/lib", "-l", "dylib=amdhip64",
                        "main.rs", "-o", "bob-rocm"], cwd=work, check=True, env=env)
        (work / "bob-rocm").replace(OUT)
    print(f"Built {OUT} ({', '.join(arches)})")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"ROCm build failed: {error}")
