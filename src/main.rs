// Bob: a headless 3D modeling, lighting and rendering engine for AI agents.
// Written in Rattle's Rust dialect, so the Rattle compiler proves it
// memory-safe; it also builds with rustc.

mod csg;
mod export;
mod lang;
mod math;
mod mesh;
mod ops;
mod render;

use std::io::Read;

use lang::*;
use math::*;
use mesh::*;

const VERSION: &str = "0.1.0";

struct Opts {
    json: bool,
    outs: Vec<String>,
    renders: Vec<String>,
    scene: bool,
    spp: usize,
    size: (usize, usize),
    script: String,
    quiet: bool,
}

fn usage() -> String {
    String::from(
        "bob - headless 3D modeling + lighting/rendering engine for AI agents\n\
         usage:\n  bob eval [--json] [--out FILE.glb|.stl|.obj]... [--render FILE.png] [--scene] [--spp N] [--size WxH] [SCRIPT|-]\n  \
         bob render --out FILE.png [--spp N] [--size WxH] SCRIPT\n  bob inspect FILE.stl|FILE.obj\n  bob spec\n  bob version",
    )
}

fn parse_opts(args: &Vec<String>, start: usize) -> Result<Opts, String> {
    let mut o = Opts { json: false, outs: Vec::new(), renders: Vec::new(), scene: false, spp: 0, size: (0, 0), script: String::from("-"), quiet: false };
    let mut i = start;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: usize| -> Result<String, String> {
            if i + 1 < args.len() {
                Ok(args[i + 1].clone())
            } else {
                Err(format!("{} needs a value", args[i]))
            }
        };
        match a {
            "--json" => o.json = true,
            "--quiet" | "-q" => o.quiet = true,
            "--scene" => o.scene = true,
            "--strict" | "--no-strict" => {}
            "--out" | "-o" => {
                let v = next(i)?;
                if v.ends_with(".png") {
                    o.renders.push(v);
                } else {
                    o.outs.push(v);
                }
                i += 1;
            }
            "--render" => {
                o.renders.push(next(i)?);
                i += 1;
            }
            "--spp" => {
                o.spp = next(i)?.parse::<usize>().map_err(|_| String::from("--spp needs a number"))?;
                i += 1;
            }
            "--size" => {
                let v = next(i)?;
                let parts: Vec<&str> = v.split('x').collect();
                if parts.len() == 2 {
                    let w = parts[0].parse::<usize>().map_err(|_| String::from("bad --size"))?;
                    let h = parts[1].parse::<usize>().map_err(|_| String::from("bad --size"))?;
                    o.size = (w, h);
                } else {
                    let w = v.parse::<usize>().map_err(|_| String::from("bad --size"))?;
                    o.size = (w, w);
                }
                i += 1;
            }
            _ => {
                if a.starts_with("--") {
                    return Err(format!("unknown option {}", a));
                }
                o.script = String::from(a);
            }
        }
        i += 1;
    }
    Ok(o)
}

fn read_script(path: &str) -> Result<String, String> {
    if path == "-" {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).map_err(|e| format!("reading stdin: {}", e))?;
        Ok(s)
    } else {
        std::fs::read_to_string(path).map_err(|e| format!("reading {}: {}", path, e))
    }
}

fn jnum(v: f64) -> String {
    if v.is_finite() {
        format!("{}", v)
    } else {
        String::from("null")
    }
}

fn jstring(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\t' => o.push_str("\\t"),
            _ => o.push(c),
        }
    }
    o.push('"');
    o
}

fn part_json(name: &str, m: &Mesh) -> (String, String) {
    let r = report(m);
    let (lo, hi) = m.bbox();
    let json = format!(
        "{}:{{\"verts\":{},\"faces\":{},\"tris\":{},\"watertight\":{},\"boundary_edges\":{},\"non_manifold_edges\":{},\"components\":{},\"genus\":{},\"volume\":{},\"surface_area\":{},\"bbox_min\":[{},{},{}],\"bbox_max\":[{},{},{}],\"material\":{}}}",
        jstring(name), r.verts, r.faces, r.tris, r.watertight, r.boundary_edges, r.nonmanifold_edges, r.shells, r.genus,
        jnum(r.volume), jnum(r.area), jnum(lo.x), jnum(lo.y), jnum(lo.z), jnum(hi.x), jnum(hi.y), jnum(hi.z), jstring(&m.mat.name)
    );
    let text = format!(
        "- {}: V={} F={} WT={} NM={} B={} g={} vol={:.3} bbox=[{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}]",
        name, r.verts, r.faces, if r.watertight { "ok" } else { "NO" }, r.nonmanifold_edges, r.boundary_edges, r.genus,
        r.volume, lo.x, lo.y, lo.z, hi.x, hi.y, hi.z
    );
    (json, text)
}

fn write_file(path: &str, data: &Vec<u8>) -> Result<(), String> {
    std::fs::write(path, data).map_err(|e| format!("writing {}: {}", path, e))
}

fn cmd_eval(o: &Opts) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let src = read_script(&o.script)?;
    let mut it = Interp::new();
    let res = it.run(&src);
    let t_eval = t0.elapsed().as_secs_f64() * 1000.0;
    if let Err(e) = res {
        if o.json {
            println!("{{\"ok\":false,\"error\":{},\"elapsed_ms\":{}}}", jstring(&e), jnum(t_eval));
        } else {
            eprintln!("error: {}", e);
        }
        return Err(String::new());
    }
    let sc = &mut it.scene;
    if o.spp > 0 {
        sc.render.spp = o.spp;
    }
    if o.size.0 > 0 {
        sc.render.width = o.size.0;
        sc.render.height = o.size.1;
    }
    // Which parts to export.
    let mut chosen: Vec<(String, Mesh)> = Vec::new();
    if o.scene {
        for (n, m) in &sc.parts {
            chosen.push((n.clone(), m.clone()));
        }
    } else if !sc.last.is_empty() {
        if let Some(m) = sc.part(&sc.last) {
            chosen.push((sc.last.clone(), m.clone()));
        }
    }
    let mut written: Vec<String> = Vec::new();
    for path in &o.outs {
        let refs: Vec<(&str, &Mesh)> = chosen.iter().map(|(n, m)| (n.as_str(), m)).collect();
        let data = if path.ends_with(".stl") {
            export::stl(&refs.iter().map(|p| p.1).collect())
        } else if path.ends_with(".obj") {
            export::obj(&refs)
        } else if path.ends_with(".glb") {
            export::glb(&refs, Some(sc))
        } else {
            return Err(format!("unsupported output format: {}", path));
        };
        write_file(path, &data)?;
        written.push(path.clone());
    }
    let mut render_stats = String::new();
    for path in &o.renders {
        // Renders always show the whole scene.
        let all: Vec<&Mesh> = sc.parts.iter().map(|p| &p.1).collect();
        let img = render::render(sc, &all);
        write_file(path, &export::png(img.w, img.h, 3, &img.rgb))?;
        render_stats = img.stats.clone();
        written.push(path.clone());
    }
    let total = t0.elapsed().as_secs_f64() * 1000.0;
    if o.quiet {
        return Ok(());
    }
    let mut pj = String::new();
    let mut pt = String::new();
    for (n, m) in &sc.parts {
        let (j, t) = part_json(n, m);
        if !pj.is_empty() {
            pj.push(',');
        }
        pj.push_str(&j);
        pt.push_str(&t);
        pt.push('\n');
    }
    if o.json {
        let mut logs = String::new();
        for l in &sc.log {
            if !logs.is_empty() {
                logs.push(',');
            }
            logs.push_str(&jstring(l));
        }
        let mut wr = String::new();
        for w in &written {
            if !wr.is_empty() {
                wr.push(',');
            }
            wr.push_str(&jstring(w));
        }
        println!(
            "{{\"ok\":true,\"elapsed_ms\":{},\"eval_ms\":{},\"parts\":{{{}}},\"lights\":{},\"log\":[{}],\"written\":[{}],\"render\":{}}}",
            jnum(total), jnum(t_eval), pj, sc.lights.len(), logs, wr, jstring(&render_stats)
        );
    } else {
        print!("OK [{:.2}ms] parts={}\n{}", total, sc.parts.len(), pt);
        for l in &sc.log {
            println!("{}", l);
        }
        if !render_stats.is_empty() {
            println!("{}", render_stats);
        }
        for w in &written {
            println!("wrote {}", w);
        }
    }
    Ok(())
}

fn read_u32(b: &[u8], i: usize) -> u32 {
    (b[i] as u32) | ((b[i + 1] as u32) << 8) | ((b[i + 2] as u32) << 16) | ((b[i + 3] as u32) << 24)
}

/// The numbers among a line's words after the first.
fn line_nums(w: &Vec<&str>) -> Vec<f64> {
    let mut xs = Vec::new();
    for t in &w[1..] {
        if let Some(v) = parse_f64(t) {
            xs.push(v);
        }
    }
    xs
}

fn load_mesh(path: &str) -> Result<Mesh, String> {
    let data = std::fs::read(path).map_err(|e| format!("reading {}: {}", path, e))?;
    let mut m = Mesh::new();
    if path.ends_with(".stl") {
        if data.len() >= 84 && !data.starts_with(b"solid") || (data.len() >= 84 && 84 + 50 * read_u32(&data, 80) as usize == data.len()) {
            let n = read_u32(&data, 80) as usize;
            let mut i = 0;
            while i < n {
                let base = 84 + i * 50 + 12;
                let mut f = Vec::new();
                let mut k = 0;
                while k < 3 {
                    let o = base + k * 12;
                    let x = f32::from_bits(read_u32(&data, o)) as f64;
                    let y = f32::from_bits(read_u32(&data, o + 4)) as f64;
                    let z = f32::from_bits(read_u32(&data, o + 8)) as f64;
                    f.push(m.add_vert(v3(x, y, z)));
                    k += 1;
                }
                m.faces.push(f);
                i += 1;
            }
        } else {
            let text = String::from_utf8_lossy(&data).to_string();
            let mut f = Vec::new();
            for line in text.lines() {
                let w: Vec<&str> = line.split_whitespace().collect();
                if w.is_empty() {
                    continue;
                }
                if w[0].starts_with("vertex") {
                    let xs = line_nums(&w);
                    if xs.len() == 3 {
                        f.push(m.add_vert(v3(xs[0], xs[1], xs[2])));
                    }
                } else if w[0].starts_with("endloop") {
                    m.faces.push(f.clone());
                    f.clear();
                }
            }
        }
    } else if path.ends_with(".obj") {
        let text = String::from_utf8_lossy(&data).to_string();
        for line in text.lines() {
            let w: Vec<&str> = line.split_whitespace().collect();
            if w.len() < 2 {
                continue;
            }
            if w[0] == "v" {
                let xs = line_nums(&w);
                if xs.len() >= 3 {
                    m.add_vert(v3(xs[0], xs[1], xs[2]));
                }
            } else if w[0] == "f" {
                let mut f = Vec::new();
                for tok in &w[1..] {
                    let first = match tok.find('/') {
                        Some(p) => &tok[..p],
                        None => tok,
                    };
                    if let Ok(i) = first.parse::<i64>() {
                        let idx = if i < 0 { m.verts.len() as i64 + i } else { i - 1 };
                        f.push(idx as u32);
                    }
                }
                if f.len() >= 3 {
                    m.faces.push(f);
                }
            }
        }
    } else {
        return Err(format!("unsupported mesh format: {}", path));
    }
    let (lo, hi) = m.bbox();
    weld(&mut m, 1e-6 * fmax(1.0, hi.sub(lo).len()));
    Ok(m)
}

fn real_main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        println!("{}", usage());
        return Ok(());
    }
    match args[1].as_str() {
        "eval" => {
            let o = parse_opts(&args, 2)?;
            cmd_eval(&o)
        }
        "render" => {
            let o = parse_opts(&args, 2)?;
            if o.renders.is_empty() {
                return Err(String::from("render needs --out FILE.png"));
            }
            cmd_eval(&o)
        }
        "spec" => {
            println!("{}", SPEC);
            Ok(())
        }
        "version" | "--version" | "-V" => {
            println!("bob {}", VERSION);
            Ok(())
        }
        "inspect" => {
            if args.len() < 3 {
                return Err(String::from("inspect needs a file"));
            }
            let m = load_mesh(&args[2])?;
            let (_, t) = part_json(&args[2], &m);
            println!("{}", t);
            Ok(())
        }
        "help" | "--help" | "-h" => {
            println!("{}", usage());
            Ok(())
        }
        other => Err(format!("unknown command '{}'\n{}", other, usage())),
    }
}

fn main() {
    match real_main() {
        Ok(()) => {}
        Err(e) => {
            if !e.is_empty() {
                eprintln!("error: {}", e);
            }
            std::process::exit(1);
        }
    }
}
