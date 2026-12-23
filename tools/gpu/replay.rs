//! Renders scenes that Bob has already packed (BOB_GPU_SAVE=file), through the same bridge.rs, on a
//! machine that has a card and no Bob.   replay [--out DIR] [--against DIR] [--size WxH] [--spp N]
//! [--copies N] [--once] FILE...   One line for each scene; a scene that fails does not stop the next.
mod bridge;
use std::fs;

struct Scene {
    parts: Vec<Vec<u8>>,
    settings: [f32; 4],
    denoise: u32,
}
/// `Blob` and `Timings` of bridge.rs.
#[repr(C)]
struct Blob(*const u8, usize);
#[repr(C)]
struct Timings {
    ms: [f64; 3],
    name: [u8; 128],
}

fn word(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}
fn set(b: &mut [u8], i: usize, v: u32) {
    b[i..i + 4].copy_from_slice(&v.to_le_bytes());
}

fn read(path: &str) -> Result<Scene, String> {
    let b = fs::read(path).map_err(|e| e.to_string())?;
    let (mut parts, mut at) = (Vec::new(), 0);
    for _ in 0..10 {
        let n = u64::from_le_bytes(b.get(at..at + 8).ok_or("cut short")?.try_into().map_err(|_| "cut short")?) as usize;
        parts.push(b.get(at + 8..at + 8 + n).ok_or("cut short")?.to_vec());
        at += 8 + n;
    }
    let f = |k: usize| f32::from_bits(word(&b, at + k * 4));
    Ok(Scene { settings: [f(0), f(1), f(2), f(3)], denoise: word(&b, at + 16), parts })
}

/// Rows of copies of everything in the scene, for a tree and a frame of a real size.
fn copies(s: &mut Scene, n: u32) {
    let moved: Vec<_> = s.parts[1].chunks_exact(16).map(|c| [0, 4, 8].map(|k| f32::from_bits(word(c, k)))).collect();
    let span = |k: usize| moved.iter().fold((f32::MAX, f32::MIN), |a, p| (a.0.min(p[k]), a.1.max(p[k])));
    let (dx, dy) = ((span(0).1 - span(0).0) * 1.1, (span(1).1 - span(1).0) * 1.1);
    let (corners, attrs, hair) = (std::mem::take(&mut s.parts[1]), s.parts[2].clone(), std::mem::take(&mut s.parts[9]));
    let shift = |c: &mut Vec<u8>, x: f32, y: f32| {
        for (i, by) in [(0, x * dx), (4, y * dy)] {
            let v = f32::from_bits(word(c, i)) + by;
            set(c, i, v.to_bits());
        }
    };
    for i in 0..n * n {
        let (x, y) = ((i % n) as f32 - (n / 2) as f32, (i / n) as f32);
        for c in corners.chunks_exact(16) {
            let mut c = c.to_vec();
            shift(&mut c, x, y);
            s.parts[1].extend(c);
        }
        for c in hair.chunks_exact(48) {
            let mut c = c.to_vec();
            shift(&mut c, x, y);
            s.parts[9].extend(c);
        }
        if i > 0 {
            s.parts[2].extend(&attrs);
        }
    }
    let count = (s.parts[1].len() / 48) as u32;
    set(&mut s.parts[0], 108, count);
}

fn render(s: &Scene) -> Result<(Vec<u8>, Timings), String> {
    let (w, h) = (word(&s.parts[0], 80) as usize, word(&s.parts[0], 84) as usize);
    let blobs: Vec<Blob> = s.parts.iter().map(|p| Blob(p.as_ptr(), p.len())).collect();
    let mut picture = vec![0u8; w * h * 4];
    let mut t = Timings { ms: [0.0; 3], name: [0; 128] };
    let mut error = vec![0u8; 16384];
    // SAFETY: the buffers and their order are those a Bob with this bridge wrote.
    let code = unsafe {
        bridge::bob_render(std::ptr::null(), blobs.as_ptr().cast(), s.settings.as_ptr(), s.denoise, picture.as_mut_ptr(),
            (&mut t as *mut Timings).cast(), error.as_mut_ptr(), error.len())
    };
    if code == 0 { Ok((picture, t)) } else { Err(String::from_utf8_lossy(&error).trim_end_matches('\0').to_owned()) }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut out, mut against, mut size, mut spp, mut n, mut once, mut files) = (None, None, None, None, 1, false, Vec::new());
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => out = args.next(),
            "--against" => against = args.next(),
            "--size" => size = args.next().and_then(|s| { let (w, h) = s.split_once('x')?; Some((w.parse().ok()?, h.parse().ok()?)) }),
            "--spp" => spp = args.next().and_then(|s| s.parse().ok()),
            "--copies" => n = args.next().and_then(|s| s.parse().ok()).unwrap_or(1),
            "--once" => once = true,
            _ => files.push(a),
        }
    }
    print!("{}", bridge::devices());
    let mut bad = 0;
    for file in files {
        let name = file.rsplit('/').next().unwrap_or(&file).trim_end_matches(".scene").to_owned();
        let line = read(&file).and_then(|mut s| {
            if let Some((w, h)) = size {
                let old = word(&s.parts[0], 84);
                set(&mut s.parts[0], 80, w);
                set(&mut s.parts[0], 84, h);
                // The angle of one pixel, by which patterns are filtered.
                let angle = f32::from_bits(word(&s.parts[0], 72)) * old as f32 / h as f32;
                set(&mut s.parts[0], 72, angle.to_bits());
            }
            if let Some(n) = spp {
                set(&mut s.parts[0], 88, n);
            }
            if n > 1 {
                copies(&mut s, n);
            }
            let (picture, t) = render(&s)?;
            let mut notes = String::new();
            if !once && render(&s)?.0 != picture {
                bad += 1;
                notes += " FAIL: two runs differ";
            }
            if let Some(dir) = &out {
                fs::write(format!("{dir}/{name}.rgba"), &picture).map_err(|e| e.to_string())?;
            }
            if let Some(dir) = &against {
                let other = fs::read(format!("{dir}/{name}.rgba")).map_err(|e| format!("no reference: {e}"))?;
                let (mut sum, mut squares, mut most, mut far) = (0u64, 0u64, 0, 0u64);
                for (a, b) in picture.iter().zip(&other) {
                    let d = u64::from(a.abs_diff(*b));
                    sum += d;
                    squares += d * d;
                    most = most.max(d);
                    far += u64::from(d > 8);
                }
                let n = picture.len() as f64 * 0.75;
                let db = if squares == 0 { 99.0 } else { 10.0 * (65025.0 * n / squares as f64).log10() };
                // A path that takes another turn after a last digit makes a few pixels differ, not the picture.
                let ok = other.len() == picture.len() && db >= 38.0;
                bad += i32::from(!ok);
                notes += &format!(" | differs by {:.3} of 255 on average, {db:.1} dB, most {most}, {:.2}% by more than 8{}",
                    sum as f64 / n, 100.0 * far as f64 / n, if ok { "" } else { " FAIL" });
            }
            let mean = |k: usize| picture.iter().skip(k).step_by(4).map(|&v| f64::from(v)).sum::<f64>() * 4.0 / picture.len() as f64;
            let c = &s.parts[0];
            Ok(format!("{}x{} {} spp {} triangles {} pieces of fur, load {:.1} trace {:.1} finish {:.1} ms, mean {:.1} {:.1} {:.1}{notes}", word(c, 80), word(c, 84),
                word(c, 88), word(c, 108), s.parts[9].len() / 48, t.ms[0], t.ms[1], t.ms[2], mean(0), mean(1), mean(2)))
        });
        match line {
            Ok(l) => println!("{name}: {l}"),
            Err(e) => {
                bad += 1;
                println!("{name}: FAIL: {e}");
            }
        }
    }
    println!("{}", if bad == 0 { "ALL PASSED".to_owned() } else { format!("{bad} FAILED") });
    std::process::exit(bad.min(1));
}
