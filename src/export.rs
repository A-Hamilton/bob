// Exporters: STL, OBJ, glTF binary (with PBR materials, lights and camera)
// and PNG.

use crate::lang::*;
use crate::math::*;
use crate::mesh::*;

/// Render-ready triangle soup with crease-aware vertex normals.
pub struct Shaded {
    pub pos: Vec<V3>,
    pub nrm: Vec<V3>,
    pub idx: Vec<u32>,
}

pub fn shade(m: &Mesh) -> Shaded {
    let (vs, ts) = m.tri_mesh();
    let mut fnorm: Vec<V3> = Vec::with_capacity(ts.len());
    let mut farea: Vec<f64> = Vec::with_capacity(ts.len());
    for t in &ts {
        let a = vs[t[0] as usize];
        let b = vs[t[1] as usize];
        let c = vs[t[2] as usize];
        let n = b.sub(a).cross(c.sub(a));
        farea.push(n.len());
        fnorm.push(n.norm());
    }
    let mut out = Shaded { pos: Vec::with_capacity(ts.len() * 3), nrm: Vec::with_capacity(ts.len() * 3), idx: Vec::new() };
    if m.smooth <= 0.0 {
        let mut i = 0;
        while i < ts.len() {
            let t = ts[i];
            let mut k = 0;
            while k < 3 {
                out.pos.push(vs[t[k] as usize]);
                out.nrm.push(fnorm[i]);
                out.idx.push(out.idx.len() as u32);
                k += 1;
            }
            i += 1;
        }
        return out;
    }
    // Vertex -> incident triangles.
    let mut start = vec![0usize; vs.len() + 1];
    for t in &ts {
        start[t[0] as usize + 1] += 1;
        start[t[1] as usize + 1] += 1;
        start[t[2] as usize + 1] += 1;
    }
    let mut i = 0;
    while i < vs.len() {
        start[i + 1] += start[i];
        i += 1;
    }
    let mut fill = start.clone();
    let mut inc = vec![0usize; ts.len() * 3];
    let mut i = 0;
    while i < ts.len() {
        let mut k = 0;
        while k < 3 {
            let v = ts[i][k] as usize;
            inc[fill[v]] = i;
            fill[v] += 1;
            k += 1;
        }
        i += 1;
    }
    let cos_t = deg(m.smooth).cos();
    let mut i = 0;
    while i < ts.len() {
        let t = ts[i];
        let mut k = 0;
        while k < 3 {
            let v = t[k] as usize;
            let mut n = V3::zero();
            let mut j = start[v];
            while j < start[v + 1] {
                let f = inc[j];
                if fnorm[f].dot(fnorm[i]) >= cos_t {
                    n = n.add(fnorm[f].mul(farea[f]));
                }
                j += 1;
            }
            out.pos.push(vs[v]);
            out.nrm.push(n.norm());
            out.idx.push(out.idx.len() as u32);
            k += 1;
        }
        i += 1;
    }
    out
}

// ------------------------------------------------------------------ STL / OBJ

fn push_u32(b: &mut Vec<u8>, v: u32) {
    b.push((v & 255) as u8);
    b.push(((v >> 8) & 255) as u8);
    b.push(((v >> 16) & 255) as u8);
    b.push(((v >> 24) & 255) as u8);
}
fn push_u16(b: &mut Vec<u8>, v: u16) {
    b.push((v & 255) as u8);
    b.push((v >> 8) as u8);
}
fn push_f32(b: &mut Vec<u8>, v: f64) {
    push_u32(b, (v as f32).to_bits());
}

pub fn stl(parts: &Vec<&Mesh>) -> Vec<u8> {
    let mut tris: Vec<(V3, V3, V3)> = Vec::new();
    for m in parts {
        let (vs, ts) = m.tri_mesh();
        for t in ts {
            tris.push((vs[t[0] as usize], vs[t[1] as usize], vs[t[2] as usize]));
        }
    }
    let mut b: Vec<u8> = Vec::with_capacity(84 + tris.len() * 50);
    let header = b"bob binary stl";
    let mut i = 0;
    while i < 80 {
        b.push(if i < header.len() { header[i] } else { 0 });
        i += 1;
    }
    push_u32(&mut b, tris.len() as u32);
    for (a, bb, c) in tris {
        let n = bb.sub(a).cross(c.sub(a)).norm();
        push_f32(&mut b, n.x);
        push_f32(&mut b, n.y);
        push_f32(&mut b, n.z);
        for p in [a, bb, c] {
            push_f32(&mut b, p.x);
            push_f32(&mut b, p.y);
            push_f32(&mut b, p.z);
        }
        push_u16(&mut b, 0);
    }
    b
}

pub fn obj(parts: &Vec<(&str, &Mesh)>) -> Vec<u8> {
    let mut s = String::from("# bob\n");
    let mut base = 1usize;
    for (name, m) in parts {
        s.push_str(&format!("o {}\n", name));
        for p in &m.verts {
            s.push_str(&format!("v {} {} {}\n", p.x, p.y, p.z));
        }
        for f in &m.faces {
            s.push('f');
            for i in f {
                s.push_str(&format!(" {}", *i as usize + base));
            }
            s.push('\n');
        }
        base += m.verts.len();
    }
    s.into_bytes()
}

// ------------------------------------------------------------------ glTF

fn jf(v: f64) -> String {
    if v.is_finite() {
        let s = format!("{}", v);
        s
    } else {
        String::from("0")
    }
}

fn jstr(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        if c == '"' || c == '\\' {
            o.push('\\');
        }
        o.push(c);
    }
    o.push('"');
    o
}

/// glTF 2.0 binary, Y-up as the spec requires (our Z-up is rotated).
pub fn glb(parts: &Vec<(&str, &Mesh)>, scene: Option<&Scene>) -> Vec<u8> {
    let mut bin: Vec<u8> = Vec::new();
    let mut meshes = String::new();
    let mut accessors = String::new();
    let mut views = String::new();
    let mut materials = String::new();
    let mut nodes = String::new();
    let mut node_ids = String::new();
    let mut n_acc = 0;
    let mut n_view = 0;
    let mut pi = 0;
    let mut ext_used: Vec<&str> = Vec::new();
    for (name, m) in parts {
        let sh = shade(m);
        let (lo, hi) = (
            sh.pos.iter().fold(V3::splat(1e300), |a, p| a.min(yup(*p))),
            sh.pos.iter().fold(V3::splat(-1e300), |a, p| a.max(yup(*p))),
        );
        // Positions.
        let off_p = bin.len();
        for p in &sh.pos {
            let q = yup(*p);
            push_f32(&mut bin, q.x);
            push_f32(&mut bin, q.y);
            push_f32(&mut bin, q.z);
        }
        let len_p = bin.len() - off_p;
        let off_n = bin.len();
        for n in &sh.nrm {
            let q = yup(*n);
            push_f32(&mut bin, q.x);
            push_f32(&mut bin, q.y);
            push_f32(&mut bin, q.z);
        }
        let len_n = bin.len() - off_n;
        let off_i = bin.len();
        for i in &sh.idx {
            push_u32(&mut bin, *i);
        }
        let len_i = bin.len() - off_i;
        if !views.is_empty() {
            views.push(',');
        }
        views.push_str(&format!(
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}},{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}},{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34963}}",
            off_p, len_p, off_n, len_n, off_i, len_i
        ));
        if !accessors.is_empty() {
            accessors.push(',');
        }
        accessors.push_str(&format!(
            "{{\"bufferView\":{},\"componentType\":5126,\"count\":{},\"type\":\"VEC3\",\"min\":[{},{},{}],\"max\":[{},{},{}]}},{{\"bufferView\":{},\"componentType\":5126,\"count\":{},\"type\":\"VEC3\"}},{{\"bufferView\":{},\"componentType\":5125,\"count\":{},\"type\":\"SCALAR\"}}",
            n_view, sh.pos.len(), jf(lo.x), jf(lo.y), jf(lo.z), jf(hi.x), jf(hi.y), jf(hi.z),
            n_view + 1, sh.nrm.len(), n_view + 2, sh.idx.len()
        ));
        let mt = &m.mat;
        let mut ext = String::new();
        if mt.emission_strength != 1.0 && mt.emissive.max_comp() > 0.0 {
            ext.push_str(&format!("\"KHR_materials_emissive_strength\":{{\"emissiveStrength\":{}}}", jf(mt.emission_strength)));
            if !ext_used.contains(&"KHR_materials_emissive_strength") {
                ext_used.push("KHR_materials_emissive_strength");
            }
        }
        if mt.transmission > 0.0 {
            if !ext.is_empty() {
                ext.push(',');
            }
            ext.push_str(&format!("\"KHR_materials_transmission\":{{\"transmissionFactor\":{}}},\"KHR_materials_ior\":{{\"ior\":{}}}", jf(mt.transmission), jf(mt.ior)));
            if !ext_used.contains(&"KHR_materials_transmission") {
                ext_used.push("KHR_materials_transmission");
                ext_used.push("KHR_materials_ior");
            }
        }
        if mt.clearcoat > 0.0 {
            if !ext.is_empty() {
                ext.push(',');
            }
            ext.push_str(&format!("\"KHR_materials_clearcoat\":{{\"clearcoatFactor\":{},\"clearcoatRoughnessFactor\":0.05}}", jf(mt.clearcoat)));
            if !ext_used.contains(&"KHR_materials_clearcoat") {
                ext_used.push("KHR_materials_clearcoat");
            }
        }
        if mt.sheen > 0.0 {
            if !ext.is_empty() {
                ext.push(',');
            }
            ext.push_str(&format!("\"KHR_materials_sheen\":{{\"sheenColorFactor\":[{},{},{}],\"sheenRoughnessFactor\":0.5}}", jf(mt.sheen), jf(mt.sheen), jf(mt.sheen)));
            if !ext_used.contains(&"KHR_materials_sheen") {
                ext_used.push("KHR_materials_sheen");
            }
        }
        if !materials.is_empty() {
            materials.push(',');
        }
        materials.push_str(&format!(
            "{{\"name\":{},\"pbrMetallicRoughness\":{{\"baseColorFactor\":[{},{},{},{}],\"metallicFactor\":{},\"roughnessFactor\":{}}},\"emissiveFactor\":[{},{},{}]{}{}{}}}",
            jstr(&mt.name), jf(mt.color.x), jf(mt.color.y), jf(mt.color.z), jf(mt.alpha), jf(mt.metallic), jf(mt.roughness),
            jf(clamp(mt.emissive.x, 0.0, 1.0)), jf(clamp(mt.emissive.y, 0.0, 1.0)), jf(clamp(mt.emissive.z, 0.0, 1.0)),
            if mt.alpha < 1.0 { ",\"alphaMode\":\"BLEND\"" } else { "" },
            if ext.is_empty() { String::new() } else { format!(",\"extensions\":{{{}}}", ext) },
            if mt.shader.is_empty() { String::new() } else { format!(",\"extras\":{{\"bob_shader\":{}}}", jstr(&mt.shader)) }
        ));
        if !meshes.is_empty() {
            meshes.push(',');
        }
        meshes.push_str(&format!(
            "{{\"name\":{},\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{}}},\"indices\":{},\"material\":{}}}]}}",
            jstr(name), n_acc, n_acc + 1, n_acc + 2, pi
        ));
        if !nodes.is_empty() {
            nodes.push(',');
        }
        nodes.push_str(&format!("{{\"name\":{},\"mesh\":{}}}", jstr(name), pi));
        if !node_ids.is_empty() {
            node_ids.push(',');
        }
        node_ids.push_str(&format!("{}", pi));
        n_acc += 3;
        n_view += 3;
        pi += 1;
    }
    // Lights and camera.
    let mut lights_json = String::new();
    let mut cams = String::new();
    let mut node_count = pi;
    if let Some(sc) = scene {
        let mut li = 0;
        for l in &sc.lights {
            // Area lights have no glTF equivalent: a 90 degree spot that
            // radiates the same power into its hemisphere.
            let ty = match l.kind.as_str() {
                "sun" | "directional" => "directional",
                "spot" | "area" => "spot",
                _ => "point",
            };
            if !lights_json.is_empty() {
                lights_json.push(',');
            }
            // Units stay consistent with the sun (strength in W/m2 written
            // as-is): point and spot intensity is P / 4pi per steradian, so a
            // viewer with physically based lights keeps Bob's light balance.
            let area = l.kind == "area";
            let intensity = if ty == "directional" { l.power } else if area { l.power / (2.0 * PI) } else { l.power / (4.0 * PI) };
            let (inner, outer) = if area { (0.0, 1.5707) } else { (deg(l.angle * 0.5) * (1.0 - l.blend), fmin(deg(l.angle * 0.5), 1.5707)) };
            let spot = if ty == "spot" {
                format!(",\"spot\":{{\"innerConeAngle\":{},\"outerConeAngle\":{}}}", jf(inner), jf(outer))
            } else {
                String::new()
            };
            lights_json.push_str(&format!(
                "{{\"name\":\"{}_{}\",\"type\":\"{}\",\"color\":[{},{},{}],\"intensity\":{}{}}}",
                l.kind, li, ty, jf(l.color.x), jf(l.color.y), jf(l.color.z), jf(intensity), spot
            ));
            let q = quat_look(yup(l.dir));
            let p = yup(l.pos);
            nodes.push_str(&format!(
                ",{{\"name\":\"light_{}\",\"translation\":[{},{},{}],\"rotation\":[{},{},{},{}],\"extensions\":{{\"KHR_lights_punctual\":{{\"light\":{}}}}}}}",
                li, jf(p.x), jf(p.y), jf(p.z), jf(q[0]), jf(q[1]), jf(q[2]), jf(q[3]), li
            ));
            node_ids.push_str(&format!("{}{}", if node_ids.is_empty() { "" } else { "," }, node_count));
            node_count += 1;
            li += 1;
        }
        if !lights_json.is_empty() {
            ext_used.push("KHR_lights_punctual");
        }
        if sc.camera.set {
            let c = &sc.camera;
            cams = format!(
                "\"cameras\":[{{\"type\":\"perspective\",\"perspective\":{{\"yfov\":{},\"znear\":0.01,\"aspectRatio\":{}}}}}],",
                jf(deg(c.fov)),
                jf(sc.render.width as f64 / sc.render.height as f64)
            );
            let q = quat_look(yup(c.target.sub(c.pos).norm()));
            let p = yup(c.pos);
            nodes.push_str(&format!(
                ",{{\"name\":\"camera\",\"camera\":0,\"translation\":[{},{},{}],\"rotation\":[{},{},{},{}]}}",
                jf(p.x), jf(p.y), jf(p.z), jf(q[0]), jf(q[1]), jf(q[2]), jf(q[3])
            ));
            node_ids.push_str(&format!("{}{}", if node_ids.is_empty() { "" } else { "," }, node_count));
        }
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let mut ext_list = String::new();
    for e in &ext_used {
        if !ext_list.is_empty() {
            ext_list.push(',');
        }
        ext_list.push_str(&jstr(e));
    }
    let json = format!(
        "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"bob\"}},{}{}\"scene\":0,\"scenes\":[{{\"nodes\":[{}]}}],\"nodes\":[{}],\"meshes\":[{}],\"materials\":[{}],\"accessors\":[{}],\"bufferViews\":[{}],\"buffers\":[{{\"byteLength\":{}}}]{}}}",
        if ext_list.is_empty() { String::new() } else { format!("\"extensionsUsed\":[{}],", ext_list) },
        cams,
        node_ids, nodes, meshes, materials, accessors, views, bin.len(),
        if lights_json.is_empty() { String::new() } else { format!(",\"extensions\":{{\"KHR_lights_punctual\":{{\"lights\":[{}]}}}}", lights_json) }
    );
    let mut jb = json.into_bytes();
    while jb.len() % 4 != 0 {
        jb.push(b' ');
    }
    let total = 12 + 8 + jb.len() + 8 + bin.len();
    let mut out: Vec<u8> = Vec::with_capacity(total);
    push_u32(&mut out, 0x46546C67);
    push_u32(&mut out, 2);
    push_u32(&mut out, total as u32);
    push_u32(&mut out, jb.len() as u32);
    push_u32(&mut out, 0x4E4F534A);
    out.extend_from_slice(&jb);
    push_u32(&mut out, bin.len() as u32);
    push_u32(&mut out, 0x004E4942);
    out.extend_from_slice(&bin);
    out
}

fn yup(p: V3) -> V3 {
    v3(p.x, p.z, -p.y)
}

/// Quaternion (x, y, z, w) of a node looking along `d` with no roll
/// (glTF cameras and lights look down -Z with +Y up).
fn quat_look(d: V3) -> [f64; 4] {
    let f = d.norm();
    let mut r = f.cross(v3(0.0, 1.0, 0.0));
    if r.len() < 1e-6 {
        r = v3(1.0, 0.0, 0.0);
    }
    let r = r.norm();
    let u = r.cross(f);
    // Rotation matrix columns: X = r, Y = u, Z = -f.
    let (m00, m01, m02) = (r.x, u.x, -f.x);
    let (m10, m11, m12) = (r.y, u.y, -f.y);
    let (m20, m21, m22) = (r.z, u.z, -f.z);
    let tr = m00 + m11 + m22;
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s]
    };
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
}

// ------------------------------------------------------------------ PNG

fn crc_table() -> Vec<u32> {
    let mut t = Vec::with_capacity(256);
    let mut n = 0u32;
    while n < 256 {
        let mut c = n;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t.push(c);
        n += 1;
    }
    t
}

fn crc(t: &Vec<u32>, data: &[u8]) -> u32 {
    let mut c = 0xFFFFFFFFu32;
    for b in data {
        c = t[((c ^ (*b as u32)) & 255) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFFFFFF
}

fn push_be(b: &mut Vec<u8>, v: u32) {
    b.push((v >> 24) as u8);
    b.push(((v >> 16) & 255) as u8);
    b.push(((v >> 8) & 255) as u8);
    b.push((v & 255) as u8);
}

/// Minimal DEFLATE: fixed Huffman codes with greedy LZ77 over a hash chain.
struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    fn put(&mut self, bits: u32, count: u32) {
        self.acc |= (bits as u64) << self.n;
        self.n += count;
        while self.n >= 8 {
            self.out.push((self.acc & 255) as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    fn put_rev(&mut self, code: u32, len: u32) {
        let mut r = 0u32;
        let mut i = 0;
        while i < len {
            r = (r << 1) | ((code >> i) & 1);
            i += 1;
        }
        self.put(r, len);
    }
    fn flush(&mut self) {
        if self.n > 0 {
            self.out.push((self.acc & 255) as u8);
        }
        self.acc = 0;
        self.n = 0;
    }
}

fn lit(w: &mut BitWriter, v: u32) {
    if v < 144 {
        w.put_rev(0x30 + v, 8);
    } else if v < 256 {
        w.put_rev(0x190 + v - 144, 9);
    } else if v < 280 {
        w.put_rev(v - 256, 7);
    } else {
        w.put_rev(0xC0 + v - 280, 8);
    }
}

const LBASE: [u32; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u32; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u32; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DEXT: [u32; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

pub fn deflate(data: &[u8]) -> Vec<u8> {
    let mut w = BitWriter { out: Vec::with_capacity(data.len() / 4 + 64), acc: 0, n: 0 };
    w.put(1, 1); // final block
    w.put(1, 2); // fixed Huffman
    const HB: usize = 15;
    let mut head = vec![usize::MAX; 1 << HB];
    let mut prev = vec![usize::MAX; data.len()];
    let n = data.len();
    let mut i = 0;
    while i < n {
        let mut best_len = 0usize;
        let mut best_d = 0usize;
        if i + 3 <= n {
            let h = (((data[i] as usize) << 10) ^ ((data[i + 1] as usize) << 5) ^ (data[i + 2] as usize)) & ((1 << HB) - 1);
            let mut cand = head[h];
            let mut chain = 0;
            while cand != usize::MAX && chain < 32 && i - cand <= 32768 {
                let mut l = 0;
                let maxl = if n - i < 258 { n - i } else { 258 };
                while l < maxl && data[cand + l] == data[i + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                    best_d = i - cand;
                    if l == maxl {
                        break;
                    }
                }
                cand = prev[cand];
                chain += 1;
            }
            prev[i] = head[h];
            head[h] = i;
        }
        if best_len >= 3 {
            let mut li = 0;
            while li < 28 && LBASE[li + 1] <= best_len as u32 {
                li += 1;
            }
            lit(&mut w, 257 + li as u32);
            if LEXT[li] > 0 {
                w.put(best_len as u32 - LBASE[li], LEXT[li]);
            }
            let mut di = 0;
            while di < 29 && DBASE[di + 1] <= best_d as u32 {
                di += 1;
            }
            w.put_rev(di as u32, 5);
            if DEXT[di] > 0 {
                w.put(best_d as u32 - DBASE[di], DEXT[di]);
            }
            // Index the skipped positions.
            let mut k = i + 1;
            while k < i + best_len {
                if k + 3 <= n {
                    let h = (((data[k] as usize) << 10) ^ ((data[k + 1] as usize) << 5) ^ (data[k + 2] as usize)) & ((1 << HB) - 1);
                    prev[k] = head[h];
                    head[h] = k;
                }
                k += 1;
            }
            i += best_len;
        } else {
            lit(&mut w, data[i] as u32);
            i += 1;
        }
    }
    lit(&mut w, 256);
    w.flush();
    w.out
}

fn adler(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for x in data {
        a = (a + *x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

/// RGB or RGBA 8-bit PNG.
pub fn png(w: usize, h: usize, channels: usize, px: &Vec<u8>) -> Vec<u8> {
    let mut raw: Vec<u8> = Vec::with_capacity((w * channels + 1) * h);
    let stride = w * channels;
    let mut y = 0;
    while y < h {
        // Paeth filter is usually best for renders; use Sub for speed and size.
        raw.push(1);
        let row = &px[y * stride..(y + 1) * stride];
        let mut x = 0;
        while x < stride {
            let left = if x >= channels { row[x - channels] } else { 0 };
            raw.push(row[x].wrapping_sub(left));
            x += 1;
        }
        y += 1;
    }
    let mut z = vec![0x78, 0x01];
    z.extend_from_slice(&deflate(&raw));
    push_be(&mut z, adler(&raw));
    let t = crc_table();
    let mut out: Vec<u8> = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(b"IHDR");
    push_be(&mut ihdr, w as u32);
    push_be(&mut ihdr, h as u32);
    ihdr.push(8);
    ihdr.push(if channels == 4 { 6 } else { 2 });
    ihdr.push(0);
    ihdr.push(0);
    ihdr.push(0);
    for chunk in [ihdr, {
        let mut d = Vec::new();
        d.extend_from_slice(b"IDAT");
        d.extend_from_slice(&z);
        d
    }, b"IEND".to_vec()] {
        push_be(&mut out, (chunk.len() - 4) as u32);
        let c = crc(&t, &chunk);
        out.extend_from_slice(&chunk);
        push_be(&mut out, c);
    }
    out
}
