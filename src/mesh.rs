// Polygon meshes, primitives and mesh diagnostics.

use crate::math::*;

#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    pub color: V3,
    pub alpha: f64,
    pub metallic: f64,
    pub roughness: f64,
    pub emissive: V3,
    pub emission_strength: f64,
    pub transmission: f64,
    pub ior: f64,
    pub clearcoat: f64,
    pub sheen: f64,
    /// Procedural shader: "" | checker | noise | marble | wood | gradient | brick | voronoi | wave | stripes
    pub shader: String,
    pub color2: V3,
    pub shader_scale: f64,
    /// Bump strength from the procedural pattern.
    pub bump: f64,
}

impl Material {
    pub fn default_mat() -> Material {
        Material {
            name: String::from("default"),
            color: v3(0.8, 0.8, 0.8),
            alpha: 1.0,
            metallic: 0.0,
            roughness: 0.5,
            emissive: V3::zero(),
            emission_strength: 1.0,
            transmission: 0.0,
            ior: 1.45,
            clearcoat: 0.0,
            sheen: 0.0,
            shader: String::new(),
            color2: v3(0.1, 0.1, 0.1),
            shader_scale: 4.0,
            bump: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Mesh {
    pub verts: Vec<V3>,
    pub faces: Vec<Vec<u32>>,
    pub mat: Material,
    /// Smooth-shading crease angle in degrees, 0 = flat.
    pub smooth: f64,
}

impl Mesh {
    pub fn new() -> Mesh {
        Mesh { verts: Vec::new(), faces: Vec::new(), mat: Material::default_mat(), smooth: 0.0 }
    }

    pub fn add_vert(&mut self, p: V3) -> u32 {
        self.verts.push(p);
        (self.verts.len() - 1) as u32
    }

    pub fn append(&mut self, o: &Mesh) {
        let base = self.verts.len() as u32;
        for p in &o.verts {
            self.verts.push(*p);
        }
        for f in &o.faces {
            let mut nf = Vec::with_capacity(f.len());
            for i in f {
                nf.push(*i + base);
            }
            self.faces.push(nf);
        }
    }

    pub fn transform(&mut self, m: &Mat) {
        let mut i = 0;
        while i < self.verts.len() {
            self.verts[i] = m.point(self.verts[i]);
            i += 1;
        }
        if m.det() < 0.0 {
            for f in self.faces.iter_mut() {
                f.reverse();
            }
        }
    }

    pub fn transformed(&self, m: &Mat) -> Mesh {
        let mut c = self.clone();
        c.transform(m);
        c
    }

    pub fn bbox(&self) -> (V3, V3) {
        let mut lo = V3::splat(1e300);
        let mut hi = V3::splat(-1e300);
        for p in &self.verts {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        if self.verts.is_empty() {
            (V3::zero(), V3::zero())
        } else {
            (lo, hi)
        }
    }

    pub fn face_normal(&self, f: &Vec<u32>) -> V3 {
        // Newell's method.
        let mut n = V3::zero();
        let k = f.len();
        let mut i = 0;
        while i < k {
            let a = self.verts[f[i] as usize];
            let b = self.verts[f[(i + 1) % k] as usize];
            n.x += (a.y - b.y) * (a.z + b.z);
            n.y += (a.z - b.z) * (a.x + b.x);
            n.z += (a.x - b.x) * (a.y + b.y);
            i += 1;
        }
        n.norm()
    }

    /// Triangulates every face. Convex faces with collinear (T-junction)
    /// vertices are fanned from an added centroid so no triangle is degenerate.
    pub fn tri_mesh(&self) -> (Vec<V3>, Vec<[u32; 3]>) {
        let mut verts = self.verts.clone();
        let mut out = Vec::new();
        for f in &self.faces {
            if f.len() < 3 {
                continue;
            }
            if f.len() == 3 {
                out.push([f[0], f[1], f[2]]);
                continue;
            }
            let (convex, collinear) = convexity(self, f);
            if convex && !collinear {
                let mut i = 1;
                while i + 1 < f.len() {
                    out.push([f[0], f[i], f[i + 1]]);
                    i += 1;
                }
            } else if convex {
                let mut c = V3::zero();
                for i in f {
                    c = c.add(self.verts[*i as usize]);
                }
                c = c.mul(1.0 / (f.len() as f64));
                verts.push(c);
                let ci = (verts.len() - 1) as u32;
                let k = f.len();
                let mut i = 0;
                while i < k {
                    out.push([ci, f[i], f[(i + 1) % k]]);
                    i += 1;
                }
            } else {
                ear_clip(self, f, &mut out);
            }
        }
        (verts, out)
    }

    pub fn triangles(&self) -> Vec<[u32; 3]> {
        self.tri_mesh().1
    }

    pub fn volume(&self) -> f64 {
        let mut v = 0.0;
        let (vs, ts) = self.tri_mesh();
        for t in ts {
            let a = vs[t[0] as usize];
            let b = vs[t[1] as usize];
            let c = vs[t[2] as usize];
            v += a.dot(b.cross(c));
        }
        v / 6.0
    }

    pub fn area(&self) -> f64 {
        let mut s = 0.0;
        let (vs, ts) = self.tri_mesh();
        for t in ts {
            let a = vs[t[0] as usize];
            let b = vs[t[1] as usize];
            let c = vs[t[2] as usize];
            s += b.sub(a).cross(c.sub(a)).len() * 0.5;
        }
        s
    }
}

pub fn face_is_convex(m: &Mesh, f: &Vec<u32>) -> bool {
    convexity(m, f).0
}

/// (convex, has collinear vertices)
fn convexity(m: &Mesh, f: &Vec<u32>) -> (bool, bool) {
    let n = m.face_normal(f);
    let k = f.len();
    let mut collinear = false;
    let mut i = 0;
    while i < k {
        let a = m.verts[f[i] as usize];
        let b = m.verts[f[(i + 1) % k] as usize];
        let c = m.verts[f[(i + 2) % k] as usize];
        let e1 = b.sub(a);
        let e2 = c.sub(b);
        let cr = e1.cross(e2).dot(n);
        let scale = e1.len() * e2.len();
        if cr < -1e-9 * scale {
            return (false, collinear);
        }
        if cr <= 1e-9 * scale {
            collinear = true;
        }
        i += 1;
    }
    (true, collinear)
}

fn ear_clip(m: &Mesh, f: &Vec<u32>, out: &mut Vec<[u32; 3]>) {
    let n = m.face_normal(f);
    let mut idx: Vec<u32> = f.clone();
    let mut guard = 0;
    while idx.len() > 3 && guard < 10000 {
        guard += 1;
        let k = idx.len();
        let mut found = false;
        let mut i = 0;
        while i < k {
            let ia = idx[(i + k - 1) % k];
            let ib = idx[i];
            let ic = idx[(i + 1) % k];
            let a = m.verts[ia as usize];
            let b = m.verts[ib as usize];
            let c = m.verts[ic as usize];
            if b.sub(a).cross(c.sub(b)).dot(n) > 1e-14 {
                let mut inside = false;
                let mut j = 0;
                while j < k {
                    let q = idx[j];
                    if q != ia && q != ib && q != ic {
                        let p = m.verts[q as usize];
                        if point_in_tri(p, a, b, c, n) {
                            inside = true;
                            break;
                        }
                    }
                    j += 1;
                }
                if !inside {
                    out.push([ia, ib, ic]);
                    idx.remove(i);
                    found = true;
                    break;
                }
            }
            i += 1;
        }
        if !found {
            // Degenerate: fall back to a fan.
            let mut j = 1;
            while j + 1 < idx.len() {
                out.push([idx[0], idx[j], idx[j + 1]]);
                j += 1;
            }
            return;
        }
    }
    if idx.len() == 3 {
        out.push([idx[0], idx[1], idx[2]]);
    }
}

fn point_in_tri(p: V3, a: V3, b: V3, c: V3, n: V3) -> bool {
    let e0 = b.sub(a).cross(p.sub(a)).dot(n);
    let e1 = c.sub(b).cross(p.sub(b)).dot(n);
    let e2 = a.sub(c).cross(p.sub(c)).dot(n);
    e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0
}

// ---------------------------------------------------------------- primitives

pub fn make_box(sx: f64, sy: f64, sz: f64) -> Mesh {
    let mut m = Mesh::new();
    let (hx, hy, hz) = (sx * 0.5, sy * 0.5, sz * 0.5);
    let mut i = 0;
    while i < 8 {
        let x = if i & 1 != 0 { hx } else { -hx };
        let y = if i & 2 != 0 { hy } else { -hy };
        let z = if i & 4 != 0 { hz } else { -hz };
        m.add_vert(v3(x, y, z));
        i += 1;
    }
    m.faces.push(vec![0, 2, 3, 1]); // -z
    m.faces.push(vec![4, 5, 7, 6]); // +z
    m.faces.push(vec![0, 1, 5, 4]); // -y
    m.faces.push(vec![2, 6, 7, 3]); // +y
    m.faces.push(vec![0, 4, 6, 2]); // -x
    m.faces.push(vec![1, 3, 7, 5]); // +x
    m
}

/// Surface of revolution around Z from a profile of (r, z) points, bottom to top.
/// Points with r == 0 become poles. Returns a closed mesh when the profile starts
/// and ends on the axis, otherwise caps both ends with flat discs.
pub fn revolve(profile: &Vec<(f64, f64)>, segs: usize, phase: f64) -> Mesh {
    let mut m = Mesh::new();
    let n = profile.len();
    if n < 2 || segs < 3 {
        return m;
    }
    let mut ring_start: Vec<i64> = Vec::new();
    let mut i = 0;
    while i < n {
        let (r, z) = profile[i];
        if r.abs() < 1e-12 {
            let id = m.add_vert(v3(0.0, 0.0, z));
            ring_start.push(-(id as i64) - 1);
        } else {
            let base = m.verts.len() as i64;
            let mut j = 0;
            while j < segs {
                let a = phase + 2.0 * PI * (j as f64) / (segs as f64);
                m.add_vert(v3(r * a.cos(), r * a.sin(), z));
                j += 1;
            }
            ring_start.push(base);
        }
        i += 1;
    }
    let mut i = 0;
    while i + 1 < n {
        let a = ring_start[i];
        let b = ring_start[i + 1];
        let mut j = 0;
        while j < segs {
            let jn = (j + 1) % segs;
            if a < 0 && b < 0 {
                break;
            } else if a < 0 {
                let p = (-a - 1) as u32;
                m.faces.push(vec![p, (b + jn as i64) as u32, (b + j as i64) as u32]);
            } else if b < 0 {
                let p = (-b - 1) as u32;
                m.faces.push(vec![(a + j as i64) as u32, (a + jn as i64) as u32, p]);
            } else {
                m.faces.push(vec![
                    (a + j as i64) as u32,
                    (a + jn as i64) as u32,
                    (b + jn as i64) as u32,
                    (b + j as i64) as u32,
                ]);
            }
            j += 1;
        }
        i += 1;
    }
    // Caps.
    let first = ring_start[0];
    if first >= 0 {
        let mut f = Vec::new();
        let mut j = segs;
        while j > 0 {
            j -= 1;
            f.push((first + j as i64) as u32);
        }
        m.faces.push(f);
    }
    let last = ring_start[n - 1];
    if last >= 0 {
        let mut f = Vec::new();
        let mut j = 0;
        while j < segs {
            f.push((last + j as i64) as u32);
            j += 1;
        }
        m.faces.push(f);
    }
    // Orientation: make the volume positive.
    if m.volume() < 0.0 {
        for f in m.faces.iter_mut() {
            f.reverse();
        }
    }
    m
}

pub fn make_cyl(r: f64, h: f64, segs: usize) -> Mesh {
    revolve(&vec![(r, -h * 0.5), (r, h * 0.5)], segs, 0.0)
}

pub fn make_cone(r0: f64, r1: f64, h: f64, segs: usize) -> Mesh {
    revolve(&vec![(r0, -h * 0.5), (r1, h * 0.5)], segs, 0.0)
}

pub fn make_pipe(ro: f64, ri: f64, h: f64, segs: usize) -> Mesh {
    let mut m = Mesh::new();
    let hz = h * 0.5;
    let mut j = 0;
    while j < segs {
        let a = 2.0 * PI * (j as f64) / (segs as f64);
        let (c, s) = (a.cos(), a.sin());
        m.add_vert(v3(ro * c, ro * s, -hz));
        m.add_vert(v3(ro * c, ro * s, hz));
        m.add_vert(v3(ri * c, ri * s, -hz));
        m.add_vert(v3(ri * c, ri * s, hz));
        j += 1;
    }
    let mut j = 0;
    while j < segs {
        let a = (j * 4) as u32;
        let b = (((j + 1) % segs) * 4) as u32;
        m.faces.push(vec![a, b, b + 1, a + 1]); // outer
        m.faces.push(vec![a + 2, a + 3, b + 3, b + 2]); // inner
        m.faces.push(vec![a + 1, b + 1, b + 3, a + 3]); // top
        m.faces.push(vec![a, a + 2, b + 2, b]); // bottom
        j += 1;
    }
    m
}

pub fn make_sphere(r: f64, segs: usize, rings: usize) -> Mesh {
    let mut prof = Vec::new();
    let mut i = 0;
    while i <= rings {
        let t = -PI * 0.5 + PI * (i as f64) / (rings as f64);
        let rr = if i == 0 || i == rings { 0.0 } else { r * t.cos() };
        prof.push((rr, r * t.sin()));
        i += 1;
    }
    revolve(&prof, segs, 0.0)
}

pub fn make_torus(big_r: f64, r: f64, segs: usize, rings: usize) -> Mesh {
    let mut m = Mesh::new();
    let mut i = 0;
    while i < segs {
        let u = 2.0 * PI * (i as f64) / (segs as f64);
        let mut j = 0;
        while j < rings {
            let v = 2.0 * PI * (j as f64) / (rings as f64);
            let rr = big_r + r * v.cos();
            m.add_vert(v3(rr * u.cos(), rr * u.sin(), r * v.sin()));
            j += 1;
        }
        i += 1;
    }
    let mut i = 0;
    while i < segs {
        let mut j = 0;
        while j < rings {
            let a = (i * rings + j) as u32;
            let b = (((i + 1) % segs) * rings + j) as u32;
            let c = (((i + 1) % segs) * rings + (j + 1) % rings) as u32;
            let d = (i * rings + (j + 1) % rings) as u32;
            m.faces.push(vec![a, b, c, d]);
            j += 1;
        }
        i += 1;
    }
    if m.volume() < 0.0 {
        for f in m.faces.iter_mut() {
            f.reverse();
        }
    }
    m
}

pub fn make_icosphere(r: f64, subdiv: usize) -> Mesh {
    let t = (1.0 + 5.0f64.sqrt()) / 2.0;
    let mut verts = vec![
        v3(-1.0, t, 0.0), v3(1.0, t, 0.0), v3(-1.0, -t, 0.0), v3(1.0, -t, 0.0),
        v3(0.0, -1.0, t), v3(0.0, 1.0, t), v3(0.0, -1.0, -t), v3(0.0, 1.0, -t),
        v3(t, 0.0, -1.0), v3(t, 0.0, 1.0), v3(-t, 0.0, -1.0), v3(-t, 0.0, 1.0),
    ];
    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    let mut s = 0;
    while s < subdiv {
        let mut cache: Vec<(u32, u32, u32)> = Vec::new();
        let mut nt = Vec::new();
        for tri in &tris {
            let mut mids = [0u32; 3];
            let mut e = 0;
            while e < 3 {
                let a = tri[e];
                let b = tri[(e + 1) % 3];
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                let mut found = u32::MAX;
                for c in &cache {
                    if c.0 == lo && c.1 == hi {
                        found = c.2;
                        break;
                    }
                }
                if found == u32::MAX {
                    let p = verts[lo as usize].add(verts[hi as usize]).mul(0.5);
                    verts.push(p);
                    found = (verts.len() - 1) as u32;
                    cache.push((lo, hi, found));
                }
                mids[e] = found;
                e += 1;
            }
            nt.push([tri[0], mids[0], mids[2]]);
            nt.push([tri[1], mids[1], mids[0]]);
            nt.push([tri[2], mids[2], mids[1]]);
            nt.push([mids[0], mids[1], mids[2]]);
        }
        tris = nt;
        s += 1;
    }
    let mut m = Mesh::new();
    for p in &verts {
        m.add_vert(p.norm().mul(r));
    }
    for tri in &tris {
        m.faces.push(vec![tri[0], tri[1], tri[2]]);
    }
    m
}

/// Prism from a 2D polygon (counter-clockwise), between z0 and z1.
pub fn extrude2d(pts: &Vec<(f64, f64)>, z0: f64, z1: f64) -> Mesh {
    let mut m = Mesh::new();
    let n = pts.len();
    let mut area = 0.0;
    let mut i = 0;
    while i < n {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % n];
        area += x0 * y1 - x1 * y0;
        i += 1;
    }
    let ccw = area > 0.0;
    let mut i = 0;
    while i < n {
        let (x, y) = if ccw { pts[i] } else { pts[n - 1 - i] };
        m.add_vert(v3(x, y, z0));
        m.add_vert(v3(x, y, z1));
        i += 1;
    }
    let mut bottom = Vec::new();
    let mut top = Vec::new();
    let mut i = 0;
    while i < n {
        bottom.push(((n - 1 - i) * 2) as u32);
        top.push((i * 2 + 1) as u32);
        let a = (i * 2) as u32;
        let b = (((i + 1) % n) * 2) as u32;
        m.faces.push(vec![a, b, b + 1, a + 1]);
        i += 1;
    }
    m.faces.push(bottom);
    m.faces.push(top);
    m
}

/// Circular tube along a polyline path.
pub fn tube(path: &Vec<V3>, r: f64, segs: usize, closed: bool) -> Mesh {
    let mut m = Mesh::new();
    let n = path.len();
    if n < 2 {
        return m;
    }
    let mut prev_u = perp(path[1].sub(path[0]).norm());
    let mut i = 0;
    while i < n {
        let t = if closed {
            path[(i + 1) % n].sub(path[(i + n - 1) % n]).norm()
        } else if i == 0 {
            path[1].sub(path[0]).norm()
        } else if i == n - 1 {
            path[n - 1].sub(path[n - 2]).norm()
        } else {
            path[i + 1].sub(path[i - 1]).norm()
        };
        // Parallel transport of the frame.
        let u = prev_u.sub(t.mul(prev_u.dot(t))).norm();
        let w = t.cross(u);
        prev_u = u;
        let mut j = 0;
        while j < segs {
            let a = 2.0 * PI * (j as f64) / (segs as f64);
            m.add_vert(path[i].add(u.mul(r * a.cos())).add(w.mul(r * a.sin())));
            j += 1;
        }
        i += 1;
    }
    let rings = if closed { n } else { n - 1 };
    let mut i = 0;
    while i < rings {
        let a = i * segs;
        let b = ((i + 1) % n) * segs;
        let mut j = 0;
        while j < segs {
            let jn = (j + 1) % segs;
            m.faces.push(vec![(a + j) as u32, (a + jn) as u32, (b + jn) as u32, (b + j) as u32]);
            j += 1;
        }
        i += 1;
    }
    if !closed {
        let mut f0 = Vec::new();
        let mut f1 = Vec::new();
        let mut j = 0;
        while j < segs {
            f0.push((segs - 1 - j) as u32);
            f1.push(((n - 1) * segs + j) as u32);
            j += 1;
        }
        m.faces.push(f0);
        m.faces.push(f1);
    }
    if m.volume() < 0.0 {
        for f in m.faces.iter_mut() {
            f.reverse();
        }
    }
    m
}

// ------------------------------------------------------------- diagnostics

/// Spatial hash of points.
pub struct PGrid {
    pub h: f64,
    keys: Vec<(i64, i64, i64)>,
    slot: Vec<u32>,
    buckets: Vec<Vec<u32>>,
    mask: usize,
}

impl PGrid {
    pub fn new(h: f64) -> PGrid {
        PGrid::with_capacity(h, 64)
    }
    pub fn with_capacity(h: f64, n: usize) -> PGrid {
        let mut cap = 64;
        while cap < n * 2 {
            cap *= 2;
        }
        PGrid { h: if h > 0.0 { h } else { 1.0 }, keys: Vec::new(), slot: vec![u32::MAX; cap], buckets: Vec::new(), mask: cap - 1 }
    }
    pub fn key(&self, p: V3) -> (i64, i64, i64) {
        ((p.x / self.h).floor() as i64, (p.y / self.h).floor() as i64, (p.z / self.h).floor() as i64)
    }
    fn hash(k: (i64, i64, i64)) -> usize {
        let mut h = (k.0 as u64).wrapping_mul(0x9E3779B97F4A7C15);
        h ^= (k.1 as u64).wrapping_mul(0xC2B2AE3D27D4EB4F);
        h ^= (k.2 as u64).wrapping_mul(0x165667B19E3779F9);
        h ^= h >> 29;
        h as usize
    }
    fn find(&self, k: (i64, i64, i64)) -> usize {
        let mut i = PGrid::hash(k) & self.mask;
        loop {
            let s = self.slot[i];
            if s == u32::MAX || self.keys[s as usize] == k {
                return i;
            }
            i = (i + 1) & self.mask;
        }
    }
    pub fn get(&self, k: (i64, i64, i64)) -> Option<&Vec<u32>> {
        let s = self.slot[self.find(k)];
        if s == u32::MAX { None } else { Some(&self.buckets[s as usize]) }
    }
    pub fn insert(&mut self, p: V3, id: u32) {
        let k = self.key(p);
        let i = self.find(k);
        let s = self.slot[i];
        if s != u32::MAX {
            self.buckets[s as usize].push(id);
            return;
        }
        self.slot[i] = self.keys.len() as u32;
        self.keys.push(k);
        self.buckets.push(vec![id]);
        if self.keys.len() * 2 > self.slot.len() {
            let cap = self.slot.len() * 2;
            self.slot = vec![u32::MAX; cap];
            self.mask = cap - 1;
            let mut j = 0;
            while j < self.keys.len() {
                let pos = self.find(self.keys[j]);
                self.slot[pos] = j as u32;
                j += 1;
            }
        }
    }
}

/// Merge coincident vertices (within eps) and drop degenerate faces.
pub fn weld(m: &mut Mesh, eps: f64) {
    let n = m.verts.len();
    let mut grid = PGrid::with_capacity(eps * 4.0, n);
    let mut remap: Vec<u32> = vec![u32::MAX; n];
    let mut newv: Vec<V3> = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        let p = m.verts[i];
        let (x0, y0, z0) = grid.key(p.sub(V3::splat(eps)));
        let (x1, y1, z1) = grid.key(p.add(V3::splat(eps)));
        let mut found = u32::MAX;
        let mut kx = x0;
        while kx <= x1 && found == u32::MAX {
            let mut ky = y0;
            while ky <= y1 && found == u32::MAX {
                let mut kz = z0;
                while kz <= z1 && found == u32::MAX {
                    if let Some(list) = grid.get((kx, ky, kz)) {
                        for id in list {
                            if newv[*id as usize].sub(p).len2() <= eps * eps {
                                found = *id;
                                break;
                            }
                        }
                    }
                    kz += 1;
                }
                ky += 1;
            }
            kx += 1;
        }
        if found == u32::MAX {
            found = newv.len() as u32;
            newv.push(p);
            grid.insert(p, found);
        }
        remap[i] = found;
        i += 1;
    }
    let mut faces = Vec::with_capacity(m.faces.len());
    for f in &m.faces {
        let mut nf: Vec<u32> = Vec::with_capacity(f.len());
        for i in f {
            let r = remap[*i as usize];
            if nf.is_empty() || *nf.last().unwrap() != r {
                nf.push(r);
            }
        }
        while nf.len() > 1 && nf[0] == *nf.last().unwrap() {
            nf.pop();
        }
        if nf.len() >= 3 {
            faces.push(nf);
        }
    }
    m.verts = newv;
    m.faces = faces;
}

pub struct Report {
    pub verts: usize,
    pub faces: usize,
    pub tris: usize,
    pub boundary_edges: usize,
    pub nonmanifold_edges: usize,
    pub watertight: bool,
    pub volume: f64,
    pub area: f64,
    pub genus: i64,
    pub shells: usize,
}

/// Watertightness on the triangulation: every directed edge must be matched by
/// exactly one reverse edge.
pub fn report(m: &Mesh) -> Report {
    let (tv, tris) = m.tri_mesh();
    let nverts = tv.len();
    let mut edges: Vec<(u32, u32)> = Vec::with_capacity(tris.len() * 3);
    for t in &tris {
        edges.push((t[0], t[1]));
        edges.push((t[1], t[2]));
        edges.push((t[2], t[0]));
    }
    let mut und: Vec<(u32, u32, i32)> = Vec::with_capacity(edges.len());
    for e in &edges {
        if e.0 < e.1 {
            und.push((e.0, e.1, 1));
        } else {
            und.push((e.1, e.0, -1));
        }
    }
    und.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
    let mut boundary = 0;
    let mut nonman = 0;
    let mut n_edges = 0i64;
    let mut i = 0;
    while i < und.len() {
        let mut j = i;
        let mut fw = 0;
        let mut bw = 0;
        while j < und.len() && und[j].0 == und[i].0 && und[j].1 == und[i].1 {
            if und[j].2 > 0 {
                fw += 1;
            } else {
                bw += 1;
            }
            j += 1;
        }
        n_edges += 1;
        if fw + bw == 1 {
            boundary += 1;
        } else if !(fw == 1 && bw == 1) {
            nonman += 1;
        }
        i = j;
    }
    // Shells via union-find on triangle vertices.
    let mut parent: Vec<usize> = Vec::with_capacity(nverts);
    let mut i = 0;
    while i < nverts {
        parent.push(i);
        i += 1;
    }
    let mut used = vec![false; nverts];
    for t in &tris {
        used[t[0] as usize] = true;
        used[t[1] as usize] = true;
        used[t[2] as usize] = true;
        let a = find(&mut parent, t[0] as usize);
        let b = find(&mut parent, t[1] as usize);
        if a != b {
            parent[a] = b;
        }
        let a = find(&mut parent, t[1] as usize);
        let c = find(&mut parent, t[2] as usize);
        if a != c {
            parent[a] = c;
        }
    }
    let mut shells = 0;
    let mut nv = 0i64;
    let mut i = 0;
    while i < nverts {
        if used[i] {
            nv += 1;
            if find(&mut parent, i) == i {
                shells += 1;
            }
        }
        i += 1;
    }
    let chi = nv - n_edges + tris.len() as i64;
    let genus = (2 * shells as i64 - chi) / 2;
    Report {
        verts: m.verts.len(),
        faces: m.faces.len(),
        tris: tris.len(),
        boundary_edges: boundary,
        nonmanifold_edges: nonman,
        watertight: closed(&tris, tv.len(), boundary == 0 && nonman == 0),
        volume: m.volume(),
        area: m.area(),
        genus,
        shells,
    }
}

/// Built by Rattle, the answer comes from the kernel's proved check, which agrees with the counts above.
#[cfg(feature = "rattle")]
fn closed(tris: &Vec<[u32; 3]>, nverts: usize, _counted: bool) -> bool {
    nverts <= u32::MAX as usize && kernel::is_closed(tris, nverts as u32)
}

#[cfg(not(feature = "rattle"))]
fn closed(_tris: &Vec<[u32; 3]>, _nverts: usize, counted: bool) -> bool {
    counted
}

fn find(p: &mut Vec<usize>, mut x: usize) -> usize {
    while p[x] != x {
        let g = p[p[x]];
        p[x] = g;
        x = g;
    }
    x
}
