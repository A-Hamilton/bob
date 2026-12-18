// Physically based path tracer: BVH, Principled-style BSDF (diffuse, GGX
// specular, metal, clearcoat, sheen, rough dielectric glass, emission),
// point/spot/area/sun lights, sky, procedural shaders with bump mapping,
// an edge-aware denoiser and filmic tone mapping.

use crate::export::shade;
use crate::lang::*;
use crate::math::*;
use crate::mesh::*;

// ------------------------------------------------------------------ geometry

#[derive(Clone, Copy)]
struct Tri {
    p0: V3,
    e1: V3,
    e2: V3,
}

/// Shading attributes, kept apart from Tri so traversal touches less memory.
#[derive(Clone, Copy)]
struct TriAttr {
    n0: V3,
    n1: V3,
    n2: V3,
    mat: u32,
}

#[derive(Clone, Copy)]
struct Node {
    lo: V3,
    hi: V3,
    // Leaf when count > 0: tris [start, start+count). Otherwise left = start, right = start + 1... stored explicitly.
    start: u32,
    count: u32,
    right: u32,
}

struct Bvh {
    nodes: Vec<Node>,
    tris: Vec<Tri>,
    attrs: Vec<TriAttr>,
}

struct Hit {
    t: f64,
    u: f64,
    v: f64,
    tri: usize,
}

fn tri_bounds(t: &Tri) -> (V3, V3) {
    let p1 = t.p0.add(t.e1);
    let p2 = t.p0.add(t.e2);
    (t.p0.min(p1).min(p2), t.p0.max(p1).max(p2))
}

fn area_of(lo: V3, hi: V3) -> f64 {
    let d = hi.sub(lo);
    if d.x < 0.0 {
        return 0.0;
    }
    2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
}

impl Bvh {
    fn build(mut tris: Vec<Tri>, attrs: Vec<TriAttr>) -> Bvh {
        let n = tris.len();
        let mut cent: Vec<V3> = Vec::with_capacity(n);
        let mut blo: Vec<V3> = Vec::with_capacity(n);
        let mut bhi: Vec<V3> = Vec::with_capacity(n);
        for t in &tris {
            let (lo, hi) = tri_bounds(t);
            blo.push(lo);
            bhi.push(hi);
            cent.push(lo.add(hi).mul(0.5));
        }
        let mut idx: Vec<usize> = Vec::with_capacity(n);
        let mut i = 0;
        while i < n {
            idx.push(i);
            i += 1;
        }
        let mut nodes: Vec<Node> = Vec::with_capacity(2 * n + 1);
        nodes.push(Node { lo: V3::zero(), hi: V3::zero(), start: 0, count: 0, right: 0 });
        // Work stack: (node index, start, end)
        let mut stack: Vec<(usize, usize, usize)> = vec![(0, 0, n)];
        while let Some((ni, s, e)) = stack.pop() {
            let mut lo = V3::splat(1e300);
            let mut hi = V3::splat(-1e300);
            let mut clo = V3::splat(1e300);
            let mut chi = V3::splat(-1e300);
            let mut k = s;
            while k < e {
                lo = lo.min(blo[idx[k]]);
                hi = hi.max(bhi[idx[k]]);
                clo = clo.min(cent[idx[k]]);
                chi = chi.max(cent[idx[k]]);
                k += 1;
            }
            nodes[ni].lo = lo;
            nodes[ni].hi = hi;
            let count = e - s;
            if count <= 4 {
                nodes[ni].start = s as u32;
                nodes[ni].count = count as u32;
                continue;
            }
            // Binned SAH.
            const B: usize = 12;
            let mut best_cost = 1e300;
            let mut best_axis = 0usize;
            let mut best_split = 0usize;
            let mut axis = 0;
            while axis < 3 {
                let cl = clo.axis(axis);
                let ch = chi.axis(axis);
                if ch - cl > 1e-12 {
                    let mut bc = [0usize; B];
                    let mut bl = [V3::splat(1e300); B];
                    let mut bh = [V3::splat(-1e300); B];
                    let scale = (B as f64) / (ch - cl);
                    let mut k = s;
                    while k < e {
                        let t = idx[k];
                        let mut b = ((cent[t].axis(axis) - cl) * scale) as usize;
                        if b >= B {
                            b = B - 1;
                        }
                        bc[b] += 1;
                        bl[b] = bl[b].min(blo[t]);
                        bh[b] = bh[b].max(bhi[t]);
                        k += 1;
                    }
                    let mut split = 1;
                    while split < B {
                        let mut l_lo = V3::splat(1e300);
                        let mut l_hi = V3::splat(-1e300);
                        let mut r_lo = V3::splat(1e300);
                        let mut r_hi = V3::splat(-1e300);
                        let mut lc = 0;
                        let mut rc = 0;
                        let mut b = 0;
                        while b < B {
                            if bc[b] > 0 {
                                if b < split {
                                    l_lo = l_lo.min(bl[b]);
                                    l_hi = l_hi.max(bh[b]);
                                    lc += bc[b];
                                } else {
                                    r_lo = r_lo.min(bl[b]);
                                    r_hi = r_hi.max(bh[b]);
                                    rc += bc[b];
                                }
                            }
                            b += 1;
                        }
                        if lc > 0 && rc > 0 {
                            let cost = area_of(l_lo, l_hi) * (lc as f64) + area_of(r_lo, r_hi) * (rc as f64);
                            if cost < best_cost {
                                best_cost = cost;
                                best_axis = axis;
                                best_split = split;
                            }
                        }
                        split += 1;
                    }
                }
                axis += 1;
            }
            let leaf_cost = area_of(lo, hi) * (count as f64);
            if best_cost >= leaf_cost * 1.2 && count <= 16 || best_cost >= 1e299 {
                if best_cost >= 1e299 && count > 16 {
                    // All centroids coincide: split in the middle.
                    let mid = (s + e) / 2;
                    let l = nodes.len();
                    nodes.push(Node { lo: V3::zero(), hi: V3::zero(), start: 0, count: 0, right: 0 });
                    nodes.push(Node { lo: V3::zero(), hi: V3::zero(), start: 0, count: 0, right: 0 });
                    nodes[ni].start = l as u32;
                    nodes[ni].right = (l + 1) as u32;
                    stack.push((l, s, mid));
                    stack.push((l + 1, mid, e));
                    continue;
                }
                nodes[ni].start = s as u32;
                nodes[ni].count = count as u32;
                continue;
            }
            let cl = clo.axis(best_axis);
            let scale = (B as f64) / (chi.axis(best_axis) - cl);
            // Partition.
            let mut a = s;
            let mut b = e;
            while a < b {
                let t = idx[a];
                let mut bin = ((cent[t].axis(best_axis) - cl) * scale) as usize;
                if bin >= B {
                    bin = B - 1;
                }
                if bin < best_split {
                    a += 1;
                } else {
                    b -= 1;
                    idx.swap(a, b);
                }
            }
            let mid = a;
            let l = nodes.len();
            nodes.push(Node { lo: V3::zero(), hi: V3::zero(), start: 0, count: 0, right: 0 });
            nodes.push(Node { lo: V3::zero(), hi: V3::zero(), start: 0, count: 0, right: 0 });
            nodes[ni].start = l as u32;
            nodes[ni].right = (l + 1) as u32;
            stack.push((l, s, mid));
            stack.push((l + 1, mid, e));
        }
        let mut ordered: Vec<Tri> = Vec::with_capacity(n);
        let mut oattrs: Vec<TriAttr> = Vec::with_capacity(n);
        for i in &idx {
            ordered.push(tris[*i]);
            oattrs.push(attrs[*i]);
        }
        tris.clear();
        Bvh { nodes, tris: ordered, attrs: oattrs }
    }

    /// Closest hit; with `opaque`, an any-hit query that returns a hit on an
    /// opaque triangle as soon as one is found and otherwise multiplies the
    /// transmittance of every see-through triangle into `tr` (order-free).
    fn traverse(&self, o: V3, d: V3, tmax: f64, shadow: Option<(&Vec<bool>, &Vec<Material>)>, tr: &mut V3) -> Option<Hit> {
        if self.tris.is_empty() {
            return None;
        }
        let inv = v3(1.0 / d.x, 1.0 / d.y, 1.0 / d.z);
        let mut best: Option<Hit> = None;
        let mut tbest = tmax;
        let mut stack: [(u32, f64); 64] = [(0, 0.0); 64];
        let mut sp = 0usize;
        let root = &self.nodes[0];
        if slab(root.lo, root.hi, o, inv, tbest) >= 1e300 {
            return None;
        }
        let mut cur = 0u32;
        loop {
            let node = &self.nodes[cur as usize];
            if node.count > 0 {
                let mut k = node.start as usize;
                let end = k + node.count as usize;
                while k < end {
                    let t = &self.tris[k];
                    let pv = d.cross(t.e2);
                    let det = t.e1.dot(pv);
                    if det.abs() > 1e-14 {
                        let id = 1.0 / det;
                        let tv = o.sub(t.p0);
                        let u = tv.dot(pv) * id;
                        if u >= 0.0 && u <= 1.0 {
                            let qv = tv.cross(t.e1);
                            let v = d.dot(qv) * id;
                            if v >= 0.0 && u + v <= 1.0 {
                                let tt = t.e2.dot(qv) * id;
                                if tt > 1e-7 && tt < tbest {
                                    match shadow {
                                        None => {
                                            tbest = tt;
                                            best = Some(Hit { t: tt, u, v, tri: k });
                                        }
                                        Some((opaque, mats)) => {
                                            let mi = self.attrs[k].mat as usize;
                                            if opaque[mi] {
                                                return Some(Hit { t: tt, u, v, tri: k });
                                            }
                                            *tr = tr.hadamard(pass_through(&mats[mi], t.e1.cross(t.e2).norm(), d));
                                            if tr.max_comp() < 1e-3 {
                                                return Some(Hit { t: tt, u, v, tri: k });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    k += 1;
                }
            } else {
                // Test both children, descend into the nearer, defer the other.
                let l = node.start;
                let r = node.right;
                let ln = &self.nodes[l as usize];
                let rn = &self.nodes[r as usize];
                let tl = slab(ln.lo, ln.hi, o, inv, tbest);
                let tr2 = slab(rn.lo, rn.hi, o, inv, tbest);
                if tl < 1e300 && tr2 < 1e300 {
                    let (near, far, tf) = if tl <= tr2 { (l, r, tr2) } else { (r, l, tl) };
                    if sp < 64 {
                        stack[sp] = (far, tf);
                        sp += 1;
                    }
                    cur = near;
                    continue;
                } else if tl < 1e300 {
                    cur = l;
                    continue;
                } else if tr2 < 1e300 {
                    cur = r;
                    continue;
                }
            }
            // Pop the next deferred node that can still beat the best hit.
            let mut found = false;
            while sp > 0 {
                sp -= 1;
                if stack[sp].1 < tbest {
                    cur = stack[sp].0;
                    found = true;
                    break;
                }
            }
            if !found {
                break;
            }
        }
        best
    }
}

/// Fraction of light a shadow ray carries through a see-through surface:
/// the alpha cutout passes untinted, glass passes what Fresnel does not
/// reflect, tinted once on entry.
fn pass_through(m: &Material, ng: V3, d: V3) -> V3 {
    let alpha = clamp(m.alpha, 0.0, 1.0);
    let tm = alpha * clamp(m.transmission, 0.0, 1.0) * (1.0 - clamp(m.metallic, 0.0, 1.0));
    let cos = ng.dot(d);
    let front = cos < 0.0;
    let ior = fmax(m.ior, 1.0001);
    let fr = fresnel_dielectric(cos.abs(), if front { ior } else { 1.0 / ior });
    let tint = if front { m.color } else { V3::splat(1.0) };
    V3::splat(1.0 - alpha).add(tint.mul(tm * (1.0 - fr)))
}

/// Entry distance of the ray into the box, or 1e301 when it misses.
fn slab(lo: V3, hi: V3, o: V3, inv: V3, tmax: f64) -> f64 {
    let tx0 = (lo.x - o.x) * inv.x;
    let tx1 = (hi.x - o.x) * inv.x;
    let ty0 = (lo.y - o.y) * inv.y;
    let ty1 = (hi.y - o.y) * inv.y;
    let tz0 = (lo.z - o.z) * inv.z;
    let tz1 = (hi.z - o.z) * inv.z;
    let tn = fmax(fmin(tx0, tx1), fmax(fmin(ty0, ty1), fmin(tz0, tz1)));
    let tf = fmin(fmax(tx0, tx1), fmin(fmax(ty0, ty1), fmax(tz0, tz1)));
    // NaNs from 0 * inf compare false and keep the box (conservative).
    if !(tn > tf * 1.0000001 + 1e-12) && tf > 0.0 && tn < tmax {
        fmax(tn, 0.0)
    } else {
        1e301
    }
}

// ------------------------------------------------------------------ shading

#[derive(Clone)]
struct Surf {
    p: V3,
    n: V3,  // shading normal, facing the ray's side
    ng: V3, // geometric normal, facing the ray's side
    front: bool,
    mat: usize,
}

fn hash3(x: i64, y: i64, z: i64) -> f64 {
    let mut h = (x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663) ^ z.wrapping_mul(83492791)) as u64;
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^= h >> 33;
    (h & 0xFFFFFF) as f64 / 16777216.0
}

fn smooth_t(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

fn value_noise(p: V3) -> f64 {
    let xi = p.x.floor();
    let yi = p.y.floor();
    let zi = p.z.floor();
    let fx = smooth_t(p.x - xi);
    let fy = smooth_t(p.y - yi);
    let fz = smooth_t(p.z - zi);
    let (x, y, z) = (xi as i64, yi as i64, zi as i64);
    let c000 = hash3(x, y, z);
    let c100 = hash3(x + 1, y, z);
    let c010 = hash3(x, y + 1, z);
    let c110 = hash3(x + 1, y + 1, z);
    let c001 = hash3(x, y, z + 1);
    let c101 = hash3(x + 1, y, z + 1);
    let c011 = hash3(x, y + 1, z + 1);
    let c111 = hash3(x + 1, y + 1, z + 1);
    let x00 = c000 + (c100 - c000) * fx;
    let x10 = c010 + (c110 - c010) * fx;
    let x01 = c001 + (c101 - c001) * fx;
    let x11 = c011 + (c111 - c011) * fx;
    let y0 = x00 + (x10 - x00) * fy;
    let y1 = x01 + (x11 - x01) * fy;
    y0 + (y1 - y0) * fz
}

fn fbm(p: V3, oct: usize) -> f64 {
    let mut s = 0.0;
    let mut a = 0.5;
    let mut q = p;
    let mut i = 0;
    while i < oct {
        s += a * value_noise(q);
        q = q.mul(2.03).add(v3(1.7, 9.2, 3.1));
        a *= 0.5;
        i += 1;
    }
    s / (1.0 - 2.0 * a)
}

fn voronoi(p: V3) -> f64 {
    let xi = p.x.floor() as i64;
    let yi = p.y.floor() as i64;
    let zi = p.z.floor() as i64;
    let mut best = 1e9;
    let mut dx = -1;
    while dx <= 1 {
        let mut dy = -1;
        while dy <= 1 {
            let mut dz = -1;
            while dz <= 1 {
                let cx = xi + dx;
                let cy = yi + dy;
                let cz = zi + dz;
                let fp = v3(
                    cx as f64 + hash3(cx, cy, cz),
                    cy as f64 + hash3(cy, cz, cx + 7),
                    cz as f64 + hash3(cz, cx, cy + 13),
                );
                let d = fp.sub(p).len();
                if d < best {
                    best = d;
                }
                dz += 1;
            }
            dy += 1;
        }
        dx += 1;
    }
    clamp(best, 0.0, 1.0)
}

/// Scalar pattern in [0, 1] for the named shader.
fn pattern(kind: &str, p: V3, scale: f64) -> f64 {
    let q = p.mul(scale);
    match kind {
        "checker" => {
            let s = (q.x.floor() + q.y.floor() + q.z.floor()) as i64;
            if s.rem_euclid(2) == 0 {
                0.0
            } else {
                1.0
            }
        }
        "noise" => fbm(q, 5),
        "marble" => {
            // Thin dark veins where the turbulent phase crosses zero.
            let t = q.x * 0.6 + q.z * 0.4 + 6.0 * fbm(q.mul(0.8), 6);
            (1.0 - t.sin().abs()).powi(6) * 0.85 + 0.15 * fbm(q.mul(3.0), 3)
        }
        "wood" => {
            // Rings around an axis along x, offset from the part: boards
            // show long flat-sawn grain instead of a target pattern.
            let r = ((q.y + 3.7) * (q.y + 3.7) + (q.z * 1.6 + 2.3) * (q.z * 1.6 + 2.3)).sqrt() + 0.5 * fbm(q.hadamard(v3(0.15, 0.8, 0.8)), 4) + 0.1 * fbm(q.mul(0.6), 2);
            let f = r * 3.0;
            let ring = f - f.floor();
            smooth_t(ring) * 0.85 + 0.15 * fbm(q.mul(6.0), 3)
        }
        "brick" => {
            let row = q.z.floor();
            let off = if (row as i64).rem_euclid(2) == 0 { 0.0 } else { 0.5 };
            let bx = q.x * 0.5 + off;
            let by = q.y * 0.5 + off;
            let fx = bx - bx.floor();
            let fy = by - by.floor();
            let fz = q.z - row;
            let m = 0.06;
            if fx < m || fz < m * 2.0 || (fy < m && (q.y.abs() > 1e-9)) {
                1.0
            } else {
                0.15 * fbm(q.mul(3.0), 3)
            }
        }
        "voronoi" => voronoi(q),
        "wave" => 0.5 + 0.5 * (q.x * 2.0 + 2.0 * fbm(q.mul(0.5), 3)).sin(),
        "stripes" => {
            let s = q.z.floor() as i64;
            if s.rem_euclid(2) == 0 {
                0.0
            } else {
                1.0
            }
        }
        _ => 0.0,
    }
}

struct Mat {
    base: V3,
    metallic: f64,
    rough: f64,
    transmission: f64,
    ior: f64,
    clearcoat: f64,
    sheen: f64,
    emit: V3,
    alpha: f64,
    cc_a: f64, // clearcoat GGX alpha
}

/// `tex` = (part centre, half height): patterns live in object space so
/// they stick to the part, and the gradient spans the part's height.
fn eval_material(m: &Material, pw: V3, n: V3, tex: (V3, f64)) -> (Mat, V3) {
    let mut base = m.color;
    let mut rough = m.roughness;
    let mut nn = n;
    if !m.shader.is_empty() {
        let k = m.shader.as_str();
        let p = pw.sub(tex.0);
        let s = if k == "gradient" { clamp(0.5 + 0.5 * p.z / fmax(tex.1, 1e-9), 0.0, 1.0) } else { pattern(k, p, m.shader_scale) };
        base = m.color.lerp(m.color2, s);
        if k == "marble" || k == "wood" {
            rough = clamp(rough + (s - 0.5) * 0.1, 0.02, 1.0);
        }
        if m.bump > 0.0 {
            let e = 0.5 / fmax(m.shader_scale, 1e-3) * 0.05;
            let gx = (pattern(k, p.add(v3(e, 0.0, 0.0)), m.shader_scale) - s) / e;
            let gy = (pattern(k, p.add(v3(0.0, e, 0.0)), m.shader_scale) - s) / e;
            let gz = (pattern(k, p.add(v3(0.0, 0.0, e)), m.shader_scale) - s) / e;
            let g = v3(gx, gy, gz);
            let gt = g.sub(n.mul(g.dot(n)));
            nn = n.sub(gt.mul(m.bump * 0.02 / fmax(m.shader_scale, 1e-3) * m.shader_scale)).norm();
        }
    }
    (
        Mat {
            base,
            metallic: clamp(m.metallic, 0.0, 1.0),
            rough: clamp(rough, 0.02, 1.0),
            transmission: clamp(m.transmission, 0.0, 1.0),
            ior: fmax(m.ior, 1.0001),
            clearcoat: clamp(m.clearcoat, 0.0, 1.0),
            sheen: clamp(m.sheen, 0.0, 1.0),
            emit: m.emissive.mul(m.emission_strength),
            alpha: clamp(m.alpha, 0.0, 1.0),
            cc_a: 0.0025,
        },
        nn,
    )
}

fn onb(n: V3) -> (V3, V3) {
    let sign = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    (v3(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x), v3(b, sign + n.y * n.y * a, -n.y))
}

fn cosine_sample(n: V3, r1: f64, r2: f64) -> V3 {
    let phi = 2.0 * PI * r1;
    let r = r2.sqrt();
    let (t, b) = onb(n);
    t.mul(r * phi.cos()).add(b.mul(r * phi.sin())).add(n.mul((1.0 - r2).sqrt())).norm()
}

fn ggx_d(nh: f64, a: f64) -> f64 {
    let a2 = a * a;
    let d = nh * nh * (a2 - 1.0) + 1.0;
    a2 / (PI * d * d)
}

fn smith_g1(nv: f64, a: f64) -> f64 {
    let a2 = a * a;
    2.0 * nv / (nv + (a2 + (1.0 - a2) * nv * nv).sqrt())
}

fn schlick(f0: V3, c: f64) -> V3 {
    let k = (1.0 - clamp(c, 0.0, 1.0)).powi(5);
    f0.add(V3::splat(1.0).sub(f0).mul(k))
}

fn fresnel_dielectric(cos_i: f64, eta: f64) -> f64 {
    // eta = n_t / n_i
    let c = clamp(cos_i, 0.0, 1.0);
    let s2 = 1.0 - c * c;
    let st2 = s2 / (eta * eta);
    if st2 >= 1.0 {
        return 1.0;
    }
    let ct = (1.0 - st2).sqrt();
    let rs = (c - eta * ct) / (c + eta * ct);
    let rp = (eta * c - ct) / (eta * c + ct);
    0.5 * (rs * rs + rp * rp)
}

/// Sample a GGX microfacet normal (visible normals are overkill here).
fn ggx_sample_h(n: V3, a: f64, r1: f64, r2: f64) -> V3 {
    let phi = 2.0 * PI * r1;
    let ct = ((1.0 - r2) / (1.0 + (a * a - 1.0) * r2)).sqrt();
    let st = (1.0 - ct * ct).max(0.0).sqrt();
    let (t, b) = onb(n);
    t.mul(st * phi.cos()).add(b.mul(st * phi.sin())).add(n.mul(ct)).norm()
}

/// Opaque BSDF value * cos for directions wo (to viewer) and wi (to light).
fn eval_opaque(m: &Mat, n: V3, wo: V3, wi: V3) -> V3 {
    let nl = n.dot(wi);
    let nv = n.dot(wo);
    if nl <= 0.0 || nv <= 0.0 {
        return V3::zero();
    }
    let h = wo.add(wi).norm();
    let nh = fmax(n.dot(h), 0.0);
    let vh = fmax(wo.dot(h), 0.0);
    let a = m.rough * m.rough;
    let f0 = V3::splat(0.04).lerp(m.base, m.metallic);
    let f = schlick(f0, vh);
    let d = ggx_d(nh, a);
    let g = smith_g1(nl, a) * smith_g1(nv, a);
    let spec = f.mul(d * g / (4.0 * nv * nl + 1e-12));
    // Transmission is chosen stochastically before this lobe is evaluated,
    // so it must not scale the diffuse weight again.
    let kd = V3::splat(1.0).sub(f).mul(1.0 - m.metallic);
    let mut diff = m.base.hadamard(kd).mul(1.0 / PI);
    if m.sheen > 0.0 {
        let s = (1.0 - vh).powi(5) * m.sheen;
        diff = diff.add(m.base.mul(s / PI));
    }
    let mut out = diff.add(spec).mul(nl);
    if m.clearcoat > 0.0 {
        let ac = m.cc_a;
        let fc = 0.04 + 0.96 * (1.0 - vh).powi(5);
        let dc = ggx_d(nh, ac);
        let gc = smith_g1(nl, ac) * smith_g1(nv, ac);
        out = out.mul(1.0 - fc * m.clearcoat).add(V3::splat(m.clearcoat * fc * dc * gc / (4.0 * nv * nl + 1e-12) * nl));
    }
    out
}

/// Lobe selection probabilities (diffuse, specular, clearcoat) for sampling.
fn lobe_probs(m: &Mat, nv: f64) -> (f64, f64, f64) {
    let f0 = V3::splat(0.04).lerp(m.base, m.metallic).lum();
    let fw = (1.0 - clamp(nv, 0.0, 1.0)).powi(5);
    let ws = f0 + (1.0 - f0) * fw;
    let wd = (1.0 - m.metallic) * m.base.lum();
    let wc = m.clearcoat * (0.04 + 0.96 * fw);
    let ps = clamp(ws / (ws + wd + wc + 1e-6), 0.1, 0.95);
    let pc = if m.clearcoat > 0.0 { clamp(wc / (ws + wd + wc + 1e-6), 0.05, 0.5) } else { 0.0 };
    let pd = fmax(1.0 - ps - pc, 0.0);
    (pd, ps, pc)
}

fn ggx_pdf(n: V3, wo: V3, h: V3, a: f64) -> f64 {
    let nh = fmax(n.dot(h), 0.0);
    ggx_d(nh, a) * nh / (4.0 * fmax(wo.dot(h), 1e-6))
}

fn pdf_opaque(m: &Mat, n: V3, wo: V3, wi: V3) -> f64 {
    let nl = n.dot(wi);
    if nl <= 0.0 {
        return 0.0;
    }
    let (pd, ps, pc) = lobe_probs(m, n.dot(wo));
    let h = wo.add(wi).norm();
    let mut p = pd * nl / PI + ps * ggx_pdf(n, wo, h, m.rough * m.rough);
    if pc > 0.0 {
        p += pc * ggx_pdf(n, wo, h, m.cc_a);
    }
    p
}

fn power_heuristic(a: f64, b: f64) -> f64 {
    let a2 = a * a;
    let b2 = b * b;
    if a2 + b2 <= 0.0 {
        return 1.0;
    }
    a2 / (a2 + b2)
}

// ------------------------------------------------------------------ lights

const L_POINT: u8 = 0;
const L_SPOT: u8 = 1;
const L_AREA: u8 = 2;
const L_SUN: u8 = 3;

/// Render-time light with precomputed sampling constants.
struct RLight {
    kind: u8,
    pos: V3,
    dir: V3, // direction the light travels (area/spot normal, sun rays)
    t: V3,
    b: V3,
    color: V3,
    power: f64,
    radius: f64,
    size: f64,
    cos_out: f64,
    cos_in: f64,
    cos_max: f64, // sun: cosine of the disk's angular radius (1 = delta)
    le: V3,       // emitted radiance of area / sun disk
    camera: bool, // visible to camera rays (world sun disk)
}

fn prep_light(l: &Light, camera: bool) -> RLight {
    let kind = match l.kind.as_str() {
        "sun" | "directional" => L_SUN,
        "area" => L_AREA,
        "spot" => L_SPOT,
        _ => L_POINT,
    };
    let dir = l.dir.norm();
    let (t, b) = onb(dir);
    let mut r = RLight {
        kind,
        pos: l.pos,
        dir,
        t,
        b,
        color: l.color,
        power: fmax(l.power, 0.0),
        radius: fmax(l.radius, 0.0),
        size: fmax(l.size, 1e-6),
        cos_out: deg(l.angle * 0.5).cos(),
        cos_in: deg(l.angle * 0.5 * (1.0 - clamp(l.blend, 0.0, 1.0))).cos(),
        cos_max: 1.0,
        le: V3::zero(),
        camera,
    };
    if kind == L_SUN {
        // radius holds the sun's angular diameter in degrees.
        r.cos_max = deg(clamp(l.radius, 0.0, 180.0) * 0.5).cos();
        let omega = 2.0 * PI * (1.0 - r.cos_max);
        if omega > 1e-9 {
            r.le = l.color.mul(r.power / omega);
        } else {
            r.cos_max = 1.0;
        }
    } else if kind == L_AREA {
        // Lambertian one-sided emitter of power P and area A: L = P / (pi A).
        r.le = l.color.mul(r.power / (PI * r.size * r.size));
    }
    r
}

struct LightSample {
    wi: V3,
    dist: f64,
    radiance: V3, // already divided by the pdf
    pdf: f64,     // solid-angle pdf, 0 for delta lights (no MIS)
}

fn sample_light(l: &RLight, p: V3, rng: &mut Rng) -> Option<LightSample> {
    if l.kind == L_SUN {
        // Uniform cone around -dir; radiance / pdf = color * strength.
        let z = 1.0 - rng.f() * (1.0 - l.cos_max);
        let st = (1.0 - z * z).max(0.0).sqrt();
        let phi = 2.0 * PI * rng.f();
        let wi = l.t.mul(st * phi.cos()).add(l.b.mul(st * phi.sin())).sub(l.dir.mul(z)).norm();
        let omega = 2.0 * PI * (1.0 - l.cos_max);
        let pdf = if omega > 1e-9 { 1.0 / omega } else { 0.0 };
        return Some(LightSample { wi, dist: 1e30, radiance: l.color.mul(l.power), pdf });
    }
    if l.kind == L_AREA {
        let s = l.size;
        let q = l.pos.add(l.t.mul((rng.f() - 0.5) * s)).add(l.b.mul((rng.f() - 0.5) * s));
        let d = q.sub(p);
        let dist2 = d.len2();
        let dist = dist2.sqrt();
        if dist < 1e-9 {
            return None;
        }
        let wi = d.mul(1.0 / dist);
        let cos_l = -wi.dot(l.dir);
        if cos_l <= 1e-6 {
            return None;
        }
        let pdf = dist2 / (cos_l * s * s);
        return Some(LightSample { wi, dist: dist * (1.0 - 1e-6) - 1e-6, radiance: l.le.mul(1.0 / pdf), pdf });
    }
    // Point or spot, optionally with a spherical radius (soft shadows).
    let mut c = l.pos;
    if l.radius > 0.0 {
        let u = rng.f() * 2.0 - 1.0;
        let phi = 2.0 * PI * rng.f();
        let st = (1.0 - u * u).max(0.0).sqrt();
        c = c.add(v3(st * phi.cos(), st * phi.sin(), u).mul(l.radius));
    }
    let d = c.sub(p);
    let dist2 = fmax(d.len2(), 1e-8);
    let dist = dist2.sqrt();
    let wi = d.mul(1.0 / dist);
    let mut i = l.power / (4.0 * PI * dist2);
    if l.kind == L_SPOT {
        // Blender convention: a spot has the intensity of a point light of
        // the same power, masked by the cone.
        let ca = wi.neg().dot(l.dir);
        if ca <= l.cos_out {
            return None;
        }
        let s = clamp((ca - l.cos_out) / fmax(l.cos_in - l.cos_out, 1e-6), 0.0, 1.0);
        i *= smooth_t(s);
    }
    Some(LightSample { wi, dist: dist - 1e-4, radiance: l.color.mul(i), pdf: 0.0 })
}

/// Ray against an area light or sun disk: (distance, radiance, solid-angle pdf).
fn hit_light(l: &RLight, o: V3, d: V3, tmax: f64) -> Option<(f64, V3, f64)> {
    if l.kind == L_AREA {
        let dn = d.dot(l.dir);
        if dn >= -1e-9 {
            return None; // back side or parallel
        }
        let t = l.pos.sub(o).dot(l.dir) / dn;
        if t <= 1e-6 || t >= tmax {
            return None;
        }
        let q = o.add(d.mul(t)).sub(l.pos);
        let h = l.size * 0.5;
        if q.dot(l.t).abs() > h || q.dot(l.b).abs() > h {
            return None;
        }
        let pdf = t * t / (-dn * l.size * l.size);
        return Some((t, l.le, pdf));
    }
    if l.kind == L_SUN && l.cos_max < 1.0 && tmax >= 1e29 {
        if d.dot(l.dir.neg()) > l.cos_max {
            return Some((1e30, l.le, 1.0 / (2.0 * PI * (1.0 - l.cos_max))));
        }
    }
    None
}

fn sky(w: &World, d: V3) -> V3 {
    let z = d.z;
    let c = if z >= 0.0 {
        let t = z.powf(0.6);
        w.horizon.lerp(w.top, t)
    } else {
        let t = (-z).powf(0.4);
        w.horizon.lerp(w.bottom, t)
    };
    c.mul(w.strength)
}

// ------------------------------------------------------------------ tracer

pub struct Image {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
    pub stats: String,
}

struct Ctx<'a> {
    bvh: &'a Bvh,
    mats: &'a Vec<Material>,
    lights: &'a Vec<RLight>,
    world: &'a World,
    ground: Option<(f64, usize)>,
    bounces: usize,
    clamp: f64,
    opaque: &'a Vec<bool>,
    tex: &'a Vec<(V3, f64)>,
    // Emissive triangles: bvh index, radiance, cumulative lum * area.
    emit_tri: Vec<u32>,
    emit_le: Vec<V3>,
    emit_cdf: Vec<f64>,
    emit_total: f64,
}

fn intersect_scene(c: &Ctx, o: V3, d: V3, tmax: f64) -> Option<(f64, Surf)> {
    let mut best_t = tmax;
    let mut surf: Option<Surf> = None;
    let mut dummy = V3::zero();
    if let Some(h) = c.bvh.traverse(o, d, tmax, None, &mut dummy) {
        let t = &c.bvh.tris[h.tri];
        let at = &c.bvh.attrs[h.tri];
        let p = o.add(d.mul(h.t));
        let w = 1.0 - h.u - h.v;
        let ng = t.e1.cross(t.e2).norm();
        let mut n = at.n0.mul(w).add(at.n1.mul(h.u)).add(at.n2.mul(h.v)).norm();
        let front = ng.dot(d) < 0.0;
        let ngf = if front { ng } else { ng.neg() };
        if n.dot(ngf) < 0.0 {
            n = n.neg();
        }
        best_t = h.t;
        surf = Some(Surf { p, n, ng: ngf, front, mat: at.mat as usize });
    }
    if let Some((gz, gm)) = c.ground {
        if d.z.abs() > 1e-12 {
            let t = (gz - o.z) / d.z;
            if t > 1e-7 && t < best_t {
                let p = o.add(d.mul(t));
                let up = d.z < 0.0;
                let nn = if up { v3(0.0, 0.0, 1.0) } else { v3(0.0, 0.0, -1.0) };
                best_t = t;
                surf = Some(Surf { p, n: nn, ng: nn, front: up, mat: gm });
            }
        }
    }
    match surf {
        Some(s) => Some((best_t, s)),
        None => None,
    }
}

/// Shadow ray that lets light through transmissive and cut-out surfaces
/// (a cheap caustic approximation for glass): returns the transmittance.
fn shadow(c: &Ctx, o: V3, d: V3, tmax: f64) -> V3 {
    if let Some((gz, gm)) = c.ground {
        if d.z.abs() > 1e-12 {
            let t = (gz - o.z) / d.z;
            if t > 1e-7 && t < tmax && c.opaque[gm] {
                return V3::zero();
            }
        }
    }
    let mut tr = V3::splat(1.0);
    if c.bvh.traverse(o, d, tmax, Some((c.opaque, c.mats)), &mut tr).is_some() {
        return V3::zero();
    }
    tr
}

/// Picks an emissive triangle by emitted power and a uniform point on it:
/// (direction, distance, radiance, solid-angle pdf).
fn sample_emitter(c: &Ctx, p: V3, rng: &mut Rng) -> Option<(V3, f64, V3, f64)> {
    let u = rng.f() * c.emit_total;
    // Binary search in the cumulative power table.
    let (mut lo, mut hi) = (0usize, c.emit_cdf.len() - 1);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if c.emit_cdf[mid] < u {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let k = c.emit_tri[lo] as usize;
    let t = &c.bvh.tris[k];
    let le = c.emit_le[lo];
    let r1 = rng.f().sqrt();
    let r2 = rng.f();
    let q = t.p0.add(t.e1.mul(r1 * (1.0 - r2))).add(t.e2.mul(r1 * r2));
    let ng = t.e1.cross(t.e2).norm();
    let dv = q.sub(p);
    let dist2 = dv.len2();
    if dist2 < 1e-12 {
        return None;
    }
    let dist = dist2.sqrt();
    let wi = dv.mul(1.0 / dist);
    let cos_l = -ng.dot(wi);
    if cos_l <= 1e-6 {
        return None; // emitters glow from their front side only
    }
    let pdf = le.lum() * dist2 / (c.emit_total * cos_l);
    Some((wi, dist * (1.0 - 1e-5), le, pdf))
}

/// Adds a path contribution; indirect light is clamped like Cycles'
/// "Clamp Indirect" (10 by default) to keep caustic fireflies in check.
fn acc(l: V3, v: V3, indirect: bool, clampv: f64) -> V3 {
    let m = v.max_comp();
    if indirect && clampv > 0.0 && m > clampv {
        return l.add(v.mul(clampv / m));
    }
    l.add(v)
}

/// Returns (radiance, denoiser albedo, denoiser normal). The guide buffers
/// follow mirror-like bounces so reflections and refractions stay sharp.
fn trace(c: &Ctx, mut o: V3, mut d: V3, rng: &mut Rng) -> (V3, V3, V3) {
    let mut l = V3::zero();
    let mut beta = V3::splat(1.0);
    let mut albedo = V3::zero();
    let mut normal = V3::zero();
    let mut guide = true; // still looking for the first non-specular hit
    let mut tint = V3::splat(1.0);
    let mut prev_pdf = 0.0; // solid-angle pdf of the last BSDF sample, 0 = specular
    let mut after_opaque = false;
    let mut blur = 0.0;
    let mut bounce = 0;
    loop {
        let hit = intersect_scene(c, o, d, 1e30);
        let tmax = match &hit {
            Some((t, _)) => *t,
            None => 1e30,
        };
        // Lights hit by the ray (area lights, sun disks), MIS-weighted.
        for lt in c.lights.iter() {
            if lt.kind != L_AREA && lt.kind != L_SUN {
                continue;
            }
            if bounce == 0 && !lt.camera {
                continue;
            }
            // Light reached through glass after an opaque vertex was already
            // counted by that vertex's transmissive shadow ray.
            if prev_pdf == 0.0 && after_opaque {
                continue;
            }
            if let Some((_, le, lpdf)) = hit_light(lt, o, d, tmax) {
                let w = if prev_pdf > 0.0 { power_heuristic(prev_pdf, lpdf) } else { 1.0 };
                l = acc(l, beta.hadamard(le).mul(w), bounce >= 2, c.clamp);
            }
        }
        let (th, s) = match hit {
            None => {
                let sk = sky(c.world, d);
                l = acc(l, beta.hadamard(sk), bounce >= 2, c.clamp);
                if guide {
                    albedo = tint.hadamard(sk);
                    normal = d.neg();
                }
                break;
            }
            Some(h) => h,
        };
        let raw = &c.mats[s.mat];
        let (mut m, n) = eval_material(raw, s.p, s.n, c.tex[s.mat]);
        if blur > 0.0 && m.transmission <= 0.0 {
            // Path regularisation (like Cycles' Filter Glossy): glossy
            // lobes seen after a diffuse bounce are blurred, which removes
            // most diffuse-glossy-light fireflies.
            m.rough = fmax(m.rough, blur);
            m.cc_a = fmax(m.cc_a, blur * blur);
        }
        let n = if n.dot(s.ng) < 0.0 { s.n } else { n };
        let mirror = (m.transmission > 0.5 || m.metallic > 0.5) && m.rough < 0.15;
        if guide && (!mirror || bounce >= 3) {
            albedo = tint.hadamard(m.base);
            normal = n;
            guide = false;
        }
        // Emission, MIS-weighted against emissive-triangle sampling.
        if m.emit.max_comp() > 0.0 && s.front && !(prev_pdf == 0.0 && after_opaque) {
            let mut w = 1.0;
            if prev_pdf > 0.0 && c.emit_total > 0.0 {
                let lpdf = m.emit.lum() * th * th / (c.emit_total * fmax(-s.ng.dot(d), 1e-9));
                w = power_heuristic(prev_pdf, lpdf);
            }
            l = acc(l, beta.hadamard(m.emit).mul(w), bounce >= 2, c.clamp);
        }
        if bounce >= c.bounces {
            break;
        }
        let wo = d.neg();
        // Alpha cutout / blend.
        if m.alpha < 1.0 && rng.f() > m.alpha {
            o = s.p.add(d.mul(1e-5));
            bounce += 1;
            continue;
        }
        let eps = 1e-5 * (1.0 + s.p.len());
        if m.transmission > 0.0 && rng.f() < m.transmission * (1.0 - m.metallic) {
            // Rough dielectric.
            let a = m.rough * m.rough;
            let h = if m.rough <= 0.03 { s.n } else { ggx_sample_h(s.n, a, rng.f(), rng.f()) };
            let eta = if s.front { m.ior } else { 1.0 / m.ior };
            let cos_i = wo.dot(h);
            let f = fresnel_dielectric(fmax(cos_i, 0.0), eta);
            let mut refl = rng.f() < f;
            let mut nd = d;
            if !refl {
                let k = 1.0 / eta;
                let c2 = 1.0 - k * k * (1.0 - cos_i * cos_i);
                if c2 < 0.0 {
                    refl = true;
                } else {
                    nd = wo.neg().mul(k).add(h.mul(k * cos_i - c2.sqrt())).norm();
                    // A refracted ray must cross the geometric surface.
                    if nd.dot(s.ng) >= 0.0 {
                        break;
                    }
                    if s.front {
                        beta = beta.hadamard(m.base);
                        tint = tint.hadamard(m.base);
                    }
                }
            }
            if refl {
                nd = h.mul(2.0 * cos_i).sub(wo).norm();
                if nd.dot(s.ng) <= 0.0 {
                    break;
                }
            }
            d = nd;
            o = s.p.add(d.mul(eps));
            prev_pdf = 0.0;
            bounce += 1;
            continue;
        }
        if guide {
            tint = tint.hadamard(V3::splat(0.04).lerp(m.base, m.metallic));
        }
        // Direct lighting (next-event estimation), MIS against BSDF sampling.
        let po = s.p.add(s.ng.mul(eps));
        for lt in c.lights.iter() {
            if let Some(ls) = sample_light(lt, s.p, rng) {
                if ls.wi.dot(s.ng) <= 0.0 {
                    continue;
                }
                let f = eval_opaque(&m, n, wo, ls.wi);
                if f.max_comp() <= 0.0 {
                    continue;
                }
                let tr = shadow(c, po, ls.wi, ls.dist);
                if tr.max_comp() > 0.0 {
                    let w = if ls.pdf > 0.0 { power_heuristic(ls.pdf, pdf_opaque(&m, n, wo, ls.wi)) } else { 1.0 };
                    l = acc(l, beta.hadamard(f).hadamard(ls.radiance).hadamard(tr).mul(w), bounce >= 1, c.clamp);
                }
            }
        }
        // One sample of the emissive triangles, chosen by power.
        if c.emit_total > 0.0 {
            if let Some((wi, dist, le, lpdf)) = sample_emitter(c, s.p, rng) {
                if wi.dot(s.ng) > 0.0 {
                    let f = eval_opaque(&m, n, wo, wi);
                    if f.max_comp() > 0.0 {
                        let tr = shadow(c, po, wi, dist);
                        if tr.max_comp() > 0.0 {
                            let w = power_heuristic(lpdf, pdf_opaque(&m, n, wo, wi));
                            l = acc(l, beta.hadamard(f).hadamard(le).hadamard(tr).mul(w / lpdf), bounce >= 1, c.clamp);
                        }
                    }
                }
            }
        }
        // Sample the BSDF for the next direction.
        let (pd, ps, _) = lobe_probs(&m, n.dot(wo));
        let r = rng.f();
        let wi = if r < pd {
            blur = 0.3;
            cosine_sample(n, rng.f(), rng.f())
        } else {
            let a = if r < pd + ps { m.rough * m.rough } else { m.cc_a };
            let h = ggx_sample_h(n, a, rng.f(), rng.f());
            h.mul(2.0 * wo.dot(h)).sub(wo).norm()
        };
        if wi.dot(s.ng) <= 0.0 {
            break;
        }
        let pdf = pdf_opaque(&m, n, wo, wi);
        if pdf <= 1e-12 {
            break;
        }
        let f = eval_opaque(&m, n, wo, wi);
        beta = beta.hadamard(f.mul(1.0 / pdf));
        prev_pdf = pdf;
        after_opaque = true;
        o = po;
        d = wi;
        bounce += 1;
        if bounce > 3 {
            let q = clamp(beta.max_comp(), 0.05, 0.95);
            if rng.f() > q {
                break;
            }
            beta = beta.mul(1.0 / q);
        }
        // Firefly clamp.
        let bm = beta.max_comp();
        if bm > 20.0 {
            beta = beta.mul(20.0 / bm);
        }
    }
    (l, albedo, normal)
}

// ------------------------------------------------------------------ camera

pub struct Cam {
    pos: V3,
    fwd: V3,
    right: V3,
    up: V3,
    tan_half: f64,
    aperture: f64,
    focus: f64,
    ortho: bool,
    ortho_h: f64,
}

fn frame_camera(sc: &Scene, lo: V3, hi: V3, aspect: f64) -> Cam {
    let c = &sc.camera;
    let center = lo.add(hi).mul(0.5);
    let radius = fmax(hi.sub(lo).len() * 0.5, 1e-3);
    let (pos, target) = if c.set {
        (c.pos, c.target)
    } else {
        let dir = match sc.render.view.as_str() {
            "front" => v3(0.0, -1.0, 0.0),
            "back" => v3(0.0, 1.0, 0.0),
            "right" => v3(1.0, 0.0, 0.0),
            "left" => v3(-1.0, 0.0, 0.0),
            "top" => v3(0.0, -0.001, 1.0),
            _ => v3(1.0, -1.35, 0.95),
        }
        .norm();
        let half = deg(c.fov * 0.5);
        let fit = if aspect < 1.0 { (half.tan() * aspect).atan() } else { half };
        let dist = radius / fit.sin() * 1.08;
        (center.add(dir.mul(dist)), center)
    };
    let fwd = target.sub(pos).norm();
    let mut right = fwd.cross(v3(0.0, 0.0, 1.0));
    if right.len() < 1e-6 {
        right = v3(1.0, 0.0, 0.0);
    }
    let right = right.norm();
    let up = right.cross(fwd).norm();
    let focus = if c.focus > 0.0 { c.focus } else { target.sub(pos).len() };
    Cam {
        pos,
        fwd,
        right,
        up,
        tan_half: deg(c.fov * 0.5).tan(),
        aperture: c.aperture,
        focus,
        ortho: c.ortho,
        ortho_h: radius * 1.1,
    }
}

fn aces(x: f64) -> f64 {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
}

fn srgb(x: f64) -> f64 {
    if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Default three-point studio rig, scaled to the scene.
fn studio_rig(lo: V3, hi: V3) -> Vec<Light> {
    let c = lo.add(hi).mul(0.5);
    let r = fmax(hi.sub(lo).len() * 0.5, 0.1);
    let mk = |kind: &str, pos: V3, power: f64, size: f64, color: V3| Light {
        kind: String::from(kind),
        pos,
        dir: c.sub(pos).norm(),
        color,
        power,
        radius: 0.0,
        angle: 60.0,
        blend: 0.2,
        size,
    };
    let s = r * r;
    vec![
        mk("area", c.add(v3(-2.2, -2.6, 2.8).mul(r)), 100.0 * s, r * 1.6, v3(1.0, 0.96, 0.9)),
        mk("area", c.add(v3(3.0, -1.6, 1.2).mul(r)), 25.0 * s, r * 2.0, v3(0.85, 0.9, 1.0)),
        mk("area", c.add(v3(0.6, 3.0, 2.4).mul(r)), 60.0 * s, r * 1.2, v3(1.0, 1.0, 1.0)),
    ]
}

pub fn render(sc: &Scene, parts: &Vec<&Mesh>) -> Image {
    let rs = &sc.render;
    let w = if rs.width < 8 { 8 } else { rs.width };
    let h = if rs.height < 8 { 8 } else { rs.height };
    let t_start = std::time::Instant::now();
    // Build geometry.
    let mut tris: Vec<Tri> = Vec::new();
    let mut attrs: Vec<TriAttr> = Vec::new();
    let mut tex: Vec<(V3, f64)> = Vec::new();
    let mut mats: Vec<Material> = Vec::new();
    let mut lo = V3::splat(1e300);
    let mut hi = V3::splat(-1e300);
    for m in parts {
        let sh = shade(m);
        let mi = mats.len() as u32;
        mats.push(m.mat.clone());
        let (plo, phi) = m.bbox();
        tex.push((plo.add(phi).mul(0.5), (phi.z - plo.z) * 0.5));
        let mut k = 0;
        while k + 2 < sh.idx.len() {
            let a = sh.idx[k] as usize;
            let b = sh.idx[k + 1] as usize;
            let cc = sh.idx[k + 2] as usize;
            let p0 = sh.pos[a];
            lo = lo.min(p0).min(sh.pos[b]).min(sh.pos[cc]);
            hi = hi.max(p0).max(sh.pos[b]).max(sh.pos[cc]);
            tris.push(Tri { p0, e1: sh.pos[b].sub(p0), e2: sh.pos[cc].sub(p0) });
            attrs.push(TriAttr { n0: sh.nrm[a], n1: sh.nrm[b], n2: sh.nrm[cc], mat: mi });
            k += 3;
        }
    }
    if tris.is_empty() {
        lo = V3::splat(-1.0);
        hi = V3::splat(1.0);
    }
    let ntris = tris.len();
    let bvh = Bvh::build(tris, attrs);
    let t_bvh = t_start.elapsed().as_secs_f64() * 1000.0;
    let ground = if rs.ground {
        mats.push(rs.ground_mat.clone());
        tex.push((V3::zero(), 1.0));
        Some((lo.z, mats.len() - 1))
    } else {
        None
    };
    // Auto studio rig when nothing lights the scene, or on request.
    let mut lights = sc.lights.clone();
    let mut world = sc.world.clone();
    if rs.studio || (lights.is_empty() && sc.world.sun_strength <= 0.0 && sc.world.sky) {
        lights.extend(studio_rig(lo, hi));
        if world.sky {
            // The default sky becomes a dim studio environment so the rig
            // shapes the part instead of flat sky fill.
            world.strength *= 0.3;
        }
    }
    let mut rlights: Vec<RLight> = Vec::with_capacity(lights.len() + 1);
    for lt in &lights {
        rlights.push(prep_light(lt, false));
    }
    if sc.world.sun_strength > 0.0 {
        let ws = Light {
            kind: String::from("sun"),
            pos: V3::zero(),
            dir: sc.world.sun_dir.neg(),
            color: sc.world.sun_color,
            power: sc.world.sun_strength,
            radius: sc.world.sun_size,
            angle: 0.0,
            blend: 0.0,
            size: 0.0,
        };
        rlights.push(prep_light(&ws, true));
    }
    let cam = frame_camera(sc, lo, hi, w as f64 / h as f64);
    let opaque: Vec<bool> = mats.iter().map(|m| m.alpha >= 1.0 && (m.transmission <= 0.0 || m.metallic >= 1.0)).collect();
    let mut ctx = Ctx { bvh: &bvh, mats: &mats, lights: &rlights, world: &world, ground, bounces: rs.bounces, clamp: rs.clamp, opaque: &opaque, tex: &tex, emit_tri: Vec::new(), emit_le: Vec::new(), emit_cdf: Vec::new(), emit_total: 0.0 };
    let mut k = 0;
    while k < bvh.tris.len() {
        let m = &mats[bvh.attrs[k].mat as usize];
        let le = m.emissive.mul(m.emission_strength);
        let pw = le.lum() * bvh.tris[k].e1.cross(bvh.tris[k].e2).len() * 0.5;
        if pw > 0.0 {
            ctx.emit_total += pw;
            ctx.emit_tri.push(k as u32);
            ctx.emit_le.push(le);
            ctx.emit_cdf.push(ctx.emit_total);
        }
        k += 1;
    }
    let spp = if rs.spp < 1 { 1 } else { rs.spp };
    let threads = if rs.threads > 0 {
        rs.threads
    } else {
        match std::thread::available_parallelism() {
            Ok(n) => n.get(),
            Err(_) => 4,
        }
    };
    let aspect = w as f64 / h as f64;
    // Render rows interleaved across threads.
    let mut color = vec![V3::zero(); w * h];
    let mut alb = vec![V3::zero(); w * h];
    let mut nrm = vec![V3::zero(); w * h];
    {
        let ctx_ref = &ctx;
        let cam_ref = &cam;
        let results: Vec<Vec<(usize, Vec<V3>, Vec<V3>, Vec<V3>)>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut tid = 0;
            while tid < threads {
                let t = tid;
                handles.push(scope.spawn(move || {
                    let mut rows = Vec::new();
                    let mut y = t;
                    while y < h {
                        let mut rc = Vec::with_capacity(w);
                        let mut ra = Vec::with_capacity(w);
                        let mut rn = Vec::with_capacity(w);
                        let mut x = 0;
                        while x < w {
                            let mut rng = Rng::new(sc.render.seed.wrapping_mul(0x9E3779B97F4A7C15) ^ ((y * w + x) as u64), (y * w + x) as u64 + 1);
                            let mut acc = V3::zero();
                            let mut aa = V3::zero();
                            let mut an = V3::zero();
                            let mut s = 0;
                            while s < spp {
                                let px = (x as f64 + rng.f()) / (w as f64) * 2.0 - 1.0;
                                let py = 1.0 - (y as f64 + rng.f()) / (h as f64) * 2.0;
                                let (o, d) = if cam_ref.ortho {
                                    let o = cam_ref
                                        .pos
                                        .add(cam_ref.right.mul(px * cam_ref.ortho_h * aspect))
                                        .add(cam_ref.up.mul(py * cam_ref.ortho_h));
                                    (o, cam_ref.fwd)
                                } else {
                                    let dir = cam_ref
                                        .fwd
                                        .add(cam_ref.right.mul(px * cam_ref.tan_half * aspect))
                                        .add(cam_ref.up.mul(py * cam_ref.tan_half))
                                        .norm();
                                    if cam_ref.aperture > 0.0 {
                                        let fp = cam_ref.pos.add(dir.mul(cam_ref.focus / dir.dot(cam_ref.fwd)));
                                        let r = cam_ref.aperture * 0.5 * rng.f().sqrt();
                                        let phi = 2.0 * PI * rng.f();
                                        let o = cam_ref.pos.add(cam_ref.right.mul(r * phi.cos())).add(cam_ref.up.mul(r * phi.sin()));
                                        (o, fp.sub(o).norm())
                                    } else {
                                        (cam_ref.pos, dir)
                                    }
                                };
                                let (c, a, n) = trace(ctx_ref, o, d, &mut rng);
                                let cc = if c.x.is_finite() && c.y.is_finite() && c.z.is_finite() { c } else { V3::zero() };
                                acc = acc.add(cc);
                                aa = aa.add(a);
                                an = an.add(n);
                                s += 1;
                            }
                            let inv = 1.0 / (spp as f64);
                            rc.push(acc.mul(inv));
                            ra.push(aa.mul(inv));
                            rn.push(an.mul(inv));
                            x += 1;
                        }
                        rows.push((y, rc, ra, rn));
                        y += threads;
                    }
                    rows
                }));
                tid += 1;
            }
            let mut out = Vec::new();
            for hd in handles {
                out.push(hd.join().unwrap());
            }
            out
        });
        for part in results {
            for (y, rc, ra, rn) in part {
                let mut x = 0;
                while x < w {
                    color[y * w + x] = rc[x];
                    alb[y * w + x] = ra[x];
                    nrm[y * w + x] = rn[x];
                    x += 1;
                }
            }
        }
    }
    let t_trace = t_start.elapsed().as_secs_f64() * 1000.0;
    if rs.denoise && spp < 4096 {
        color = denoise(&color, &alb, &nrm, w, h, spp, threads);
    }
    let t_dn = t_start.elapsed().as_secs_f64() * 1000.0;
    let exp = (2.0f64).powf(rs.exposure);
    let mut rgb = Vec::with_capacity(w * h * 3);
    for c in &color {
        let mut k = 0;
        while k < 3 {
            let v = c.axis(k) * exp;
            let t = match rs.tonemap.as_str() {
                "none" | "linear" | "standard" => clamp(v, 0.0, 1.0),
                "filmic" => clamp(1.0 - (-v * 1.2).exp(), 0.0, 1.0),
                _ => aces(v * 0.8),
            };
            rgb.push((clamp(srgb(t), 0.0, 1.0) * 255.0 + 0.5) as u8);
            k += 1;
        }
    }
    let stats = format!(
        "render {}x{} spp={} bounces={} tris={} lights={} threads={} bvh={:.1}ms trace={:.1}ms denoise={:.1}ms",
        w, h, spp, rs.bounces, ntris, lights.len(), threads, t_bvh, t_trace - t_bvh, t_dn - t_trace
    );
    Image { w, h, rgb, stats }
}

/// Edge-aware a-trous wavelet filter guided by albedo and normals. Lighting
/// is filtered on demodulated irradiance so textures stay sharp.
fn denoise(c: &Vec<V3>, alb: &Vec<V3>, nrm: &Vec<V3>, w: usize, h: usize, spp: usize, threads: usize) -> Vec<V3> {
    let n = w * h;
    // Firefly rejection: a pixel far brighter than all 8 neighbours is
    // pulled down to the brightest neighbour before filtering.
    let lum: Vec<f64> = c.iter().map(|v| v.lum()).collect();
    let mut irr: Vec<V3> = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        let (x, y) = (i % w, i / w);
        let mut nmax = 0.0;
        let mut dy = -1i64;
        while dy <= 1 {
            let mut dx = -1i64;
            while dx <= 1 {
                let xx = x as i64 + dx;
                let yy = y as i64 + dy;
                if (dx != 0 || dy != 0) && xx >= 0 && yy >= 0 && xx < w as i64 && yy < h as i64 {
                    nmax = fmax(nmax, lum[yy as usize * w + xx as usize]);
                }
                dx += 1;
            }
            dy += 1;
        }
        let lim = nmax * 2.0 + 0.02;
        let ci = if lum[i] > lim { c[i].mul(lim / lum[i]) } else { c[i] };
        let a = alb[i];
        irr.push(v3(ci.x / fmax(a.x, 0.01), ci.y / fmax(a.y, 0.01), ci.z / fmax(a.z, 0.01)));
        i += 1;
    }
    let iters = if spp >= 256 { 2 } else if spp >= 64 { 3 } else { 4 };
    let sigma_c = 0.6 * (16.0 / (spp as f64)).sqrt().max(0.15);
    let mut cur = irr;
    let mut it = 0;
    while it < iters {
        let step = 1usize << it;
        let mut next = vec![V3::zero(); n];
        {
            let cr = &cur;
            // Rows are filtered in parallel, interleaved across threads.
            let parts: Vec<Vec<(usize, Vec<V3>)>> = std::thread::scope(|scope| {
                let mut hs = Vec::new();
                let mut t = 0;
                while t < threads {
                    let t0 = t;
                    hs.push(scope.spawn(move || {
                        let mut rows = Vec::new();
                        let mut y = t0;
                        while y < h {
                            rows.push((y, atrous_row(cr, nrm, alb, w, h, y, step, sigma_c)));
                            y += threads;
                        }
                        rows
                    }));
                    t += 1;
                }
                hs.into_iter().map(|hd| hd.join().unwrap()).collect()
            });
            for part in parts {
                for (y, row) in part {
                    next[y * w..(y + 1) * w].copy_from_slice(&row);
                }
            }
        }
        cur = next;
        it += 1;
    }
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        let a = alb[i];
        out.push(v3(cur[i].x * fmax(a.x, 0.01), cur[i].y * fmax(a.y, 0.01), cur[i].z * fmax(a.z, 0.01)));
        i += 1;
    }
    out
}

/// One row of one a-trous pass, weighted by normal, albedo and luminance.
fn atrous_row(cur: &Vec<V3>, nrm: &Vec<V3>, alb: &Vec<V3>, w: usize, h: usize, y: usize, step: usize, sigma_c: f64) -> Vec<V3> {
    let kernel = [1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0];
    let mut out = Vec::with_capacity(w);
    let mut x = 0;
    while x < w {
        let ci = y * w + x;
        let p = cur[ci];
        let pn = nrm[ci];
        let pa = alb[ci];
        let pl = p.lum();
        let inv_s = 1.0 / (sigma_c * (pl + 0.05));
        let mut sum = V3::zero();
        let mut ws = 0.0;
        let mut dy = 0;
        while dy < 5 {
            let yy = y as i64 + (dy as i64 - 2) * step as i64;
            if yy >= 0 && yy < h as i64 {
                let mut dx = 0;
                while dx < 5 {
                    let xx = x as i64 + (dx as i64 - 2) * step as i64;
                    if xx >= 0 && xx < w as i64 {
                        let qi = yy as usize * w + xx as usize;
                        let q = cur[qi];
                        let mut wn = fmax(pn.dot(nrm[qi]), 0.0);
                        wn *= wn;
                        wn *= wn;
                        wn *= wn;
                        wn *= wn;
                        wn *= wn; // ^32
                        let da = pa.sub(alb[qi]).len2();
                        let dl = (pl - q.lum()).abs() * inv_s;
                        let wgt = kernel[dx] * kernel[dy] * wn * (-(da * 50.0) - dl * dl).exp();
                        sum = sum.add(q.mul(wgt));
                        ws += wgt;
                    }
                    dx += 1;
                }
            }
            dy += 1;
        }
        out.push(if ws > 1e-12 { sum.mul(1.0 / ws) } else { p });
        x += 1;
    }
    out
}
