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
    fn build(mut tris: Vec<Tri>) -> Bvh {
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
        for i in &idx {
            ordered.push(tris[*i]);
        }
        tris.clear();
        Bvh { nodes, tris: ordered }
    }

    fn intersect(&self, o: V3, d: V3, tmax: f64, any: bool) -> Option<Hit> {
        if self.tris.is_empty() {
            return None;
        }
        let inv = v3(1.0 / d.x, 1.0 / d.y, 1.0 / d.z);
        let mut best: Option<Hit> = None;
        let mut tbest = tmax;
        let mut stack: [u32; 64] = [0; 64];
        let mut sp = 1usize;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if !slab(node.lo, node.hi, o, inv, tbest) {
                continue;
            }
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
                                    tbest = tt;
                                    best = Some(Hit { t: tt, u, v, tri: k });
                                    if any {
                                        return best;
                                    }
                                }
                            }
                        }
                    }
                    k += 1;
                }
            } else if sp + 2 <= 64 {
                // Visit the nearer child first.
                let l = node.start;
                let r = node.right;
                let ln = &self.nodes[l as usize];
                let rn = &self.nodes[r as usize];
                let dl = ln.lo.add(ln.hi).mul(0.5).sub(o).dot(d);
                let dr = rn.lo.add(rn.hi).mul(0.5).sub(o).dot(d);
                if dl < dr {
                    stack[sp] = r;
                    stack[sp + 1] = l;
                } else {
                    stack[sp] = l;
                    stack[sp + 1] = r;
                }
                sp += 2;
            }
        }
        best
    }
}

fn slab(lo: V3, hi: V3, o: V3, inv: V3, tmax: f64) -> bool {
    let mut t0 = (lo.x - o.x) * inv.x;
    let mut t1 = (hi.x - o.x) * inv.x;
    if t0 > t1 {
        let t = t0;
        t0 = t1;
        t1 = t;
    }
    let mut ty0 = (lo.y - o.y) * inv.y;
    let mut ty1 = (hi.y - o.y) * inv.y;
    if ty0 > ty1 {
        let t = ty0;
        ty0 = ty1;
        ty1 = t;
    }
    let mut tz0 = (lo.z - o.z) * inv.z;
    let mut tz1 = (hi.z - o.z) * inv.z;
    if tz0 > tz1 {
        let t = tz0;
        tz0 = tz1;
        tz1 = t;
    }
    let tn = fmax(t0, fmax(ty0, tz0));
    let tf = fmin(t1, fmin(ty1, tz1));
    // NaNs from 0 * inf compare false and keep the box (conservative).
    !(tn > tf * 1.0000001 + 1e-12) && tf > 0.0 && tn < tmax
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
            let t = q.x * 0.6 + q.z * 0.4 + 6.0 * fbm(q.mul(0.8), 6);
            let s = 0.5 + 0.5 * t.sin();
            s.powf(3.0)
        }
        "wood" => {
            let r = (q.x * q.x + q.y * q.y).sqrt() + 0.6 * fbm(q.mul(0.5), 4) + 0.15 * q.z;
            let f = r * 3.0;
            let ring = f - f.floor();
            smooth_t(ring) * 0.85 + 0.15 * fbm(q.mul(6.0), 3)
        }
        "gradient" => clamp(p.z * scale * 0.25 + 0.5, 0.0, 1.0),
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
}

fn eval_material(m: &Material, p: V3, n: V3) -> (Mat, V3) {
    let mut base = m.color;
    let mut rough = m.roughness;
    let mut nn = n;
    if !m.shader.is_empty() {
        let k = m.shader.as_str();
        let s = pattern(k, p, m.shader_scale);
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
    let kd = V3::splat(1.0).sub(f).mul(1.0 - m.metallic).mul(1.0 - m.transmission);
    let mut diff = m.base.hadamard(kd).mul(1.0 / PI);
    if m.sheen > 0.0 {
        let s = (1.0 - vh).powi(5) * m.sheen;
        diff = diff.add(m.base.mul(s / PI));
    }
    let mut out = diff.add(spec).mul(nl);
    if m.clearcoat > 0.0 {
        let ac = 0.05 * 0.05;
        let fc = 0.04 + 0.96 * (1.0 - vh).powi(5);
        let dc = ggx_d(nh, ac);
        let gc = smith_g1(nl, ac) * smith_g1(nv, ac);
        out = out.mul(1.0 - fc * m.clearcoat).add(V3::splat(m.clearcoat * fc * dc * gc / (4.0 * nv * nl + 1e-12) * nl));
    }
    out
}

/// Probability of the specular lobe when sampling.
fn spec_prob(m: &Mat, nv: f64) -> f64 {
    let f0 = V3::splat(0.04).lerp(m.base, m.metallic).lum();
    let fs = f0 + (1.0 - f0) * (1.0 - clamp(nv, 0.0, 1.0)).powi(5);
    let kd = (1.0 - m.metallic) * m.base.lum();
    clamp(fs / (fs + kd + 1e-6), 0.1, 0.95)
}

fn pdf_opaque(m: &Mat, n: V3, wo: V3, wi: V3) -> f64 {
    let nl = n.dot(wi);
    if nl <= 0.0 {
        return 0.0;
    }
    let ps = spec_prob(m, n.dot(wo));
    let h = wo.add(wi).norm();
    let a = m.rough * m.rough;
    let nh = fmax(n.dot(h), 0.0);
    let ph = ggx_d(nh, a) * nh / (4.0 * fmax(wo.dot(h), 1e-6));
    ps * ph + (1.0 - ps) * nl / PI
}

// ------------------------------------------------------------------ lights

struct LightSample {
    wi: V3,
    dist: f64,
    radiance: V3, // already divided by the pdf
    delta: bool,
    pdf: f64,
}

fn sample_light(l: &Light, p: V3, rng: &mut Rng) -> Option<LightSample> {
    match l.kind.as_str() {
        "sun" | "directional" => {
            // Cone of angular radius l.radius degrees around -dir.
            let c = (-1.0f64).max((deg(l.radius * 0.5)).cos());
            let z = 1.0 - rng.f() * (1.0 - c);
            let st = (1.0 - z * z).max(0.0).sqrt();
            let phi = 2.0 * PI * rng.f();
            let axis = l.dir.neg();
            let (t, b) = onb(axis);
            let wi = t.mul(st * phi.cos()).add(b.mul(st * phi.sin())).add(axis.mul(z)).norm();
            Some(LightSample { wi, dist: 1e30, radiance: l.color.mul(l.power), delta: true, pdf: 0.0 })
        }
        "area" => {
            let (t, b) = onb(l.dir);
            let s = l.size;
            let q = l.pos.add(t.mul((rng.f() - 0.5) * s)).add(b.mul((rng.f() - 0.5) * s));
            let d = q.sub(p);
            let dist2 = d.len2();
            let dist = dist2.sqrt();
            let wi = d.mul(1.0 / dist);
            let cos_l = -wi.dot(l.dir);
            if cos_l <= 0.0 {
                return None;
            }
            // Radiance of a Lambertian emitter of power P and area A: P / (pi A).
            let area = s * s;
            let le = l.power / (PI * area);
            let pdf = dist2 / (cos_l * area);
            Some(LightSample { wi, dist: dist - 1e-4, radiance: l.color.mul(le / pdf), delta: false, pdf })
        }
        _ => {
            // Point or spot, optionally with a spherical radius (soft shadows).
            let mut c = l.pos;
            if l.radius > 0.0 {
                let u = rng.f() * 2.0 - 1.0;
                let phi = 2.0 * PI * rng.f();
                let st = (1.0 - u * u).max(0.0).sqrt();
                c = c.add(v3(st * phi.cos(), st * phi.sin(), u).mul(l.radius));
            }
            let d = c.sub(p);
            let dist2 = d.len2();
            let dist = dist2.sqrt();
            let wi = d.mul(1.0 / dist);
            let mut i = l.power / (4.0 * PI * dist2);
            if l.kind == "spot" {
                let ca = wi.neg().dot(l.dir);
                let outer = deg(l.angle * 0.5).cos();
                let inner = deg(l.angle * 0.5 * (1.0 - l.blend)).cos();
                if ca <= outer {
                    return None;
                }
                let s = clamp((ca - outer) / fmax(inner - outer, 1e-6), 0.0, 1.0);
                i *= smooth_t(s) * 4.0; // keep spot power comparable to Blender's
            }
            Some(LightSample { wi, dist: dist - 1e-4, radiance: l.color.mul(i), delta: true, pdf: 0.0 })
        }
    }
}

fn sky(w: &World, d: V3, sun_visible: bool) -> V3 {
    let z = d.z;
    let c = if z >= 0.0 {
        let t = z.powf(0.6);
        w.horizon.lerp(w.top, t)
    } else {
        let t = (-z).powf(0.4);
        w.horizon.lerp(w.bottom, t)
    };
    let mut col = c.mul(w.strength);
    if w.sun_strength > 0.0 && sun_visible {
        let cosr = deg(w.sun_size * 0.5).cos();
        let s = d.dot(w.sun_dir);
        if s > cosr {
            col = col.add(w.sun_color.mul(w.sun_strength * 30.0));
        }
    }
    col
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
    lights: &'a Vec<Light>,
    world: &'a World,
    ground: Option<(f64, usize)>,
    bounces: usize,
}

fn intersect_scene(c: &Ctx, o: V3, d: V3, tmax: f64) -> Option<(f64, Surf)> {
    let mut best_t = tmax;
    let mut surf: Option<Surf> = None;
    if let Some(h) = c.bvh.intersect(o, d, tmax, false) {
        let t = &c.bvh.tris[h.tri];
        let p = o.add(d.mul(h.t));
        let w = 1.0 - h.u - h.v;
        let ng = t.e1.cross(t.e2).norm();
        let mut n = t.n0.mul(w).add(t.n1.mul(h.u)).add(t.n2.mul(h.v)).norm();
        let front = ng.dot(d) < 0.0;
        let ngf = if front { ng } else { ng.neg() };
        if n.dot(ngf) < 0.0 {
            n = n.neg();
        }
        best_t = h.t;
        surf = Some(Surf { p, n, ng: ngf, front, mat: t.mat as usize });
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

fn occluded(c: &Ctx, o: V3, d: V3, tmax: f64) -> bool {
    if let Some((gz, _)) = c.ground {
        if d.z.abs() > 1e-12 {
            let t = (gz - o.z) / d.z;
            if t > 1e-7 && t < tmax {
                return true;
            }
        }
    }
    c.bvh.intersect(o, d, tmax, true).is_some()
}

/// Shadow ray that lets light through transmissive surfaces (cheap caustic
/// approximation for glass): returns the transmittance.
fn shadow(c: &Ctx, mut o: V3, d: V3, mut tmax: f64) -> V3 {
    let mut tr = V3::splat(1.0);
    let mut k = 0;
    while k < 8 {
        match intersect_scene(c, o, d, tmax) {
            None => return tr,
            Some((t, s)) => {
                let m = &c.mats[s.mat];
                if m.transmission <= 0.0 && m.alpha >= 1.0 {
                    return V3::zero();
                }
                let pass = fmax(m.transmission, 1.0 - m.alpha);
                tr = tr.hadamard(V3::splat(1.0 - pass).add(m.color.mul(pass)));
                tr = tr.mul(pass);
                o = s.p.add(d.mul(1e-5));
                tmax -= t;
                if tr.max_comp() < 1e-3 {
                    return V3::zero();
                }
            }
        }
        k += 1;
    }
    tr
}

/// Returns (radiance, first-hit albedo, first-hit normal).
fn trace(c: &Ctx, mut o: V3, mut d: V3, rng: &mut Rng) -> (V3, V3, V3) {
    let mut l = V3::zero();
    let mut beta = V3::splat(1.0);
    let mut albedo = V3::zero();
    let mut normal = V3::zero();
    let mut specular_bounce = true;
    let mut bounce = 0;
    loop {
        let hit = intersect_scene(c, o, d, 1e30);
        let (_, s) = match hit {
            None => {
                let sk = sky(c.world, d, specular_bounce);
                // The world sun disk is sampled directly at diffuse bounces.
                l = l.add(beta.hadamard(sk));
                if bounce == 0 {
                    albedo = sk;
                    normal = d.neg();
                }
                break;
            }
            Some(h) => h,
        };
        let raw = &c.mats[s.mat];
        let (m, n) = eval_material(raw, s.p, s.n);
        let n = if n.dot(s.ng) < 0.0 { s.n } else { n };
        if bounce == 0 {
            albedo = m.base;
            normal = n;
        }
        // Emission.
        if m.emit.max_comp() > 0.0 && s.front {
            l = l.add(beta.hadamard(m.emit));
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
            if rng.f() < f {
                d = h.mul(2.0 * cos_i).sub(wo).norm();
                beta = beta.hadamard(V3::splat(1.0));
            } else {
                // Refract.
                let k = 1.0 / eta;
                let c2 = 1.0 - k * k * (1.0 - cos_i * cos_i);
                if c2 < 0.0 {
                    d = h.mul(2.0 * cos_i).sub(wo).norm();
                } else {
                    d = wo.neg().mul(k).add(h.mul(k * cos_i - c2.sqrt())).norm();
                    if s.front {
                        beta = beta.hadamard(m.base);
                    }
                }
            }
            o = s.p.add(d.mul(eps));
            specular_bounce = true;
            bounce += 1;
            continue;
        }
        // Direct lighting (next-event estimation).
        let po = s.p.add(s.ng.mul(eps));
        for lt in c.lights.iter() {
            if let Some(ls) = sample_light(lt, s.p, rng) {
                let f = eval_opaque(&m, n, wo, ls.wi);
                if f.max_comp() > 0.0 && ls.wi.dot(s.ng) > 0.0 {
                    let tr = shadow(c, po, ls.wi, ls.dist);
                    if tr.max_comp() > 0.0 {
                        let mut wgt = 1.0;
                        if !ls.delta {
                            // MIS against BSDF sampling of the (invisible) area light: not needed.
                            wgt = 1.0;
                        }
                        let _ = ls.pdf;
                        l = l.add(beta.hadamard(f).hadamard(ls.radiance).hadamard(tr).mul(wgt));
                    }
                }
            }
        }
        if c.world.sun_strength > 0.0 {
            let lt = Light {
                kind: String::from("sun"),
                pos: V3::zero(),
                dir: c.world.sun_dir.neg(),
                color: c.world.sun_color,
                power: c.world.sun_strength,
                radius: c.world.sun_size,
                angle: 0.0,
                blend: 0.0,
                size: 0.0,
            };
            if let Some(ls) = sample_light(&lt, s.p, rng) {
                let f = eval_opaque(&m, n, wo, ls.wi);
                if f.max_comp() > 0.0 && ls.wi.dot(s.ng) > 0.0 {
                    let tr = shadow(c, po, ls.wi, ls.dist);
                    l = l.add(beta.hadamard(f).hadamard(ls.radiance).hadamard(tr));
                }
            }
        }
        // Sample the BSDF for the next direction.
        let ps = spec_prob(&m, n.dot(wo));
        let pick_spec = rng.f() < ps;
        let wi = if pick_spec {
            let a = m.rough * m.rough;
            let h = ggx_sample_h(n, a, rng.f(), rng.f());
            h.mul(2.0 * wo.dot(h)).sub(wo).norm()
        } else {
            cosine_sample(n, rng.f(), rng.f())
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
        // Without NEE for the sky, a mirror-like bounce sees the sun disk;
        // diffuse bounces would double count it, so suppress it there.
        specular_bounce = pick_spec && m.rough < 0.2;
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
        mk("area", c.add(v3(-2.2, -2.6, 2.8).mul(r)), 900.0 * s, r * 1.6, v3(1.0, 0.96, 0.9)),
        mk("area", c.add(v3(3.0, -1.6, 1.2).mul(r)), 300.0 * s, r * 2.0, v3(0.85, 0.9, 1.0)),
        mk("area", c.add(v3(0.6, 3.0, 2.4).mul(r)), 500.0 * s, r * 1.2, v3(1.0, 1.0, 1.0)),
    ]
}

pub fn render(sc: &Scene, parts: &Vec<&Mesh>) -> Image {
    let rs = &sc.render;
    let w = if rs.width < 8 { 8 } else { rs.width };
    let h = if rs.height < 8 { 8 } else { rs.height };
    let t_start = std::time::Instant::now();
    // Build geometry.
    let mut tris: Vec<Tri> = Vec::new();
    let mut mats: Vec<Material> = Vec::new();
    let mut lo = V3::splat(1e300);
    let mut hi = V3::splat(-1e300);
    for m in parts {
        let sh = shade(m);
        let mi = mats.len() as u32;
        mats.push(m.mat.clone());
        let mut k = 0;
        while k + 2 < sh.idx.len() {
            let a = sh.idx[k] as usize;
            let b = sh.idx[k + 1] as usize;
            let cc = sh.idx[k + 2] as usize;
            let p0 = sh.pos[a];
            lo = lo.min(p0).min(sh.pos[b]).min(sh.pos[cc]);
            hi = hi.max(p0).max(sh.pos[b]).max(sh.pos[cc]);
            tris.push(Tri {
                p0,
                e1: sh.pos[b].sub(p0),
                e2: sh.pos[cc].sub(p0),
                n0: sh.nrm[a],
                n1: sh.nrm[b],
                n2: sh.nrm[cc],
                mat: mi,
            });
            k += 3;
        }
    }
    if tris.is_empty() {
        lo = V3::splat(-1.0);
        hi = V3::splat(1.0);
    }
    let ntris = tris.len();
    let bvh = Bvh::build(tris);
    let t_bvh = t_start.elapsed().as_secs_f64() * 1000.0;
    let ground = if rs.ground {
        mats.push(rs.ground_mat.clone());
        Some((lo.z, mats.len() - 1))
    } else {
        None
    };
    let lights = if sc.lights.is_empty() && sc.world.sun_strength <= 0.0 {
        studio_rig(lo, hi)
    } else {
        sc.lights.clone()
    };
    let cam = frame_camera(sc, lo, hi, w as f64 / h as f64);
    let ctx = Ctx { bvh: &bvh, mats: &mats, lights: &lights, world: &sc.world, ground, bounces: rs.bounces };
    let spp = if rs.spp < 1 { 1 } else { rs.spp };
    let threads = if rs.threads > 0 {
        rs.threads
    } else {
cpu_count()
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
        color = denoise(&color, &alb, &nrm, w, h, spp);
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
fn denoise(c: &Vec<V3>, alb: &Vec<V3>, nrm: &Vec<V3>, w: usize, h: usize, spp: usize) -> Vec<V3> {
    let n = w * h;
    let mut irr: Vec<V3> = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        let a = alb[i];
        irr.push(v3(c[i].x / fmax(a.x, 0.01), c[i].y / fmax(a.y, 0.01), c[i].z / fmax(a.z, 0.01)));
        i += 1;
    }
    let kernel = [1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0];
    let iters = if spp >= 256 { 2 } else if spp >= 64 { 3 } else { 4 };
    let sigma_c = 0.6 * (16.0 / (spp as f64)).sqrt().max(0.15);
    let mut cur = irr;
    let mut it = 0;
    while it < iters {
        let step = 1usize << it;
        let mut next = vec![V3::zero(); n];
        let mut y = 0;
        while y < h {
            let mut x = 0;
            while x < w {
                let ci = y * w + x;
                let p = cur[ci];
                let pn = nrm[ci];
                let pa = alb[ci];
                let pl = p.lum();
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
                                let wn = fmax(pn.dot(nrm[qi]), 0.0).powf(32.0);
                                let da = pa.sub(alb[qi]).len2();
                                let wa = (-da / 0.02).exp();
                                let dl = (pl - q.lum()).abs() / (sigma_c * (pl + 0.05));
                                let wl = (-dl * dl).exp();
                                let wgt = kernel[dx] * kernel[dy] * wn * wa * wl;
                                sum = sum.add(q.mul(wgt));
                                ws += wgt;
                            }
                            dx += 1;
                        }
                    }
                    dy += 1;
                }
                next[ci] = if ws > 1e-12 { sum.mul(1.0 / ws) } else { p };
                x += 1;
            }
            y += 1;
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

/// CPUs this process may use: the affinity list, capped by a cgroup CPU
/// quota when one is set. A light stand-in for available_parallelism, which
/// links ~14 KB of cgroup discovery code.
fn cpu_count() -> usize {
    let mut n = 0usize;
    if let Ok(st) = std::fs::read_to_string("/proc/self/status") {
        for line in st.lines() {
            if line.starts_with("Cpus_allowed_list:") {
                for r in line[18..].trim().split(',') {
                    let mut it = r.split('-');
                    let a = it.next().unwrap_or("").trim().parse::<usize>();
                    let b = match it.next() {
                        Some(x) => x.trim().parse::<usize>(),
                        None => a.clone(),
                    };
                    if let (Ok(a), Ok(b)) = (a, b) {
                        if b >= a {
                            n += b - a + 1;
                        }
                    }
                }
            }
        }
    }
    if n == 0 {
        n = 4;
    }
    if let Ok(cg) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in cg.lines() {
            let mut files: Vec<String> = Vec::new();
            if line.starts_with("0::") {
                files.push(format!("/sys/fs/cgroup{}/cpu.max", &line[3..]));
            } else if line.contains(":cpu,cpuacct:") || line.contains(":cpu:") {
                let p = &line[line.rfind(':').unwrap_or(0) + 1..];
                files.push(format!("/sys/fs/cgroup/cpu{}/cpu.cfs_quota_us", p));
                files.push(format!("/sys/fs/cgroup/cpu{}/cpu.cfs_period_us", p));
            }
            let mut vals: Vec<f64> = Vec::new();
            for f in &files {
                if let Ok(t) = std::fs::read_to_string(f) {
                    for w in t.split_whitespace() {
                        vals.push(match w.parse::<i64>() {
                            Ok(v) => v as f64,
                            Err(_) => -1.0,
                        });
                    }
                }
            }
            if vals.len() >= 2 && vals[0] > 0.0 && vals[1] > 0.0 {
                let lim = (vals[0] / vals[1]) as usize;
                let lim = if lim < 1 { 1 } else { lim };
                if lim < n {
                    n = lim;
                }
            }
        }
    }
    n
}
