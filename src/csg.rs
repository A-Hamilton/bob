// Constructive solid geometry on polygon meshes with BSP trees, followed by
// vertex welding and T-junction repair so results are watertight manifolds.

use crate::math::*;
use crate::mesh::*;

const EPS: f64 = 1e-7;

#[derive(Clone)]
struct Poly {
    v: Vec<V3>,
    n: V3,
    w: f64,
    /// Index of the source polygon this fragment came from.
    id: u32,
}

impl Poly {
    #[inline]
    fn from_pts(v: Vec<V3>) -> Option<Poly> {
        // Newell normal for robustness.
        let mut n = V3::zero();
        let k = v.len();
        let mut i = 0;
        while i < k {
            let a = v[i];
            let b = v[(i + 1) % k];
            n.x += (a.y - b.y) * (a.z + b.z);
            n.y += (a.z - b.z) * (a.x + b.x);
            n.z += (a.x - b.x) * (a.y + b.y);
            i += 1;
        }
        if n.len() < 1e-20 {
            return None;
        }
        let n = n.norm();
        let mut c = V3::zero();
        for p in &v {
            c = c.add(*p);
        }
        c = c.mul(1.0 / (k as f64));
        Some(Poly { w: n.dot(c), n, v, id: u32::MAX })
    }
    fn flip(&mut self) {
        self.v.reverse();
        self.n = self.n.neg();
        self.w = -self.w;
    }
}

struct Plane {
    n: V3,
    w: f64,
}

const COPLANAR: u8 = 0;
const FRONT: u8 = 1;
const BACK: u8 = 2;
const SPANNING: u8 = 3;

/// Splits `p` by the plane, pushing pieces into the four lists.
fn split(
    pl: &Plane,
    p: Poly,
    cof: &mut Vec<Poly>,
    cob: &mut Vec<Poly>,
    front: &mut Vec<Poly>,
    back: &mut Vec<Poly>,
) {
    let mut ptype = 0u8;
    let k = p.v.len();
    let mut types: Vec<u8> = Vec::with_capacity(k);
    let mut i = 0;
    while i < k {
        let t = pl.n.dot(p.v[i]) - pl.w;
        let ty = if t < -EPS {
            BACK
        } else if t > EPS {
            FRONT
        } else {
            COPLANAR
        };
        ptype |= ty;
        types.push(ty);
        i += 1;
    }
    if ptype == COPLANAR {
        if pl.n.dot(p.n) > 0.0 {
            cof.push(p);
        } else {
            cob.push(p);
        }
    } else if ptype == FRONT {
        front.push(p);
    } else if ptype == BACK {
        back.push(p);
    } else {
        let mut f: Vec<V3> = Vec::new();
        let mut b: Vec<V3> = Vec::new();
        let mut i = 0;
        while i < k {
            let j = (i + 1) % k;
            let ti = types[i];
            let tj = types[j];
            let vi = p.v[i];
            let vj = p.v[j];
            if ti != BACK {
                f.push(vi);
            }
            if ti != FRONT {
                b.push(vi);
            }
            if (ti | tj) == SPANNING {
                let t = (pl.w - pl.n.dot(vi)) / pl.n.dot(vj.sub(vi));
                let v = vi.lerp(vj, t);
                f.push(v);
                b.push(v);
            }
            i += 1;
        }
        if f.len() >= 3 {
            front.push(Poly { v: f, n: p.n, w: p.w, id: p.id });
        }
        if b.len() >= 3 {
            back.push(Poly { v: b, n: p.n, w: p.w, id: p.id });
        }
    }
}

struct Node {
    plane: Option<Plane>,
    front: usize, // 0 = none (index 0 is never a child)
    back: usize,
    polys: Vec<Poly>,
}

struct Bsp {
    nodes: Vec<Node>,
    /// Bounding box of all polygons in each node's subtree.
    boxes: Vec<(V3, V3)>,
}

impl Bsp {
    fn new(polys: Vec<Poly>) -> Bsp {
        let mut b = Bsp { nodes: Vec::new(), boxes: Vec::new() };
        b.nodes.push(Node { plane: None, front: 0, back: 0, polys: Vec::new() });
        b.build(0, polys);
        b.compute_boxes();
        b
    }

    fn compute_boxes(&mut self) {
        let n = self.nodes.len();
        self.boxes = vec![(V3::splat(1e300), V3::splat(-1e300)); n];
        // Children always have larger indices than their parent.
        let mut i = n;
        while i > 0 {
            i -= 1;
            let mut lo = V3::splat(1e300);
            let mut hi = V3::splat(-1e300);
            for p in &self.nodes[i].polys {
                for v in &p.v {
                    lo = lo.min(*v);
                    hi = hi.max(*v);
                }
            }
            let f = self.nodes[i].front;
            let b = self.nodes[i].back;
            if f != 0 {
                lo = lo.min(self.boxes[f].0);
                hi = hi.max(self.boxes[f].1);
            }
            if b != 0 {
                lo = lo.min(self.boxes[b].0);
                hi = hi.max(self.boxes[b].1);
            }
            self.boxes[i] = (lo, hi);
        }
    }

    /// Whether point p is outside the solid, walking down from node id.
    fn point_outside(&self, mut id: usize, p: V3) -> bool {
        loop {
            let node = &self.nodes[id];
            let pl = match node.plane.as_ref() {
                Some(pl) => pl,
                None => return true,
            };
            let d = pl.n.dot(p) - pl.w;
            if d >= 0.0 {
                if node.front == 0 {
                    return true;
                }
                id = node.front;
            } else {
                if node.back == 0 {
                    return false;
                }
                id = node.back;
            }
        }
    }

    fn new_node(&mut self) -> usize {
        self.nodes.push(Node { plane: None, front: 0, back: 0, polys: Vec::new() });
        self.nodes.len() - 1
    }

    fn build(&mut self, root: usize, polys: Vec<Poly>) {
        // Iterative to keep the stack flat.
        let mut work: Vec<(usize, Vec<Poly>)> = vec![(root, polys)];
        while let Some((id, ps)) = work.pop() {
            if ps.is_empty() {
                continue;
            }
            if self.nodes[id].plane.is_none() {
                let p0 = &ps[0];
                self.nodes[id].plane = Some(Plane { n: p0.n, w: p0.w });
            }
            let mut cof = Vec::new();
            let mut cob = Vec::new();
            let mut fr = Vec::new();
            let mut bk = Vec::new();
            {
                let pl = self.nodes[id].plane.as_ref().unwrap();
                let pl = Plane { n: pl.n, w: pl.w };
                for p in ps {
                    split(&pl, p, &mut cof, &mut cob, &mut fr, &mut bk);
                }
            }
            for p in cof {
                self.nodes[id].polys.push(p);
            }
            for p in cob {
                self.nodes[id].polys.push(p);
            }
            if !fr.is_empty() {
                if self.nodes[id].front == 0 {
                    let n = self.new_node();
                    self.nodes[id].front = n;
                }
                work.push((self.nodes[id].front, fr));
            }
            if !bk.is_empty() {
                if self.nodes[id].back == 0 {
                    let n = self.new_node();
                    self.nodes[id].back = n;
                }
                work.push((self.nodes[id].back, bk));
            }
        }
    }

    fn invert(&mut self) {
        // Boxes are unchanged by inversion.
        for node in self.nodes.iter_mut() {
            for p in node.polys.iter_mut() {
                p.flip();
            }
            if let Some(pl) = node.plane.as_mut() {
                pl.n = pl.n.neg();
                pl.w = -pl.w;
            }
            let t = node.front;
            node.front = node.back;
            node.back = t;
        }
    }

    /// Removes the parts of `polys` that are inside this tree's solid.
    fn clip_polys(&self, id: usize, polys: Vec<Poly>) -> Vec<Poly> {
        let mut out = Vec::new();
        let mut work: Vec<(usize, Vec<Poly>)> = vec![(id, polys)];
        while let Some((nid, ps)) = work.pop() {
            let node = &self.nodes[nid];
            let pl = match node.plane.as_ref() {
                Some(p) => Plane { n: p.n, w: p.w },
                None => {
                    for p in ps {
                        out.push(p);
                    }
                    continue;
                }
            };
            let mut fr = Vec::new();
            let mut bk = Vec::new();
            let mut cof = Vec::new();
            let mut cob = Vec::new();
            let (blo, bhi) = if nid < self.boxes.len() { self.boxes[nid] } else { (V3::splat(-1e300), V3::splat(1e300)) };
            let pad = 1e-6 * (1.0 + bhi.sub(blo).len().min(1e6));
            for p in ps {
                // A polygon away from every surface in this subtree is wholly
                // inside or outside it: classify it by one point.
                let (plo, phi) = poly_box(&p);
                if !boxes_overlap(plo, phi, blo, bhi, pad) {
                    let mut c = V3::zero();
                    for v in &p.v {
                        c = c.add(*v);
                    }
                    c = c.mul(1.0 / p.v.len() as f64);
                    if self.point_outside(nid, c) {
                        out.push(p);
                    }
                    continue;
                }
                split(&pl, p, &mut cof, &mut cob, &mut fr, &mut bk);
            }
            for p in cof {
                fr.push(p);
            }
            for p in cob {
                bk.push(p);
            }
            if node.front != 0 {
                work.push((node.front, fr));
            } else {
                for p in fr {
                    out.push(p);
                }
            }
            if node.back != 0 {
                work.push((node.back, bk));
            }
        }
        out
    }

    fn clip_to(&mut self, other: &Bsp) {
        let mut i = 0;
        while i < self.nodes.len() {
            let ps = std::mem::take(&mut self.nodes[i].polys);
            self.nodes[i].polys = other.clip_polys(0, ps);
            i += 1;
        }
    }

    fn all(&self) -> Vec<Poly> {
        let mut out = Vec::new();
        for n in &self.nodes {
            for p in &n.polys {
                out.push(p.clone());
            }
        }
        out
    }
}

/// Convex polygons of a mesh, each with the index of its face.
fn to_polys(m: &Mesh) -> Vec<(Poly, usize)> {
    let mut out = Vec::with_capacity(m.faces.len());
    let mut single = Mesh::new();
    let mut fi = 0;
    while fi < m.faces.len() {
        let f = &m.faces[fi];
        if f.len() > 3 && !face_is_convex(m, f) {
            // BSP splitting assumes convex polygons.
            single.verts.clear();
            single.faces.clear();
            for i in f {
                single.verts.push(m.verts[*i as usize]);
            }
            let mut idx = Vec::new();
            let mut i = 0;
            while i < f.len() {
                idx.push(i as u32);
                i += 1;
            }
            single.faces.push(idx);
            let (vs, ts) = single.tri_mesh();
            for t in ts {
                let v = vec![vs[t[0] as usize], vs[t[1] as usize], vs[t[2] as usize]];
                if let Some(p) = Poly::from_pts(v) {
                    out.push((p, fi));
                }
            }
        } else {
            let mut v = Vec::with_capacity(f.len());
            for i in f {
                v.push(m.verts[*i as usize]);
            }
            if let Some(p) = Poly::from_pts(v) {
                out.push((p, fi));
            }
        }
        fi += 1;
    }
    out
}

fn from_polys(polys: Vec<Poly>, mat: &Material, smooth: f64) -> Mesh {
    let mut m = Mesh::new();
    m.mat = mat.clone();
    m.smooth = smooth;
    for p in polys {
        let mut f = Vec::with_capacity(p.v.len());
        for v in p.v {
            f.push(m.add_vert(v));
        }
        m.faces.push(f);
    }
    cleanup(&mut m);
    m
}

#[derive(Clone, Copy, PartialEq)]
pub enum Op {
    Union,
    Subtract,
    Intersect,
}

fn bbox_overlap(a: &Mesh, b: &Mesh) -> bool {
    let (alo, ahi) = a.bbox();
    let (blo, bhi) = b.bbox();
    !(ahi.x < blo.x - EPS
        || bhi.x < alo.x - EPS
        || ahi.y < blo.y - EPS
        || bhi.y < alo.y - EPS
        || ahi.z < blo.z - EPS
        || bhi.z < alo.z - EPS)
}

fn poly_area(p: &Poly) -> f64 {
    let mut s = V3::zero();
    let k = p.v.len();
    let mut i = 1;
    while i + 1 < k {
        s = s.add(p.v[i].sub(p.v[0]).cross(p.v[i + 1].sub(p.v[0])));
        i += 1;
    }
    s.len() * 0.5
}

#[inline]
fn poly_box(p: &Poly) -> (V3, V3) {
    let mut lo = V3::splat(1e300);
    let mut hi = V3::splat(-1e300);
    for v in &p.v {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }
    (lo, hi)
}

#[inline]
fn boxes_overlap(alo: V3, ahi: V3, blo: V3, bhi: V3, pad: f64) -> bool {
    !(ahi.x < blo.x - pad || bhi.x < alo.x - pad || ahi.y < blo.y - pad || bhi.y < alo.y - pad || ahi.z < blo.z - pad || bhi.z < alo.z - pad)
}

/// Uniform grid over polygon boxes, for overlap queries.
struct Grid {
    lo: V3,
    cell: V3,
    n: usize,
    cells: Vec<Vec<u32>>,
    boxes: Vec<(V3, V3)>,
}

impl Grid {
    fn new(boxes: Vec<(V3, V3)>) -> Grid {
        let mut lo = V3::splat(1e300);
        let mut hi = V3::splat(-1e300);
        for (a, b) in &boxes {
            lo = lo.min(*a);
            hi = hi.max(*b);
        }
        let count = boxes.len();
        let mut n = 1;
        while n * n * n < count && n < 48 {
            n += 1;
        }
        let ext = hi.sub(lo).max(V3::splat(1e-9));
        let cell = v3(ext.x / n as f64, ext.y / n as f64, ext.z / n as f64);
        let mut g = Grid { lo, cell, n, cells: vec![Vec::new(); n * n * n], boxes };
        let mut i = 0;
        while i < g.boxes.len() {
            let (a, b) = g.boxes[i];
            let (x0, y0, z0) = g.coord(a);
            let (x1, y1, z1) = g.coord(b);
            let mut z = z0;
            while z <= z1 {
                let mut y = y0;
                while y <= y1 {
                    let mut x = x0;
                    while x <= x1 {
                        g.cells[(z * n + y) * n + x].push(i as u32);
                        x += 1;
                    }
                    y += 1;
                }
                z += 1;
            }
            i += 1;
        }
        g
    }
    #[inline]
    fn coord(&self, p: V3) -> (usize, usize, usize) {
        let f = |v: f64, lo: f64, c: f64| -> usize {
            let k = ((v - lo) / c).floor();
            if k < 0.0 {
                0
            } else if k >= self.n as f64 {
                self.n - 1
            } else {
                k as usize
            }
        };
        (f(p.x, self.lo.x, self.cell.x), f(p.y, self.lo.y, self.cell.y), f(p.z, self.lo.z, self.cell.z))
    }
    fn any_overlap(&self, lo: V3, hi: V3, pad: f64) -> bool {
        if !boxes_overlap(lo, hi, self.lo, self.lo.add(self.cell.mul(self.n as f64)), pad) {
            return false;
        }
        let (x0, y0, z0) = self.coord(lo.sub(V3::splat(pad)));
        let (x1, y1, z1) = self.coord(hi.add(V3::splat(pad)));
        let n = self.n;
        let mut z = z0;
        while z <= z1 {
            let mut y = y0;
            while y <= y1 {
                let mut x = x0;
                while x <= x1 {
                    for i in &self.cells[(z * n + y) * n + x] {
                        let (a, b) = self.boxes[*i as usize];
                        if boxes_overlap(lo, hi, a, b, pad) {
                            return true;
                        }
                    }
                    x += 1;
                }
                y += 1;
            }
            z += 1;
        }
        false
    }
}

/// Point-in-solid by ray parity against a triangle list.
fn inside(p: V3, tris: &Vec<(V3, V3, V3)>) -> bool {
    let dirs = [v3(0.5773502, 0.5773503, 0.5773504), v3(-0.31, 0.83, -0.46), v3(0.71, -0.29, 0.64)];
    let mut votes = 0;
    for d0 in dirs.iter() {
        let d = d0.norm();
        let mut cnt = 0;
        for (a, b, c) in tris {
            let e1 = b.sub(*a);
            let e2 = c.sub(*a);
            let pv = d.cross(e2);
            let det = e1.dot(pv);
            if det.abs() < 1e-14 {
                continue;
            }
            let inv = 1.0 / det;
            let tv = p.sub(*a);
            let u = tv.dot(pv) * inv;
            if u < 0.0 || u > 1.0 {
                continue;
            }
            let qv = tv.cross(e1);
            let v = d.dot(qv) * inv;
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            if e2.dot(qv) * inv > 1e-9 {
                cnt += 1;
            }
        }
        if cnt % 2 == 1 {
            votes += 1;
        }
    }
    votes >= 2
}

fn tri_list(m: &Mesh) -> Vec<(V3, V3, V3)> {
    let (vs, ts) = m.tri_mesh();
    let mut out = Vec::with_capacity(ts.len());
    for t in ts {
        out.push((vs[t[0] as usize], vs[t[1] as usize], vs[t[2] as usize]));
    }
    out
}

/// Splits the polygons of `m` into those near the other solid (candidates
/// for exact clipping) and those whole inside or outside it.
/// Returns (all polys, candidate flags, inside flags).
fn classify(m: &Mesh, polys: &Vec<(Poly, usize)>, other_grid: &Grid, other_tris: &Vec<(V3, V3, V3)>, pad: f64) -> (Vec<bool>, Vec<bool>) {
    let n = polys.len();
    let mut cand = vec![false; n];
    let mut face_cand = vec![false; m.faces.len()];
    let mut i = 0;
    while i < n {
        let (lo, hi) = poly_box(&polys[i].0);
        if other_grid.any_overlap(lo, hi, pad) {
            cand[i] = true;
            face_cand[polys[i].1] = true;
        }
        i += 1;
    }
    // Components of non-candidate faces share one inside/outside answer.
    let nv = m.verts.len();
    let mut parent: Vec<usize> = (0..nv).collect();
    let mut fi = 0;
    while fi < m.faces.len() {
        if !face_cand[fi] {
            let f = &m.faces[fi];
            let r0 = uf_find(&mut parent, f[0] as usize);
            for v in f.iter().skip(1) {
                let r = uf_find(&mut parent, *v as usize);
                if r != r0 {
                    parent[r] = r0;
                }
            }
        }
        fi += 1;
    }
    let mut comp_state: Vec<u8> = vec![0; nv]; // 0 unknown, 1 inside, 2 outside
    let mut ins = vec![false; n];
    let mut i = 0;
    while i < n {
        if !cand[i] {
            let f = &m.faces[polys[i].1];
            let r = uf_find(&mut parent, f[0] as usize);
            if comp_state[r] == 0 {
                let p = &polys[i].0;
                let mut c = V3::zero();
                for v in &p.v {
                    c = c.add(*v);
                }
                c = c.mul(1.0 / p.v.len() as f64);
                comp_state[r] = if inside(c, other_tris) { 1 } else { 2 };
            }
            ins[i] = comp_state[r] == 1;
        }
        i += 1;
    }
    (cand, ins)
}

fn uf_find(p: &mut Vec<usize>, mut x: usize) -> usize {
    while p[x] != x {
        let g = p[p[x]];
        p[x] = g;
        x = g;
    }
    x
}

fn flip_all(ps: Vec<Poly>) -> Vec<Poly> {
    let mut out = ps;
    for p in out.iter_mut() {
        p.flip();
    }
    out
}

pub fn boolean(a: &Mesh, b: &Mesh, op: Op) -> Mesh {
    let prof = std::env::var("BOB_PROF").is_ok();
    let t0 = std::time::Instant::now();
    let r = boolean_checked(a, b, op, prof);
    if prof {
        eprintln!("boolean {:?}: {} + {} faces -> {} faces in {:.2}ms", op as u8, a.faces.len(), b.faces.len(), r.faces.len(), t0.elapsed().as_secs_f64() * 1000.0);
    }
    r
}

/// Local exact boolean first; falls back to the BSP boolean if the local
/// result of two closed inputs is not closed.
fn boolean_checked(a: &Mesh, b: &Mesh, op: Op, prof: bool) -> Mesh {
    if a.faces.is_empty() || b.faces.is_empty() || !bbox_overlap(a, b) {
        return boolean_impl(a, b, op, prof);
    }
    if std::env::var("BOB_BSP").is_err() {
        if let Some(r) = boolean_local(a, b, op) {
            if report(&r).watertight || !(report(a).watertight && report(b).watertight) {
                return r;
            }
            if prof {
                eprintln!("  local boolean not closed, falling back to BSP");
            }
        }
    }
    boolean_impl(a, b, op, prof)
}

fn boolean_impl(a: &Mesh, b: &Mesh, op: Op, prof: bool) -> Mesh {
    let t0 = std::time::Instant::now();
    if a.faces.is_empty() {
        return if op == Op::Union { b.clone() } else { a.clone() };
    }
    if b.faces.is_empty() {
        return if op == Op::Intersect { Mesh::new() } else { a.clone() };
    }
    if !bbox_overlap(a, b) {
        if op == Op::Union {
            let mut m = a.clone();
            m.append(b);
            return m;
        } else if op == Op::Subtract {
            return a.clone();
        } else {
            let mut m = Mesh::new();
            m.mat = a.mat.clone();
            return m;
        }
    }
    let (alo, ahi) = a.bbox();
    let (blo, bhi) = b.bbox();
    let scale = 1.0 + ahi.sub(alo).len() + bhi.sub(blo).len();
    let pad = 1e-6 * scale;
    let mut pa = to_polys(a);
    let mut pb = to_polys(b);
    let na = pa.len() as u32;
    let mut i = 0;
    while i < pa.len() {
        pa[i].0.id = i as u32;
        i += 1;
    }
    let mut i = 0;
    while i < pb.len() {
        pb[i].0.id = na + i as u32;
        i += 1;
    }
    let grid_a = Grid::new(pa.iter().map(|p| poly_box(&p.0)).collect());
    let grid_b = Grid::new(pb.iter().map(|p| poly_box(&p.0)).collect());
    let tris_a = tri_list(a);
    let tris_b = tri_list(b);
    let (cand_a, in_a) = classify(a, &pa, &grid_b, &tris_b, pad);
    let (cand_b, in_b) = classify(b, &pb, &grid_a, &tris_a, pad);
    if prof {
        eprintln!("  classify {:.2}ms cand {}/{} {}/{}", t0.elapsed().as_secs_f64() * 1000.0, cand_a.iter().filter(|x| **x).count(), cand_a.len(), cand_b.iter().filter(|x| **x).count(), cand_b.len());
    }
    let mut originals: Vec<Poly> = Vec::with_capacity(pa.len() + pb.len());
    for (p, _) in &pa {
        originals.push(p.clone());
    }
    for (p, _) in &pb {
        originals.push(p.clone());
    }
    let mut ca: Vec<Poly> = Vec::new();
    let mut cb: Vec<Poly> = Vec::new();
    let mut out: Vec<Poly> = Vec::new();
    let mut all_a: Vec<Poly> = Vec::with_capacity(pa.len());
    let mut all_b: Vec<Poly> = Vec::with_capacity(pb.len());
    let mut i = 0;
    for (p, _) in pa {
        all_a.push(p.clone());
        if cand_a[i] {
            ca.push(p);
        } else {
            let keep = match op {
                Op::Union | Op::Subtract => !in_a[i],
                Op::Intersect => in_a[i],
            };
            if keep {
                out.push(p);
            }
        }
        i += 1;
    }
    let mut i = 0;
    for (p, _) in pb {
        all_b.push(p.clone());
        if cand_b[i] {
            cb.push(p);
        } else {
            match op {
                Op::Union => {
                    if !in_b[i] {
                        out.push(p);
                    }
                }
                Op::Subtract => {
                    if in_b[i] {
                        let mut q = p;
                        q.flip();
                        out.push(q);
                    }
                }
                Op::Intersect => {
                    if in_b[i] {
                        out.push(p);
                    }
                }
            }
        }
        i += 1;
    }
    if !ca.is_empty() || !cb.is_empty() {
        let mut ta = Bsp::new(all_a);
        let mut tb = Bsp::new(all_b);
        match op {
            Op::Union => {
                let a1 = tb.clip_polys(0, ca);
                let b1 = ta.clip_polys(0, cb);
                let b2 = flip_all(ta.clip_polys(0, flip_all(b1)));
                out.extend(a1);
                out.extend(b2);
            }
            Op::Subtract => {
                ta.invert();
                let a1 = tb.clip_polys(0, flip_all(ca));
                let b1 = ta.clip_polys(0, cb);
                let b2 = flip_all(ta.clip_polys(0, flip_all(b1)));
                out.extend(flip_all(a1));
                out.extend(flip_all(b2));
            }
            Op::Intersect => {
                ta.invert();
                let b1 = ta.clip_polys(0, cb);
                tb.invert();
                let a1 = tb.clip_polys(0, flip_all(ca));
                let b2 = ta.clip_polys(0, flip_all(b1));
                out.extend(flip_all(a1));
                out.extend(flip_all(b2));
            }
        }
    }
    if prof {
        eprintln!("  bsp done {:.2}ms polys {}", t0.elapsed().as_secs_f64() * 1000.0, out.len());
    }
    let merged = merge_fragments(out, &originals, false);
    let r = from_polys(merged, &a.mat, a.smooth);
    if prof {
        eprintln!("  cleanup done {:.2}ms", t0.elapsed().as_secs_f64() * 1000.0);
    }
    r
}

/// Replaces the fragments of a source polygon by the polygon itself when
/// every fragment survived.
fn merge_fragments(ps: Vec<Poly>, originals: &Vec<Poly>, general: bool) -> Vec<Poly> {
    let n = originals.len();
    let mut area = vec![0.0f64; n];
    let mut count = vec![0usize; n];
    for p in &ps {
        if (p.id as usize) < n {
            area[p.id as usize] += poly_area(p);
            count[p.id as usize] += 1;
        }
    }
    let mut done = vec![false; n];
    let mut groups: Vec<Vec<Poly>> = vec![Vec::new(); n];
    let mut out = Vec::with_capacity(ps.len());
    for p in ps {
        let id = p.id as usize;
        if id < n && count[id] > 1 {
            let orig_area = poly_area(&originals[id]);
            if (area[id] - orig_area).abs() <= 1e-9 * fmax(orig_area, 1e-12) + 1e-15 {
                if !done[id] {
                    done[id] = true;
                    let mut q = originals[id].clone();
                    if q.n.dot(p.n) < 0.0 {
                        q.flip();
                    }
                    out.push(q);
                }
                continue;
            }
            groups[id].push(p);
            continue;
        }
        out.push(p);
    }
    // Partially kept polygons: merge their fragments into one outline.
    for g in groups {
        if g.is_empty() {
            continue;
        }
        if g.len() == 1 {
            out.extend(g);
            continue;
        }
        match merge_group(&g, general) {
            Some(polys) => {
                let n0 = g[0].n;
                let w0 = g[0].w;
                for v in polys {
                    out.push(Poly { v, n: n0, w: w0, id: g[0].id });
                }
            }
            None => out.extend(g),
        }
    }
    out
}

/// Outline of coplanar fragments whose union is one simple polygon.
fn merge_group(g: &Vec<Poly>, general: bool) -> Option<Vec<Vec<V3>>> {
    let mut m = Mesh::new();
    for p in g {
        let mut f = Vec::with_capacity(p.v.len());
        for v in &p.v {
            f.push(m.add_vert(*v));
        }
        m.faces.push(f);
    }
    let (lo, hi) = m.bbox();
    let eps = 1e-9 * fmax(1.0, hi.sub(lo).len());
    weld(&mut m, eps);
    fix_tjunctions(&mut m, eps);
    // Directed edges; cancel opposite pairs.
    let mut edges: Vec<(u32, u32)> = Vec::new();
    for f in &m.faces {
        let k = f.len();
        let mut i = 0;
        while i < k {
            edges.push((f[i], f[(i + 1) % k]));
            i += 1;
        }
    }
    let mut keyed: Vec<(u32, u32, usize)> = Vec::with_capacity(edges.len());
    let mut i = 0;
    while i < edges.len() {
        let (a, b) = edges[i];
        keyed.push(if a < b { (a, b, i) } else { (b, a, i) });
        i += 1;
    }
    {
        let mut ks: Vec<u64> = Vec::with_capacity(keyed.len());
        for x in &keyed {
            ks.push(pkey(x.0, x.1));
        }
        let ord = sort_order(&ks);
        let mut s: Vec<(u32, u32, usize)> = Vec::with_capacity(keyed.len());
        for i in &ord {
            s.push(keyed[*i]);
        }
        keyed = s;
    }
    let mut alive = vec![true; edges.len()];
    let mut i = 0;
    while i < keyed.len() {
        let mut j = i;
        while j < keyed.len() && keyed[j].0 == keyed[i].0 && keyed[j].1 == keyed[i].1 {
            j += 1;
        }
        // Cancel forward/backward pairs inside the run.
        let mut fwd: Vec<usize> = Vec::new();
        let mut bwd: Vec<usize> = Vec::new();
        let mut k = i;
        while k < j {
            let e = keyed[k].2;
            if edges[e].0 < edges[e].1 {
                fwd.push(e);
            } else {
                bwd.push(e);
            }
            k += 1;
        }
        while !fwd.is_empty() && !bwd.is_empty() {
            alive[fwd.pop().unwrap()] = false;
            alive[bwd.pop().unwrap()] = false;
        }
        i = j;
    }
    let rest: Vec<(u32, u32)> = edges.iter().zip(alive.iter()).filter(|(_, a)| **a).map(|(e, _)| *e).collect();
    if rest.len() < 3 {
        return None;
    }
    // Successors must be unique (no touching loops).
    let nv = m.verts.len();
    let mut next = vec![u32::MAX; nv];
    for (a, b) in &rest {
        if next[*a as usize] != u32::MAX {
            return None;
        }
        next[*a as usize] = *b;
    }
    let mut used = vec![false; nv];
    let mut loops: Vec<Vec<V3>> = Vec::new();
    let mut total = 0usize;
    for (a, _) in &rest {
        if used[*a as usize] {
            continue;
        }
        let start = *a;
        let mut l: Vec<V3> = Vec::new();
        let mut cur = start;
        loop {
            if cur == u32::MAX || used[cur as usize] {
                return None;
            }
            used[cur as usize] = true;
            l.push(m.verts[cur as usize]);
            cur = next[cur as usize];
            if cur == start {
                break;
            }
        }
        total += l.len();
        loops.push(l);
    }
    if total != rest.len() {
        return None;
    }
    let n0 = g[0].n;
    if loops.len() == 1 {
        let mut lm = Mesh::new();
        for v in &loops[0] {
            lm.add_vert(*v);
        }
        lm.faces.push((0..loops[0].len() as u32).collect());
        let nrm = lm.face_normal(&lm.faces[0]);
        if nrm.dot(n0) < 0.5 {
            return None;
        }
        // BSP clipping needs convex polygons (collinear points allowed).
        if face_is_convex(&lm, &lm.faces[0]) {
            return Some(vec![lm.verts]);
        }
        if !general {
            return None;
        }
    }
    if !general {
        return None;
    }
    triangulate_loops(loops, n0, eps)
}

/// Hertel-Mehlhorn: drop triangulation diagonals while pieces stay convex.
fn convex_merge(tris: Vec<Vec<usize>>, pts: &Vec<(f64, f64)>) -> Vec<Vec<usize>> {
    let mut polys = tris;
    let np = polys.len();
    let mut alive = vec![true; np];
    let mut owner: Vec<usize> = (0..np).collect();
    // Edges shared by exactly two triangles, in edge-key order.
    let mut ks: Vec<u64> = Vec::with_capacity(np * 3);
    let mut i = 0;
    while i < np {
        let t = &polys[i];
        let mut k = 0;
        while k < 3 {
            let a = t[k] as u32;
            let b = t[(k + 1) % 3] as u32;
            ks.push(if a < b { pkey(a, b) } else { pkey(b, a) });
            k += 1;
        }
        i += 1;
    }
    let ord = sort_order(&ks);
    let mut diags: Vec<((usize, usize), usize, usize)> = Vec::new();
    let mut i = 0;
    while i < ord.len() {
        let k = ks[ord[i]];
        let mut j = i + 1;
        while j < ord.len() && ks[ord[j]] == k {
            j += 1;
        }
        if j - i == 2 {
            diags.push((((k >> 32) as usize, (k & 0xffff_ffff) as usize), ord[i] / 3, ord[i + 1] / 3));
        }
        i = j;
    }
    let tol = 1e-12;
    for (e, p0, q0) in diags {
        let mut p = p0;
        while owner[p] != p {
            p = owner[p];
        }
        let mut q = q0;
        while owner[q] != q {
            q = owner[q];
        }
        if p == q || !alive[p] || !alive[q] {
            continue;
        }
        // Orient: P holds a->b, Q holds b->a.
        let find_dir = |poly: &Vec<usize>, a: usize, b: usize| -> Option<usize> {
            let k = poly.len();
            let mut i = 0;
            while i < k {
                if poly[i] == a && poly[(i + 1) % k] == b {
                    return Some(i);
                }
                i += 1;
            }
            None
        };
        let (a, b) = e;
        let (a, b, pi) = match find_dir(&polys[p], a, b) {
            Some(i) => (a, b, i),
            None => match find_dir(&polys[p], b, a) {
                Some(i) => (b, a, i),
                None => continue,
            },
        };
        let qi = match find_dir(&polys[q], b, a) {
            Some(i) => i,
            None => continue,
        };
        let pk = polys[p].len();
        let qk = polys[q].len();
        // P rotated to start at b and end at a; Q rotated to start at a and end at b.
        let mut merged: Vec<usize> = Vec::with_capacity(pk + qk - 2);
        let mut j = 0;
        while j < pk {
            merged.push(polys[p][(pi + 1 + j) % pk]);
            j += 1;
        }
        let mut j = 2;
        while j < qk {
            merged.push(polys[q][(qi + j) % qk]);
            j += 1;
        }
        // Convexity at a and b.
        let m = merged.len();
        let ia = pk - 1;
        let ib = 0;
        let ok_at = |i: usize| -> bool {
            let pv = pts[merged[(i + m - 1) % m]];
            let c = pts[merged[i]];
            let nx = pts[merged[(i + 1) % m]];
            let scale = ((c.0 - pv.0).abs() + (c.1 - pv.1).abs()) * ((nx.0 - c.0).abs() + (nx.1 - c.1).abs());
            cross2(pv, c, nx) >= -tol * scale
        };
        if !(ok_at(ia) && ok_at(ib)) {
            continue;
        }
        polys[p] = merged;
        alive[q] = false;
        owner[q] = p;
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < np {
        if alive[i] {
            out.push(polys[i].clone());
        }
        i += 1;
    }
    out
}

/// 2D coordinates of a point in the plane with normal `n`.
fn proj2(p: V3, n: V3) -> (f64, f64) {
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    if az >= ax && az >= ay {
        if n.z > 0.0 { (p.x, p.y) } else { (p.y, p.x) }
    } else if ax >= ay {
        if n.x > 0.0 { (p.y, p.z) } else { (p.z, p.y) }
    } else if n.y > 0.0 {
        (p.z, p.x)
    } else {
        (p.x, p.z)
    }
}

fn area2(l: &Vec<(f64, f64)>) -> f64 {
    let k = l.len();
    let mut s = 0.0;
    let mut i = 0;
    while i < k {
        let a = l[i];
        let b = l[(i + 1) % k];
        s += a.0 * b.1 - b.0 * a.1;
        i += 1;
    }
    s * 0.5
}

fn cross2(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

fn seg_cross(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    let d1 = cross2(a, b, c);
    let d2 = cross2(a, b, d);
    let d3 = cross2(c, d, a);
    let d4 = cross2(c, d, b);
    ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0)) && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
}

fn pt_in_loop(p: (f64, f64), l: &Vec<(f64, f64)>) -> bool {
    let k = l.len();
    let mut c = false;
    let mut i = 0;
    while i < k {
        let a = l[i];
        let b = l[(i + 1) % k];
        if (a.1 > p.1) != (b.1 > p.1) {
            let x = a.0 + (p.1 - a.1) / (b.1 - a.1) * (b.0 - a.0);
            if x > p.0 {
                c = !c;
            }
        }
        i += 1;
    }
    c
}

/// Triangulates coplanar outer loops (CCW about n) with holes (CW).
fn triangulate_loops(loops: Vec<Vec<V3>>, n: V3, _eps: f64) -> Option<Vec<Vec<V3>>> {
    // Drop collinear vertices.
    let mut loops3: Vec<Vec<V3>> = Vec::new();
    for l in loops {
        let k = l.len();
        let mut o: Vec<V3> = Vec::with_capacity(k);
        let mut i = 0;
        while i < k {
            let a = l[(i + k - 1) % k];
            let b = l[i];
            let c = l[(i + 1) % k];
            let cr = b.sub(a).cross(c.sub(b));
            if cr.len() > 1e-12 * (b.sub(a).len() * c.sub(b).len() + 1e-30) {
                o.push(b);
            }
            i += 1;
        }
        if o.len() >= 3 {
            loops3.push(o);
        }
    }
    let loops2: Vec<Vec<(f64, f64)>> = loops3.iter().map(|l| l.iter().map(|p| proj2(*p, n)).collect()).collect();
    let mut outers: Vec<usize> = Vec::new();
    let mut holes: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < loops2.len() {
        if area2(&loops2[i]) > 0.0 {
            outers.push(i);
        } else {
            holes.push(i);
        }
        i += 1;
    }
    let mut result: Vec<Vec<V3>> = Vec::new();
    let mut assigned = vec![usize::MAX; loops2.len()];
    for h in &holes {
        for o in &outers {
            if pt_in_loop(loops2[*h][0], &loops2[*o]) {
                // Pick the smallest containing outer.
                let cur = assigned[*h];
                if cur == usize::MAX || area2(&loops2[*o]) < area2(&loops2[cur]) {
                    assigned[*h] = *o;
                }
            }
        }
        if assigned[*h] == usize::MAX {
            return None;
        }
    }
    for o in &outers {
        let mut ring3: Vec<V3> = loops3[*o].clone();
        let mut ring2: Vec<(f64, f64)> = loops2[*o].clone();
        let mut hs: Vec<usize> = holes.iter().cloned().filter(|h| assigned[*h] == *o).collect();
        if hs.is_empty() {
            let mut lm = Mesh::new();
            for v in &ring3 {
                lm.add_vert(*v);
            }
            lm.faces.push((0..ring3.len() as u32).collect());
            if face_is_convex(&lm, &lm.faces[0]) {
                result.push(ring3);
                continue;
            }
        }
        // Bridge holes in order of decreasing max x.
        let maxx = |l: &Vec<(f64, f64)>| -> (usize, f64) {
            let mut bi = 0;
            let mut j = 1;
            while j < l.len() {
                if l[j].0 > l[bi].0 {
                    bi = j;
                }
                j += 1;
            }
            (bi, l[bi].0)
        };
        {
            let mut ks: Vec<u64> = Vec::with_capacity(hs.len());
            for h in &hs {
                ks.push(!fkey(maxx(&loops2[*h]).1));
            }
            let ord = sort_order(&ks);
            let mut s: Vec<usize> = Vec::with_capacity(hs.len());
            for i in &ord {
                s.push(hs[*i]);
            }
            hs = s;
        }
        let mut hi = 0;
        while hi < hs.len() {
            let h = hs[hi];
            let (hv, _) = maxx(&loops2[h]);
            let hp = loops2[h][hv];
            // Closest ring vertex visible from hp.
            let mut order: Vec<(f64, usize)> = Vec::new();
            let mut j = 0;
            while j < ring2.len() {
                let q = ring2[j];
                let d = (q.0 - hp.0) * (q.0 - hp.0) + (q.1 - hp.1) * (q.1 - hp.1);
                order.push((d, j));
                j += 1;
            }
            {
                let mut ks: Vec<u64> = Vec::with_capacity(order.len());
                for o in &order {
                    ks.push(fkey(o.0));
                }
                let ord = sort_order(&ks);
                let mut s: Vec<(f64, usize)> = Vec::with_capacity(order.len());
                for i in &ord {
                    s.push(order[*i]);
                }
                order = s;
            }
            let mut pick = usize::MAX;
            for (_, j) in &order {
                let q = ring2[*j];
                // Bridge must point into the ring's interior at q.
                let k = ring2.len();
                let pv = ring2[(*j + k - 1) % k];
                let nx = ring2[(*j + 1) % k];
                let convex_q = cross2(pv, q, nx) > 0.0;
                let inside_cone = if convex_q {
                    cross2(pv, q, hp) > 0.0 && cross2(q, nx, hp) > 0.0
                } else {
                    !(cross2(pv, q, hp) <= 0.0 && cross2(q, nx, hp) <= 0.0)
                };
                if !inside_cone {
                    continue;
                }
                let mut blocked = false;
                let mut e = 0;
                while e < k && !blocked {
                    blocked = seg_cross(hp, q, ring2[e], ring2[(e + 1) % k]);
                    e += 1;
                }
                for h2 in &hs[hi..] {
                    let l = &loops2[*h2];
                    let mut e = 0;
                    while e < l.len() && !blocked {
                        blocked = seg_cross(hp, q, l[e], l[(e + 1) % l.len()]);
                        e += 1;
                    }
                }
                if !blocked {
                    pick = *j;
                    break;
                }
            }
            if pick == usize::MAX {
                return None;
            }
            // Splice: ring[..=pick], hole from hv around back to hv, ring[pick..].
            let hl2 = &loops2[h];
            let hl3 = &loops3[h];
            let m = hl2.len();
            let mut n2: Vec<(f64, f64)> = Vec::with_capacity(ring2.len() + m + 2);
            let mut n3: Vec<V3> = Vec::with_capacity(ring2.len() + m + 2);
            let mut j = 0;
            while j <= pick {
                n2.push(ring2[j]);
                n3.push(ring3[j]);
                j += 1;
            }
            let mut t = 0;
            while t <= m {
                n2.push(hl2[(hv + t) % m]);
                n3.push(hl3[(hv + t) % m]);
                t += 1;
            }
            let mut j = pick;
            while j < ring2.len() {
                n2.push(ring2[j]);
                n3.push(ring3[j]);
                j += 1;
            }
            ring2 = n2;
            ring3 = n3;
            hi += 1;
        }
        // Ear clipping on the (possibly bridged) ring.
        let mut tris: Vec<Vec<usize>> = Vec::new();
        let mut idx: Vec<usize> = (0..ring2.len()).collect();
        let mut guard = 0;
        while idx.len() > 3 {
            guard += 1;
            if guard > 100000 {
                return None;
            }
            let k = idx.len();
            let mut found = false;
            let mut i = 0;
            while i < k {
                let ia = idx[(i + k - 1) % k];
                let ib = idx[i];
                let ic = idx[(i + 1) % k];
                let a = ring2[ia];
                let b = ring2[ib];
                let c = ring2[ic];
                if cross2(a, b, c) > 0.0 {
                    let mut inside = false;
                    let mut j = 0;
                    while j < k {
                        let q = ring2[idx[j]];
                        let same = |p: (f64, f64)| p.0 == q.0 && p.1 == q.1;
                        if !(same(a) || same(b) || same(c)) && cross2(a, b, q) >= 0.0 && cross2(b, c, q) >= 0.0 && cross2(c, a, q) >= 0.0 {
                            inside = true;
                            break;
                        }
                        j += 1;
                    }
                    if !inside {
                        tris.push(vec![ia, ib, ic]);
                        idx.remove(i);
                        found = true;
                        break;
                    }
                }
                i += 1;
            }
            if !found {
                return None;
            }
        }
        if idx.len() == 3 {
            tris.push(vec![idx[0], idx[1], idx[2]]);
        }
        for p in convex_merge(tris, &ring2) {
            result.push(p.iter().map(|i| ring3[*i]).collect());
        }
    }
    Some(result)
}

/// Weld, repair T-junctions and drop slivers.
pub fn cleanup(m: &mut Mesh) {
    let (lo, hi) = m.bbox();
    let diag = hi.sub(lo).len();
    let eps = 1e-7 * fmax(1.0, diag);
    weld(m, eps);
    fix_tjunctions(m, eps);
    weld(m, eps);
}

/// Inserts every vertex that lies on the interior of a face edge into that edge.
pub fn fix_tjunctions(m: &mut Mesh, eps: f64) {
    let n = m.verts.len();
    if n == 0 {
        return;
    }
    // Cell size: about the mean edge length, so an edge spans few cells.
    let mut total = 0.0;
    let mut count = 0usize;
    for f in &m.faces {
        let k = f.len();
        let mut i = 0;
        while i < k {
            total += m.verts[f[(i + 1) % k] as usize].sub(m.verts[f[i] as usize]).len();
            count += 1;
            i += 1;
        }
    }
    let h = fmax(total / fmax(count as f64, 1.0), eps * 16.0);
    let mut grid = PGrid::new(h);
    let mut i = 0;
    while i < n {
        grid.insert(m.verts[i], i as u32);
        i += 1;
    }
    let verts = &m.verts;
    let mut new_faces: Vec<Vec<u32>> = Vec::with_capacity(m.faces.len());
    let mut hits: Vec<(f64, u32)> = Vec::new();
    for f in &m.faces {
        let k = f.len();
        let mut nf: Vec<u32> = Vec::with_capacity(k + 2);
        let mut e = 0;
        while e < k {
            let ia = f[e];
            let ib = f[(e + 1) % k];
            nf.push(ia);
            let a = verts[ia as usize];
            let b = verts[ib as usize];
            let d = b.sub(a);
            let l2 = d.len2();
            if l2 > eps * eps {
                hits.clear();
                let lo = a.min(b).sub(V3::splat(eps));
                let hi = a.max(b).add(V3::splat(eps));
                let (x0, y0, z0) = grid.key(lo);
                let (x1, y1, z1) = grid.key(hi);
                let cells = (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1);
                if cells <= 4096 {
                    let mut x = x0;
                    while x <= x1 {
                        let mut y = y0;
                        while y <= y1 {
                            let mut z = z0;
                            while z <= z1 {
                                if let Some(list) = grid.get((x, y, z)) {
                                    for vi in list {
                                        let vi = *vi;
                                        if vi == ia || vi == ib {
                                            continue;
                                        }
                                        let p = verts[vi as usize];
                                        let t = p.sub(a).dot(d) / l2;
                                        if t > 1e-9 && t < 1.0 - 1e-9 {
                                            let proj = a.add(d.mul(t));
                                            if proj.sub(p).len2() <= eps * eps * 4.0 {
                                                hits.push((t, vi));
                                            }
                                        }
                                    }
                                }
                                z += 1;
                            }
                            y += 1;
                        }
                        x += 1;
                    }
                } else {
                    let mut vi = 0u32;
                    while (vi as usize) < n {
                        if vi != ia && vi != ib {
                            let p = verts[vi as usize];
                            let t = p.sub(a).dot(d) / l2;
                            if t > 1e-9 && t < 1.0 - 1e-9 {
                                let proj = a.add(d.mul(t));
                                if proj.sub(p).len2() <= eps * eps * 4.0 {
                                    hits.push((t, vi));
                                }
                            }
                        }
                        vi += 1;
                    }
                }
                if !hits.is_empty() {
                    if hits.len() > 1 {
                        let mut ks: Vec<u64> = Vec::with_capacity(hits.len());
                        for h in &hits {
                            ks.push(fkey(h.0));
                        }
                        let ord = sort_order(&ks);
                        let mut s: Vec<(f64, u32)> = Vec::with_capacity(hits.len());
                        for i in &ord {
                            s.push(hits[*i]);
                        }
                        hits = s;
                    }
                    for h in hits.iter() {
                        if *nf.last().unwrap() != h.1 {
                            nf.push(h.1);
                        }
                    }
                }
            }
            e += 1;
        }
        new_faces.push(nf);
    }
    m.faces = new_faces;
}

/// Union of many meshes, done as a balanced tree of pairwise unions.
pub fn union_all(mut parts: Vec<Mesh>) -> Mesh {
    if parts.is_empty() {
        return Mesh::new();
    }
    while parts.len() > 1 {
        let mut next = Vec::new();
        let mut i = 0;
        while i < parts.len() {
            if i + 1 < parts.len() {
                next.push(boolean(&parts[i], &parts[i + 1], Op::Union));
            } else {
                next.push(parts[i].clone());
            }
            i += 2;
        }
        parts = next;
    }
    parts.pop().unwrap()
}

// ------------------------------------------------------------ local booleans
//
// Each polygon is split only by the planes of the other solid's polygons that
// actually cross it, then every fragment is classified as inside, outside or
// on the other solid. This keeps fragments few, unlike a BSP whose infinite
// planes slice faces far from the intersection curve.

/// Point-in-solid with rays along +x, bucketed by a (y, z) grid.
struct RayGrid {
    tris: Vec<(V3, V3, V3)>,
    lo: V3,
    cy: f64,
    cz: f64,
    n: usize,
    cells: Vec<Vec<u32>>,
    off: (f64, f64),
}

impl RayGrid {
    fn new(m: &Mesh) -> RayGrid {
        let tris = tri_list(m);
        let (lo, hi) = m.bbox();
        let mut n = 1;
        while n * n < tris.len() / 2 && n < 128 {
            n += 1;
        }
        let ext = hi.sub(lo).max(V3::splat(1e-9));
        let cy = ext.y / n as f64;
        let cz = ext.z / n as f64;
        let mut cells = vec![Vec::new(); n * n];
        let mut i = 0;
        while i < tris.len() {
            let (a, b, c) = tris[i];
            let ylo = fmin(a.y, fmin(b.y, c.y));
            let yhi = fmax(a.y, fmax(b.y, c.y));
            let zlo = fmin(a.z, fmin(b.z, c.z));
            let zhi = fmax(a.z, fmax(b.z, c.z));
            let y0 = cell_of(ylo, lo.y, cy, n);
            let y1 = cell_of(yhi, lo.y, cy, n);
            let z0 = cell_of(zlo, lo.z, cz, n);
            let z1 = cell_of(zhi, lo.z, cz, n);
            let mut z = z0;
            while z <= z1 {
                let mut y = y0;
                while y <= y1 {
                    cells[z * n + y].push(i as u32);
                    y += 1;
                }
                z += 1;
            }
            i += 1;
        }
        let s = ext.len();
        RayGrid { tris, lo, cy, cz, n, cells, off: (3.1415926e-7 * s, 2.7182818e-7 * s) }
    }

    fn inside(&self, p0: V3) -> bool {
        // Symbolic-ish perturbation keeps the ray off edges and vertices.
        let p = v3(p0.x, p0.y + self.off.0, p0.z + self.off.1);
        let y = cell_of(p.y, self.lo.y, self.cy, self.n);
        let z = cell_of(p.z, self.lo.z, self.cz, self.n);
        let mut cnt = 0;
        for ti in &self.cells[z * self.n + y] {
            let (a, b, c) = self.tris[*ti as usize];
            // 2D point in triangle in (y, z).
            let d1 = (p.y - b.y) * (a.z - b.z) - (a.y - b.y) * (p.z - b.z);
            let d2 = (p.y - c.y) * (b.z - c.z) - (b.y - c.y) * (p.z - c.z);
            let d3 = (p.y - a.y) * (c.z - a.z) - (c.y - a.y) * (p.z - a.z);
            let neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
            let pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
            if neg && pos {
                continue;
            }
            // x of the triangle's plane at (y, z).
            let n = b.sub(a).cross(c.sub(a));
            if n.x.abs() < 1e-300 {
                continue;
            }
            let x = a.x - (n.y * (p.y - a.y) + n.z * (p.z - a.z)) / n.x;
            if x > p.x {
                cnt += 1;
            }
        }
        cnt % 2 == 1
    }
}

fn cell_of(v: f64, lo: f64, c: f64, n: usize) -> usize {
    let k = ((v - lo) / c).floor();
    if k < 0.0 {
        0
    } else if k >= n as f64 {
        n - 1
    } else {
        k as usize
    }
}

const ON_NONE: u8 = 0;
const ON_SAME: u8 = 1;
const ON_OPP: u8 = 2;

/// Splits polygon p by the planes of every polygon in `others` that crosses
/// it. Fragments coplanar with an overlapping polygon are cut to its outline
/// and tagged ON_SAME or ON_OPP.
fn split_local(p: Poly, others: &Vec<&Poly>, eps: f64) -> Vec<(Poly, u8)> {
    let mut frags: Vec<(Poly, u8)> = vec![(p, ON_NONE)];
    for q in others {
        let pl = Plane { n: q.n, w: q.w };
        let qb = poly_box(q);
        let mut next: Vec<(Poly, u8)> = Vec::with_capacity(frags.len() + 2);
        for (f, tag) in frags {
            // Only fragments that actually cross q are cut by its plane.
            if !may_cross(&f, &poly_box(&f), q, &qb, eps) {
                next.push((f, tag));
                continue;
            }
            // Coplanar?
            let mut maxd = 0.0f64;
            for v in &f.v {
                let d = (pl.n.dot(*v) - pl.w).abs();
                if d > maxd {
                    maxd = d;
                }
            }
            if maxd <= eps {
                if tag != ON_NONE {
                    next.push((f, tag));
                    continue;
                }
                // Cut f to q's outline with q's edge planes.
                let k = q.v.len();
                let mut rest = vec![f];
                let mut inside_part: Vec<Poly> = Vec::new();
                let mut outside_parts: Vec<Poly> = Vec::new();
                let mut e = 0;
                while e < k {
                    let a = q.v[e];
                    let b = q.v[(e + 1) % k];
                    let en = b.sub(a).cross(q.n).norm(); // outward edge normal
                    let ep = Plane { n: en, w: en.dot(a) };
                    let mut keep_in: Vec<Poly> = Vec::new();
                    for r in rest {
                        let mut cof = Vec::new();
                        let mut cob = Vec::new();
                        let mut fr = Vec::new();
                        let mut bk = Vec::new();
                        split(&ep, r, &mut cof, &mut cob, &mut fr, &mut bk);
                        outside_parts.extend(fr);
                        keep_in.extend(bk);
                        // Degenerate (coplanar with the edge plane) pieces: treat as outside.
                        outside_parts.extend(cof);
                        outside_parts.extend(cob);
                    }
                    rest = keep_in;
                    e += 1;
                }
                inside_part.extend(rest);
                let same = if inside_part.is_empty() { ON_NONE } else if inside_part[0].n.dot(q.n) > 0.0 { ON_SAME } else { ON_OPP };
                for ip in inside_part {
                    next.push((ip, same));
                }
                for op in outside_parts {
                    next.push((op, ON_NONE));
                }
                continue;
            }
            let mut cof = Vec::new();
            let mut cob = Vec::new();
            let mut fr = Vec::new();
            let mut bk = Vec::new();
            split(&pl, f, &mut cof, &mut cob, &mut fr, &mut bk);
            for x in fr {
                next.push((x, tag));
            }
            for x in bk {
                next.push((x, tag));
            }
            for x in cof {
                next.push((x, tag));
            }
            for x in cob {
                next.push((x, tag));
            }
        }
        frags = next;
    }
    frags
}

/// Whether two convex polygons may cross: boxes overlap and each spans or
/// touches the other's plane.
#[inline]
fn may_cross(p: &Poly, pb: &(V3, V3), q: &Poly, qb: &(V3, V3), eps: f64) -> bool {
    if !boxes_overlap(pb.0, pb.1, qb.0, qb.1, eps) {
        return false;
    }
    let side = |poly: &Poly, n: V3, w: f64| -> (bool, bool) {
        let mut f = false;
        let mut b = false;
        for v in &poly.v {
            let d = n.dot(*v) - w;
            if d > eps {
                f = true;
            } else if d < -eps {
                b = true;
            }
        }
        (f, b)
    };
    let (f1, b1) = side(p, q.n, q.w);
    if (f1 && !b1) || (b1 && !f1) {
        return false;
    }
    // q may touch p's plane along an edge (a vertex ring lying exactly in
    // the plane); that edge still cuts p, so only reject strict separation.
    let mut f2 = false;
    let mut b2 = false;
    let mut on2 = 0;
    for v in &q.v {
        let d = p.n.dot(*v) - p.w;
        if d > eps {
            f2 = true;
        } else if d < -eps {
            b2 = true;
        } else {
            on2 += 1;
        }
    }
    if on2 < 2 && ((f2 && !b2) || (b2 && !f2)) {
        return false;
    }
    true
}

#[inline]
fn centroid(p: &Poly) -> V3 {
    // Area-weighted centroid of a convex polygon (robust for slivers).
    let k = p.v.len();
    let mut c = V3::zero();
    let mut aw = 0.0;
    let mut i = 1;
    while i + 1 < k {
        let a = p.v[0];
        let b = p.v[i];
        let d = p.v[i + 1];
        let ar = b.sub(a).cross(d.sub(a)).len();
        c = c.add(a.add(b).add(d).mul(ar / 3.0));
        aw += ar;
        i += 1;
    }
    if aw > 0.0 {
        c.mul(1.0 / aw)
    } else {
        let mut s = V3::zero();
        for v in &p.v {
            s = s.add(*v);
        }
        s.mul(1.0 / k as f64)
    }
}

/// Exact local boolean. None if the inputs are unsuitable.
fn boolean_local(a: &Mesh, b: &Mesh, op: Op) -> Option<Mesh> {
    let (alo, ahi) = a.bbox();
    let (blo, bhi) = b.bbox();
    let scale = 1.0 + ahi.sub(alo).len() + bhi.sub(blo).len();
    let eps = 1e-9 * scale;
    let pad = 1e-7 * scale;
    let mut pa = to_polys(a);
    let mut pb = to_polys(b);
    let na = pa.len() as u32;
    let mut i = 0;
    while i < pa.len() {
        pa[i].0.id = i as u32;
        i += 1;
    }
    let mut i = 0;
    while i < pb.len() {
        pb[i].0.id = na + i as u32;
        i += 1;
    }
    let boxes_a: Vec<(V3, V3)> = pa.iter().map(|p| poly_box(&p.0)).collect();
    let boxes_b: Vec<(V3, V3)> = pb.iter().map(|p| poly_box(&p.0)).collect();
    let grid_b = Grid::new(boxes_b.clone());
    let grid_a = Grid::new(boxes_a.clone());
    let ray_a = RayGrid::new(a);
    let ray_b = RayGrid::new(b);
    let mut originals: Vec<Poly> = Vec::with_capacity(pa.len() + pb.len());
    for (p, _) in &pa {
        originals.push(p.clone());
    }
    for (p, _) in &pb {
        originals.push(p.clone());
    }
    let mut out: Vec<Poly> = Vec::new();
    // Side A.
    let mut i = 0;
    while i < pa.len() {
        let p = &pa[i].0;
        let pbx = boxes_a[i];
        let near = grid_b.query(pbx.0, pbx.1, pad);
        let mut crossing: Vec<&Poly> = Vec::new();
        for j in near {
            let q = &pb[j as usize].0;
            if may_cross(p, &pbx, q, &boxes_b[j as usize], eps) {
                crossing.push(q);
            }
        }
        if !crossing.is_empty() {
            let keep_out = op != Op::Intersect;
            if let Some(polys) = face_region(p, &crossing, keep_out, op != Op::Subtract, op == Op::Subtract, &ray_b, eps) {
                for v in polys {
                    out.push(Poly { v, n: p.n, w: p.w, id: u32::MAX });
                }
                i += 1;
                continue;
            }
        }
        let frags = if crossing.is_empty() { vec![(p.clone(), ON_NONE)] } else { split_local(p.clone(), &crossing, eps) };
        for (f, tag) in frags {
            let keep = if tag == ON_SAME {
                op == Op::Union || op == Op::Intersect
            } else if tag == ON_OPP {
                op == Op::Subtract
            } else {
                let ins = ray_b.inside(centroid(&f));
                match op {
                    Op::Union | Op::Subtract => !ins,
                    Op::Intersect => ins,
                }
            };
            if keep {
                out.push(f);
            }
        }
        i += 1;
    }
    // Side B.
    let mut i = 0;
    while i < pb.len() {
        let p = &pb[i].0;
        let pbx = boxes_b[i];
        let near = grid_a.query(pbx.0, pbx.1, pad);
        let mut crossing: Vec<&Poly> = Vec::new();
        for j in near {
            let q = &pa[j as usize].0;
            if may_cross(p, &pbx, q, &boxes_a[j as usize], eps) {
                crossing.push(q);
            }
        }
        if !crossing.is_empty() {
            let keep_out = op == Op::Union;
            if let Some(polys) = face_region(p, &crossing, keep_out, false, false, &ray_a, eps) {
                for v in polys {
                    let mut g = Poly { v, n: p.n, w: p.w, id: u32::MAX };
                    if op == Op::Subtract {
                        g.flip();
                    }
                    out.push(g);
                }
                i += 1;
                continue;
            }
        }
        let frags = if crossing.is_empty() { vec![(p.clone(), ON_NONE)] } else { split_local(p.clone(), &crossing, eps) };
        for (f, tag) in frags {
            if tag != ON_NONE {
                continue; // coplanar parts are owned by A's side
            }
            let ins = ray_a.inside(centroid(&f));
            match op {
                Op::Union => {
                    if !ins {
                        out.push(f);
                    }
                }
                Op::Subtract => {
                    if ins {
                        let mut g = f;
                        g.flip();
                        out.push(g);
                    }
                }
                Op::Intersect => {
                    if ins {
                        out.push(f);
                    }
                }
            }
        }
        i += 1;
    }
    let merged = merge_fragments(out, &originals, true);
    Some(from_polys(merged, &a.mat, a.smooth))
}

impl Grid {
    fn query(&self, lo: V3, hi: V3, pad: f64) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::new();
        if !boxes_overlap(lo, hi, self.lo, self.lo.add(self.cell.mul(self.n as f64)), pad) {
            return out;
        }
        let (x0, y0, z0) = self.coord(lo.sub(V3::splat(pad)));
        let (x1, y1, z1) = self.coord(hi.add(V3::splat(pad)));
        let n = self.n;
        let mut z = z0;
        while z <= z1 {
            let mut y = y0;
            while y <= y1 {
                let mut x = x0;
                while x <= x1 {
                    for i in &self.cells[(z * n + y) * n + x] {
                        let (a, b) = self.boxes[*i as usize];
                        if boxes_overlap(lo, hi, a, b, pad) {
                            out.push(*i);
                        }
                    }
                    x += 1;
                }
                y += 1;
            }
            z += 1;
        }
        sort_dedup_u32(&mut out);
        out
    }
}


fn pt_in_convex(c: V3, v: &Vec<V3>, n: V3, tol: f64) -> bool {
    let k = v.len();
    let mut i = 0;
    while i < k {
        let a = v[i];
        let b = v[(i + 1) % k];
        let en = b.sub(a).cross(n);
        let l = en.len();
        if l > 0.0 && en.dot(c.sub(a)) / l > tol {
            return false;
        }
        i += 1;
    }
    true
}

/// Region of convex face `p` that lies outside (or inside) the other solid,
/// built straight from the cross-section segments of the crossing faces.
/// None when the configuration is degenerate (coplanar faces, segments along
/// p's edges, unmatched loops): the caller then falls back to plane splitting.
fn face_region(p: &Poly, crossing: &Vec<&Poly>, keep_outside: bool, keep_same: bool, keep_opp: bool, ray: &RayGrid, eps: f64) -> Option<Vec<Vec<V3>>> {
    let np = p.n;
    let k = p.v.len();
    // Outward edge normals of p (in its plane).
    let mut en: Vec<(V3, f64)> = Vec::with_capacity(k);
    let mut i = 0;
    while i < k {
        let a = p.v[i];
        let b = p.v[(i + 1) % k];
        let n = b.sub(a).cross(np).norm();
        en.push((n, n.dot(a)));
        i += 1;
    }
    let tol = eps * 10.0;
    let mut segs: Vec<(V3, V3)> = Vec::new();
    let mut ins: Vec<Vec<(f64, V3)>> = vec![Vec::new(); k];
    let mut cands: Vec<(V3, V3)> = Vec::new();
    let mut cover: Option<bool> = None;
    for q in crossing {
        let m = q.v.len();
        let mut ds: Vec<f64> = Vec::with_capacity(m);
        let mut any_off = false;
        for v in &q.v {
            let d = np.dot(*v) - p.w;
            if d.abs() > eps {
                any_off = true;
            }
            ds.push(d);
        }
        if !any_off {
            // Coplanar: q's edges bound the overlap, whose fate is fixed.
            let same = q.n.dot(np) > 0.0;
            let keep = if same { keep_same } else { keep_opp };
            if pt_in_convex(centroid(p), &q.v, np, tol) {
                cover = Some(keep);
            }
            // Directed so that the kept side is on the left.
            let fwd = same == keep;
            let mut j = 0;
            while j < m {
                let a = q.v[j];
                let b = q.v[(j + 1) % m];
                cands.push(if fwd { (a, b) } else { (b, a) });
                j += 1;
            }
            continue;
        }
        // Perturb p's plane upward: on-plane vertices count as below.
        let mut pts: Vec<V3> = Vec::new();
        let mut j = 0;
        while j < m {
            let da = ds[j];
            let db = ds[(j + 1) % m];
            let a_up = da > eps;
            let b_up = db > eps;
            if a_up != b_up {
                let below = if a_up { (j + 1) % m } else { j };
                let pt = if ds[below].abs() <= eps {
                    q.v[below]
                } else {
                    let t = da / (da - db);
                    q.v[j].lerp(q.v[(j + 1) % m], t)
                };
                pts.push(pt);
            }
            j += 1;
        }
        if pts.len() != 2 {
            continue;
        }
        let s0 = pts[0];
        let s1 = pts[1];
        let dir = q.n.cross(np);
        let dir = if keep_outside { dir } else { dir.neg() };
        cands.push(if s1.sub(s0).dot(dir) < 0.0 { (s1, s0) } else { (s0, s1) });
    }
    for (s0, s1) in cands {
        // Clip to p.
        let mut t0 = 0.0f64;
        let mut t1 = 1.0f64;
        let dv = s1.sub(s0);
        let mut e = 0;
        let mut empty = false;
        while e < k {
            let (n, w) = en[e];
            let f0 = n.dot(s0) - w;
            let fd = n.dot(dv);
            if fd.abs() < 1e-300 {
                if f0 > tol {
                    empty = true;
                    break;
                }
            } else {
                let t = -f0 / fd;
                if fd > 0.0 {
                    if t < t1 {
                        t1 = t;
                    }
                } else if t > t0 {
                    t0 = t;
                }
            }
            e += 1;
        }
        if empty || t1 - t0 <= 0.0 {
            continue;
        }
        let a = s0.add(dv.mul(t0));
        let b = s0.add(dv.mul(t1));
        if b.sub(a).len() <= tol {
            continue;
        }
        // Endpoints on p's boundary split its edges.
        let mut on_a = usize::MAX;
        let mut on_b = usize::MAX;
        let mut e = 0;
        while e < k {
            let (n, w) = en[e];
            if (n.dot(a) - w).abs() <= tol {
                on_a = e;
                let ea = p.v[e];
                let eb = p.v[(e + 1) % k];
                let l2 = eb.sub(ea).len2();
                ins[e].push((a.sub(ea).dot(eb.sub(ea)) / l2, a));
            }
            if (n.dot(b) - w).abs() <= tol {
                on_b = e;
                let ea = p.v[e];
                let eb = p.v[(e + 1) % k];
                let l2 = eb.sub(ea).len2();
                ins[e].push((b.sub(ea).dot(eb.sub(ea)) / l2, b));
            }
            if on_a == e && on_b == e {
                return None; // segment runs along p's edge
            }
            e += 1;
        }
        segs.push((a, b));
    }
    if segs.is_empty() {
        if let Some(keep) = cover {
            return if keep { Some(vec![p.v.clone()]) } else { Some(Vec::new()) };
        }
        let ins_ = ray.inside(centroid(p));
        return if ins_ != keep_outside { Some(vec![p.v.clone()]) } else { Some(Vec::new()) };
    }
    // Directed edges: kept pieces of p's boundary, plus the segments.
    let mut edges: Vec<(V3, V3)> = segs;
    let mut e = 0;
    while e < k {
        let a = p.v[e];
        let b = p.v[(e + 1) % k];
        {
            let l0 = &ins[e];
            let mut ks: Vec<u64> = Vec::with_capacity(l0.len());
            for x in l0 {
                ks.push(fkey(x.0));
            }
            let ord = sort_order(&ks);
            let mut s: Vec<(f64, V3)> = Vec::with_capacity(l0.len());
            for i in &ord {
                s.push(l0[*i]);
            }
            ins[e] = s;
        }
        let l = &mut ins[e];
        let mut prev = a;
        let mut idx = 0;
        let mut done = false;
        while !done {
            let nxt = if idx < l.len() { l[idx].1 } else { b };
            if idx >= l.len() {
                done = true;
            }
            idx += 1;
            if nxt.sub(prev).len() <= tol {
                continue;
            }
            let mid = prev.add(nxt).mul(0.5);
            if ray.inside(mid) != keep_outside {
                edges.push((prev, nxt));
            }
            prev = nxt;
        }
        e += 1;
    }
    // Weld endpoints and chain loops.
    let mut pts: Vec<V3> = Vec::new();
    let mut grid = PGrid::with_capacity(tol * 4.0, edges.len() * 2);
    let id_of = |v: V3, pts: &mut Vec<V3>, grid: &mut PGrid| -> u32 {
        let (x0, y0, z0) = grid.key(v.sub(V3::splat(tol)));
        let (x1, y1, z1) = grid.key(v.add(V3::splat(tol)));
        let mut x = x0;
        while x <= x1 {
            let mut y = y0;
            while y <= y1 {
                let mut z = z0;
                while z <= z1 {
                    if let Some(l) = grid.get((x, y, z)) {
                        for id in l {
                            if pts[*id as usize].sub(v).len2() <= tol * tol {
                                return *id;
                            }
                        }
                    }
                    z += 1;
                }
                y += 1;
            }
            x += 1;
        }
        let id = pts.len() as u32;
        pts.push(v);
        grid.insert(v, id);
        id
    };
    let mut de0: Vec<(u32, u32)> = Vec::with_capacity(edges.len());
    for (a, b) in &edges {
        let ia = id_of(*a, &mut pts, &mut grid);
        let ib = id_of(*b, &mut pts, &mut grid);
        if ia != ib {
            de0.push((ia, ib));
        }
    }
    // Coplanar boundaries can repeat a crossing segment (drop duplicates) or
    // oppose it (both cancel).
    {
        let mut ks: Vec<u64> = Vec::with_capacity(de0.len());
        for x in &de0 {
            ks.push(pkey(x.0, x.1));
        }
        sort_dedup(&mut ks);
        de0.clear();
        for k in &ks {
            de0.push(((*k >> 32) as u32, *k as u32));
        }
    }
    let mut de: Vec<(u32, u32)> = Vec::with_capacity(de0.len());
    for e in &de0 {
        if de0.binary_search(&(e.1, e.0)).is_err() {
            de.push(*e);
        }
    }
    let nv = pts.len();
    let mut next = vec![u32::MAX; nv];
    let mut indeg = vec![0u32; nv];
    for (a, b) in &de {
        if next[*a as usize] != u32::MAX {
            return None;
        }
        next[*a as usize] = *b;
        indeg[*b as usize] += 1;
    }
    for (a, _) in &de {
        if indeg[*a as usize] != 1 {
            return None;
        }
    }
    let mut used = vec![false; nv];
    let mut loops: Vec<Vec<V3>> = Vec::new();
    for (a, _) in &de {
        if used[*a as usize] {
            continue;
        }
        let start = *a;
        let mut l: Vec<V3> = Vec::new();
        let mut cur = start;
        loop {
            if cur == u32::MAX || used[cur as usize] {
                return None;
            }
            used[cur as usize] = true;
            l.push(pts[cur as usize]);
            cur = next[cur as usize];
            if cur == start {
                break;
            }
        }
        loops.push(l);
    }
    if loops.len() == 1 && loops[0].len() >= 3 {
        let mut lm = Mesh::new();
        for v in &loops[0] {
            lm.add_vert(*v);
        }
        lm.faces.push((0..loops[0].len() as u32).collect());
        if lm.face_normal(&lm.faces[0]).dot(np) > 0.5 && face_is_convex(&lm, &lm.faces[0]) {
            return Some(vec![lm.verts]);
        }
    }
    triangulate_loops(loops, np, eps)
}
