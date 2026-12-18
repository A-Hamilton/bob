// Modeling operators: bevel, shell, subdivision, patterns and placement.

use crate::csg::*;
use crate::math::*;
use crate::mesh::*;

pub struct EdgeInfo {
    pub a: u32,
    pub b: u32,
    pub n1: V3,
    pub n2: V3,
}

/// Every manifold edge with its two face normals.
pub fn edges(m: &Mesh) -> Vec<EdgeInfo> {
    let mut list: Vec<(u32, u32, usize)> = Vec::new();
    let mut fi = 0;
    while fi < m.faces.len() {
        let f = &m.faces[fi];
        let k = f.len();
        let mut i = 0;
        while i < k {
            let a = f[i];
            let b = f[(i + 1) % k];
            if a < b {
                list.push((a, b, fi));
            } else {
                list.push((b, a, fi));
            }
            i += 1;
        }
        fi += 1;
    }
    list.sort_by(|x, y| (x.0, x.1).cmp(&(y.0, y.1)));
    let mut normals: Vec<V3> = Vec::with_capacity(m.faces.len());
    for f in &m.faces {
        normals.push(m.face_normal(f));
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < list.len() {
        if list[i].0 == list[i + 1].0 && list[i].1 == list[i + 1].1 {
            out.push(EdgeInfo {
                a: list[i].0,
                b: list[i].1,
                n1: normals[list[i].2],
                n2: normals[list[i + 1].2],
            });
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}

pub fn is_sharp(e: &EdgeInfo, angle_deg: f64) -> bool {
    e.n1.dot(e.n2) < deg(angle_deg).cos()
}

/// Selects edges by a semantic name.
pub fn select_edges(m: &Mesh, sel: &str) -> Vec<(V3, V3, V3, V3)> {
    let (lo, hi) = m.bbox();
    let diag = hi.sub(lo).len();
    let tol = 1e-5 * fmax(diag, 1.0);
    let mut out = Vec::new();
    for e in edges(m) {
        if !is_sharp(&e, 30.0) {
            continue;
        }
        let pa = m.verts[e.a as usize];
        let pb = m.verts[e.b as usize];
        let d = pb.sub(pa).norm();
        let vertical = d.z.abs() > 0.999;
        let horiz = d.z.abs() < 1e-3;
        let top = (pa.z - hi.z).abs() < tol && (pb.z - hi.z).abs() < tol;
        let bottom = (pa.z - lo.z).abs() < tol && (pb.z - lo.z).abs() < tol;
        // An outer rim edge has one face pointing along +-z and one sideways.
        let rim = horiz && (e.n1.z.abs() > 0.99 || e.n2.z.abs() > 0.99);
        // Convex edges only: the solid's corner points outward.
        let mid = pa.add(pb).mul(0.5);
        let probe = mid.add(e.n1.add(e.n2).norm().mul(tol * 10.0));
        let convex = edge_convex(&e, pa, probe);
        let pick = match sel {
            "vertical" => vertical && convex,
            "top_rim" | "top" => top && convex,
            "bottom_rim" | "bottom" => bottom && convex,
            "outer_rim" | "rims" => (top || bottom) && convex,
            "rim" => rim && convex,
            "sharp" | "all" => true,
            "convex" => convex,
            "concave" => !convex,
            _ => false,
        };
        if pick {
            out.push((pa, pb, e.n1, e.n2));
        }
    }
    out
}

fn edge_convex(e: &EdgeInfo, pa: V3, probe: V3) -> bool {
    // Probe point just outside both faces means a convex edge.
    let s1 = e.n1.dot(probe.sub(pa));
    let s2 = e.n2.dot(probe.sub(pa));
    s1 > 0.0 && s2 > 0.0 && e.n1.cross(e.n2).len() > 1e-6
}

/// Joins collinear edges that share normals into longer runs.
fn chain(mut es: Vec<(V3, V3, V3, V3)>, tol: f64) -> Vec<(V3, V3, V3, V3)> {
    let mut changed = true;
    while changed {
        changed = false;
        let mut i = 0;
        while i < es.len() {
            let mut j = i + 1;
            while j < es.len() {
                let (a1, b1, n11, n12) = es[i];
                let (a2, b2, n21, n22) = es[j];
                let same_n = (n11.sub(n21).len() < 1e-6 && n12.sub(n22).len() < 1e-6)
                    || (n11.sub(n22).len() < 1e-6 && n12.sub(n21).len() < 1e-6);
                if same_n {
                    let d1 = b1.sub(a1).norm();
                    let d2 = b2.sub(a2).norm();
                    if d1.cross(d2).len() < 1e-6 {
                        let mut joined: Option<(V3, V3)> = None;
                        if b1.sub(a2).len() < tol {
                            joined = Some((a1, b2));
                        } else if b1.sub(b2).len() < tol {
                            joined = Some((a1, a2));
                        } else if a1.sub(a2).len() < tol {
                            joined = Some((b1, b2));
                        } else if a1.sub(b2).len() < tol {
                            joined = Some((b1, a2));
                        }
                        if let Some((p, q)) = joined {
                            es[i] = (p, q, n11, n12);
                            es.remove(j);
                            changed = true;
                            continue;
                        }
                    }
                }
                j += 1;
            }
            i += 1;
        }
    }
    es
}

/// Rounds (segs > 1) or chamfers (segs == 1) the selected convex edges by
/// subtracting a profile prism along each edge.
pub fn bevel(m: &Mesh, sel: &str, w: f64, segs: usize) -> Mesh {
    let (lo, hi) = m.bbox();
    let tol = 1e-5 * fmax(hi.sub(lo).len(), 1.0);
    let es = chain(select_edges(m, sel), tol);
    if !es.is_empty() && is_convex_solid(m) {
        // Convex solid: the beveled shape is the solid clipped by one plane per
        // profile chord; no booleans needed.
        let segs = if segs < 1 { 1 } else { segs };
        let mut polys: Vec<Vec<V3>> = m.faces.iter().map(|f| f.iter().map(|i| m.verts[*i as usize]).collect()).collect();
        for (pa, pb, n1, n2) in &es {
            for (n, w) in bevel_planes(*pa, *pb, *n1, *n2, w, segs) {
                polys = clip_convex(polys, n, w);
            }
        }
        if segs == 1 {
            // Chamfer corners: where three chamfered edges meet, cut the
            // triangle through the face corners where two chamfers meet (as Blender does).
            let mut ends: Vec<(V3, V3)> = Vec::new();
            for (pa, pb, _, _) in &es {
                let d = pb.sub(*pa);
                let l = d.len();
                if l > 1e-12 {
                    ends.push((*pa, d.mul(1.0 / l)));
                    ends.push((*pb, d.mul(-1.0 / l)));
                }
            }
            let mut used = vec![false; ends.len()];
            let mut i = 0;
            while i < ends.len() {
                if !used[i] {
                    let v = ends[i].0;
                    let mut dirs: Vec<V3> = Vec::new();
                    let mut j = i;
                    while j < ends.len() {
                        if !used[j] && ends[j].0.sub(v).len() <= tol {
                            used[j] = true;
                            dirs.push(ends[j].1);
                        }
                        j += 1;
                    }
                    if dirs.len() == 3 {
                        let p0 = v.add(dirs[0].add(dirs[1]).mul(w));
                        let p1 = v.add(dirs[1].add(dirs[2]).mul(w));
                        let p2 = v.add(dirs[2].add(dirs[0]).mul(w));
                        let mut n = p1.sub(p0).cross(p2.sub(p0));
                        if n.len() > 1e-14 {
                            n = n.norm();
                            if n.dot(v.sub(p0)) < 0.0 {
                                n = n.neg();
                            }
                            polys = clip_convex(polys, n, n.dot(p0));
                        }
                    }
                }
                i += 1;
            }
        }
        let mut out = Mesh::new();
        out.mat = m.mat.clone();
        out.smooth = m.smooth;
        for p in polys {
            let mut f = Vec::with_capacity(p.len());
            for v in p {
                f.push(out.add_vert(v));
            }
            out.faces.push(f);
        }
        crate::csg::cleanup(&mut out);
        return out;
    }
    let mut cutters: Vec<Mesh> = Vec::new();
    for (pa, pb, n1, n2) in es {
        if let Some(c) = bevel_cutter(pa, pb, n1, n2, w, if segs < 1 { 1 } else { segs }) {
            cutters.push(c);
        }
    }
    if cutters.is_empty() {
        return m.clone();
    }
    let mut out = m.clone();
    for c in cutters {
        out = boolean(&out, &c, Op::Subtract);
    }
    out
}

/// Profile points of a bevel around the edge corner at the origin.
fn bevel_profile(pa: V3, pb: V3, n1: V3, n2: V3, w: f64, segs: usize) -> Option<(V3, Vec<V3>)> {
    let len = pb.sub(pa).len();
    if len < 1e-9 {
        return None;
    }
    let e = pb.sub(pa).mul(1.0 / len);
    let mut t1 = e.cross(n1).norm();
    if t1.dot(n2) > 0.0 {
        t1 = t1.neg();
    }
    let mut t2 = e.cross(n2).norm();
    if t2.dot(n1) > 0.0 {
        t2 = t2.neg();
    }
    let a = t1.mul(w);
    let b = t2.mul(w);
    let mut prof: Vec<V3> = vec![a];
    let weight = (clamp(t1.dot(t2), -1.0, 1.0).acos() * 0.5).sin();
    let mut i = 1;
    while i < segs {
        let t = (i as f64) / (segs as f64);
        let w0 = (1.0 - t) * (1.0 - t);
        let w1 = 2.0 * t * (1.0 - t) * weight;
        let w2 = t * t;
        prof.push(a.mul(w0).add(b.mul(w2)).mul(1.0 / (w0 + w1 + w2)));
        i += 1;
    }
    prof.push(b);
    Some((e, prof))
}

/// Half-spaces n.p <= w whose intersection with a convex solid bevels the edge.
fn bevel_planes(pa: V3, pb: V3, n1: V3, n2: V3, w: f64, segs: usize) -> Vec<(V3, f64)> {
    let mut out = Vec::new();
    if let Some((e, prof)) = bevel_profile(pa, pb, n1, n2, w, segs) {
        let mut i = 0;
        while i + 1 < prof.len() {
            let p0 = pa.add(prof[i]);
            let p1 = pa.add(prof[i + 1]);
            let mut n = e.cross(p1.sub(p0)).norm();
            if n.dot(pa.sub(p0)) < 0.0 {
                n = n.neg();
            }
            out.push((n, n.dot(p0)));
            i += 1;
        }
    }
    out
}

fn bevel_cutter(pa: V3, pb: V3, n1: V3, n2: V3, w: f64, segs: usize) -> Option<Mesh> {
    let len = pb.sub(pa).len();
    if len < 1e-9 {
        return None;
    }
    let e = pb.sub(pa).mul(1.0 / len);
    let mut t1 = e.cross(n1).norm();
    if t1.dot(n2) > 0.0 {
        t1 = t1.neg();
    }
    let mut t2 = e.cross(n2).norm();
    if t2.dot(n1) > 0.0 {
        t2 = t2.neg();
    }
    // Profile in the plane through the origin, perpendicular to e, with the
    // corner at the origin.
    let a = t1.mul(w);
    let b = t2.mul(w);
    let mut prof: Vec<V3> = Vec::new();
    prof.push(a);
    let cos_c = t1.dot(t2);
    let angle_c = clamp(cos_c, -1.0, 1.0).acos();
    let weight = (angle_c * 0.5).sin();
    let mut i = 1;
    while i < segs {
        let t = (i as f64) / (segs as f64);
        // Rational quadratic Bezier with the corner as control point: a circular arc.
        let w0 = (1.0 - t) * (1.0 - t);
        let w1 = 2.0 * t * (1.0 - t) * weight;
        let w2 = t * t;
        let p = a.mul(w0).add(b.mul(w2)).mul(1.0 / (w0 + w1 + w2));
        prof.push(p);
        i += 1;
    }
    prof.push(b);
    let h = w * 0.75;
    prof.push(b.add(n2.mul(h)));
    let out_dir = n1.add(n2).norm();
    prof.push(out_dir.mul(h * 2.0));
    prof.push(a.add(n1.mul(h)));
    // Extrude along e from pa - e*ext to pb + e*ext.
    let ext = w;
    let p0 = pa.sub(e.mul(ext));
    let p1 = pb.add(e.mul(ext));
    let mut c = Mesh::new();
    let k = prof.len();
    for p in &prof {
        c.add_vert(p0.add(*p));
    }
    for p in &prof {
        c.add_vert(p1.add(*p));
    }
    let mut i = 0;
    while i < k {
        let j = (i + 1) % k;
        c.faces.push(vec![i as u32, j as u32, (j + k) as u32, (i + k) as u32]);
        i += 1;
    }
    let mut cap0 = Vec::new();
    let mut cap1 = Vec::new();
    let mut i = 0;
    while i < k {
        cap0.push((k - 1 - i) as u32);
        cap1.push((k + i) as u32);
        i += 1;
    }
    c.faces.push(cap0);
    c.faces.push(cap1);
    if c.volume() < 0.0 {
        for f in c.faces.iter_mut() {
            f.reverse();
        }
    }
    Some(c)
}

/// Offsets every vertex inward by t along its face planes.
pub fn offset_inward(m: &Mesh, t: f64) -> Mesh {
    let mut out = offset_raw(m, t);
    let (lo, hi) = out.bbox();
    weld(&mut out, 1e-6 * fmax(1.0, hi.sub(lo).len()));
    out
}

/// Like offset_inward, but keeps the vertex order of `m`.
fn offset_raw(m: &Mesh, t: f64) -> Mesh {
    let n = m.verts.len();
    let mut vn: Vec<Vec<V3>> = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        vn.push(Vec::new());
        i += 1;
    }
    for f in &m.faces {
        let fnrm = m.face_normal(f);
        for vi in f {
            let list = &mut vn[*vi as usize];
            let mut dup = false;
            for q in list.iter() {
                if q.dot(fnrm) > 0.9999 {
                    dup = true;
                    break;
                }
            }
            if !dup {
                list.push(fnrm);
            }
        }
    }
    let mut out = m.clone();
    let mut i = 0;
    while i < n {
        let p = m.verts[i];
        let ns = &vn[i];
        if ns.is_empty() {
            i += 1;
            continue;
        }
        // Least squares: sum n n^T x = sum n (n.p - t), regularized toward the
        // average-normal offset.
        let mut avg = V3::zero();
        for q in ns {
            avg = avg.add(*q);
        }
        let avg = avg.norm();
        let reg = 1e-10;
        let mut a = [[0.0f64; 3]; 3];
        let mut r = [0.0f64; 3];
        let guess = p.sub(avg.mul(t));
        for q in ns {
            let d = q.dot(p) - t;
            let qa = [q.x, q.y, q.z];
            let mut u = 0;
            while u < 3 {
                let mut v = 0;
                while v < 3 {
                    a[u][v] += qa[u] * qa[v];
                    v += 1;
                }
                r[u] += qa[u] * d;
                u += 1;
            }
        }
        let ga = [guess.x, guess.y, guess.z];
        let mut u = 0;
        while u < 3 {
            a[u][u] += reg;
            r[u] += reg * ga[u];
            u += 1;
        }
        out.verts[i] = solve3(a, r).unwrap_or(guess);
        i += 1;
    }
    out
}

fn solve3(a: [[f64; 3]; 3], r: [f64; 3]) -> Option<V3> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det.abs() < 1e-18 {
        return None;
    }
    let dx = r[0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (r[1] * a[2][2] - a[1][2] * r[2])
        + a[0][2] * (r[1] * a[2][1] - a[1][1] * r[2]);
    let dy = a[0][0] * (r[1] * a[2][2] - a[1][2] * r[2])
        - r[0] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * r[2] - r[1] * a[2][0]);
    let dz = a[0][0] * (a[1][1] * r[2] - r[1] * a[2][1])
        - a[0][1] * (a[1][0] * r[2] - r[1] * a[2][0])
        + r[0] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    Some(v3(dx / det, dy / det, dz / det))
}

/// True if every edge of the mesh is convex (or flat).
pub fn is_convex_solid(m: &Mesh) -> bool {
    for e in edges(m) {
        let pa = m.verts[e.a as usize];
        let pb = m.verts[e.b as usize];
        if e.n1.cross(e.n2).len() < 1e-9 {
            continue;
        }
        // For a convex edge, each face's far side lies behind the other face's plane.
        let _ = pb;
        let _ = pa;
    }
    // Robust test: every vertex lies behind every face plane.
    let mut planes: Vec<(V3, f64)> = Vec::new();
    for f in &m.faces {
        let n = m.face_normal(f);
        let w = n.dot(m.verts[f[0] as usize]);
        let mut dup = false;
        for (pn, pw) in &planes {
            if pn.dot(n) > 1.0 - 1e-9 && (pw - w).abs() < 1e-9 {
                dup = true;
                break;
            }
        }
        if !dup {
            planes.push((n, w));
        }
    }
    let (lo, hi) = m.bbox();
    let tol = 1e-7 * fmax(1.0, hi.sub(lo).len());
    for (n, w) in &planes {
        for p in &m.verts {
            if n.dot(*p) - w > tol {
                return false;
            }
        }
    }
    true
}

/// Distinct face planes of a mesh.
fn face_planes(m: &Mesh) -> Vec<(V3, f64)> {
    let mut planes: Vec<(V3, f64)> = Vec::new();
    for f in &m.faces {
        let n = m.face_normal(f);
        let w = n.dot(m.verts[f[0] as usize]);
        let mut dup = false;
        for (pn, pw) in &planes {
            if pn.dot(n) > 1.0 - 1e-9 && (pw - w).abs() < 1e-7 {
                dup = true;
                break;
            }
        }
        if !dup {
            planes.push((n, w));
        }
    }
    planes
}

/// Clips a convex polyhedron (list of convex polygons) by the half-space
/// n.p <= w, capping the cut.
fn clip_convex(polys: Vec<Vec<V3>>, n: V3, w: f64) -> Vec<Vec<V3>> {
    let eps = 1e-10;
    let mut out: Vec<Vec<V3>> = Vec::new();
    let mut cut_pts: Vec<V3> = Vec::new();
    for poly in polys {
        let k = poly.len();
        let mut np: Vec<V3> = Vec::new();
        let mut i = 0;
        while i < k {
            let a = poly[i];
            let b = poly[(i + 1) % k];
            let da = n.dot(a) - w;
            let db = n.dot(b) - w;
            if da <= eps {
                np.push(a);
                if da.abs() <= eps {
                    cut_pts.push(a);
                }
            }
            if (da < -eps && db > eps) || (da > eps && db < -eps) {
                let t = da / (da - db);
                let p = a.lerp(b, t);
                np.push(p);
                cut_pts.push(p);
            }
            i += 1;
        }
        if np.len() >= 3 {
            out.push(np);
        }
    }
    // Cap: order the cut points around their centroid.
    if cut_pts.len() >= 3 {
        let mut c = V3::zero();
        for p in &cut_pts {
            c = c.add(*p);
        }
        c = c.mul(1.0 / cut_pts.len() as f64);
        let u = perp(n);
        let v = n.cross(u);
        let mut pts: Vec<(f64, V3)> = Vec::new();
        for p in &cut_pts {
            let d = p.sub(c);
            let ang = d.dot(v).atan2(d.dot(u));
            let mut dup = false;
            for q in &pts {
                if q.1.sub(*p).len2() < 1e-18 {
                    dup = true;
                    break;
                }
            }
            if !dup {
                pts.push((ang, *p));
            }
        }
        pts.sort_by(|a, b| if a.0 < b.0 { std::cmp::Ordering::Less } else if a.0 > b.0 { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal });
        if pts.len() >= 3 {
            // Counter-clockwise around n seen from outside: angle increases about n... cap normal must be +n.
            let mut cap: Vec<V3> = pts.iter().map(|q| q.1).collect();
            let nn = cap[1].sub(cap[0]).cross(cap[2].sub(cap[0]));
            if nn.dot(n) < 0.0 {
                cap.reverse();
            }
            out.push(cap);
        }
    }
    out
}

/// Erosion of a convex solid by t (exact): intersect its face planes moved
/// inward. Planes in `skip` are left out (open shells).
fn erode_convex(m: &Mesh, t: f64, open_top: bool) -> Mesh {
    let (lo, hi) = m.bbox();
    let d = hi.sub(lo).len() + t * 4.0 + 1.0;
    let big = make_box(1.0, 1.0, 1.0).transformed(&Mat::translate(lo.add(hi).mul(0.5)).mul(&Mat::scale(V3::splat(d * 2.0))));
    let mut polys: Vec<Vec<V3>> = Vec::new();
    for f in &big.faces {
        polys.push(f.iter().map(|i| big.verts[*i as usize]).collect());
    }
    let tol = 1e-6 * fmax(1.0, hi.sub(lo).len());
    for (n, w) in face_planes(m) {
        if open_top && n.z > 0.999 && (w - hi.z).abs() < tol {
            continue;
        }
        polys = clip_convex(polys, n, w - t);
        if polys.is_empty() {
            break;
        }
    }
    let mut out = Mesh::new();
    for p in polys {
        let mut f = Vec::new();
        for v in p {
            f.push(out.add_vert(v));
        }
        out.faces.push(f);
    }
    crate::csg::cleanup(&mut out);
    out
}

/// Hollows a solid, leaving walls of thickness t; open_top removes the top cap.
pub fn shell(m: &Mesh, t: f64, open_top: bool) -> Mesh {
    if is_convex_solid(m) {
        let inner = erode_convex(m, t, open_top);
        if inner.faces.is_empty() {
            return m.clone();
        }
        return boolean(m, &inner, Op::Subtract);
    }
    let (lo, hi) = m.bbox();
    let tol = 1e-6 * fmax(hi.sub(lo).len(), 1.0);
    let mut inner = offset_raw(m, t);
    if open_top {
        let mut i = 0;
        while i < m.verts.len() {
            if (m.verts[i].z - hi.z).abs() < tol {
                inner.verts[i].z = hi.z + t + 0.1 * hi.sub(lo).len();
            }
            i += 1;
        }
    }
    // Corners whose fillet radius shrank to zero collapse into one point.
    let (ilo, ihi) = inner.bbox();
    weld(&mut inner, 1e-6 * fmax(1.0, ihi.sub(ilo).len()));
    boolean(m, &inner, Op::Subtract)
}

/// Catmull-Clark subdivision on a closed polygon mesh.
pub fn subsurf(m: &Mesh, levels: usize) -> Mesh {
    let mut cur = m.clone();
    let mut l = 0;
    while l < levels {
        cur = catmull_clark(&cur);
        l += 1;
    }
    cur
}

fn catmull_clark(m: &Mesh) -> Mesh {
    let nv = m.verts.len();
    // Edge table.
    let mut list: Vec<(u32, u32, usize)> = Vec::new();
    let mut fi = 0;
    while fi < m.faces.len() {
        let f = &m.faces[fi];
        let k = f.len();
        let mut i = 0;
        while i < k {
            let a = f[i];
            let b = f[(i + 1) % k];
            list.push(if a < b { (a, b, fi) } else { (b, a, fi) });
            i += 1;
        }
        fi += 1;
    }
    list.sort_by(|x, y| (x.0, x.1).cmp(&(y.0, y.1)));
    // Unique edges with up to two faces.
    let mut ekeys: Vec<(u32, u32)> = Vec::new();
    let mut efaces: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < list.len() {
        let (a, b, f0) = list[i];
        if i + 1 < list.len() && list[i + 1].0 == a && list[i + 1].1 == b {
            ekeys.push((a, b));
            efaces.push((f0, list[i + 1].2));
            i += 2;
        } else {
            ekeys.push((a, b));
            efaces.push((f0, usize::MAX));
            i += 1;
        }
    }
    let mut fpts: Vec<V3> = Vec::with_capacity(m.faces.len());
    for f in &m.faces {
        let mut c = V3::zero();
        for i in f {
            c = c.add(m.verts[*i as usize]);
        }
        fpts.push(c.mul(1.0 / (f.len() as f64)));
    }
    let mut epts: Vec<V3> = Vec::with_capacity(ekeys.len());
    let mut e = 0;
    while e < ekeys.len() {
        let (a, b) = ekeys[e];
        let (f0, f1) = efaces[e];
        let pa = m.verts[a as usize];
        let pb = m.verts[b as usize];
        if f1 == usize::MAX {
            epts.push(pa.add(pb).mul(0.5));
        } else {
            epts.push(pa.add(pb).add(fpts[f0]).add(fpts[f1]).mul(0.25));
        }
        e += 1;
    }
    // Vertex accumulators.
    let mut fsum = vec![V3::zero(); nv];
    let mut fcount = vec![0usize; nv];
    let mut fi = 0;
    while fi < m.faces.len() {
        for i in &m.faces[fi] {
            fsum[*i as usize] = fsum[*i as usize].add(fpts[fi]);
            fcount[*i as usize] += 1;
        }
        fi += 1;
    }
    let mut esum = vec![V3::zero(); nv];
    let mut ecount = vec![0usize; nv];
    let mut boundary = vec![false; nv];
    let mut e = 0;
    while e < ekeys.len() {
        let (a, b) = ekeys[e];
        let mid = m.verts[a as usize].add(m.verts[b as usize]).mul(0.5);
        esum[a as usize] = esum[a as usize].add(mid);
        esum[b as usize] = esum[b as usize].add(mid);
        ecount[a as usize] += 1;
        ecount[b as usize] += 1;
        if efaces[e].1 == usize::MAX {
            boundary[a as usize] = true;
            boundary[b as usize] = true;
        }
        e += 1;
    }
    let mut out = Mesh::new();
    out.mat = m.mat.clone();
    out.smooth = if m.smooth > 0.0 { m.smooth } else { 180.0 };
    let mut i = 0;
    while i < nv {
        let p = m.verts[i];
        let n = fcount[i] as f64;
        if fcount[i] == 0 || boundary[i] {
            out.add_vert(p);
        } else {
            let fa = fsum[i].mul(1.0 / n);
            let r = esum[i].mul(1.0 / (ecount[i] as f64));
            out.add_vert(fa.add(r.mul(2.0)).add(p.mul(n - 3.0)).mul(1.0 / n));
        }
        i += 1;
    }
    let fbase = out.verts.len() as u32;
    for p in &fpts {
        out.add_vert(*p);
    }
    let ebase = out.verts.len() as u32;
    for p in &epts {
        out.add_vert(*p);
    }
    let find_edge = |a: u32, b: u32| -> u32 {
        let key = if a < b { (a, b) } else { (b, a) };
        let mut lo = 0usize;
        let mut hi = ekeys.len();
        while lo < hi {
            let mid = (lo + hi) / 2;
            if ekeys[mid] < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo as u32
    };
    let mut fi = 0;
    while fi < m.faces.len() {
        let f = &m.faces[fi];
        let k = f.len();
        let mut i = 0;
        while i < k {
            let prev = f[(i + k - 1) % k];
            let cur = f[i];
            let next = f[(i + 1) % k];
            let e_prev = ebase + find_edge(prev, cur);
            let e_next = ebase + find_edge(cur, next);
            out.faces.push(vec![cur, e_next, fbase + fi as u32, e_prev]);
            i += 1;
        }
        fi += 1;
    }
    out
}

pub fn mirror(m: &Mesh, axis: usize) -> Mesh {
    let s = if axis == 0 {
        v3(-1.0, 1.0, 1.0)
    } else if axis == 1 {
        v3(1.0, -1.0, 1.0)
    } else {
        v3(1.0, 1.0, -1.0)
    };
    let mm = m.transformed(&Mat::scale(s));
    boolean(m, &mm, Op::Union)
}

pub fn array(m: &Mesh, n: usize, step: V3) -> Mesh {
    let mut parts = Vec::new();
    let mut i = 0;
    while i < n {
        parts.push(m.transformed(&Mat::translate(step.mul(i as f64))));
        i += 1;
    }
    union_all(parts)
}

pub fn radial(m: &Mesh, n: usize, r: f64, axis: usize) -> Mesh {
    let mut parts = Vec::new();
    let mut i = 0;
    while i < n {
        let a = 2.0 * PI * (i as f64) / (n as f64);
        let off = Mat::translate(v3(r, 0.0, 0.0));
        let rot = if axis == 0 {
            Mat::rot_x(a)
        } else if axis == 1 {
            Mat::rot_y(a)
        } else {
            Mat::rot_z(a)
        };
        parts.push(m.transformed(&rot.mul(&off)));
        i += 1;
    }
    union_all(parts)
}

pub fn align(m: &Mesh, axis: usize, mode: &str, val: f64) -> Mesh {
    let (lo, hi) = m.bbox();
    let cur = match mode {
        "min" => lo.axis(axis),
        "max" => hi.axis(axis),
        _ => (lo.axis(axis) + hi.axis(axis)) * 0.5,
    };
    let d = val - cur;
    let t = if axis == 0 {
        v3(d, 0.0, 0.0)
    } else if axis == 1 {
        v3(0.0, d, 0.0)
    } else {
        v3(0.0, 0.0, d)
    };
    m.transformed(&Mat::translate(t))
}

/// Cross-section of a mesh at height z: total enclosed area and loop count.
pub fn section(m: &Mesh, z: f64) -> (f64, usize) {
    let (vs, ts) = m.tri_mesh();
    let mut segs: Vec<(V3, V3)> = Vec::new();
    for t in ts {
        let p = [vs[t[0] as usize], vs[t[1] as usize], vs[t[2] as usize]];
        let mut pts: Vec<V3> = Vec::new();
        let mut i = 0;
        while i < 3 {
            let a = p[i];
            let b = p[(i + 1) % 3];
            if (a.z - z) * (b.z - z) < 0.0 {
                let s = (z - a.z) / (b.z - a.z);
                pts.push(a.lerp(b, s));
            }
            i += 1;
        }
        if pts.len() == 2 {
            let n = p[1].sub(p[0]).cross(p[2].sub(p[0]));
            let d = pts[1].sub(pts[0]);
            if d.cross(v3(0.0, 0.0, 1.0)).dot(n) >= 0.0 {
                segs.push((pts[0], pts[1]));
            } else {
                segs.push((pts[1], pts[0]));
            }
        }
    }
    // Signed area via the divergence theorem on the cut: sum of segment
    // cross products, oriented by the triangle's normal.
    let mut area = 0.0;
    for (a, b) in &segs {
        area += a.x * b.y - b.x * a.y;
    }
    // Loops: count connected components of segment endpoints.
    let mut parent: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < segs.len() {
        parent.push(i);
        i += 1;
    }
    let mut i = 0;
    while i < segs.len() {
        let mut j = i + 1;
        while j < segs.len() {
            let a = segs[i];
            let b = segs[j];
            if a.0.sub(b.0).len() < 1e-7 || a.0.sub(b.1).len() < 1e-7 || a.1.sub(b.0).len() < 1e-7 || a.1.sub(b.1).len() < 1e-7 {
                let ri = root(&mut parent, i);
                let rj = root(&mut parent, j);
                if ri != rj {
                    parent[ri] = rj;
                }
            }
            j += 1;
        }
        i += 1;
    }
    let mut loops = 0;
    let mut i = 0;
    while i < segs.len() {
        if root(&mut parent, i) == i {
            loops += 1;
        }
        i += 1;
    }
    ((area * 0.5).abs(), loops)
}

fn root(p: &mut Vec<usize>, mut x: usize) -> usize {
    while p[x] != x {
        x = p[x];
    }
    x
}
