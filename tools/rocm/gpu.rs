//! Translate the evaluated Bob scene to the packed buffers in kernels/Shared.hip.
//! No intermediate files or second interpretation of the .pipe language.
use super::{Cam, Ctx, Image, Material, RLight, Real, RenderSettings, Tri, V3};
use std::ffi::{c_char, c_void};
use std::mem::size_of_val;
use std::slice;

type F4 = [f32; 4];
type U4 = [u32; 4];

#[repr(C)]
struct Config {
    camera: [F4; 4],
    params: F4,
    frame: U4,
    counts: U4,
    options: U4,
    world: [F4; 7],
    image: U4,
}

#[repr(C)]
struct RawMat {
    fields: [F4; 11],
    images: U4,
}

#[repr(C)]
struct Emitter {
    tri: u32,
    cdf: f32,
    lum: f32,
    pad: f32,
}

/// One node of the single-precision BVH built here and traversed in kernels/Intersect.hip.
/// 64 bytes, one aligned cache line: both child boxes inline (c0 = left child meta.x, c1 =
/// right child meta.y), 6 floats each. Leaves (meta.z > 0) hold triangles
/// [meta.x, meta.x + meta.z) and keep their own bounds in c0.
#[repr(C, align(64))]
struct BvhNode {
    c0lo: [f32; 3],
    c0hi: [f32; 3],
    c1lo: [f32; 3],
    c1hi: [f32; 3],
    meta: U4,
}

#[repr(C)]
struct Blob {
    bytes: *const c_void,
    length: usize,
}

#[repr(C)]
struct Timings {
    build_ms: f64,
    trace_ms: f64,
    finish_ms: f64,
    name: [u8; 128],
}

const _: () = {
    assert!(std::mem::size_of::<Config>() == 256);
    assert!(std::mem::size_of::<RawMat>() == 192);
    assert!(std::mem::size_of::<Emitter>() == 16);
    assert!(std::mem::size_of::<BvhNode>() == 64);
};

extern "C" {
    fn bob_device(name: *mut u8, capacity: usize) -> i32;
    fn bob_render(
        buffers: *const Blob,
        settings: *const f32,
        denoise: u32,
        rgba: *mut u8,
        timings: *mut Timings,
        error: *mut u8,
        error_cap: usize,
    ) -> i32;
}

fn text(buf: &[u8]) -> String {
    let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

pub fn device() -> Result<String, String> {
    let mut name = [0; 256];
    // SAFETY: bob_device writes at most name.len() bytes and retains no references.
    match unsafe { bob_device(name.as_mut_ptr(), name.len()) } {
        0 => Ok(text(&name)),
        _ => Err(format!("ROCm: {}", text(&name))),
    }
}

fn blob<T>(v: &[T]) -> Blob {
    Blob { bytes: v.as_ptr().cast(), length: size_of_val(v) }
}

fn xyz(v: V3, w: f32) -> F4 {
    [v.x.to_f32(), v.y.to_f32(), v.z.to_f32(), w]
}

fn f4(x: Real, y: Real, z: Real, w: Real) -> F4 {
    [x.to_f32(), y.to_f32(), z.to_f32(), w.to_f32()]
}

fn material(m: &Material, tex: (V3, Real)) -> RawMat {
    RawMat {
        fields: [
            xyz(m.color, m.alpha.to_f32()),
            xyz(m.color2, m.shader_scale.to_f32()),
            xyz(m.emissive.mul(m.emission_strength), m.lit.to_f32()),
            f4(m.metallic, m.roughness, m.transmission, m.ior),
            f4(m.clearcoat, m.sheen, m.aniso, m.depth),
            [m.sk as f32, m.bump.to_f32(), m.snow.to_f32(), m.tscale.to_f32()],
            xyz(m.fx, m.sss.to_f32()),
            xyz(m.edge, 0.0),
            xyz(tex.0, tex.1.to_f32()),
            xyz(m.sss_radius, 0.0),
            xyz(m.sss_color, 0.0),
        ],
        images: [m.ti[0] as u32, m.ti[1] as u32, m.ti[2] as u32, 0],
    }
}

fn light(l: &RLight) -> [F4; 7] {
    [
        xyz(l.pos, l.kind as f32),
        xyz(l.dir, l.size.to_f32()),
        xyz(l.t, l.radius.to_f32()),
        xyz(l.b, l.cos_max.to_f32()),
        xyz(l.color, l.power.to_f32()),
        xyz(l.le, if l.camera { 1.0 } else { 0.0 }),
        [l.cos_out.to_f32(), l.cos_in.to_f32(), 0.0, 0.0],
    ]
}

// Avoid silently turning a small object at a large world offset into a plane.
pub(super) fn check_bounds(lo: V3, hi: V3) -> Result<(), String> {
    let size = hi.sub(lo);
    for axis in 0..3 {
        if size.axis(axis) > size.max_comp() * 1e-9 && lo.axis(axis).to_f32() == hi.axis(axis).to_f32() {
            return Err("ROCm would flatten a mesh at these coordinates. Move the scene closer to the origin or use --cpu.".to_owned());
        }
    }
    Ok(())
}

/// Binned-SAH binary BVH (8 bins) over the single-precision triangles sent to the GPU.
/// The returned order array permutes triangle indices; leaves point into it.
const BVH_LEAF: usize = 4;
const BVH_BINS: usize = 8;

fn area_half(lo: &[f32; 3], hi: &[f32; 3]) -> f32 {
    let dx = hi[0] - lo[0];
    let dy = hi[1] - lo[1];
    let dz = hi[2] - lo[2];
    if dx < 0.0 || dy < 0.0 || dz < 0.0 {
        0.0
    } else {
        dx * dy + dy * dz + dz * dx
    }
}

const BVH_MAX_DEPTH: usize = 28; // BOB_STACK (32) entries in the kernels' traversal stack

fn tree_depth(nodes: &[BvhNode]) -> usize {
    if nodes.is_empty() {
        return 0;
    }
    let mut stack = vec![(0u32, 0usize)];
    let mut maxd = 0;
    while let Some((i, d)) = stack.pop() {
        let node = &nodes[i as usize];
        if node.meta[2] > 0 {
            maxd = maxd.max(d);
        } else {
            stack.push((node.meta[0], d + 1));
            stack.push((node.meta[1], d + 1));
        }
    }
    maxd
}
fn build_bvh(tris: &[Tri]) -> Result<(Vec<BvhNode>, Vec<u32>), String> {
    let n = tris.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut bmin: Vec<[f32; 3]> = Vec::with_capacity(n);
    let mut bmax: Vec<[f32; 3]> = Vec::with_capacity(n);
    let mut cent: Vec<[f32; 3]> = Vec::with_capacity(n);
    for t in tris {
        let ps = [t.p0, t.p0.add(t.e1), t.p0.add(t.e2)];
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in ps {
            let a = [p.x.to_f32(), p.y.to_f32(), p.z.to_f32()];
            for k in 0..3 {
                lo[k] = lo[k].min(a[k]);
                hi[k] = hi[k].max(a[k]);
            }
        }
        bmin.push(lo);
        bmax.push(hi);
        cent.push([
            (ps[0].x.to_f32() + ps[1].x.to_f32() + ps[2].x.to_f32()) / 3.0,
            (ps[0].y.to_f32() + ps[1].y.to_f32() + ps[2].y.to_f32()) / 3.0,
            (ps[0].z.to_f32() + ps[1].z.to_f32() + ps[2].z.to_f32()) / 3.0,
        ]);
    }
    let mut ord: Vec<u32> = (0..n as u32).collect();
    let mut nodes: Vec<BvhNode> = Vec::with_capacity(2 * n);
    let mut order: Vec<u32> = Vec::with_capacity(n);

    if n <= BVH_LEAF {
        // Tiny scenes still get an inner root, so the kernels can assume nodes[0] has child boxes.
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for k in 0..3 {
            for i in 0..n {
                lo[k] = lo[k].min(bmin[i][k]);
                hi[k] = hi[k].max(bmax[i][k]);
            }
        }
        let leaf = BvhNode { c0lo: lo, c0hi: hi, c1lo: [0.0; 3], c1hi: [0.0; 3], meta: [0, 0, n as u32, 0] };
        let root = BvhNode { c0lo: lo, c0hi: hi, c1lo: [f32::MAX; 3], c1hi: [-f32::MAX; 3], meta: [1, 2, 0, 0] };
        nodes.push(root);
        nodes.push(leaf);
        nodes.push(BvhNode { c0lo: lo, c0hi: hi, c1lo: [0.0; 3], c1hi: [0.0; 3], meta: [0, 0, n as u32, 0] });
        return Ok((nodes, ord));
    }

    fn build(
        ord: &mut [u32],
        nodes: &mut Vec<BvhNode>,
        order: &mut Vec<u32>,
        cent: &[[f32; 3]],
        bmin: &[[f32; 3]],
        bmax: &[[f32; 3]],
        balanced: bool,
    ) -> (u32, [f32; 3], [f32; 3]) {
        let n = ord.len();
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut clo = [f32::INFINITY; 3];
        let mut chi = [f32::NEG_INFINITY; 3];
        for &i in ord.iter() {
            let i = i as usize;
            for k in 0..3 {
                lo[k] = lo[k].min(bmin[i][k]);
                hi[k] = hi[k].max(bmax[i][k]);
                clo[k] = clo[k].min(cent[i][k]);
                chi[k] = chi[k].max(cent[i][k]);
            }
        }
        let id = nodes.len() as u32;
        if n <= BVH_LEAF {
            let first = order.len() as u32;
            order.extend_from_slice(ord);
            let nlo = lo;
            let nhi = hi;
            nodes.push(BvhNode {
                c0lo: nlo,
                c0hi: nhi,
                c1lo: [0.0; 3],
                c1hi: [0.0; 3],
                meta: [first, 0, n as u32, 0],
            });
            return (id, nlo, nhi);
        }
        let mut axis = 0;
        let mut ext = -1.0f32;
        for k in 0..3 {
            let e = chi[k] - clo[k];
            if e > ext {
                ext = e;
                axis = k;
            }
        }
        let mut mid = n / 2;
        let by_centroid = |a: &u32, b: &u32| {
            cent[*a as usize][axis]
                .partial_cmp(&cent[*b as usize][axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        };
        if !balanced && ext > 0.0 && ext.is_finite() {
            let inv = BVH_BINS as f32 / ext;
            let mut cnt = [0u32; BVH_BINS];
            let mut blo = [[f32::INFINITY; 3]; BVH_BINS];
            let mut bhi = [[f32::NEG_INFINITY; 3]; BVH_BINS];
            for &i in ord.iter() {
                let i = i as usize;
                let b = (((cent[i][axis] - clo[axis]) * inv) as usize).min(BVH_BINS - 1);
                cnt[b] += 1;
                for k in 0..3 {
                    blo[b][k] = blo[b][k].min(bmin[i][k]);
                    bhi[b][k] = bhi[b][k].max(bmax[i][k]);
                }
            }
            // Cost of each split: area(left) * count(left) + area(right) * count(right).
            let mut lcost = [0.0f32; BVH_BINS];
            let mut lcnt = [0u32; BVH_BINS];
            let (mut alo, mut ahi, mut c) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3], 0u32);
            for b in 0..BVH_BINS {
                c += cnt[b];
                for k in 0..3 {
                    alo[k] = alo[k].min(blo[b][k]);
                    ahi[k] = ahi[k].max(bhi[b][k]);
                }
                lcnt[b] = c;
                lcost[b] = area_half(&alo, &ahi) * c as f32;
            }
            alo = [f32::INFINITY; 3];
            ahi = [f32::NEG_INFINITY; 3];
            c = 0;
            let mut best = f32::INFINITY;
            let mut split = 0usize;
            for b in (1..BVH_BINS).rev() {
                c += cnt[b];
                for k in 0..3 {
                    alo[k] = alo[k].min(blo[b][k]);
                    ahi[k] = ahi[k].max(bhi[b][k]);
                }
                let rc = lcnt[b - 1];
                if c == 0 || rc == 0 {
                    continue;
                }
                let cost = lcost[b - 1] + area_half(&alo, &ahi) * c as f32;
                if cost < best {
                    best = cost;
                    split = b;
                }
            }
            if split > 0 && best.is_finite() {
                mid = lcnt[split - 1] as usize;
                ord.sort_unstable_by_key(|&i| {
                    let f = (cent[i as usize][axis] - clo[axis]) * inv;
                    (f as usize).min(BVH_BINS - 1)
                });
            } else {
                ord.sort_unstable_by(by_centroid);
            }
        } else {
            ord.sort_unstable_by(by_centroid);
        }
        if mid == 0 || mid >= n {
            mid = n / 2;
        }
        let (left_slice, right_slice) = ord.split_at_mut(mid);
        nodes.push(BvhNode { c0lo: [0.0; 3], c0hi: [0.0; 3], c1lo: [0.0; 3], c1hi: [0.0; 3], meta: [0; 4] });
        let (left, llo, lhi) = build(left_slice, nodes, order, cent, bmin, bmax, balanced);
        let (right, rlo, rhi) = build(right_slice, nodes, order, cent, bmin, bmax, balanced);
        let nlo = lo;
        let nhi = hi;
        nodes[id as usize] = BvhNode {
            c0lo: llo,
            c0hi: lhi,
            c1lo: rlo,
            c1hi: rhi,
            meta: [left, right, 0, 0],
        };
        (id, nlo, nhi)
    }

    build(&mut ord, &mut nodes, &mut order, &cent, &bmin, &bmax, false);
    if tree_depth(&nodes) > BVH_MAX_DEPTH {
        // SAH can make a deep chain; a balanced tree keeps the kernel stack bounded.
        nodes.clear();
        order.clear();
        for (i, o) in ord.iter_mut().enumerate() {
            *o = i as u32;
        }
        build(&mut ord, &mut nodes, &mut order, &cent, &bmin, &bmax, true);
        if tree_depth(&nodes) > BVH_MAX_DEPTH {
            return Err("scene has too many triangles for the ROCm BVH stack".to_owned());
        }
    }
    Ok((nodes, order))
}

pub(super) fn render(
    ctx: &Ctx,
    cam: &Cam,
    rs: &RenderSettings,
    [w, h, spp]: [usize; 3],
    exposure: f64,
    bloom: Real,
    nlights: usize,
) -> Result<Image, String> {
    let bounces = u32::try_from(ctx.bounces).map_err(|_| "ROCm bounce count exceeds 32 bits".to_owned())?;
    // A box blur's radius scales with the image height. The total-pixel
    // budget alone permits very thin images with hundreds of thousands of
    // taps per pixel, which would stall a single GPU submission.
    if bloom.0 > 0.0 && h > 16_384 {
        return Err("ROCm bloom supports heights up to 16384. Set render(bloom=0) or use --cpu.".to_owned());
    }
    let bvh = ctx.bvh;
    let n = bvh.tris.len();
    if n > u32::MAX as usize / 3 || ctx.edges.len() > u32::MAX as usize {
        return Err("ROCm triangle or edge index exceeds 32 bits".to_owned());
    }
    let (nodes, order) = build_bvh(&bvh.tris)?;
    // Vertices and shading attributes are stored in BVH leaf order, so a leaf reads
    // contiguous triangles and attributes; triangle indices from here on are leaf slots.
    let mut slot_of = vec![0u32; n];
    for (slot, &orig) in order.iter().enumerate() {
        slot_of[orig as usize] = slot as u32;
    }
    let mut vertices = Vec::with_capacity(n * 3);
    for &orig in &order {
        let t = &bvh.tris[orig as usize];
        for p in [t.p0, t.e1, t.e2] {
            let v = xyz(p, 0.0);
            if !v[..3].iter().all(|x| x.is_finite()) {
                return Err("ROCm requires finite single-precision coordinates".to_owned());
            }
            vertices.push(v);
        }
    }
    let attrs: Vec<_> = order
        .iter()
        .map(|&orig| {
            let a = &bvh.attrs[orig as usize];
            [xyz(a.n0, f32::from_bits(a.mat)), xyz(a.n1, f32::from_bits(a.edge)), xyz(a.n2, 0.0)]
        })
        .collect();
    let edges: Vec<_> = ctx.edges.iter().map(|&v| xyz(v, 0.0)).collect();
    let materials: Vec<_> = ctx.mats.iter().zip(ctx.tex).map(|(m, &t)| material(m, t)).collect();
    let lights: Vec<_> = ctx.lights.iter().map(light).collect();
    let emitters: Vec<_> = ctx
        .emit_tri
        .iter()
        .enumerate()
        .map(|(i, &tri)| Emitter {
            tri: slot_of[tri as usize],
            cdf: ctx.emit_cdf[i].to_f32(),
            lum: ctx.emit_lum[i].to_f32(),
            pad: 0.0,
        })
        .collect();
    let mut images = Vec::new();
    let mut pixels = Vec::new();
    let mut hdri = [0; 4];
    for (i, img) in ctx.imgs.iter().enumerate() {
        let start = pixels.len();
        if start.saturating_add(img.px.len()) > u32::MAX as usize {
            return Err("ROCm texture index exceeds 32 bits".to_owned());
        }
        let info = [img.w as u32, img.h as u32, start as u32, 0];
        images.push(info);
        let env = i + 1 == ctx.imgs.len() && !ctx.env.img.is_empty();
        if env {
            hdri = info;
        }
        pixels.extend(img.px.iter().enumerate().map(|(j, &p)| xyz(p, if env { ctx.env.cdf[j].to_f32() } else { 0.0 })));
    }
    if ctx.mats.iter().flat_map(|m| m.ti).any(|id| id as usize > images.len()) {
        return Err("missing texture referenced by a material".to_owned());
    }
    let world = ctx.world;
    let (ground_z, ground_id) = ctx.ground.map_or((0.0, u32::MAX), |(z, id)| (z.to_f32(), id as u32));
    let cfg = Config {
        camera: [
            xyz(cam.pos, cam.tan_half.to_f32()),
            xyz(cam.fwd, if cam.ortho { cam.ortho_h.to_f32() } else { 0.0 }),
            xyz(cam.right, cam.aperture.to_f32()),
            xyz(cam.up, cam.focus.to_f32()),
        ],
        params: [ground_z, ctx.clamp.to_f32(), ctx.pix.to_f32(), ctx.emit_total.to_f32()],
        frame: [w as u32, h as u32, spp as u32, bounces],
        counts: [ground_id, lights.len() as u32, emitters.len() as u32, n as u32],
        options: [rs.seed as u32, (rs.seed >> 32) as u32, ctx.opaque.iter().all(|&x| x) as u32, 0],
        world: [
            xyz(world.top, world.strength.to_f32()),
            xyz(world.horizon, world.physical.to_f32()),
            xyz(world.bottom, world.fog.to_f32()),
            xyz(world.sun_dir, world.sun_strength.to_f32()),
            xyz(world.glow, world.glow_height.to_f32()),
            xyz(world.fog_color, world.fog_height.to_f32()),
            [ctx.env.rot.to_f32(), 0.0, 0.0, 0.0],
        ],
        image: hdri,
    };
    let buffers = [
        blob(slice::from_ref(&cfg)),
        blob(&vertices),
        blob(&attrs),
        blob(&edges),
        blob(&materials),
        blob(&lights),
        blob(&emitters),
        blob(&images),
        blob(&pixels),
        blob(&nodes),
    ];
    let settings = [exposure as f32, rs.tonemap as f32, bloom.0.min(1.0) as f32, rs.lens.to_f32()];
    let mut rgba = vec![0u8; w * h * 4];
    let mut timing = Timings { build_ms: 0.0, trace_ms: 0.0, finish_ms: 0.0, name: [0; 128] };
    let mut err = [0; 16384];
    // SAFETY: all ten buffers are live and contain only contiguous initialized
    // scalar data. The HIP bridge copies the inputs, waits for completion and returns
    // exactly width * height RGBA pixels before any of these values can be dropped.
    let status = unsafe {
        bob_render(
            buffers.as_ptr(),
            settings.as_ptr(),
            (rs.denoise && spp < 4096) as u32,
            rgba.as_mut_ptr(),
            &mut timing,
            err.as_mut_ptr(),
            err.len(),
        )
    };
    if status != 0 {
        return Err(format!("ROCm: {} (use --cpu for the reference renderer)", text(&err)));
    }
    let mut rgb = Vec::with_capacity(w * h * 3);
    for p in rgba.chunks_exact(4) {
        rgb.extend_from_slice(&p[..3]);
    }
    let stats = format!(
        "render backend=rocm {w}x{h} spp={spp} bounces={} tris={n} lights={nlights} device=\"{}\" as={:.3}ms trace={:.3}ms finish={:.3}ms",
        ctx.bounces, text(&timing.name), timing.build_ms, timing.trace_ms, timing.finish_ms
    );
    Ok(Image { w, h, rgb, a: Vec::new(), stats })
}
