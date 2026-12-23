//! Which renderer a scene gets: the cards, the choice on the command line, and what still needs the CPU.
use super::bridge;
use super::{Mesh, Scene};
use std::sync::atomic::{AtomicBool, Ordering};

/// Without a flag, a GPU renders if there is one.
pub fn wanted() -> bool {
    bridge::ready().is_ok()
}

/// `--gpu` (an empty name) or `--device N`.
pub fn choose(n: &str) -> Result<(), String> {
    if !n.is_empty() {
        bridge::choose(n.parse().map_err(|_| "--device expects gpu, cpu or a number from `devices`".to_owned())?);
    }
    bridge::ready().map_err(|e| format!("{e}\nUse --cpu to render without one."))
}

pub fn devices() -> String {
    bridge::devices()
}

/// Whether the GPU can render this scene. If not, says once what it is that the CPU has to do.
pub(super) fn can(sc: &Scene, parts: &[&Mesh], one: bool) -> bool {
    let missing = if !one {
        "motion blur"
    } else if sc.has_coat_map() {
        "clearcoat_tex="
    } else if sc.uv_maps() {
        "a picture put on by UVs"
    } else if parts.iter().any(|m| flat(m)) {
        "a part this small this far from the origin"
    } else {
        return true;
    };
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        eprintln!("note: rendering on the CPU, because the GPU renderer does not have {missing} yet");
    }
    false
}

/// Whether single precision would flatten the part, as gpu.rs checks.
fn flat(m: &Mesh) -> bool {
    let (lo, hi) = super::extent(&m.verts);
    super::gpu::check_bounds(lo, hi).is_err()
}
