//! Which renderer a scene gets: the cards, the choice on the command line, and what still needs the CPU.
use super::bridge;
use super::Mesh;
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

/// Whether the GPU renders this moment of a frame. If not, says once why.
pub(super) fn can(parts: &[&Mesh], moment: usize, last: bool) -> bool {
    static CPU: AtomicBool = AtomicBool::new(false);
    static SAID: AtomicBool = AtomicBool::new(false);
    bridge::MOMENT.set((moment as u32, last));
    // The moments of a frame are added up in one place, so the first decides for all of them.
    if moment == 0 {
        CPU.store(parts.iter().any(|m| flat(m)), Ordering::Relaxed);
    }
    let cpu = CPU.load(Ordering::Relaxed);
    if cpu && !SAID.swap(true, Ordering::Relaxed) {
        eprintln!("note: rendering on the CPU, because a part is too small this far from the origin for the GPU");
    }
    !cpu
}

/// Whether single precision would flatten the part, as gpu.rs checks.
fn flat(m: &Mesh) -> bool {
    let (lo, hi) = super::extent(&m.verts);
    super::gpu::check_bounds(lo, hi).is_err()
}
