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

const MARK: &str = "BOB_GPU_SHARE";

/// Renders the scripts of a batch in two processes: one reads its next scene while the other has the
/// card. None if this is one of the two, or there is nothing to share.
pub fn share(scripts: &[String]) -> Option<Result<(), String>> {
    if scripts.len() < 2 || scripts.iter().any(|s| s == "-") || std::env::var_os(MARK).is_some() {
        return None;
    }
    let bob = std::env::current_exe().ok()?;
    // Who holds the lock on this file has the card: two at once would only slow each other down.
    let turn = std::env::temp_dir().join(format!("bob-gpu-{}", std::process::id()));
    std::fs::File::create(&turn).ok()?;
    let both: Vec<_> = (0..2).map(|k| {
        let mut n = 0;
        let args = std::env::args().skip(1).filter(|a| {
            let script = scripts.contains(a);
            n += usize::from(script);
            !script || n % 2 == k
        });
        std::process::Command::new(&bob).args(args).env(MARK, &turn).spawn()
    }).collect();
    let mut result = Ok(());
    for child in both {
        match child.and_then(|mut c| c.wait()) {
            Ok(s) if s.success() => {}
            Ok(_) => result = Err(String::new()), // it has said why
            Err(e) => result = Err(format!("cannot start another bob-gpu: {e}")),
        }
    }
    let _ = std::fs::remove_file(turn);
    Some(result)
}

/// Waits until the other process of a shared batch is done with the card, and has it until this is dropped.
pub(super) fn turn() -> Option<std::fs::File> {
    let file = std::fs::File::open(std::env::var_os(MARK)?).ok()?;
    file.lock().ok()?;
    Some(file)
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
