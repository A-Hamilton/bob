//! Which renderer a scene gets: the cards, the choice on the command line, and what still needs the CPU.
use super::bridge;
use super::Mesh;
use std::ffi::{c_char, c_void, CString};
use std::ptr::null;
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
pub fn halves(scripts: &[String]) -> Option<Result<(), String>> {
    if scripts.len() < 2 || scripts.iter().any(|s| s == "-") || std::env::var_os(MARK).is_some() {
        return None;
    }
    let text = |s: std::ffi::OsString| CString::new(std::os::unix::ffi::OsStringExt::into_vec(s)).ok();
    let bob = text(std::env::current_exe().ok()?.into())?;
    // Who holds the lock on this file has the card: two at once would only slow each other down.
    let turn = std::env::temp_dir().join(format!("bob-gpu-{}", std::process::id()));
    std::fs::File::create(&turn).ok()?;
    std::env::set_var(MARK, &turn);
    let env: Vec<_> = std::env::vars_os().filter_map(|(k, v)| {
        let mut s = k;
        s.push("=");
        s.push(v);
        text(s)
    }).collect();
    let list = |v: &[CString]| -> Vec<*const c_char> { v.iter().map(|s| s.as_ptr()).chain([null()]).collect() };
    let both = [0, 1].map(|k| {
        let mut n = 0;
        let args: Vec<_> = std::env::args().filter(|a| {
            let script = scripts.contains(a);
            n += usize::from(script);
            !script || n % 2 == k
        }).filter_map(|a| text(a.into())).collect();
        let mut id = 0;
        // SAFETY: both lists end in null, and all they point to lives until the call is over.
        (unsafe { posix_spawn(&mut id, bob.as_ptr(), null(), null(), list(&args).as_ptr(), list(&env).as_ptr()) }, id)
    });
    let mut result = Ok(());
    for (error, id) in both {
        let mut code = 0;
        // SAFETY: `code` is one integer, and `id` the process that the call above has started.
        if error != 0 {
            result = Err(format!("cannot start another bob-gpu (error {error})"));
        } else if unsafe { waitpid(id, &mut code, 0) } != id || code != 0 {
            result = Err(String::new()); // it has said why
        }
    }
    let _ = std::fs::remove_file(turn);
    Some(result)
}

// Not std::process, which asks for a C library newer than that of many a Linux.
extern "C" {
    fn posix_spawn(id: *mut i32, path: *const c_char, files: *const c_void, how: *const c_void, args: *const *const c_char, env: *const *const c_char) -> i32;
    fn waitpid(id: i32, code: *mut i32, options: i32) -> i32;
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
