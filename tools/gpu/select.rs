//! Which renderer a scene gets: the cards, the choice on the command line, and what still needs the CPU.
use super::bridge;
use super::{Held, Image, Mesh, Real, Rows, Scene};
use std::sync::atomic::{AtomicBool, Ordering};

/// Without a flag, a GPU renders if there is one.
pub fn wanted() -> bool {
    bridge::ready().is_ok()
}

/// Whether the command line asks for a card: then one that fails is an error.
static ASKED: AtomicBool = AtomicBool::new(false);

/// `--gpu` (an empty name) or `--device N`.
pub fn choose(n: &str) -> Result<(), String> {
    ASKED.store(true, Ordering::Relaxed);
    if !n.is_empty() {
        bridge::choose(n.parse().map_err(|_| "--device expects gpu, cpu or a number from `devices`".to_owned())?);
    }
    bridge::ready().map_err(|e| format!("{e}\nUse --cpu to render without one."))
}

pub fn devices() -> String {
    bridge::devices()
}

/// Bob's `render`. If nobody asked for a card, one that fails leaves this picture and the rest to the CPU.
#[allow(clippy::too_many_arguments)]
pub fn render(sc: &Scene, parts: &Vec<&Mesh>, gpu: bool, clock: &dyn Fn() -> Real, sum: &mut Rows, moment: usize, last: bool, held: &mut Held) -> Result<Image, String> {
    static LOST: AtomicBool = AtomicBool::new(false);
    let gpu = gpu && !LOST.load(Ordering::Relaxed);
    let image = super::render_on(sc, parts, gpu, clock, sum, moment, last, held);
    match image {
        Err(e) if gpu && moment == 0 && !ASKED.load(Ordering::Relaxed) => {
            LOST.store(true, Ordering::Relaxed);
            eprintln!("note: rendering on the CPU, because the GPU did not\n  {e}");
            super::render_on(sc, parts, false, clock, sum, moment, last, held)
        }
        image => image,
    }
}

/// Set for the processes that share a batch: the number of the card, then the file whose lock is the turn.
const MARK: &str = "BOB_GPU_SHARE";
fn mark() -> Option<(i32, std::ffi::OsString)> {
    let s = std::env::var_os(MARK)?.into_string().ok()?;
    let (card, file) = s.split_once(' ')?;
    Some((card.parse().ok()?, file.into()))
}

/// Renders the scripts of a batch in two processes for every card: one reads its next scene while the other
/// has the card. None if this is one of them, or there is nothing to share.
pub fn halves(scripts: &[String]) -> Option<Result<(), String>> {
    if scripts.len() < 2 || scripts.iter().any(|s| s == "-") || std::env::var_os(MARK).is_some() {
        return None;
    }
    let team = bridge::team();
    // Who holds the lock on its card's file has the card: two at once would only slow each other down.
    let turns: Vec<_> = team.iter().map(|n| std::env::temp_dir().join(format!("bob-gpu-{}-{n}", std::process::id()))).collect();
    for turn in &turns {
        std::fs::File::create(turn).ok()?;
    }
    let several = (team.len() * 2).min(scripts.len());
    let all: Vec<_> = (0..several).map(|k| {
        let mut n = 0;
        let args = std::env::args().skip(1).filter(|a| {
            let script = scripts.contains(a);
            n += usize::from(script);
            !script || (n - 1) % several == k
        }).collect();
        std::env::set_var(MARK, format!("{} {}", team[k % team.len()], turns[k % team.len()].display()));
        process::start(args)
    }).collect();
    let mut result = Ok(());
    for one in all {
        match one.map(process::done) {
            Err(e) => result = Err(format!("cannot start another bob-gpu: {e}")),
            Ok(false) => result = Err(String::new()), // it has said why
            Ok(true) => {}
        }
    }
    for turn in turns {
        let _ = std::fs::remove_file(turn);
    }
    Some(result)
}

/// This program once more, with other arguments. Not std::process on Linux, where that asks for a C
/// library newer than that of many a machine.
#[cfg(unix)]
mod process {
    use std::ffi::{c_char, c_void, CString};
    use std::ptr::null;
    extern "C" {
        static environ: *const *const c_char;
        fn posix_spawn(id: *mut i32, path: *const c_char, files: *const c_void, how: *const c_void, args: *const *const c_char, env: *const *const c_char) -> i32;
        fn waitpid(id: i32, code: *mut i32, options: i32) -> i32;
    }
    pub fn start(args: Vec<String>) -> std::io::Result<i32> {
        let bob = std::env::current_exe()?.into_os_string();
        let bob = CString::new(std::os::unix::ffi::OsStringExt::into_vec(bob))?;
        let args = args.into_iter().map(CString::new).collect::<Result<Vec<_>, _>>()?;
        let list: Vec<_> = [&bob].into_iter().chain(&args).map(|s| s.as_ptr()).chain([null()]).collect();
        let mut id = 0;
        // SAFETY: the list ends in null, and all it points to lives until the call is over. Nothing
        // else in the program changes the environment at this time.
        match unsafe { posix_spawn(&mut id, bob.as_ptr(), null(), null(), list.as_ptr(), environ) } {
            0 => Ok(id),
            e => Err(std::io::Error::from_raw_os_error(e)),
        }
    }
    pub fn done(id: i32) -> bool {
        let mut code = 0;
        // SAFETY: `code` is one integer, and `id` a process that `start` has started.
        unsafe { waitpid(id, &mut code, 0) == id && code == 0 }
    }
}
#[cfg(windows)]
mod process {
    pub fn start(args: Vec<String>) -> std::io::Result<std::process::Child> {
        std::process::Command::new(std::env::current_exe()?).args(args).spawn()
    }
    pub fn done(mut child: std::process::Child) -> bool {
        child.wait().is_ok_and(|code| code.success())
    }
}

/// Waits until the other process of a shared batch is done with the card, and has it until this is dropped.
pub(super) fn turn() -> Option<std::fs::File> {
    let file = std::fs::File::open(mark()?.1).ok()?;
    file.lock().ok()?;
    Some(file)
}

/// The card that a process of a shared batch has.
pub(super) fn shared() -> Option<i32> {
    mark().map(|m| m.0)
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
