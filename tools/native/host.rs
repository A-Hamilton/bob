//! What Bob needs from the system beyond Rust's standard library, for the builds by build.py.
//! On Linux and macOS that is close to nothing.

/// Runs Bob. A panic is a line on standard error and the exit code 101, with no window of the system's.
pub fn start(run: fn()) {
    std::panic::set_hook(Box::new(|p| {
        let what = p.payload();
        let what = what.downcast_ref::<String>().map(|s| s.as_str()).or(what.downcast_ref::<&str>().copied());
        eprintln!("bob stopped: {}", what.unwrap_or("panic"));
        std::process::exit(101);
    }));
    system::check();
    run();
}

pub use system::{cores, place};

/// The arguments, with the scripts that a pattern such as `*.pipe` or `parts\*.pipe` stands for: the shells of
/// Windows pass it on as it is. One that fits nothing stays, so that the error names it.
#[cfg(windows)]
pub fn args() -> Vec<String> {
    let mut out = Vec::new();
    for a in std::env::args_os() {
        let a = a.to_string_lossy().into_owned();
        let cut = a.rfind(['/', '\\', ':']).map_or(0, |i| i + 1);
        let (dir, name) = a.split_at(cut);
        let mut some = Vec::new();
        if name.contains(['*', '?']) && name.ends_with(".pipe") {
            for f in std::fs::read_dir(if dir.is_empty() { "." } else { dir }).into_iter().flatten().flatten() {
                let f = f.file_name().to_string_lossy().into_owned();
                if fits(name, &f) {
                    let path = [dir, &f[..]].concat();
                    let at = some.partition_point(|p| *p < path);
                    some.insert(at, path);
                }
            }
        }
        if some.is_empty() {
            some.push(a);
        }
        out.append(&mut some);
    }
    out
}

/// Whether the name fits the pattern: `*` stands for any characters, `?` for one.
#[cfg(windows)]
fn fits(p: &str, s: &str) -> bool {
    let (mut q, mut t) = (p.chars(), s.chars());
    match (q.next(), t.next()) {
        (None, None) => true,
        (Some('*'), c) => fits(q.as_str(), s) || (c.is_some() && fits(p, t.as_str())),
        (Some('?'), Some(_)) => fits(q.as_str(), t.as_str()),
        (Some(a), Some(b)) => a.eq_ignore_ascii_case(&b) && fits(q.as_str(), t.as_str()),
        _ => false,
    }
}

/// The text of a script. Editors and shells on Windows also write UTF-16.
pub fn text(b: Vec<u8>) -> std::io::Result<String> {
    let wide = |of: fn([u8; 2]) -> u16| String::from_utf16(&b[2..].chunks_exact(2).map(|c| of([c[0], c[1]])).collect::<Vec<_>>()).ok();
    let s = match &b[..] {
        [0xff, 0xfe, ..] => wide(u16::from_le_bytes),
        [0xfe, 0xff, ..] => wide(u16::from_be_bytes),
        _ => String::from_utf8(b).ok(),
    };
    s.ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "stream did not contain valid UTF-8"))
}

#[cfg(not(windows))]
mod system {
    pub fn check() {
        #[cfg(target_arch = "x86_64")]
        super::check_x86();
    }

    pub fn cores() -> usize {
        std::thread::available_parallelism().map_or(4, |n| n.get())
    }

    pub fn place(_: usize) {}
}

/// The program is compiled for processors with AVX2, as Bob's Linux file is: every one from Intel since 2013 and
/// AMD since 2015, but for a few small ones.
#[cfg(target_arch = "x86_64")]
fn check_x86() {
    use std::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};
    #[target_feature(enable = "xsave")]
    unsafe fn saved() -> u64 {
        _xgetbv(0)
    }
    // AVX, FMA and OSXSAVE; AVX2, BMI1 and BMI2; the system keeps the wide registers.
    let ok = {
        let (a, b) = (__cpuid(1).ecx, if __cpuid(0).eax >= 7 { __cpuid_count(7, 0).ebx } else { 0 });
        a >> 27 & a >> 28 & a >> 12 & b >> 5 & b >> 3 & b >> 8 & 1 == 1 && unsafe { saved() } & 6 == 6
    };
    if !ok {
        eprintln!("error: Bob needs a processor with AVX2 (Intel from 2013, AMD from 2015)");
        std::process::exit(1);
    }
}

#[cfg(windows)]
mod system {
    use std::ffi::c_void;

    #[repr(C)]
    struct Affinity {
        mask: usize,
        group: u16,
        unused: [u16; 3],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetActiveProcessorGroupCount() -> u16;
        fn GetActiveProcessorCount(group: u16) -> u32;
        fn GetCurrentThread() -> *mut c_void;
        fn SetThreadGroupAffinity(thread: *mut c_void, to: *const Affinity, was: *mut Affinity) -> i32;
    }

    pub fn check() {
        super::check_x86();
    }

    /// Windows keeps processors in groups of up to 64, and a program starts in one of them.
    pub fn cores() -> usize {
        // SAFETY: neither call takes a pointer.
        let (groups, all) = unsafe { (GetActiveProcessorGroupCount(), GetActiveProcessorCount(0xffff) as usize) };
        let here = std::thread::available_parallelism().map_or(4, |n| n.get());
        if groups > 1 { all.max(here) } else { here }
    }

    /// Puts the calling thread, the `k`th of its kind, in one of the groups, each taking as many as it has processors.
    pub fn place(k: usize) {
        // SAFETY: `to` lives through the call, which keeps no pointer.
        unsafe {
            let groups = GetActiveProcessorGroupCount();
            if groups < 2 {
                return;
            }
            let mut k = k % (GetActiveProcessorCount(0xffff) as usize).max(1);
            for group in 0..groups {
                let n = GetActiveProcessorCount(group) as usize;
                if k < n {
                    let mask = if n >= 64 { usize::MAX } else { (1 << n) - 1 };
                    SetThreadGroupAffinity(GetCurrentThread(), &Affinity { mask, group, unused: [0; 3] }, std::ptr::null_mut());
                    return;
                }
                k -= n;
            }
        }
    }
}
