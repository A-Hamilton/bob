use super::{prepare_frame, render_image, write_frame, Interp, Opts, Scene};
use crate::math::Real;
use std::mem;
use std::sync::mpsc::sync_channel;
use std::thread;

pub(super) fn run(
    it: &mut Interp,
    src: &str,
    o: &Opts,
    n: usize,
    fps: usize,
    written: &mut Vec<String>,
) -> Result<String, String> {
    if o.renders.is_empty() {
        return Ok(String::new());
    }
    if n == 1 || !o.metal {
        let mut stats = String::new();
        for k in 0..n {
            prepare_frame(it, src, o, k, n, fps)?;
            let image = render_image(&it.scene, o)?;
            it.gain = image.gain;
            stats = write_frame(image, o, k, n, fps, written)?;
        }
        return Ok(stats);
    }

    // The interpreter holds Rc values, so it stays on this thread. Two rendezvous channels
    // hand over only the current scene and the finished image.
    thread::scope(|scope| {
        let (send_scene, scenes) = sync_channel(0);
        let (send_image, images) = sync_channel(0);
        let mut next = mem::replace(it, Interp::new());
        let last = &mut it.scene;
        let renderer = scope.spawn(move || -> Result<(), String> {
            let mut gain = Real(0.0);
            for scene in scenes {
                *last = scene?;
                if last.render.meter <= Real(0.0) {
                    last.render.meter = gain;
                }
                let image = render_image(last, o)?;
                gain = image.gain;
                if send_image.send(image).is_err() {
                    break;
                }
            }
            Ok(())
        });
        let writer = scope.spawn(move || -> Result<String, String> {
            let mut stats = String::new();
            for (k, image) in images.into_iter().enumerate() {
                stats = write_frame(image, o, k, n, fps, written)?;
            }
            Ok(stats)
        });
        for k in 0..n {
            let scene = prepare_frame(&mut next, src, o, k, n, fps)
                .map(|_| mem::replace(&mut next.scene, Scene::new()));
            let failed = scene.is_err();
            if send_scene.send(scene).is_err() || failed {
                break;
            }
        }
        drop(send_scene);
        // Report a write error from an earlier frame before evaluation or render errors
        // from later ones.
        let stats = writer.join().expect("frame writer panicked")?;
        renderer.join().expect("frame renderer panicked")?;
        Ok(stats)
    })
}
