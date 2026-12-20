use super::{prepare_frame, render_image, write_frame, Interp, Opts};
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
            stats = write_frame(render_image(&it.scene, o)?, o, k, n, fps, written)?;
        }
        return Ok(stats);
    }

    // 解释器包含 Rc，保留在主线程。两个同步通道只交接当前场景和成品图像。
    thread::scope(|scope| {
        let (send_scene, scenes) = sync_channel(0);
        let (send_image, images) = sync_channel(0);
        let mut next = mem::replace(it, Interp::new());
        let last = &mut it.scene;
        let renderer = scope.spawn(move || -> Result<(), String> {
            for scene in scenes {
                *last = scene?;
                let image = render_image(last, o)?;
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
                .map(|_| mem::replace(&mut next, Interp::new()).scene);
            let failed = scene.is_err();
            if send_scene.send(scene).is_err() || failed {
                break;
            }
        }
        drop(send_scene);
        // 先报告较早帧的写入错误，再检查后续帧的求值和渲染错误。
        let stats = writer.join().expect("frame writer panicked")?;
        renderer.join().expect("frame renderer panicked")?;
        Ok(stats)
    })
}
