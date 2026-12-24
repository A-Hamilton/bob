"""Stream evaluated Bob frames to PNG, GIF or Y4M without a video dependency."""

import os
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import GifImagePlugin, Image

from bob_scene import _check_time, read_scene


def _rgb(result):
    return np.ascontiguousarray(result[:, :, :3], dtype=np.uint8)


def save_png(output, result):
    """Publish a single PNG only after the encoder finishes."""
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False, suffix=".png") as file:
        tmp = Path(file.name)
    try:
        Image.fromarray(_rgb(result)).save(tmp, compress_level=2)
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)


# Match the ordered dither and shared colour cube from src/export.rt. Pillow
# encodes one complete frame at a time, including repeated identical frames.
_BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.uint16)
_PALETTE = bytes(
    c for i in range(256) for c in (min(i // 42, 5) * 51, i // 6 % 7 * 85 // 2, i % 6 * 51)
)


def _gif(stream, rgb, fps, frame):
    h, w = rgb.shape[:2]
    dither = np.tile(_BAYER * 510 + 255, ((h + 3) // 4, (w + 3) // 4))[:h, :w]
    indices = np.zeros((h, w), np.uint8)
    for channel, levels, stride in ((0, 5, 42), (1, 6, 6), (2, 5, 1)):
        value = rgb[:, :, channel].astype(np.uint16) * (32 * levels) + dither
        indices += (value // 8160 * stride).astype(np.uint8)
    image = Image.fromarray(indices)
    image.putpalette(_PALETTE)
    if frame == 0:
        header, _ = GifImagePlugin.getheader(image, info={"loop": 0})
        stream.writelines(header)
    # Round frame boundaries as in src/export.rt so 30 fps gets 3, 3, 4 centiseconds.
    delay_ms = 10 * max(2, (frame + 1) * 100 // fps - frame * 100 // fps)
    stream.writelines(GifImagePlugin.getdata(image, duration=delay_ms, disposal=1))


def _y4m(stream, rgb, fps, first):
    h, w = rgb.shape[:2]
    if first:
        stream.write(f"YUV4MPEG2 W{w} H{h} F{fps}:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL\n".encode())
    stream.write(b"FRAME\n")
    # Bob's full-range BT.601 integer coefficients. Downsample chroma before
    # rounding, extending the last row or column for odd frame dimensions.
    # Keep strips near 64K pixels without splitting a 2x2 chroma block.
    rows = 2 * max(1, 32768 // max(1, w))
    for plane, weights in enumerate(((77, 150, 29), (-43, -85, 128), (128, -107, -21))):
        for start in range(0, h, rows):
            a = rgb[start : start + rows] @ np.array(weights, np.int32)
            if plane:
                if len(a) % 2 or w % 2:
                    a = np.pad(a, ((0, len(a) % 2), (0, w % 2)), mode="edge")
                a = a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]
                a = np.minimum(255, 128 + (a + 512) // 1024)
            else:
                a = (a + 128) // 256
            stream.write(a.astype(np.uint8))


def _ms(start):
    return round(1000 * (time.perf_counter() - start), 3)


def _summary(reports):
    # Settings describe the first frame. Timing totals include optional work
    # such as a geometry kernel that may only run on some frames.
    summary = dict(reports[0])
    summary.pop("frame")
    if len(reports) > 1:
        summary["frame_reports"] = reports
        for key in sorted({k for report in reports for k in report if k.endswith("_ms")}):
            summary[key] = round(sum(report.get(key, 0) for report in reports), 3)
    warnings = [msg for report in reports for msg in report.get("warnings", [])]
    summary["warnings"] = list(dict.fromkeys(warnings))
    return summary


def render_animation(
    script, output, render_frame, *, frames=None, fps=None, scene_reader=read_scene
):
    """Call render_frame(scene) -> (RGB[A] in 0..255, stats) once per output frame.

    Keep one scene and image in memory. Stage all files beside the destination
    so a failed trace or encode leaves even a previous PNG sequence intact.
    """
    start = time.perf_counter()
    script, output = Path(script), Path(output).absolute()
    ext = output.suffix.lower()
    if ext not in (".png", ".gif", ".y4m"):
        raise ValueError("GPU output must be PNG, GIF or Y4M")
    if not output.parent.is_dir():
        raise ValueError("Output folder does not exist")
    _check_time(0, frames, fps)
    source = script.read_text(encoding="utf-8-sig")
    # Match cmd_eval in src/cli.rt. Frame 0 discovers the script defaults.
    # A single still keeps that evaluation, even with render(fps=...).
    scene = scene_reader(script, source=source, frame=0, frames=frames, fps=fps)
    discovery_ms = _ms(start)
    n = frames if frames is not None else int(scene["render"].get("frames", 1))
    rate = fps if fps is not None else int(scene["render"].get("fps", 30))
    _check_time(0, n, rate)
    if n > 1 and (n, rate) != (frames or 1, fps or 30):
        scene = None

    paths = [output]
    if n > 1 and ext == ".png":
        paths = [output.with_name(f"{output.stem}_{k:04d}{output.suffix}") for k in range(n)]
    original = script.resolve()
    for path in paths:
        if path.resolve() == original:
            raise ValueError("Choose a distinct output file")
        if path.exists() and not path.is_file():
            raise ValueError(f"Expected an output file: {path}")

    reports = []
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".bob-") as folder:
        staged = [Path(folder) / path.name for path in paths]
        with nullcontext() if ext == ".png" else staged[0].open("wb") as stream:
            for k in range(n):
                try:
                    before = time.perf_counter()
                    if scene is None:
                        scene = scene_reader(script, source=source, frame=k, frames=n, fps=rate)
                    scene_ms = round(_ms(before) + (0 if k else discovery_ms), 3)
                    result, stats = render_frame(scene)
                    scene = None
                    encode = time.perf_counter()
                    if ext == ".png":
                        save_png(staged[k], result)
                    else:
                        if k == 0:
                            size = result.shape[:2]
                        elif result.shape[:2] != size:
                            raise ValueError("Video frame dimensions must stay constant")
                        if ext == ".gif":
                            _gif(stream, _rgb(result), rate, k)
                        else:
                            _y4m(stream, _rgb(result), rate, k == 0)
                    del result
                    reports.append(
                        dict(stats, frame=k, bob_scene_ms=scene_ms, encode_ms=_ms(encode))
                    )
                except (ValueError, RuntimeError, OSError) as exc:
                    if n == 1:
                        raise
                    error = ValueError if isinstance(exc, ValueError) else RuntimeError
                    raise error(f"frame {k}: {exc}") from exc
            if ext == ".gif":
                stream.write(b";")
        summary = _summary(reports)
        for src, dst in zip(staged, paths):
            os.replace(src, dst)

    if ext == ".png":
        summary["post_png_ms"] = summary["encode_ms"]
    summary.update(
        ok=True,
        output=str(paths[0]),
        written=[str(path) for path in paths],
        frames=n,
        fps=rate,
        elapsed_ms=_ms(start),
    )
    return summary
