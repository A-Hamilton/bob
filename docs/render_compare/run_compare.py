#!/usr/bin/env python3
"""Bob vs Blender Cycles on the same scene (scene.pipe / blender_scene.py).

Renders 640x480 at SPP samples, 6 bounces, 4 threads, Standard view
transform (Bob: tonemap="none"), with and without denoising, and records:
  bob_wall      whole bob process (startup, scene build, BVH, trace, PNG)
  bob_render    Bob's own trace+denoise time from its stats line
  blender_wall  whole blender process (startup, scene build, render, PNG)
  blender_render  time around bpy.ops.render.render only
Writes bob_*.png, cycles_*.png, side_by_side_*.png and results.json here.
usage: run_compare.py [--spp 64] [--reps 2]
"""
import json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
BOB = os.environ.get('BOB', os.path.join(HERE, '..', '..', 'bazel-bin', 'bob'))
BLENDER = os.environ.get('BLENDER', 'blender')
TIMEOUT = float(os.environ.get('COMPARE_TIMEOUT', '600'))


def arg(name, default):
    if name not in sys.argv:
        return default
    i = sys.argv.index(name)
    if i + 1 >= len(sys.argv):
        sys.exit('%s needs a value' % name)
    try:
        return int(sys.argv[i + 1])
    except ValueError:
        sys.exit('%s needs an integer, got %r' % (name, sys.argv[i + 1]))


def run(cmd):
    t = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        sys.exit('%s timed out after %g s (set COMPARE_TIMEOUT to change)' % (cmd[0], TIMEOUT))
    except OSError as e:
        sys.exit('cannot run %s: %s (build bob with: bazel build //:bob, or set BOB)' % (cmd[0], e))
    if p.returncode:
        sys.exit('%s exited %d:\n%s' % (cmd[0], p.returncode, (p.stdout + p.stderr)[-2000:]))
    return time.perf_counter() - t, p.stdout + p.stderr


def loadavg():
    return os.getloadavg()[0] if hasattr(os, 'getloadavg') else None


def main():
    spp, reps = arg('--spp', 64), arg('--reps', 2)
    with open(os.path.join(HERE, 'scene.pipe')) as f:
        src = f.read()
    res = {'spp': spp, 'reps': reps, 'size': '640x480', 'threads': 4, 'load_before': loadavg(), 'runs': {}}
    for dn in (0, 1):
        tag = 'denoised' if dn else 'raw'
        pipe = os.path.join(HERE, '_scene_%s.pipe' % tag)
        bob_png = os.path.join(HERE, 'bob_%s.png' % tag)
        cy_png = os.path.join(HERE, 'cycles_%s.png' % tag)
        r = {'bob_wall': [], 'bob_render': [], 'blender_wall': [], 'blender_render': []}
        wrote = False
        try:
            with open(pipe, 'w') as f:
                wrote = True
                f.write(src.replace('tonemap="none")', 'tonemap="none", threads=4, denoise=%s)' % ('true' if dn else 'false')))
            for _ in range(reps):
                w, out = run([BOB, 'eval', '--render', bob_png, '--spp', str(spp), pipe])
                m = re.search(r'trace=([\d.]+)ms denoise=([\d.]+)ms', out)
                if not m:
                    sys.exit('bob produced no trace= line; last output:\n' + out[-2000:])
                r['bob_wall'].append(round(w, 3))
                r['bob_render'].append(round((float(m.group(1)) + float(m.group(2))) / 1000, 3))
                w, out = run([BLENDER, '-b', '--factory-startup', '--python', os.path.join(HERE, 'blender_scene.py'),
                              '--', cy_png, str(spp), str(dn)])
                r['blender_wall'].append(round(w, 3))
                bm = re.search(r'RENDER_SECONDS=([\d.]+)', out)
                if not bm:
                    sys.exit('blender produced no RENDER_SECONDS line; last output:\n' + out[-2000:])
                r['blender_render'].append(float(bm.group(1)))
        finally:
            if wrote and os.path.exists(pipe):
                os.remove(pipe)
        res['runs'][tag] = r
        try:
            from PIL import Image
            import numpy as np
            a = Image.open(bob_png).convert('RGB')
            b = Image.open(cy_png).convert('RGB')
            sbs = Image.new('RGB', (1280, 480))
            sbs.paste(a, (0, 0))
            sbs.paste(b, (640, 0))
            sbs.save(os.path.join(HERE, 'side_by_side_%s.png' % tag))
            lin = lambda im: ((np.asarray(im).astype(float) / 255) ** 2.2).mean(axis=2)
            la, lb = lin(a), lin(b)
            r['mean_linear'] = {'bob': round(float(la.mean()), 4), 'cycles': round(float(lb.mean()), 4)}
            r['mean_abs_diff_linear'] = round(float(abs(la - lb).mean()), 4)
        except ImportError:
            pass
    res['load_after'] = loadavg()
    with open(os.path.join(HERE, 'results.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


main()
