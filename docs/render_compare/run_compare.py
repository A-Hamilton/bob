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
BOB = os.environ.get('BOB', os.path.join(HERE, '..', '..', 'target', 'release', 'bob'))
BLENDER = os.environ.get('BLENDER', 'blender')


def arg(name, default):
    return int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def run(cmd):
    t = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True)
    return time.perf_counter() - t, p.stdout + p.stderr


def main():
    spp, reps = arg('--spp', 64), arg('--reps', 2)
    src = open(os.path.join(HERE, 'scene.pipe')).read()
    res = {'spp': spp, 'reps': reps, 'size': '640x480', 'threads': 4, 'load_before': os.getloadavg()[0], 'runs': {}}
    for dn in (0, 1):
        tag = 'denoised' if dn else 'raw'
        pipe = os.path.join(HERE, '_scene_%s.pipe' % tag)
        open(pipe, 'w').write(src.replace('tonemap="none")', 'tonemap="none", threads=4, denoise=%s)' % ('true' if dn else 'false')))
        bob_png = os.path.join(HERE, 'bob_%s.png' % tag)
        cy_png = os.path.join(HERE, 'cycles_%s.png' % tag)
        r = {'bob_wall': [], 'bob_render': [], 'blender_wall': [], 'blender_render': []}
        for _ in range(reps):
            w, out = run([BOB, 'eval', '--render', bob_png, '--spp', str(spp), pipe])
            m = re.search(r'trace=([\d.]+)ms denoise=([\d.]+)ms', out)
            r['bob_wall'].append(round(w, 3))
            r['bob_render'].append(round((float(m.group(1)) + float(m.group(2))) / 1000, 3))
            w, out = run([BLENDER, '-b', '--factory-startup', '--python', os.path.join(HERE, 'blender_scene.py'),
                          '--', cy_png, str(spp), str(dn)])
            r['blender_wall'].append(round(w, 3))
            r['blender_render'].append(float(re.search(r'RENDER_SECONDS=([\d.]+)', out).group(1)))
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
    res['load_after'] = os.getloadavg()[0]
    json.dump(res, open(os.path.join(HERE, 'results.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))


main()
