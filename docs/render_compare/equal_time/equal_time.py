#!/usr/bin/env python3
"""Bob vs Blender Cycles: image noise at equal render time (see ../README.md).

Each scene is SCENE.pipe for Bob and SCENE.json for Cycles; Cycles imports SCENE.glb, written
by Bob (bob eval --scene --out), so geometry and shading normals are identical. For every time
budget each engine renders the scene twice with different seeds, no denoising, and the error
is estimated from the pair: for two independent unbiased renders a and b,
E[(a - truth)^2] = E[(a - b)^2] / 2, so RMSE = sqrt(mean((a - b)^2) / 2) over the 8-bit sRGB
pixels. This needs no reference render (a reference only a few times longer than the test
would add its own noise) and measures noise only, not bias.

Bob has no time limit: a short pilot picks the spp that fills the budget. Cycles uses its own
time limit with its default adaptive sampling. Render time is Bob's bvh+trace+denoise and the
time around Cycles' render() (sync, BVH, path tracing). On a busy machine the times miss the
budget, so each RMSE is also scaled to the exact budget with RMSE ~ 1/sqrt(time).

usage: equal_time.py [--scenes cup,interior,still] [--budgets 5,15,45]
                     [--bobs after=PATH,before=PATH] [--cycles adaptive|both] [--out DIR]
"""
import json, math, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BLENDER = os.environ.get('BLENDER', 'blender')


def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


SCENES = opt('--scenes', 'cup,interior,still').split(',')
BUDGETS = [float(x) for x in opt('--budgets', '5,15,45').split(',')]
if any(not math.isfinite(b) or b <= 0 for b in BUDGETS):
    sys.exit('--budgets needs positive, finite times')
BOBS = [kv.split('=', 1) for kv in opt('--bobs', 'bob=' + os.path.join(HERE, '..', '..', '..', 'bazel-bin', 'bob')).split(',')]
# Cycles with its default adaptive sampling, and optionally (both) without it.
CYCLES = {'adaptive': ['time'], 'both': ['time', 'timefixed']}[opt('--cycles', 'adaptive')]
OUT = opt('--out', os.path.join(HERE, 'out'))
os.makedirs(OUT, exist_ok=True)


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    if p.returncode:
        sys.exit('%s exited %d:\n%s' % (cmd[0], p.returncode, (p.stdout + p.stderr)[-2000:]))
    return p.stdout + p.stderr


def bob(binary, scene, png, spp, seed):
    with open(os.path.join(HERE, scene + '.pipe')) as f:
        src = f.read()
    pipe = os.path.join(HERE, '_scene_%s.pipe' % scene)
    wrote = False
    try:
        with open(pipe, 'w') as f:
            wrote = True
            f.write(src.replace('threads=4)', 'threads=4, denoise=false, seed=%d)' % seed))
        out = run([binary, 'eval', '--render', png, '--spp', str(spp), pipe])
    finally:
        if wrote and os.path.exists(pipe):
            os.remove(pipe)
    m = re.search(r'bvh=([\d.]+)ms trace=([\d.]+)ms denoise=([\d.]+)ms', out)
    if not m:
        sys.exit('bob failed:\n' + out[-2000:])
    return sum(float(x) for x in m.groups()) / 1000


def cycles(scene, png, mode, budget, seed):
    out = run([BLENDER, '-b', '--factory-startup', '--python', os.path.join(HERE, 'cycles_scene.py'), '--',
               os.path.join(HERE, scene + '.json'), png, mode, str(budget), '0', str(seed)])
    m = re.search(r'RENDER_SECONDS=([\d.]+)', out)
    if not m:
        sys.exit('blender failed:\n' + out[-2000:])
    return float(m.group(1))


def pair_rmse(a, b):
    from PIL import Image
    import numpy as np
    x = np.asarray(Image.open(a).convert('RGB')).astype(float) / 255
    y = np.asarray(Image.open(b).convert('RGB')).astype(float) / 255
    return float(np.sqrt(((x - y) ** 2).mean() / 2))


def side_by_side(paths, dst):
    from PIL import Image
    ims = [Image.open(p).convert('RGB') for p in paths]
    o = Image.new('RGB', (sum(i.width for i in ims), ims[0].height))
    x = 0
    for i in ims:
        o.paste(i, (x, 0))
        x += i.width
    o.save(dst)


def main():
    res_path = os.path.join(OUT, 'results.json')
    res = {}
    if os.path.exists(res_path):
        with open(res_path) as f:
            res = json.load(f)
    res.setdefault('config', {'budgets': BUDGETS, 'threads': 4, 'metric': 'noise RMSE of 8-bit sRGB from two seeds, no denoising'})
    for sc in SCENES:
        r = res.setdefault(sc, {})
        glb = os.path.join(HERE, sc + '.glb')
        if not os.path.exists(glb):
            run([BOBS[0][1], 'eval', '--scene', '--out', glb, os.path.join(HERE, sc + '.pipe')])
        engines = [(name, path) for name, path in BOBS] + [('cycles', None), ('cycles_fixed', None)][:len(CYCLES)]
        for B in BUDGETS:
            key = 'raw_%g' % B
            e = r.setdefault(key, {})
            for name, path in engines:
                if name in e:
                    continue
                png = [os.path.join(OUT, '%s_%s_%s_%d.png' % (sc, name, key, s)) for s in (1, 2)]
                if path:
                    pilot = bob(path, sc, png[0], 8, 1)
                    if pilot <= 0:
                        sys.exit('%s: zero pilot render time for %s' % (name, sc))
                    spp = max(1, int(8 * B / pilot))
                    t = [bob(path, sc, png[i], spp, i + 1) for i in (0, 1)]
                else:
                    spp = None
                    mode = 'time' if name == 'cycles' else 'timefixed'
                    t = [cycles(sc, png[i], mode, B, i + 1) for i in (0, 1)]
                tm = sum(t) / 2
                err = pair_rmse(png[0], png[1])
                e[name] = {'seconds': round(tm, 2), 'spp': spp, 'rmse': round(err, 5), 'rmse_at_budget': round(err * (tm / B) ** 0.5, 5)}
                print(sc, key, name, e[name], flush=True)
                with open(res_path, 'w') as f:
                    json.dump(res, f, indent=1)
            side_by_side([os.path.join(OUT, '%s_%s_%s_1.png' % (sc, n, key)) for n, _ in engines], os.path.join(OUT, '%s_sbs_%s.png' % (sc, key)))
            with open(res_path, 'w') as f:
                json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


main()
