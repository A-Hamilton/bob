import subprocess, time, json, statistics
out = {}
for p in ["gear_blank", "pipe_tee", "pegboard"]:
    runs = []
    for k in range(10):
        t0 = time.time()
        r = subprocess.run(["blender", "-b", "--factory-startup", "--python", f"time_{p}.py"], capture_output=True, text=True)
        t1 = time.time()
        if r.returncode != 0:
            raise RuntimeError(f"blender exited {r.returncode} for {p}: {(r.stderr.strip() or r.stdout.strip())[-300:]}")
        m = {l.split()[1]: (float(l.split()[2]) - t0) * 1000 for l in r.stdout.splitlines() if l.startswith("MARK ")}
        if "export" not in m:
            raise RuntimeError(f"blender produced no MARK export for {p}: {(r.stderr.strip() or r.stdout.strip())[-300:]}")
        m["exit"] = (t1 - t0) * 1000
        if k: runs.append(m)   # first run warms the disk cache
    out[p] = {key: statistics.median(r[key] for r in runs) for key in runs[0]}
    print(p, {k: round(v, 1) for k, v in out[p].items()}, flush=True)
with open("btimes.json", "w") as f:
    json.dump(out, f, indent=1)
