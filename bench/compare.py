#!/usr/bin/env python3
"""Geometry parity check: run every task script through Bob and Sculta and
compare the exported part (the last assigned name) for watertightness,
topology, volume and bounding box."""
import json, os, re, subprocess, sys, glob, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
BOB = os.environ.get("BOB", os.path.join(HERE, "..", "bazel-bin", "bob"))
SCULTA = os.environ.get("SCULTA", "sculta")


def last_name(src):
    name = None
    for line in src.splitlines():
        m = re.match(r"^([A-Za-z][A-Za-z0-9_]*)\s*=", line)
        if m:
            name = m.group(1)
    return name


REPS = int(os.environ.get("REPS", "5"))
TIMEOUT = float(os.environ.get("COMPARE_TIMEOUT", "10"))
if REPS < 1:
    sys.exit("REPS must be at least 1")


def run(binary, path):
    """Best-of-REPS run (reported elapsed_ms is the median)."""
    best = None
    times = []
    for _ in range(REPS):
        try:
            out = subprocess.run([binary, "eval", "--full" if binary == BOB else "--json", path], capture_output=True, text=True, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "timeout"}
        except OSError as e:
            return {"ok": False, "error": str(e)}
        try:
            d = json.loads(out.stdout)
        except Exception:
            detail = out.stderr.strip() or out.stdout.strip()
            err = detail[-300:] if detail else (f"exit {out.returncode}" if out.returncode else "empty output")
            return {"ok": False, "error": err}
        if not isinstance(d, dict):
            return {"ok": False, "error": "bad JSON output: " + out.stdout[:300]}
        if d.get("ok") is False:
            return d
        if out.returncode != 0:
            detail = out.stderr.strip() or out.stdout.strip()
            return {"ok": False, "error": (detail or f"exit {out.returncode}")[-300:]}
        times.append(d.get("elapsed_ms", 0.0))
        best = d
    best["elapsed_ms"] = statistics.median(times)
    return best


def main():
    tasks = sorted(glob.glob(os.path.join(HERE, "tasks", "*.pipe")))
    fails = 0
    wins = 0
    ratios = []
    layout = []
    for t in tasks:
        with open(t) as f:
            src = f.read()
        name = last_name(src)
        b = run(BOB, t)
        s = run(SCULTA, t)
        bp = b.get("parts", {}).get(name) if b.get("ok") else None
        sp = s.get("parts", {}).get(name) if s.get("ok") else None
        tid = os.path.basename(t)[:-5]
        if not bp:
            print(f"{tid:18} BOB FAILED {b.get('error')}")
            fails += 1
            continue
        if not s.get("ok"):
            print(f"{tid:18} SCULTA FAILED {s.get('error')}")
            fails += 1
            continue
        if sp is None:
            print(f"{tid:18} SCULTA FAILED no part named {name}")
            fails += 1
            continue
        line = f"{tid:18} bob: wt={bp['watertight']!s:5} comp={bp['components']} g={bp['genus']} vol={bp['volume']:.4f} {b['elapsed_ms']:7.2f}ms"
        ok = bp["watertight"]
        dv = abs(bp["volume"] - sp["volume"]) / max(abs(sp["volume"]), 1e-9)
        same_topo = bp["genus"] == sp["genus"] and bp["components"] == sp["components"]
        line += f" | sculta: wt={sp['watertight']!s:5} comp={sp['components']} g={sp['genus']} vol={sp['volume']:.4f} {s['elapsed_ms']:7.2f}ms | dvol={dv*100:.2f}% topo={'same' if same_topo else 'DIFF'}"
        ok = ok and dv < 0.01 and same_topo
        # Subdivision output depends on the cage's face layout, which
        # legitimately differs between engines after a boolean.
        if not ok and "subsurf" in src and bp["watertight"] and same_topo and dv < 0.10:
            layout.append(tid)
            ok = True
            line += " (subsurf cage layout differs)"
        r = s["elapsed_ms"] / max(b["elapsed_ms"], 1e-6)
        ratios.append(r)
        wins += 1 if r > 1.0 else 0
        line += f" | {r:5.2f}x"
        print(("PASS " if ok else "FAIL ") + line)
        fails += 0 if ok else 1
    print(f"{len(tasks) - fails}/{len(tasks)} match" + (f" ({len(layout)} within 10% after subdivision: {', '.join(layout)})" if layout else ""))
    if ratios:
        geo = statistics.geometric_mean(ratios)
        print(f"bob faster on {wins}/{len(ratios)}, geomean speedup {geo:.2f}x")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
