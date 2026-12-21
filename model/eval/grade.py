"""Grade Bob scripts against the eval set by running the real Bob binary.

  python3 grade.py expected                 run every reference, write expected.json
  python3 grade.py grade ANSWERS.jsonl      grade {"id":..,"script":..} lines, print a table
  python3 grade.py grade ANSWERS.jsonl --json OUT.json

A task passes when every one of its checks passes. The table also gives the share of
checks passed, so a near miss still counts for something.
"""
import json, math, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tasks import TASKS  # noqa: E402

BOB = os.environ.get("BOB", os.path.join(HERE, "..", "..", "dist", "bob-linux-x86_64"))


def run_bob(script, timeout=60):
    with tempfile.NamedTemporaryFile("w", suffix=".pipe", delete=False) as f:
        f.write(script)
        path = f.name
    try:
        p = subprocess.run([BOB, "eval", "--json", path], capture_output=True, text=True, timeout=timeout)
        out = p.stdout.strip().splitlines()
        if not out:
            return {"ok": False, "error": (p.stderr or "no output").strip()[:500]}
        return json.loads(out[-1])
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timed out after {timeout}s"}
    except json.JSONDecodeError:
        return {"ok": False, "error": "unreadable output: " + p.stdout[:300]}
    finally:
        os.unlink(path)


def extract_script(text):
    """Take the last fenced code block if there is one, else the whole reply."""
    blocks = re.findall(r"```[a-zA-Z]*\n(.*?)```", text, re.S)
    return (blocks[-1] if blocks else text).strip() + "\n"


def summarize(res):
    parts = res.get("parts", {})
    if not parts:
        return None
    lo = [min(p["bbox_min"][i] for p in parts.values()) for i in range(3)]
    hi = [max(p["bbox_max"][i] for p in parts.values()) for i in range(3)]
    return dict(
        extent=sorted(h - l for l, h in zip(lo, hi)),
        volume=sum(p.get("volume", 0) for p in parts.values()),
        genus=sum(p.get("genus", 0) for p in parts.values()),
        components=sum(p.get("components", 1) for p in parts.values()),
        watertight=all(p.get("watertight") for p in parts.values()),
        materials=[p.get("material", "") for p in parts.values()],
        lights=res.get("lights", 0),
    )


def build_expected():
    exp, bad = {}, []
    for t in TASKS:
        res = run_bob(t["ref"])
        s = summarize(res) if res.get("ok") else None
        if not s or not s["watertight"] and "watertight" in t["checks"]:
            bad.append((t["id"], res))
        exp[t["id"]] = s
    json.dump(exp, open(os.path.join(HERE, "expected.json"), "w"), indent=1)
    return exp, bad


def close(a, b, tol, floor=0.0):
    return abs(a - b) <= max(tol * abs(b), floor)


def grade_one(task, script, exp):
    res = run_bob(script)
    out = {"id": task["id"], "ok": bool(res.get("ok")), "checks": {}, "error": res.get("error")}
    if not res.get("ok"):
        for c in task["checks"]:
            out["checks"][c] = False
        out["score"], out["pass"] = 0.0, False
        return out
    s = summarize(res)
    if s is None:
        for c in task["checks"]:
            out["checks"][c] = False
        out["error"] = "the script made no parts"
        out["score"], out["pass"] = 0.0, False
        return out
    # Accept millimetres where metres were expected, or the reverse.
    scale = 1.0
    if exp["extent"][-1] > 0 and s["extent"][-1] > 0:
        r = s["extent"][-1] / exp["extent"][-1]
        for k in (1000.0, 0.001, 100.0, 0.01):
            if abs(r / k - 1) < 0.15:
                scale = 1 / k
    ext = [e * scale for e in s["extent"]]
    vol = s["volume"] * scale ** 3
    btol, vtol = task.get("btol", 0.06), task.get("vtol", 0.10)
    floor = 0.01 * exp["extent"][-1]
    for c in task["checks"]:
        if c == "watertight":
            ok = s["watertight"]
        elif c == "bbox":
            ok = all(close(a, b, btol, floor) for a, b in zip(ext, exp["extent"]))
        elif c == "volume":
            ok = close(vol, exp["volume"], vtol)
        elif c == "genus":
            ok = s["genus"] == exp["genus"]
        elif c == "components":
            ok = s["components"] == exp["components"]
        elif c.startswith("mat:"):
            ok = any(c[4:] in (m or "") for m in s["materials"])
        elif c == "lights":
            ok = s["lights"] >= 1
        elif c.startswith("re:"):
            ok = re.search(c[3:], script) is not None
        else:
            raise ValueError(c)
        out["checks"][c] = bool(ok)
    out["got"] = dict(extent=[round(e, 5) for e in ext], volume=vol, genus=s["genus"], components=s["components"])
    out["warnings"] = res.get("warnings", [])
    out["score"] = sum(out["checks"].values()) / len(out["checks"])
    out["pass"] = all(out["checks"].values())
    return out


def feedback(task, graded, res_error=None):
    """What a model sees before its one repair: Bob's own report, nothing from the answer key."""
    if graded["error"]:
        return "Bob reported an error: " + graded["error"]
    g = graded["got"]
    lines = [f"Bob built it: extents {g['extent']}, volume {g['volume']:.6g}, holes (genus) {g['genus']}, pieces {g['components']}."]
    for w in graded.get("warnings", []):
        lines.append("warning: " + str(w))
    return "\n".join(lines)


def grade_file(path, exp):
    by_id = {t["id"]: t for t in TASKS}
    rows = [json.loads(l) for l in open(path) if l.strip()]
    results = []
    for r in rows:
        t = by_id[r["id"]]
        results.append(grade_one(t, extract_script(r["script"]), exp[t["id"]]))
    return results


if __name__ == "__main__":
    if sys.argv[1] == "expected":
        exp, bad = build_expected()
        print(f"{len(exp)} tasks, {len(bad)} references need fixing")
        for b in bad:
            print(" ", b[0], json.dumps(b[1])[:300])
    elif sys.argv[1] == "grade":
        exp = json.load(open(os.path.join(HERE, "expected.json")))
        res = grade_file(sys.argv[2], exp)
        if "--json" in sys.argv:
            json.dump(res, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
        n = len(res)
        print(f"pass {sum(r['pass'] for r in res)}/{n}  checks {100*sum(r['score'] for r in res)/n:.1f}%")
        for r in res:
            miss = [c for c, v in r["checks"].items() if not v]
            print(f"  {r['id']:18s} {'PASS' if r['pass'] else 'fail'}  {', '.join(miss)} {('| ' + r['error'][:80]) if r['error'] else ''}")
