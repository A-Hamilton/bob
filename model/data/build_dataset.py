"""Turn data/pairs.jsonl (request + Bob-checked script) into chat training data.

Three kinds of example, all checked with the real Bob binary:
  write   request -> script
  repair  request -> broken script -> Bob's error or warning -> fixed script
  keep    request -> good script -> Bob's report -> the same script
The last 20 pairs are held out as a dev set (used to pick the weight-write layer).
  python3 build_dataset.py        writes train.jsonl and dev.jsonl next to this file
"""
import json, os, random, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "eval"))
from grade import run_bob, summarize  # noqa: E402
from protocol import first_turn, repair_turn  # noqa: E402

SHORT_SYSTEM = ("You write scripts for Bob, a 3D modeling language (files end in .pipe). Given a request, "
                "reply with one complete Bob script in a single ```pipe code block and nothing else.")


def fence(s):
    return "```pipe\n" + s.strip() + "\n```"


def report(res):
    if not res.get("ok"):
        return "Bob reported an error: " + res.get("error", "")
    s = summarize(res)
    lines = [f"Bob built it: extents {[round(e, 5) for e in s['extent']]}, volume {s['volume']:.6g}, "
             f"holes (genus) {s['genus']}, pieces {s['components']}."]
    for name, p in res.get("parts", {}).items():
        if not p.get("watertight"):
            lines.append(f"part {name} is not watertight")
    lines += ["warning: " + str(w) for w in res.get("warnings", [])]
    return "\n".join(lines)


FUNCS = ["box", "cyl", "sphere", "cone", "torus", "revolve", "extrude2d", "tube", "loft", "sweep"]
MATS = ["steel", "walnut", "glass", "brass", "ceramic", "rubber", "plastic", "marble", "wood"]


def mutate(script, rng):
    """One plausible mistake. Returns None when this script offers no place for it."""
    kinds = ["drop_paren", "typo_func", "bad_kwarg", "bad_mat", "drop_pipe", "comma", "quote"]
    rng.shuffle(kinds)
    for k in kinds:
        if k == "drop_paren" and ")" in script:
            idx = [m.start() for m in re.finditer(r"\)", script)]
            i = rng.choice(idx)
            return script[:i] + script[i + 1:]
        if k == "typo_func":
            fs = [f for f in FUNCS if re.search(r"\b" + f + r"\(", script)]
            if fs:
                f = rng.choice(fs)
                bad = {"box": "cube_box", "cyl": "cylinder3", "sphere": "spere", "cone": "cone3",
                       "torus": "donut", "revolve": "lathe2", "extrude2d": "extrude", "tube": "tubes",
                       "loft": "lofts", "sweep": "sweeps"}[f]
                return re.sub(r"\b" + f + r"\(", bad + "(", script, count=1)
        if k == "bad_kwarg" and "segs=" in script:
            return script.replace("segs=", "segmnts=", 1)
        if k == "bad_mat":
            ms = [m for m in MATS if f'mat("{m}"' in script]
            if ms:
                m = rng.choice(ms)
                return script.replace(f'mat("{m}"', f'mat("{m}_shiny_xx"', 1).replace("_shiny_xx", "y_finish", 1)
        if k == "drop_pipe" and "\n  |" in script:
            return script.replace("\n  |", "\n  ", 1)
        if k == "comma" and re.search(r"\d, \d", script):
            m = list(re.finditer(r"(\d), (\d)", script))
            m = rng.choice(m)
            return script[:m.start()] + m.group(1) + " " + m.group(2) + script[m.end():]
        if k == "quote" and '"' in script:
            i = rng.choice([m.start() for m in re.finditer('"', script)])
            return script[:i] + script[i + 1:]
    return None


def main():
    rng = random.Random(7)
    pairs = [json.loads(l) for l in open(os.path.join(HERE, "pairs.jsonl"))]
    rng.shuffle(pairs)
    dev, train_pairs = pairs[:20], pairs[20:]
    out = []
    for p in train_pairs:
        u1 = first_turn(p["prompt"])
        out.append({"kind": "write", "messages": [{"role": "user", "content": u1},
                                                   {"role": "assistant", "content": fence(p["script"])}]})
    # repair examples: one broken variant per pair where Bob actually complains
    n_rep = 0
    for p in train_pairs:
        for _ in range(3):
            bad = mutate(p["script"], rng)
            if bad is None:
                break
            res = run_bob(bad)
            complains = (not res.get("ok")) or res.get("warnings") or not all(
                v.get("watertight") for v in res.get("parts", {}).values())
            if complains:
                out.append({"kind": "repair", "messages": [
                    {"role": "user", "content": first_turn(p["prompt"])},
                    {"role": "assistant", "content": fence(bad)},
                    {"role": "user", "content": repair_turn(report(res))},
                    {"role": "assistant", "content": fence(p["script"])}]})
                n_rep += 1
                break
    # keep examples: a good script stays as it is after a clean report
    for p in rng.sample(train_pairs, 120):
        res = run_bob(p["script"])
        out.append({"kind": "keep", "messages": [
            {"role": "user", "content": first_turn(p["prompt"])},
            {"role": "assistant", "content": fence(p["script"])},
            {"role": "user", "content": repair_turn(report(res))},
            {"role": "assistant", "content": fence(p["script"])}]})
    rng.shuffle(out)
    with open(os.path.join(HERE, "train.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(HERE, "dev.jsonl"), "w") as f:
        for p in dev:
            f.write(json.dumps({"prompt": p["prompt"], "script": p["script"]}) + "\n")
    kinds = {}
    for r in out:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print("train", len(out), kinds, "dev", len(dev))


if __name__ == "__main__":
    main()
