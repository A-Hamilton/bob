#!/usr/bin/env python3
"""Sculta compatibility harness: runs a corpus of Sculta-Pipe scripts through Bob and
Sculta and compares what each builds.

The corpus comes from a Sculta source checkout (SCULTA_SRC): its .sculta files, the
Pipe snippets in its docs, and the scripts in the string literals of its Rust tests
and Python benches, plus random single parts from bench/fuzz.py's generator.

A script passes when both engines accept it and every part matches (same watertight
flag, genus and components, volume within 1%), or when both reject it. Per-class
counts and the first few mismatches of each class are printed.

  python3 bench/compat.py                 # whole corpus
  python3 bench/compat.py --fuzz 300      # with 300 fuzz parts (default 200)
  python3 bench/compat.py --list fail     # print every failing script's source
"""
import argparse, collections, glob, json, os, re, subprocess, sys, tempfile, time, warnings
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
BOB = os.environ.get("BOB", os.path.join(HERE, "..", "bazel-bin", "bob"))
SCULTA = os.environ.get("SCULTA", "/home/user/ext/sculta/target/release/sculta")
SRC = os.environ.get("SCULTA_SRC", "/home/user/ext/sculta")
TIMEOUT = float(os.environ.get("COMPAT_TIMEOUT", "20"))
warnings.filterwarnings("ignore", category=DeprecationWarning)

ASSIGN = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*[A-Za-z_][A-Za-z0-9_]*\s*\(", re.M)
# Lines that are not Sculta-Pipe: Compact dialect statements, shell and code.
NOT_PIPE = re.compile(r"^\s*(new|add|sub|int|bev|shl|mov|rot|scl|ckpt|rb|let|fn|const|import|from|sculta|npx|\$|>>>)\b", re.M)


def looks_like_pipe(s):
    return len(s) < 20000 and ASSIGN.search(s) and not NOT_PIPE.search(s)


def rust_strings(text):
    for m in re.finditer(r'r(#*)"(.*?)"\1', text, re.S):
        yield m.group(2)
    for m in re.finditer(r'(?<![r#\w])"((?:[^"\\\n]|\\.)*)"', text):
        s = m.group(1)
        if "\\n" in s:
            try:
                yield bytes(s, "utf-8").decode("unicode_escape")
            except Exception:
                pass


def py_strings(text):
    for m in re.finditer(r'("""|\'\'\')(.*?)\1', text, re.S):
        yield m.group(2)
    # Split at the first \n escape so an unfinished string scans its suffix only once.
    for m in re.finditer(r'"((?:[^"\\\n]|\\[^n\n])*\\n(?:[^"\\\n]|\\.)*)"', text):
        try:
            yield bytes(m.group(1), "utf-8").decode("unicode_escape")
        except Exception:
            pass


def corpus(nfuzz):
    seen = set()
    out = []

    def put(kind, where, s):
        s = s.strip("\n") + "\n"
        if s in seen or not looks_like_pipe(s):
            return
        seen.add(s)
        out.append((kind, where, s))

    skip = ("/target/", "/node_modules/", "/.git/")
    files = [f for f in glob.glob(os.path.join(SRC, "**", "*"), recursive=True) if not any(k in f for k in skip)]
    for f in sorted(files):
        rel = os.path.relpath(f, SRC)
        try:
            if f.endswith(".sculta"):
                put("file", rel, open(f).read())
            elif f.endswith(".md") or f.endswith("llms.txt"):
                for m in re.finditer(r"```[a-z]*\n(.*?)```", open(f).read(), re.S):
                    put("docs", rel, m.group(1))
            elif f.endswith(".rs") and "/tests/" in f:
                for s in rust_strings(open(f).read()):
                    put("rust-test", rel, s)
            elif f.endswith(".py"):
                for s in py_strings(open(f).read()):
                    put("py-bench", rel, s)
        except (UnicodeDecodeError, IsADirectoryError):
            pass
    if nfuzz:
        sys.path.insert(0, HERE)
        import fuzz
        for seed in range(nfuzz):
            case = fuzz.Gen(seed).case()
            put("fuzz", f"seed {seed}", fuzz.render(case, xfs=("",)))
    return out


def run(binary, src):
    with tempfile.NamedTemporaryFile("w", suffix=".pipe", delete=False) as f:
        f.write(src)
        path = f.name
    t = time.time()
    try:
        p = subprocess.run([binary, "eval", "--full" if binary == BOB else "--json", path], capture_output=True, text=True, timeout=TIMEOUT,
                           cwd=tempfile.gettempdir())
        d = json.loads(p.stdout)
        if not isinstance(d, dict):
            raise ValueError
    except subprocess.TimeoutExpired:
        d = {"ok": False, "error": "timeout"}
    except OSError as e:
        os.unlink(path)
        path = None
        sys.exit("%s: %s" % (os.path.basename(binary), e))
    except Exception:
        d = {"ok": False, "error": "crash: " + (p.stderr or p.stdout)[-200:]}
    finally:
        if path:
            os.unlink(path)
    d["secs"] = time.time() - t
    return d


def same(p, q):
    if bool(p.get("watertight")) != bool(q.get("watertight")):
        return "watertight"
    if p.get("watertight"):
        if p.get("genus") != q.get("genus"):
            return "genus"
        if p.get("components") != q.get("components"):
            return "components"
    vb, vs = abs(p.get("volume") or 0.0), abs(q.get("volume") or 0.0)
    if abs(vb - vs) > 0.01 * max(vb, vs) + 1e-12:
        return "volume"
    return None


POLICY = ("empty result", "matched 0 edges", "found no flat top")


def classify(b, s):
    if not s.get("ok"):
        if not b.get("ok"):
            return "pass", "both reject"
        if any(k in s.get("error", "") for k in POLICY):
            return "fail", "bob keeps an empty or no-op result that sculta rejects"
        return "fail", "bob accepts what sculta rejects"
    if not b.get("ok"):
        err = b.get("error", "")
        if "unknown function" in err or "unknown op" in err:
            return "fail", "bob: unsupported function"
        return "fail", "bob rejects"
    bp, sp = b.get("parts", {}), s.get("parts", {})
    for name, q in sp.items():
        if name not in bp:
            return "fail", "part missing in bob"
        why = same(bp[name], q)
        if why:
            return "fail", "differs: " + why
    return "pass", "same parts"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuzz", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--list", choices=["fail", "all"], default=None)
    ap.add_argument("--show", type=int, default=3, help="examples printed per failure class")
    a = ap.parse_args()
    cases = corpus(a.fuzz)

    sys.path.insert(0, HERE)
    import fuzz
    fuzz.BOB, fuzz.SCULTA = BOB, SCULTA

    def one(c):
        if c[0] == "fuzz":
            # As bench/fuzz.py does it: lines Sculta rejects are dropped and the rest compared.
            t = time.time()
            b, s = fuzz.run_script(c[2])
            fails = [f for f in fuzz.check(b, s) if f[0] in ("sculta", "crash")]
            secs = (time.time() - t) / 2
            v = {"ok": True, "secs": secs, "verdict": ("fail", "differs: " + fails[0][2][:60]) if fails else ("pass", "same parts")}
            return c, v, {"ok": True, "secs": secs}
        return c, run(BOB, c[2]), run(SCULTA, c[2])

    with ThreadPoolExecutor(a.jobs) as ex:
        results = list(ex.map(one, cases))
    by_kind = collections.defaultdict(lambda: [0, 0])
    classes = collections.Counter()
    examples = collections.defaultdict(list)
    tb = ts = 0.0
    for (kind, where, src), b, s in results:
        verdict, why = b["verdict"] if "verdict" in b else classify(b, s)
        if kind == "fuzz" and verdict == "fail":
            why = "fuzz: " + why.split(" bob ")[0]
        by_kind[kind][0] += verdict == "pass"
        by_kind[kind][1] += 1
        classes[(verdict, why)] += 1
        tb += b["secs"]
        ts += s["secs"]
        if verdict == "fail":
            detail = b.get("error") if not b.get("ok") else s.get("error", "")
            examples[why].append((where, (detail or "")[:160], src))
    total = sum(n for _, n in by_kind.values())
    passed = sum(p for p, _ in by_kind.values())
    for kind, (p, n) in sorted(by_kind.items()):
        print(f"{kind:10s} {p}/{n} pass")
    for (verdict, why), n in classes.most_common():
        print(f"  {verdict:4s} {n:4d}  {why}")
        if verdict == "fail":
            for where, detail, src in examples[why][:a.show]:
                print(f"         {where}: {detail}")
    if a.list:
        for why, ex in examples.items():
            for where, detail, src in ex:
                print(f"\n#### {why} | {where} | {detail}\n{src}")
    print(f"time: bob {tb:.1f}s, sculta {ts:.1f}s")
    print(f"{passed}/{total} scripts match ({100.0 * passed / max(total, 1):.1f}%)")


if __name__ == "__main__":
    main()
