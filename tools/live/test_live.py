#!/usr/bin/env python3
"""Checks of bob-live startup and --page: python3 tools/live/test_live.py

The first checks need no bob. The last one builds a scene with the bob on PATH or in $BOB and is
skipped without one."""

import base64
import gzip
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.path.join(HERE, "bob-live.py")
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("bob_live", LIVE)
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)

with open(os.path.join(HERE, "bob-live.html"), "rb") as f:
    PAGE = f.read()


def saved(page):
    m = re.search(rb'<script type="application/json" id="saved">(.*?)</script>', page, re.S)
    return json.loads(m.group(1).decode("utf-8"))


def glb(doc):
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    return b"glTF" + (2).to_bytes(4, "little") + (20 + len(text)).to_bytes(4, "little") + len(text).to_bytes(4, "little") + b"JSON" + text


class Hints(unittest.TestCase):
    def test_parentheses_in_strings(self):
        self.assertEqual(live.hints('ground("Oak (\nNatural", color=(1,0,0))'), {"ground": [1, 0, 0]})
        for path in ("'studio (.hdr'", '"studio ).hdr"'):
            with self.subTest(path=path):
                self.assertEqual(live.hints("world(hdri=%s, strength=2)" % path), {"world": {"strength": 2}})


class Run(unittest.TestCase):
    def test_failed_taskkill_preserves_communication_error(self):
        error = KeyboardInterrupt()
        with patch.object(live.mcp, "find_bob", return_value=(["bob"], "native")), \
                patch.object(live.mcp, "WINDOWS", True), patch.object(subprocess, "Popen") as popen, \
                patch.object(subprocess, "call", side_effect=OSError("taskkill failed")) as taskkill:
            proc = popen.return_value
            proc.poll.return_value = proc.returncode = None
            proc.communicate.side_effect = error
            proc.wait.side_effect = subprocess.TimeoutExpired("bob", 1)
            with self.assertRaises(KeyboardInterrupt) as caught:
                live.Run().bob([], None, b"")
            self.assertIs(caught.exception, error)
            taskkill.assert_called_once()
            proc.__exit__.assert_not_called()
            proc.wait.assert_called_once_with(timeout=1)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                pipe.close.assert_not_called()


class Startup(unittest.TestCase):
    def test_named_files_watches_all_loaded_asset_formats(self):
        src = """
a = load("mesh#1.glb")
b = load('alt.GLTF')
c = load("part.3mf")
d = load("scan.ply")
e = load("shape.off")
f = load("old.obj")
g = load("print.stl")
h = box(1) | mat(texture="albedo.png", bump_tex="bump.HDR")
i = "shared.pipe"
# don't watch commented assets like "ignored.glb" or 'ignored.png'
note = "readme.md"
"""
        self.assertEqual(
            live.named_files(src),
            ["albedo.png", "alt.GLTF", "bump.HDR", "mesh#1.glb", "old.obj", "part.3mf", "print.stl", "scan.ply", "shape.off", "shared.pipe"],
        )

    def test_a_script_run_from_another_folder_is_another_preview(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as e:
            script = os.path.join(d, "mug.pipe")
            made = [live.Preview(script, cwd) for cwd in (d, os.path.join(d, "."), e)]
            for p in made:
                self.addCleanup(p.close)
            a, b, c = (p.id for p in made)
            self.assertEqual(a, b)
            self.assertNotEqual(a, c)

    def test_reports_the_error_on_the_last_port(self):
        with tempfile.TemporaryDirectory() as d:
            script = os.path.join(d, "mug.pipe")
            with open(script, "w") as f:
                f.write("mug = box(1)\n")
            for args, ports, message in [
                ([], [live.PORT, 0], "cannot start live preview: bind denied"),
                (["--port", "7777"], [7777], "cannot use port 7777: busy"),
            ]:
                errors = [OSError("busy"), PermissionError("bind denied")]
                with self.subTest(args=args), patch.object(sys, "argv", [LIVE, script, "--no-open", *args]), \
                        patch.object(live.signal, "signal"), patch.object(live, "already_open", return_value=False), \
                        patch.object(live, "Server", side_effect=errors) as server:
                    with self.assertRaisesRegex(SystemExit, message):
                        live.main()
                    self.assertEqual([call.args[0][1] for call in server.call_args_list], ports)


class Page(unittest.TestCase):
    def test_model_and_picture_come_back_whole(self):
        model, picture = os.urandom(5000), b"\x89PNG picture"
        got = saved(live.standalone(PAGE, "chair", {"parts": {"seat": {"faces": 6}}, "src": "x"}, model, picture))
        self.assertEqual(gzip.decompress(base64.b64decode(got["model"])), model)
        self.assertEqual(base64.b64decode(got["picture"].split(",")[1]), picture)
        self.assertEqual(got["state"], {"parts": {"seat": {"faces": 6}}, "name": "chair", "status": "ok", "error": None})

    def test_a_name_cannot_end_the_data(self):
        name = "</script><script>alert(1)</script><!--"
        page = live.standalone(PAGE, name, {"parts": {name: {}}}, b"m", b"")
        self.assertEqual(saved(page)["state"]["name"], name)
        self.assertNotIn(b"alert(1)</script>", page)
        self.assertEqual(page.count(b"</script>"), PAGE.count(b"</script>") + 1)

    def test_policy_allows_only_the_pages_own_script(self):
        page = live.standalone(PAGE, "a", {}, b"m", b"")
        policy = re.search(rb'Content-Security-Policy" content="([^"]*)"', page).group(1).decode()
        self.assertIn("default-src 'none'", policy)
        self.assertNotIn("connect-src", policy)
        for tag in live.inline_hashes(page):  # still the hashes of what is in the file
            self.assertIn(tag, policy)

    def test_camera_aspect(self):
        self.assertEqual(live.camera_aspect(glb({"cameras": [{"perspective": {"aspectRatio": 1.25}}]})), 1.25)
        for broken in (b"", b"not a glb at all, but long enough", glb({}), glb({"cameras": []})):
            self.assertEqual(live.camera_aspect(broken), 1.5)

    @unittest.skipIf(live.mcp.WINDOWS, "Windows has no SIGTERM to catch")
    def test_a_signal_stops_the_export(self):
        """A stand-in for bob that builds at once and then traces for a minute: SIGTERM in either step
        ends bob too and leaves no page."""
        for slow in ("--out", "--render"):
            with self.subTest(slow=slow), tempfile.TemporaryDirectory() as d:
                script, out, bob, pid = (os.path.join(d, n) for n in ("mug.pipe", "mug.html", "bob", "pid"))
                with open(script, "w") as f:
                    f.write("mug = cyl(0.4, 1, z0=0)\n")
                with open(bob, "w") as f:
                    f.write(
                        "#!%s\nimport os, sys, time\na = sys.argv\nsys.stdin.read()\n"
                        "if %r in a:\n    open(%r, 'w').write(str(os.getpid()))\n    time.sleep(60)\n"
                        "open(a[a.index('--out') + 1], 'wb').write(b'glTF')\nprint('{\"ok\": true}')\n" % (sys.executable, slow, pid)
                    )
                os.chmod(bob, 0o755)
                run = subprocess.Popen(
                    [sys.executable, LIVE, script, "--page", out, "--cwd", d], env=dict(os.environ, BOB=bob),
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                )
                try:
                    until = time.monotonic() + 10
                    while not (os.path.exists(pid) and os.path.getsize(pid)) and time.monotonic() < until:
                        time.sleep(0.02)
                    with open(pid) as f:
                        child = int(f.read())
                    run.terminate()
                    err = run.communicate(timeout=10)[1]
                finally:
                    run.kill()
                self.assertEqual(run.returncode, 1, err)
                self.assertIn(b"no page was written", err)
                self.assertFalse(os.path.exists(out))
                with self.assertRaises(ProcessLookupError):
                    os.kill(child, 0)

    def test_command(self):
        if live.mcp.find_bob()[0] is None:
            self.skipTest("bob was not found")
        with tempfile.TemporaryDirectory() as d:
            script, out = os.path.join(d, "mug.pipe"), os.path.join(d, "mug.html")

            def run(text, *flags):
                with open(script, "w") as f:
                    f.write(text)
                return subprocess.run([sys.executable, LIVE, script, "--page", out, "--cwd", d, *flags], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            bad = run("mug = cyl(0.4, 1, z0=0) | nosuchop(1)\n")
            self.assertEqual(bad.returncode, 1)
            self.assertIn(b"line 1", bad.stderr)
            self.assertFalse(os.path.exists(out))
            text = "mug = cyl(0.4, 1, z0=0)  # secret note\n"
            good = run(text, "--json", "--no-picture")
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout.decode()), {"page": out, "bytes": os.path.getsize(out)})
            with open(out, "rb") as f:
                page = f.read()
            self.assertNotIn(b"secret note", page)
            self.assertIsNone(saved(page)["picture"])
            self.assertEqual(gzip.decompress(base64.b64decode(saved(page)["model"]))[:4], b"glTF")
            self.assertEqual(run(text).returncode, 0)
            with open(out, "rb") as f:
                self.assertTrue(saved(f.read())["picture"].startswith("data:image/png;base64,iVBOR"))


if __name__ == "__main__":
    unittest.main()
