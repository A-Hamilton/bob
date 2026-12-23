#!/usr/bin/env python3
"""Checks of bob-live --page: python3 tools/live/test_live.py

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
import unittest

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
