"""Run with python tools/test_srgb_convert.py. Only the stdlib is needed."""
import os
import tempfile
import unittest

from srgb_convert import MARK, convert, main


class SrgbConvertTests(unittest.TestCase):
    def convert(self, text):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.pipe")
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(text)
            self.assertEqual(main([path]), 0)
            with open(path, encoding="utf-8", newline="") as f:
                return f.read()

    def test_crlf_line_endings_are_kept(self):
        src = "# a comment\na = box(1, 1, 1)\nmat(a, color=(0.5, 0.5, 0.5))\n"
        lf = self.convert(src)
        crlf = self.convert(src.replace("\n", "\r\n"))
        # Same conversion either way; only the line endings may differ.
        self.assertEqual(crlf.replace("\r\n", "\n"), lf.replace("\r\n", "\n"))
        self.assertNotIn("\n", crlf.replace("\r\n", ""))
        self.assertTrue(crlf.endswith(MARK + " (tools/srgb_convert.py)\r\n"))

    def test_lf_line_endings_are_kept(self):
        out = self.convert("mat(1, color=(0.5, 0.5, 0.5))\n")
        self.assertNotIn("\r", out)
        self.assertTrue(out.endswith(MARK + " (tools/srgb_convert.py)\n"))

    def test_marker_skips_an_already_converted_file(self):
        text = "mat(1, color=(0.5, 0.5, 0.5))\n" + MARK + " (tools/srgb_convert.py)\n"
        self.assertEqual(self.convert(text), text)

    def test_a_colour_from_an_expression_is_left_with_a_warning(self):
        kw, op = "is not plain numbers", "is not called with three plain numbers"
        for call, what in (
            ("mat(a, color=c)", "color="),
            ("mat(a, emissive = pick(1))", "emissive="),
            ("mat(a, color=-k)", "color="),
            ("mat(a, color=[0.5, 0.2, 0.1])", "color="),
            ("mat(a, color=(0.5, 0.2, 0.1) * k)", "color="),
            ("mat(a, color=(0.5, 0.2, 0.1) if k else (0.1, 0.2, 0.3))", "color="),
            ("mat(a, color=0.5 * k)", "color="),
            ('mat(a, color="#cc2222" if k else (0.5, 0.2, 0.1))', "color="),
            ("world(top=c)", "top="),
            ("a | color(c)", "color()"),
            ("color(a, c)", "color()"),
            ('a | color("#cc2222" if k else c)', "color()"),
            ("a | color((0.5, 0.2, 0.1))", "color()"),
        ):
            with self.subTest(call):
                why = op if what == "color()" else kw
                self.assertEqual(convert(call, "a.pipe"),
                                 (call, [f"a.pipe: line 1: {what} {why}, left linear"]))

    def test_no_warning_without_an_expression(self):
        for call, want in (
            ("mat(a, color=(1, 0.5, 0), metallic=1)", "mat(a, color=(1, 0.735, 0), metallic=1)"),
            ("mat(a, color=(1, 0.5, 0) metallic=1)", "mat(a, color=(1, 0.735, 0) metallic=1)"),
            ("mat(a, color=(1, 0.5, 0) # * k\n)", "mat(a, color=(1, 0.735, 0) # * k\n)"),
            ("mat(a, color=0.5)", "mat(a, color=0.735)"),
            ("a | color(1, 0.5, 0)", "a | color(1, 0.735, 0)"),
            ('mat(a, color="#cc2222")', 'mat(a, color="#cc2222")'),
            ('a | color("#cc2222")', 'a | color("#cc2222")'),
            ("a | color()", "a | color()"),
            ("box(1, top=c)", "box(1, top=c)"),
            ("color = c", "color = c"),
        ):
            with self.subTest(call):
                self.assertEqual(convert(call, "a.pipe"), (want, []))

    def test_the_warning_names_the_right_line(self):
        # A line that ends with a name or with the = of a colour counts too.
        for before in ("b = a\nc = b\n", "mat(a, color=\n0.5)\n"):
            with self.subTest(before):
                _, warns = convert(before + "mat(a, color=c)\n", "a.pipe")
                self.assertEqual(len(warns), 1)
                self.assertIn("line 3:", warns[0])


if __name__ == "__main__":
    unittest.main()
