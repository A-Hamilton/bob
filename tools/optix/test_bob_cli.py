"""Argument translation tests for the Windows command wrapper. Requires only Python."""

import os
import subprocess
import unittest
from unittest.mock import patch

import bob_cli


class WslArgTests(unittest.TestCase):
    def wslpath(self, arg, stdout="/mnt/d/Temp/out.stl\r\n", returncode=0):
        done = subprocess.CompletedProcess(["wslpath"], returncode, stdout=stdout, stderr="")
        with patch("subprocess.run", return_value=done) as run:
            return bob_cli._wsl_arg(arg), run

    def test_options_and_posix_paths_are_unchanged(self):
        for arg in ("--out", "-q", "/mnt/d/out.stl", "/dev/stdin"):
            self.assertEqual(bob_cli._wsl_arg(arg), arg, arg)

    def test_relative_path_uses_forward_slashes(self):
        self.assertEqual(bob_cli._wsl_arg(r"out\a.pipe"), "out/a.pipe")
        self.assertEqual(bob_cli._wsl_arg(r"dir\sub\a.pipe"), "dir/sub/a.pipe")

    @unittest.skipUnless(os.name == "nt", "Windows path rules")
    def test_root_relative_path_is_resolved_before_wslpath(self):
        expected = os.path.abspath(r"\Temp\out.stl").replace("\\", "/")
        got, run = self.wslpath(r"\Temp\out.stl")
        self.assertEqual(got, "/mnt/d/Temp/out.stl")
        run.assert_called_once()
        self.assertEqual(
            run.call_args.args[0],
            ["wsl.exe", "--exec", "wslpath", "-a", "-u", expected],
        )

    @unittest.skipUnless(os.name == "nt", "Windows path rules")
    def test_drive_relative_path_is_resolved_before_wslpath(self):
        expected = os.path.abspath(r"C:relative.pipe").replace("\\", "/")
        got, run = self.wslpath(r"C:relative.pipe", stdout="/mnt/c/tmp/relative.pipe\r\n")
        self.assertEqual(got, "/mnt/c/tmp/relative.pipe")
        run.assert_called_once()
        self.assertEqual(
            run.call_args.args[0],
            ["wsl.exe", "--exec", "wslpath", "-a", "-u", expected],
        )

    @unittest.skipUnless(os.name == "nt", "Windows path rules")
    def test_absolute_path_uses_wslpath(self):
        got, run = self.wslpath(r"C:\Temp\out.stl", stdout="/mnt/c/Temp/out.stl\r\n")
        self.assertEqual(got, "/mnt/c/Temp/out.stl")
        self.assertEqual(
            run.call_args.args[0],
            ["wsl.exe", "--exec", "wslpath", "-a", "-u", "C:/Temp/out.stl"],
        )

    @unittest.skipUnless(os.name == "nt", "Windows path rules")
    def test_wslpath_failure_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "WSL cannot access"):
            self.wslpath(r"C:\Temp\out.stl", stdout="", returncode=1)
        with self.assertRaisesRegex(ValueError, "WSL cannot access"):
            self.wslpath(r"C:\Temp\out.stl", stdout="wslpath: invalid\r\n")


if __name__ == "__main__":
    unittest.main()
