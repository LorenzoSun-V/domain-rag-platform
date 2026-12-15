import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from defectgen.__main__ import main


def run_args(job, *extra):
    return ["run", "--job", str(job), "--method", "B", "--category", "Line", "--backgrounds", str(job),
            "--plan-only", *extra]


class CliCheckTest(unittest.TestCase):
    """Bad settings stop the CLI before it copies a background or writes job.json."""

    def refused(self, argv, words):
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as caught:
            main(argv)
        self.assertIn(words, str(caught.exception.code))

    def test_run_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder) / "job"
            for extra, words in [
                (["--scale", "0.4", "1.0"], "缩放范围"), (["--scale", "1.5", "1.2"], "缩放范围"),
                (["--resolution", "2048"], "resolution"), (["--attempts", "11"], "max_attempts"),
                (["--steps", "0"], "步数"), (["--library", "a/b=x"], "底库名"),
                (["--range", "lenght=80,160"], "未知的范围"), (["--range", "length=80"], "两个数"),
                (["--range", "length=a,b"], "--range"), (["--scene", "脏污背景"], "英文"),
                (["--prompt", "a dark hair, 120 px long", "--range", "length=80,160"], "二选一"),
            ]:
                self.refused(run_args(job, *extra), words)
            self.assertFalse(job.exists())

    def test_import_needs_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            self.refused(["check-upload", "--upload", folder, "--format", "yolo", "--category", "Dirty",
                          "--import-to", str(Path(folder) / "lib")], "--cache")
            self.assertFalse((Path(folder) / "lib").exists())

    def test_scan_missing_subdir(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "images").mkdir()
            (Path(folder) / "classes.txt").write_text("Dirty\n")
            self.refused(["scan", "--root", folder, "--format", "yolo", "--subdir", "trian",
                          "--cache", str(Path(folder) / "cache")], "子目录不存在")


if __name__ == "__main__":
    unittest.main()
