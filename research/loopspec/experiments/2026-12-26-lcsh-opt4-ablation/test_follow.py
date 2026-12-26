"""Exercise report-only fast-forwards against a private filesystem remote."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from follow import BRANCH, advance


def git(cwd, *args):
    return subprocess.check_output(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
        cwd=cwd,
        text=True,
        stderr=subprocess.PIPE,
    ).strip()


class AdvanceTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.remote = Path(tmp.name) / "upstream"
        self.remote.mkdir()
        git(self.remote, "init", "-q", "-b", BRANCH)
        (self.remote / "task").mkdir()
        self.publish("task/file", "base")
        clone = Path(tmp.name) / "local"
        git(
            self.remote,
            "clone",
            "-q",
            "--depth=1",
            "--no-checkout",
            self.remote.as_uri(),
            str(clone),
        )
        git(clone, "sparse-checkout", "set", "--no-cone", "/task/")
        git(clone, "checkout", "-q", BRANCH)
        self.task = clone / "task"
        self.old = self.local("rev-parse", "HEAD")
        self.ref = "refs/heads/" + BRANCH

    def local(self, *args):
        return git(self.task, *args)

    def publish(self, name, content):
        (self.remote / name).write_text(content)
        git(self.remote, "add", "--", name)
        git(self.remote, "commit", "-qm", "change")
        return git(self.remote, "rev-parse", "HEAD")

    def blocked(self):
        before = self.local("rev-parse", "HEAD")
        with self.assertRaises((AssertionError, subprocess.CalledProcessError)):
            advance(self.local, before, self.ref)
        self.assertEqual(self.local("rev-parse", "HEAD"), before)

    def test_advance_unrelated_only(self):
        self.publish("neighbor", "1")
        new = self.publish("neighbor", "2")
        self.assertEqual(advance(self.local, self.old, self.ref), new)
        self.assertEqual(advance(self.local, new, self.ref), new)
        self.assertEqual((self.task / "file").read_text(), "base")
        self.assertFalse((self.task.parent / "neighbor").exists())

    def test_overlap_in_history(self):
        self.publish("task/file", "edited")
        self.publish("task/file", "base")
        self.blocked()

    def test_dirty(self):
        self.publish("neighbor", "upstream")
        (self.task / "file").write_text("unsaved")
        self.blocked()
        self.assertEqual((self.task / "file").read_text(), "unsaved")

    def test_diverged(self):
        self.publish("neighbor", "upstream")
        self.local("commit", "--allow-empty", "-qm", "local")
        self.blocked()

    def test_not_sparse(self):
        self.publish("neighbor", "upstream")
        self.local("sparse-checkout", "disable")
        self.blocked()

    def test_wrong_branch(self):
        self.publish("neighbor", "upstream")
        self.local("switch", "-q", "-c", "local-test")
        self.blocked()


if __name__ == "__main__":
    unittest.main()
