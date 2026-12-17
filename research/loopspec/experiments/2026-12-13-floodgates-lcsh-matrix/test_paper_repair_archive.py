from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import paper_repair_archive as a


class Mirror(TestCase):
    def test_manifest_switch_and_damage(self):
        first, second = "1" * 40, "2" * 40
        data = {"a.csv": b"a,1\n", "record.md": b"ok"}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "current").symlink_to(first)
            a.install(root, first, second, data)
            self.assertEqual((root / "current").resolve(), (root / second).resolve())
            self.assertEqual(a.checked(root / second, list(data)), data)
            with self.assertRaisesRegex(ValueError, "concurrent"):
                a.install(root, first, second, data)
            (root / second / "record.md").write_text("broken")
            with self.assertRaisesRegex(ValueError, "digest"):
                a.checked(root / second, list(data))
            with self.assertRaisesRegex(ValueError, "invalid revision"):
                a.install(root, second, "../outside", data)

    def test_validate_committed_set(self):
        names = a.files((a.f.p.DIR / "RESULTS.md").read_text())
        with patch.object(a, "OPS", a.f.p.REPO):
            data = a.read_commit("HEAD", names)
        self.assertEqual(data["RESULTS.md"], (a.f.p.DIR / "RESULTS.md").read_bytes())
        p = a.parsed(data)
        live = {"status": p[a.f.STATUS], "summary": p[a.f.SUMMARY]}
        a.verify(data, data, live)
        with self.assertRaisesRegex(ValueError, "coverage differs"):
            a.verify(data, {**data, a.f.MATRIX: b""}, live)
        with self.assertRaisesRegex(ValueError, "measurement regression"):
            a.verify(data, data, dict(live, summary=""))

    def test_link_is_forbidden(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "SHA256SUMS").write_bytes(b"")
            (root / "a.csv").symlink_to("SHA256SUMS")
            with self.assertRaisesRegex(ValueError, "unsafe entry"):
                a.checked(root, ["a.csv"])
