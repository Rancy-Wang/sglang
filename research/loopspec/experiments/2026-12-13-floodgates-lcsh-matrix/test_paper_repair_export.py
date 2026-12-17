from unittest import TestCase

import paper_repair_archive as archive
import paper_repair_export as export


class ExportTest(TestCase):
    def test_complete_or_reject(self):
        out, states = export.assemble()
        self.assertEqual(len(states), 48)
        self.assertEqual(set(out), set(export.EXPECTED))
        for rows in out.values():
            self.assertTrue(rows)
            self.assertTrue(all(r["ar_source_csv"] and r["source_csv"] for r in rows))
        if all(r["status"] == "complete" for r in states):
            files = export.final_files(out, states)
            for name, content in files.items():
                path = export.p.DIR / name
                if path.exists():
                    self.assertEqual(path.read_text(), content)
            with self.assertRaises(ValueError):
                export.final_files(
                    {**out, export.DRAFTS: out[export.DRAFTS][:-1]}, states
                )
        else:
            with self.assertRaisesRegex(ValueError, "incomplete"):
                export.final_files(out, states)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            export.final_files(out, states[1:])

    def test_no_unaudited_fields(self):
        r = next(r for r in export.read(export.BASELINE) if r["method"] == "ar")
        for key in (
            "input_hash",
            "uuid",
            "host",
            "accept_length",
            "speedup_over_ar",
            "samples",
            "decode_s",
        ):
            with self.assertRaises(ValueError):
                export.checked(
                    {**r, key: "99999999999"}, r, int(r["batch"]), int(r["samples"])
                )

    def test_closed_manifest(self):
        md = (export.p.DIR / "RESULTS.md").read_text()
        names = archive.files(md)
        with self.assertRaises(ValueError):
            archive.files(md + "[extra](unexpected.csv)")
        complete = md + "".join(f"[view]({name})" for name in export.EXPECTED)
        self.assertEqual(len(archive.files(complete)), 28)
        if len(names) == 25:
            with self.assertRaises(ValueError):
                archive.files(md + f"[one]({export.PRIMARY})")
