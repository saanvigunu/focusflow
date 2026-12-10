import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from focusflow.cli import main


class CliTests(unittest.TestCase):
    def test_sample_then_summary_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.jsonl")
            self.assertEqual(main(["sample", p, "--seconds", "120"]), 0)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["summary", p])
            out = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("synthetic (fictional sample)", out)
            self.assertIn("focused:", out)
            self.assertIn("longest focused stretch:", out)

    def test_summary_of_missing_file_fails(self):
        with self.assertRaises(FileNotFoundError):
            main(["summary", "/no/such/file.jsonl"])


if __name__ == "__main__":
    unittest.main()
