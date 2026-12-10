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


class HistoryTests(unittest.TestCase):
    def test_history_across_two_samples(self):
        with tempfile.TemporaryDirectory() as d:
            p1 = os.path.join(d, "a.jsonl")
            p2 = os.path.join(d, "b.jsonl")
            main(["sample", p1, "--seconds", "60"])
            main(["sample", p2, "--seconds", "90"])
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["history", p1, p2])
            out = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("2 session log(s)", out)
            self.assertIn("fictional sample", out)
            self.assertIn("includes fictional sample sessions", out)
            self.assertIn("total:", out)

    def test_history_with_no_frames_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "empty.jsonl")
            with open(p, "w") as f:
                f.write('{"meta": {"source": "real"}}\n')
            self.assertEqual(main(["history", p]), 1)
