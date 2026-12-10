import json
import os
import tempfile
import unittest

from focusflow.session import load_log, summarize, write_sample
from focusflow.signals import AWAY, FOCUSED


def write_log(path, frames, meta=None):
    with open(path, "w", encoding="utf-8") as f:
        if meta:
            f.write(json.dumps({"meta": meta}) + "\n")
        for fr in frames:
            f.write(json.dumps(fr) + "\n")


class LoadLogTests(unittest.TestCase):
    def test_reads_meta_and_frames_sorted_by_t(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.jsonl")
            write_log(
                p,
                [{"t": 2.0, "face": True}, {"t": 1.0, "face": True}],
                meta={"source": "real"},
            )
            meta, frames = load_log(p)
            self.assertEqual(meta["source"], "real")
            self.assertEqual([fr["t"] for fr in frames], [1.0, 2.0])

    def test_frame_without_t_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.jsonl")
            write_log(p, [{"face": True}])
            with self.assertRaises(ValueError):
                load_log(p)


class SummarizeTests(unittest.TestCase):
    def make_frames(self):
        # 60 focused seconds, 10 away, 30 focused: 100 frames at 1s spacing
        frames = [{"t": float(i), "face": True, "yaw": 0.0, "pitch": 0.0, "ear": 0.3} for i in range(60)]
        frames += [{"t": float(i), "face": False} for i in range(60, 70)]
        frames += [{"t": float(i), "face": True, "yaw": 0.0, "pitch": 0.0, "ear": 0.3} for i in range(70, 100)]
        return frames

    def test_counts_and_durations(self):
        stats = summarize({"source": "real"}, self.make_frames(), hold=3)
        self.assertEqual(stats["n_frames"], 100)
        self.assertEqual(stats["span_s"], 99.0)
        self.assertEqual(stats["away_episodes"], 1)
        self.assertEqual(stats["away_s"], 9.0)
        # with hold=3 the first two away frames still read as focused, and the
        # first two focused frames after the break still read as away
        self.assertEqual(stats["focused_s"], 61.0 + 27.0)
        self.assertEqual(stats["longest_focused_s"], 61.0)
        self.assertAlmostEqual(stats["focused_pct"], 100.0 * 88.0 / 99.0, places=5)

    def test_source_is_carried_into_stats(self):
        stats = summarize({"source": "synthetic"}, self.make_frames(), hold=3)
        self.assertEqual(stats["source"], "synthetic")

    def test_single_frame_session_has_zero_span(self):
        stats = summarize({}, [{"t": 5.0, "face": True}], hold=3)
        self.assertEqual(stats["span_s"], 0.0)
        self.assertEqual(stats["focused_pct"], 0.0)


class SampleTests(unittest.TestCase):
    def test_sample_is_labeled_fictional(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "sample.jsonl")
            write_sample(p, seconds=30)
            meta, frames = load_log(p)
            self.assertEqual(meta["source"], "synthetic")
            self.assertIn("fictional", meta["note"])
            self.assertEqual(len(frames), 30)

    def test_sample_is_deterministic(self):
        with tempfile.TemporaryDirectory() as d:
            p1, p2 = os.path.join(d, "a.jsonl"), os.path.join(d, "b.jsonl")
            write_sample(p1, seconds=30)
            write_sample(p2, seconds=30)
            with open(p1) as f1, open(p2) as f2:
                self.assertEqual(f1.read(), f2.read())


if __name__ == "__main__":
    unittest.main()


class SummarizeManyTests(unittest.TestCase):
    def test_summarizes_each_log_in_order(self):
        from focusflow.session import summarize_many

        with tempfile.TemporaryDirectory() as d:
            p1 = os.path.join(d, "one.jsonl")
            p2 = os.path.join(d, "two.jsonl")
            write_log(p1, [{"t": float(i), "face": True, "ear": 0.3} for i in range(10)], meta={"source": "real"})
            write_log(p2, [{"t": float(i), "face": False} for i in range(5)], meta={"source": "synthetic"})
            rows = summarize_many([p2, p1])
            self.assertEqual([r[0] for r in rows], [p2, p1])
            self.assertEqual(rows[1][1]["source"], "real")
            self.assertEqual(rows[0][1]["away_episodes"], 1)

    def test_empty_logs_are_skipped(self):
        from focusflow.session import summarize_many

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "empty.jsonl")
            write_log(p, [], meta={"source": "real"})
            self.assertEqual(summarize_many([p]), [])
