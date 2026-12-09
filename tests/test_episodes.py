import unittest

from focusflow.episodes import debounce, episodes
from focusflow.signals import AWAY, DISTRACTED, FOCUSED


class DebounceTests(unittest.TestCase):
    def test_single_frame_blip_is_ignored(self):
        states = [FOCUSED, FOCUSED, AWAY, FOCUSED, FOCUSED]
        self.assertEqual(debounce(states, hold=3), [FOCUSED] * 5)

    def test_new_state_takes_over_after_hold(self):
        states = [FOCUSED] * 3 + [AWAY] * 3 + [FOCUSED] * 3
        out = debounce(states, hold=3)
        self.assertEqual(out[:3], [FOCUSED] * 3)
        self.assertEqual(out[5], AWAY)  # third AWAY in a row flips it
        self.assertEqual(out[8], FOCUSED)

    def test_hold_must_be_positive(self):
        with self.assertRaises(ValueError):
            debounce([FOCUSED], hold=0)


class EpisodeTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(episodes([]), [])

    def test_one_steady_stretch_is_one_episode(self):
        frames = [(float(t), FOCUSED) for t in range(10)]
        eps = episodes(frames)
        self.assertEqual(len(eps), 1)
        self.assertEqual(eps[0]["state"], FOCUSED)
        self.assertEqual(eps[0]["start_s"], 0.0)
        self.assertEqual(eps[0]["end_s"], 9.0)
        self.assertEqual(eps[0]["frames"], 10)

    def test_away_stretch_splits_episodes(self):
        frames = [(float(t), FOCUSED) for t in range(5)]
        frames += [(float(t), AWAY) for t in range(5, 10)]
        frames += [(float(t), FOCUSED) for t in range(10, 15)]
        eps = episodes(frames, hold=2)
        states = [e["state"] for e in eps]
        self.assertEqual(states, [FOCUSED, AWAY, FOCUSED])

    def test_distracted_is_its_own_episode(self):
        frames = [(0.0, FOCUSED), (1.0, DISTRACTED), (2.0, DISTRACTED), (3.0, DISTRACTED)]
        eps = episodes(frames, hold=2)
        self.assertEqual([e["state"] for e in eps], [FOCUSED, DISTRACTED])


if __name__ == "__main__":
    unittest.main()
