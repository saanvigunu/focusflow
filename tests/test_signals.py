import unittest

from focusflow import signals


class ClassifyFrameTests(unittest.TestCase):
    def test_no_face_is_away(self):
        self.assertEqual(signals.classify_frame(False), signals.AWAY)

    def test_facing_screen_is_focused(self):
        self.assertEqual(
            signals.classify_frame(True, yaw_deg=5.0, pitch_deg=-3.0, ear=0.3),
            signals.FOCUSED,
        )

    def test_big_yaw_is_distracted(self):
        self.assertEqual(
            signals.classify_frame(True, yaw_deg=40.0), signals.DISTRACTED
        )

    def test_big_pitch_is_distracted(self):
        self.assertEqual(
            signals.classify_frame(True, pitch_deg=-45.0), signals.DISTRACTED
        )

    def test_exactly_at_limit_is_focused(self):
        # limits are strict: |angle| must exceed the limit to count
        self.assertEqual(
            signals.classify_frame(True, yaw_deg=signals.YAW_LIMIT_DEG),
            signals.FOCUSED,
        )

    def test_blink_is_not_distraction(self):
        self.assertEqual(
            signals.classify_frame(True, ear=signals.BLINK_EAR - 0.01),
            signals.FOCUSED,
        )

    def test_unmeasured_eyes_use_head_pose_only(self):
        self.assertEqual(
            signals.classify_frame(True, yaw_deg=50.0, ear=None),
            signals.DISTRACTED,
        )


if __name__ == "__main__":
    unittest.main()


class EyeAspectRatioTests(unittest.TestCase):
    def test_open_eye_ratio(self):
        # a wide-open eye: tall vertical spans relative to width
        open_eye = [(0, 0), (2, 4), (6, 4), (8, 0), (6, -4), (2, -4)]
        self.assertAlmostEqual(signals.eye_aspect_ratio(open_eye), 1.0)

    def test_closed_eye_ratio_near_zero(self):
        closed_eye = [(0, 0), (2, 0.1), (6, 0.1), (8, 0), (6, -0.1), (2, -0.1)]
        self.assertAlmostEqual(signals.eye_aspect_ratio(closed_eye), 0.025)

    def test_wrong_point_count_rejected(self):
        with self.assertRaises(ValueError):
            signals.eye_aspect_ratio([(0, 0)] * 5)

    def test_degenerate_width_rejected(self):
        with self.assertRaises(ValueError):
            signals.eye_aspect_ratio([(1, 0), (1, 1), (1, 1), (1, 0), (1, -1), (1, -1)])
