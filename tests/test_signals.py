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
