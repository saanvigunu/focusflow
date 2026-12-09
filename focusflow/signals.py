"""Per-frame attention signals from face measurements.

Heuristics about where your face is pointing, not mind reading. Every
threshold lives at the top of this file so it can be tuned in one place.
"""

AWAY = "away"            # no face in frame: you left, or the camera lost you
DISTRACTED = "distracted"  # face present but turned away from the screen
FOCUSED = "focused"      # face present and roughly facing the screen

YAW_LIMIT_DEG = 25.0    # |yaw| beyond this reads as looking away
PITCH_LIMIT_DEG = 20.0  # |pitch| beyond this reads as looking up/down
BLINK_EAR = 0.21        # eye aspect ratio below this is a blink, not distraction


def classify_frame(face_detected, yaw_deg=0.0, pitch_deg=0.0, ear=None):
    """Classify one webcam frame into away / distracted / focused.

    face_detected: whether a face was found at all.
    yaw_deg, pitch_deg: head pose angles in degrees (0 = facing the screen).
    ear: eye aspect ratio, or None if the eyes were not measured.
    """
    if not face_detected:
        return AWAY
    if ear is not None and ear < BLINK_EAR:
        return FOCUSED  # blinking is not losing focus
    if abs(yaw_deg) > YAW_LIMIT_DEG or abs(pitch_deg) > PITCH_LIMIT_DEG:
        return DISTRACTED
    return FOCUSED
