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
    # The blink check runs before the pose check on purpose: a blink is one
    # low-EAR frame (~0.1-0.4s), and a single low-EAR frame is never enough
    # evidence of distraction by itself, even if the head is also turned.
    if ear is not None and ear < BLINK_EAR:
        return FOCUSED  # blinking is not losing focus
    if abs(yaw_deg) > YAW_LIMIT_DEG or abs(pitch_deg) > PITCH_LIMIT_DEG:
        return DISTRACTED
    return FOCUSED


def eye_aspect_ratio(points):
    """Eye aspect ratio from 6 eye landmarks: (|p2-p6| + |p3-p5|) / (2|p1-p4|).

    points: 6 (x, y) pairs in any consistent space. Pure math, no camera
    needed - the webcam layer extracts the points, this stays testable.
    A lower ratio means a more closed eye.

    Why a ratio: as the head moves toward or away from the camera, every
    landmark distance shrinks or grows together, so the ratio between them
    stays roughly constant. That is what lets one fixed BLINK_EAR threshold
    work without calibrating for how far the user sits from the webcam.
    """
    if len(points) != 6:
        raise ValueError("eye_aspect_ratio needs exactly 6 points")
    (p1, p2, p3, p4, p5, p6) = points

    def dist(a, b):
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    horizontal = dist(p1, p4)
    if horizontal == 0:
        raise ValueError("degenerate eye landmarks: p1 == p4")
    return (dist(p2, p6) + dist(p3, p5)) / (2.0 * horizontal)
