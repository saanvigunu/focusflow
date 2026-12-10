"""Webcam capture: samples the camera and writes a session log.

Needs the optional extras (opencv-python, mediapipe). Everything heavy is
imported inside record() so the rest of focusflow stays stdlib-only and
the tests never touch a camera. Recorded logs are marked source "real";
only the person whose camera it is can say how honest a proxy that is.
"""

import json
import time

from .signals import eye_aspect_ratio

# mediapipe face-mesh indices for the left and right eye contours
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


def _ear_for(face_landmarks, indices, w, h):
    pts = [(face_landmarks[i].x * w, face_landmarks[i].y * h) for i in indices]
    return eye_aspect_ratio(pts)


def record(logfile, seconds=1500, fps=2.0):
    """Sample the webcam for `seconds` and write raw frame measurements.

    The log stores measurements (face, yaw, pitch, ear) - the episode and
    stats logic runs later, in session.py, so a log can be re-analyzed
    with different thresholds without re-recording.
    """
    try:
        import cv2
        import mediapipe as mp
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "record needs the webcam extras: pip install opencv-python mediapipe (%s)" % exc
        )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("could not open the webcam (device 0)")

    mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    )
    # a rough 3D head model for solvePnP, in arbitrary units
    model = np.array(
        [(0.0, 0.0, 0.0), (0.0, -63.6, -12.5), (-43.3, 32.7, -26.0),
         (43.3, 32.7, -26.0), (-28.9, -28.9, -24.1), (28.9, -28.9, -24.1)],
        dtype="double",
    )
    image_ids = [1, 152, 33, 263, 61, 291]  # nose, chin, eye corners, mouth corners

    interval = 1.0 / fps
    start = time.monotonic()
    n = 0
    with open(logfile, "w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": {"source": "real", "note": "recorded from this computer's webcam"}}) + "\n")
        while time.monotonic() - start < seconds:
            tick = time.monotonic()
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = mesh.process(rgb)
            t = round(time.monotonic() - start, 2)
            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark
                ear = (_ear_for(lm, LEFT_EYE, w, h) + _ear_for(lm, RIGHT_EYE, w, h)) / 2.0
                img_pts = np.array(
                    [(lm[i].x * w, lm[i].y * h) for i in image_ids], dtype="double"
                )
                focal = float(w)
                cam = np.array(
                    [[focal, 0, w / 2.0], [0, focal, h / 2.0], [0, 0, 1]], dtype="double"
                )
                dist = np.zeros((4, 1))
                _, rot, _ = cv2.solvePnP(model, img_pts, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE)
                rmat, _ = cv2.Rodrigues(rot)
                angles, *_ = cv2.RQDecomp3x3(rmat)
                rec = {"t": t, "face": True, "yaw": round(float(angles[1]), 2),
                       "pitch": round(float(angles[0]), 2), "ear": round(ear, 3)}
            else:
                rec = {"t": t, "face": False}
            f.write(json.dumps(rec) + "\n")
            n += 1
            time.sleep(max(0.0, interval - (time.monotonic() - tick)))
    cap.release()
    print("recorded %d frames to %s" % (n, logfile))
    return 0
