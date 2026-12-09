"""Turn a stream of per-frame states into episodes.

Raw classifications flicker (a blink-length head turn, a sneeze). An
episode only flips when the new state holds for several frames in a row,
so the log reads as steady stretches, not noise.
"""

from .signals import FOCUSED


def debounce(states, hold=3):
    """A state must repeat `hold` frames in a row before it takes over.

    Returns a new list the same length as `states`.
    """
    if hold < 1:
        raise ValueError("hold must be >= 1")
    out = []
    current = None
    run_state = None
    run = 0
    for s in states:
        if current is None:
            current = s  # the first frame defines the initial state
            run_state, run = s, 1
        elif s == current:
            run_state, run = s, 1
        else:
            run = run + 1 if s == run_state else 1
            run_state = s
            if run >= hold:
                current = s
        out.append(current)
    return out


def episodes(frames, hold=3):
    """Group (t_seconds, state) frames into episodes after debouncing.

    Returns a list of dicts: {state, start_s, end_s, frames}.
    """
    frames = list(frames)
    if not frames:
        return []
    steady = debounce([s for _, s in frames], hold=hold)
    out = []
    for (t, _), state in zip(frames, steady):
        if out and out[-1]["state"] == state:
            out[-1]["end_s"] = t
            out[-1]["frames"] += 1
        else:
            out.append({"state": state, "start_s": t, "end_s": t, "frames": 1})
    return out
