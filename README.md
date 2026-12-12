# focusflow

a webcam focus tracker for deep-work sessions. it watches where your face
is pointing and when you blink, logs focused / distracted / away stretches
to a local file, and summarizes the session honestly afterward.

## what it can and cannot tell you

it measures a proxy: head pose (are you facing the screen) and eye aspect
ratio (blinks). that is all. a focused face can hold a wandering mind, and
looking out the window to think reads as "away". the summary says "where
your face pointed, not your thoughts" every time it prints, because that
is the honest claim. every number comes from your own session log with its
n= - there are no baselines and no comparisons to other people.

everything stays on your machine: one JSONL file per session, no cloud,
no account.

## quick start (stdlib only)

```bash
python3 -m focusflow sample /tmp/try.jsonl     # writes a fictional sample session
python3 -m focusflow summary /tmp/try.jsonl    # summarizes it
```

the sample is synthetic and says so in the file and in the output. it is
not a recording of any real person. a committed copy lives at
`sample_session.jsonl` if you just want to run the summary.

## recording a real session

the recorder needs the webcam extras (not stdlib):

```bash
pip install opencv-python mediapipe
python3 -m focusflow record session.jsonl --seconds 1500 --fps 2
python3 -m focusflow summary session.jsonl
```

the log stores raw per-frame measurements (face found, head yaw/pitch,
eye aspect ratio), not classifications - so you can re-summarize an old
log with different thresholds without re-recording.

## machine-readable output

both `summary` and `history` take `--json` for scripting:

```bash
python3 -m focusflow summary session.jsonl --json
python3 -m focusflow history *.jsonl --json
```

the honest labels travel inside the payload: the source field says
"synthetic" for fictional logs, and a history total that includes
fictional sessions sets `"includes_synthetic": true`. a pipeline can
drop the prose; it cannot drop the label without deleting data.

## trends across sessions

one session is an anecdote. `history` lines up several logs so you can
see whether the focused share is actually moving:

```bash
python3 -m focusflow history mon.jsonl tue.jsonl wed.jsonl
```

it prints one line per log (focused time, share, away episodes) and a
total across all of them. fictional sample logs are marked in every row
and in the total, so a demo line can never pass as a real session by
accident.

## how it reads a frame

- no face in frame: **away** (you left, or the camera lost you)
- eye aspect ratio below the blink threshold: a blink, **not** distraction
- head turned past 25 degrees of yaw or 20 of pitch: **distracted**
- otherwise: **focused**

raw classifications flicker, so a state must hold for 3 frames in a row
before an episode flips (`--hold` to change). thresholds live at the top
of `focusflow/signals.py`.

## tests

```bash
python3 -m unittest discover -s tests
```

34 tests, standard library only, no camera needed: the signal heuristics,
the debounce, the stats math, and the sample-writer's fictional labeling.
the webcam layer is thin and only runs when you call `record`.
