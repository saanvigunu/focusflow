"""Command line: summarize a session log, or write a fictional sample."""

import argparse
import json
import sys

from .session import load_log, summarize, write_sample


def _fmt_s(seconds):
    m, s = divmod(int(round(seconds)), 60)
    return "%dm%02ds" % (m, s)


def cmd_summary(args):
    meta, frames = load_log(args.logfile)
    if not frames:
        print("no frames in %s" % args.logfile, file=sys.stderr)
        return 1
    stats = summarize(meta, frames, hold=args.hold)
    if args.as_json:
        # machine-readable: the same numbers, with the honest source label
        # carried inside the object so a pipeline can't drop it
        payload = dict(stats, logfile=args.logfile)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    label = stats["source"]
    if label == "synthetic":
        label += " (fictional sample)"
    print("session: %s" % args.logfile)
    print("source: %s" % label)
    if stats["note"]:
        print("note: %s" % stats["note"])
    print("frames: %d over %s" % (stats["n_frames"], _fmt_s(stats["span_s"])))
    print(
        "focused: %s (%.1f%% of the span) - where your face pointed, not your thoughts"
        % (_fmt_s(stats["focused_s"]), stats["focused_pct"])
    )
    print("distracted: %s" % _fmt_s(stats["distracted_s"]))
    print("away: %s in %d episode(s)" % (_fmt_s(stats["away_s"]), stats["away_episodes"]))
    print("longest focused stretch: %s" % _fmt_s(stats["longest_focused_s"]))
    return 0


def cmd_sample(args):
    write_sample(args.path, seconds=args.seconds)
    print(
        "wrote %s - a fictional sample session (%d frames, synthetic, not a real person)"
        % (args.path, args.seconds)
    )
    return 0


def cmd_record(args):
    try:
        from . import webcam
    except ImportError as exc:
        print(
            "record needs the webcam extras (opencv-python, mediapipe): %s" % exc,
            file=sys.stderr,
        )
        return 1
    return webcam.record(args.logfile, seconds=args.seconds, fps=args.fps)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="focusflow",
        description="webcam focus tracker - estimates attention from head pose and blinks, honestly",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("summary", help="summarize a session log")
    s.add_argument("logfile")
    s.add_argument("--hold", type=int, default=3, help="frames a state must hold to flip an episode")
    s.add_argument("--json", dest="as_json", action="store_true", help="print machine-readable JSON")
    s.set_defaults(fn=cmd_summary)

    s = sub.add_parser("sample", help="write a fictional sample session log")
    s.add_argument("path")
    s.add_argument("--seconds", type=int, default=600)
    s.set_defaults(fn=cmd_sample)

    s = sub.add_parser("history", help="summarize focus across several session logs")
    s.add_argument("logfiles", nargs="+")
    s.add_argument("--hold", type=int, default=3, help="frames a state must hold to flip an episode")
    s.add_argument("--json", dest="as_json", action="store_true", help="print machine-readable JSON")
    s.set_defaults(fn=cmd_history)

    s = sub.add_parser("record", help="record a session from the webcam (needs opencv/mediapipe)")
    s.add_argument("logfile")
    s.add_argument("--seconds", type=int, default=1500)
    s.add_argument("--fps", type=float, default=2.0)
    s.set_defaults(fn=cmd_record)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())


def cmd_history(args):
    from .session import summarize_many

    rows = summarize_many(args.logfiles, hold=args.hold)
    if not rows:
        print("no frames found in any of the logs", file=sys.stderr)
        return 1
    if args.as_json:
        print(json.dumps(
            {
                "sessions": [dict(s, logfile=name) for name, s in rows],
                "totals": {
                    "focused_s": sum(s["focused_s"] for _, s in rows),
                    "span_s": sum(s["span_s"] for _, s in rows),
                    "n_sessions": len(rows),
                },
                # a total that mixes in fictional sessions must say so
                "includes_synthetic": any(s["source"] == "synthetic" for _, s in rows),
            },
            indent=2,
            sort_keys=True,
        ))
        return 0
    total_span = 0.0
    total_focused = 0.0
    any_synthetic = False
    print("focus history across %d session log(s):" % len(rows))
    for name, s in rows:
        fictional = s["source"] == "synthetic"
        any_synthetic = any_synthetic or fictional
        print(
            "  %s: %s focused of %s (%.1f%%), %d away episode(s)%s"
            % (
                name,
                _fmt_s(s["focused_s"]),
                _fmt_s(s["span_s"]),
                s["focused_pct"],
                s["away_episodes"],
                " - fictional sample" if fictional else "",
            )
        )
        total_span += s["span_s"]
        total_focused += s["focused_s"]
    line = "total: %s focused of %s across %d session(s)" % (
        _fmt_s(total_focused),
        _fmt_s(total_span),
        len(rows),
    )
    if any_synthetic:
        line += " (includes fictional sample sessions)"
    print(line)
    return 0
