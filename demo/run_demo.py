"""Run the demo from the command line (videos in pairs: 1 with 2, 3 with 4).

    python demo/run_demo.py --videos camera_a.mp4 camera_b.mp4
"""
import argparse

from pipeline import run


def main():
    ap = argparse.ArgumentParser(description="Draw person IDs on videos (in pairs: 1 with 2, 3 with 4).")
    ap.add_argument("--videos", nargs="+", required=True, help="one or more video files")
    ap.add_argument("--checkpoint", default="checkpoints/mwm3_dv3.pt", help="model checkpoint")
    ap.add_argument("--out", default="outputs", help="where to save the results")
    ap.add_argument("--rule", choices=["greedy", "best", "safe"], default="best", help="naming rule: best = each person gets their closest match in the other video of the pair (videos 1-2, 3-4), as on the web page; greedy = original cutoff rule; safe = only very sure matches")
    ap.add_argument("--threshold", type=float, default=None, help="same-person distance cutoff (default: from the checkpoint)")
    ap.add_argument("--detector", choices=["yolo", "motion"], default="yolo",
                    help="yolo = person detector (robust); motion = label-free background subtraction (static camera)")
    ap.add_argument("--min-frames", type=int, default=16, help="shortest track that gets an ID (frames at 15 fps)")
    ap.add_argument("--no-mosaic", action="store_true", help="do not pixelate faces in the outputs (only for people who agreed)")
    a = ap.parse_args()
    outs, table = run(a.videos, a.checkpoint, a.out, a.threshold, a.detector, a.min_frames, mosaic=not a.no_mosaic, rule=a.rule)
    import json, os
    thr = json.load(open(os.path.join(a.out, "tracks.json")))["threshold"]
    short = sum(r["frames"] < a.min_frames for r in table)
    print(f"\nsame-person cutoff (distance) {'none (best match)' if thr is None else f'{thr:.3f}'}; {short} track fragments shorter than {a.min_frames} frames not identified (hidden)")
    print(f"{'video':24s} {'track':>5s} {'frames':>6s} {'ID':>4s} {'closest earlier ID':>19s} {'distance':>8s}")
    for r in [r for r in table if r["frames"] >= a.min_frames]:
        gid = "?" if r["global_id"] is None else str(r["global_id"])
        dist = "" if r["distance_to_match"] is None else f"{r['distance_to_match']:.3f}"
        near = "" if r["closest_earlier_id"] is None else str(r["closest_earlier_id"])
        print(f"{r['video']:24s} {r['track']:5d} {r['frames']:6d} {gid:>4s} {near:>19s} {dist:>8s}")
    print("\nsaved:", *outs, sep="\n  ")


if __name__ == "__main__":
    main()
