"""Run the demo from the command line.

    python demo/run_demo.py --videos camera_a.mp4 camera_b.mp4
"""
import argparse

from pipeline import run


def main():
    ap = argparse.ArgumentParser(description="Draw person IDs on one or more videos.")
    ap.add_argument("--videos", nargs="+", required=True, help="one or more video files")
    ap.add_argument("--checkpoints", default="checkpoints", help="folder with the trained model files")
    ap.add_argument("--out", default="outputs", help="where to save the videos with IDs")
    ap.add_argument("--threshold", type=float, default=None, help="override the same-person distance cutoff")
    ap.add_argument("--pose-model", default="yolo11s-pose.pt")
    args = ap.parse_args()

    outs, table = run(args.videos, args.checkpoints, args.out, args.threshold, args.pose_model)
    print(f"{'video':24s} {'track':>5s} {'frames':>6s} {'ID':>4s} {'distance':>8s}")
    for r in table:
        gid = "?" if r["global_id"] is None else str(r["global_id"])
        dist = "" if r["distance_to_match"] is None else f"{r['distance_to_match']:.3f}"
        print(f"{r['video']:24s} {r['track']:5d} {r['frames']:6d} {gid:>4s} {dist:>8s}")
    print("\nsaved:", *outs, sep="\n  ")


if __name__ == "__main__":
    main()
