"""Builds two short "camera" videos from CCVID test people (never used in training), for testing the demo.

Camera A shows person P (outfit 1) next to person Q. Camera B shows person P again in a DIFFERENT outfit next to
person R. A working model gives P the same ID in both videos and Q, R their own IDs.

    python demo/make_test_videos.py --ccvid ~/Downloads/CCVID --out test_videos
"""
import argparse
import glob
import os
import random

import cv2
import numpy as np


def read(root, split):
    out = []
    for line in open(os.path.join(root, split + ".txt")):
        p = line.split()
        if len(p) >= 3:
            out.append((p[0], p[1], p[1] + "_" + p[2]))
    return out


def frames(root, path):
    fs = sorted(glob.glob(os.path.join(root, path, "*.jpg")) + glob.glob(os.path.join(root, path, "*.png")))
    return [cv2.imread(f) for f in fs]


def compose(people, out_path, H=360, W=640, fps=15, person_h=300):
    n = min(len(p) for p in people)
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    xs = [W // 4, 3 * W // 4][:len(people)]
    for t in range(n):
        canvas = np.full((H, W, 3), (110, 120, 115), np.uint8)
        cv2.rectangle(canvas, (0, int(H * 0.8)), (W, H), (90, 95, 95), -1)
        for x, seq in zip(xs, people):
            im = seq[t]
            s = person_h / im.shape[0]
            im = cv2.resize(im, (int(im.shape[1] * s), person_h))
            x0 = max(0, min(W - im.shape[1], x - im.shape[1] // 2)); y0 = H - person_h - 10
            canvas[y0:y0 + person_h, x0:x0 + im.shape[1]] = im
        vw.write(canvas)
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ccvid", required=True)
    ap.add_argument("--out", default="test_videos")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--top-change", action="store_true", help="the repeated person must wear a different TOP (u label)")
    a = ap.parse_args()
    root = os.path.expanduser(a.ccvid)
    os.makedirs(a.out, exist_ok=True)
    items = read(root, "query") + read(root, "gallery")
    by_pid = {}
    for path, pid, clo in items:
        by_pid.setdefault(pid, {}).setdefault(clo, []).append(path)
    rng = random.Random(a.seed)
    top = lambda clo: clo.split("_")[1]
    pairs = lambda p: [(x, y) for x in sorted(by_pid[p]) for y in sorted(by_pid[p]) if x < y and (top(x) != top(y) or not a.top_change)]
    multi = sorted(p for p in by_pid if pairs(p))
    P = rng.choice(multi)
    others = rng.sample(sorted(set(by_pid) - {P}), 2)
    c1, c2 = rng.choice(pairs(P))
    if rng.random() < 0.5: c1, c2 = c2, c1
    pick = lambda pid, clo=None: rng.choice(by_pid[pid][clo] if clo else [x for v in by_pid[pid].values() for x in v])
    compose([frames(root, pick(P, c1)), frames(root, pick(others[0]))], os.path.join(a.out, "camera_a.mp4"))
    compose([frames(root, pick(others[1])), frames(root, pick(P, c2))], os.path.join(a.out, "camera_b.mp4"))
    print(f"camera_a: person {P} (outfit {c1}) left, person {others[0]} right")
    print(f"camera_b: person {others[1]} left, person {P} (outfit {c2}) right  -> {P} should get the same ID in both")


if __name__ == "__main__":
    main()
