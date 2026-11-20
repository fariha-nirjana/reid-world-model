"""Extracts 2D pose keypoints for every CCVID tracklet with YOLO11s-pose.

    python training/extract_poses.py --ccvid /path/to/CCVID --out ccvid_poses.pkl

Output: a pickle {tracklet_path: array [num_frames, 17, 3]} with (x, y, confidence)
per joint, in the pixel coordinates of each CCVID frame (each frame is a person crop).
If a frame has several people, the largest one is kept. Frames with nobody detected
are all zeros. The script saves every 100 tracklets and resumes if restarted.
"""
import argparse
import glob
import os
import pickle
import time

import numpy as np
import torch


def read_list(root, split):
    items = []
    with open(os.path.join(root, split + ".txt")) as f:
        for line in f:
            p = line.split()
            if len(p) >= 3:
                items.append(p[0])
    return items


def frames_of(root, path):
    d = os.path.join(root, path)
    return sorted(glob.glob(os.path.join(d, "*.jpg")) + glob.glob(os.path.join(d, "*.png")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ccvid", required=True, help="CCVID folder with train.txt, query.txt, gallery.txt")
    ap.add_argument("--out", default="ccvid_poses.pkl")
    ap.add_argument("--model", default="yolo11s-pose.pt")
    args = ap.parse_args()

    from ultralytics import YOLO

    paths = sorted({p for s in ["train", "query", "gallery"] for p in read_list(args.ccvid, s)})
    poses = pickle.load(open(args.out, "rb")) if os.path.exists(args.out) else {}
    todo = [p for p in paths if p not in poses]
    print(f"{len(paths)} tracklets, {len(poses)} already done, {len(todo)} to do")
    if not todo:
        return
    model = YOLO(args.model)
    half = torch.cuda.is_available()
    t0, n_frames = time.time(), 0
    for i, path in enumerate(todo):
        fr = frames_of(args.ccvid, path)
        kp = np.zeros((len(fr), 17, 3), np.float32)
        for s in range(0, len(fr), 256):
            res = model.predict(fr[s:s + 256], imgsz=320, batch=64, half=half, verbose=False, conf=0.2)
            for j, r in enumerate(res):
                if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
                    continue
                area = r.boxes.xywh[:, 2] * r.boxes.xywh[:, 3]
                kp[s + j] = r.keypoints.data[int(area.argmax())].cpu().numpy()
        poses[path] = kp
        n_frames += len(fr)
        if (i + 1) % 100 == 0 or i + 1 == len(todo):
            pickle.dump(poses, open(args.out, "wb"))
            el = time.time() - t0
            print(f"{i + 1}/{len(todo)} tracklets | {n_frames / el:.0f} frames/s | {el / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
