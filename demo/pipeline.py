"""Video in, boxes with person IDs out.

Steps:
1. Run a YOLO pose model with its built-in tracker on each video (at about 15 fps,
   the frame rate the model was trained at). The tracker gives every person a track:
   boxes and keypoints for the frames they are visible in.
2. Turn each long enough track into an identity vector with the trained model.
3. Link tracks into global IDs: a new track gets the ID of the closest earlier person
   if the distance is under the threshold, otherwise a new ID. Two tracks that are on
   screen at the same time in the same video can never share an ID.
4. Draw the boxes and IDs and write an output video.
"""
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from reid import ReID, to_box_coords  # noqa: E402

COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
          (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (170, 110, 40)]


def track_video(video_path, pose_model="yolo11s-pose.pt", target_fps=15, conf=0.3):
    """Runs pose + tracking on every kept frame. Returns (tracks, info).
    tracks: {track_id: {"frames": [...], "boxes": [L,4], "kp": [L,17,3]}} with frame
    numbers counted over the kept frames only."""
    from ultralytics import YOLO

    model = YOLO(pose_model)  # a fresh model per video, so tracker IDs start over
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / target_fps))
    tracks, i, k = {}, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            res = model.track(frame, persist=True, verbose=False, conf=conf, tracker="bytetrack.yaml")[0]
            if res.boxes is not None and res.boxes.id is not None and res.keypoints is not None:
                ids = res.boxes.id.int().cpu().numpy()
                boxes = res.boxes.xyxy.cpu().numpy()
                kps = res.keypoints.data.cpu().numpy()
                for tid, b, kp in zip(ids, boxes, kps):
                    t = tracks.setdefault(int(tid), {"frames": [], "boxes": [], "kp": []})
                    t["frames"].append(k)
                    t["boxes"].append(b)
                    t["kp"].append(kp)
            k += 1
        i += 1
    cap.release()
    for t in tracks.values():
        t["boxes"] = np.array(t["boxes"], np.float32)
        t["kp"] = np.array(t["kp"], np.float32)
    info = dict(path=video_path, src_fps=src_fps, step=step, out_fps=src_fps / step, n_kept=k)
    return tracks, info


def embed_tracks(reid, videos_tracks):
    """Adds an identity vector to every track that has at least reid.min_frames frames."""
    items = []
    for v, tracks in enumerate(videos_tracks):
        for tid, t in tracks.items():
            item = dict(video=v, track=tid, start=t["frames"][0], end=t["frames"][-1], n=len(t["frames"]), emb=None)
            if len(t["frames"]) >= reid.min_frames:
                item["emb"] = reid.embed(to_box_coords(t["kp"], t["boxes"]))
            items.append(item)
    return items


def assign_ids(items, threshold):
    """Greedy linking in time order (video by video). Fills item["gid"] and item["dist"]."""
    people = []  # each: {"embs": [...], "spans": [(video, start, end), ...]}
    for it in sorted(items, key=lambda x: (x["video"], x["start"])):
        it["gid"], it["dist"] = None, None
        if it["emb"] is None:
            continue
        best, best_d = None, None
        for g, p in enumerate(people):
            clash = any(v == it["video"] and s <= it["end"] and it["start"] <= e for v, s, e in p["spans"])
            if clash:
                continue
            d = min(1.0 - float(np.dot(it["emb"], e)) for e in p["embs"])
            if best_d is None or d < best_d:
                best, best_d = g, d
        if best is not None and best_d < threshold:
            it["gid"] = best + 1
        else:
            people.append({"embs": [], "spans": []})
            it["gid"] = len(people)
        people[it["gid"] - 1]["embs"].append(it["emb"])
        people[it["gid"] - 1]["spans"].append((it["video"], it["start"], it["end"]))
        it["dist"] = best_d
    return items


def draw_video(info, tracks, items, video_index, out_path):
    """Writes the kept frames with boxes and global IDs. Tracks too short to identify show '?'."""
    gid_of = {it["track"]: it["gid"] for it in items if it["video"] == video_index}
    by_frame = {}
    for tid, t in tracks.items():
        for f, b in zip(t["frames"], t["boxes"]):
            by_frame.setdefault(f, []).append((tid, b))
    cap = cv2.VideoCapture(info["path"])
    writer, i, k = None, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % info["step"] == 0:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), info["out_fps"], (w, h))
            for tid, b in by_frame.get(k, []):
                g = gid_of.get(tid)
                color = (160, 160, 160) if g is None else COLORS[(g - 1) % len(COLORS)][::-1]
                label = "ID ?" if g is None else f"ID {g}"
                x1, y1, x2, y2 = [int(v) for v in b]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(frame, label, (x1, max(25, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            writer.write(frame)
            k += 1
        i += 1
    cap.release()
    if writer is not None:
        writer.release()
    return to_browser_mp4(out_path)


def to_browser_mp4(path):
    """Re-encodes to H.264 so the video plays in a browser (needs ffmpeg). Returns the playable path."""
    if shutil.which("ffmpeg") is None:
        return path
    out = path.replace(".mp4", "_h264.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-c:v", "libx264", "-preset", "veryfast",
                    "-pix_fmt", "yuv420p", out], check=False)
    return out if os.path.exists(out) else path


def run(video_paths, checkpoint_dir="checkpoints", out_dir="outputs", threshold=None, pose_model="yolo11s-pose.pt"):
    """Full pipeline for one or more videos. Returns (output video paths, track table)."""
    os.makedirs(out_dir, exist_ok=True)
    reid = ReID(checkpoint_dir)
    thr = reid.threshold if threshold is None else threshold
    all_tracks, infos = [], []
    for p in video_paths:
        tracks, info = track_video(p, pose_model, reid.fps)
        all_tracks.append(tracks)
        infos.append(info)
    items = assign_ids(embed_tracks(reid, all_tracks), thr)
    outs = []
    for v, (tracks, info) in enumerate(zip(all_tracks, infos)):
        name = os.path.splitext(os.path.basename(info["path"]))[0]
        outs.append(draw_video(info, tracks, items, v, os.path.join(out_dir, f"{name}_ids.mp4")))
    table = [dict(video=os.path.basename(infos[it["video"]]["path"]), track=it["track"], frames=it["n"],
                  global_id=it["gid"], distance_to_match=None if it["dist"] is None else round(it["dist"], 4))
             for it in sorted(items, key=lambda x: (x["video"], x["start"]))]
    json.dump(dict(threshold=thr, tracks=table), open(os.path.join(out_dir, "tracks.json"), "w"), indent=2)
    return outs, table
