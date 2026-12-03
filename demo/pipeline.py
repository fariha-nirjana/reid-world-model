"""Video in, boxes with person IDs out (MWM-v3).

1. Find and follow people in each video (about 15 fps, the rate the model was trained at).
   --detector yolo   : YOLO person detector + ByteTrack (robust; note: the detector itself was trained on
                       labelled COCO boxes; it only finds people, it plays no part in identification)
   --detector motion : label-free: background subtraction + box tracking (static cameras only)
2. Each track long enough (default 16 frames, about 1 s) becomes an identity vector from its crops.
3. Tracks are linked into global IDs across all videos: a track gets the ID of the closest earlier person
   when the distance is under the threshold, else a new ID. Two tracks visible at the same time in the same
   video never share an ID.
4. Writes each video with boxes and IDs, a table of tracks, and id_gallery.jpg (crops of every track, one
   row per global ID) so you can check the matches by eye.
"""
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mwm3 import Identifier  # noqa: E402

COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
          (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (170, 110, 40)]


FACE_MOSAIC = True     # outputs only (the model always sees the normal crop). CCVID's licence asks for faces to be
                       # mosaicked in any visualisation; also the polite default for anyone filmed.


def mosaic_head(img, x1, y1, x2, y2, frac=0.2, cells=6):
    """Pixelate the head zone (top `frac` of the box, middle 80% of its width) in place."""
    if not FACE_MOSAIC:
        return img
    H, W = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    a, b = max(0, int(x1 + 0.1 * bw)), min(W, int(x2 - 0.1 * bw))
    c, d = max(0, int(y1)), min(H, int(y1 + frac * bh))
    if b - a < 2 or d - c < 2:
        return img
    roi = img[c:d, a:b]
    small = cv2.resize(roi, (max(1, cells), max(1, int(cells * (d - c) / (b - a)) or 1)), interpolation=cv2.INTER_AREA)
    img[c:d, a:b] = cv2.resize(small, (b - a, d - c), interpolation=cv2.INTER_NEAREST)
    return img


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class MotionDetector:
    """Label-free person finder for a static camera: MOG2 background subtraction, blobs with a
    person-like shape, greedy IoU tracking."""

    def __init__(self, min_area_frac=0.004):
        self.bs = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=True)
        self.min_area_frac, self.tracks, self.next_id = min_area_frac, {}, 1

    def __call__(self, frame):
        H, W = frame.shape[:2]
        fg = self.bs.apply(frame)
        fg = cv2.morphologyEx((fg == 255).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg = cv2.dilate(fg, np.ones((9, 5), np.uint8), iterations=2)
        n, _, st, _ = cv2.connectedComponentsWithStats(fg)
        boxes = []
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a >= self.min_area_frac * H * W and 1.2 <= h / max(w, 1) <= 5.0:
                boxes.append([x, y, x + w, y + h])
        out, used = [], set()
        for tid, (b0, miss) in list(self.tracks.items()):
            best, bi = 0.3, None
            for i, b in enumerate(boxes):
                if i not in used and _iou(b0, b) > best:
                    best, bi = _iou(b0, b), i
            if bi is None:
                self.tracks[tid] = (b0, miss + 1)
                if miss + 1 > 10: del self.tracks[tid]
            else:
                used.add(bi); self.tracks[tid] = (boxes[bi], 0); out.append((tid, boxes[bi]))
        for i, b in enumerate(boxes):
            if i not in used:
                self.tracks[self.next_id] = (b, 0); out.append((self.next_id, b)); self.next_id += 1
        return out


def track_video(video_path, detector="yolo", target_fps=15, conf=0.55):
    """Returns (tracks, info). tracks: {id: {frames, boxes, crops, whs}}; frames count kept frames only."""
    if detector == "yolo":
        from ultralytics import YOLO
        yolo = YOLO("yolo11n.pt")
    else:
        mot = MotionDetector()
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / target_fps))
    tracks, i, k = {}, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            if detector == "yolo":
                r = yolo.track(frame, persist=True, verbose=False, conf=conf, classes=[0], tracker="bytetrack.yaml")[0]
                dets = [] if r.boxes is None or r.boxes.id is None else list(zip(r.boxes.id.int().cpu().numpy(), r.boxes.xyxy.cpu().numpy()))
            else:
                dets = mot(frame)
            for tid, b in dets:
                c, wh = Identifier.crop(frame, b)
                if c is None:
                    continue
                t = tracks.setdefault(int(tid), {"frames": [], "boxes": [], "crops": [], "whs": []})
                t["frames"].append(k); t["boxes"].append(np.asarray(b, np.float32)); t["crops"].append(c); t["whs"].append(wh)
            k += 1
        i += 1
    cap.release()
    return tracks, dict(path=video_path, src_fps=src_fps, step=step, out_fps=src_fps / step, n_kept=k)


def embed_tracks(ident, videos_tracks, min_frames):
    items = []
    for v, tracks in enumerate(videos_tracks):
        for tid, t in tracks.items():
            it = dict(video=v, track=tid, start=t["frames"][0], end=t["frames"][-1], n=len(t["frames"]), emb=None)
            if len(t["frames"]) >= min_frames:
                it["emb"] = ident.embed(t["crops"], t["whs"])
            items.append(it)
    return items


def assign_ids(items, threshold):
    """Greedy linking in time order (video by video). Fills it["gid"] and it["dist"]."""
    people = []
    for it in sorted(items, key=lambda x: (x["video"], x["start"])):
        it["gid"], it["dist"], it["closest"] = None, None, None
        if it["emb"] is None:
            continue
        best, best_d = None, None
        for g, p in enumerate(people):
            if any(v == it["video"] and s <= it["end"] and it["start"] <= e for v, s, e in p["spans"]):
                continue
            d = float(np.mean([1.0 - float(np.dot(it["emb"], e)) for e in p["embs"]]))
            if best_d is None or d < best_d:
                best, best_d = g, d
        if best is not None:
            it["closest"] = best + 1
        if best is not None and best_d < threshold:
            it["gid"] = best + 1
        else:
            people.append({"embs": [], "spans": []}); it["gid"] = len(people)
        people[it["gid"] - 1]["embs"].append(it["emb"])
        people[it["gid"] - 1]["spans"].append((it["video"], it["start"], it["end"]))
        it["dist"] = best_d
    return items


def draw_video(info, tracks, items, video_index, out_path):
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
                x1, y1, x2, y2 = [int(v) for v in b]
                mosaic_head(frame, x1, y1, x2, y2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(frame, "ID ?" if g is None else f"ID {g}", (x1, max(25, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            writer.write(frame)
            k += 1
        i += 1
    cap.release()
    if writer is not None:
        writer.release()
    return to_browser_mp4(out_path)


def gallery(all_tracks, items, infos, out_path, per_track=4):
    """One row per global ID: a few crops from each of its tracks, labelled with the video name."""
    rows = []
    for g in sorted({it["gid"] for it in items if it["gid"] is not None}):
        tiles = []
        for it in [x for x in items if x["gid"] == g]:
            t = all_tracks[it["video"]][it["track"]]
            sel = np.linspace(0, len(t["crops"]) - 1, per_track).astype(int)
            strip = np.hstack([mosaic_head(np.ascontiguousarray(t["crops"][j][..., ::-1]).copy(), 0, 0, 64, 128) for j in sel])
            strip = cv2.copyMakeBorder(strip, 14, 0, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(strip, os.path.basename(infos[it["video"]]["path"])[:22], (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
            tiles.append(strip)
        row = np.hstack(tiles)
        label = np.full((row.shape[0], 60, 3), 255, np.uint8)
        cv2.putText(label, f"ID {g}", (4, row.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[(g - 1) % len(COLORS)][::-1], 2)
        rows.append(np.hstack([label, row]))
    if not rows:
        return None
    w = max(r.shape[1] for r in rows)
    img = np.vstack([cv2.copyMakeBorder(r, 0, 4, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows])
    cv2.imwrite(out_path, img)
    return out_path


def to_browser_mp4(path):
    if shutil.which("ffmpeg") is None:
        return path
    out = path.replace(".mp4", "_h264.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-c:v", "libx264", "-preset", "veryfast",
                    "-pix_fmt", "yuv420p", out], check=False)
    return out if os.path.exists(out) else path


def run(video_paths, checkpoint, out_dir="outputs", threshold=None, detector="yolo", min_frames=16, mosaic=True):
    global FACE_MOSAIC
    FACE_MOSAIC = mosaic
    os.makedirs(out_dir, exist_ok=True)
    ident = Identifier(checkpoint)
    thr = ident.threshold if threshold is None else threshold
    all_tracks, infos = [], []
    for p in video_paths:
        print("tracking", p, flush=True)
        tracks, info = track_video(p, detector)
        all_tracks.append(tracks); infos.append(info)
    print("identifying", sum(len(t) for t in all_tracks), "tracks on", ident.device, flush=True)
    items = assign_ids(embed_tracks(ident, all_tracks, min_frames), thr)
    outs = []
    for v, (tracks, info) in enumerate(zip(all_tracks, infos)):
        name = os.path.splitext(os.path.basename(info["path"]))[0]
        outs.append(draw_video(info, tracks, items, v, os.path.join(out_dir, f"{name}_ids.mp4")))
    gal = gallery(all_tracks, items, infos, os.path.join(out_dir, "id_gallery.jpg"))
    table = [dict(video=os.path.basename(infos[it["video"]]["path"]), track=it["track"], frames=it["n"], global_id=it["gid"],
                  closest_earlier_id=it.get("closest"), distance_to_match=None if it["dist"] is None else round(it["dist"], 4))
             for it in sorted(items, key=lambda x: (x["video"], x["start"]))]
    json.dump(dict(threshold=thr, model=ident.name, tracks=table), open(os.path.join(out_dir, "tracks.json"), "w"), indent=2)
    return outs + ([gal] if gal else []), table
