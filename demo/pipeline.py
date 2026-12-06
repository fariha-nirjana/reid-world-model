"""Video in, boxes with person IDs out.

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


def track_video(video_path, detector="yolo", target_fps=15, conf=0.55, crop_hw=(128, 64)):
    """Returns (tracks, info). tracks: {id: {frames, boxes, crops, whs}}; frames count kept frames only."""
    if detector == "yolo":
        from ultralytics import YOLO
        w = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lab", "yolo11n.pt")
        yolo = YOLO(w if os.path.exists(w) else "yolo11n.pt")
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
                c, wh = Identifier.crop(frame, b, crop_hw)
                if c is None:
                    continue
                t = tracks.setdefault(int(tid), {"frames": [], "boxes": [], "crops": [], "whs": []})
                t["frames"].append(k); t["boxes"].append(np.asarray(b, np.float32)); t["crops"].append(c); t["whs"].append(wh)
            k += 1
        i += 1
    hw = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    cap.release()
    clean_frames(tracks, hw)
    return tracks, dict(path=video_path, src_fps=src_fps, step=step, out_fps=src_fps / step, n_kept=k, hw=hw)


def clean_frames(tracks, hw, ioa_max=0.25, margin=2):
    """Frames used for identification skip frames where ANOTHER person's box covers more than 25%
    of this person's box (their clothes/face would leak in) and frames where the box is cut by the picture edge.
    If fewer than 4 frames survive, all frames are used and the track is marked 'crowded'."""
    H, W = hw; by_frame = {}
    for tid, t in tracks.items():
        for f, b in zip(t["frames"], t["boxes"]):
            by_frame.setdefault(f, []).append((tid, b))
    for tid, t in tracks.items():
        keep = []
        for j, (f, b) in enumerate(zip(t["frames"], t["boxes"])):
            x1, y1, x2, y2 = [float(v) for v in b]; area = max(1.0, (x2 - x1) * (y2 - y1)); cov = 0.0
            for o, ob in by_frame[f]:
                if o == tid:
                    continue
                iw = max(0.0, min(x2, ob[2]) - max(x1, ob[0])); ih = max(0.0, min(y2, ob[3]) - max(y1, ob[1])); cov = max(cov, iw * ih / area)
            edge = x1 <= margin or y1 <= margin or x2 >= W - margin or y2 >= H - margin
            if cov <= ioa_max and not edge:
                keep.append(j)
        t["crowded"] = len(keep) < 4
        t["keep"] = list(range(len(t["frames"]))) if t["crowded"] else keep


def embed_tracks(ident, videos_tracks, min_frames):
    items = []
    for v, tracks in enumerate(videos_tracks):
        for tid, t in tracks.items():
            it = dict(video=v, track=tid, start=t["frames"][0], end=t["frames"][-1], n=len(t["frames"]), emb=None)
            if len(t["frames"]) >= min_frames:
                ks = t.get("keep", list(range(len(t["frames"]))))
                it["emb"] = ident.embed([t["crops"][j] for j in ks], [t["whs"][j] for j in ks]); it["crowded"] = t.get("crowded", False)
            items.append(it)
    return items


def choose_profile(ident, items):
    """AUTO MODE (no labels): many-camera profile only if >= 2 videos (= cameras) each have enough tracks for the
    camera fix (min_tracks_per_camera, 50); then each such camera's average is subtracted. Otherwise the
    single-camera profile. Returns (profile name, cutoff); replaces it["emb"] dicts by the chosen vector."""
    have = [it for it in items if it["emb"] is not None]
    if getattr(ident, "dv3", None) is not None:              # DINOv3: profile was set before embedding (pre_profile)
        name = ident.profile; per_video = {}
        for it in have:
            per_video.setdefault(it["video"], []).append(it)
        if name == "multi":
            for v, its in per_video.items():
                if len(its) >= ident.min_tracks_per_camera:
                    m = np.mean([it["emb"] for it in its], 0)
                    for it in its:
                        e = it["emb"] - m; it["emb"] = e / max(np.linalg.norm(e), 1e-8)
        return name, ident.model.profiles[name]["cutoff"]
    if not getattr(ident, "auto", False):
        return None, ident.threshold
    per_video = {}
    for it in have:
        per_video.setdefault(it["video"], []).append(it)
    big = [v for v, its in per_video.items() if len(its) >= ident.min_tracks_per_camera]
    name = "multi" if len(big) >= 2 else "single"
    for it in have:
        it["emb"] = it["emb"][name]
    if name == "multi":
        for v in big:
            m = np.mean([it["emb"] for it in per_video[v]], 0)
            for it in per_video[v]:
                e = it["emb"] - m; it["emb"] = e / max(np.linalg.norm(e), 1e-8)
    return name, ident.model.profiles[name]["cutoff"]


def pre_profile(ident, all_tracks, min_frames):
    """DINOv3 model: the same rule as choose_profile, decided from track counts BEFORE embedding (one network pass)."""
    big = sum(sum(len(t["frames"]) >= min_frames for t in tracks.values()) >= ident.min_tracks_per_camera for tracks in all_tracks)
    ident.profile = "multi" if big >= 2 else "single"
    return ident.profile


def link_order_free(items, t_hi, t_lo, names, cohort=None):
    """Order-free naming (mwm3/linking.py): fills it["gid"], it["dist"] (distance to the
    closest other track with the same name), it["possible"] (list of (name, distance) 'possible match' suggestions)."""
    from mwm3.linking import link, as_norm_distance
    have = [it for it in items if it["emb"] is not None]
    for it in items:
        it["gid"], it["dist"], it["closest"], it["possible"] = None, None, None, []
    if not have:
        return items
    order = sorted(range(len(have)), key=lambda i: (names[have[i]["video"]], have[i]["track"]))   # canonical, not upload order
    X = np.stack([have[i]["emb"] for i in order]).astype(np.float32); vid = np.array([have[i]["video"] for i in order])
    D = 1 - X @ X.T if cohort is None else as_norm_distance(X, cohort)
    lab, poss = link(D, vid, t_hi, t_lo, np.arange(len(order)))
    first = {}                                                     # display numbering: by upload order of first sighting
    for r in sorted(range(len(order)), key=lambda r: (have[order[r]]["video"], have[order[r]]["start"])):
        first.setdefault(lab[r], len(first) + 1)
    for r, i in enumerate(order):
        it = have[i]; it["gid"] = first[lab[r]]
        mates = [q for q in range(len(order)) if q != r and lab[q] == lab[r]]
        if mates:
            q = min(mates, key=lambda q: D[r, q]); it["dist"] = float(D[r, q]); it["closest"] = first[lab[q]]
    def part_d(x, y):                                              # per-part evidence: head / upper body / lower body distance
        if X.shape[1] % 3:
            return None
        u, v = X[x].reshape(3, -1), X[y].reshape(3, -1)
        return tuple(round(float(1 - (p @ q) / max(np.linalg.norm(p) * np.linalg.norm(q), 1e-8)), 3) for p, q in zip(u, v))
    for a, b in poss:
        for x, y in ((a, b), (b, a)):
            have[order[x]]["possible"].append((first[lab[y]], float(D[x, y]), part_d(x, y)))
    for r, i in enumerate(order):                                  # evidence for automatic links too
        it = have[i]
        if it["closest"] is not None:
            q = min([q for q in range(len(order)) if q != r and lab[q] == lab[r]], key=lambda q: D[r, q]); it["parts"] = part_d(r, q)
    return items


def part_distances(x, y):
    """head / upper body / lower body distance between two DINOv3 descriptors (3 equal parts), or None."""
    if x.shape[0] % 3:
        return None
    u, v = x.reshape(3, -1), y.reshape(3, -1)
    return tuple(round(float(1 - (p @ q) / max(np.linalg.norm(p) * np.linalg.norm(q), 1e-8)), 3) for p, q in zip(u, v))


def best_match(items, start=0):
    """'Best match' display for TWO videos (what the published scores measure: a ranking, no yes/no cutoff).
    Each person in one video is shown their closest person in the other video. Pairs that are EACH OTHER's closest
    (mutual nearest, mwm3/linking.mutual_nn) share a name and colour; everyone else keeps a name of their own.
    Fills it["gid"], it["best"] = (name of closest in other video, distance, mutual, next-closest distance or None,
    per-part distances), it["dist"] / it["closest"] / it["parts"] for mutual pairs. Nothing is decided by a cutoff."""
    from mwm3.linking import mutual_nn
    have = sorted([it for it in items if it["emb"] is not None], key=lambda it: (it["video"], it["start"]))
    for it in items:
        it["gid"], it["dist"], it["closest"], it["best"] = None, None, None, None
    if not have:
        return items
    X = np.stack([it["emb"] for it in have]).astype(np.float32); vid = np.array([it["video"] for it in have])
    D = 1 - X @ X.T; nn = mutual_nn(D, vid)
    n_gid = start
    for r, it in enumerate(have):                                  # names: video 1 by first sighting, then the rest
        mates = [q for q in range(r) if nn[r, q]]
        if mates:
            it["gid"] = have[mates[0]]["gid"]
        else:
            n_gid += 1; it["gid"] = n_gid
    for r, it in enumerate(have):
        other = np.where(vid != vid[r])[0]
        if not len(other):
            continue
        ds = D[r, other]; o = np.argsort(ds); q = int(other[o[0]])
        nxt = float(ds[o[1]]) if len(o) > 1 else None
        it["best"] = (have[q]["gid"], float(D[r, q]), bool(nn[r, q]), nxt, part_distances(X[r], X[q]))
        if nn[r, q]:
            it["dist"], it["closest"], it["parts"] = float(D[r, q]), have[q]["gid"], it["best"][4]
    return items


def assign_ids(items, threshold, ratio=None):
    """Greedy linking in time order (video by video). Fills it["gid"] and it["dist"].
    ratio (optional): also require best distance <= ratio * second-best distance (the match must clearly beat the
    next candidate; a stranger tends to be about equally far from everyone)."""
    people = []
    for it in sorted(items, key=lambda x: (x["video"], x["start"])):
        it["gid"], it["dist"], it["closest"] = None, None, None
        if it["emb"] is None:
            continue
        best, best_d, second_d = None, None, None
        for g, p in enumerate(people):
            if any(v == it["video"] and s <= it["end"] and it["start"] <= e for v, s, e in p["spans"]):
                continue
            d = float(np.mean([1.0 - float(np.dot(it["emb"], e)) for e in p["embs"]]))
            if best_d is None or d < best_d:
                best, best_d, second_d = g, d, best_d
            elif second_d is None or d < second_d:
                second_d = d
        if best is not None:
            it["closest"] = best + 1
        clear = ratio is None or second_d is None or best_d <= ratio * second_d
        if best is not None and best_d < threshold and clear:
            it["gid"] = best + 1
        else:
            people.append({"embs": [], "spans": []}); it["gid"] = len(people)
        people[it["gid"] - 1]["embs"].append(it["emb"])
        people[it["gid"] - 1]["spans"].append((it["video"], it["start"], it["end"]))
        it["dist"] = best_d
    return items


def draw_video(info, tracks, items, video_index, out_path):
    gid_of = {it["track"]: it["gid"] for it in items if it["video"] == video_index}
    tag_of = {it["track"]: it.get("tag") for it in items if it["video"] == video_index}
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
                lab = "too short" if g is None else f"Person {g}"; fs = max(0.9, frame.shape[0] / 900)
                ty = max(int(30 * fs), y1 - 10)
                if tag_of.get(tid):                                    # best-match mode: second line under the name
                    ty = max(int(70 * fs), ty)
                    cv2.putText(frame, tag_of[tid], (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * fs, color, max(2, int(2 * fs)))
                    ty -= int(40 * fs)
                H = frame.shape[0]
                if not tag_of.get(tid) and y1 - 10 < int(80 * fs):    # no room above the box (or under the player's label): write inside at the bottom
                    ty = min(y2, H) - int(20 * fs)
                tx = max(int(10 * fs), x1)
                cv2.putText(frame, lab, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), max(2, int(2 * fs)) + 4)   # dark outline
                cv2.putText(frame, lab, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, color, max(2, int(2 * fs)))
            writer.write(frame)
            k += 1
        i += 1
    cap.release()
    if writer is not None:
        writer.release()
    return to_browser_mp4(out_path)


def gallery(all_tracks, items, infos, out_path, per_track=4):
    """One row per person (global ID): a few crops from each of their tracks, labelled 'clip N'."""
    rows = []
    for g in sorted({it["gid"] for it in items if it["gid"] is not None}):
        tiles = []
        for it in [x for x in items if x["gid"] == g]:
            t = all_tracks[it["video"]][it["track"]]
            sel = np.linspace(0, len(t["crops"]) - 1, per_track).astype(int)
            cr = [cv2.resize(np.ascontiguousarray(t["crops"][j][..., ::-1]), (64, 128), interpolation=cv2.INTER_AREA) for j in sel]
            strip = np.hstack([mosaic_head(c.copy(), 0, 0, 64, 128) for c in cr])            # blur sized to the shown crop
            strip = cv2.copyMakeBorder(strip, 18, 0, 0, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            where = f"pair {it['video'] // 2 + 1}, {'first' if it['video'] % 2 == 0 else 'second'} video" if PAIR_LABELS else f"clip {it['video'] + 1}"
            cv2.putText(strip, where, (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            tiles.append(strip)
        row = np.hstack(tiles)
        label = np.full((row.shape[0], 90, 3), 255, np.uint8)
        cv2.putText(label, f"Person {g}", (4, row.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[(g - 1) % len(COLORS)][::-1], 2)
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


PAIR_LABELS = False    # gallery says 'pair 1, first video' instead of 'clip 1' (set by run() in best-match mode)
SAFE_T_HI, SAFE_T_LO = 0.32, 0.78     # chosen on practice data (MEVID-style descriptor, cosine, order-free)


def run(video_paths, checkpoint, out_dir="outputs", threshold=None, detector="yolo", min_frames=16, mosaic=True, rule="greedy"):
    """rule = 'greedy' (original: upload order, one cutoff), 'best' (videos compared in upload pairs, 1 with 2 and 3
    with 4: closest person in the other video of the pair, no cutoff) or 'safe' (MEVID-style descriptor, order-free
    linking; auto-link only when very sure, 'possible match' suggestions up to SAFE_T_LO)."""
    global FACE_MOSAIC, PAIR_LABELS
    FACE_MOSAIC = mosaic
    PAIR_LABELS = rule == "best"
    os.makedirs(out_dir, exist_ok=True)
    ident = Identifier(checkpoint)
    all_tracks, infos = [], []
    for p in video_paths:
        print("tracking", p, flush=True)
        tracks, info = track_video(p, detector, crop_hw=ident.crop_hw)
        all_tracks.append(tracks); infos.append(info)
    best = rule == "best" and ident.dv3 is not None and len(video_paths) >= 2
    safe = rule == "safe" and ident.dv3 is not None
    if best:
        ident.profile = "multi"                                    # = e73 descriptor M, chosen on practice (no per-video mean)
        print("DINOv3 model: best-match display (MEVID-style descriptor, closest person in the other video)", flush=True)
    elif safe:
        ident.profile = "multi"                                    # = e73 descriptor M (no per-video mean)
        print("DINOv3 model: safe naming rule (MEVID-style descriptor, order-free linking)", flush=True)
    elif ident.dv3 is not None:
        print(f"DINOv3 model: {pre_profile(ident, all_tracks, min_frames)} profile", flush=True)
    print("identifying", sum(len(t) for t in all_tracks), "tracks on", ident.device, flush=True)
    items = embed_tracks(ident, all_tracks, min_frames)
    if best:
        profile, thr = "multi (best match)", None
        n = 0                                                      # videos are compared in upload pairs: 1 with 2, 3 with 4
        for v0 in range(0, len(video_paths), 2):
            sub = [it for it in items if it["video"] in (v0, v0 + 1)]
            best_match(sub, n); n = max([n] + [it["gid"] for it in sub if it["gid"] is not None])
    elif safe:
        profile, thr = "multi (safe rule)", SAFE_T_HI
        names = [os.path.basename(i["path"]) for i in infos]
        items = link_order_free(items, SAFE_T_HI, SAFE_T_LO, names)
    else:
        profile, auto_thr = choose_profile(ident, items)
        thr = auto_thr if threshold is None else threshold
        if profile:
            print(f"auto mode chose the {profile}-camera profile (cutoff {auto_thr:.2f})", flush=True)
        items = assign_ids(items, thr)
    outs = []
    for v, (tracks, info) in enumerate(zip(all_tracks, infos)):
        name = os.path.splitext(os.path.basename(info["path"]))[0]
        outs.append(draw_video(info, tracks, items, v, os.path.join(out_dir, f"{name}_ids.mp4")))
    gal = gallery(all_tracks, items, infos, os.path.join(out_dir, "id_gallery.jpg"))
    table = [dict(video=os.path.basename(infos[it["video"]]["path"]), track=it["track"], frames=it["n"], global_id=it["gid"],
                  closest_earlier_id=it.get("closest"), distance_to_match=None if it["dist"] is None else round(it["dist"], 4),
                  possible=[(int(g), round(d, 4), pd) for g, d, pd in it.get("possible", [])], parts=it.get("parts"),
                  best=None if it.get("best") is None else dict(name=int(it["best"][0]), distance=round(it["best"][1], 4), mutual=it["best"][2],
                                                               next_distance=None if it["best"][3] is None else round(it["best"][3], 4), parts=it["best"][4]))
             for it in sorted(items, key=lambda x: (x["video"], x["start"]))]
    json.dump(dict(threshold=thr, t_lo=SAFE_T_LO if safe else None, rule="best" if best else ("safe" if safe else "greedy"), model=ident.name, profile=profile, tracks=table),
              open(os.path.join(out_dir, "tracks.json"), "w"), indent=2)
    return outs + ([gal] if gal else []), table
