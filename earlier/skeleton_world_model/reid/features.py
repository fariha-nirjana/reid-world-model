"""Turns pose keypoints into the features the model reads.

Input: keypoints for one person, shape [L, 17, 3] = (x, y, confidence) per joint,
COCO-17 order (the format YOLO pose models output).

Output: body state [L, 85] and action [L, 6] for every frame.

Everything here is causal: the features at frame t only use frames up to t+1
(the action at frame t is the movement from t to t+1).
"""
import warnings

import numpy as np

CONF_T = 0.3  # joints below this confidence count as missing


def movavg_causal(x, w):
    """Trailing moving average: row t is the mean of rows t-w+1 .. t."""
    if w <= 1:
        return x
    xp = np.pad(x, ((w - 1, 0), (0, 0)), mode="edge")
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), xp]), 0)
    return (c[w:] - c[:-w]) / w


def medfilt_causal(x, w=9):
    """Trailing median: value t is the median of t-w+1 .. t."""
    xp = np.pad(x, (w - 1, 0), mode="edge")
    return np.array([np.median(xp[i:i + w]) for i in range(len(x))])


def _fill_joints(xy, valid):
    """A missing joint keeps its last confident position. Frames before a joint is
    first seen use its first confident position. Joints never seen stay NaN."""
    L = len(xy)
    for j in range(xy.shape[1]):
        v = valid[:, j]
        if not v.any():
            xy[:, j] = np.nan
            continue
        idx = np.maximum.accumulate(np.where(v, np.arange(L), -1))
        idx[idx < 0] = int(np.argmax(v))
        xy[:, j] = xy[idx, j]
    return xy


def featurize(kp):
    """Keypoints [L,17,3] -> (state [L,85], action [L,6]).

    State: joint positions relative to the hips and divided by torso length (34),
    joint velocities (34), joint confidences (17).
    Action: how the body moves as a whole: hip displacement to the next frame in
    torso units (x, y) and the change in body size (walking toward or away from
    the camera), each smoothed over the last 5 and the last 15 frames.
    """
    kp = np.asarray(kp, dtype=np.float64)
    L = len(kp)
    if L < 2:
        raise ValueError("need at least 2 frames")
    xy = kp[..., :2].copy()
    cf = kp[..., 2]
    xy = _fill_joints(xy, cf >= CONF_T)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        hip = np.nanmean(xy[:, [11, 12]], 1)
        sh = np.nanmean(xy[:, [5, 6]], 1)
        root = np.where(np.isnan(hip), np.nanmean(xy, 1), hip)
        root = np.nan_to_num(root, nan=0.0)
        torso = np.linalg.norm(sh - hip, axis=1)
        span = np.nanmax(xy[..., 1], 1) - np.nanmin(xy[..., 1], 1)
        torso = np.where(np.isfinite(torso) & (torso > 1e-3), torso, span / 3)
        fill = np.nanmedian(torso) if np.isfinite(torso).any() else 1.0
    torso = np.nan_to_num(torso, nan=fill)
    scale = np.maximum(medfilt_causal(torso, 9), 1e-3)
    xy = np.where(np.isnan(xy), root[:, None, :], xy)
    pose = (xy - root[:, None]) / scale[:, None, None]
    vel = np.diff(pose, axis=0, prepend=pose[:1])
    state = np.concatenate([pose.reshape(L, -1), vel.reshape(L, -1), cf], 1)
    raw = np.zeros((L, 3))
    raw[:-1, :2] = np.diff(root, axis=0) / scale[:-1, None]
    raw[:-1, 2] = np.diff(np.log(scale))
    act = np.concatenate([movavg_causal(raw, 5), movavg_causal(raw, 15)], 1)
    return state.astype(np.float32), act.astype(np.float32)


def to_box_coords(kp, boxes_xyxy):
    """Full-frame keypoints [L,17,3] -> coordinates relative to each frame's person box [L,4].
    The model was trained on person crops (CCVID), so it expects box-relative coordinates."""
    kp = np.array(kp, dtype=np.float32, copy=True)
    b = np.asarray(boxes_xyxy, dtype=np.float32)
    kp[..., 0] -= b[:, None, 0]
    kp[..., 1] -= b[:, None, 1]
    return kp


def resample_indices(n_frames, src_fps, dst_fps):
    """Frame indices that bring a src_fps sequence down to about dst_fps."""
    if src_fps <= dst_fps:
        return np.arange(n_frames)
    idx = np.round(np.arange(0, n_frames, src_fps / dst_fps)).astype(int)
    return np.unique(np.clip(idx, 0, n_frames - 1))
