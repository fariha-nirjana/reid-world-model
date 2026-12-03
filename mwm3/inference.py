"""Load an MWM-v3 checkpoint (learned per-part nulling) and turn person tracks (crops over time) into identity vectors."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .core import IMG_H, IMG_W, NF
from .model import build

CHUNK = 16      # frames per chunk at ~15 fps, as in training
FSTEP = 2       # a clip = every 2nd frame of a chunk (8 frames, about 1 s)


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Identifier:
    def __init__(self, ckpt_path, device=None):
        self.device = device or pick_device()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model = build(ck).to(self.device).eval()
        self.threshold = float(ck.get("threshold", 0.5))
        self.name = ck.get("meta", {}).get("name", "mwm3")

    @staticmethod
    def crop(frame_bgr, box):
        """Frame (BGR) + box (x1,y1,x2,y2) -> (RGB crop 128x64 uint8, (w, h) of the original box)."""
        H, W = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 < 4 or y2 - y1 < 8:
            return None, None
        c = cv2.resize(frame_bgr[y1:y2, x1:x2], (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)[..., ::-1]
        return np.ascontiguousarray(c), (x2 - x1, y2 - y1)

    def clips(self, crops, whs):
        """All clips of a track: chunks of 16 frames (step 8), each read at both frame phases."""
        n = len(crops)
        if n < NF:                                        # short track: repeat the last frame
            idx_sets = [[min(k, n - 1) for k in range(NF)]]
        else:
            span = FSTEP * (NF - 1)
            starts = list(range(0, max(1, n - span), CHUNK // 2)) or [0]
            idx_sets = []
            for s in starts:
                for ph in (0, 1):
                    idx = [min(s + ph + FSTEP * k, n - 1) for k in range(NF)]
                    idx_sets.append(idx)
        x = np.stack([np.stack([crops[i] for i in idx]) for idx in idx_sets])
        wh = np.stack([np.array([whs[i] for i in idx], np.float32) for idx in idx_sets])
        return x, wh

    @torch.no_grad()
    def embed(self, crops, whs, batch=32):
        """crops: list of RGB uint8 [128,64,3] over time (~15 fps); whs: list of (w, h). -> unit vector."""
        x, wh = self.clips(crops, whs)
        out = []
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch]).to(self.device).permute(0, 1, 4, 2, 3).float() / 255
            out.append(self.model(xb).float())
        e = torch.cat(out).mean(0)
        return F.normalize(e, dim=0).cpu().numpy()

    @staticmethod
    def distance(a, b):
        return float(1.0 - np.dot(a, b))
