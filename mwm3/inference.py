"""Load a checkpoint (learned per-part removal directions) and turn person tracks (crops over time) into identity vectors."""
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
        self.dv3 = None; self.crop_hw = (IMG_H, IMG_W); self.profile = None
        if "profiles" in ck and "dinov3_l16" in ck["profiles"]["single"]:   # current model: DINOv3-L image reader (mwm3/dv3.py)
            from .dv3 import DV3Model
            self.dv3 = self.model = DV3Model(ck, self.device); self.auto = True; self.dual = False; self.crop_hw = (256, 128)
            self.threshold = float(ck.get("threshold", 0.5))
            self.min_tracks_per_camera = int(ck.get("meta", {}).get("min_tracks_per_camera", 50))
            self.name = ck.get("meta", {}).get("name", "mwm3_dv3")
            return
        self.dual = "dinov2_b14" in ck or "profiles" in ck   # older checkpoints (not included)
        self.auto = "profiles" in ck                          # AUTO MODE: one vector per profile; the pipeline picks
        if self.dual:
            from .dual import build_dual
            self.model = build_dual(ck, self.device)
        else:
            self.model = build(ck).to(self.device).eval()
        self.threshold = float(ck.get("threshold", 0.5))
        self.min_tracks_per_camera = int(ck.get("meta", {}).get("min_tracks_per_camera", 50))
        self.name = ck.get("meta", {}).get("name", "mwm3")

    @staticmethod
    def crop(frame_bgr, box, hw=(IMG_H, IMG_W)):
        """Frame (BGR) + box (x1,y1,x2,y2) -> (RGB crop hw uint8 (128x64 old models, 256x128 DINOv3), (w, h) of the box)."""
        H, W = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 < 4 or y2 - y1 < 8:
            return None, None
        c = cv2.resize(frame_bgr[y1:y2, x1:x2], (hw[1], hw[0]), interpolation=cv2.INTER_AREA)[..., ::-1]
        return np.ascontiguousarray(c), (x2 - x1, y2 - y1)

    def clips(self, crops, whs):
        """All clips of a track: non-overlapping chunks of 16 frames, read at frame phase 0 only.
        Same reading as in our test runs."""
        n = len(crops)
        if n < NF:                                        # short track: repeat the last frame
            idx_sets = [[min(k, n - 1) for k in range(NF)]]
        else:
            span = FSTEP * (NF - 1)
            starts = list(range(0, max(1, n - span), CHUNK)) or [0]
            idx_sets = [[min(s + FSTEP * k, n - 1) for k in range(NF)] for s in starts]
        x = np.stack([np.stack([crops[i] for i in idx]) for idx in idx_sets])
        wh = np.stack([np.array([whs[i] for i in idx], np.float32) for idx in idx_sets])
        return x, wh

    @torch.no_grad()
    def embed(self, crops, whs, batch=32):
        """crops: list of RGB uint8 [128,64,3] over time (~15 fps); whs: list of (w, h). -> unit vector."""
        x, wh = self.clips(crops, whs)
        if self.dv3 is not None:                              # profile is chosen by the pipeline before embedding
            assert self.profile in self.dv3.profiles, "set Identifier.profile ('single' or 'multi') first"
            z = torch.cat([self.dv3.clip_parts(x[i:i + 8], self.profile) for i in range(0, len(x), 8)])
            return self.dv3.track_vector(z, self.profile)
        out = []
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch]).to(self.device).permute(0, 1, 4, 2, 3).float() / 255
            if self.auto:
                out.append(self.model.clip_vectors_profiles(xb)); continue
            out.append(self.model.clip_vectors(xb) if self.dual else [self.model(xb).float()])
        if self.auto:                                         # {profile: identity vector}
            return {name: self.model.join([torch.cat([o[name][k] for o in out]).mean(0)[None] for k in range(len(out[0][name]))])[0].cpu().numpy()
                    for name in out[0]}
        means = [torch.cat([o[k] for o in out]).mean(0) for k in range(len(out[0]))]
        if self.dual:
            return self.model.join([m[None] for m in means])[0].cpu().numpy()
        return F.normalize(means[0], dim=0).cpu().numpy()

    @staticmethod
    def distance(a, b):
        return float(1.0 - np.dot(a, b))
