"""Loads a trained model from a checkpoint folder and turns a person's keypoints into
an identity vector.

    from reid import ReID
    reid = ReID("checkpoints")
    e1 = reid.embed(kp_track_1)          # kp: [L, 17, 3], box-relative, about 15 fps
    e2 = reid.embed(kp_track_2)
    reid.distance(e1, e2), reid.same_person(e1, e2)
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .features import featurize
from .model import ContextEnc, embed_windows


class ReID:
    def __init__(self, checkpoint_dir="checkpoints", device=None):
        self.cfg = json.load(open(os.path.join(checkpoint_dir, "config.json")))
        c = self.cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ctx = ContextEnc(2 * c["ZD"], c["SD_IN"], c["AD_IN"], c["H"]).to(self.device)
        weights = torch.load(os.path.join(checkpoint_dir, "context_encoder.pt"), map_location=self.device)
        self.ctx.load_state_dict(weights)
        self.ctx.eval()
        st = np.load(os.path.join(checkpoint_dir, "norm_stats.npz"))
        self.S_MU, self.S_SD, self.A_MU, self.A_SD = st["S_MU"], st["S_SD"], st["A_MU"], st["A_SD"]
        self.threshold = float(c["threshold"])
        self.min_frames = int(c["MIN_FRAMES"])
        self.fps = float(c["TRAIN_FPS"])

    def embed(self, kp):
        """Keypoints of one track [L,17,3] -> unit-length identity vector [ZD]."""
        s, a = featurize(kp)
        x = np.concatenate([(s - self.S_MU) / self.S_SD, (a - self.A_MU) / self.A_SD], 1)
        x = torch.tensor(x.astype(np.float32), device=self.device)
        e = embed_windows(self.ctx, x, self.cfg["LC"], self.cfg["STRIDE"], take=self.cfg["ZD"])
        return F.normalize(e, dim=0).cpu().numpy()

    @staticmethod
    def distance(e1, e2):
        """Cosine distance between two vectors from embed(). 0 = identical."""
        return float(1.0 - np.dot(e1, e2))

    def same_person(self, e1, e2, threshold=None):
        t = self.threshold if threshold is None else threshold
        return self.distance(e1, e2) < t
