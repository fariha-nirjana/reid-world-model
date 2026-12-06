"""Counterfactual part removal (the older DINO version of the model; the current model is in dv3.py). Label-free person identification that is blind to clothes.

Idea in one line: dress every person in someone else's clothes and background (label-free edits), watch which
feature directions move, and remove exactly those directions, separately for each body part.

Pipeline for a clip of person crops (8 frames, 128x64, about 1 s):
1. DINO ViT-S/8 (self-supervised, frozen) reads 4 frames -> CLS token + 16x8 patch tokens per frame.
2. Pixel silhouette: soft 2-means on the patch tokens, seeded by the crop centre (person) vs edges (background).
3. Body-part tokens: silhouette-weighted mean of the patches in three height bands (head 0-19%, upper body
   19-50%, lower body 50-100%), plus the CLS token. Averaged over the 4 frames. -> 4 part vectors (384 each).
4. Per part: L2-normalise, subtract the unlabelled training mean, project out the "nuisance subspace" of that
   part, L2-normalise. Concatenate the 4 parts -> identity vector (1536-d), L2-normalised.

Learning (fit_nulling): the nuisance subspace of each part is learned from unlabelled training clips. Each clip is
edited (another person's outfit colours and garment pixels inside this person's silhouette, another clip's
background; head and body shape kept, same frames so pose is identical). The feature change D = f(x) - f(edit(x))
is caused ONLY by clothes and background. The subspace is the smallest set of top principal directions of D
that holds a fixed share (default 50%) of its energy. Removing it is the exact minimiser of the invariance
objective  min_P E||P D||^2  over projections that keep all other directions. No labels are used anywhere.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import ViT, dino_state_dict, _seed_masks, _bands, _stats, APP_IDX, GRID, IMG_H, IMG_W

PART_NAMES = ["cls", "head", "upper", "lower"]
BANDS = [(0, 3), (3, 8), (8, 16)]          # patch rows (of 16) for head, upper body, lower body


def silhouette(tokens, iters=4, temp=0.05):
    """tokens [N,1+P,d] -> soft person mask over patches [N,16,8] (no labels)."""
    f = F.normalize(tokens[:, 1:].float(), dim=-1)
    fg, bg = _seed_masks(tokens.device)
    wf, wb = fg.expand(len(f), -1), bg.expand(len(f), -1)
    for _ in range(iters):
        cf = F.normalize((wf.unsqueeze(-1) * f).sum(1), dim=-1)
        cb = F.normalize((wb.unsqueeze(-1) * f).sum(1), dim=-1)
        p = torch.sigmoid(((f @ cf.unsqueeze(-1)) - (f @ cb.unsqueeze(-1))).squeeze(-1) / temp)
        wf, wb = p, 1 - p
    return p.view(-1, *GRID)


def part_tokens(tokens, mask):
    """tokens [N,1+P,d], mask [N,16,8] -> [N,4,d]: CLS, head, upper, lower (silhouette-weighted band means)."""
    p = tokens[:, 1:].float()
    rows = torch.arange(GRID[0], device=tokens.device).view(GRID[0], 1).expand(*GRID)
    out = [tokens[:, 0].float()]
    for lo, hi in BANDS:
        w = (mask * ((rows >= lo) & (rows < hi)).float()).flatten(1).unsqueeze(-1)
        out.append((p * w).sum(1) / w.sum(1).clamp(min=1e-6))
    return torch.stack(out, 1)


class MWM3(nn.Module):
    def __init__(self, dino_sd=None, d=384):
        super().__init__()
        self.vit = ViT()
        if dino_sd is not None:
            self.vit.load_dino(dino_sd)
        for q in self.vit.parameters():
            q.requires_grad = False
        self.register_buffer("mu", torch.zeros(4, d))                    # per-part unlabelled mean
        self.register_buffer("proj", torch.eye(d).repeat(4, 1, 1))       # per-part nulling projector
        self.meta = {}

    @torch.no_grad()
    def parts(self, x):
        """x [B,T,3,H,W] in [0,1] (T=8 frames) -> raw part vectors [B,4,384], averaged over the 4 appearance frames."""
        B = x.shape[0]
        xa = x[:, APP_IDX].flatten(0, 1)
        t, _ = self.vit(xa, n_frozen=len(self.vit.blocks))
        return part_tokens(t, silhouette(t)).view(B, len(APP_IDX), 4, -1).mean(1)

    @torch.no_grad()
    def readout(self, parts):
        """raw part vectors [B,4,384] -> identity vector [B,1536]."""
        z = F.normalize(parts.float(), dim=-1) - self.mu
        z = F.normalize(torch.einsum("bpd,pde->bpe", z, self.proj), dim=-1)
        return F.normalize(z.flatten(1), dim=-1)

    @torch.no_grad()
    def forward(self, x, info=None):
        return self.readout(self.parts(x))


def counterfactual_edit(x, mask, gen=None, p_tex=0.5, mode="all"):
    """Label-free intervention used to LEARN the nulling (never at test time).
    x [B,F,3,H,W] in [0,1] (the appearance frames of B clips, in random order), mask [B,F,16,8] silhouettes.
    Clip i gets the outfit of clip i-1 (colour statistics of upper and lower body, and with prob p_tex the actual
    garment pixels where both silhouettes overlap, frame by frame) and its blurred background, person removed.
    Head, silhouette (body shape) and pose are kept. mode: all | clothes | bg."""
    B, Fn = x.shape[:2]
    m = F.interpolate(mask.float().flatten(0, 1).unsqueeze(1), size=(IMG_H, IMG_W), mode="bilinear",
                      align_corners=False).view(B, Fn, 1, IMG_H, IMG_W)
    pf = torch.roll(torch.arange(B, device=x.device), 1)
    up, lo = _bands(x.device)
    y = x
    do_tex = torch.rand(B, generator=gen, device=x.device if gen is None else gen.device).to(x.device) < p_tex
    for band in ((up, lo) if mode != "bg" else ()):
        w = m * band
        mu, sd, _ = _stats(x, w)
        y = y + w * (((x - mu) * (sd[pf] / sd).clamp(0.5, 2.0) + mu[pf]) - y)
        ov = w * m[pf]
        y = torch.where(do_tex.view(B, 1, 1, 1, 1), y + ov * (x[pf] - y), y)
    if mode == "clothes":
        return y.clamp(0, 1)
    xb, mb = x[pf], m[pf]
    bmu, _, _ = _stats(xb, 1 - mb)
    bg = F.interpolate(F.avg_pool2d((xb * (1 - mb) + bmu * mb).flatten(0, 1), 4), size=(IMG_H, IMG_W),
                       mode="bilinear", align_corners=False).view_as(x)
    return (m * y + (1 - m) * bg).clamp(0, 1)


@torch.no_grad()
def parts_and_edit(model, x, gen=None, mode="all"):
    """x [B,T,3,H,W] clips (B in random order) -> raw part vectors of the clips and of their edits, [B,4,384] each."""
    B = x.shape[0]
    xa = x[:, APP_IDX]
    t, _ = model.vit(xa.flatten(0, 1), n_frozen=len(model.vit.blocks))
    sil = silhouette(t)
    po = part_tokens(t, sil).view(B, len(APP_IDX), 4, -1).mean(1)
    xe = counterfactual_edit(xa, sil.view(B, len(APP_IDX), *GRID), gen, mode=mode)
    te, _ = model.vit(xe.flatten(0, 1), n_frozen=len(model.vit.blocks))
    pe = part_tokens(te, sil).view(B, len(APP_IDX), 4, -1).mean(1)      # same silhouette: the body did not change
    return po, pe


def fit_nulling(parts_orig, parts_edit, energy=0.5):
    """Learn the per-part nuisance subspaces from unlabelled clips and their counterfactual edits.
    parts_orig, parts_edit: [N,4,384] raw part vectors of the same clips before / after the edit
    (parts_edit may stack several edit draws: [M*N,4,384] with parts_orig tiled to match).
    Returns mu [4,384], proj [4,384,384], ranks [4]."""
    nz = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True).clip(1e-8)
    mus, projs, ranks = [], [], []
    for k in range(parts_orig.shape[1]):
        fo, fe = nz(parts_orig[:, k]), nz(parts_edit[:, k])
        D = fo - fe
        w, U = np.linalg.eigh(D.T @ D / len(D))
        w, U = w[::-1], U[:, ::-1]
        r = int(np.searchsorted(np.cumsum(w) / w.sum(), energy) + 1)
        mus.append(fo.mean(0)); projs.append(np.eye(len(w)) - U[:, :r] @ U[:, :r].T); ranks.append(r)
    return np.stack(mus).astype(np.float32), np.stack(projs).astype(np.float32), ranks


def build(ckpt=None, dino_sd=None):
    m = MWM3(dino_sd if dino_sd is not None else dino_state_dict())
    if ckpt is not None:
        m.mu.copy_(torch.as_tensor(ckpt["mu"]).float()); m.proj.copy_(torch.as_tensor(ckpt["proj"]).float())
        m.meta = ckpt.get("meta", {})
    return m.eval()
