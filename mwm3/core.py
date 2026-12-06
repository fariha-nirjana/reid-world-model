"""Shared building blocks: the frozen DINO ViT-S/8 network, the label-free person silhouette and the
clothes/background swap helpers. No identity labels are used anywhere in here.

This file also still holds parts of our earlier trained version (motion network, losses). The model only uses
ViT, dino_state_dict, the silhouette seeds and the colour-band helpers (see model.py).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMG_H, IMG_W = 128, 64
NF = 8                      # frames per clip (every 2nd frame of a 16-frame chunk, about 1 s at 15 fps)
APP_IDX = [0, 2, 4, 6]      # frames the appearance path reads
PATCH = 8
GRID = (IMG_H // PATCH, IMG_W // PATCH)   # 16 x 8 patches
DINO_URL = "https://dl.fbaipublicfiles.com/dino/dino_deitsmall8_pretrain/dino_deitsmall8_pretrain.pth"
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------------------------- ViT (DINO)
class Attention(nn.Module):
    def __init__(s, d, heads):
        super().__init__()
        s.h = heads
        s.qkv = nn.Linear(d, 3 * d)
        s.proj = nn.Linear(d, d)

    def forward(s, x, ret_attn=False):
        B, N, C = x.shape
        q, k, v = s.qkv(x).reshape(B, N, 3, s.h, C // s.h).permute(2, 0, 3, 1, 4)
        if ret_attn:
            a = ((q * (C // s.h) ** -0.5) @ k.transpose(-2, -1)).softmax(-1)
            o = a @ v
        else:
            a, o = None, F.scaled_dot_product_attention(q, k, v)
        return s.proj(o.transpose(1, 2).reshape(B, N, C)), a


class Mlp(nn.Module):
    def __init__(s, d, hidden):
        super().__init__()
        s.fc1, s.act, s.fc2 = nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d)

    def forward(s, x):
        return s.fc2(s.act(s.fc1(x)))


class Block(nn.Module):
    def __init__(s, d, heads):
        super().__init__()
        s.norm1, s.attn = nn.LayerNorm(d, eps=1e-6), Attention(d, heads)
        s.norm2, s.mlp = nn.LayerNorm(d, eps=1e-6), Mlp(d, 4 * d)

    def forward(s, x, ret_attn=False):
        y, a = s.attn(s.norm1(x), ret_attn)
        x = x + y
        return x + s.mlp(s.norm2(x)), a


class PatchEmbed(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.proj = nn.Conv2d(3, d, PATCH, PATCH)

    def forward(s, x):
        return s.proj(x).flatten(2).transpose(1, 2)


class ViT(nn.Module):
    """ViT-S/8 with DINO's parameter names, fixed to 128x64 input (16x8 patches)."""

    def __init__(s, d=384, depth=12, heads=6):
        super().__init__()
        s.patch_embed = PatchEmbed(d)
        s.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        s.pos_embed = nn.Parameter(torch.zeros(1, 1 + GRID[0] * GRID[1], d))
        s.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        s.norm = nn.LayerNorm(d, eps=1e-6)
        s.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1))
        s.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1))

    def load_dino(s, sd):
        pe = sd["pos_embed"]
        n = int(math.sqrt(pe.shape[1] - 1))
        grid = pe[:, 1:].reshape(1, n, n, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=GRID, mode="bicubic", align_corners=False).permute(0, 2, 3, 1).reshape(1, -1, pe.shape[-1])
        sd = dict(sd, pos_embed=torch.cat([pe[:, :1], grid], 1))
        missing, unexpected = s.load_state_dict(sd, strict=False)
        assert not unexpected and set(missing) <= {"mean", "std"}, (missing, unexpected)

    def forward(s, x, n_frozen=0, ret_attn=False):
        """x: [N,3,H,W] in [0,1]. Blocks before n_frozen run without gradients. Returns normed tokens
        [N,1+P,d] and, if ret_attn, the last block's attention [N,heads,1+P,1+P]."""
        x = (x - s.mean) / s.std
        with torch.set_grad_enabled(torch.is_grad_enabled() and n_frozen == 0):
            t = s.patch_embed(x)
            t = torch.cat([s.cls_token.expand(len(t), -1, -1), t], 1) + s.pos_embed
        a = None
        for i, b in enumerate(s.blocks):
            if i == n_frozen:
                t = t.detach() if n_frozen > 0 else t
            last = i == len(s.blocks) - 1
            with torch.set_grad_enabled(torch.is_grad_enabled() and i >= n_frozen):
                t, a = b(t, ret_attn and last)
        return s.norm(t), a


def dino_state_dict(cache_dir=None):
    return torch.hub.load_state_dict_from_url(DINO_URL, map_location="cpu", model_dir=cache_dir, progress=False)


# ----------------------------------------------------------------------------------------------- motion path
def _cbr(i, o, k, st):
    return nn.Sequential(nn.Conv2d(i, o, k, st, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class MotionNet(nn.Module):
    """Grey-level frame difference [N,1,H,W] -> motion feature [N,D]. Trained from scratch."""

    def __init__(s, D):
        super().__init__()
        s.net = nn.Sequential(_cbr(1, 32, 5, 2), _cbr(32, 64, 3, 2), _cbr(64, 64, 3, 1), _cbr(64, 128, 3, 2),
                              _cbr(128, 128, 3, 1), _cbr(128, 256, 3, 2), _cbr(256, 256, 3, 1))
        s.out = nn.Linear(512, D)

    def forward(s, d):
        f = s.net(d)
        return s.out(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1))


def grey(x):
    return (0.299 * x[:, :, 0] + 0.587 * x[:, :, 1] + 0.114 * x[:, :, 2])


def motion_input(x):
    """x [B,T,3,H,W] in [0,1] -> per-clip normalised grey differences [B,T-1,H,W]: colour-blind and
    contrast-blind (dividing by the clip's own difference energy)."""
    g = grey(x)
    d = g[:, 1:] - g[:, :-1]
    return d / (d.flatten(1).std(1).view(-1, 1, 1, 1) + 1e-3)


# ----------------------------------------------------------------------------------------------- the model
class MWM2(nn.Module):
    def __init__(s, n_train_blocks=4, D=256, out=128, use_app=True, use_motion=True, use_info=True, dino_sd=None):
        super().__init__()
        assert use_app or use_motion
        s.cfg = dict(n_train_blocks=n_train_blocks, D=D, out=out, use_app=use_app, use_motion=use_motion, use_info=use_info)
        s.use_app, s.use_motion, s.use_info = use_app, use_motion, use_info
        s.n_frozen = 12 - n_train_blocks
        if use_app:
            s.vit = ViT()
            if dino_sd is not None:
                s.vit.load_dino(dino_sd)
            s.app_in = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, D))
        if use_motion:
            s.motion = MotionNet(D)
        s.info = nn.Linear(4, D)
        s.tpos = nn.Parameter(torch.zeros(1, NF, D))
        s.ttype = nn.Parameter(torch.zeros(2, D))
        s.id_tok = nn.Parameter(torch.zeros(1, 1, D))
        nn.init.trunc_normal_(s.tpos, std=0.02); nn.init.trunc_normal_(s.ttype, std=0.02); nn.init.trunc_normal_(s.id_tok, std=0.02)
        layer = nn.TransformerEncoderLayer(D, 4, 2 * D, dropout=0.1, batch_first=True, norm_first=True)
        s.temporal = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        s.norm = nn.LayerNorm(D)
        s.head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, out))

    def app_feats(s, xa):
        t, _ = s.vit(xa, n_frozen=s.n_frozen)
        return torch.cat([t[:, 0], t[:, 1:].mean(1)], 1)

    def forward(s, x, info, raw=False):
        """x [B,T,3,H,W] in [0,1], info [B,T,4] -> (h identity vector [B,D], z projection [B,out]).
        raw=True: frozen-DINO reference (mean appearance feature, no training involved)."""
        B = x.shape[0]
        toks = []
        ie = s.info(info) if s.use_info else 0
        if s.use_app:
            xa = x[:, APP_IDX]
            f = s.app_feats(xa.flatten(0, 1)).view(B, len(APP_IDX), -1)
            if raw:
                return F.normalize(f.mean(1), dim=-1), None
            a = s.app_in(f) + s.tpos[:, APP_IDX] + s.ttype[0]
            toks.append(a + (ie[:, APP_IDX] if s.use_info else 0))
        if s.use_motion:
            d = motion_input(x)
            m = s.motion(d.flatten(0, 1).unsqueeze(1)).view(B, NF - 1, -1) + s.tpos[:, :NF - 1] + s.ttype[1]
            toks.append(m + (ie[:, :NF - 1] if s.use_info else 0))
        seq = torch.cat([s.id_tok.expand(B, -1, -1)] + toks, 1)
        h = s.norm(s.temporal(seq)[:, 0])
        return h, s.head(h)


def frame_info(wh):
    """wh [B,T,2] original crop (w, h) -> [B,T,4]: relative log-height (centred per clip, so the absolute
    size cannot reveal the camera), log aspect, and their per-frame changes."""
    lh = torch.log(wh[..., 1].clamp(min=1))
    ar = torch.log(wh[..., 0].clamp(min=1) / wh[..., 1].clamp(min=1))
    dlh = torch.cat([torch.zeros_like(lh[:, :1]), lh[:, 1:] - lh[:, :-1]], 1)
    dar = torch.cat([torch.zeros_like(ar[:, :1]), ar[:, 1:] - ar[:, :-1]], 1)
    return torch.stack([lh - lh.mean(1, keepdim=True), ar, dlh * 10, dar * 10], -1)


# ----------------------------------------------------------------------------------------------- pixel silhouette
def _seed_masks(device):
    gy, gx = torch.meshgrid(torch.arange(GRID[0], device=device), torch.arange(GRID[1], device=device), indexing="ij")
    fg = ((gx >= 3) & (gx <= 4) & (gy >= 2) & (gy <= GRID[0] - 3)).float().flatten()      # centre column of the crop
    bg = ((gx == 0) | (gx == GRID[1] - 1)).float().flatten()                               # left and right edges
    return fg, bg


@torch.no_grad()
def person_mask(vit, xa, iters=4, temp=0.05):
    """Soft person mask [N,1,H,W], no labels: the frozen DINO model's patch features are split into two
    groups (soft 2-means), seeded with the crop's centre column (person) and its left/right edges
    (background). A person crop is centred on the person, which is all the prior this uses.
    xa [N,3,H,W] in [0,1]."""
    t, _ = vit(xa, n_frozen=len(vit.blocks))
    f = F.normalize(t[:, 1:].float(), dim=-1)                       # [N, P, d]
    fg, bg = _seed_masks(xa.device)
    wf, wb = fg.expand(len(f), -1), bg.expand(len(f), -1)
    for _ in range(iters):
        cf = F.normalize((wf.unsqueeze(-1) * f).sum(1), dim=-1)
        cb = F.normalize((wb.unsqueeze(-1) * f).sum(1), dim=-1)
        p = torch.sigmoid(((f @ cf.unsqueeze(-1)) - (f @ cb.unsqueeze(-1))).squeeze(-1) / temp)
        wf, wb = p, 1 - p
    m = p.view(-1, 1, *GRID)
    m = F.interpolate(m, size=(IMG_H, IMG_W), mode="bilinear", align_corners=False)
    return m.clamp(0, 1)


def clip_masks(vit, x):
    """x [B,T,3,H,W] -> masks [B,T,1,H,W]; computed on the appearance frames, each frame uses the
    nearest earlier appearance frame."""
    B, T = x.shape[:2]
    m = person_mask(vit, x[:, APP_IDX].flatten(0, 1)).view(B, len(APP_IDX), 1, IMG_H, IMG_W)
    near = [max(i for i, a in enumerate(APP_IDX) if a <= t) for t in range(T)]
    return m[:, near]


# ----------------------------------------------------------------------------------------------- counterfactuals
def derangement(n, device, gen=None):
    p = torch.randperm(n, device=device, generator=gen)
    fixed = p == torch.arange(n, device=device)
    if fixed.any():
        p = torch.where(fixed, p.roll(1), p) if n > 1 else p
        fixed = p == torch.arange(n, device=device)
        if fixed.any():                     # rare: fall back to a shift
            p = (torch.arange(n, device=device) + 1) % n
    return p


def _bands(device):
    y = (torch.arange(IMG_H, device=device).float() + 0.5) / IMG_H
    s = lambda v: torch.sigmoid(v / 0.02)
    upper = s(y - 0.17) * s(0.52 - y)
    lower = s(y - 0.52)
    return upper.view(1, 1, 1, IMG_H, 1), lower.view(1, 1, 1, IMG_H, 1)


def _stats(x, w):
    # weighted per-clip, per-channel mean and std over (T, H, W); x [B,T,3,H,W], w [B,T,1,H,W]
    ws = w.sum((1, 3, 4), keepdim=True).clamp(min=1.0)
    mu = (x * w).sum((1, 3, 4), keepdim=True) / ws
    var = ((x - mu) ** 2 * w).sum((1, 3, 4), keepdim=True) / ws
    return mu, var.clamp(min=1e-4).sqrt(), ws


def counterfactual(x, m, outfit_from, bg_from, p_outfit=1.0, p_bg=0.7, p_light=0.8, gen=None, p_tex=0.0):
    """Label-free interventions on a batch of clips.
    x [B,T,3,H,W] in [0,1]; m [B,T,1,H,W] soft person masks; outfit_from/bg_from: index of the clip that
    lends its outfit colours / background (a derangement, so never itself).
    p_tex: probability that the outfit swap also transplants the partner's real garment pixels (texture, print,
    cut) inside this person's silhouette, not only the colours. The garment comes from one partner frame, so the
    partner's motion never leaks in; the silhouette (body shape) stays this person's.
    Returns the edited clips and a bool [B] telling which clips got an outfit swap."""
    B, dev = x.shape[0], x.device
    r = lambda p: torch.rand(B, device=dev, generator=gen) < p
    do_out, do_bg, do_light = r(p_outfit), r(p_bg), r(p_light)
    do_tex = r(p_tex) & do_out
    up, lo = _bands(dev)
    xp0, mp0 = x[outfit_from][:, :1], m[outfit_from][:, :1]      # partner's garment, one frame
    y = x
    for band in (up, lo):                                  # upper-body and lower-body outfit of the partner
        w = m * band
        mu, sd, ws = _stats(x, w)
        ok = (ws.view(B) > 50) & (ws.view(B)[outfit_from] > 50) & do_out
        ratio = (sd[outfit_from] / sd).clamp(0.5, 2.0)       # capped: stretching dark cloth amplifies noise
        moved = (x - mu) * ratio + mu[outfit_from]
        y = torch.where(ok.view(B, 1, 1, 1, 1), y + w * (moved - y), y)
        if p_tex > 0:                                      # garment transplant where both bodies overlap
            ov = w * mp0
            y = torch.where((ok & do_tex).view(B, 1, 1, 1, 1), y + ov * (xp0 - y), y)
    if p_bg > 0:                                           # background of another clip, person removed and blurred
        mb = m[bg_from]
        xb = x[bg_from]
        bmu, _, _ = _stats(xb, 1 - mb)
        bg = xb * (1 - mb) + bmu * mb
        T = x.shape[1]
        bg = F.interpolate(F.avg_pool2d(bg.flatten(0, 1), 8), size=(IMG_H, IMG_W), mode="bilinear",
                           align_corners=False).view(B, T, 3, IMG_H, IMG_W)
        keep = F.max_pool2d(m.flatten(0, 1), 5, 1, 2).view_as(m)        # slightly dilated person
        y = torch.where(do_bg.view(B, 1, 1, 1, 1), keep * y + (1 - keep) * bg, y)
    if p_light > 0:                                        # lighting: gain, white balance, gamma
        g = torch.empty(B, 1, 1, 1, 1, device=dev).uniform_(0.7, 1.3, generator=gen)
        wb = torch.empty(B, 1, 3, 1, 1, device=dev).uniform_(0.9, 1.1, generator=gen)
        ga = torch.empty(B, 1, 1, 1, 1, device=dev).uniform_(0.75, 1.33, generator=gen)
        lit = (y.clamp(1e-4, 1) ** ga) * g * wb
        y = torch.where(do_light.view(B, 1, 1, 1, 1), lit, y)
    return y.clamp(0, 1), do_out


def geometric_aug(x, gen=None):
    """Same flip and crop/shift for every frame of a clip. x [B,T,3,H,W]."""
    B, T = x.shape[:2]
    dev = x.device
    y = x.flatten(1, 2)
    flip = torch.rand(B, device=dev, generator=gen) < 0.5
    y = torch.where(flip.view(B, 1, 1, 1), y.flip(-1), y)
    sc = torch.empty(B, device=dev).uniform_(0.8, 1.0, generator=gen)
    th = torch.zeros(B, 2, 3, device=dev)
    th[:, 0, 0] = sc; th[:, 1, 1] = sc
    th[:, 0, 2] = (torch.rand(B, device=dev, generator=gen) * 2 - 1) * (1 - sc)
    th[:, 1, 2] = (torch.rand(B, device=dev, generator=gen) * 2 - 1) * (1 - sc)
    y = F.grid_sample(y, F.affine_grid(th, y.shape, align_corners=False), align_corners=False, padding_mode="border")
    return y.view_as(x)


# ----------------------------------------------------------------------------------------------- losses
def info_nce(z1, z2, tau):
    z1, z2 = F.normalize(z1.float(), dim=-1), F.normalize(z2.float(), dim=-1)
    lg = z1 @ z2.T / tau
    y = torch.arange(len(z1), device=z1.device)
    return (F.cross_entropy(lg, y) + F.cross_entropy(lg.T, y)) / 2, (lg.argmax(1) == y).float().mean(), lg


def decoy_loss(lg, outfit_from, valid):
    """lg [B,B] logits view1 x view2 (view1 un-swapped, view2[i] wears the colours of view1[outfit_from[i]]).
    For each valid i: view2[i] must pick its own person view1[i] over the decoy view1[outfit_from[i]],
    who wears those very clothes. Returns (loss, fraction won)."""
    if valid.sum() == 0:
        return lg.new_zeros(()), lg.new_zeros(())
    i = torch.nonzero(valid).squeeze(1)
    j = outfit_from[i]
    pair = torch.stack([lg[i, i], lg[j, i]], 1)          # column i of the matrix: own person vs decoy
    return F.cross_entropy(pair, torch.zeros(len(i), dtype=torch.long, device=lg.device)), (pair[:, 0] > pair[:, 1]).float().mean()
