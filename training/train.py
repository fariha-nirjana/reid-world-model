"""Trains the skeleton world model on CCVID poses, compares it with a contrastive
baseline, and saves the model files used by the demo.

    python training/train.py --ccvid /path/to/CCVID --poses ccvid_poses.pkl --out checkpoints

What it does:
1. Builds body-state and action features for every tracklet (reid/features.py).
2. Trains the world model (config E) and the contrastive baseline, once per seed.
3. Scores both on the CCVID test split (query vs gallery), clothes-change and same-clothes.
4. Saves seed 0's world model, the feature normalisation stats, a same-person
   threshold and a small test set (golden.npz) used by scripts/check_install.py.

World model, in short: the context encoder reads a 16-frame window of one person and
outputs an identity code z. A predictor gets a different part of the same tracklet
(the current frame plus the upcoming movement) together with z, and has to predict the
future frame latents 2, 4, 8 and 16 frames ahead. The targets come from a slowly
updated copy of the frame encoder. Nobody tells the model who anyone is; z only helps
the prediction if it captures what is stable about that person's body and movement.
"""
import argparse
import copy
import json
import math
import os
import pickle
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from reid import ReID, featurize  # noqa: E402
from reid.features import CONF_T  # noqa: E402
from reid.model import ContextEnc, FrameEnc, Predictor, embed_windows  # noqa: E402

# config E
H, ZD = 128, 64            # frame latent size, identity code size
LC, R, KS, GAP = 16, 1, [2, 4, 8, 16], 4   # context length, history length, horizons, gap between windows
KMAX, K = max(KS), len(KS)
SD_IN, AD_IN = 85, 6
BATCH, STRIDE = 256, 8
IB_W, SIG_W, EMA = 0.0, 0.05, 0.996
TRAIN_FPS, MIN_FRAMES = 15, 25
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ------------------------------------------------------------------ data
def read_list(root, split):
    items = []
    with open(os.path.join(root, split + ".txt")) as f:
        for line in f:
            p = line.split()
            if len(p) >= 3:
                items.append(dict(path=p[0], pid=p[1], clothes=p[1] + "_" + p[2]))
    return items


class Data:
    def __init__(self, ccvid, poses_path):
        self.splits = {s: read_list(ccvid, s) for s in ["train", "query", "gallery"]}
        self.poses = pickle.load(open(poses_path, "rb"))
        all_paths = sorted({x["path"] for v in self.splits.values() for x in v})
        missing = [p for p in all_paths if p not in self.poses]
        assert not missing, f"{len(missing)} tracklets have no poses"
        feat = {p: featurize(self.poses[p]) for p in all_paths}
        self.train_paths = [x["path"] for x in self.splits["train"]]
        S = np.concatenate([feat[p][0] for p in self.train_paths])
        A = np.concatenate([feat[p][1] for p in self.train_paths])
        self.S_MU, self.S_SD = S.mean(0), S.std(0) + 1e-6
        self.A_MU, self.A_SD = A.mean(0), A.std(0) + 1e-6
        self.T = {p: (torch.tensor((s - self.S_MU) / self.S_SD, device=DEV),
                      torch.tensor((a - self.A_MU) / self.A_SD, device=DEV)) for p, (s, a) in feat.items()}
        Q, G = self.splits["query"], self.splits["gallery"]
        self.QP, self.GP = [x["path"] for x in Q], [x["path"] for x in G]
        self.qp, self.qc = np.array([x["pid"] for x in Q]), np.array([x["clothes"] for x in Q])
        self.gp, self.gc = np.array([x["pid"] for x in G]), np.array([x["clothes"] for x in G])


# ------------------------------------------------------------------ evaluation
def evaluate(d, dist, mode):
    """mode 'cc': the correct match must wear different clothes. 'sc': same clothes."""
    aps, r1 = [], []
    for i in range(len(d.qp)):
        same_pid, same_clo = d.gp == d.qp[i], d.gc == d.qc[i]
        keep = ~(same_pid & (same_clo if mode == "cc" else ~same_clo))
        good = same_pid[keep]
        if good.sum() == 0:
            continue
        h = good[np.argsort(dist[i][keep])]
        r1.append(h[0])
        prec = np.cumsum(h) / (np.arange(len(h)) + 1)
        aps.append((prec * h).sum() / h.sum())
    return 100 * float(np.mean(aps)), 100 * float(np.mean(r1))


def scores(d, dist):
    cc, sc = evaluate(d, dist, "cc"), evaluate(d, dist, "sc")
    return dict(cc_mAP=cc[0], cc_R1=cc[1], sc_mAP=sc[0], sc_R1=sc[1])


def cosdist(a, b):
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    return (1 - a @ b.T).cpu().numpy()


@torch.no_grad()
def embed(ctx, d, paths, lo=0.0, hi=1.0, take=None):
    out = []
    for p in paths:
        s, a = d.T[p]
        L = len(s)
        i0, i1 = int(L * lo), max(int(L * hi), int(L * lo) + 4)
        out.append(embed_windows(ctx, torch.cat([s[i0:i1], a[i0:i1]], -1), LC, STRIDE, take))
    return torch.stack(out)


# ------------------------------------------------------------------ training pieces
KEMB = torch.eye(K, device=DEV)


def pred_in(hh, z, cum):
    B = hh.shape[0]
    return torch.cat([hh.reshape(B, 1, -1).expand(B, K, -1), z[:, None].expand(B, K, -1), cum,
                      KEMB[None].expand(B, K, K)], -1)


def sigreg(x, n_proj=256, n_t=17):
    """Pushes random 1D projections of x toward a standard normal (stops the latents collapsing)."""
    N, D = x.shape
    W = torch.randn(D, n_proj, device=x.device)
    W = W / W.norm(dim=0, keepdim=True)
    p = x @ W
    t = torch.linspace(-4, 4, n_t, device=x.device)
    tp = p[..., None] * t
    target = torch.exp(-0.5 * t ** 2)
    err = (torch.cos(tp).mean(0) - target) ** 2 + torch.sin(tp).mean(0) ** 2
    return torch.trapezoid(err * target, x=t, dim=-1).mean() * N


def two_windows(L, l1, l2, fixed2):
    """Two non-overlapping windows from one tracklet, in random order, with a gap between them."""
    gap = GAP
    if L < l1 + gap + l2:
        if fixed2:
            l1 = L - gap - l2
        else:
            l1 = l2 = (L - gap) // 2
        if l1 < 4:
            gap = 0
            if fixed2:
                l1 = L - l2
            else:
                l1 = l2 = L // 2
    slack = L - (l1 + gap + l2)
    o = np.random.randint(0, slack + 1)
    if np.random.rand() < 0.5:
        a0, b0 = o, o + l1 + gap
    else:
        b0, a0 = o, o + l2 + gap
    return a0, l1, b0, l2


class Pack:
    """All training tracklets joined on the GPU so windows can be gathered quickly."""

    def __init__(s, d, paths):
        min_len = R + KMAX + LC // 2
        s.paths = [p for p in paths if len(d.T[p][0]) >= min_len]
        S = [d.T[p][0] for p in s.paths]
        A = [d.T[p][1] for p in s.paths]
        s.lens = np.array([len(x) for x in S])
        s.off = np.concatenate([[0], np.cumsum(s.lens)[:-1]])
        s.S, s.A = torch.cat(S), torch.cat(A)
        s.CA = torch.cat([s.A.new_zeros(1, AD_IN), torch.cumsum(s.A, 0)])

    def gather(s, starts, lens, maxlen):
        ar = torch.arange(maxlen, device=DEV)
        st, ln = torch.tensor(starts, device=DEV), torch.tensor(lens, device=DEV)
        idx = st[:, None] + torch.minimum(ar[None], ln[:, None] - 1)
        return torch.cat([s.S[idx], s.A[idx]], -1), ar[None] < ln[:, None]

    def sample(s, B, l2, fixed2, distinct=False):
        ids = np.random.choice(len(s.paths), B, replace=not (distinct and B <= len(s.paths)))
        a0s, l1s, b0s, l2s = [], [], [], []
        for i in ids:
            a0, l1, b0, ll2 = two_windows(int(s.lens[i]), LC, l2, fixed2)
            a0s.append(int(s.off[i]) + a0)
            l1s.append(l1)
            b0s.append(int(s.off[i]) + b0)
            l2s.append(ll2)
        return ids, a0s, l1s, b0s, l2s

    def target(s, b0s):
        """History frame, future frames at each horizon, and the summed movement up to each horizon."""
        t = torch.tensor(b0s, device=DEV) + R - 1
        hidx = t[:, None] + torch.arange(-R + 1, 1, device=DEV)[None]
        fidx = t[:, None] + torch.tensor(KS, device=DEV)[None]
        return s.S[hidx], s.S[fidx], s.CA[fidx] - s.CA[t][:, None]


def augment(x):
    x = x + 0.05 * torch.randn_like(x)
    return x * (torch.rand(x.shape[0], 1, x.shape[2], device=x.device) > 0.1).float()


def make_opt(params, steps, lr=3e-4):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    warm = 300
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps)))
    return opt, sch


class WorldModel(nn.Module):
    def __init__(s):
        super().__init__()
        s.fenc = FrameEnc(SD_IN, H)
        s.ctx = ContextEnc(2 * ZD, SD_IN, AD_IN, H)
        s.pred = Predictor(R * H + ZD + AD_IN + K, H)
        s.tenc = copy.deepcopy(s.fenc)
        for p in s.tenc.parameters():
            p.requires_grad = False


def train_world_model(d, seed, steps):
    seed_all(seed)
    pk, m = Pack(d, d.train_paths), WorldModel().to(DEV)
    params = [p for n, p in m.named_parameters() if not n.startswith("tenc")]
    opt, sch = make_opt(params, steps)
    m.train()
    t0 = time.time()
    for it in range(steps):
        _, a0s, l1s, b0s, _ = pk.sample(BATCH, R + KMAX, fixed2=True)
        xc, mc = pk.gather(a0s, l1s, LC)
        s_hist, s_fut, cum = pk.target(b0s)
        mu, logvar = m.ctx(augment(xc), mc).chunk(2, -1)
        logvar = logvar.clamp(-8, 8)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(-1).mean()
        hh = m.fenc(s_hist)
        with torch.no_grad():
            ht = m.tenc(s_fut)
        lp = F.mse_loss(m.pred(pred_in(hh, z, cum)), ht)
        ls = sigreg(hh.reshape(-1, H))
        loss = lp + SIG_W * ls + IB_W * kl
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            for pt, po in zip(m.tenc.parameters(), m.fenc.parameters()):
                pt.mul_(EMA).add_(po.detach(), alpha=1 - EMA)
        if it % 1000 == 0 or it == steps - 1:
            print(f"[world model s{seed}] {it:5d} pred {lp.item():.4f} sigreg {ls.item():.3f} | {time.time() - t0:.0f}s",
                  flush=True)
    return m.eval()


def train_contrastive(d, seed, steps, tau=0.1):
    """Baseline: same context encoder, trained to match two windows of the same tracklet (InfoNCE)."""
    seed_all(seed)
    pk, ctx = Pack(d, d.train_paths), ContextEnc(ZD, SD_IN, AD_IN, H).to(DEV)
    opt, sch = make_opt(ctx.parameters(), steps)
    ctx.train()
    t0 = time.time()
    lab = torch.arange(BATCH, device=DEV)
    for it in range(steps):
        _, a0s, l1s, b0s, l2s = pk.sample(BATCH, LC, fixed2=False, distinct=True)
        x1, m1 = pk.gather(a0s, l1s, LC)
        x2, m2 = pk.gather(b0s, l2s, LC)
        z1 = F.normalize(ctx(augment(x1), m1), dim=-1)
        z2 = F.normalize(ctx(augment(x2), m2), dim=-1)
        lg = z1 @ z2.T / tau
        loss = 0.5 * (F.cross_entropy(lg, lab) + F.cross_entropy(lg.T, lab))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if it % 1000 == 0 or it == steps - 1:
            print(f"[contrastive s{seed}] {it:5d} loss {loss.item():.4f} | {time.time() - t0:.0f}s", flush=True)
    return ctx.eval()


# ------------------------------------------------------------------ identifiability gap
@torch.no_grad()
def errs(m, c, zs):
    hh, ht, cum = c
    n, M = hh.shape[0], zs.shape[0]
    hp = m.pred(pred_in(hh.repeat(M, 1, 1), zs.repeat_interleave(n, 0), cum.repeat(M, 1, 1)))
    return ((hp - ht.repeat(M, 1, 1)) ** 2).mean((1, 2)).view(M, n).mean(1)


@torch.no_grad()
def ident_gap(m, d, zfull):
    """How much worse the prediction on a query's second half gets with 5 other people's codes
    instead of the query's own first-half code. 0 = the model ignores identity."""
    rng = np.random.default_rng(0)
    ratios = []
    zh = embed(m.ctx, d, d.QP, hi=0.5, take=ZD)
    for i, p in enumerate(d.QP):
        s, a = d.T[p]
        L = len(s)
        ts = list(range(L // 2 + R - 1, L - KMAX, 2))
        if not ts:
            continue
        ts = torch.tensor(ts, device=DEV)
        hidx = ts[:, None] + torch.arange(-R + 1, 1, device=DEV)[None]
        fidx = ts[:, None] + torch.tensor(KS, device=DEV)[None]
        ca = torch.cat([a.new_zeros(1, AD_IN), torch.cumsum(a, 0)])
        c = (m.fenc(s[hidx]), m.tenc(s[fidx]), ca[fidx] - ca[ts][:, None])
        own = errs(m, c, zh[i:i + 1])[0]
        others = rng.choice(np.where(d.qp != d.qp[i])[0], 5, replace=False)
        ratios.append((errs(m, c, zfull[others]) / own).mean().item())
    return float(np.mean(ratios) - 1)


# ------------------------------------------------------------------ export
def best_threshold(pos, neg):
    """Distance cutoff with the best balanced accuracy between same-person and different-person pairs."""
    best = (0, 0, 0, 0)
    for t in np.quantile(np.concatenate([pos, neg]), np.linspace(0.01, 0.99, 197)):
        tpr, tnr = (pos < t).mean(), (neg >= t).mean()
        if (tpr + tnr) / 2 > best[0]:
            best = ((tpr + tnr) / 2, float(t), float(tpr), float(tnr))
    return best


def export(d, m, out, summary, seed0_scores):
    os.makedirs(out, exist_ok=True)
    torch.save(m.ctx.state_dict(), os.path.join(out, "context_encoder.pt"))
    torch.save(m.state_dict(), os.path.join(out, "world_model_full.pt"))
    np.savez(os.path.join(out, "norm_stats.npz"), S_MU=d.S_MU.astype(np.float32), S_SD=d.S_SD.astype(np.float32),
             A_MU=d.A_MU.astype(np.float32), A_SD=d.A_SD.astype(np.float32))

    # threshold from test query-gallery pairs: a demo setting, not a reported result
    D = cosdist(embed(m.ctx, d, d.QP, take=ZD), embed(m.ctx, d, d.GP, take=ZD))
    same = d.qp[:, None] == d.gp[None]
    sameclo = d.qc[:, None] == d.gc[None]
    b_sc = best_threshold(D[same & sameclo], D[~same])
    b_cc = best_threshold(D[same & ~sameclo], D[~same])
    print(f"same clothes:   threshold {b_sc[1]:.4f} | same person accepted {b_sc[2] * 100:.1f}% "
          f"| different people rejected {b_sc[3] * 100:.1f}%")
    print(f"clothes change: threshold {b_cc[1]:.4f} | same person accepted {b_cc[2] * 100:.1f}% "
          f"| different people rejected {b_cc[3] * 100:.1f}%")

    cfg = dict(version="causal-E-seed0", H=H, ZD=ZD, LC=LC, STRIDE=STRIDE, SD_IN=SD_IN, AD_IN=AD_IN, CONF_T=CONF_T,
               TRAIN_FPS=TRAIN_FPS, MIN_FRAMES=MIN_FRAMES, threshold=b_sc[1], threshold_same_clothes=b_sc[1],
               threshold_clothes_change=b_cc[1],
               threshold_note="cosine distance; below threshold = same person. Default is the same-clothes value.",
               calibration=dict(same_clothes=dict(tpr=b_sc[2], tnr=b_sc[3]),
                                clothes_change=dict(tpr=b_cc[2], tnr=b_cc[3])),
               pose_model="yolo11s-pose.pt", keypoints="COCO-17, (x, y, conf), x and y relative to the person box",
               train=dict(R=R, KS=KS, GAP=GAP, batch=BATCH, ib_w=IB_W, sig_w=SIG_W, ema=EMA, seed=0),
               ccvid_results_3_seeds=summary, ccvid_seed0=seed0_scores)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)

    # golden test set: 4 people, 2 tracklets each, with the embeddings the saved model must reproduce
    reid = ReID(out, device=DEV)
    rng = np.random.default_rng(0)
    picks, seen = [], set()
    for i in rng.permutation(len(d.QP)):
        if d.qp[i] not in seen and len(d.poses[d.QP[i]]) >= 40:
            picks.append(i)
            seen.add(d.qp[i])
        if len(picks) == 4:
            break
    paths, pids = [], []
    for i in picks:
        match = (d.gp == d.qp[i]) & (d.gc == d.qc[i])
        j = int(np.where(match)[0][0]) if match.any() else int(np.where(d.gp == d.qp[i])[0][0])
        paths += [d.QP[i], d.GP[j]]
        pids += [d.qp[i], d.gp[j]]
    E_saved = np.stack([reid.embed(d.poses[p]) for p in paths])
    E_train = F.normalize(embed(m.ctx, d, paths, take=ZD), dim=-1).cpu().numpy()
    err = float(np.abs(E_saved - E_train).max())
    print(f"saved model vs training, max difference: {err:.2e}")
    assert err < 1e-4, "saved model does not reproduce training embeddings"
    np.savez(os.path.join(out, "golden.npz"), embeddings=E_saved, pids=np.array(pids),
             **{f"kp_{k}": d.poses[p].astype(np.float32) for k, p in enumerate(paths)})


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ccvid", required=True, help="CCVID folder with train.txt, query.txt, gallery.txt")
    ap.add_argument("--poses", required=True, help="pickle from training/extract_poses.py")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--no-baseline", action="store_true", help="skip the contrastive baseline")
    args = ap.parse_args()

    d = Data(args.ccvid, args.poses)
    print(f"{len(d.train_paths)} train, {len(d.QP)} query, {len(d.GP)} gallery tracklets on {DEV}")
    runs = {"world model": [], "contrastive": []}
    igs, wm0 = [], None
    for sd in args.seeds:
        m = train_world_model(d, sd, args.steps)
        zq, zg = embed(m.ctx, d, d.QP, take=ZD), embed(m.ctx, d, d.GP, take=ZD)
        runs["world model"].append(scores(d, cosdist(zq, zg)))
        igs.append(ident_gap(m, d, zq))
        print(f"world model seed {sd}: {runs['world model'][-1]} | IG {igs[-1]:.3f}", flush=True)
        if wm0 is None:
            wm0 = m
        if not args.no_baseline:
            c = train_contrastive(d, sd, args.steps)
            runs["contrastive"].append(scores(d, cosdist(embed(c, d, d.QP), embed(c, d, d.GP))))
            print(f"contrastive seed {sd}: {runs['contrastive'][-1]}", flush=True)

    summary = {}
    print(f"\n{'method':16s} {'cc mAP':>12s} {'cc R1':>12s} {'sc mAP':>12s} {'sc R1':>12s}")
    for name, rs in runs.items():
        if not rs:
            continue
        row = {k: (float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))) for k in rs[0]}
        summary[name] = row
        print(f"{name:16s} " + " ".join(f"{row[k][0]:6.1f} ± {row[k][1]:3.1f}"
                                        for k in ["cc_mAP", "cc_R1", "sc_mAP", "sc_R1"]))
    print(f"identifiability gap (world model): {np.mean(igs):.3f} ± {np.std(igs):.3f}")
    summary["identifiability_gap"] = (float(np.mean(igs)), float(np.std(igs)))

    export(d, wm0, args.out, summary, runs["world model"][0])
    json.dump(dict(summary=summary, runs=runs), open(os.path.join(args.out, "results.json"), "w"), indent=2)
    print("saved to", args.out)


if __name__ == "__main__":
    main()
