"""The model on ONE frozen self-supervised network (the 'image reader'), DINOv3 ViT-L/16 (timm
'vit_large_patch16_dinov3.lvd1689m'; never trained with labels, never changed here).

Per clip (4 frames of a 16-frame chunk): DINOv3 tokens -> label-free silhouette -> 4 part vectors (CLS, head, upper
body, lower body; mean over the 4 frames) -> per part: normalise, subtract the training mean, remove the learned
clothes/background directions, normalise. Two fitted settings ('profiles'), picked from the footage BEFORE embedding:
  single : all 4 parts; clip vector = parts joined; track = mean of clip vectors. Crop 128x64, upsampled to 256x128
           (as the CCVID fit). Removal 95%.
  multi  : head/upper/lower only; track = per-part mean over clips, minus the camera-family directions (CCR, from
           training track means), joined; the pipeline then removes each video's own mean. Crop 256x128 (as the
           MEVID fit). Removal 50%."""
import numpy as np
import torch
import torch.nn.functional as F

from .model import silhouette, part_tokens

APP = [0, 2, 4, 6]            # frames of an 8-frame clip that are read (= positions 0, 4, 8, 12 of a 16-frame chunk)


class DV3Model:
    def __init__(self, ckpt, device):
        import timm
        self.device = device
        self.net = timm.create_model("vit_large_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0, dynamic_img_size=True).to(device).eval()
        for p in self.net.parameters():
            p.requires_grad = False
        assert self.net.num_prefix_tokens == 5
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.profiles = {}
        for name, pr in ckpt["profiles"].items():
            e = pr["dinov3_l16"]
            self.profiles[name] = dict(mu=torch.as_tensor(e["mu"]).float().to(device), proj=torch.as_tensor(e["proj"]).float().to(device),
                                       parts=list(pr["parts"]), input=pr["input"], cutoff=float(pr["cutoff"]),
                                       ccr=None if pr["ccr"] is None else [torch.as_tensor(v).float().to(device) for v in pr["ccr"]])

    @torch.no_grad()
    def clip_parts(self, x, profile):
        """x: uint8 numpy [B, 8, 256, 128, 3] (crops at 256x128) -> removal-applied part vectors [B, 4, 1024]."""
        pr = self.profiles[profile]; B = x.shape[0]
        t = torch.from_numpy(np.ascontiguousarray(x[:, APP])).to(self.device).permute(0, 1, 4, 2, 3).flatten(0, 1).float() / 255
        if pr["input"] == "small_up":           # as the CCVID fit: 128x64 crop, bilinear back to 256x128
            t = F.interpolate(F.interpolate(t, size=(128, 64), mode="area"), size=(256, 128), mode="bilinear", align_corners=False)
        tok = self.net.forward_features((t - self.mean) / self.std)
        tok = torch.cat([tok[:, :1], tok[:, 5:]], 1)
        parts = part_tokens(tok, silhouette(tok)).view(B, len(APP), 4, -1).mean(1)
        z = F.normalize(parts.float(), dim=-1) - pr["mu"]
        return F.normalize(torch.einsum("bpd,pde->bpe", z, pr["proj"]), dim=-1)

    def track_vector(self, z, profile):
        """z: [n_clips, 4, 1024] from clip_parts -> identity vector (numpy, unit length)."""
        pr = self.profiles[profile]
        if pr["ccr"] is None:                   # single: mean of the joined, normalised clip vectors
            v = F.normalize(z[:, pr["parts"]].flatten(1), dim=-1).mean(0)
        else:                                   # multi: per-part track mean -> remove camera-family directions -> join
            T = z.mean(0)
            v = torch.cat([T[k] - (T[k] @ pr["ccr"][k]) @ pr["ccr"][k].T for k in pr["parts"]])
        return F.normalize(v, dim=0).cpu().numpy()
