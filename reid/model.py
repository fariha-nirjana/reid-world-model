"""Networks: the context encoder (reads a short window of movement and outputs an
identity code), plus the frame encoder and predictor used only during training."""
import torch
import torch.nn as nn


class ContextEnc(nn.Module):
    """Reads a window of (body state, action) frames and outputs one vector.
    For the world model the output is 2 * ZD wide; the first ZD numbers are the identity code."""

    def __init__(s, out, sd_in=85, ad_in=6, h=128, max_len=64):
        super().__init__()
        s.inp = nn.Linear(sd_in + ad_in, h)
        s.pos = nn.Parameter(torch.zeros(1, max_len, h))
        layer = nn.TransformerEncoderLayer(h, 4, 256, 0.1, batch_first=True, norm_first=True)
        s.tr = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        s.head = nn.Linear(h, out)

    def forward(s, x, mask):
        h = s.inp(x) + s.pos[:, :x.shape[1]]
        h = s.tr(h, src_key_padding_mask=~mask)
        m = mask[..., None].float()
        return s.head((h * m).sum(1) / m.sum(1).clamp(min=1))


class FrameEnc(nn.Module):
    """Encodes one frame's body state into a latent vector (training only)."""

    def __init__(s, sd_in=85, h=128):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(sd_in, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, h))

    def forward(s, x):
        return s.net(x)


class Predictor(nn.Module):
    """Predicts future frame latents from the current latent, the identity code,
    the upcoming movement and the horizon (training only)."""

    def __init__(s, in_dim, h=128):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(in_dim, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, h))

    def forward(s, x):
        return s.net(x)


@torch.no_grad()
def embed_windows(ctx, x, lc=16, stride=8, take=None):
    """Normalised features [n, D] -> mean of ctx outputs over sliding windows of lc frames."""
    n = len(x)
    starts = [0] if n <= lc else list(range(0, n - lc + 1, stride))
    if n > lc and starts[-1] != n - lc:
        starts.append(n - lc)
    ws, ms = [], []
    for st in starts:
        w = x[st:st + lc]
        mk = torch.ones(len(w), dtype=torch.bool, device=x.device)
        if len(w) < lc:
            w = torch.cat([w, w.new_zeros(lc - len(w), w.shape[1])])
            mk = torch.cat([mk, mk.new_zeros(lc - len(mk))])
        ws.append(w)
        ms.append(mk)
    o = ctx(torch.stack(ws), torch.stack(ms))
    if take is not None:
        o = o[:, :take]
    return o.mean(0)
