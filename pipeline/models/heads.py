"""Slice encoders, CBAM, MIL pooling and the bag model.

Slice encoder = ResNet trunk + a per-slice head, image (M, 3, S, S) -> embedding (M, D). It exposes
  taps      the trunk stages it reads,
  embed()   feature maps (dict) -> embeddings, so Grad-CAM can re-run only this part with gradients.

  GapEncoder            layer4 (M, 2048, h, w) -> GAP (M, 2048) -> Linear -> ReLU -> Dropout -> (M, embed_dim)
  MultiScaleCBAMEncoder (AttentionMS-Net on a ResNet): for every stage s in ms.stages (layer2/3/4)
                          GAP(F_s) -> Linear(C_s -> 256) -> ReLU                       = u_s  (M, 256)
                        CBAM branch on ms.cbam_stage (layer4):
                          F' = Mc(F) * F, Mc = sigmoid(MLP(avgpool F) + MLP(maxpool F))   channel attention
                          F'' = Ms(F') * F', Ms = sigmoid(conv7x7([mean_c F'; max_c F']))  spatial attention
                          GAP(F'') -> Linear(C -> 256) -> ReLU                          = u_cbam (M, 256)
                        fuse: concat [u_2, u_3, u_4, u_cbam] (M, 1024) -> Linear -> ReLU -> Dropout -> (M, 256)

MIL bag model: images (B, N, 3, S, S) + mask (B, N) -> the VALID slices only (M = mask.sum()) are encoded in chunks
of train.chunk_size (each chunk optionally under gradient checkpointing) -> scattered back to H (B, N, D) ->
pooling -> z (B, D) -> Dropout -> head -> logits (B, K). model.head: softmax = Linear (class logits); ordinal =
OrdinalHead (cumulative-link model for ordered classes; returns class log-probabilities, see below).
  mean       z = sum_i m_i H_i / sum_i m_i
  attention  gated attention (Ilse et al., ICML 2018): e_i = w^T [tanh(V H_i) * sigmoid(U H_i)], e_i = -inf where
             m_i = 0, a = softmax_N(e), z = sum_i a_i H_i; `a` (B, N) is returned for interpretation.
Both poolings ignore padded slices and do not depend on the order of the slices.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from pipeline.models.backbones import ResNetTrunk


def gap(x: torch.Tensor) -> torch.Tensor:
    return F.adaptive_avg_pool2d(x, 1).flatten(1)


# ------------------------------------------------------------------------------------------------- encoders
class GapEncoder(nn.Module):
    def __init__(self, trunk: ResNetTrunk, embed_dim, dropout: float, stage: str = "layer4"):
        super().__init__()
        self.trunk, self.stage = trunk, stage
        c = trunk.channels[stage]
        if embed_dim:
            self.proj = nn.Sequential(nn.Linear(c, embed_dim), nn.ReLU(inplace=True), nn.Dropout(dropout))
            self.out_dim = int(embed_dim)
        else:  # raw GAP features
            self.proj, self.out_dim = nn.Identity(), c
        self.taps = (stage,)

    def embed(self, feats: dict) -> torch.Tensor:
        return self.proj(gap(feats[self.stage]))

    def forward(self, x):
        return self.embed(self.trunk(x, self.taps))


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False), nn.ReLU(inplace=True),
                                 nn.Conv2d(hidden, channels, 1, bias=False))

    def forward(self, x):
        return x * torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel: int):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel, padding=kernel // 2, bias=False)

    def forward(self, x):
        s = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.conv(s))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., ECCV 2018): channel then spatial attention."""

    def __init__(self, channels: int, reduction: int, kernel: int):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel)

    def forward(self, x):
        return self.spatial(self.channel(x))


class MultiScaleCBAMEncoder(nn.Module):
    def __init__(self, trunk: ResNetTrunk, stages, proj_dim: int, cbam_stage: str, reduction: int, kernel: int,
                 dropout: float):
        super().__init__()
        self.trunk = trunk
        self.ms_stages = list(stages)
        self.cbam_stage = cbam_stage
        self.proj = nn.ModuleDict({s: nn.Sequential(nn.Linear(trunk.channels[s], proj_dim), nn.ReLU(inplace=True))
                                   for s in self.ms_stages})
        self.cbam = CBAM(trunk.channels[cbam_stage], reduction, kernel)
        self.cbam_proj = nn.Sequential(nn.Linear(trunk.channels[cbam_stage], proj_dim), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(nn.Linear(proj_dim * (len(self.ms_stages) + 1), proj_dim), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout))
        self.out_dim = int(proj_dim)
        self.taps = tuple(sorted(set(self.ms_stages) | {cbam_stage}, key=trunk.order.index))

    def embed(self, feats: dict) -> torch.Tensor:
        parts = [self.proj[s](gap(feats[s])) for s in self.ms_stages]
        parts.append(self.cbam_proj(gap(self.cbam(feats[self.cbam_stage]))))
        return self.fuse(torch.cat(parts, dim=1))

    def forward(self, x):
        return self.embed(self.trunk(x, self.taps))


# ------------------------------------------------------------------------------------------------- pooling
class MeanPool(nn.Module):
    def forward(self, H, mask):
        m = mask.unsqueeze(-1).to(H.dtype)
        return (H * m).sum(1) / m.sum(1).clamp_min(1), None


class GatedAttentionPool(nn.Module):
    def __init__(self, dim: int, attention_dim: int):
        super().__init__()
        self.V = nn.Linear(dim, attention_dim)
        self.U = nn.Linear(dim, attention_dim)
        self.w = nn.Linear(attention_dim, 1)

    def forward(self, H, mask):
        e = self.w(torch.tanh(self.V(H)) * torch.sigmoid(self.U(H))).squeeze(-1).float()
        a = torch.softmax(e.masked_fill(~mask, float("-inf")), dim=1)
        z = torch.bmm(a.unsqueeze(1).to(H.dtype), H).squeeze(1)
        return z, a


# ------------------------------------------------------------------------------------------------- output layers
class OrdinalHead(nn.Module):
    """Cumulative-link (proportional-odds) output for K ORDERED classes.

    One severity score s = w.z per bag and K-1 cut-points b_1 > b_2 > ... > b_{K-1} (ordered by construction:
    b_{k+1} = b_k - softplus(d_k) - eps); P(y >= k) = sigmoid(s + b_k). The class probabilities
        p_0 = 1 - sigmoid(s + b_1),  p_k = sigmoid(s + b_k) - sigmoid(s + b_{k+1}),  p_{K-1} = sigmoid(s + b_{K-1})
    are positive and sum to 1. forward() returns their LOGARITHMS, computed stably
    (sigmoid(a) - sigmoid(c) = sigmoid(a) sigmoid(-c) (1 - exp(c - a))), so the rest of the pipeline treats them like
    logits: softmax(log p) = p, and cross-entropy on log p is the likelihood of the ordinal model.
    The same weight w for every threshold is the CORAL design (Cao et al. 2020): one direction of severity, K-1
    numbers for the cut-points, so the smallest class learns from every boundary below it. With K = 2 it is the
    logistic regression on s. Computed in float32 or float64, outside autocast.

    Cut-points start where every class has probability 1/K at s = 0 (b_k = logit((K-k)/K): +-log 2 for K = 3). They
    must be able to MOVE during training: the middle class can only be the most probable one when b_k - b_{k+1} >
    2 log 2, and its probability never exceeds 1 - 2 sigmoid(-(b_k - b_{k+1}) / 2). With the head learning rate
    (1e-4, Adam moves about lr per step) they would stay frozen at their start, so the optimizer gives them their own
    learning rate (train.lr_cutpoints, see cutpoint_parameters).
    """

    def __init__(self, in_dim: int, n_classes: int, dropout: float, eps: float = 1e-4):
        super().__init__()
        if n_classes < 2:
            raise ValueError("an ordinal head needs at least 2 classes")
        self.drop = nn.Dropout(dropout)
        self.score = nn.Linear(in_dim, 1, bias=False)
        self.eps = eps
        k = torch.arange(1, n_classes, dtype=torch.float64)
        cuts = torch.log((n_classes - k) / k)                                  # logit((K - k) / K): uniform start
        gaps = cuts[:-1] - cuts[1:] - eps
        self.first_cut = nn.Parameter(cuts[:1].float())
        self.gaps = nn.Parameter(torch.log(torch.expm1(gaps)).float())        # inverse softplus

    def cutpoint_parameters(self) -> list:
        return [self.first_cut, self.gaps]

    def cutpoints(self, dtype=torch.float32) -> torch.Tensor:
        steps = torch.nn.functional.softplus(self.gaps.to(dtype)) + self.eps
        first = self.first_cut.to(dtype)
        return torch.cat([first, first - torch.cumsum(steps, 0)])

    def cumulative_logits(self, z: torch.Tensor) -> torch.Tensor:
        """(B, K-1): logit of P(y >= k), k = 1..K-1 (non-increasing in k). float32 at least (float64 stays)."""
        dtype = torch.promote_types(z.dtype, torch.float32)
        with torch.autocast(device_type=z.device.type, enabled=False):
            s = torch.nn.functional.linear(self.drop(z).to(dtype), self.score.weight.to(dtype))
            return s + self.cutpoints(dtype).unsqueeze(0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        c = self.cumulative_logits(z)
        logsig = torch.nn.functional.logsigmoid
        with torch.autocast(device_type=z.device.type, enabled=False):
            first = logsig(-c[:, :1])
            last = logsig(c[:, -1:])
            if c.shape[1] == 1:
                return torch.cat([first, last], 1)
            a, b = c[:, :-1], c[:, 1:]
            middle = logsig(a) + logsig(-b) + torch.log(-torch.expm1(b - a))
            return torch.cat([first, middle, last], 1)


def make_head(kind: str, in_dim: int, n_classes: int, dropout: float) -> nn.Module:
    if kind == "softmax":
        return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, n_classes))
    if kind == "ordinal":
        return OrdinalHead(in_dim, n_classes, dropout)
    raise ValueError(f"model.head must be softmax or ordinal, got {kind!r}")


# ------------------------------------------------------------------------------------------------- bag model
class MILModel(nn.Module):
    def __init__(self, encoder: nn.Module, pooling: str, n_classes: int, dropout: float, attention_dim: int,
                 chunk_size: int, grad_checkpoint: bool, head: str = "softmax"):
        super().__init__()
        self.encoder = encoder
        if pooling == "attention":
            self.pool = GatedAttentionPool(encoder.out_dim, attention_dim)
        elif pooling == "mean":
            self.pool = MeanPool()
        else:
            raise ValueError(f"pooling must be 'attention' or 'mean', got {pooling!r}")
        self.pooling = pooling
        self.head = head
        # "logits" of the bag: class logits (softmax) or class log-probabilities (ordinal); softmax of either = p
        self.classifier = make_head(head, encoder.out_dim, n_classes, dropout)
        self.chunk_size = max(int(chunk_size), 1)
        self.grad_checkpoint = bool(grad_checkpoint)

    def encode_slices(self, x: torch.Tensor) -> torch.Tensor:
        """(M, 3, S, S) -> (M, D), chunk by chunk; with checkpointing only one chunk's activations live at a time."""
        out = []
        for i in range(0, x.shape[0], self.chunk_size):
            xc = x[i:i + self.chunk_size]
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                out.append(checkpoint(self.encoder, xc, use_reentrant=False))
            else:
                out.append(self.encoder(xc))
        return torch.cat(out)

    def pool_and_classify(self, emb: torch.Tensor, mask: torch.Tensor) -> dict:
        b, n = mask.shape
        H = emb.new_zeros(b, n, emb.shape[1])
        H[mask] = emb
        z, a = self.pool(H, mask)
        return {"logits": self.classifier(z), "attention": a}

    def cutpoint_parameters(self) -> list:
        """The ordinal head's cut-points (own learning rate, no weight decay); empty for a softmax head."""
        return self.classifier.cutpoint_parameters() if isinstance(self.classifier, OrdinalHead) else []

    def forward(self, images: torch.Tensor, mask: torch.Tensor) -> dict:
        return self.pool_and_classify(self.encode_slices(images[mask]), mask)

    def param_groups(self):
        backbone = {id(p) for p in self.encoder.trunk.backbone_parameters()}
        head = [p for p in self.parameters() if p.requires_grad and id(p) not in backbone]
        return self.encoder.trunk.backbone_parameters(), head
