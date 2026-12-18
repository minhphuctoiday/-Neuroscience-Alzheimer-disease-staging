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
pooling -> z (B, D) -> Dropout -> Linear -> logits (B, K).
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


# ------------------------------------------------------------------------------------------------- bag model
class MILModel(nn.Module):
    def __init__(self, encoder: nn.Module, pooling: str, n_classes: int, dropout: float, attention_dim: int,
                 chunk_size: int, grad_checkpoint: bool):
        super().__init__()
        self.encoder = encoder
        if pooling == "attention":
            self.pool = GatedAttentionPool(encoder.out_dim, attention_dim)
        elif pooling == "mean":
            self.pool = MeanPool()
        else:
            raise ValueError(f"pooling must be 'attention' or 'mean', got {pooling!r}")
        self.pooling = pooling
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(encoder.out_dim, n_classes))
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

    def forward(self, images: torch.Tensor, mask: torch.Tensor) -> dict:
        return self.pool_and_classify(self.encode_slices(images[mask]), mask)

    def param_groups(self):
        backbone = {id(p) for p in self.encoder.trunk.backbone_parameters()}
        head = [p for p in self.parameters() if p.requires_grad and id(p) not in backbone]
        return self.encoder.trunk.backbone_parameters(), head
