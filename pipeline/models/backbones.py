"""torchvision ResNet as named stages: stem (conv1, bn1, relu, maxpool), layer1, layer2, layer3, layer4.

Shapes for a (M, 3, S, S) input (ResNet50, S = 224):
  stem (M, 64, 56, 56) -> layer1 (M, 256, 56, 56) -> layer2 (M, 512, 28, 28) -> layer3 (M, 1024, 14, 14)
  -> layer4 (M, 2048, 7, 7)        [spatial side = S / 4, S / 4, S / 8, S / 16, S / 32]

- Frozen stages (model.freeze) get requires_grad=False; the leading frozen stages also run under no_grad, so their
  activations (the largest ones, at S / 4) are never stored for backward.
- freeze_bn keeps every BatchNorm in eval mode (ImageNet statistics): with bags of one or two patients, batch
  statistics would be patient-specific and differ between training and evaluation. It also makes each slice's output
  independent of the other slices in the batch, which is what makes chunked encoding exact.
- forward_from(stage, tensor) continues the network from a stage output: Grad-CAM uses it to differentiate the score
  with respect to that stage's activations.
"""
from __future__ import annotations

import torch
import torchvision
from torch import nn


def _out_channels(module: nn.Module) -> int:
    convs = [m for m in module.modules() if isinstance(m, nn.Conv2d)]
    return convs[-1].out_channels


class ResNetTrunk(nn.Module):
    def __init__(self, arch: str, pretrained: bool, weights_name: str = None, pretrained_path=None,
                 freeze=(), freeze_bn: bool = True):
        super().__init__()
        if not hasattr(torchvision.models, arch) or not arch.startswith("resnet"):
            raise ValueError(f"model.backbone must be a torchvision ResNet, got {arch!r}")
        weights = None
        if pretrained and not pretrained_path:
            weights = torchvision.models.get_model_weights(arch)[weights_name]
        net = getattr(torchvision.models, arch)(weights=weights)
        if pretrained and pretrained_path:
            net.load_state_dict(torch.load(pretrained_path, map_location="cpu", weights_only=True))
        self.stages = nn.ModuleDict({
            "stem": nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool),
            "layer1": net.layer1, "layer2": net.layer2, "layer3": net.layer3, "layer4": net.layer4,
        })
        self.order = list(self.stages.keys())
        self.channels = {name: _out_channels(stage) for name, stage in self.stages.items()}
        unknown = sorted(set(freeze) - set(self.order))
        if unknown:
            raise ValueError(f"model.freeze: unknown stages {unknown} (stages: {self.order})")
        for name in freeze:
            for p in self.stages[name].parameters():
                p.requires_grad_(False)
        self.frozen = tuple(freeze)
        self.n_frozen_prefix = 0
        for name in self.order:
            if name not in freeze:
                break
            self.n_frozen_prefix += 1
        self.freeze_bn = freeze_bn

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def _last(self, taps) -> int:
        bad = sorted(set(taps) - set(self.order))
        if bad:
            raise ValueError(f"unknown stages {bad} (stages: {self.order})")
        return max(self.order.index(t) for t in taps)

    def forward(self, x: torch.Tensor, taps=("layer4",)) -> dict:
        feats, h = {}, x
        for i, name in enumerate(self.order[: self._last(taps) + 1]):
            if i < self.n_frozen_prefix:
                with torch.no_grad():
                    h = self.stages[name](h)
            else:
                h = self.stages[name](h)
            if name in taps:
                feats[name] = h
        return feats

    def forward_from(self, start: str, h: torch.Tensor, taps) -> dict:
        """Outputs of the stages in `taps` given the output `h` of stage `start` (start itself returned as is)."""
        feats = {start: h} if start in taps else {}
        i0 = self.order.index(start)
        last = self._last(taps)
        for name in self.order[i0 + 1: last + 1]:
            h = self.stages[name](h)
            if name in taps:
                feats[name] = h
        return feats

    def backbone_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
