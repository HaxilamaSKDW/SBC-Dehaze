import os
from typing import Optional, Union

import torch
import torch.nn as nn


class ResNet152FeatureExtractor(nn.Module):
    def __init__(self, weights: Optional[Union[str, bool]] = 'imagenet', requires_grad: bool = False):
        super().__init__()
        try:
            from torchvision.models import ResNet152_Weights, resnet152
        except Exception as exc:
            raise ImportError('Contrastive loss requires a working torchvision installation compatible with PyTorch.') from exc

        if isinstance(weights, str) and os.path.isfile(weights):
            backbone = resnet152(weights=None)
            state = torch.load(weights, map_location='cpu')
            if isinstance(state, dict) and 'state_dict' in state:
                state = state['state_dict']
            cleaned = {k.replace('module.', ''): v for k, v in state.items()}
            backbone.load_state_dict(cleaned, strict=False)
        else:
            if weights in (None, False, '', 'none', 'None'):
                tv_weights = None
            elif isinstance(weights, str) and weights.lower() == 'imagenet':
                tv_weights = ResNet152_Weights.IMAGENET1K_V2
            else:
                tv_weights = ResNet152_Weights.DEFAULT
            backbone = resnet152(weights=tv_weights)

        children = list(backbone.children())
        self.slice1 = nn.Sequential(*children[:-5])
        self.slice2 = nn.Sequential(*children[-5:-4])
        self.slice3 = nn.Sequential(*children[-4:-3])
        self.slice4 = nn.Sequential(*children[-3:-2])

        if not requires_grad:
            for p in self.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor):
        h1 = self.slice1(x)
        h2 = self.slice2(h1)
        h3 = self.slice3(h2)
        h4 = self.slice4(h3)
        return [h1, h2, h3, h4]


class ContrastLossRes(nn.Module):
    def __init__(self, feature_weights=None, backbone_weights: Optional[Union[str, bool]] = 'imagenet', ablation: bool = False):
        super().__init__()
        self.backbone = ResNet152FeatureExtractor(weights=backbone_weights)
        self.l1 = nn.L1Loss()
        self.weights = feature_weights or [1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0]
        self.ablation = ablation

    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
        a_feats = self.backbone(anchor)
        p_feats = self.backbone(positive)
        n_feats = self.backbone(negative)

        loss = anchor.new_tensor(0.0)
        for idx, (af, pf, nf) in enumerate(zip(a_feats, p_feats, n_feats)):
            d_ap = self.l1(af, pf.detach())
            if self.ablation:
                contrastive = d_ap
            else:
                d_an = self.l1(af, nf.detach())
                contrastive = d_ap / (d_an + 1e-7)
            loss = loss + float(self.weights[idx]) * contrastive
        return loss
