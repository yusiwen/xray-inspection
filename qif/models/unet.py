"""UNet and its loss, moved verbatim from labs/11-segmentation-train.

The architecture is the teaching artifact's, down to `eps=1.0` in the soft Dice
term; P1 does not generalise models, it moves them.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_block(ci, co):
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
        nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """3 下 3 上，base=16（16/32/64/128）。输出单通道 logit，与输入同尺寸。"""

    def __init__(self, base: int = 16, in_ch: int = 3):
        super().__init__()
        self.e1 = conv_block(in_ch, base)
        self.e2 = conv_block(base, base * 2)
        self.e3 = conv_block(base * 2, base * 4)
        self.b = conv_block(base * 4, base * 8)
        self.d3 = conv_block(base * 8 + base * 4, base * 4)
        self.d2 = conv_block(base * 4 + base * 2, base * 2)
        self.d1 = conv_block(base * 2 + base, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(F.max_pool2d(s1, 2))
        s3 = self.e3(F.max_pool2d(s2, 2))
        b = self.b(F.max_pool2d(s3, 2))
        u = F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)
        u = self.d3(torch.cat([u, s3], 1))
        u = F.interpolate(u, scale_factor=2, mode="bilinear", align_corners=False)
        u = self.d2(torch.cat([u, s2], 1))
        u = F.interpolate(u, scale_factor=2, mode="bilinear", align_corners=False)
        u = self.d1(torch.cat([u, s1], 1))
        return self.out(u)


def seg_loss(logit, target, eps: float = 1.0):
    """BCE + soft Dice，各 0.5。前景 <1% 时单用 BCE 会退化成全零（第 18 章）。"""
    bce = F.binary_cross_entropy_with_logits(logit, target)
    p = torch.sigmoid(logit)
    dims = (1, 2, 3)
    inter = (p * target).sum(dims)
    dice = 1.0 - ((2 * inter + eps) / (p.sum(dims) + target.sum(dims) + eps)).mean()
    return 0.5 * bce + 0.5 * dice


# ----------------------------------------------------------------------------- inference
