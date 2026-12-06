"""CenterNet 风格的小型检测器，纯 torch，不依赖 torchvision。

结构：3x3 步长卷积两次把 480x480 压到 1/4（120x120），再叠 3 个残差块和 1 个
膨胀卷积拿上下文，然后三个头（heatmap / wh / offset）。输出分辨率保持 1/4：
轮胎缺陷边长中位数约 121 px，压到 1/8 剩下 15 个格子，小缺陷（12 px）会直接
消失；1/4 是精度和算力的折中（判断，见 report）。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["CenterNetLite", "CenterNetLoss", "count_params", "decode"]


class ConvBNReLU(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1, d: int = 1):
        super().__init__()
        p = d * (k - 1) // 2
        self.conv = nn.Conv2d(cin, cout, k, s, p, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Residual(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.c1 = ConvBNReLU(c, c)
        self.c2 = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.c2(self.c1(x)))


def _head(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, 1, 1, bias=True),
        nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, 1, 0, bias=True),
    )


class CenterNetLite(nn.Module):
    """输出 stride=4 的 heatmap / wh / offset。wh 是特征图尺度上的绝对边长。"""

    stride = 4

    def __init__(self, num_classes: int = 4, width: int = 48, blocks: int = 3):
        super().__init__()
        self.num_classes = num_classes
        self.stem = nn.Sequential(
            ConvBNReLU(3, width, 3, s=2),          # 480 -> 240
            ConvBNReLU(width, width * 2, 3, s=2),  # 240 -> 120
        )
        c = width * 2
        self.body = nn.Sequential(
            *[Residual(c) for _ in range(blocks)],
            ConvBNReLU(c, c, 3, d=2),              # 感受野从 27 扩到 43 格
        )
        self.hm_head = _head(c, num_classes)
        self.wh_head = _head(c, 2)
        self.off_head = _head(c, 2)
        # 初始化成先验概率 0.1，训练前几轮不会被负样本压死（CenterNet 的做法）
        self.hm_head[-1].bias.data.fill_(-2.19)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f = self.body(self.stem(x))
        return {"hm": self.hm_head(f), "wh": self.wh_head(f), "off": self.off_head(f)}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class CenterNetLoss(nn.Module):
    """focal（alpha=2, beta=4）+ L1(wh) * w + L1(offset)，按正样本数归一化。"""

    def __init__(self, wh_weight: float = 0.1, off_weight: float = 1.0,
                 pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.wh_weight = wh_weight
        self.off_weight = off_weight
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None
                             else torch.ones(1))

    def forward(self, out: dict[str, torch.Tensor], tgt: dict[str, torch.Tensor]):
        pred = torch.sigmoid(out["hm"]).clamp(1e-4, 1 - 1e-4)
        gt = tgt["hm"]
        pos = tgt["ind"].unsqueeze(1).expand_as(pred)
        neg = 1.0 - pos
        w = self.pos_weight.view(1, -1, 1, 1).to(pred)      # 逐类正样本权重
        pos_loss = -torch.log(pred) * (1 - pred) ** 2 * pos * w
        neg_loss = -torch.log(1 - pred) * pred**2 * (1 - gt) ** 4 * neg
        npos = (pos * w).sum().clamp(min=1.0)
        hm_loss = (pos_loss.sum() + neg_loss.sum()) / npos

        m = tgt["ind"].unsqueeze(1).expand(-1, 2, -1, -1)
        wh_loss = F.l1_loss(out["wh"] * m, tgt["wh"] * m, reduction="sum") / npos
        off_loss = F.l1_loss(out["off"] * m, tgt["off"] * m, reduction="sum") / npos

        total = hm_loss + self.wh_weight * wh_loss + self.off_weight * off_loss
        return total, {
            "hm": hm_loss.detach(),
            "wh": wh_loss.detach(),
            "off": off_loss.detach(),
        }


@torch.no_grad()
def decode(out: dict[str, torch.Tensor], k: int = 100):
    """heatmap 3x3 max-pool 去重后取 top-k，返回 (score, cls, cx, cy, w, h)，单位像素。"""
    hm = torch.sigmoid(out["hm"])
    keep = (F.max_pool2d(hm, 3, 1, 1) == hm).float()
    hm = hm * keep
    b, c, h, w = hm.shape
    flat = hm.view(b, -1)
    k = min(k, flat.shape[1])
    score, idx = flat.topk(k, dim=1)
    cls = idx // (h * w)
    rem = idx % (h * w)
    ys = (rem // w).float()
    xs = (rem % w).float()
    wh = out["wh"].view(b, 2, -1).permute(0, 2, 1)      # b, HW, 2
    off = out["off"].view(b, 2, -1).permute(0, 2, 1)
    wh = wh.gather(1, rem.unsqueeze(-1).expand(-1, -1, 2))
    off = off.gather(1, rem.unsqueeze(-1).expand(-1, -1, 2))
    s = float(CenterNetLite.stride)
    cx = (xs + off[..., 0]) * s
    cy = (ys + off[..., 1]) * s
    # 边长下限 1 px：wh 头未训练时可能给出负值，解码层兜住，不让下游拿到负面积框
    w = (wh[..., 0] * s).clamp(min=1.0)
    h = (wh[..., 1] * s).clamp(min=1.0)
    return score, cls, cx, cy, w, h
