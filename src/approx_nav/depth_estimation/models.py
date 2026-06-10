"""Five lightweight monocular depth estimation models.

All models: (B, 3, 240, 320) -> {"depth": (B, 1, 240, 320)}
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ConvBN(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1,
                 p: int | None = None, groups: int = 1) -> None:
        if p is None:
            p = k // 2
        super().__init__(
            nn.Conv2d(in_ch, out_ch, k, s, p, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class DWSConv(nn.Sequential):
    """Depth-wise separable convolution."""
    def __init__(self, in_ch: int, out_ch: int, s: int = 1) -> None:
        super().__init__(
            ConvBN(in_ch, in_ch, 3, s, groups=in_ch),
            ConvBN(in_ch, out_ch, 1, 1, 0),
        )


class InvertedResidual(nn.Module):
    """MobileNetV2-style inverted residual block."""
    def __init__(self, in_ch: int, out_ch: int, s: int = 1, expand: int = 4) -> None:
        super().__init__()
        mid = in_ch * expand
        self.use_res = (s == 1 and in_ch == out_ch)
        self.conv = nn.Sequential(
            ConvBN(in_ch, mid, 1, 1, 0),
            ConvBN(mid, mid, 3, s, groups=mid),
            nn.Conv2d(mid, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        return out + x if self.use_res else out


def _upsample_cat(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
    """Upsample x to match skip and concatenate."""
    if x.shape[2:] != skip.shape[2:]:
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
    return torch.cat([x, skip], dim=1)


# ---------------------------------------------------------------------------
# 1. DepthUNet — vanilla encoder-decoder with skip connections
# ---------------------------------------------------------------------------

class DepthUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Encoder
        self.enc1 = ConvBN(3, 32, 3, 2)       # /2
        self.enc2 = ConvBN(32, 64, 3, 2)      # /4
        self.enc3 = nn.Sequential(ConvBN(64, 128, 3, 2), ConvBN(128, 128))   # /8
        self.enc4 = nn.Sequential(ConvBN(128, 256, 3, 2), ConvBN(256, 256))  # /16
        # Decoder
        self.dec4 = ConvBN(256 + 128, 128, 3)
        self.dec3 = ConvBN(128 + 64, 64, 3)
        self.dec2 = ConvBN(64 + 32, 32, 3)
        self.head = nn.Sequential(nn.Conv2d(32, 1, 1), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        e1 = self.enc1(x)   # /2
        e2 = self.enc2(e1)  # /4
        e3 = self.enc3(e2)  # /8
        e4 = self.enc4(e3)  # /16

        d4 = self.dec4(_upsample_cat(e4, e3))  # /8
        d3 = self.dec3(_upsample_cat(d4, e2))  # /4
        d2 = self.dec2(_upsample_cat(d3, e1))  # /2
        out = F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False)
        return {"depth": self.head(out)}


# ---------------------------------------------------------------------------
# 2. DepthDWSNet — depthwise-separable + ASPP-lite
# ---------------------------------------------------------------------------

class ASPPLite(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.b0 = ConvBN(in_ch, out_ch, 1, 1, 0)
        self.b1 = DWSConv(in_ch, out_ch)
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, 1, 6, dilation=6, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch), nn.ReLU(inplace=True),
            ConvBN(in_ch, out_ch, 1, 1, 0),
        )
        self.gap = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvBN(in_ch, out_ch, 1, 1, 0),
        )
        self.project = ConvBN(out_ch * 4, out_ch, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b0 = self.b0(x)
        b1 = self.b1(x)
        b2 = self.b2(x)
        b3 = F.interpolate(self.gap(x), size=x.shape[2:], mode="bilinear", align_corners=False)
        return self.project(torch.cat([b0, b1, b2, b3], dim=1))


class DepthDWSNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc1 = DWSConv(3, 24, s=2)
        self.enc2 = DWSConv(24, 48, s=2)
        self.enc3 = nn.Sequential(DWSConv(48, 96, s=2), DWSConv(96, 96))
        self.enc4 = nn.Sequential(DWSConv(96, 128, s=2), DWSConv(128, 128))
        self.aspp = ASPPLite(128, 64)
        self.dec3 = DWSConv(64 + 96, 48)
        self.dec2 = DWSConv(48 + 48, 24)
        self.dec1 = DWSConv(24 + 24, 16)
        self.head = nn.Sequential(nn.Conv2d(16, 1, 1), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.aspp(e4)
        d3 = self.dec3(_upsample_cat(b, e3))
        d2 = self.dec2(_upsample_cat(d3, e2))
        d1 = self.dec1(_upsample_cat(d2, e1))
        out = F.interpolate(d1, scale_factor=2, mode="bilinear", align_corners=False)
        return {"depth": self.head(out)}


# ---------------------------------------------------------------------------
# 3. DepthResNet — inverted residual encoder + FPN-style decoder
# ---------------------------------------------------------------------------

class DepthResNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = ConvBN(3, 16, 3, 2)
        self.stage1 = nn.Sequential(InvertedResidual(16, 24, s=2), InvertedResidual(24, 24))
        self.stage2 = nn.Sequential(InvertedResidual(24, 48, s=2), InvertedResidual(48, 48))
        self.stage3 = nn.Sequential(InvertedResidual(48, 96, s=2), InvertedResidual(96, 96))
        # FPN laterals – all project to a unified FPN width (48)
        fpn_ch = 48
        self.lat3 = nn.Conv2d(96, fpn_ch, 1, bias=False)
        self.lat2 = nn.Conv2d(48, fpn_ch, 1, bias=False)
        self.lat1 = nn.Conv2d(24, fpn_ch, 1, bias=False)
        self.smooth3 = ConvBN(fpn_ch, fpn_ch)
        self.smooth2 = ConvBN(fpn_ch, fpn_ch)
        self.smooth1 = ConvBN(fpn_ch, fpn_ch)
        self.head = nn.Sequential(nn.Conv2d(fpn_ch, 1, 1), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        s0 = self.stem(x)     # /2
        s1 = self.stage1(s0)  # /4
        s2 = self.stage2(s1)  # /8
        s3 = self.stage3(s2)  # /16

        p3 = self.smooth3(self.lat3(s3))
        p2 = self.smooth2(self.lat2(s2) + F.interpolate(p3, size=s2.shape[2:], mode="bilinear", align_corners=False))
        p1 = self.smooth1(self.lat1(s1) + F.interpolate(p2, size=s1.shape[2:], mode="bilinear", align_corners=False))
        out = F.interpolate(p1, scale_factor=4, mode="bilinear", align_corners=False)
        return {"depth": self.head(out)}


# ---------------------------------------------------------------------------
# 4. DepthHRNet — multi-resolution parallel branches
# ---------------------------------------------------------------------------

class _FuseBlock(nn.Module):
    """Cross-branch fusion for HRNet."""
    def __init__(self, channels: list[int]) -> None:
        super().__init__()
        self.n = len(channels)
        self.projects = nn.ModuleList()
        for i in range(self.n):
            row = nn.ModuleList()
            for j in range(self.n):
                if i == j:
                    row.append(nn.Identity())
                elif i < j:
                    row.append(nn.Sequential(
                        nn.Conv2d(channels[j], channels[i], 1, bias=False),
                        nn.BatchNorm2d(channels[i]),
                    ))
                else:
                    row.append(nn.Sequential(
                        nn.Conv2d(channels[j], channels[i], 1, bias=False),
                        nn.BatchNorm2d(channels[i]),
                    ))
            self.projects.append(row)

    def forward(self, xs: list[torch.Tensor]) -> list[torch.Tensor]:
        outs = []
        for i in range(self.n):
            s = None
            for j in range(self.n):
                feat = self.projects[i][j](xs[j])
                if feat.shape[2:] != xs[i].shape[2:]:
                    feat = F.interpolate(feat, size=xs[i].shape[2:], mode="bilinear", align_corners=False)
                s = feat if s is None else s + feat
            outs.append(F.relu(s, inplace=True))
        return outs


class DepthHRNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        chs = [32, 64, 128]
        self.stem = ConvBN(3, 32, 3, 2)  # /2
        self.branch_init_1 = ConvBN(32, 64, 3, 2)   # /4
        self.branch_init_2 = ConvBN(64, 128, 3, 2)   # /8
        self.block0 = nn.ModuleList([ConvBN(c, c) for c in chs])
        self.fuse0 = _FuseBlock(chs)
        self.block1 = nn.ModuleList([ConvBN(c, c) for c in chs])
        self.fuse1 = _FuseBlock(chs)
        total_ch = sum(chs)
        self.merge = ConvBN(total_ch, 64, 1, 1, 0)
        self.head = nn.Sequential(nn.Conv2d(64, 1, 1), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        b0 = self.stem(x)              # /2, 32ch
        b1 = self.branch_init_1(b0)    # /4, 64ch
        b2 = self.branch_init_2(b1)    # /8, 128ch
        branches = [b0, b1, b2]

        branches = [blk(b) for blk, b in zip(self.block0, branches)]
        branches = self.fuse0(branches)
        branches = [blk(b) for blk, b in zip(self.block1, branches)]
        branches = self.fuse1(branches)

        target_size = branches[0].shape[2:]
        aligned = [
            F.interpolate(b, size=target_size, mode="bilinear", align_corners=False)
            if b.shape[2:] != target_size else b
            for b in branches
        ]
        merged = self.merge(torch.cat(aligned, dim=1))
        out = F.interpolate(merged, scale_factor=2, mode="bilinear", align_corners=False)
        return {"depth": self.head(out)}


# ---------------------------------------------------------------------------
# 5. DepthTransformer — CNN backbone + transformer encoder + upsample
# ---------------------------------------------------------------------------

class DepthTransformer(nn.Module):
    def __init__(self, d_model: int = 128, nhead: int = 4, num_layers: int = 2) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            ConvBN(3, 32, 3, 2),
            ConvBN(32, 64, 3, 2),
            DWSConv(64, 64),
            ConvBN(64, d_model, 3, 2),
            DWSConv(d_model, d_model),
        )  # /8 -> 30x40
        self.row_embed = nn.Parameter(torch.randn(60, d_model // 2))
        self.col_embed = nn.Parameter(torch.randn(80, d_model // 2))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=0.1, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(d_model, 64, 4, 2, 1),  # /4
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),       # /2
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),       # /1
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(nn.Conv2d(16, 1, 1), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.backbone(x)  # (B, C, H', W')
        B, C, H, W = feat.shape
        # positional encoding
        pos_r = self.row_embed[:H].unsqueeze(1).expand(-1, W, -1)
        pos_c = self.col_embed[:W].unsqueeze(0).expand(H, -1, -1)
        pos = torch.cat([pos_r, pos_c], dim=-1).reshape(H * W, C).unsqueeze(0).expand(B, -1, -1)
        tokens = feat.flatten(2).permute(0, 2, 1) + pos  # (B, HW, C)
        tokens = self.transformer(tokens)
        feat_out = tokens.permute(0, 2, 1).reshape(B, C, H, W)
        decoded = self.decoder(feat_out)
        return {"depth": self.head(decoded)}


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

AVAILABLE_DEPTH_MODELS: dict[str, type[nn.Module]] = {
    "depth_unet": DepthUNet,
    "depth_dwsnet": DepthDWSNet,
    "depth_resnet": DepthResNet,
    "depth_hrnet": DepthHRNet,
    "depth_transformer": DepthTransformer,
}


def build_depth_model(name: str) -> nn.Module:
    if name not in AVAILABLE_DEPTH_MODELS:
        raise ValueError(f"Unknown depth model: {name!r}. Choose from {sorted(AVAILABLE_DEPTH_MODELS)}")
    return AVAILABLE_DEPTH_MODELS[name]()
