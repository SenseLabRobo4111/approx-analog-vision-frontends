"""Five lightweight visual odometry models.

All models: (image_a, image_b) -> {"translation": (B, 3), "rotation": (B, 3)}
Rotation is axis-angle representation.
"""

from __future__ import annotations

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
    def __init__(self, in_ch: int, out_ch: int, s: int = 1) -> None:
        super().__init__(
            ConvBN(in_ch, in_ch, 3, s, groups=in_ch),
            ConvBN(in_ch, out_ch, 1, 1, 0),
        )


def _make_encoder(in_ch: int = 3) -> nn.Sequential:
    """Shared lightweight CNN encoder: input -> /16 feature map."""
    return nn.Sequential(
        ConvBN(in_ch, 32, 3, 2),   # /2
        ConvBN(32, 64, 3, 2),      # /4
        DWSConv(64, 64),
        ConvBN(64, 128, 3, 2),     # /8
        DWSConv(128, 128),
        ConvBN(128, 256, 3, 2),    # /16
        DWSConv(256, 256),
    )


def _make_pose_head(in_features: int, out_features: int = 3) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_features, 128),
        nn.ReLU(inplace=True),
        nn.Linear(128, out_features),
    )


# ---------------------------------------------------------------------------
# 1. VODirect — concatenate both images, regress pose
# ---------------------------------------------------------------------------

class VODirect(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _make_encoder(in_ch=6)  # concat 2 RGB images
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.trans_head = _make_pose_head(256)
        self.rot_head = _make_pose_head(256)

    def forward(self, image_a: torch.Tensor, image_b: torch.Tensor) -> dict[str, torch.Tensor]:
        x = torch.cat([image_a, image_b], dim=1)  # (B, 6, H, W)
        feat = self.pool(self.encoder(x)).flatten(1)
        return {"translation": self.trans_head(feat), "rotation": self.rot_head(feat)}


# ---------------------------------------------------------------------------
# 2. VOSiamese — shared encoder + feature difference/product
# ---------------------------------------------------------------------------

class VOSiamese(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _make_encoder(in_ch=3)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.trans_head = _make_pose_head(512)
        self.rot_head = _make_pose_head(512)

    def forward(self, image_a: torch.Tensor, image_b: torch.Tensor) -> dict[str, torch.Tensor]:
        fa = self.pool(self.encoder(image_a)).flatten(1)  # (B, 256)
        fb = self.pool(self.encoder(image_b)).flatten(1)
        feat = torch.cat([fb - fa, fa * fb], dim=1)  # (B, 512)
        return {"translation": self.trans_head(feat), "rotation": self.rot_head(feat)}


# ---------------------------------------------------------------------------
# 3. VOFlowNet — cost volume correlation
# ---------------------------------------------------------------------------

class VOFlowNet(nn.Module):
    def __init__(self, search_range: int = 4) -> None:
        super().__init__()
        self.search_range = search_range
        # Lighter encoder to /4 for cost volume
        self.encoder = nn.Sequential(
            ConvBN(3, 32, 3, 2),
            ConvBN(32, 64, 3, 2),
            DWSConv(64, 64),
        )  # /4 -> 60x80, 64ch
        d = (2 * search_range + 1) ** 2  # 81
        self.cost_net = nn.Sequential(
            ConvBN(d, 128, 3, 2),   # /8
            ConvBN(128, 128, 3, 2), # /16
            DWSConv(128, 256),
            ConvBN(256, 256, 3, 2), # /32
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.trans_head = _make_pose_head(256)
        self.rot_head = _make_pose_head(256)

    def forward(self, image_a: torch.Tensor, image_b: torch.Tensor) -> dict[str, torch.Tensor]:
        fa = self.encoder(image_a)  # (B, 64, 60, 80)
        fb = self.encoder(image_b)
        cost = self._correlation(fa, fb)
        feat = self.pool(self.cost_net(cost)).flatten(1)
        return {"translation": self.trans_head(feat), "rotation": self.rot_head(feat)}

    def _correlation(self, fa: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
        B, C, H, W = fa.shape
        r = self.search_range
        fb_pad = F.pad(fb, [r] * 4, mode="constant", value=0)
        corr = []
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                shifted = fb_pad[:, :, r + dy: r + dy + H, r + dx: r + dx + W]
                corr.append((fa * shifted).sum(dim=1, keepdim=True))
        return torch.cat(corr, dim=1)  # (B, (2r+1)^2, H, W)


# ---------------------------------------------------------------------------
# 4. VORecurrent — shared encoder + GRU
# ---------------------------------------------------------------------------

class VORecurrent(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _make_encoder(in_ch=3)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gru = nn.GRUCell(256, 256)
        self.trans_head = _make_pose_head(256)
        self.rot_head = _make_pose_head(256)

    def forward(self, image_a: torch.Tensor, image_b: torch.Tensor) -> dict[str, torch.Tensor]:
        fa = self.pool(self.encoder(image_a)).flatten(1)  # (B, 256)
        fb = self.pool(self.encoder(image_b)).flatten(1)
        h = self.gru(fb, fa)  # use fa as hidden state, fb as input
        return {"translation": self.trans_head(h), "rotation": self.rot_head(h)}


# ---------------------------------------------------------------------------
# 5. VOCrossAttn — shared encoder + cross-attention
# ---------------------------------------------------------------------------

class VOCrossAttn(nn.Module):
    def __init__(self, d_model: int = 128, nhead: int = 4, num_layers: int = 2) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBN(3, 32, 3, 2),
            ConvBN(32, 64, 3, 2),
            DWSConv(64, 64),
            ConvBN(64, d_model, 3, 2),
            DWSConv(d_model, d_model),
        )  # /8 -> 30x40
        self.row_embed = nn.Parameter(torch.randn(60, d_model // 2))
        self.col_embed = nn.Parameter(torch.randn(80, d_model // 2))
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=0.1, batch_first=True,
        )
        self.cross_attn = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.trans_head = _make_pose_head(d_model)
        self.rot_head = _make_pose_head(d_model)

    def _add_pos(self, feat: torch.Tensor) -> torch.Tensor:
        B, C, H, W = feat.shape
        pos_r = self.row_embed[:H].unsqueeze(1).expand(-1, W, -1)
        pos_c = self.col_embed[:W].unsqueeze(0).expand(H, -1, -1)
        pos = torch.cat([pos_r, pos_c], dim=-1).reshape(1, H * W, C).expand(B, -1, -1)
        tokens = feat.flatten(2).permute(0, 2, 1)  # (B, HW, C)
        return tokens + pos

    def forward(self, image_a: torch.Tensor, image_b: torch.Tensor) -> dict[str, torch.Tensor]:
        fa = self.encoder(image_a)
        fb = self.encoder(image_b)
        tokens_a = self._add_pos(fa)  # query
        tokens_b = self._add_pos(fb)  # memory
        out = self.cross_attn(tokens_a, tokens_b)  # (B, HW, C)
        pooled = self.pool(out.permute(0, 2, 1)).flatten(1)  # (B, C)
        return {"translation": self.trans_head(pooled), "rotation": self.rot_head(pooled)}


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

AVAILABLE_VO_MODELS: dict[str, type[nn.Module]] = {
    "vo_direct": VODirect,
    "vo_siamese": VOSiamese,
    "vo_flownet": VOFlowNet,
    "vo_recurrent": VORecurrent,
    "vo_crossattn": VOCrossAttn,
}


def build_vo_model(name: str) -> nn.Module:
    if name not in AVAILABLE_VO_MODELS:
        raise ValueError(f"Unknown VO model: {name!r}. Choose from {sorted(AVAILABLE_VO_MODELS)}")
    return AVAILABLE_VO_MODELS[name]()
