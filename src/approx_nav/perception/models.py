from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ConvBNAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
        activation: type[nn.Module] = nn.ReLU,
    ) -> None:
        if padding is None:
            padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            activation(inplace=True),
        )


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvBNAct(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                groups=in_channels,
            ),
            ConvBNAct(in_channels, out_channels, kernel_size=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class InvertedResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expansion_ratio: int = 6,
    ) -> None:
        super().__init__()
        hidden_channels = max(in_channels, in_channels * expansion_ratio)
        self.use_residual = stride == 1 and in_channels == out_channels
        self.block = nn.Sequential(
            ConvBNAct(in_channels, hidden_channels, kernel_size=1, padding=0),
            ConvBNAct(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                stride=stride,
                groups=hidden_channels,
            ),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.block(x)
        if self.use_residual:
            features = features + x
        return self.activation(features)


class PyramidPoolingModule(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, pool_bins: tuple[int, ...]) -> None:
        super().__init__()
        self.paths = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(bin_size),
                    ConvBNAct(in_channels, out_channels, kernel_size=1, padding=0),
                )
                for bin_size in pool_bins
            ]
        )
        self.projection = ConvBNAct(
            in_channels + len(pool_bins) * out_channels,
            in_channels,
            kernel_size=1,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [x]
        spatial_size = x.shape[2:]
        for path in self.paths:
            pooled = path(x)
            features.append(F.interpolate(pooled, size=spatial_size, mode="bilinear", align_corners=False))
        return self.projection(torch.cat(features, dim=1))


class InitialBlock(nn.Module):
    def __init__(self, out_channels: int = 16) -> None:
        super().__init__()
        if out_channels < 4:
            raise ValueError("out_channels must be at least 4.")
        self.conv = nn.Conv2d(
            3,
            out_channels - 3,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False,
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.PReLU(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = torch.cat((self.conv(x), self.pool(x)), dim=1)
        return self.activation(self.batch_norm(features))


class RegularBottleneck(nn.Module):
    def __init__(
        self,
        channels: int,
        internal_ratio: int = 4,
        dilation: int = 1,
        dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        internal_channels = max(4, channels // internal_ratio)
        self.block = nn.Sequential(
            nn.Conv2d(channels, internal_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(internal_channels),
            nn.PReLU(internal_channels),
            nn.Conv2d(
                internal_channels,
                internal_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(internal_channels),
            nn.PReLU(internal_channels),
            nn.Conv2d(internal_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Dropout2d(p=dropout_p),
        )
        self.activation = nn.PReLU(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.block(x))


class DownsampleBottleneck(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout_p: float = 0.1) -> None:
        super().__init__()
        internal_channels = max(8, out_channels // 4)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, internal_channels, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(internal_channels),
            nn.PReLU(internal_channels),
            nn.Conv2d(internal_channels, internal_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(internal_channels),
            nn.PReLU(internal_channels),
            nn.Conv2d(internal_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Dropout2d(p=dropout_p),
        )
        self.out_channels = out_channels
        self.activation = nn.PReLU(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.pool(x)
        if residual.shape[1] < self.out_channels:
            padding = residual.new_zeros(
                residual.shape[0],
                self.out_channels - residual.shape[1],
                residual.shape[2],
                residual.shape[3],
            )
            residual = torch.cat((residual, padding), dim=1)
        elif residual.shape[1] > self.out_channels:
            residual = residual[:, : self.out_channels]
        return self.activation(residual + self.block(x))


class UpsampleBottleneck(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout_p: float = 0.1) -> None:
        super().__init__()
        internal_channels = max(8, out_channels // 2)
        self.residual_projection = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, internal_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(internal_channels),
            nn.PReLU(internal_channels),
            nn.Conv2d(internal_channels, internal_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(internal_channels),
            nn.PReLU(internal_channels),
            nn.Conv2d(internal_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Dropout2d(p=dropout_p),
        )
        self.activation = nn.PReLU(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = F.interpolate(
            self.residual_projection(x),
            scale_factor=2.0,
            mode="bilinear",
            align_corners=False,
        )
        features = self.block(F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False))
        return self.activation(residual + features)


class ENetFreeSpace(nn.Module):
    """Small ENet-style encoder-decoder for binary free-space segmentation."""

    def __init__(self) -> None:
        super().__init__()
        self.initial = InitialBlock(out_channels=16)
        self.encoder_stage1 = nn.Sequential(
            DownsampleBottleneck(16, 32, dropout_p=0.01),
            RegularBottleneck(32, dropout_p=0.01),
            RegularBottleneck(32, dilation=2, dropout_p=0.01),
        )
        self.encoder_stage2 = nn.Sequential(
            DownsampleBottleneck(32, 64, dropout_p=0.1),
            RegularBottleneck(64, dropout_p=0.1),
            RegularBottleneck(64, dilation=2, dropout_p=0.1),
            RegularBottleneck(64, dilation=4, dropout_p=0.1),
        )
        self.decoder_stage1 = nn.Sequential(
            UpsampleBottleneck(64, 32, dropout_p=0.1),
            RegularBottleneck(32, dropout_p=0.01),
            RegularBottleneck(32, dropout_p=0.01),
        )
        self.decoder_stage2 = nn.Sequential(
            UpsampleBottleneck(32, 16, dropout_p=0.01),
            RegularBottleneck(16, dropout_p=0.01),
        )
        self.classifier = nn.Sequential(
            nn.ConvTranspose2d(16, 8, kernel_size=2, stride=2),
            nn.PReLU(8),
            nn.Conv2d(8, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.initial(x)
        features = self.encoder_stage1(features)
        features = self.encoder_stage2(features)
        features = self.decoder_stage1(features)
        features = self.decoder_stage2(features)
        return self.classifier(features)


class FastSCNNLearningToDownsample(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvBNAct(3, 32, kernel_size=3, stride=2),
            DepthwiseSeparableConv(32, 48, stride=2),
            DepthwiseSeparableConv(48, 64, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FastSCNNGlobalFeatureExtractor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Sequential(
            InvertedResidualBlock(64, 64, stride=2, expansion_ratio=6),
            InvertedResidualBlock(64, 64, stride=1, expansion_ratio=6),
            InvertedResidualBlock(64, 96, stride=2, expansion_ratio=6),
            InvertedResidualBlock(96, 96, stride=1, expansion_ratio=6),
            InvertedResidualBlock(96, 128, stride=1, expansion_ratio=6),
            PyramidPoolingModule(128, 32, pool_bins=(1, 2, 3, 6)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FastSCNNFeatureFusion(nn.Module):
    def __init__(self, low_channels: int = 64, high_channels: int = 128, out_channels: int = 128) -> None:
        super().__init__()
        self.low_projection = ConvBNAct(low_channels, out_channels, kernel_size=1, padding=0)
        self.high_projection = nn.Sequential(
            ConvBNAct(high_channels, out_channels, kernel_size=1, padding=0),
            ConvBNAct(out_channels, out_channels, kernel_size=3, groups=out_channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, low_resolution: torch.Tensor, high_resolution: torch.Tensor) -> torch.Tensor:
        high = F.interpolate(
            self.high_projection(high_resolution),
            size=low_resolution.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        low = self.low_projection(low_resolution)
        return self.activation(low + high)


class FastSCNNClassifier(nn.Module):
    def __init__(self, in_channels: int = 128, hidden_channels: int = 96) -> None:
        super().__init__()
        self.block = nn.Sequential(
            DepthwiseSeparableConv(in_channels, hidden_channels),
            DepthwiseSeparableConv(hidden_channels, hidden_channels),
            nn.Dropout2d(p=0.1),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        logits = self.block(x)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class FastSCNNFreeSpace(nn.Module):
    """Fast-SCNN-inspired lightweight segmentation baseline."""

    def __init__(self) -> None:
        super().__init__()
        self.learning_to_downsample = FastSCNNLearningToDownsample()
        self.global_feature_extractor = FastSCNNGlobalFeatureExtractor()
        self.feature_fusion = FastSCNNFeatureFusion()
        self.classifier = FastSCNNClassifier()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]
        low_resolution = self.learning_to_downsample(x)
        high_resolution = self.global_feature_extractor(low_resolution)
        fused = self.feature_fusion(low_resolution, high_resolution)
        return self.classifier(fused, output_size=input_size)


class GatherExpansionLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, expansion_ratio: int = 6) -> None:
        super().__init__()
        hidden_channels = max(out_channels, in_channels * expansion_ratio)
        self.stride = stride
        self.use_residual = stride == 1 and in_channels == out_channels
        self.main = nn.Sequential(
            ConvBNAct(in_channels, hidden_channels, kernel_size=3, stride=1),
            ConvBNAct(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                stride=stride,
                groups=hidden_channels,
            ),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        if self.use_residual:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                ConvBNAct(
                    in_channels,
                    in_channels,
                    kernel_size=3,
                    stride=stride,
                    groups=in_channels,
                ),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.main(x) + self.shortcut(x))


class BiSeNetV2Stem(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = ConvBNAct(3, 16, kernel_size=3, stride=2)
        self.left = nn.Sequential(
            ConvBNAct(16, 8, kernel_size=1, padding=0),
            ConvBNAct(8, 16, kernel_size=3, stride=2),
        )
        self.right = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.fusion = ConvBNAct(32, 16, kernel_size=3, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv(x)
        return self.fusion(torch.cat((self.left(features), self.right(features)), dim=1))


class ContextEmbeddingBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.project = ConvBNAct(channels, channels, kernel_size=1, padding=0)
        self.refine = ConvBNAct(channels, channels, kernel_size=3, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.project(self.pool(x))
        pooled = F.interpolate(pooled, size=x.shape[2:], mode="bilinear", align_corners=False)
        return self.refine(x + pooled)


class BilateralGuidedAggregation(nn.Module):
    def __init__(self, detail_channels: int, semantic_channels: int, out_channels: int) -> None:
        super().__init__()
        self.detail_projection = ConvBNAct(detail_channels, out_channels, kernel_size=3, stride=1)
        self.semantic_projection = ConvBNAct(semantic_channels, out_channels, kernel_size=3, stride=1)
        self.gate = nn.Sequential(
            ConvBNAct(out_channels, out_channels, kernel_size=3, stride=1),
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.output = ConvBNAct(out_channels, out_channels, kernel_size=3, stride=1)

    def forward(self, detail: torch.Tensor, semantic: torch.Tensor) -> torch.Tensor:
        semantic_up = F.interpolate(
            self.semantic_projection(semantic),
            size=detail.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        detail_features = self.detail_projection(detail)
        fused = detail_features * self.gate(semantic_up) + semantic_up
        return self.output(fused)


class SegmentHead(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 64) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvBNAct(in_channels, hidden_channels, kernel_size=3, stride=1),
            nn.Dropout2d(p=0.1),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        logits = self.block(x)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class BiSeNetV2SmallFreeSpace(nn.Module):
    """BiSeNetV2-inspired small baseline tuned for easy CPU training."""

    def __init__(self) -> None:
        super().__init__()
        self.detail_branch = nn.Sequential(
            ConvBNAct(3, 32, kernel_size=3, stride=2),
            ConvBNAct(32, 32, kernel_size=3, stride=1),
            ConvBNAct(32, 48, kernel_size=3, stride=2),
            ConvBNAct(48, 48, kernel_size=3, stride=1),
            ConvBNAct(48, 64, kernel_size=3, stride=2),
            ConvBNAct(64, 64, kernel_size=3, stride=1),
        )
        self.semantic_stem = BiSeNetV2Stem()
        self.semantic_stage3 = nn.Sequential(
            GatherExpansionLayer(16, 32, stride=2, expansion_ratio=6),
            GatherExpansionLayer(32, 32, stride=1, expansion_ratio=6),
        )
        self.semantic_stage4 = nn.Sequential(
            GatherExpansionLayer(32, 64, stride=2, expansion_ratio=6),
            GatherExpansionLayer(64, 64, stride=1, expansion_ratio=6),
        )
        self.semantic_stage5 = nn.Sequential(
            GatherExpansionLayer(64, 96, stride=2, expansion_ratio=6),
            GatherExpansionLayer(96, 96, stride=1, expansion_ratio=6),
            ContextEmbeddingBlock(96),
        )
        self.bga = BilateralGuidedAggregation(detail_channels=64, semantic_channels=96, out_channels=128)
        self.head = SegmentHead(in_channels=128, hidden_channels=96)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]
        detail = self.detail_branch(x)
        semantic = self.semantic_stem(x)
        semantic = self.semantic_stage3(semantic)
        semantic = self.semantic_stage4(semantic)
        semantic = self.semantic_stage5(semantic)
        fused = self.bga(detail, semantic)
        return self.head(fused, output_size=input_size)


# ---------------------------------------------------------------------------
# TopFormer — Token Pyramid + lightweight CNN for segmentation
# ---------------------------------------------------------------------------

class _TokenPyramidAttention(nn.Module):
    """Simplified multi-head self-attention on pooled token pyramids."""

    def __init__(self, dim: int, num_heads: int = 4, qkv_bias: bool = True) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        residual = x
        x = self.norm(x)
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return residual + self.proj(x)


class _TokenPyramidFFN(nn.Module):
    def __init__(self, dim: int, expansion: int = 4) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * expansion)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * expansion, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        return residual + self.fc2(self.act(self.fc1(x)))


class _TopFormerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.attn = _TokenPyramidAttention(dim, num_heads)
        self.ffn = _TokenPyramidFFN(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(self.attn(x))


class TopFormerFreeSpace(nn.Module):
    """TopFormer-inspired: lightweight CNN backbone + token pyramid transformer.

    CNN extracts multi-scale features, which are pooled into tokens for
    transformer processing, then injected back for dense prediction.
    """

    def __init__(self, embed_dim: int = 128, num_heads: int = 4, depth: int = 2) -> None:
        super().__init__()
        # Lightweight CNN backbone (stride 2/4/8)
        self.stage1 = nn.Sequential(
            ConvBNAct(3, 32, 3, stride=2),
            DepthwiseSeparableConv(32, 32),
        )  # /2
        self.stage2 = nn.Sequential(
            DepthwiseSeparableConv(32, 64, stride=2),
            InvertedResidualBlock(64, 64, expansion_ratio=4),
        )  # /4
        self.stage3 = nn.Sequential(
            DepthwiseSeparableConv(64, 96, stride=2),
            InvertedResidualBlock(96, 96, expansion_ratio=4),
        )  # /8

        # Token projections (pool each stage to tokens)
        self.token_proj1 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1), nn.Linear(32, embed_dim))
        self.token_proj2 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1), nn.Linear(64, embed_dim))
        self.token_proj3 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1), nn.Linear(96, embed_dim))

        # Transformer blocks
        self.transformer = nn.Sequential(*[_TopFormerBlock(embed_dim, num_heads) for _ in range(depth)])

        # Injection: transform tokens back to spatial features
        self.inject3 = nn.Sequential(nn.Linear(embed_dim, 96), nn.Sigmoid())
        self.inject2 = nn.Sequential(nn.Linear(embed_dim, 64), nn.Sigmoid())

        # Decode head
        self.fuse = ConvBNAct(64 + 96, 64, kernel_size=1, padding=0)
        self.head = nn.Sequential(
            DepthwiseSeparableConv(64, 32),
            nn.Dropout2d(0.1),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]
        B = x.shape[0]

        f1 = self.stage1(x)   # /2
        f2 = self.stage2(f1)  # /4
        f3 = self.stage3(f2)  # /8

        # Build token pyramid: (B, 3, embed_dim)
        t1 = self.token_proj1(f1).unsqueeze(1)
        t2 = self.token_proj2(f2).unsqueeze(1)
        t3 = self.token_proj3(f3).unsqueeze(1)
        tokens = torch.cat([t1, t2, t3], dim=1)  # (B, 3, embed_dim)

        # Transformer
        tokens = self.transformer(tokens)

        # Inject back
        w3 = self.inject3(tokens[:, 2]).unsqueeze(-1).unsqueeze(-1)  # (B, 96, 1, 1)
        w2 = self.inject2(tokens[:, 1]).unsqueeze(-1).unsqueeze(-1)  # (B, 64, 1, 1)
        f3 = f3 * w3
        f2 = f2 * w2

        # Fuse and decode
        f3_up = F.interpolate(f3, size=f2.shape[2:], mode="bilinear", align_corners=False)
        fused = self.fuse(torch.cat([f2, f3_up], dim=1))
        logits = self.head(fused)
        return F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# SeaFormer — Squeeze-Enhanced Axial attention for segmentation
# ---------------------------------------------------------------------------

class _AxialAttention(nn.Module):
    """Squeeze-enhanced axial attention: row-wise and column-wise attention
    with squeeze operations for efficiency."""

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        # Squeeze: reduce the non-attention axis
        self.squeeze = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor, axis: str = "row") -> torch.Tensor:
        """x: (B, H, W, C)"""
        B, H, W, C = x.shape
        residual = x

        if axis == "row":
            # Squeeze columns → (B, H, C), attend over H
            squeezed = x.mean(dim=2)  # (B, H, C)
        else:
            # Squeeze rows → (B, W, C), attend over W
            squeezed = x.mean(dim=1)  # (B, W, C)

        squeezed = self.norm(squeezed)
        N = squeezed.shape[1]
        qkv = self.qkv(squeezed).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)

        # Broadcast back
        if axis == "row":
            out = out.unsqueeze(2).expand_as(residual)  # (B, H, 1, C) → (B, H, W, C)
        else:
            out = out.unsqueeze(1).expand_as(residual)  # (B, 1, W, C) → (B, H, W, C)

        return residual + out


class _SeaFormerBlock(nn.Module):
    """SeaFormer block: row axial attn → col axial attn → FFN."""

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.row_attn = _AxialAttention(dim, num_heads)
        self.col_attn = _AxialAttention(dim, num_heads)
        self.ffn = _TokenPyramidFFN(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W)"""
        B, C, H, W = x.shape
        # Reshape to (B, H, W, C) for attention
        x_hw = x.permute(0, 2, 3, 1)
        x_hw = self.row_attn(x_hw, axis="row")
        x_hw = self.col_attn(x_hw, axis="col")
        # FFN on flattened spatial
        x_flat = x_hw.reshape(B, H * W, C)
        x_flat = self.ffn(x_flat)
        return x_flat.reshape(B, H, W, C).permute(0, 3, 1, 2)


class SeaFormerFreeSpace(nn.Module):
    """SeaFormer-inspired: lightweight CNN + squeeze-enhanced axial attention.

    Uses efficient axial attention (row + column) instead of full self-attention,
    making it linear in spatial resolution.
    """

    def __init__(self, embed_dim: int = 96, num_heads: int = 4, depth: int = 2) -> None:
        super().__init__()
        # Lightweight CNN encoder
        self.stem = nn.Sequential(
            ConvBNAct(3, 32, 3, stride=2),
            ConvBNAct(32, 32, 3),
        )  # /2
        self.stage2 = nn.Sequential(
            InvertedResidualBlock(32, 48, stride=2, expansion_ratio=4),
            InvertedResidualBlock(48, 48, expansion_ratio=4),
        )  # /4
        self.stage3 = nn.Sequential(
            InvertedResidualBlock(48, embed_dim, stride=2, expansion_ratio=4),
            InvertedResidualBlock(embed_dim, embed_dim, expansion_ratio=4),
        )  # /8

        # SeaFormer attention blocks at /8 resolution
        self.sea_blocks = nn.Sequential(*[_SeaFormerBlock(embed_dim, num_heads) for _ in range(depth)])

        # Decoder
        self.up3 = nn.Sequential(
            ConvBNAct(embed_dim, 48, kernel_size=1, padding=0),
        )
        self.fuse2 = ConvBNAct(48 + 48, 48, kernel_size=3)
        self.up2 = ConvBNAct(48, 32, kernel_size=1, padding=0)
        self.fuse1 = ConvBNAct(32 + 32, 32, kernel_size=3)

        self.head = nn.Sequential(
            DepthwiseSeparableConv(32, 32),
            nn.Dropout2d(0.1),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]

        f1 = self.stem(x)     # /2
        f2 = self.stage2(f1)  # /4
        f3 = self.stage3(f2)  # /8

        # Axial attention at /8
        f3 = self.sea_blocks(f3)

        # Decode with skip connections
        d3 = self.up3(f3)
        d3 = F.interpolate(d3, size=f2.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.fuse2(torch.cat([d3, f2], dim=1))

        d2 = self.up2(d2)
        d2 = F.interpolate(d2, size=f1.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.fuse1(torch.cat([d2, f1], dim=1))

        logits = self.head(d1)
        return F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# TinyUNet — classic encoder-decoder with skip connections
# ---------------------------------------------------------------------------

class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TinyUNetFreeSpace(nn.Module):
    """Tiny U-Net: 4-level encoder-decoder with skip connections."""

    def __init__(self) -> None:
        super().__init__()
        self.enc1 = _DoubleConv(3, 32)
        self.enc2 = _DoubleConv(32, 64)
        self.enc3 = _DoubleConv(64, 128)
        self.bottleneck = _DoubleConv(128, 128)
        self.pool = nn.MaxPool2d(2)

        self.up3 = nn.ConvTranspose2d(128, 128, 2, stride=2)
        self.dec3 = _DoubleConv(256, 64)
        self.up2 = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.dec2 = _DoubleConv(128, 32)
        self.up1 = nn.ConvTranspose2d(32, 32, 2, stride=2)
        self.dec1 = _DoubleConv(64, 32)
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self._match(self.up3(b), e3), e3], dim=1))
        d2 = self.dec2(torch.cat([self._match(self.up2(d3), e2), e2], dim=1))
        d1 = self.dec1(torch.cat([self._match(self.up1(d2), e1), e1], dim=1))
        return self.head(d1)

    @staticmethod
    def _match(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if x.shape[2:] != ref.shape[2:]:
            x = F.interpolate(x, size=ref.shape[2:], mode="bilinear", align_corners=False)
        return x


# ---------------------------------------------------------------------------
# SegNet — encoder-decoder with pooling indices
# ---------------------------------------------------------------------------

class _SegNetEncoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, num_convs: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(num_convs):
            layers.extend([
                nn.Conv2d(in_ch if i == 0 else out_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ])
        self.convs = nn.Sequential(*layers)
        self.pool = nn.MaxPool2d(2, return_indices=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
        x = self.convs(x)
        size = x.shape[2:]
        x, indices = self.pool(x)
        return x, indices, size


class _SegNetDecoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, num_convs: int = 2) -> None:
        super().__init__()
        self.unpool = nn.MaxUnpool2d(2)
        layers: list[nn.Module] = []
        for i in range(num_convs):
            layers.extend([
                nn.Conv2d(in_ch if i == 0 else out_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ])
        self.convs = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, indices: torch.Tensor, output_size: tuple[int, ...]) -> torch.Tensor:
        x = self.unpool(x, indices, output_size=output_size)
        return self.convs(x)


class SegNetFreeSpace(nn.Module):
    """Small SegNet with pooling-index-based upsampling."""

    def __init__(self) -> None:
        super().__init__()
        self.enc1 = _SegNetEncoderBlock(3, 32, 2)
        self.enc2 = _SegNetEncoderBlock(32, 64, 2)
        self.enc3 = _SegNetEncoderBlock(64, 128, 2)

        self.dec3 = _SegNetDecoderBlock(128, 64, 2)
        self.dec2 = _SegNetDecoderBlock(64, 32, 2)
        self.dec1 = _SegNetDecoderBlock(32, 32, 2)
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, idx1, s1 = self.enc1(x)
        x, idx2, s2 = self.enc2(x)
        x, idx3, s3 = self.enc3(x)
        x = self.dec3(x, idx3, s3)
        x = self.dec2(x, idx2, s2)
        x = self.dec1(x, idx1, s1)
        return self.head(x)


# ---------------------------------------------------------------------------
# DeepLabV3Lite — lightweight ASPP (Atrous Spatial Pyramid Pooling)
# ---------------------------------------------------------------------------

class _ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling with lightweight channels."""

    def __init__(self, in_ch: int, out_ch: int, rates: tuple[int, ...] = (6, 12, 18)) -> None:
        super().__init__()
        self.conv1x1 = ConvBNAct(in_ch, out_ch, 1, padding=0)
        self.atrous_convs = nn.ModuleList([
            ConvBNAct(in_ch, out_ch, 3, padding=r, groups=1)
            for r in rates
        ])
        # Override padding for dilated convs
        for i, r in enumerate(rates):
            conv = nn.Conv2d(in_ch, out_ch, 3, padding=r, dilation=r, bias=False)
            bn = nn.BatchNorm2d(out_ch)
            act = nn.ReLU(inplace=True)
            self.atrous_convs[i] = nn.Sequential(conv, bn, act)

        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvBNAct(in_ch, out_ch, 1, padding=0),
        )
        self.project = ConvBNAct(out_ch * (2 + len(rates)), out_ch, 1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[2:]
        feats = [self.conv1x1(x)]
        for atrous in self.atrous_convs:
            feats.append(atrous(x))
        feats.append(F.interpolate(self.pool(x), size=size, mode="bilinear", align_corners=False))
        return self.project(torch.cat(feats, dim=1))


class DeepLabV3LiteFreeSpace(nn.Module):
    """Lightweight DeepLabV3: MobileNet-style backbone + ASPP."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            ConvBNAct(3, 32, 3, stride=2),          # /2
            DepthwiseSeparableConv(32, 32),
            DepthwiseSeparableConv(32, 48, stride=2),  # /4
            InvertedResidualBlock(48, 48, expansion_ratio=4),
            DepthwiseSeparableConv(48, 96, stride=2),  # /8
            InvertedResidualBlock(96, 96, expansion_ratio=4),
            InvertedResidualBlock(96, 96, expansion_ratio=4),
        )
        self.aspp = _ASPP(96, 48, rates=(3, 6, 9))  # smaller rates for small input
        self.head = nn.Sequential(
            DepthwiseSeparableConv(48, 32),
            nn.Dropout2d(0.1),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]
        features = self.backbone(x)
        features = self.aspp(features)
        logits = self.head(features)
        return F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# MobileNetV3Seg — MobileNetV3-style backbone + lightweight seg head
# ---------------------------------------------------------------------------

class _SEBlock(nn.Module):
    """Squeeze-and-Excitation block."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C = x.shape[:2]
        w = self.fc(self.pool(x).reshape(B, C)).reshape(B, C, 1, 1)
        return x * w


class _MBv3Block(nn.Module):
    """MobileNetV3 inverted residual with optional SE and hard-swish."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        expand_ch: int,
        stride: int = 1,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        self.use_residual = stride == 1 and in_ch == out_ch
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, expand_ch, 1, bias=False),
            nn.BatchNorm2d(expand_ch),
            nn.Hardswish(inplace=True),
            nn.Conv2d(expand_ch, expand_ch, 3, stride=stride, padding=1, groups=expand_ch, bias=False),
            nn.BatchNorm2d(expand_ch),
            nn.Hardswish(inplace=True),
        ]
        if use_se:
            layers.append(_SEBlock(expand_ch))
        layers.extend([
            nn.Conv2d(expand_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return out + x if self.use_residual else out


class MobileNetV3SegFreeSpace(nn.Module):
    """MobileNetV3-Small backbone + lightweight segmentation head."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.Hardswish(inplace=True),
        )  # /2
        self.stage1 = nn.Sequential(
            _MBv3Block(16, 16, 16, stride=1, use_se=True),
            _MBv3Block(16, 24, 72, stride=2, use_se=False),
            _MBv3Block(24, 24, 88, stride=1, use_se=False),
        )  # /4
        self.stage2 = nn.Sequential(
            _MBv3Block(24, 40, 96, stride=2, use_se=True),
            _MBv3Block(40, 40, 240, stride=1, use_se=True),
            _MBv3Block(40, 48, 120, stride=1, use_se=True),
            _MBv3Block(48, 96, 288, stride=2, use_se=True),
        )  # /16

        # Lightweight decoder
        self.up2 = ConvBNAct(96, 48, 1, padding=0)
        self.fuse1 = ConvBNAct(48 + 24, 48, 3)
        self.up1 = ConvBNAct(48, 24, 1, padding=0)
        self.head = nn.Sequential(
            DepthwiseSeparableConv(24, 24),
            nn.Dropout2d(0.1),
            nn.Conv2d(24, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]
        s = self.stem(x)          # /2
        f1 = self.stage1(s)       # /4
        f2 = self.stage2(f1)      # /16

        d = self.up2(f2)
        d = F.interpolate(d, size=f1.shape[2:], mode="bilinear", align_corners=False)
        d = self.fuse1(torch.cat([d, f1], dim=1))
        d = self.up1(d)
        logits = self.head(d)
        return F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# ICNet — Image Cascade Network (multi-resolution)
# ---------------------------------------------------------------------------

class _ICBranch(nn.Module):
    """Single resolution branch for ICNet."""

    def __init__(self, in_ch: int, out_ch: int, depth: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = [ConvBNAct(in_ch, out_ch, 3, stride=2)]
        for _ in range(depth - 1):
            layers.append(ConvBNAct(out_ch, out_ch, 3))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _CascadeFeatureFusion(nn.Module):
    """Cascade Feature Fusion for ICNet."""

    def __init__(self, low_ch: int, high_ch: int, out_ch: int) -> None:
        super().__init__()
        self.low_proj = nn.Sequential(
            nn.Conv2d(low_ch, out_ch, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.high_proj = nn.Sequential(
            nn.Conv2d(high_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        low_up = F.interpolate(self.low_proj(low), size=high.shape[2:], mode="bilinear", align_corners=False)
        return self.act(low_up + self.high_proj(high))


class ICNetFreeSpace(nn.Module):
    """ICNet-inspired: process image at 3 scales, cascade-fuse."""

    def __init__(self) -> None:
        super().__init__()
        # Full resolution branch (1x → /2)
        self.branch_full = nn.Sequential(
            ConvBNAct(3, 32, 3, stride=2),
            ConvBNAct(32, 32, 3),
        )
        # Half resolution branch (0.5x → /4 of original)
        self.branch_half = nn.Sequential(
            ConvBNAct(3, 32, 3, stride=2),
            ConvBNAct(32, 64, 3, stride=2),
            InvertedResidualBlock(64, 64, expansion_ratio=4),
        )
        # Quarter resolution branch (0.25x → /8 of original)
        self.branch_quarter = nn.Sequential(
            ConvBNAct(3, 32, 3, stride=2),
            ConvBNAct(32, 64, 3, stride=2),
            ConvBNAct(64, 128, 3, stride=2),
            InvertedResidualBlock(128, 128, expansion_ratio=4),
            InvertedResidualBlock(128, 128, expansion_ratio=4),
        )

        # Cascade feature fusion
        self.cff_low = _CascadeFeatureFusion(128, 64, 64)   # quarter + half → 64
        self.cff_high = _CascadeFeatureFusion(64, 32, 32)    # fused + full → 32

        self.head = nn.Sequential(
            DepthwiseSeparableConv(32, 32),
            nn.Dropout2d(0.1),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]
        h, w = input_size

        # Multi-scale inputs
        x_half = F.interpolate(x, size=(h // 2, w // 2), mode="bilinear", align_corners=False)
        x_quarter = F.interpolate(x, size=(h // 4, w // 4), mode="bilinear", align_corners=False)

        f_full = self.branch_full(x)          # /2 of original
        f_half = self.branch_half(x_half)     # /4 of half = /4 of original effective
        f_quarter = self.branch_quarter(x_quarter)  # /8 of quarter

        # Cascade fusion: low → high
        fused_mid = self.cff_low(f_quarter, f_half)
        fused_high = self.cff_high(fused_mid, f_full)

        logits = self.head(fused_high)
        return F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)


AVAILABLE_MODELS = {
    "bisenetv2_small": BiSeNetV2SmallFreeSpace,
    "deeplabv3_lite": DeepLabV3LiteFreeSpace,
    "enet": ENetFreeSpace,
    "fastscnn": FastSCNNFreeSpace,
    "icnet": ICNetFreeSpace,
    "mobilenetv3_seg": MobileNetV3SegFreeSpace,
    "seaformer": SeaFormerFreeSpace,
    "segnet": SegNetFreeSpace,
    "topformer": TopFormerFreeSpace,
    "tinyunet": TinyUNetFreeSpace,
}


def build_model(name: str) -> nn.Module:
    normalized_name = name.strip().lower()
    if normalized_name not in AVAILABLE_MODELS:
        supported = ", ".join(sorted(AVAILABLE_MODELS))
        raise ValueError(f"Unsupported model '{name}'. Expected one of: {supported}.")
    return AVAILABLE_MODELS[normalized_name]()
