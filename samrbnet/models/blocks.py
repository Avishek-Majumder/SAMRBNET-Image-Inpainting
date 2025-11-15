"""
Building blocks for the SAMRBNET architecture.

Components to be implemented in this module:

- ResidualBlock
- SelfAttention2D
- GatedFusion
- DilatedConvBlock
"""

from typing import Optional

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """
    Basic residual block used throughout the encoder and decoder.

    Structure:
        input -> conv3x3 -> BN (optional) -> ReLU
              -> conv3x3 -> BN (optional)
              + shortcut
              -> ReLU

    The shortcut is either identity (when in_channels == out_channels)
    or a 1x1 convolution that matches the number of channels.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()

        bias = not use_batchnorm

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias
        )
        self.bn1: nn.Module = (
            nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity()
        )
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias
        )
        self.bn2: nn.Module = (
            nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity()
        )

        if in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity(),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        out = self.relu(out)
        return out


class SelfAttention2D(nn.Module):
    """
    2D self-attention over spatial positions.

    Input shape:  (B, C, H, W)
    Output shape: (B, C, H, W)

    Internally:
        - Query  (Q): 1x1 conv to C' = C // 8
        - Key    (K): 1x1 conv to C' = C // 8
        - Value  (V): 1x1 conv to C
        - Attention weights computed over the flattened H*W positions.
        - Output is combined with the input via a learnable residual scale gamma.
    """

    def __init__(self, in_channels: int) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.inter_channels = max(1, in_channels // 8)

        # 1x1 convolutions to generate Q, K, V
        self.query_conv = nn.Conv2d(
            in_channels, self.inter_channels, kernel_size=1, stride=1, padding=0
        )
        self.key_conv = nn.Conv2d(
            in_channels, self.inter_channels, kernel_size=1, stride=1, padding=0
        )
        self.value_conv = nn.Conv2d(
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )

        # Learnable scaling parameter for the residual connection
        self.gamma = nn.Parameter(torch.zeros(1))

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Tensor of shape (B, C, H, W) after self-attention and residual fusion.
        """
        b, c, h, w = x.shape
        n = h * w  # number of spatial positions

        # Compute query, key, value projections
        proj_query = self.query_conv(x).view(b, self.inter_channels, n)
        proj_query = proj_query.permute(0, 2, 1)  # (B, N, C')

        proj_key = self.key_conv(x).view(b, self.inter_channels, n)  # (B, C', N)

        # Attention map: (B, N, N)
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)

        proj_value = self.value_conv(x).view(b, c, n)  # (B, C, N)

        # Weighted sum of values: (B, C, N)
        attention_transposed = attention.permute(0, 2, 1)  # (B, N, N)
        out = torch.bmm(proj_value, attention_transposed)
        out = out.view(b, c, h, w)

        # Residual connection with learnable scaling
        out = self.gamma * out + x
        return out


class GatedFusion(nn.Module):
    """
    Element-wise gated fusion between residual and attention features.

    Both inputs are expected to have the same shape:
        (B, C, H, W)

    The output is:
        fused = res_features * att_features
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(self, res_feat: torch.Tensor, att_feat: torch.Tensor) -> torch.Tensor:
        if res_feat.shape != att_feat.shape:
            raise ValueError(
                f"GatedFusion expected matching shapes, got "
                f"{res_feat.shape} and {att_feat.shape}"
            )

        fused = res_feat * att_feat
        return fused


class DilatedConvBlock(nn.Module):
    """
    Dilated convolution block to enlarge the receptive field.

    Input shape:  (B, C, H, W)
    Output shape: (B, C, H, W)

    By default, applies two convolutions with dilation rates (2, 4)
    at a fixed number of channels.
    """

    def __init__(
        self,
        channels: int,
        dilations: tuple[int, int] = (2, 4),
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()

        d1, d2 = dilations
        bias = not use_batchnorm

        layers = []

        # First dilated conv
        layers.append(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                stride=1,
                padding=d1,
                dilation=d1,
                bias=bias,
            )
        )
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(channels))
        layers.append(nn.ReLU(inplace=True))

        # Second dilated conv
        layers.append(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                stride=1,
                padding=d2,
                dilation=d2,
                bias=bias,
            )
        )
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(channels))
        layers.append(nn.ReLU(inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)
