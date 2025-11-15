"""
SAMRBNET main architecture.

High-level structure:

- Encoder with residual blocks -> F_res
- Self-attention on latent features -> F_att
- Element-wise gated fusion: F_gated = F_res ⊙ F_att
- Dilated convolution block on F_gated
- Decoder with skip connections -> reconstructed RGB image
"""

import torch
import torch.nn as nn

from .blocks import ResidualBlock, SelfAttention2D, GatedFusion, DilatedConvBlock


class SAMRBNET(nn.Module):
    """
    Self-Attention-guided Multi-Residual Block Network for image inpainting.

    The architecture follows a U-Net-style encoder–decoder backbone with:
    - Multi-level residual blocks in the encoder and decoder.
    - A self-attention module in the bottleneck.
    - Element-wise gated fusion between residual and attention features.
    - A dilated convolution block to enlarge the receptive field.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        use_batchnorm: bool = True,
        final_activation: str | None = "tanh",
    ) -> None:
        """
        Args:
            in_channels:  Number of channels in the input image (typically 3).
            base_channels: Number of feature channels in the first encoder stage.
            use_batchnorm: Whether to use batch normalization in residual and
                           dilated blocks.
            final_activation: One of {"tanh", "sigmoid", None}. Controls the
                              output non-linearity applied to the final
                              reconstructed image.
        """
        super().__init__()

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.use_batchnorm = use_batchnorm
        self.final_activation = final_activation

        # ---------------------------------------------------------------------
        # Encoder
        # ---------------------------------------------------------------------
        # Level 1: 3 x 256 x 256 -> 64 x 256 x 256
        self.enc1_conv = nn.Conv2d(
            in_channels,
            base_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=not use_batchnorm,
        )
        self.enc1_res1 = ResidualBlock(
            base_channels, base_channels, use_batchnorm=use_batchnorm
        )
        self.enc1_res2 = ResidualBlock(
            base_channels, base_channels, use_batchnorm=use_batchnorm
        )

        # Level 2: 64 x 256 x 256 -> 128 x 128 x 128
        self.enc2_down = nn.Conv2d(
            base_channels,
            base_channels * 2,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=not use_batchnorm,
        )
        self.enc2_res1 = ResidualBlock(
            base_channels * 2, base_channels * 2, use_batchnorm=use_batchnorm
        )
        self.enc2_res2 = ResidualBlock(
            base_channels * 2, base_channels * 2, use_batchnorm=use_batchnorm
        )

        # Level 3: 128 x 128 x 128 -> 256 x 64 x 64
        self.enc3_down = nn.Conv2d(
            base_channels * 2,
            base_channels * 4,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=not use_batchnorm,
        )
        self.enc3_res1 = ResidualBlock(
            base_channels * 4, base_channels * 4, use_batchnorm=use_batchnorm
        )
        self.enc3_res2 = ResidualBlock(
            base_channels * 4, base_channels * 4, use_batchnorm=use_batchnorm
        )

        # Level 4 (bottleneck encoder part):
        # 256 x 64 x 64 -> 512 x 32 x 32
        self.enc4_down = nn.Conv2d(
            base_channels * 4,
            base_channels * 8,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=not use_batchnorm,
        )
        self.enc4_res1 = ResidualBlock(
            base_channels * 8, base_channels * 8, use_batchnorm=use_batchnorm
        )
        self.enc4_res2 = ResidualBlock(
            base_channels * 8, base_channels * 8, use_batchnorm=use_batchnorm
        )

        # ---------------------------------------------------------------------
        # Bottleneck: attention, gated fusion, dilated conv
        # ---------------------------------------------------------------------
        bottleneck_channels = base_channels * 8

        # Latent self-attention: F_att
        self.attention = SelfAttention2D(bottleneck_channels)

        # Gated fusion: F_gated = F_res ⊙ F_att
        self.gated_fusion = GatedFusion()

        # Dilated conv block on F_gated -> F_dilated
        self.dilated_block = DilatedConvBlock(
            bottleneck_channels, dilations=(2, 4), use_batchnorm=use_batchnorm
        )

        # ---------------------------------------------------------------------
        # Decoder with skip connections
        # ---------------------------------------------------------------------

        # Decoder level 3: 512 x 32 x 32 -> 256 x 64 x 64, skip with enc3
        self.up3 = nn.ConvTranspose2d(
            bottleneck_channels,
            base_channels * 4,
            kernel_size=4,
            stride=2,
            padding=1,
        )
        self.dec3_reduce = nn.Conv2d(
            base_channels * 4 * 2,  # concatenated with enc3
            base_channels * 4,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.dec3_res1 = ResidualBlock(
            base_channels * 4, base_channels * 4, use_batchnorm=use_batchnorm
        )
        self.dec3_res2 = ResidualBlock(
            base_channels * 4, base_channels * 4, use_batchnorm=use_batchnorm
        )

        # Decoder level 2: 256 x 64 x 64 -> 128 x 128 x 128, skip with enc2
        self.up2 = nn.ConvTranspose2d(
            base_channels * 4,
            base_channels * 2,
            kernel_size=4,
            stride=2,
            padding=1,
        )
        self.dec2_reduce = nn.Conv2d(
            base_channels * 2 * 2,  # concatenated with enc2
            base_channels * 2,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.dec2_res1 = ResidualBlock(
            base_channels * 2, base_channels * 2, use_batchnorm=use_batchnorm
        )
        self.dec2_res2 = ResidualBlock(
            base_channels * 2, base_channels * 2, use_batchnorm=use_batchnorm
        )

        # Decoder level 1: 128 x 128 x 128 -> 64 x 256 x 256, skip with enc1
        self.up1 = nn.ConvTranspose2d(
            base_channels * 2,
            base_channels,
            kernel_size=4,
            stride=2,
            padding=1,
        )
        self.dec1_reduce = nn.Conv2d(
            base_channels * 2,  # concatenated with enc1
            base_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.dec1_res1 = ResidualBlock(
            base_channels, base_channels, use_batchnorm=use_batchnorm
        )
        self.dec1_res2 = ResidualBlock(
            base_channels, base_channels, use_batchnorm=use_batchnorm
        )

        # Final 3x3 convolution to reconstruct RGB image
        self.final_conv = nn.Conv2d(
            base_channels,
            in_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the full SAMRBNET architecture.

        Args:
            x: Corrupted input image tensor of shape (B, 3, H, W).

        Returns:
            Reconstructed image tensor of shape (B, 3, H, W).
        """
        # ------------------------------------------------------------------
        # Encoder
        # ------------------------------------------------------------------
        # Level 1
        enc1 = self.enc1_conv(x)          # (B, C, 256, 256)
        enc1 = self.enc1_res1(enc1)
        enc1 = self.enc1_res2(enc1)       # save for skip connection

        # Level 2
        enc2 = self.enc2_down(enc1)       # (B, 2C, 128, 128)
        enc2 = self.enc2_res1(enc2)
        enc2 = self.enc2_res2(enc2)       # save for skip connection

        # Level 3
        enc3 = self.enc3_down(enc2)       # (B, 4C, 64, 64)
        enc3 = self.enc3_res1(enc3)
        enc3 = self.enc3_res2(enc3)       # save for skip connection

        # Level 4 (bottleneck encoder part)
        bottleneck = self.enc4_down(enc3)  # (B, 8C, 32, 32)
        bottleneck = self.enc4_res1(bottleneck)
        bottleneck = self.enc4_res2(bottleneck)

        # At this point, bottleneck is the multi-residual feature map F_res
        F_res = bottleneck

        # ------------------------------------------------------------------
        # Bottleneck: attention, gated fusion, dilated conv
        # ------------------------------------------------------------------
        # Self-attention on latent features -> F_att
        F_att = self.attention(F_res)

        # Element-wise gated fusion -> F_gated
        F_gated = self.gated_fusion(F_res, F_att)

        # Dilated conv block -> F_dilated
        F_dilated = self.dilated_block(F_gated)

        # ------------------------------------------------------------------
        # Decoder with skip connections
        # ------------------------------------------------------------------

        # Decoder level 3: upsample and fuse with enc3
        d3 = self.up3(F_dilated)                  # (B, 4C, 64, 64)
        d3 = torch.cat([d3, enc3], dim=1)         # (B, 8C, 64, 64)
        d3 = self.dec3_reduce(d3)                 # (B, 4C, 64, 64)
        d3 = self.dec3_res1(d3)
        d3 = self.dec3_res2(d3)

        # Decoder level 2: upsample and fuse with enc2
        d2 = self.up2(d3)                         # (B, 2C, 128, 128)
        d2 = torch.cat([d2, enc2], dim=1)         # (B, 4C, 128, 128)
        d2 = self.dec2_reduce(d2)                 # (B, 2C, 128, 128)
        d2 = self.dec2_res1(d2)
        d2 = self.dec2_res2(d2)

        # Decoder level 1: upsample and fuse with enc1
        d1 = self.up1(d2)                         # (B, C, 256, 256)
        d1 = torch.cat([d1, enc1], dim=1)         # (B, 2C, 256, 256)
        d1 = self.dec1_reduce(d1)                 # (B, C, 256, 256)
        d1 = self.dec1_res1(d1)
        d1 = self.dec1_res2(d1)

        # Final reconstruction
        out = self.final_conv(d1)                 # (B, 3, 256, 256)

        # Optional output activation
        if self.final_activation is None:
            return out
        if self.final_activation == "tanh":
            return torch.tanh(out)
        if self.final_activation == "sigmoid":
            return torch.sigmoid(out)

        # If an unknown activation string is passed, just return raw logits.
        return out

