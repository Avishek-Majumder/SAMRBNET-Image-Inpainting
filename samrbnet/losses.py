"""
Loss functions for SAMRBNET.

Components:
- Perceptual loss (VGG19 feature space).
- Content loss (L2 / MSE in pixel space).
- Total variation (TV) regularization.
- A combined loss that aggregates the above terms.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class VGGFeatureExtractor(nn.Module):
    """
    VGG19-based feature extractor for perceptual loss.

    The network is truncated at selected layers and all parameters are frozen.
    """

    def __init__(self, layer_ids: Tuple[int, ...] = (3, 8, 17, 26)) -> None:
        """
        Args:
            layer_ids: Indices of layers in VGG19.features whose outputs will
                       be used for the perceptual loss.
        """
        super().__init__()

        # Load pretrained VGG19 and keep only the 'features' part
        vgg = models.vgg19(pretrained=True).features

        self.slices = nn.ModuleList()
        prev_idx = 0
        for idx in layer_ids:
            self.slices.append(nn.Sequential(*list(vgg.children())[prev_idx:idx]))
            prev_idx = idx

        # Freeze parameters
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        Extract feature maps from the configured layers.

        Args:
            x: Input tensor of shape (B, 3, H, W), typically normalized.

        Returns:
            Tuple of feature maps from selected VGG19 layers.
        """
        feats = []
        out = x
        for slice_module in self.slices:
            out = slice_module(out)
            feats.append(out)
        return tuple(feats)


class PerceptualLoss(nn.Module):
    """
    Perceptual loss based on VGG19 feature distances.

    By default, uses multiple intermediate layers and averages the L2 distances
    between corresponding feature maps.
    """

    def __init__(
        self,
        layer_ids: Tuple[int, ...] = (3, 8, 17, 26),
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.reduction = reduction
        self.vgg = VGGFeatureExtractor(layer_ids)

        # Standard ImageNet normalization used for VGG19
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predicted image tensor, shape (B, 3, H, W), in [0, 1] or [-1, 1].
            target: Ground truth image tensor, same shape as pred.

        Returns:
            Scalar tensor representing the perceptual loss.
        """
        # If input is in [-1, 1], map to [0, 1] first
        if pred.min() < 0.0:
            pred = (pred + 1.0) / 2.0
            target = (target + 1.0) / 2.0

        pred_norm = self._normalize(pred)
        target_norm = self._normalize(target)

        pred_feats = self.vgg(pred_norm)
        target_feats = self.vgg(target_norm)

        loss = 0.0
        for pf, tf in zip(pred_feats, target_feats):
            loss = loss + F.mse_loss(pf, tf, reduction=self.reduction)

        return loss


class ContentLoss(nn.Module):
    """
    Pixel-wise content loss (L2 / MSE) between prediction and target.
    """

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predicted image tensor of shape (B, C, H, W).
            target: Ground truth image tensor of same shape.

        Returns:
            Scalar tensor representing the content loss.
        """
        return F.mse_loss(pred, target, reduction=self.reduction)


class TVLoss(nn.Module):
    """
    Total variation loss for spatial smoothness.

    Encourages neighboring pixels to have similar values, which helps reduce
    small noisy artifacts in the reconstructed regions.
    """

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = reduction

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Image tensor of shape (B, C, H, W).

        Returns:
            Scalar tensor representing the TV loss.
        """
        dh = x[:, :, 1:, :] - x[:, :, :-1, :]
        dw = x[:, :, :, 1:] - x[:, :, :, :-1]

        if self.reduction == "sum":
            loss = dh.abs().sum() + dw.abs().sum()
        else:
            # default: mean
            loss = dh.abs().mean() + dw.abs().mean()
        return loss


class CombinedLoss(nn.Module):
    """
    Combined loss wrapper for SAMRBNET.

    Total loss:
        L_total = λ_perc * L_perc + λ_content * L_content + λ_tv * L_tv
    """

    def __init__(
        self,
        lambda_perceptual: float = 1.0,
        lambda_content: float = 1.0,
        lambda_tv: float = 1e-4,
    ) -> None:
        """
        Args:
            lambda_perceptual: Weight for perceptual loss term.
            lambda_content: Weight for content (pixel) loss term.
            lambda_tv: Weight for total variation loss term.
        """
        super().__init__()

        self.lambda_perceptual = lambda_perceptual
        self.lambda_content = lambda_content
        self.lambda_tv = lambda_tv

        self.perceptual_loss = PerceptualLoss()
        self.content_loss = ContentLoss()
        self.tv_loss = TVLoss()

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute the combined loss and individual components.

        Args:
            pred: Predicted image tensor of shape (B, 3, H, W).
            target: Ground truth image tensor of same shape.

        Returns:
            total_loss: Scalar tensor.
            components: Dictionary with keys:
                - "perceptual"
                - "content"
                - "tv"
        """
        l_perc = self.perceptual_loss(pred, target)
        l_cont = self.content_loss(pred, target)
        l_tv = self.tv_loss(pred)

        total = (
            self.lambda_perceptual * l_perc
            + self.lambda_content * l_cont
            + self.lambda_tv * l_tv
        )

        components = {
            "perceptual": l_perc,
            "content": l_cont,
            "tv": l_tv,
        }
        return total, components
