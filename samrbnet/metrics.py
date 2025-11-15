"""
Evaluation metrics for image inpainting:

- Peak Signal-to-Noise Ratio (PSNR)
- Structural Similarity Index Measure (SSIM)
- L1 error
- LPIPS (learned perceptual image patch similarity)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
import torch.nn as nn


# -------------------------------------------------------------------------
# PSNR
# -------------------------------------------------------------------------


def psnr(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: Optional[float] = None,
) -> torch.Tensor:
    """
    Peak Signal-to-Noise Ratio (PSNR) in decibels.

    Args:
        pred:   Predicted image tensor of shape (B, C, H, W).
        target: Ground truth image tensor of shape (B, C, H, W).
        data_range: Value range of the images. If None, it is inferred from
                    the target as (max - min).

    Returns:
        Scalar tensor with PSNR value in dB (averaged over the batch).
    """
    pred = pred.to(dtype=torch.float32)
    target = target.to(dtype=torch.float32)

    if data_range is None:
        # Infer from target
        data_range = float(target.max() - target.min())
        if data_range == 0.0:
            data_range = 1.0

    mse = F.mse_loss(pred, target, reduction="none")
    mse = mse.view(mse.size(0), -1).mean(dim=1)  # per-image MSE

    # Avoid log of zero
    eps = 1e-8
    psnr_values = 10.0 * torch.log10((data_range**2) / (mse + eps))

    return psnr_values.mean()


# -------------------------------------------------------------------------
# SSIM
# -------------------------------------------------------------------------


def _gaussian_window(window_size: int, sigma: float, channels: int) -> torch.Tensor:
    """
    Create a 2D Gaussian window expanded to the given number of channels.
    """
    coords = torch.arange(window_size).float() - window_size // 2
    gauss = torch.exp(-(coords**2) / (2 * sigma**2))
    gauss = gauss / gauss.sum()

    window_1d = gauss.unsqueeze(1)  # (W, 1)
    window_2d = window_1d @ window_1d.t()  # (W, W)
    window_2d = window_2d / window_2d.sum()

    window = window_2d.expand(channels, 1, window_size, window_size).contiguous()
    return window


def ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: Optional[float] = None,
    window_size: int = 11,
    window_sigma: float = 1.5,
    size_average: bool = True,
) -> torch.Tensor:
    """
    Structural Similarity Index Measure (SSIM).

    This implementation follows the standard formulation with a Gaussian
    window. It computes SSIM per image and channel, then averages.

    Args:
        pred:   Predicted image tensor of shape (B, C, H, W).
        target: Ground truth image tensor of shape (B, C, H, W).
        data_range: Value range of the images. If None, it is inferred from
                    the target as (max - min).
        window_size: Size of the Gaussian window (odd number, e.g., 11).
        window_sigma: Standard deviation of the Gaussian.
        size_average: If True, return the mean SSIM over batch and channels;
                      otherwise, return per-image SSIM.

    Returns:
        Scalar tensor if size_average=True, otherwise tensor of shape (B,)
        with per-image SSIM values.
    """
    pred = pred.to(dtype=torch.float32)
    target = target.to(dtype=torch.float32)

    if data_range is None:
        data_range = float(target.max() - target.min())
        if data_range == 0.0:
            data_range = 1.0

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    b, c, h, w = pred.shape

    # Ensure window fits inside the spatial dimensions
    window_size = min(window_size, h, w)
    if window_size % 2 == 0:
        window_size -= 1
    if window_size < 1:
        window_size = 1

    window = _gaussian_window(window_size, window_sigma, c).to(pred.device)

    mu_x = F.conv2d(pred, window, padding=window_size // 2, groups=c)
    mu_y = F.conv2d(target, window, padding=window_size // 2, groups=c)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = (
        F.conv2d(pred * pred, window, padding=window_size // 2, groups=c) - mu_x2
    )
    sigma_y2 = (
        F.conv2d(target * target, window, padding=window_size // 2, groups=c) - mu_y2
    )
    sigma_xy = (
        F.conv2d(pred * target, window, padding=window_size // 2, groups=c) - mu_xy
    )

    numerator = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
    denominator = (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)

    ssim_map = numerator / (denominator + 1e-12)

    # Average over spatial dimensions
    ssim_per_image_channel = ssim_map.view(b, c, -1).mean(dim=2)

    # First average over channels, then batch
    ssim_per_image = ssim_per_image_channel.mean(dim=1)

    if size_average:
        return ssim_per_image.mean()
    return ssim_per_image


# -------------------------------------------------------------------------
# L1 error
# -------------------------------------------------------------------------


def l1_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Mean absolute error (L1) between prediction and target.

    Args:
        pred:   Predicted image tensor of shape (B, C, H, W).
        target: Ground truth image tensor of shape (B, C, H, W).

    Returns:
        Scalar tensor with mean L1 error.
    """
    pred = pred.to(dtype=torch.float32)
    target = target.to(dtype=torch.float32)
    return torch.mean(torch.abs(pred - target))


# -------------------------------------------------------------------------
# LPIPS (optional helper)
# -------------------------------------------------------------------------


class _LPIPSWrapper(nn.Module):
    """
    Thin wrapper around the lpips library for convenience.

    This requires the 'lpips' package to be installed.
    """

    def __init__(self, net: str = "alex") -> None:
        super().__init__()
        try:
            import lpips  # type: ignore

            self._lpips = lpips.LPIPS(net=net)
        except ImportError as exc:
            raise RuntimeError(
                "lpips package is not installed. Install it with "
                "'pip install lpips' to use LPIPS metrics."
            ) from exc

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred:   Predicted image tensor of shape (B, 3, H, W), normalized to [-1, 1].
            target: Ground truth image tensor of shape (B, 3, H, W), normalized to [-1, 1].

        Returns:
            Scalar tensor with mean LPIPS distance.
        """
        return self._lpips(pred, target).mean()


def lpips_metric(
    pred: torch.Tensor,
    target: torch.Tensor,
    net: str = "alex",
    assume_range: str = "auto",
) -> torch.Tensor:
    """
    Convenience function to compute LPIPS distance.

    Args:
        pred: Predicted image tensor of shape (B, 3, H, W).
        target: Ground truth image tensor of shape (B, 3, H, W).
        net: Backbone used by LPIPS ("alex", "vgg", etc.).
        assume_range:
            - "auto": if min < 0, assumes [-1, 1], else [0, 1] and rescales.
            - "0_1": assumes inputs are already in [0, 1].
            - "minus1_1": assumes inputs are already in [-1, 1].

    Returns:
        Scalar tensor with mean LPIPS distance.
    """
    pred = pred.to(dtype=torch.float32)
    target = target.to(dtype=torch.float32)

    if assume_range == "auto":
        if pred.min() < 0.0:
            # assume [-1, 1], leave as is
            pass
        else:
            # map [0, 1] to [-1, 1]
            pred = pred * 2.0 - 1.0
            target = target * 2.0 - 1.0
    elif assume_range == "0_1":
        pred = pred * 2.0 - 1.0
        target = target * 2.0 - 1.0
    elif assume_range == "minus1_1":
        # already in correct range
        pass
    else:
        raise ValueError(f"Unknown assume_range mode: {assume_range}")

    lpips_model = _LPIPSWrapper(net=net).to(pred.device)
    return lpips_model(pred, target)
