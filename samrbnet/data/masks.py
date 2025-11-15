"""
Mask generation utilities for image inpainting.

Mask types:
- Center / rectangular masks.
- Irregular stroke / doodle-style masks.
"""

from __future__ import annotations

import math
import random
from typing import Optional, Tuple

import torch


def generate_center_mask(
    height: int,
    width: int,
    min_ratio: float = 0.25,
    max_ratio: float = 0.5,
    rng: Optional[random.Random] = None,
) -> torch.Tensor:
    """
    Create a rectangular center-style mask for an image.

    The rectangle size is chosen randomly so that its height and width are
    within [min_ratio, max_ratio] of the corresponding image dimensions,
    and its position is randomly placed inside the image.

    Args:
        height:
            Image height (H).
        width:
            Image width (W).
        min_ratio:
            Minimum fraction of the image dimension used for the rectangle
            side lengths (e.g., 0.25 means at least 25% of H/W).
        max_ratio:
            Maximum fraction of the image dimension used for the rectangle
            side lengths.
        rng:
            Optional `random.Random` instance for deterministic behavior.

    Returns:
        Binary mask tensor of shape (1, H, W), where
            1.0 = masked (hole),
            0.0 = known region.
    """
    if rng is None:
        rng = random.Random()

    # Clamp ratios to sensible bounds
    min_ratio = max(0.0, min(min_ratio, 1.0))
    max_ratio = max(min_ratio, min(max_ratio, 1.0))

    # Random side lengths as fractions of height and width
    h_ratio = rng.uniform(min_ratio, max_ratio)
    w_ratio = rng.uniform(min_ratio, max_ratio)

    rect_h = max(1, int(round(h_ratio * height)))
    rect_w = max(1, int(round(w_ratio * width)))

    rect_h = min(rect_h, height)
    rect_w = min(rect_w, width)

    # Random top-left corner such that rectangle fits in the image
    max_y = height - rect_h
    max_x = width - rect_w

    y0 = rng.randint(0, max_y) if max_y > 0 else 0
    x0 = rng.randint(0, max_x) if max_x > 0 else 0

    # Create binary mask
    mask = torch.zeros((1, height, width), dtype=torch.float32)
    mask[:, y0 : y0 + rect_h, x0 : x0 + rect_w] = 1.0
    return mask


def generate_irregular_mask(
    height: int,
    width: int,
    min_coverage: float = 0.1,
    max_coverage: float = 0.4,
    num_strokes_range: Tuple[int, int] = (5, 20),
    rng: Optional[random.Random] = None,
) -> torch.Tensor:
    """
    Create an irregular / stroke-style mask for an image.

    The mask is built by drawing random line strokes until the approximate
    masked area ratio falls within [min_coverage, max_coverage].

    Args:
        height:
            Image height (H).
        width:
            Image width (W).
        min_coverage:
            Minimum fraction of pixels that should be masked.
        max_coverage:
            Maximum fraction of pixels that should be masked.
        num_strokes_range:
            Tuple (min_strokes, max_strokes) specifying the range of the
            number of strokes to draw.
        rng:
            Optional `random.Random` instance for deterministic behavior.

    Returns:
        Binary mask tensor of shape (1, H, W), where
            1.0 = masked (hole),
            0.0 = known region.
    """
    import numpy as np
    import cv2

    if rng is None:
        rng = random.Random()

    min_coverage = max(0.0, min(min_coverage, 1.0))
    max_coverage = max(min_coverage, min(max_coverage, 1.0))

    min_strokes, max_strokes = num_strokes_range
    min_strokes = max(1, min_strokes)
    max_strokes = max(min_strokes, max_strokes)

    mask_np = np.zeros((height, width), dtype=np.uint8)

    target_min_pixels = int(min_coverage * height * width)
    target_max_pixels = int(max_coverage * height * width)

    # Draw strokes iteratively
    num_strokes = rng.randint(min_strokes, max_strokes)
    for _ in range(num_strokes):
        # Random endpoints for the stroke
        x1 = rng.randint(0, width - 1)
        y1 = rng.randint(0, height - 1)
        x2 = rng.randint(0, width - 1)
        y2 = rng.randint(0, height - 1)

        # Random thickness relative to image size
        max_thickness = max(1, min(height, width) // 10)
        thickness = rng.randint(1, max_thickness)

        cv2.line(mask_np, (x1, y1), (x2, y2), color=255, thickness=thickness)

        # Optionally add some random circles for variation
        if rng.random() < 0.3:
            radius = rng.randint(1, max_thickness)
            cx = rng.randint(0, width - 1)
            cy = rng.randint(0, height - 1)
            cv2.circle(mask_np, (cx, cy), radius, color=255, thickness=-1)

        # Check coverage
        masked_pixels = int(mask_np.sum() / 255)
        if (
            masked_pixels >= target_min_pixels
            and masked_pixels <= target_max_pixels
        ):
            break

    # Ensure binary values {0, 1}
    mask_np = (mask_np > 0).astype("float32")

    mask = torch.from_numpy(mask_np).unsqueeze(0)  # (1, H, W)
    return mask