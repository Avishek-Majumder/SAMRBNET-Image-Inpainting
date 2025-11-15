"""
Dataset definitions for image inpainting.

This module provides a generic `InpaintingDataset` that can work with
different image collections and mask generation modes.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms as T

from .masks import generate_center_mask, generate_irregular_mask


def _list_images(
    root: Path,
    exts: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp"),
) -> List[Path]:
    """
    Recursively list all image files under `root` with given extensions.
    """
    paths: List[Path] = []
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if fname.lower().endswith(exts):
                paths.append(Path(dirpath) / fname)
    paths.sort()
    return paths


class InpaintingDataset(Dataset):
    """
    Generic image inpainting dataset.

    Expected directory layout:
        root/
            train/
                *.jpg / *.png / ...
            val/
                ...
            test/
                ...

    __getitem__ returns:
        (sample_dict, path_str)

    where sample_dict is:
        {
            "image":     ground truth image tensor, shape (3, H, W)
            "mask":      binary mask tensor, shape (1, H, W), 1 = hole, 0 = known
            "corrupted": masked image tensor, shape (3, H, W)
        }
    and path_str is the original file path as a string.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        image_size: int = 256,
        mask_mode: str = "center",  # "center" or "irregular"
        irregular_mask_occlusion: Optional[Tuple[float, float]] = None,
        image_extension: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp"),
        transform: Optional[Callable] = None,
        mask_transform: Optional[Callable] = None,
        seed: Optional[int] = None,
    ) -> None:
        """
        Args:
            root:
                Root directory of the dataset. The dataset expects subfolders
                named "train", "val", and "test" (or at least the one
                specified by `split`).
            split:
                One of {"train", "val", "test"}.
            image_size:
                Target spatial size for images (H = W = image_size).
            mask_mode:
                "center"    -> use rectangular / center-style masks.
                "irregular" -> use stroke/doodle-style irregular masks.
            irregular_mask_occlusion:
                Only used when mask_mode == "irregular".
                Tuple (min_coverage, max_coverage) specifying the approximate
                fraction of pixels to be masked out.
                Example: (0.2, 0.4) for 20–40% occlusion.
            image_extension:
                Accepted image file extensions.
            transform:
                Optional transform applied to the ground truth image after
                resizing. If None, a default Resize+ToTensor pipeline is used.
            mask_transform:
                Optional transform applied to the generated mask. If None,
                masks are returned as float tensors with shape (1, H, W).
            seed:
                Optional random seed for reproducible mask generation.
        """
        super().__init__()

        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.mask_mode = mask_mode
        self.irregular_mask_occlusion = irregular_mask_occlusion
        self.image_extension = image_extension

        if self.mask_mode not in {"center", "irregular"}:
            raise ValueError(f"Unsupported mask_mode: {self.mask_mode}")

        # RNG for mask generation
        self._rng = random.Random(seed) if seed is not None else random.Random()

        # Resolve split directory and list images
        split_dir = self.root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        self.image_paths: List[Path] = _list_images(split_dir, exts=image_extension)
        if len(self.image_paths) == 0:
            raise RuntimeError(f"No images found in: {split_dir}")

        # Default image transform: resize + ToTensor (values in [0, 1])
        if transform is None:
            self.transform = T.Compose(
                [
                    T.Resize((image_size, image_size)),
                    T.ToTensor(),
                ]
            )
        else:
            self.transform = transform

        # Mask transform (optional)
        self.mask_transform = mask_transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_image(self, path: Path) -> torch.Tensor:
        """
        Load an image file, convert to RGB, resize, and apply transforms.

        Returns:
            Tensor of shape (3, H, W).
        """
        img = Image.open(path).convert("RGB")
        img_t = self.transform(img)

        # Ensure shape is (3, H, W)
        if img_t.ndim == 2:
            img_t = img_t.unsqueeze(0).repeat(3, 1, 1)
        elif img_t.shape[0] != 3:
            img_t = img_t[:3, :, :]
        return img_t

    def _generate_mask(self, height: int, width: int) -> torch.Tensor:
        """
        Generate a binary mask of shape (1, H, W) according to the selected
        mask mode.
        """
        if self.mask_mode == "center":
            mask = generate_center_mask(
                height=height,
                width=width,
                rng=self._rng,
            )
        elif self.mask_mode == "irregular":
            if self.irregular_mask_occlusion is None:
                occ_range = (0.2, 0.4)
            else:
                occ_range = self.irregular_mask_occlusion

            min_cov, max_cov = occ_range
            mask = generate_irregular_mask(
                height=height,
                width=width,
                min_coverage=min_cov,
                max_coverage=max_cov,
                rng=self._rng,
            )
        else:
            raise ValueError(f"Unsupported mask_mode: {self.mask_mode}")

        if not isinstance(mask, torch.Tensor):
            mask = torch.as_tensor(mask, dtype=torch.float32)

        mask = mask.to(dtype=torch.float32)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)  # (1, H, W)
        return mask

    def __getitem__(self, index: int) -> Tuple[Dict[str, torch.Tensor], str]:
        """
        Get a single sample.

        Returns:
            sample_dict, path_str

        sample_dict:
            {
                "image":     ground truth image, shape (3, H, W)
                "mask":      binary mask, shape (1, H, W)
                "corrupted": masked image, shape (3, H, W)
            }

        path_str:
            Absolute path to the original image file as a string.
        """
        path = self.image_paths[index]
        gt_image = self._load_image(path)  # (3, H, W)

        _, h, w = gt_image.shape

        # Generate mask
        mask = self._generate_mask(height=h, width=w)  # (1, H, W)

        # Optional mask transform
        if self.mask_transform is not None:
            mask = self.mask_transform(mask)

        # Ensure mask values are in {0, 1}
        mask = (mask > 0.5).float()

        # Build corrupted image: zero-fill inside the hole
        corrupted = gt_image * (1.0 - mask)

        sample: Dict[str, torch.Tensor] = {
            "image": gt_image,
            "mask": mask,
            "corrupted": corrupted,
        }

        return sample, str(path)
