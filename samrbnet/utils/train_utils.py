"""
Training utilities for SAMRBNET.

This module contains:
- Helper functions for creating optimizers and learning-rate schedulers.
- Core training and evaluation loop utilities.
"""

from __future__ import annotations

from typing import Dict, Tuple, Optional

import math
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from samrbnet.losses import CombinedLoss
from samrbnet.metrics import psnr, ssim, l1_error, _LPIPSWrapper


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------


def create_optimizer(
    model: nn.Module,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    betas: Tuple[float, float] = (0.9, 0.999),
) -> Optimizer:
    """
    Create an AdamW optimizer for SAMRBNET.

    Args:
        model:
            Model whose parameters will be optimized.
        lr:
            Initial learning rate.
        weight_decay:
            Weight decay coefficient.
        betas:
            AdamW beta parameters.

    Returns:
        Configured AdamW optimizer instance.
    """
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        betas=betas,
    )
    return optimizer


# ---------------------------------------------------------------------------
# Warmup + Cosine LR scheduler
# ---------------------------------------------------------------------------


class WarmupCosineScheduler(_LRScheduler):
    """
    Linear warmup followed by cosine decay scheduler.

    - For the first `num_warmup_steps`, the learning rate increases linearly
      from 0 to the base learning rate.
    - For the remaining steps, the learning rate follows a cosine decay from
      the base learning rate down to `min_lr_ratio * base_lr`.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        num_warmup_steps: int,
        num_training_steps: int,
        min_lr_ratio: float = 0.1,
        last_epoch: int = -1,
    ) -> None:
        self.num_warmup_steps = max(0, int(num_warmup_steps))
        self.num_training_steps = max(1, int(num_training_steps))
        self.min_lr_ratio = float(min_lr_ratio)

        if self.num_warmup_steps > self.num_training_steps:
            self.num_warmup_steps = self.num_training_steps

        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self):
        """
        Compute the learning rate for the current step.
        """
        step = self.last_epoch  # _LRScheduler increments last_epoch before this

        if step < self.num_warmup_steps and self.num_warmup_steps > 0:
            # Linear warmup: 0 -> base_lr
            warmup_factor = float(step) / float(max(1, self.num_warmup_steps))
            return [base_lr * warmup_factor for base_lr in self.base_lrs]

        # Cosine decay
        progress = float(step - self.num_warmup_steps) / float(
            max(1, self.num_training_steps - self.num_warmup_steps)
        )
        progress = min(max(progress, 0.0), 1.0)

        # Cosine from 1.0 -> min_lr_ratio
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        scale = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

        return [base_lr * scale for base_lr in self.base_lrs]


def create_scheduler(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.1,
) -> WarmupCosineScheduler:
    """
    Create a warmup + cosine decay learning-rate scheduler.

    Args:
        optimizer:
            Optimizer whose learning rate will be scheduled.
        num_warmup_steps:
            Number of initial steps used for linear warmup.
        num_training_steps:
            Total number of training steps (iterations).
        min_lr_ratio:
            Final learning rate will be `min_lr_ratio * base_lr`.

    Returns:
        Configured WarmupCosineScheduler instance.
    """
    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        min_lr_ratio=min_lr_ratio,
    )
    return scheduler


# ---------------------------------------------------------------------------
# Training / evaluation loops
# ---------------------------------------------------------------------------


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: Optimizer,
    loss_fn: CombinedLoss,
    device: torch.device,
    scheduler: Optional[_LRScheduler] = None,
    log_interval: int = 50,
) -> Dict[str, float]:
    """
    Run one training epoch.

    Args:
        model:
            SAMRBNET model.
        dataloader:
            DataLoader yielding (sample_dict, path_str) from InpaintingDataset.
        optimizer:
            Optimizer instance (e.g., AdamW).
        loss_fn:
            CombinedLoss instance returning (total_loss, components_dict).
        device:
            Computation device (e.g., torch.device("cuda")).
        scheduler:
            Optional learning-rate scheduler. If provided, `scheduler.step()`
            is called once per iteration.
        log_interval:
            Print loss stats every `log_interval` iterations (optional).

    Returns:
        Dictionary with average loss values over the epoch:
            {
                "loss_total": float,
                "loss_perceptual": float,
                "loss_content": float,
                "loss_tv": float
            }
    """
    model.train()

    total_loss_sum = 0.0
    perc_sum = 0.0
    cont_sum = 0.0
    tv_sum = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc="Train", leave=False)

    for batch_idx, (sample, _) in enumerate(pbar, start=1):
        images = sample["image"].to(device)       # ground truth
        corrupted = sample["corrupted"].to(device)

        optimizer.zero_grad(set_to_none=True)

        pred = model(corrupted)

        total_loss, components = loss_fn(pred, images)
        total_loss.backward()
        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        # Accumulate losses
        total_loss_val = float(total_loss.detach().cpu())
        perc_val = float(components["perceptual"].detach().cpu())
        cont_val = float(components["content"].detach().cpu())
        tv_val = float(components["tv"].detach().cpu())

        total_loss_sum += total_loss_val
        perc_sum += perc_val
        cont_sum += cont_val
        tv_sum += tv_val
        num_batches += 1

        if log_interval > 0 and batch_idx % log_interval == 0:
            pbar.set_postfix(
                {
                    "loss": f"{total_loss_val:.4f}",
                    "perc": f"{perc_val:.4f}",
                    "cont": f"{cont_val:.4f}",
                    "tv": f"{tv_val:.6f}",
                }
            )

    if num_batches == 0:
        return {
            "loss_total": 0.0,
            "loss_perceptual": 0.0,
            "loss_content": 0.0,
            "loss_tv": 0.0,
        }

    avg_total = total_loss_sum / num_batches
    avg_perc = perc_sum / num_batches
    avg_cont = cont_sum / num_batches
    avg_tv = tv_sum / num_batches

    return {
        "loss_total": avg_total,
        "loss_perceptual": avg_perc,
        "loss_content": avg_cont,
        "loss_tv": avg_tv,
    }


def evaluate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    compute_lpips: bool = True,
    lpips_net: str = "alex",
) -> Dict[str, float]:
    """
    Run one evaluation epoch (validation or test).

    Computes PSNR, SSIM, L1 error over the full dataset, and optionally LPIPS.

    Args:
        model:
            SAMRBNET model.
        dataloader:
            DataLoader yielding (sample_dict, path_str) from InpaintingDataset.
        device:
            Computation device (e.g., torch.device("cuda")).
        compute_lpips:
            Whether to compute LPIPS (requires the lpips package).
        lpips_net:
            Backbone network for LPIPS ("alex", "vgg", etc.).

    Returns:
        Dictionary with average metrics:
            {
                "psnr": float,
                "ssim": float,
                "l1": float,
                "lpips": float (if compute_lpips) or None
            }
    """
    model.eval()

    psnr_vals = []
    ssim_vals = []
    l1_vals = []
    lpips_vals = []

    lpips_model: Optional[_LPIPSWrapper] = None
    if compute_lpips:
        try:
            lpips_model = _LPIPSWrapper(net=lpips_net).to(device)
        except RuntimeError:
            # lpips package not installed; skip LPIPS computation
            lpips_model = None
            compute_lpips = False

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Eval", leave=False)

        for sample, _ in pbar:
            images = sample["image"].to(device)       # ground truth, [0, 1]
            corrupted = sample["corrupted"].to(device)

            pred = model(corrupted)                   # typically in [-1, 1] if tanh

            # Convert predictions to [0, 1] range for PSNR/SSIM/L1
            if pred.min() < 0.0:
                pred_01 = (pred + 1.0) / 2.0
            else:
                pred_01 = pred.clamp(0.0, 1.0)

            target_01 = images.clamp(0.0, 1.0)

            # Core metrics
            psnr_val = psnr(pred_01, target_01, data_range=1.0)
            ssim_val = ssim(pred_01, target_01, data_range=1.0)
            l1_val = l1_error(pred_01, target_01)

            psnr_vals.append(float(psnr_val.detach().cpu()))
            ssim_vals.append(float(ssim_val.detach().cpu()))
            l1_vals.append(float(l1_val.detach().cpu()))

            # LPIPS (expects inputs in [-1, 1])
            if compute_lpips and lpips_model is not None:
                if pred.min() < 0.0:
                    pred_lpips = pred
                else:
                    pred_lpips = pred_01 * 2.0 - 1.0

                target_lpips = target_01 * 2.0 - 1.0

                lpips_val = lpips_model(pred_lpips, target_lpips)
                lpips_vals.append(float(lpips_val.detach().cpu()))

    def _mean(values):
        return sum(values) / len(values) if values else 0.0

    metrics_dict: Dict[str, float] = {
        "psnr": _mean(psnr_vals),
        "ssim": _mean(ssim_vals),
        "l1": _mean(l1_vals),
    }

    if compute_lpips:
        metrics_dict["lpips"] = _mean(lpips_vals) if lpips_vals else 0.0
    else:
        metrics_dict["lpips"] = float("nan")

    return metrics_dict