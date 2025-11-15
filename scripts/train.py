"""
Training entry point for SAMRBNET.

Example usage:

    python scripts/train.py --config configs/celebahq_center.yaml
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict

import yaml
import torch
from torch.utils.data import DataLoader

# Make project root importable when running as a script
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from samrbnet.models import SAMRBNET
from samrbnet.losses import CombinedLoss
from samrbnet.data.datasets import InpaintingDataset
from samrbnet.utils.train_utils import (
    create_optimizer,
    create_scheduler,
    train_one_epoch,
    evaluate_one_epoch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SAMRBNET for image inpainting.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file.",
    )
    return parser.parse_args()


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def set_random_seed(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    # ----------------------------------------------------------------------
    # Basic settings
    # ----------------------------------------------------------------------
    exp_name = config.get("experiment_name", "samrbnet_experiment")
    dataset_cfg = config.get("dataset", {})
    model_cfg = config.get("model", {})
    optim_cfg = config.get("optimizer", {})
    sched_cfg = config.get("scheduler", {})
    loss_cfg = config.get("loss", {})
    train_cfg = config.get("training", {})
    eval_cfg = config.get("evaluation", {})

    output_dir = Path(train_cfg.get("output_dir", f"checkpoints/{exp_name}"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save a copy of the config for reference
    config_copy_path = output_dir / "config.yaml"
    if not config_copy_path.exists():
        with open(config_copy_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f)

    device_str = train_cfg.get("device", "cuda")
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; falling back to CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    seed = int(train_cfg.get("seed", 42))
    set_random_seed(seed)

    # ----------------------------------------------------------------------
    # Datasets and loaders
    # ----------------------------------------------------------------------
    root = dataset_cfg.get("root", "")
    train_split = dataset_cfg.get("train_split", "train")
    val_split = dataset_cfg.get("val_split", "val")
    image_size = int(dataset_cfg.get("image_size", 256))
    mask_mode = dataset_cfg.get("mask_mode", "center")
    irregular_occ = dataset_cfg.get("irregular_mask_occlusion", None)
    if irregular_occ is not None:
        irregular_occ = tuple(float(x) for x in irregular_occ)

    batch_size = int(dataset_cfg.get("batch_size", 8))
    num_workers = int(dataset_cfg.get("num_workers", 4))

    train_dataset = InpaintingDataset(
        root=root,
        split=train_split,
        image_size=image_size,
        mask_mode=mask_mode,
        irregular_mask_occlusion=irregular_occ,
    )
    val_dataset = InpaintingDataset(
        root=root,
        split=val_split,
        image_size=image_size,
        mask_mode=mask_mode,
        irregular_mask_occlusion=irregular_occ,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # ----------------------------------------------------------------------
    # Model, loss, optimizer, scheduler
    # ----------------------------------------------------------------------
    model = SAMRBNET(
        in_channels=model_cfg.get("in_channels", 3),
        base_channels=model_cfg.get("base_channels", 64),
        use_batchnorm=bool(model_cfg.get("use_batchnorm", True)),
        final_activation=model_cfg.get("final_activation", "tanh"),
    )
    model.to(device)

    loss_fn = CombinedLoss(
        lambda_perceptual=float(loss_cfg.get("lambda_perceptual", 1.0)),
        lambda_content=float(loss_cfg.get("lambda_content", 1.0)),
        lambda_tv=float(loss_cfg.get("lambda_tv", 1e-4)),
    )

    optimizer = create_optimizer(
        model,
        lr=float(optim_cfg.get("lr", 2e-4)),
        weight_decay=float(optim_cfg.get("weight_decay", 1e-4)),
        betas=tuple(optim_cfg.get("betas", (0.9, 0.999))),
    )

    # Determine total training steps (iterations)
    num_epochs = int(train_cfg.get("num_epochs", 100))
    steps_per_epoch = max(1, len(train_loader))
    default_total_steps = num_epochs * steps_per_epoch

    num_warmup_steps = int(sched_cfg.get("num_warmup_steps", 1000))
    num_training_steps = int(sched_cfg.get("num_training_steps", default_total_steps))
    min_lr_ratio = float(sched_cfg.get("min_lr_ratio", 0.1))

    scheduler = create_scheduler(
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        min_lr_ratio=min_lr_ratio,
    )

    # ----------------------------------------------------------------------
    # Training loop
    # ----------------------------------------------------------------------
    log_interval = int(train_cfg.get("log_interval", 50))
    save_every = int(train_cfg.get("save_every", 5))

    compute_lpips = bool(eval_cfg.get("compute_lpips", True))
    lpips_net = eval_cfg.get("lpips_net", "alex")

    print(f"Starting training: {exp_name}")
    print(f"  Device: {device}")
    print(f"  Output dir: {output_dir}")
    print(f"  Num epochs: {num_epochs}")
    print(f"  Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")

    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")

        train_stats = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            scheduler=scheduler,
            log_interval=log_interval,
        )

        print(
            "  Train - "
            f"Total: {train_stats['loss_total']:.4f}, "
            f"Perc: {train_stats['loss_perceptual']:.4f}, "
            f"Content: {train_stats['loss_content']:.4f}, "
            f"TV: {train_stats['loss_tv']:.6f}"
        )

        val_stats = evaluate_one_epoch(
            model=model,
            dataloader=val_loader,
            device=device,
            compute_lpips=compute_lpips,
            lpips_net=lpips_net,
        )

        print(
            "  Val   - "
            f"PSNR: {val_stats['psnr']:.4f}, "
            f"SSIM: {val_stats['ssim']:.4f}, "
            f"L1: {val_stats['l1']:.6f}, "
            f"LPIPS: {val_stats['lpips']:.6f}"
        )

        # Save checkpoint
        if (epoch % save_every == 0) or (epoch == num_epochs):
            ckpt_path = output_dir / f"samrbnet_epoch_{epoch:04d}.pth"
            state = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict()
                if scheduler is not None
                else None,
                "config": config,
            }
            torch.save(state, ckpt_path)
            print(f"  Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()