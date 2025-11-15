"""
Evaluation entry point for SAMRBNET.

Example usage:

    python scripts/eval.py \
        --config configs/celebahq_center.yaml \
        --checkpoint checkpoints/celebahq_center/samrbnet_epoch_0100.pth
"""

import argparse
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
from samrbnet.data.datasets import InpaintingDataset
from samrbnet.utils.train_utils import evaluate_one_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SAMRBNET for image inpainting.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint (.pth).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        help="Dataset split to evaluate on (e.g., 'val' or 'test').",
    )
    return parser.parse_args()


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    dataset_cfg = config.get("dataset", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    eval_cfg = config.get("evaluation", {})

    device_str = train_cfg.get("device", "cuda")
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; falling back to CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    # ----------------------------------------------------------------------
    # Dataset and DataLoader
    # ----------------------------------------------------------------------
    root = dataset_cfg.get("root", "")
    split = args.split
    image_size = int(dataset_cfg.get("image_size", 256))
    mask_mode = dataset_cfg.get("mask_mode", "center")
    irregular_occ = dataset_cfg.get("irregular_mask_occlusion", None)
    if irregular_occ is not None:
        irregular_occ = tuple(float(x) for x in irregular_occ)

    batch_size = int(dataset_cfg.get("batch_size", 8))
    num_workers = int(dataset_cfg.get("num_workers", 4))

    dataset = InpaintingDataset(
        root=root,
        split=split,
        image_size=image_size,
        mask_mode=mask_mode,
        irregular_mask_occlusion=irregular_occ,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # ----------------------------------------------------------------------
    # Model
    # ----------------------------------------------------------------------
    model = SAMRBNET(
        in_channels=model_cfg.get("in_channels", 3),
        base_channels=model_cfg.get("base_channels", 64),
        use_batchnorm=bool(model_cfg.get("use_batchnorm", True)),
        final_activation=model_cfg.get("final_activation", "tanh"),
    )
    model.to(device)

    # ----------------------------------------------------------------------
    # Load checkpoint
    # ----------------------------------------------------------------------
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"Loading checkpoint: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=device)

    model_state = state.get("model_state", state)
    model.load_state_dict(model_state, strict=True)

    # ----------------------------------------------------------------------
    # Evaluation
    # ----------------------------------------------------------------------
    compute_lpips = bool(eval_cfg.get("compute_lpips", True))
    lpips_net = eval_cfg.get("lpips_net", "alex")

    print(f"Evaluating on split: {split}")
    print(f"  Device: {device}")
    print(f"  Dataset size: {len(dataset)}")

    metrics = evaluate_one_epoch(
        model=model,
        dataloader=dataloader,
        device=device,
        compute_lpips=compute_lpips,
        lpips_net=lpips_net,
    )

    print("\nEvaluation results:")
    print(f"  PSNR : {metrics['psnr']:.4f}")
    print(f"  SSIM : {metrics['ssim']:.4f}")
    print(f"  L1   : {metrics['l1']:.6f}")
    print(f"  LPIPS: {metrics['lpips']:.6f}")


if __name__ == "__main__":
    main()