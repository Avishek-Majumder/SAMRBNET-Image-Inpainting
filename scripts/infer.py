"""
Single-image inference / demo entry point for SAMRBNET.

Examples:

    # Auto-generate a center mask
    python scripts/infer.py \
        --checkpoint checkpoints/celebahq_center/samrbnet_epoch_0100.pth \
        --image path/to/input.jpg \
        --output outputs/inpainted.jpg

    # Use an external mask image (white = hole, black = known)
    python scripts/infer.py \
        --checkpoint checkpoints/celebahq_center/samrbnet_epoch_0100.pth \
        --image path/to/input.jpg \
        --mask path/to/mask.png \
        --output outputs/inpainted.jpg
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torchvision import transforms as T
from PIL import Image
import yaml

# Make project root importable when running as a script
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from samrbnet.models import SAMRBNET
from samrbnet.data.masks import generate_center_mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-image inference with SAMRBNET.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint (.pth).",
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image.",
    )
    parser.add_argument(
        "--mask",
        type=str,
        default=None,
        help="Optional path to binary mask image (white = hole, black = known). "
             "If not provided, a center-style mask is generated automatically.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to save the inpainted output image.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use: 'cuda' or 'cpu'.",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=256,
        help="Resize input (and mask) to this square size before inference.",
    )
    parser.add_argument(
        "--center_min_ratio",
        type=float,
        default=0.25,
        help="Minimum side-length ratio for auto-generated center mask.",
    )
    parser.add_argument(
        "--center_max_ratio",
        type=float,
        default=0.5,
        help="Maximum side-length ratio for auto-generated center mask.",
    )
    return parser.parse_args()


def load_config_from_checkpoint(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Try to load the stored config from the checkpoint.
    If not present, return a minimal empty dict.
    """
    cfg = state.get("config", {})
    if cfg is None:
        cfg = {}
    return cfg


def build_model_from_state(
    state: Dict[str, Any],
    device: torch.device,
) -> SAMRBNET:
    """
    Build a SAMRBNET model using config stored in checkpoint (if available),
    then load weights.
    """
    cfg = load_config_from_checkpoint(state)
    model_cfg = cfg.get("model", {})

    model = SAMRBNET(
        in_channels=model_cfg.get("in_channels", 3),
        base_channels=model_cfg.get("base_channels", 64),
        use_batchnorm=bool(model_cfg.get("use_batchnorm", True)),
        final_activation=model_cfg.get("final_activation", "tanh"),
    )
    model.to(device)

    model_state = state.get("model_state", state)
    model.load_state_dict(model_state, strict=True)
    model.eval()

    return model


def load_and_preprocess_image(path: str, image_size: int) -> torch.Tensor:
    """
    Load an RGB image, resize, and convert to tensor in [0, 1].

    Returns:
        Tensor of shape (3, H, W).
    """
    img = Image.open(path).convert("RGB")
    transform = T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
        ]
    )
    img_t = transform(img)

    # Ensure 3 channels
    if img_t.ndim == 2:
        img_t = img_t.unsqueeze(0).repeat(3, 1, 1)
    elif img_t.shape[0] != 3:
        img_t = img_t[:3, :, :]
    return img_t


def load_or_generate_mask(
    image_size: int,
    mask_path: Optional[str],
    center_min_ratio: float,
    center_max_ratio: float,
) -> torch.Tensor:
    """
    Either load a user-provided mask image or generate a center mask.

    For external masks, white (1.0) denotes the hole region, black (0.0)
    denotes the known region.

    Returns:
        Binary tensor of shape (1, H, W) with values in {0, 1}.
    """
    if mask_path is not None:
        mask_img = Image.open(mask_path).convert("L")
        transform = T.Compose(
            [
                T.Resize((image_size, image_size)),
                T.ToTensor(),  # yields values in [0, 1]
            ]
        )
        mask_t = transform(mask_img)  # (1, H, W)
        mask_bin = (mask_t > 0.5).float()
        return mask_bin

    # Auto-generate center mask
    mask = generate_center_mask(
        height=image_size,
        width=image_size,
        min_ratio=center_min_ratio,
        max_ratio=center_max_ratio,
    )
    # Already (1, H, W), values in {0, 1}
    return mask


def save_tensor_as_image(tensor: torch.Tensor, path: str) -> None:
    """
    Save a (3, H, W) tensor as an image, assuming values in [0, 1].
    """
    tensor = tensor.clamp(0.0, 1.0)
    img = T.ToPILImage()(tensor.cpu())
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main() -> None:
    args = parse_args()

    # Device
    device_str = args.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; falling back to CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    # Load checkpoint
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"Loading checkpoint: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=device)

    # Build model from checkpoint config
    model = build_model_from_state(state, device=device)

    # Load image and mask
    if not Path(args.image).is_file():
        raise FileNotFoundError(f"Input image not found: {args.image}")

    img = load_and_preprocess_image(args.image, args.image_size)  # (3, H, W)
    mask = load_or_generate_mask(
        image_size=args.image_size,
        mask_path=args.mask,
        center_min_ratio=args.center_min_ratio,
        center_max_ratio=args.center_max_ratio,
    )  # (1, H, W)

    # Build corrupted input
    corrupted = img * (1.0 - mask)

    # Move to device and add batch dimension
    corrupted = corrupted.unsqueeze(0).to(device)  # (1, 3, H, W)

    with torch.no_grad():
        pred = model(corrupted)  # (1, 3, H, W)

    # Convert model output to [0, 1] range for saving
    if pred.min() < 0.0:
        pred_01 = (pred + 1.0) / 2.0
    else:
        pred_01 = pred

    pred_img = pred_01[0]  # (3, H, W)

    save_tensor_as_image(pred_img, args.output)
    print(f"Saved inpainted image to: {args.output}")


if __name__ == "__main__":
    main()
