# SAMRBNET-Image-Inpainting

A complete PyTorch implementation of a **Self-Attention-guided Multi-Residual Block Network (SAMRBNET)** for image inpainting.

The model is built around a U-Net–style encoder–decoder with residual blocks, a self-attention bottleneck, gated feature fusion, and dilated convolutions. The codebase includes data pipelines, training / evaluation scripts, and single-image inference utilities.

---

## 1. Key Highlights

- Architecture
  - Encoder–decoder backbone with multi-level residual blocks.
  - Bottleneck self-attention over spatial features.
  - Element-wise gated fusion of residual and attention features.
  - Dilated convolution block to enlarge receptive field.

- Mask support
  - Center / rectangular masks.
  - Irregular stroke / doodle-style masks.

- Loss & metrics
  - Combined Perceptual (VGG19) + Content + TV loss.
  - PSNR, SSIM, L1 error.
  - Optional LPIPS (requires `lpips` package).

- End-to-end utilities
  - `scripts/train.py` – training.
  - `scripts/eval.py` – validation / test evaluation.
  - `scripts/infer.py` – single-image demo inference.

---

## 2. Repository Layout

SAMRBNET-Image-Inpainting/
    README.md
    requirements.txt
    .gitignore

    samrbnet/
        __init__.py
        losses.py
        metrics.py

        models/
            __init__.py
            blocks.py
            samrbnet.py

        data/
            __init__.py
            datasets.py
            masks.py

        utils/
            __init__.py
            train_utils.py

    scripts/
        train.py
        eval.py
        infer.py

    configs/
        celebahq_center.yaml

    tests/
        __init__.py
        test_model_shapes.py

    notebooks/
        (optional – for experiments / visualizations)

---

## 3. Installation

Clone the repository and install dependencies:

    git clone https://github.com/<your-username>/SAMRBNET-Image-Inpainting.git
    cd SAMRBNET-Image-Inpainting
    pip install -r requirements.txt

`requirements.txt` should include (at minimum):

- torch, torchvision
- numpy, opencv-python, Pillow
- tqdm, pyyaml
- lpips (for LPIPS metric, optional but recommended)

Make sure your PyTorch build matches your CUDA version if you use GPU.

---

## 4. Datasets & Masks

### 4.1 Directory Layout

The dataset is expected to be organized as:

    /path/to/dataset/
        train/
            img_0001.jpg
            img_0002.jpg
            ...
        val/
            ...
        test/
            ...

Images are automatically resized to `image_size × image_size` (default: `256 × 256`).

In `configs/celebahq_center.yaml`, configure:

    dataset:
      root: "/path/to/your/dataset"
      train_split: "train"
      val_split: "val"
      image_size: 256
      mask_mode: "center"      # or "irregular"
      irregular_mask_occlusion:
        - 0.2                  # min coverage (20%)
        - 0.4                  # max coverage (40%)
      batch_size: 8
      num_workers: 4

### 4.2 Dataset API

Defined in `samrbnet/data/datasets.py`:

    sample, path = dataset[idx]

- `sample` is a dict:
  - `sample["image"]`     – ground truth, `(3, H, W)`, float in `[0, 1]`
  - `sample["mask"]`      – binary mask, `(1, H, W)`, `1 = hole`, `0 = known`
  - `sample["corrupted"]` – masked image, `(3, H, W)` (zero-filled in the hole)
- `path` is the original image path (string).

This is what `train.py` and `eval.py` use through a `DataLoader`.

### 4.3 Mask Generation

Implemented in `samrbnet/data/masks.py`.

Center / rectangular mask:

    generate_center_mask(
        height, width,
        min_ratio=0.25,
        max_ratio=0.5,
    )

- Random rectangle with side lengths between `min_ratio` and `max_ratio`
  times the image dimensions.
- Position is random within the image.

Irregular / doodle-style mask:

    generate_irregular_mask(
        height, width,
        min_coverage=0.1,
        max_coverage=0.4,
        num_strokes_range=(5, 20),
    )

- Mask is formed from random strokes (lines and some circles) drawn on a canvas.
- The masked area ratio is approximately controlled by `[min_coverage, max_coverage]`.

---

## 5. Model Overview

### 5.1 Architecture

Defined in `samrbnet/models/samrbnet.py`:

Encoder

- 4 levels with downsampling via strided convolutions:
  - Level 1: `3 × 256 × 256 → 64 × 256 × 256` (residual blocks)
  - Level 2: `64 × 256 × 256 → 128 × 128 × 128`
  - Level 3: `128 × 128 × 128 → 256 × 64 × 64`
  - Level 4: `256 × 64 × 64 → 512 × 32 × 32` (bottleneck encoder)

Bottleneck

- Residual blocks at 512 channels (`F_res`).
- `SelfAttention2D` to build attention-enhanced features (`F_att`).
- Gated fusion: `F_gated = F_res * F_att` (element-wise).
- `DilatedConvBlock` with dilated convolutions to enlarge receptive field.

Decoder

- 3 upsampling stages with transposed convolutions.
- Skip connections from encoder levels (U-Net style).
- Final 3×3 conv to reconstruct RGB.
- Optional final activation: `"tanh"`, `"sigmoid"`, or `None`.

By default:

- Input: `(B, 3, 256, 256)` (masked image).
- Output: `(B, 3, 256, 256)` (reconstructed image).

### 5.2 Core Blocks

Implemented in `samrbnet/models/blocks.py`:

- `ResidualBlock` – conv–norm–ReLU with skip connection.
- `SelfAttention2D` – SAGAN-style non-local attention over spatial positions.
- `GatedFusion` – per-element multiplication of residual and attention features.
- `DilatedConvBlock` – dilated convolutions + norm + ReLU.

---

## 6. Loss Functions

Defined in `samrbnet/losses.py`:

Perceptual loss (`PerceptualLoss`)

- Uses a truncated VGG19 feature extractor (`VGGFeatureExtractor`).
- Standard ImageNet normalization.
- MSE between intermediate feature maps.

Content loss (`ContentLoss`)

- Pixel-wise MSE between prediction and ground truth.

Total variation loss (`TVLoss`)

- Encourages spatial smoothness by penalizing differences between neighboring pixels.

Combined loss (`CombinedLoss`)

- Returns `total_loss` and a dict of components:
  - `perceptual`
  - `content`
  - `tv`

Configurable in YAML:

    loss:
      lambda_perceptual: 1.0
      lambda_content: 1.0
      lambda_tv: 0.0001

Total loss:

    L_total = λ_perc * L_perc + λ_content * L_content + λ_tv * L_tv

---

## 7. Metrics

Implemented in `samrbnet/metrics.py`:

- `psnr(pred, target, data_range=1.0)`
- `ssim(pred, target, data_range=1.0)`
- `l1_error(pred, target)`

Optional LPIPS support:

- `_LPIPSWrapper` and `lpips_metric` (uses the external `lpips` package).

`evaluate_one_epoch` (in `samrbnet/utils/train_utils.py`) computes:

- PSNR
- SSIM
- L1
- LPIPS (if enabled)

over the whole validation / test set.

---

## 8. Training

### 8.1 Configuration

Main example config: `configs/celebahq_center.yaml`. Key parts:

    experiment_name: "samrbnet_celebahq_center"

    dataset:
      root: "/path/to/your/dataset"
      train_split: "train"
      val_split: "val"
      image_size: 256
      mask_mode: "center"
      irregular_mask_occlusion:
        - 0.2
        - 0.4
      batch_size: 8
      num_workers: 4

    model:
      in_channels: 3
      base_channels: 64
      use_batchnorm: true
      final_activation: "tanh"

    optimizer:
      lr: 0.0002
      weight_decay: 0.0001
      betas:
        - 0.9
        - 0.999

    scheduler:
      num_warmup_steps: 1000
      num_training_steps: 100000
      min_lr_ratio: 0.1

    loss:
      lambda_perceptual: 1.0
      lambda_content: 1.0
      lambda_tv: 0.0001

    training:
      num_epochs: 100
      device: "cuda"
      log_interval: 50
      output_dir: "checkpoints/celebahq_center"
      save_every: 5

    evaluation:
      compute_lpips: true
      lpips_net: "alex"

### 8.2 Running Training

    python scripts/train.py --config configs/celebahq_center.yaml

What happens:

- Builds `InpaintingDataset` for `train` and `val` splits.
- Creates `SAMRBNET`, `CombinedLoss`, AdamW optimizer, and Warmup + Cosine scheduler.
- For each epoch:
  - `train_one_epoch` runs a full pass over the training set.
  - `evaluate_one_epoch` runs on the validation set (PSNR / SSIM / L1 / LPIPS).
  - Checkpoints are saved to `training.output_dir`.

Checkpoint format (per epoch):

    {
      "epoch": <int>,
      "model_state": model.state_dict(),
      "optimizer_state": optimizer.state_dict(),
      "scheduler_state": scheduler.state_dict(),
      "config": <full config dict>,
    }

---

## 9. Evaluation

To evaluate a specific checkpoint:

    python scripts/eval.py \
      --config configs/celebahq_center.yaml \
      --checkpoint checkpoints/celebahq_center/samrbnet_epoch_0100.pth \
      --split val

- `--split` can be `val` or `test` depending on how your dataset is organized.
- Uses the same dataset settings from the config (root, image_size, mask_mode, etc.).
- Prints mean PSNR, SSIM, L1, and LPIPS for that split.

---

## 10. Single-Image Inference

Use `scripts/infer.py` to inpaint a single image using a trained checkpoint.

### 10.1 Auto-generated center mask

    python scripts/infer.py \
      --checkpoint checkpoints/celebahq_center/samrbnet_epoch_0100.pth \
      --image path/to/input.jpg \
      --output outputs/inpainted_auto_mask.jpg \
      --device cuda \
      --image_size 256

Automatically generates a random center-style mask with:

- `center_min_ratio` (default 0.25)
- `center_max_ratio` (default 0.5)

### 10.2 Custom mask

Provide your own binary mask image (white = hole, black = known):

    python scripts/infer.py \
      --checkpoint checkpoints/celebahq_center/samrbnet_epoch_0100.pth \
      --image path/to/input.jpg \
      --mask path/to/mask.png \
      --output outputs/inpainted_custom_mask.jpg \
      --device cuda \
      --image_size 256

The script:

1. Loads and resizes the image and mask to `image_size × image_size`.
2. Builds `corrupted = image * (1 - mask)`.
3. Runs the model.
4. Converts output to `[0, 1]` and saves it to the given `--output` path.

---

## 11. Testing

A basic shape test is available in `tests/test_model_shapes.py`:

    pytest -q

This confirms that:

- Input: `(1, 3, 256, 256)`
- Output: `(1, 3, 256, 256)`

for `SAMRBNET`.

You can extend the tests with additional checks (e.g., mask shapes, loss behavior) as needed.

---