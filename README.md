# DSATNet Segmentation Pipeline

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Not%20Specified-lightgrey.svg)](#license)

DSATNet is a medical-image binary segmentation implementation that combines hierarchical SwinV2 features with frozen Segment Anything Model (SAM) ViT-B features. This repository provides a complete training, validation, test, checkpoint-resume, and evaluation workflow.

> **Implementation status:** The code in this repository is a documented reconstruction. It is not the original authors' recovered training source or a complete implementation of every unpublished paper detail. The architecture and fusion behavior are therefore described as implemented here, not as a reproduction guarantee.

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [Model Architecture](#model-architecture)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Outputs and Metrics](#outputs-and-metrics)
- [Configuration Reference](#configuration-reference)
- [Reproducibility](#reproducibility)
- [Troubleshooting](#troubleshooting)
- [Known Limitations](#known-limitations)
- [License](#license)

## Key Capabilities

- Dual-branch feature extraction using SwinV2 and SAM ViT-B
- Frozen SAM image encoder to reduce trainable parameters and prevent encoder drift
- Spatial feature fusion at four hierarchical resolutions
- FPN-style decoder with atrous spatial pyramid pooling (ASPP)
- Deterministic image-mask pairing across nested dataset directories
- Validation-based checkpoint selection using Dice score
- Automatic held-out test evaluation after training
- CUDA mixed-precision support
- Checkpoint resume support
- JSON, CSV, and binary-mask evaluation outputs

## Model Architecture

The reconstructed `Seg_Detection` model contains four main stages:

1. **SwinV2 branch**
   - Extracts four feature maps through `timm`
   - Default backbone: `swinv2_tiny_window8_256.ms_in1k`
   - Produces feature maps from approximately strides 4, 8, 16, and 32

2. **SAM branch**
   - Loads the official SAM ViT-B image encoder
   - Resizes input images to `1024 x 1024`
   - Applies SAM pixel mean and standard-deviation normalization
   - Keeps all SAM encoder parameters frozen

3. **ST fusion**
   - Resizes SAM features to each Swin feature resolution
   - Projects both feature streams to the configured fusion channel count
   - Uses average/max descriptors, a multiplicative path, concatenation, and residual refinement

4. **Decoder**
   - Applies ASPP to the lowest-resolution feature map
   - Combines pyramid levels through lateral and top-down connections
   - Uses DropBlock regularization and a two-class prediction head
   - Restores logits to the original input resolution

The model is binary at the task level:

- Channel `0`: background
- Channel `1`: foreground

## Project Structure

```text
DSATNet/
|-- train.py                         # Training and validation entry point
|-- eval.py                          # Held-out test and prediction entry point
|-- requirements.txt                 # Python dependency pins
|-- models/
|   |-- seg_model.py                 # Top-level dual-branch model
|   |-- swin_branch.py               # SwinV2 feature backbone
|   |-- sam_branch.py                # Frozen SAM image encoder
|   |-- st_fusion.py                 # Swin-SAM fusion block
|   |-- decoder.py                   # ASPP/FPN decoder
|   `-- block/                       # Additional model blocks
|-- util/
|   |-- dataset.py                   # PyTorch dataset wrappers
|   |-- dataloaders.py               # Legacy and additional loader utilities
|   |-- transforms.py                # Resize and augmentation pipeline
|   |-- losses.py                    # Loss utilities
|   `-- metrics.py                   # Metric utilities
|-- Dataset/                         # Dataset root; excluded by Git
|-- checkpoints/                    # Model checkpoints; excluded by Git
|-- runs/                            # Training and evaluation artifacts
|-- .venv/                           # Local virtual environment
`-- README.md
```

## Requirements

### Recommended environment

- Windows 10 or 11, Linux, or WSL
- Python 3.12
- NVIDIA GPU with a CUDA-enabled PyTorch installation for GPU acceleration
- Internet access during first-time Swin pretrained-weight or package setup, when applicable
- At least 8 GB system RAM; GPU memory requirements vary with batch size and input size

The repository pins NumPy 1.26.4 and is configured for Python 3.12. A virtual environment is strongly recommended.

### Core dependencies

The complete dependency set is in [`requirements.txt`](requirements.txt). It includes:

- PyTorch ecosystem components
- `timm`
- NumPy, pandas, SciPy, and scikit-learn
- Pillow and OpenCV
- torchvision
- tqdm
- segmentation-related utility packages

Install PyTorch and torchvision first using the build appropriate for your operating system and CUDA driver. Then install the remaining dependencies.

## Installation

### 1. Clone or open the repository

```powershell
cd D:\PROJECTS\DSATNet
```

### 2. Create and activate a virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If script execution is blocked, enable it for the current PowerShell session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install PyTorch

For a CUDA-enabled environment, follow the official PyTorch selector and install a compatible wheel for your driver and CUDA toolkit.

CPU-only example:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Verify the installation:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

### 4. Install project dependencies

```powershell
python -m pip install -r requirements.txt
```

### 5. Install Segment Anything

The official SAM package is required even though the mask-decoder and prompt encoder are not used:

```powershell
python -m pip install git+https://github.com/facebookresearch/segment-anything.git
```

## Dataset Preparation

The supported layout is:

```text
Dataset/
`-- BUSI_WHU/
    |-- train/
    |   |-- img/
    |   `-- gt/
    |-- valid/
    |   |-- img/
    |   `-- gt/
    `-- test/
        |-- img/
        `-- gt/
```

Every image must have one unambiguous matching mask. Supported image extensions are `.bmp`, `.png`, `.jpg`, `.jpeg`, `.tif`, and `.tiff`.

Matching uses the relative parent directory and normalized filename stem. Mask suffixes `_anno`, `_mask`, and `_gt` are removed when resolving pairs.

Examples:

```text
train/img/case001.png
train/gt/case001_mask.png
```

```text
train/img/subfolder/case002.bmp
train/gt/subfolder/case002_anno.bmp
```

Mask contents are thresholded at `0.5` after conversion to tensors. Images are resized to `256 x 256` by default. Training augmentation includes fixed resize, horizontal flip, vertical flip, and random rotation.

## SAM Checkpoint

Download the SAM ViT-B model checkpoint:

- Default filename: `sam_vit_b_01ec64.pth`
- Default location: `checkpoints/sam_vit_b_01ec64.pth`

Create the checkpoint directory if necessary:

```powershell
New-Item -ItemType Directory -Force checkpoints
```

Training fails with a clear `FileNotFoundError` if this checkpoint is missing.

## Training

Run training from the project root:

```powershell
python train.py
```

The default command uses:

- Dataset: `Dataset/BUSI_WHU`
- SAM: `checkpoints/sam_vit_b_01ec64.pth`
- Input: `256 x 256`
- Batch size: `1`
- Epochs: `2`
- CPU or the first available CUDA GPU
- Swin random initialization unless `--swin-pretrained` is supplied

Example with CUDA mixed precision:

```powershell
python train.py --epochs 100 --batch-size 2 --learning-rate 1e-4 --amp
```

Example with pretrained Swin weights:

```powershell
python train.py --epochs 100 --swin-pretrained --amp
```

Example with custom paths:

```powershell
python train.py `
  --dataset-root Dataset/BUSI_WHU `
  --sam-checkpoint checkpoints/sam_vit_b_01ec64.pth `
  --output-dir runs/experiment-01 `
  --epochs 50 `
  --batch-size 2 `
  --num-workers 4
```

The test split is never used for model selection or training. The best checkpoint is selected only by validation Dice score.

### Resume training

Resume from `output-dir/best_model.pth`:

```powershell
python train.py --output-dir runs/DSATNet --epochs 100 --resume
```

The `--epochs` value is the final requested epoch count, not the number of additional epochs.

## Evaluation

Evaluate a trained reconstructed model on the held-out test split:

```powershell
python eval.py
```

With custom checkpoint and threshold:

```powershell
python eval.py `
  --checkpoint runs/DSATNet/best_model.pth `
  --config runs/DSATNet/config.json `
  --output-dir runs/DSATNet/evaluation `
  --threshold 0.5
```

Save predicted masks for qualitative review:

```powershell
python eval.py --save-predictions
```

The evaluation script requires the checkpoint dictionary and `config.json` generated by `train.py`. It does not support an original-authors whole-model checkpoint format.

## Outputs and Metrics

### Training outputs

Default location:

```text
runs/DSATNet/
|-- best_model.pth
|-- config.json
|-- history.json
`-- test_metrics.json
```

`best_model.pth` contains:

- Model state dictionary
- Optimizer state dictionary
- Best validation Dice score
- Epoch number
- Training arguments

`history.json` contains per-epoch training loss and validation metrics.

`test_metrics.json` contains the final test metrics reported by the training script.

### Evaluation outputs

Default location:

```text
runs/DSATNet/evaluation/
|-- test_metrics.json
|-- per_image_metrics.csv
`-- predicted_masks/
```

The following global pixel metrics are reported:

| Metric | Definition |
|---|---|
| Dice | `2TP / (2TP + FP + FN)` |
| IoU | `TP / (TP + FP + FN)` |
| Precision | `TP / (TP + FP)` |
| Recall | `TP / (TP + FN)` |
| Specificity | `TN / (TN + FP)` |
| Accuracy | `(TP + TN) / (TP + TN + FP + FN)` |

Metrics use a flattened binary confusion matrix accumulated over the complete test set. Small epsilon constants are applied for numerical stability. `per_image_metrics.csv` also reports Dice, IoU, precision, and recall for each test image.

## Configuration Reference

### Training arguments

| Argument | Default | Description |
|---|---:|---|
| `--dataset-root` | `Dataset/BUSI_WHU` | Dataset root relative to the project |
| `--sam-checkpoint` | `checkpoints/sam_vit_b_01ec64.pth` | SAM ViT-B checkpoint |
| `--input-size` | `256` | Target image size; used by resize logic |
| `--epochs` | `2` | Total epoch count |
| `--batch-size` | `1` | Training batch size |
| `--num-workers` | `0` | DataLoader worker count |
| `--learning-rate` | `1e-4` | AdamW learning rate |
| `--weight-decay` | `1e-4` | AdamW weight decay |
| `--seed` | `123` | Random seed |
| `--output-dir` | `runs/DSATNet` | Checkpoint and report directory |
| `--swin-model-name` | `swinv2_tiny_window8_256.ms_in1k` | timm SwinV2 model name |
| `--swin-pretrained` | Disabled | Load pretrained Swin weights |
| `--fusion-channels` | `128` | Channels used by fusion blocks |
| `--drop-prob` | `0.05` | DropBlock probability |
| `--resume` | Disabled | Resume from the best checkpoint |
| `--amp` | Disabled | Enable CUDA mixed precision |
| `--no-amp` | Disabled | Explicitly disable mixed precision |

### Evaluation arguments

| Argument | Default | Description |
|---|---:|---|
| `--dataset-root` | `Dataset/BUSI_WHU` | Test dataset root |
| `--checkpoint` | `runs/DSATNet/best_model.pth` | Reconstructed model checkpoint |
| `--config` | `runs/DSATNet/config.json` | Training configuration |
| `--output-dir` | `runs/DSATNet/evaluation` | Evaluation artifact directory |
| `--batch-size` | `1` | Evaluation batch size |
| `--num-workers` | `0` | DataLoader worker count |
| `--threshold` | `0.5` | Foreground probability threshold |
| `--save-predictions` | Disabled | Save predicted binary masks |

## Reproducibility

The training entry point seeds Python, NumPy, and PyTorch. GPU deterministic behavior is not fully enforced; as a result, exact bitwise reproducibility is not guaranteed across hardware or library versions.

For controlled experiments:

- Preserve the environment and dependency versions
- Record `config.json`
- Fix the seed
- Keep the same data split and pairing rules
- Avoid changing augmentation or threshold settings
- Preserve the SAM and Swin checkpoints and model names

## Troubleshooting

### SAM checkpoint not found

Confirm the file exists at `checkpoints/sam_vit_b_01ec64.pth`, or pass `--sam-checkpoint` with the correct path.

### Segment Anything import error

Install the official repository package:

```powershell
python -m pip install git+https://github.com/facebookresearch/segment-anything.git
```

### Missing image-mask pairs

Run pairing checks before training. The script requires exactly one mask for every image and reports the first unmatched examples.

### CUDA out of memory

Try:

- Lowering `--batch-size` to `1`
- Keeping mixed precision disabled unless stable
- Using `--amp`
- Closing GPU-consuming applications
- Using a smaller Swin or fusion configuration

### Slow Windows data loading

Set `--num-workers 0` for stability. Increase it only after verifying that the environment and dataset storage handle parallel loading efficiently.

### Checkpoint format mismatch

This reconstruction does not consume original publication checkpoints or the legacy scripts' whole-model formats. Use a checkpoint generated by `train.py`.

### Swin pretrained weights fail to download

The implementation has a fallback path that creates the Swin feature model with random initialization. For fully reproducible offline operation, omit `--swin-pretrained` or pre-provision the timm cache.

## Known Limitations

- The dual-branch architecture is a reconstruction, not the original publication implementation.
- The test split is evaluated automatically after every training run, so it must remain a true held-out set.
- CPU SAM encoding and 1024-pixel SAM preprocessing can require significant memory.
- Mask pairing assumes a stem-based naming convention and may require custom adaptation for other datasets.
- Mixed precision is enabled only for CUDA.
- Existing legacy utilities may support broader change-detection workflows, but `train.py` and `eval.py` are the maintained reconstruction entry points.
- No formal versioned data schema or experiment-tracking system is included.
- No license has been specified for this repository.

## License

No license file or license terms are currently present in this repository. Obtain permission from the repository owner before redistribution or commercial use.