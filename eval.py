"""Evaluate the reconstructed DSATNet on the held-out test split.

Run from the DSATNet project root:
    python eval.py

Optional:
    python eval.py --checkpoint runs/DSATNet/best_model.pth
    python eval.py --save-predictions

This script is designed for the reconstructed training pipeline in train.py.
It does not load the original authors' whole-model checkpoint format.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.seg_model import Seg_Detection
from util.dataset import CrackData
from util.transforms import test_transforms


def parse_args():
    parser = argparse.ArgumentParser("Evaluate reconstructed DSATNet")
    parser.add_argument("--dataset-root", default="Dataset/BUSI_WHU")
    parser.add_argument("--checkpoint", default="runs/DSATNet/best_model.pth")
    parser.add_argument("--config", default="runs/DSATNet/config.json")
    parser.add_argument("--output-dir", default="runs/DSATNet/evaluation")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Foreground probability threshold (default: 0.5).")
    parser.add_argument("--save-predictions", action="store_true",
                        help="Save predicted binary masks for visual inspection.")
    return parser.parse_args()


def collect_pairs(split_dir: Path) -> pd.DataFrame:
    """Recursively pair images and masks, including BUSI *_anno mask names."""
    img_dir, mask_dir = split_dir / "img", split_dir / "gt"
    if not img_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(
            f"Expected image and mask folders: '{img_dir}' and '{mask_dir}'."
        )

    extensions = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    images = sorted(p for p in img_dir.rglob("*")
                    if p.is_file() and p.suffix.lower() in extensions)
    masks = sorted(p for p in mask_dir.rglob("*")
                   if p.is_file() and p.suffix.lower() in extensions)
    if not images:
        raise RuntimeError(f"No test images found in {img_dir}")
    if not masks:
        raise RuntimeError(f"No test masks found in {mask_dir}")

    masks_by_key: dict[tuple[str, str], list[Path]] = {}
    masks_by_stem: dict[str, list[Path]] = {}
    for mask in masks:
        parent = mask.relative_to(mask_dir).parent.as_posix().lower()
        stem = mask.stem.lower()
        normalized_stem = stem
        for suffix in ("_anno", "_mask", "_gt"):
            if normalized_stem.endswith(suffix):
                normalized_stem = normalized_stem[:-len(suffix)]
                break
        masks_by_key.setdefault((parent, normalized_stem), []).append(mask)
        masks_by_stem.setdefault(normalized_stem, []).append(mask)

    pairs, missing = [], []
    for image in images:
        parent = image.relative_to(img_dir).parent.as_posix().lower()
        stem = image.stem.lower()
        candidates = masks_by_key.get((parent, stem), [])
        if not candidates:
            candidates = masks_by_stem.get(stem, [])
        if len(candidates) == 1:
            pairs.append((str(image), str(candidates[0])))
        elif len(candidates) == 0:
            missing.append(str(image))
        else:
            raise RuntimeError(
                f"Ambiguous masks for image '{image}': "
                + ", ".join(str(p) for p in candidates)
            )

    if missing:
        raise RuntimeError(
            f"{len(missing)} test images have no matching mask. Examples:\n"
            + "\n".join(missing[:10])
        )
    return pd.DataFrame(pairs, columns=["images", "masks"])


def unpack_logits(output):
    if isinstance(output, (tuple, list)):
        if not output:
            raise RuntimeError("Model returned an empty tuple/list.")
        return output[-1]
    return output


def calculate_metrics(confusion: np.ndarray) -> dict:
    # Matrix layout: rows = ground truth, columns = prediction.
    tn, fp, fn, tp = [int(x) for x in confusion.ravel()]
    eps = 1e-8
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    specificity = tn / (tn + fp + eps)
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "accuracy": float(accuracy),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    dataset_root = (project_root / args.dataset_root).resolve()
    checkpoint_path = (project_root / args.checkpoint).resolve()
    config_path = (project_root / args.config).resolve()
    output_dir = (project_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Training config not found: {config_path}. Keep config.json beside best_model.pth."
        )

    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    test_df = collect_pairs(dataset_root / "test")
    print(f"Test image-mask pairs: {len(test_df)}")
    test_dataset = CrackData(df=test_df, transforms=test_transforms)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    # Rebuild the same model configuration used by train.py.
    sam_checkpoint = (project_root / cfg.get(
        "sam_checkpoint", "checkpoints/sam_vit_b_01ec64.pth"
    )).resolve()
    model_opt = SimpleNamespace(
        sam_checkpoint=str(sam_checkpoint),
        sam_model_type="vit_b",
        swin_model_name=cfg.get("swin_model_name", "swinv2_tiny_window8_256.ms_in1k"),
        swin_pretrained=bool(cfg.get("swin_pretrained", False)),
        fusion_channels=int(cfg.get("fusion_channels", 128)),
        num_classes=2,
        drop_prob=float(cfg.get("drop_prob", 0.05)),
    )

    print("Building reconstructed DSATNet...")
    model = Seg_Detection(model_opt).to(device)

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        best_epoch = checkpoint.get("epoch")
        best_val_dice = checkpoint.get("best_val_dice")
    else:
        raise RuntimeError(
            "Unexpected checkpoint format. Expected a checkpoint dictionary "
            "containing 'model_state_dict' created by our train.py."
        )
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    if best_epoch is not None:
        print(f"Best checkpoint epoch: {best_epoch}")
    if best_val_dice is not None:
        print(f"Best validation Dice: {float(best_val_dice):.4f}")

    confusion = np.zeros((2, 2), dtype=np.int64)
    per_image_rows = []
    prediction_dir = output_dir / "predicted_masks"
    if args.save_predictions:
        prediction_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for batch_index, (images, masks) in enumerate(
            tqdm(test_loader, desc="Evaluating test set")
        ):
            images = images.to(device, non_blocking=True).float()
            masks = (masks.to(device, non_blocking=True) > 0.5).long()
            logits = unpack_logits(model(images))
            probabilities = torch.softmax(logits.float(), dim=1)[:, 1]
            predictions = (probabilities >= args.threshold).long()

            gt_np = masks.cpu().numpy()
            pred_np = predictions.cpu().numpy()
            for item_index in range(gt_np.shape[0]):
                gt = gt_np[item_index].astype(np.uint8)
                pred = pred_np[item_index].astype(np.uint8)
                local_cm = np.bincount(
                    2 * gt.reshape(-1) + pred.reshape(-1), minlength=4
                ).reshape(2, 2)
                confusion += local_cm
                item_metrics = calculate_metrics(local_cm)
                image_path = test_df.iloc[batch_index * args.batch_size + item_index]["images"]
                per_image_rows.append({
                    "image": str(image_path),
                    "dice": item_metrics["dice"],
                    "iou": item_metrics["iou"],
                    "precision": item_metrics["precision"],
                    "recall": item_metrics["recall"],
                })

                if args.save_predictions:
                    output_name = Path(image_path).stem + "_pred.png"
                    Image.fromarray(pred * 255).save(prediction_dir / output_name)

    metrics = calculate_metrics(confusion)
    metrics["num_test_images"] = len(test_df)
    metrics["threshold"] = args.threshold
    metrics["checkpoint"] = str(checkpoint_path)
    metrics["checkpoint_epoch"] = best_epoch
    metrics["best_validation_dice"] = (
        float(best_val_dice) if best_val_dice is not None else None
    )

    pd.DataFrame(per_image_rows).to_csv(output_dir / "per_image_metrics.csv", index=False)
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n========== TEST SET RESULTS (GLOBAL PIXEL METRICS) ==========")
    for key in ("dice", "iou", "precision", "recall", "specificity", "accuracy"):
        print(f"{key:>12}: {metrics[key]:.4f}")
    print("\nConfusion matrix (rows=ground truth, columns=prediction):")
    print(confusion)
    print(f"\nPer-image metrics: {output_dir / 'per_image_metrics.csv'}")
    print(f"Summary JSON:      {output_dir / 'test_metrics.json'}")
    if args.save_predictions:
        print(f"Predicted masks:   {prediction_dir}")
    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
