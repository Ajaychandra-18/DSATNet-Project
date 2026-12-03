"""
DSATNet reconstruction training script.

This trains the reconstructed DSATNet implementation in models/seg_model.py.
It is not the authors' original training implementation.

Expected dataset layout:
Dataset/BUSI_WHU/
    train/img/**/*
    train/gt/**/*
    valid/img/**/*
    valid/gt/**/*
    test/img/**/*
    test/gt/**/*

Images and masks are paired by relative path/stem. The test split is never
used for training or model selection.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
import datetime
import shutil

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.seg_model import Seg_Detection
from util.dataset import CrackData
from util.transforms import train_transforms, val_transforms, test_transforms


def parse_args():
    parser = argparse.ArgumentParser("Train reconstructed DSATNet")
    parser.add_argument("--dataset-root", type=str, default="Dataset/BUSI_WHU")
    parser.add_argument("--sam-checkpoint", type=str,
                        default="checkpoints/sam_vit_b_01ec64.pth")
    parser.add_argument("--input-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2,
                        help="Start with 2 epochs to validate the pipeline.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", type=str, default="runs/DSATNet")
    parser.add_argument("--swin-model-name", type=str,
                        default="swinv2_tiny_window8_256.ms_in1k")
    parser.add_argument("--swin-pretrained", action="store_true",
                        help="Request pretrained Swin weights from timm. "
                             "May require internet; default is random init.")
    parser.add_argument("--fusion-channels", type=int, default=128)
    parser.add_argument("--drop-prob", type=float, default=0.05)
    parser.add_argument("--resume", action="store_true",
                        help="Resume from output-dir/best_model.pth; continue after that checkpoint's epoch.")
    parser.add_argument("--skip-test-eval", action="store_true",
                        help="Do not evaluate the test split at the end of this training run.")
    parser.add_argument("--amp", action="store_true",
                        help="Use CUDA automatic mixed precision.")
    parser.add_argument("--no-amp", action="store_true",
                        help="Disable mixed precision (default).")
    return parser.parse_args()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_pairs(split_dir: Path) -> pd.DataFrame:
    """Recursively pair BUSI images with masks, normalizing _anno/_mask/_gt suffixes."""
    img_dir, mask_dir = split_dir / "img", split_dir / "gt"
    if not img_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(f"Expected both '{img_dir}' and '{mask_dir}' directories.")

    extensions = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    images = sorted(p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions)
    masks = sorted(p for p in mask_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions)
    if not images:
        raise RuntimeError(f"No images found under {img_dir}")
    if not masks:
        raise RuntimeError(f"No masks found under {mask_dir}")

    suffixes = ("_anno", "_mask", "_gt")
    def norm_stem(path: Path) -> str:
        stem = path.stem.lower()
        for suffix in suffixes:
            if stem.endswith(suffix):
                return stem[:-len(suffix)]
        return stem

    by_key, by_stem = {}, {}
    for mask in masks:
        parent = mask.relative_to(mask_dir).parent.as_posix().lower()
        stem = norm_stem(mask)
        by_key.setdefault((parent, stem), []).append(mask)
        by_stem.setdefault(stem, []).append(mask)

    pairs, missing, used = [], [], set()
    for image in images:
        parent = image.relative_to(img_dir).parent.as_posix().lower()
        stem = norm_stem(image)
        candidates = [m for m in by_key.get((parent, stem), []) if str(m) not in used]
        if not candidates:
            candidates = [m for m in by_stem.get(stem, []) if str(m) not in used]
        if len(candidates) == 1:
            mask = candidates[0]
            pairs.append((str(image), str(mask)))
            used.add(str(mask))
        else:
            missing.append(str(image))

    if missing:
        raise RuntimeError(
            f"{len(missing)} images have no unambiguous matching mask. First examples:\n"
            + "\n".join(missing[:10])
        )
    if len(used) != len(masks):
        print(f"[Warning] {len(masks) - len(used)} mask files were not paired.")
    return pd.DataFrame(pairs, columns=["images", "masks"])


def make_loader(df, transform, batch_size, shuffle, workers):
    dataset = CrackData(df=df, transforms=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(workers > 0),
    )


def unpack_logits(output):
    # Seg_Detection currently returns a one-element tuple of logits.
    if isinstance(output, (tuple, list)):
        if not output:
            raise RuntimeError("Model returned an empty tuple/list.")
        return output[-1]
    return output


def segmentation_loss(logits, target):
    """Stable two-class CE + foreground Dice loss."""
    ce = F.cross_entropy(logits, target)
    probs = torch.softmax(logits, dim=1)[:, 1]
    truth = (target == 1).float()
    dims = (1, 2)
    intersection = (probs * truth).sum(dims)
    denominator = probs.sum(dims) + truth.sum(dims)
    dice = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    return ce + (1.0 - dice).mean()


@torch.no_grad()
def evaluate(model, loader, device, amp_enabled, desc):
    model.eval()
    total_loss = 0.0
    total_pixels = 0
    # Global binary confusion matrix: rows=truth, columns=prediction.
    confusion = np.zeros((2, 2), dtype=np.int64)

    for images, masks in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True).float()
        masks = (masks.to(device, non_blocking=True) > 0.5).long()

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(amp_enabled and device.type == "cuda"),
        ):
            logits = unpack_logits(model(images))
            loss = segmentation_loss(logits.float(), masks)

        preds = logits.argmax(dim=1)
        total_loss += float(loss.item()) * images.size(0)
        total_pixels += images.size(0)

        gt = masks.view(-1).detach().cpu().numpy()
        pr = preds.view(-1).detach().cpu().numpy()
        confusion += np.bincount(
            2 * gt + pr, minlength=4
        ).reshape(2, 2)

    tn, fp, fn, tp = confusion.ravel()
    eps = 1e-8
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    accuracy = (tp + tn) / (tn + fp + fn + tp + eps)

    return {
        "loss": total_loss / max(total_pixels, 1),
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy": float(accuracy),
    }


def main():
    args = parse_args()
    seed_everything(args.seed)

    project_root = Path(__file__).resolve().parent
    dataset_root = (project_root / args.dataset_root).resolve()
    sam_checkpoint = (project_root / args.sam_checkpoint).resolve()
    output_dir = (project_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not sam_checkpoint.is_file():
        raise FileNotFoundError(f"SAM checkpoint not found: {sam_checkpoint}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    print("\nCollecting image-mask pairs...")
    train_df = collect_pairs(dataset_root / "train")
    val_df = collect_pairs(dataset_root / "valid")
    test_df = collect_pairs(dataset_root / "test")
    print(f"Train: {len(train_df)} | Validation: {len(val_df)} | Test: {len(test_df)}")

    train_loader = make_loader(
        train_df, train_transforms, args.batch_size, True, args.num_workers
    )
    val_loader = make_loader(
        val_df, val_transforms, 1, False, args.num_workers
    )
    test_loader = make_loader(
        test_df, test_transforms, 1, False, args.num_workers
    )

    # Namespace-like config consumed by the reconstructed Seg_Detection.
    from types import SimpleNamespace
    model_opt = SimpleNamespace(
        sam_checkpoint=str(sam_checkpoint),
        sam_model_type="vit_b",
        swin_model_name=args.swin_model_name,
        swin_pretrained=args.swin_pretrained,
        fusion_channels=args.fusion_channels,
        num_classes=2,
        drop_prob=args.drop_prob,
    )

    print("\nBuilding reconstructed DSATNet...")
    model = Seg_Detection(model_opt).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total:,} total | {trainable:,} trainable")

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(args.amp and device.type == "cuda")
    )
    amp_enabled = args.amp and not args.no_amp

    best_dice = -1.0
    history = []
    best_path = output_dir / "best_model.pth"
    last_path = output_dir / "last_model.pth"
    history_path = output_dir / "history.json"
    start_epoch = 1

    if args.resume:
        if not best_path.is_file():
            raise FileNotFoundError(
                f"--resume was specified, but checkpoint does not exist: {best_path}"
            )
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        best_dice = float(checkpoint.get("best_val_dice", -1.0))
        best_epoch = int(checkpoint.get("epoch", 0))
        start_epoch = best_epoch + 1

        if history_path.is_file():
            with open(history_path, "r", encoding="utf-8") as f:
                old_history = json.load(f)
            # Keep history consistent with the selected best checkpoint.
            history = [r for r in old_history if int(r.get("epoch", 0)) <= best_epoch]
            if len(history) != len(old_history):
                backup_path = output_dir / (
                    "history_before_resume_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
                )
                shutil.copy2(history_path, backup_path)
                print(f"Original 50-epoch history backed up to: {backup_path}")
                print(
                    f"History will continue from best checkpoint epoch {best_epoch}; "
                    f"discarding later records from the active history only."
                )

        print(
            f"Resuming from BEST checkpoint at epoch {best_epoch}; "
            f"next epoch is {start_epoch}; best validation Dice: {best_dice:.4f}"
        )
        if start_epoch > args.epochs:
            raise ValueError(
                f"Checkpoint is already at epoch {best_epoch}, "
                f"which is >= requested total epochs ({args.epochs})."
            )
    else:
        with open(output_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=2)

    print("\nStarting training...")
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running_loss = 0.0
        samples = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")

        for images, masks in progress:
            images = images.to(device, non_blocking=True).float()
            masks = (masks.to(device, non_blocking=True) > 0.5).long()

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(amp_enabled and device.type == "cuda"),
            ):
                logits = unpack_logits(model(images))
                loss = segmentation_loss(logits.float(), masks)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            samples += images.size(0)
            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / max(samples, 1)
        val_metrics = evaluate(
            model, val_loader, device, amp_enabled, desc="Validation"
        )
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(record)

        print(
            f"\nEpoch {epoch}: train_loss={train_loss:.4f} | "
            f"val_dice={val_metrics['dice']:.4f} | "
            f"val_iou={val_metrics['iou']:.4f} | "
            f"val_precision={val_metrics['precision']:.4f} | "
            f"val_recall={val_metrics['recall']:.4f}"
        )

        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_dice": best_dice,
                    "args": vars(args),
                },
                best_path,
            )
            print(f"Saved best checkpoint: {best_path}")

        # Save the latest completed epoch independently of the best checkpoint.
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_dice": float(val_metrics["dice"]),
                "best_val_dice": float(best_dice),
                "args": vars(args),
            },
            last_path,
        )

        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not args.skip_test_eval:
        print("\nLoading best validation checkpoint for final test evaluation...")
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        test_metrics = evaluate(
            model, test_loader, device, amp_enabled, desc="Final test"
        )

        results = {
            "best_epoch": checkpoint["epoch"],
            "best_validation_dice": checkpoint["best_val_dice"],
            "test_metrics": test_metrics,
        }
        with open(output_dir / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        print("\n========== FINAL TEST RESULTS ==========")
        for key, value in test_metrics.items():
            print(f"{key}: {value:.4f}")
    else:
        print("\nSkipping test-set evaluation as requested. Run eval.py after training.")

    print(f"\nSaved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
