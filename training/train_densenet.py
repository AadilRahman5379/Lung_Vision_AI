"""Clean DenseNet training and fine-tuning pipeline for LungVision AI.

Expected dataset directory layout (standard torchvision ImageFolder):
    <data-dir>/
      train/
        <ClassA>/
        <ClassB>/
      val/
        <ClassA>/
        <ClassB>/
      test/        (optional)
        <ClassA>/
        <ClassB>/

Outputs a checkpoint strictly conforming to `modules.model_contract` at
`model/densenet_model.pth` (or `--output`), plus a companion JSON summary.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Ensure project root is importable when invoked as `python training/train_densenet.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.model_contract import (
    DEFAULT_ARCHITECTURE,
    DEFAULT_GRADCAM_LAYER,
    DEFAULT_INPUT_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ModelMetadata,
    SUPPORTED_ARCHITECTURES,
    build_densenet_model,
    save_checkpoint,
)
from modules.preprocessing import build_eval_transform


@dataclass
class EpochMetrics:
    loss: float
    accuracy: float
    macro_f1: float
    per_class_recall: dict[str, float]


def set_seed(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_train_transform(
    input_size: int = DEFAULT_INPUT_SIZE,
    allow_horizontal_flip: bool = False,
) -> transforms.Compose:
    """Create conservative chest X-ray training augmentations."""
    ops: list[Any] = [
        transforms.Resize((input_size, input_size)),
        transforms.RandomRotation(degrees=7),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
    ]
    if allow_horizontal_flip:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
        ]
    )
    return transforms.Compose(ops)


def compute_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
) -> tuple[float, float, dict[str, float]]:
    """Compute accuracy, macro F1, and per-class recall without extra dependencies."""
    num_classes = len(class_names)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        confusion[t, p] += 1

    total = confusion.sum()
    accuracy = float(np.trace(confusion) / total) if total > 0 else 0.0

    f1_scores: list[float] = []
    per_class_recall: dict[str, float] = {}
    for idx, name in enumerate(class_names):
        tp = float(confusion[idx, idx])
        fp = float(confusion[:, idx].sum() - tp)
        fn = float(confusion[idx, :].sum() - tp)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        f1_scores.append(f1)
        per_class_recall[name] = round(recall, 4)

    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0
    return accuracy, macro_f1, per_class_recall


def compute_class_weights(targets: list[int], num_classes: int) -> torch.Tensor:
    """Inverse-frequency class weights normalized to mean 1.0."""
    counts = np.bincount(targets, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
    class_names: list[str],
    optimizer: torch.optim.Optimizer | None = None,
) -> EpochMetrics:
    """Run one training or evaluation epoch."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_train and optimizer is not None:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train and optimizer is not None:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = logits.argmax(dim=1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    acc, macro_f1, recall_map = compute_classification_metrics(
        y_true, y_pred, class_names
    )
    return EpochMetrics(
        loss=avg_loss,
        accuracy=acc,
        macro_f1=macro_f1,
        per_class_recall=recall_map,
    )


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze DenseNet feature extractor parameters."""
    for name, param in model.named_parameters():
        if not name.startswith("classifier."):
            param.requires_grad = trainable


def train_model(args: argparse.Namespace) -> dict[str, Any]:
    """Execute end-to-end training/fine-tuning and save the best contract checkpoint."""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    data_dir = Path(args.data_dir)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(
            f"Expected 'train/' and 'val/' subdirectories under {data_dir}."
        )

    train_dataset = datasets.ImageFolder(
        root=str(train_dir),
        transform=build_train_transform(
            input_size=args.input_size,
            allow_horizontal_flip=args.horizontal_flip,
        ),
    )
    val_dataset = datasets.ImageFolder(
        root=str(val_dir),
        transform=build_eval_transform(input_size=args.input_size),
    )

    if train_dataset.classes != val_dataset.classes:
        raise ValueError(
            f"Train classes {train_dataset.classes} do not match val classes "
            f"{val_dataset.classes}."
        )

    class_names = list(train_dataset.classes)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = build_densenet_model(
        architecture=args.arch,
        num_classes=len(class_names),
        pretrained=not args.no_pretrained,
        dropout=args.dropout,
    ).to(device)

    if args.freeze_backbone:
        set_backbone_trainable(model, False)

    class_weights = (
        compute_class_weights(train_dataset.targets, len(class_names)).to(device)
        if args.use_class_weights
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1)
    )

    best_val_f1 = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    output_path = Path(args.output)

    for epoch in range(1, args.epochs + 1):
        if args.freeze_backbone and args.unfreeze_epoch and epoch == args.unfreeze_epoch:
            set_backbone_trainable(model, True)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=args.lr * 0.2,
                weight_decay=args.weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(args.epochs - epoch + 1, 1)
            )

        train_metrics = run_epoch(
            model, train_loader, criterion, device, class_names, optimizer=optimizer
        )
        val_metrics = run_epoch(
            model, val_loader, criterion, device, class_names, optimizer=None
        )
        scheduler.step()

        record = {
            "epoch": epoch,
            "train_loss": round(train_metrics.loss, 4),
            "train_acc": round(train_metrics.accuracy, 4),
            "train_macro_f1": round(train_metrics.macro_f1, 4),
            "val_loss": round(val_metrics.loss, 4),
            "val_acc": round(val_metrics.accuracy, 4),
            "val_macro_f1": round(val_metrics.macro_f1, 4),
            "val_per_class_recall": val_metrics.per_class_recall,
        }
        history.append(record)
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={record['train_loss']:.4f} acc={record['train_acc']:.4f} | "
            f"val_loss={record['val_loss']:.4f} acc={record['val_acc']:.4f} "
            f"macro_f1={record['val_macro_f1']:.4f}"
        )

        if val_metrics.macro_f1 >= best_val_f1:
            best_val_f1 = val_metrics.macro_f1
            best_epoch = epoch
            metadata = ModelMetadata(
                class_names=tuple(class_names),
                architecture=args.arch,
                input_size=args.input_size,
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
                gradcam_target_layer=DEFAULT_GRADCAM_LAYER,
                metrics={
                    "best_epoch": best_epoch,
                    "val_accuracy": round(val_metrics.accuracy, 4),
                    "val_macro_f1": round(val_metrics.macro_f1, 4),
                    "val_loss": round(val_metrics.loss, 4),
                    "val_per_class_recall": val_metrics.per_class_recall,
                },
            )
            save_checkpoint(output_path, model, metadata)

    summary: dict[str, Any] = {
        "checkpoint_path": str(output_path),
        "architecture": args.arch,
        "class_names": class_names,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 4),
        "history": history,
    }

    if test_dir.is_dir():
        test_dataset = datasets.ImageFolder(
            root=str(test_dir),
            transform=build_eval_transform(input_size=args.input_size),
        )
        if test_dataset.classes == class_names:
            test_loader = DataLoader(
                test_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
            )
            best_ckpt = torch.load(output_path, map_location=device, weights_only=True)
            model.load_state_dict(best_ckpt["model_state_dict"])
            test_metrics = run_epoch(
                model, test_loader, criterion, device, class_names, optimizer=None
            )
            summary["test_metrics"] = {
                "loss": round(test_metrics.loss, 4),
                "accuracy": round(test_metrics.accuracy, 4),
                "macro_f1": round(test_metrics.macro_f1, 4),
                "per_class_recall": test_metrics.per_class_recall,
            }
            print(
                f"Test Evaluation | loss={test_metrics.loss:.4f} "
                f"acc={test_metrics.accuracy:.4f} macro_f1={test_metrics.macro_f1:.4f}"
            )

    summary_path = output_path.with_name("training_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or fine-tune DenseNet for LungVision AI."
    )
    parser.add_argument("--data-dir", required=True, help="Dataset root with train/ and val/ folders.")
    parser.add_argument("--arch", default=DEFAULT_ARCHITECTURE, choices=SUPPORTED_ARCHITECTURES)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--input-size", type=int, default=DEFAULT_INPUT_SIZE)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--unfreeze-epoch", type=int, default=0)
    parser.add_argument("--use-class-weights", action="store_true")
    parser.add_argument("--horizontal-flip", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="model/densenet_model.pth")
    return parser.parse_args(argv)


if __name__ == "__main__":
    train_model(parse_args())
