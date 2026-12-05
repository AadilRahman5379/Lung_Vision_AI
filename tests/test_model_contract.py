"""Contract and pipeline tests for LungVision AI model, preprocessing, and training."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from modules.model_contract import (
    DEFAULT_GRADCAM_LAYER,
    ModelMetadata,
    build_densenet_model,
    load_checkpoint_for_inference,
    resolve_module_by_path,
    save_checkpoint,
)
from modules.preprocessing import preprocess_image
from training.train_densenet import train_model


def _create_dummy_rgb(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=color).save(path, format="PNG")


def test_checkpoint_contract_roundtrip(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "densenet_model.pth"
    meta = ModelMetadata(
        class_names=("Normal", "Pneumonia"),
        architecture="densenet121",
        metrics={"val_accuracy": 0.91},
    )
    model = build_densenet_model("densenet121", num_classes=2, pretrained=False, dropout=0.2)
    save_checkpoint(ckpt_path, model, meta)

    loaded_model, loaded_meta = load_checkpoint_for_inference(ckpt_path)
    assert loaded_meta.class_names == ("Normal", "Pneumonia")
    assert loaded_meta.architecture == "densenet121"
    assert loaded_meta.gradcam_target_layer == DEFAULT_GRADCAM_LAYER

    target_layer = resolve_module_by_path(loaded_model, loaded_meta.gradcam_target_layer)
    assert target_layer is not None

    img_path = tmp_path / "sample.png"
    _create_dummy_rgb(img_path, (120, 120, 120))
    tensor, rgb = preprocess_image(img_path, metadata=loaded_meta)
    assert tensor.shape == (1, 3, 224, 224)
    assert rgb.mode == "RGB"

    with torch.no_grad():
        logits = loaded_model(tensor)
    assert logits.shape == (1, 2)


def test_bare_state_dict_requires_explicit_class_names(tmp_path: Path) -> None:
    bare_ckpt = tmp_path / "bare.pth"
    model = build_densenet_model("densenet121", num_classes=2, pretrained=False)
    torch.save(model.state_dict(), bare_ckpt)

    with pytest.raises(ValueError, match="class_names"):
        load_checkpoint_for_inference(bare_ckpt)

    meta_file = tmp_path / "model_meta.json"
    meta_file.write_text(
        json.dumps({"class_names": ["Normal", "Tuberculosis"]}),
        encoding="utf-8",
    )
    _, loaded_meta = load_checkpoint_for_inference(bare_ckpt)
    assert loaded_meta.class_names == ("Normal", "Tuberculosis")


def test_training_pipeline_smoke_on_synthetic_dataset(tmp_path: Path) -> None:
    data_dir = tmp_path / "dataset"
    for split in ("train", "val", "test"):
        for idx in range(2):
            _create_dummy_rgb(data_dir / split / "Normal" / f"n_{idx}.png", (30, 30, 30))
            _create_dummy_rgb(data_dir / split / "Pneumonia" / f"p_{idx}.png", (210, 210, 210))

    output_ckpt = tmp_path / "model" / "densenet_model.pth"
    args = SimpleNamespace(
        data_dir=str(data_dir),
        arch="densenet121",
        epochs=1,
        batch_size=2,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=0.2,
        input_size=224,
        freeze_backbone=True,
        unfreeze_epoch=0,
        use_class_weights=True,
        horizontal_flip=False,
        no_pretrained=True,
        cpu=True,
        num_workers=0,
        seed=42,
        output=str(output_ckpt),
    )
    summary = train_model(args)

    assert output_ckpt.is_file()
    assert output_ckpt.with_name("training_summary.json").is_file()
    assert summary["class_names"] == ["Normal", "Pneumonia"]
    assert "test_metrics" in summary

    loaded_model, loaded_meta = load_checkpoint_for_inference(output_ckpt)
    assert loaded_meta.class_names == ("Normal", "Pneumonia")
    assert not loaded_model.training


def test_force_grayscale_preprocessing_preserves_equal_channels(tmp_path: Path) -> None:
    img_path = tmp_path / "tinted.png"
    Image.new("RGB", (64, 64), color=(200, 50, 25)).save(img_path, format="PNG")
    meta = ModelMetadata(
        class_names=("Normal", "Pneumonia"),
        input_size=256,
        force_grayscale=True,
    )
    tensor, rgb = preprocess_image(img_path, metadata=meta)
    assert tensor.shape == (1, 3, 256, 256)
    r, g, b = rgb.getpixel((0, 0))
    assert r == g == b
