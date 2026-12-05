"""Shared DenseNet model architecture and checkpoint interface contract.

Both training (`training/train_densenet.py`) and inference/explainability
(`modules/preprocessing.py`, `modules/prediction.py`, `modules/gradcam.py`)
depend on this module so checkpoint metadata, class labels, normalization
parameters, and Grad-CAM target layers stay strictly synchronized.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
from torchvision import models

CONTRACT_VERSION = 1

DEFAULT_ARCHITECTURE = "densenet121"
SUPPORTED_ARCHITECTURES = ("densenet121", "densenet169", "densenet201")

DEFAULT_INPUT_SIZE = 224
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
DEFAULT_GRADCAM_LAYER = "features.norm5"


@dataclass(frozen=True)
class ModelMetadata:
    """Validated metadata describing a trained LungVision AI DenseNet model."""

    class_names: tuple[str, ...]
    architecture: str = DEFAULT_ARCHITECTURE
    input_size: int = DEFAULT_INPUT_SIZE
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    gradcam_target_layer: str = DEFAULT_GRADCAM_LAYER
    force_grayscale: bool = False
    contract_version: int = CONTRACT_VERSION
    metrics: dict[str, Any] = field(default_factory=dict)
    trained_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def __post_init__(self) -> None:
        if self.architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Unsupported architecture '{self.architecture}'. "
                f"Expected one of {SUPPORTED_ARCHITECTURES}."
            )
        if not self.class_names or len(self.class_names) < 2:
            raise ValueError(
                "class_names must contain at least 2 distinct supported classes."
            )
        if len(set(self.class_names)) != len(self.class_names):
            raise ValueError("class_names must not contain duplicate labels.")
        if self.input_size <= 0:
            raise ValueError("input_size must be a positive integer.")
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("mean and std must each have 3 channel values.")
        if any(s <= 0 for s in self.std):
            raise ValueError("All std channel values must be > 0.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON/checkpoint-safe dictionary."""
        data = asdict(self)
        data["class_names"] = list(self.class_names)
        data["mean"] = list(self.mean)
        data["std"] = list(self.std)
        return data

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "ModelMetadata":
        """Reconstruct and validate ModelMetadata from a checkpoint or JSON dict."""
        if "class_names" not in raw:
            raise ValueError("Checkpoint metadata is missing required 'class_names'.")

        norm = raw.get("normalization")
        mean = norm["mean"] if isinstance(norm, Mapping) and "mean" in norm else raw.get("mean", IMAGENET_MEAN)
        std = norm["std"] if isinstance(norm, Mapping) and "std" in norm else raw.get("std", IMAGENET_STD)

        return cls(
            class_names=tuple(str(c) for c in raw["class_names"]),
            architecture=str(raw.get("architecture", DEFAULT_ARCHITECTURE)),
            input_size=int(raw.get("input_size", DEFAULT_INPUT_SIZE)),
            mean=tuple(float(x) for x in mean),  # type: ignore[arg-type]
            std=tuple(float(x) for x in std),  # type: ignore[arg-type]
            gradcam_target_layer=str(raw.get("gradcam_target_layer", DEFAULT_GRADCAM_LAYER)),
            force_grayscale=bool(raw.get("force_grayscale", False)),
            contract_version=int(raw.get("contract_version", CONTRACT_VERSION)),
            metrics=dict(raw.get("metrics") or {}),
            trained_at_utc=str(
                raw.get("trained_at_utc") or datetime.now(timezone.utc).isoformat()
            ),
        )


def build_densenet_model(
    architecture: str = DEFAULT_ARCHITECTURE,
    num_classes: int = 2,
    pretrained: bool = False,
    dropout: float = 0.0,
) -> nn.Module:
    """Instantiate a DenseNet backbone with a classifier head for `num_classes`."""
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Unsupported architecture '{architecture}'. "
            f"Expected one of {SUPPORTED_ARCHITECTURES}."
        )
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")

    builders = {
        "densenet121": (models.densenet121, models.DenseNet121_Weights.DEFAULT),
        "densenet169": (models.densenet169, models.DenseNet169_Weights.DEFAULT),
        "densenet201": (models.densenet201, models.DenseNet201_Weights.DEFAULT),
    }
    factory, default_weights = builders[architecture]
    weights = default_weights if pretrained else None
    model = factory(weights=weights)

    in_features = model.classifier.in_features
    if dropout > 0.0:
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    else:
        model.classifier = nn.Linear(in_features, num_classes)

    return model


def resolve_module_by_path(model: nn.Module, dotted_path: str) -> nn.Module:
    """Return a submodule from `model` using a dotted attribute path (e.g. 'features.norm5')."""
    current: nn.Module = model
    for part in dotted_path.split("."):
        if not hasattr(current, part):
            raise AttributeError(
                f"Module '{type(current).__name__}' has no attribute '{part}' "
                f"while resolving '{dotted_path}'."
            )
        current = getattr(current, part)
    return current


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    metadata: ModelMetadata,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Save a DenseNet model state_dict wrapped with contract metadata."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        **metadata.to_dict(),
        "normalization": {
            "mean": list(metadata.mean),
            "std": list(metadata.std),
        },
        "model_state_dict": model.state_dict(),
    }
    if extra:
        payload["extra"] = dict(extra)

    torch.save(payload, target)
    return target


def _infer_classifier_out_features(state_dict: Mapping[str, torch.Tensor]) -> int | None:
    """Detect classifier output class count from a DenseNet state_dict."""
    for key in ("classifier.weight", "classifier.1.weight"):
        if key in state_dict:
            return int(state_dict[key].shape[0])
    return None


def _uses_dropout_head(state_dict: Mapping[str, torch.Tensor]) -> bool:
    """Check whether classifier weights belong to a Sequential(Dropout, Linear) head."""
    return "classifier.1.weight" in state_dict


def load_checkpoint_for_inference(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
    fallback_metadata_path: str | Path | None = None,
    override_class_names: Sequence[str] | None = None,
) -> tuple[nn.Module, ModelMetadata]:
    """Load a trained DenseNet checkpoint and validate it against the contract.

    Supports both contract-wrapped checkpoints (`{"model_state_dict": ..., "class_names": ...}`)
    and bare `state_dict` files when paired with explicit `fallback_metadata_path`
    (or `model_meta.json` beside the checkpoint) or `override_class_names`.
    Never invents or guesses disease labels if none are provided.
    """
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_file}")

    raw = torch.load(ckpt_file, map_location=device, weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError("Checkpoint file must deserialize to a mapping/dictionary.")

    if "model_state_dict" in raw:
        state_dict = raw["model_state_dict"]
        meta_source: Mapping[str, Any] = raw
    else:
        # Bare state_dict checkpoint: require explicit external metadata/class names.
        state_dict = raw
        meta_source = {}
        sidecar = (
            Path(fallback_metadata_path)
            if fallback_metadata_path is not None
            else ckpt_file.with_name("model_meta.json")
        )
        if sidecar.is_file():
            meta_source = json.loads(sidecar.read_text(encoding="utf-8"))
        elif override_class_names is not None:
            meta_source = {"class_names": list(override_class_names)}

    if override_class_names is not None and "class_names" not in meta_source:
        meta_source = {**meta_source, "class_names": list(override_class_names)}

    metadata = ModelMetadata.from_mapping(meta_source)

    out_features = _infer_classifier_out_features(state_dict)
    if out_features is not None and out_features != len(metadata.class_names):
        raise ValueError(
            f"Classifier head outputs {out_features} classes, but metadata defines "
            f"{len(metadata.class_names)} class_names ({metadata.class_names})."
        )

    dropout = 0.2 if _uses_dropout_head(state_dict) else 0.0
    model = build_densenet_model(
        architecture=metadata.architecture,
        num_classes=len(metadata.class_names),
        pretrained=False,
        dropout=dropout,
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    # Validate Grad-CAM target layer exists on the loaded model.
    resolve_module_by_path(model, metadata.gradcam_target_layer)

    return model, metadata
