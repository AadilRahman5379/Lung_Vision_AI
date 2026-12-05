"""DenseNet inference and educational condition metadata (Module 4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any

from PIL import Image
import torch

from modules.model_contract import ModelMetadata, load_checkpoint_for_inference
from modules.preprocessing import preprocess_image

DEFAULT_CHECKPOINT_PATH = Path("model/densenet_model.pth")

ACADEMIC_MEDICAL_DISCLAIMER = (
    "Educational Prototype Notice: LungVision AI is a preliminary academic "
    "decision-support tool and does NOT provide a medical diagnosis or replace "
    "evaluation by a qualified clinician. Model confidence scores (0–100%) do "
    "not represent diagnostic accuracy or disease probability, and Grad-CAM "
    "heatmaps highlight influential image regions rather than proving disease presence."
)

CONDITION_INFO: dict[str, dict[str, str]] = {
    "normal": {
        "title": "Normal (No Finding Detected by Model)",
        "description": (
            "The model's highest score corresponds to the Normal reference class from "
            "its training dataset, suggesting no dominant radiographic pattern among "
            "the trained abnormality categories. A normal model output does not rule "
            "out subtle or unmodeled clinical conditions."
        ),
    },
    "pneumonia": {
        "title": "Pneumonia Pattern",
        "description": (
            "Pneumonia is an infection that inflames air sacs in one or both lungs, "
            "often appearing on chest X-rays as localized airspace opacities or "
            "consolidation. Clinical correlation, patient history, and radiological "
            "review are required for confirmation."
        ),
    },
    "tuberculosis": {
        "title": "Tuberculosis (TB) Pattern",
        "description": (
            "Pulmonary tuberculosis is a bacterial lung infection that may present "
            "radiographically with upper-lobe infiltrates, nodules, or cavitary "
            "changes. Definitive diagnosis requires microbiological testing and "
            "physician evaluation."
        ),
    },
    "covid-19": {
        "title": "COVID-19 Pneumonia Pattern",
        "description": (
            "COVID-19 pulmonary involvement can appear on chest radiographs as "
            "bilateral peripheral or lower-zone ground-glass opacities or patchy "
            "consolidation. Molecular/antigen testing and clinical review are essential."
        ),
    },
    "lung opacity": {
        "title": "Lung Opacity Pattern",
        "description": (
            "Lung opacity is a general radiographic observation indicating regions "
            "of increased attenuation within the lung fields, which can have many "
            "underlying causes (infection, fluid, atelectasis, or inflammation)."
        ),
    },
}


class ModelNotAvailableError(FileNotFoundError):
    """Raised when the trained DenseNet checkpoint has not been placed/trained yet."""


@dataclass(frozen=True)
class PredictionResult:
    predicted_class: str
    predicted_index: int
    confidence_score: float
    class_probabilities: dict[str, float]
    condition_title: str
    condition_description: str
    model_architecture: str
    supported_classes: tuple[str, ...]
    disclaimer: str = ACADEMIC_MEDICAL_DISCLAIMER


def get_condition_info(label: str) -> tuple[str, str]:
    """Return educational title and description for a trained model class label."""
    normalized = label.strip().lower().replace("_", " ")
    if normalized in CONDITION_INFO:
        entry = CONDITION_INFO[normalized]
        return entry["title"], entry["description"]
    return (
        f"{label} (Trained Model Category)",
        (
            f"The model assigned its highest score to '{label}', one of the "
            "categories present in its training dataset. Please review with a "
            "qualified healthcare professional."
        ),
    )


class DenseNetModelCache:
    """Thread-safe checkpoint cache that reloads automatically if the `.pth` file changes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cached_key: tuple[Path, int] | None = None
        self._cached_bundle: tuple[torch.nn.Module, ModelMetadata] | None = None

    def get(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
        device: str | torch.device = "cpu",
    ) -> tuple[torch.nn.Module, ModelMetadata]:
        resolved = Path(checkpoint_path).resolve()
        if not resolved.is_file():
            raise ModelNotAvailableError(
                f"Trained model checkpoint not found at '{checkpoint_path}'. "
                "Place or train `model/densenet_model.pth` before running inference."
            )

        mtime_ns = resolved.stat().st_mtime_ns
        key = (resolved, mtime_ns)
        with self._lock:
            if self._cached_key == key and self._cached_bundle is not None:
                return self._cached_bundle

            bundle = load_checkpoint_for_inference(resolved, device=device)
            self._cached_key = key
            self._cached_bundle = bundle
            return bundle

    def clear(self) -> None:
        with self._lock:
            self._cached_key = None
            self._cached_bundle = None


MODEL_CACHE = DenseNetModelCache()


def get_loaded_model_info(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
) -> dict[str, Any] | None:
    """Return metadata summary if checkpoint is ready and valid, else None."""
    try:
        _, metadata = MODEL_CACHE.get(checkpoint_path=checkpoint_path)
    except (ModelNotAvailableError, ValueError):
        return None
    return {
        "architecture": metadata.architecture,
        "class_names": list(metadata.class_names),
        "input_size": metadata.input_size,
        "gradcam_target_layer": metadata.gradcam_target_layer,
        "metrics": metadata.metrics,
    }


def predict_chest_xray(
    image: str | Path | Image.Image,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    device: str | torch.device = "cpu",
) -> tuple[PredictionResult, torch.Tensor, Image.Image, torch.nn.Module, ModelMetadata]:
    """Run DenseNet classification and return structured prediction + intermediate assets."""
    model, metadata = MODEL_CACHE.get(checkpoint_path=checkpoint_path, device=device)
    tensor, rgb_image = preprocess_image(image, metadata=metadata, device=device)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().tolist()

    class_probabilities = {
        name: round(float(prob) * 100.0, 2)
        for name, prob in zip(metadata.class_names, probs)
    }
    best_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    predicted_class = metadata.class_names[best_idx]
    confidence_score = round(float(probs[best_idx]) * 100.0, 2)
    title, description = get_condition_info(predicted_class)

    result = PredictionResult(
        predicted_class=predicted_class,
        predicted_index=best_idx,
        confidence_score=confidence_score,
        class_probabilities=class_probabilities,
        condition_title=title,
        condition_description=description,
        model_architecture=metadata.architecture,
        supported_classes=metadata.class_names,
    )
    return result, tensor, rgb_image, model, metadata
