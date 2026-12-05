"""Image preprocessing utilities for LungVision AI (Module 3)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PIL import Image, ImageOps
import torch
from torchvision import transforms

from modules.model_contract import (
    DEFAULT_INPUT_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ModelMetadata,
)


def build_eval_transform(
    input_size: int = DEFAULT_INPUT_SIZE,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Create deterministic evaluation/inference transform matching model contract."""
    return transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def load_rgb_image(image_path: str | Path) -> Image.Image:
    """Load an image safely, apply EXIF orientation, and convert to RGB."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        oriented = ImageOps.exif_transpose(img)
        return oriented.convert("RGB")


def preprocess_image(
    image: str | Path | Image.Image,
    metadata: ModelMetadata | None = None,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, Image.Image]:
    """Preprocess a chest X-ray image into a `(1, 3, H, W)` float tensor.

    Returns:
        (tensor, rgb_image) where `tensor` is normalized for DenseNet inference
        and `rgb_image` is the EXIF-corrected RGB PIL image for visualization.
    """
    rgb_image = (
        image.convert("RGB")
        if isinstance(image, Image.Image)
        else load_rgb_image(image)
    )
    if metadata and metadata.force_grayscale:
        rgb_image = rgb_image.convert("L").convert("RGB")

    input_size = metadata.input_size if metadata else DEFAULT_INPUT_SIZE
    mean = metadata.mean if metadata else IMAGENET_MEAN
    std = metadata.std if metadata else IMAGENET_STD

    transform = build_eval_transform(input_size=input_size, mean=mean, std=std)
    tensor = transform(rgb_image).unsqueeze(0).to(device)
    return tensor, rgb_image
