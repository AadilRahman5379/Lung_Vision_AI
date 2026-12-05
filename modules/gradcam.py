"""Grad-CAM explainability heatmap generation for DenseNet (Module 5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import uuid

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.model_contract import DEFAULT_GRADCAM_LAYER, resolve_module_by_path


def _apply_jet_colormap(heatmap_01: np.ndarray) -> np.ndarray:
    """Map a 2D `[0, 1]` float array to an `(H, W, 3)` uint8 Jet RGB image."""
    v = np.clip(heatmap_01, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def compute_gradcam_map(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class_idx: int,
    target_layer_path: str = DEFAULT_GRADCAM_LAYER,
) -> np.ndarray:
    """Compute a normalized `[0, 1]` 2D Grad-CAM map for `target_class_idx`."""
    target_layer = resolve_module_by_path(model, target_layer_path)
    activations_store: list[torch.Tensor] = []
    gradients_store: list[torch.Tensor] = []
    grad_handles: list[Any] = []

    def _forward_hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
        activations_store.append(output.detach())
        grad_handles.append(
            output.register_hook(lambda grad: gradients_store.append(grad.detach()))
        )
        # Clone output so DenseNet's subsequent `F.relu(features, inplace=True)`
        # mutates the clone rather than the hooked tensor.
        return output.clone()

    fwd_handle = target_layer.register_forward_hook(_forward_hook)
    model.eval()
    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        if target_class_idx < 0 or target_class_idx >= logits.shape[1]:
            raise ValueError(
                f"target_class_idx {target_class_idx} out of bounds for {logits.shape[1]} classes."
            )
        score = logits[0, target_class_idx]
        score.backward()
    finally:
        fwd_handle.remove()
        for gh in grad_handles:
            gh.remove()
        model.zero_grad(set_to_none=True)

    if not activations_store or not gradients_store:
        raise RuntimeError(
            f"Grad-CAM hooks failed to capture activations/gradients at '{target_layer_path}'."
        )

    activations = activations_store[0]  # (1, C, H, W)
    gradients = gradients_store[0]      # (1, C, H, W)

    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = (weights * activations).sum(dim=1, keepdim=True)
    cam = F.relu(cam)

    cam_2d = cam.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
    cam_min = float(cam_2d.min())
    cam_max = float(cam_2d.max())
    if cam_max - cam_min > 1e-8:
        cam_2d = (cam_2d - cam_min) / (cam_max - cam_min)
    else:
        cam_2d = np.zeros_like(cam_2d, dtype=np.float32)
    return cam_2d


def render_gradcam_overlay(
    rgb_image: Image.Image,
    cam_2d: np.ndarray,
    alpha: float = 0.42,
) -> Image.Image:
    """Upsample `cam_2d` to `rgb_image` dimensions and overlay Jet heatmap."""
    width, height = rgb_image.size
    cam_tensor = torch.from_numpy(cam_2d).unsqueeze(0).unsqueeze(0)
    upsampled = F.interpolate(
        cam_tensor,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )
    cam_resized = upsampled.squeeze(0).squeeze(0).numpy()

    heatmap_rgb = _apply_jet_colormap(cam_resized).astype(np.float32)
    base_rgb = np.asarray(rgb_image.convert("RGB"), dtype=np.float32)
    blended = np.clip((1.0 - alpha) * base_rgb + alpha * heatmap_rgb, 0.0, 255.0).astype(
        np.uint8
    )
    return Image.fromarray(blended, mode="RGB")


def generate_and_save_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    rgb_image: Image.Image,
    target_class_idx: int,
    static_root: str | Path,
    user_id: int,
    target_layer_path: str = DEFAULT_GRADCAM_LAYER,
    alpha: float = 0.42,
) -> str:
    """Generate Grad-CAM overlay image and return its path relative to `static/`."""
    cam_2d = compute_gradcam_map(
        model=model,
        input_tensor=input_tensor,
        target_class_idx=target_class_idx,
        target_layer_path=target_layer_path,
    )
    overlay = render_gradcam_overlay(rgb_image=rgb_image, cam_2d=cam_2d, alpha=alpha)

    rel_path = f"images/heatmaps/{int(user_id)}/{uuid.uuid4().hex}_gradcam.png"
    abs_path = Path(static_root) / rel_path
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(abs_path, format="PNG")
    return rel_path
