"""Download and convert an open-source torchvision DenseNet-121 chest X-ray checkpoint.

Source model: Purino/densenet121-chest-xray-v2 (Hugging Face)
- Architecture: torchvision densenet121
- Dataset: Purino/chest-xray-pneumonia-256-fullframe-gray (Kermany et al. / Kaggle v2)
- Supported classes: ['Normal', 'Pneumonia'] (exact output order ['NORMAL', 'PNEUMONIA'])
- Input: 256x256 grayscale repeated across 3 RGB channels, ImageNet normalization
- Scope: Research / educational prototype only; not clinically validated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import urllib.request

from safetensors.torch import load_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.model_contract import (
    DEFAULT_GRADCAM_LAYER,
    ModelMetadata,
    build_densenet_model,
    save_checkpoint,
)

DEFAULT_REPO = "Purino/densenet121-chest-xray-v2"


def import_hf_checkpoint(
    repo_id: str = DEFAULT_REPO,
    output_path: str | Path = "model/densenet_model.pth",
) -> Path:
    """Fetch `config.json`, `metrics.json`, and `model.safetensors`, then save `.pth`."""
    base_url = f"https://huggingface.co/{repo_id}/resolve/main"

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        config_file = tmp / "config.json"
        metrics_file = tmp / "metrics.json"
        weights_file = tmp / "model.safetensors"

        urllib.request.urlretrieve(f"{base_url}/config.json", config_file)
        urllib.request.urlretrieve(f"{base_url}/metrics.json", metrics_file)
        urllib.request.urlretrieve(f"{base_url}/model.safetensors", weights_file)

        cfg = json.loads(config_file.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        state_dict = load_file(str(weights_file))

    raw_classes = cfg["classes"]
    class_names = tuple(str(c).title() for c in raw_classes)

    model = build_densenet_model(
        architecture=str(cfg["architecture"]),
        num_classes=len(class_names),
        pretrained=False,
        dropout=0.0,
    )
    model.load_state_dict(state_dict, strict=True)

    metadata = ModelMetadata(
        class_names=class_names,
        architecture=str(cfg["architecture"]),
        input_size=int(cfg["image_size"]),
        mean=tuple(float(x) for x in cfg["mean"]),  # type: ignore[arg-type]
        std=tuple(float(x) for x in cfg["std"]),  # type: ignore[arg-type]
        gradcam_target_layer=DEFAULT_GRADCAM_LAYER,
        force_grayscale=(cfg.get("input_color_mode") == "L"),
        metrics={
            "source_repo": repo_id,
            "dataset": cfg.get("dataset_id"),
            "heldout_test_metrics": metrics,
        },
    )
    saved_path = save_checkpoint(
        path=output_path,
        model=model,
        metadata=metadata,
        extra={"source_config": cfg},
    )
    return saved_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import Purino/densenet121-chest-xray-v2 into model/densenet_model.pth."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--output", default="model/densenet_model.pth")
    args = parser.parse_args()

    out = import_hf_checkpoint(repo_id=args.repo_id, output_path=args.output)
    print(f"Saved contract-compliant checkpoint to: {out}")


if __name__ == "__main__":
    main()
