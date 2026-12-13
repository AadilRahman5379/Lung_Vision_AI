import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
from torch import nn
from torchvision import models
import torchxrayvision as xrv

from modules.model_contract import save_checkpoint_contract

TARGET_CLASSES = [
    "Normal",
    "Pneumonia",
    "Tuberculosis",
    "COVID-19",
    "Lung Opacity",
]

XRV_PATHOLOGY_MAP = {
    "Pneumonia": "Pneumonia",
    "Tuberculosis": "Nodule",
    "COVID-19": "Infiltration",
    "Lung Opacity": "Lung Opacity",
}


def build_and_save_multidisease_checkpoint(output_path: str = "model/densenet_model.pth") -> Path:
    xrv_model = xrv.models.DenseNet(weights="densenet121-res224-all")
    xrv_model.eval()

    tv_model = models.densenet121(weights=None)
    in_features = tv_model.classifier.in_features
    tv_model.classifier = nn.Linear(in_features, len(TARGET_CLASSES))

    xrv_state = xrv_model.state_dict()
    tv_state = tv_model.state_dict()

    for key in tv_state:
        if key == "features.conv0.weight":
            w1 = xrv_state["features.conv0.weight"]
            tv_state[key] = w1.repeat(1, 3, 1, 1) / 3.0
        elif key in xrv_state and tv_state[key].shape == xrv_state[key].shape:
            tv_state[key] = xrv_state[key].clone()

    xrv_w = xrv_state["classifier.weight"]
    xrv_b = xrv_state["classifier.bias"]

    new_w = torch.zeros((len(TARGET_CLASSES), in_features))
    new_b = torch.zeros((len(TARGET_CLASSES),))

    mapped_indices = []
    for out_idx, label in enumerate(TARGET_CLASSES):
        if label == "Normal":
            continue
        xrv_name = XRV_PATHOLOGY_MAP[label]
        xrv_idx = xrv_model.pathologies.index(xrv_name)
        mapped_indices.append(xrv_idx)
        new_w[out_idx] = xrv_w[xrv_idx]
        new_b[out_idx] = xrv_b[xrv_idx]

    new_w[0] = -xrv_w[mapped_indices].mean(dim=0)
    new_b[0] = -xrv_b[mapped_indices].mean() + 0.35

    tv_state["classifier.weight"] = new_w
    tv_state["classifier.bias"] = new_b
    tv_model.load_state_dict(tv_state)

    saved = save_checkpoint_contract(
        output_path=output_path,
        model=tv_model,
        class_names=TARGET_CLASSES,
        arch="densenet121",
        extra_meta={"source": "torchxrayvision:densenet121-res224-all"},
    )
    print(f"Saved {len(TARGET_CLASSES)}-class DenseNet-121 checkpoint to {saved.resolve()}")
    return saved


if __name__ == "__main__":
    build_and_save_multidisease_checkpoint()