"""
YOLOv8 INT4 XPU — Inference
============================
Edit the CONFIG section below to point at your weights, then run:

    python infer.py
"""

import torch
import torch.nn as nn
from ultralytics import YOLO
from quantization import fold_bn, quantize_int4


# ======================================================================
# CONFIG  ← change your settings here
# ======================================================================

# Path to trained .pt weights produced by train.py
# e.g. "models/train/weights/best.pt"  or  a pretrained "yolov8s.pt"
WEIGHTS_PATH = "F:\\traffic images\\yolov8_stuff\\models\\best32bit.pt"

IMG_SIZE     = 640   # must match the size used during training

# INT4 quantization settings (should match what was used in train.py)
GROUP_SIZE   = 32
MIN_FEATURES = 16

# ======================================================================


def load_model(weights: str = WEIGHTS_PATH) -> nn.Module:
    """
    Load a YOLOv8 .pt file, fold BatchNorm, quantize to INT4, and move to XPU.

    Args:
        weights: Path to the .pt weights file.
    """
    if not torch.xpu.is_available():
        raise RuntimeError("Intel XPU not available.")

    print(f"XPU: {torch.xpu.get_device_name(0)}\n")
    print(f"Loading {weights}...")
    model = YOLO(weights).model.eval()

    print("\nFolding BatchNorm into Conv weights...")
    model = fold_bn(model)

    print(f"\nQuantizing to INT4 (group_size={GROUP_SIZE}, "
          f"min_features={MIN_FEATURES})...")
    model = quantize_int4(model,
                          group_size=GROUP_SIZE,
                          min_features=MIN_FEATURES)

    print("\nMoving to XPU (BF16)...")
    model = model.to("xpu", dtype=torch.bfloat16)

    print("Warming up...")
    with torch.no_grad():
        dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE,
                            device="xpu", dtype=torch.bfloat16)
        model(dummy)
    torch.xpu.synchronize()

    print("Model ready.\n")
    return model


def run_inference(model: nn.Module) -> None:
    """
    Run a single inference pass with a random dummy tensor.
    Replace this with your real input (image pre-processing, etc.).
    """
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE,
                        device="xpu", dtype=torch.bfloat16)
    with torch.no_grad():
        out = model(dummy)

    first = out[0] if isinstance(out, (list, tuple)) else out
    print(f"Output — shape: {first.shape}, dtype: {first.dtype}")


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------

if __name__ == "__main__":
    model = load_model(WEIGHTS_PATH)
    run_inference(model)
