"""
save_int4 - Convert and save FP32 weights to INT4
==================================================
Run this once after training completes:

    python save_int4

Loads best.pt (FP32), folds BN, quantizes to INT4, saves to disk.
Mirrors save_int4 from the YOLOv8 project.
"""

import os
import torch
from train import build_model, NUM_CLASSES
from quantization import fold_bn, quantize_int4


# ======================================================================
# CONFIG  <-- change your settings here
# ======================================================================

FP32_WEIGHTS = r"F:\traffic images\faster_rcnn_stuff_XPU\faster_rcnn_stuff\runs\detect\models\train\weights\best.pt"
INT4_OUTPUT  = r"F:\traffic images\faster_rcnn_stuff_XPU\faster_rcnn_stuff\models\best_int4.pt"

IMG_SIZE     = 640
GROUP_SIZE   = 32
MIN_FEATURES = 16

# ======================================================================


def convert_and_save(
    fp32_path: str = FP32_WEIGHTS,
    int4_path: str = INT4_OUTPUT,
):
    if not torch.xpu.is_available():
        raise RuntimeError("Intel XPU not available.")

    if not os.path.exists(fp32_path):
        raise FileNotFoundError(
            f"FP32 weights not found: {fp32_path}\n"
            f"Run train.py first to generate them."
        )

    print(f"Loading FP32 weights: {fp32_path}")
    model = build_model(NUM_CLASSES)
    model.load_state_dict(torch.load(fp32_path, map_location="cpu"))
    model.eval()

    print("\nFolding BatchNorm into Conv weights...")
    model = fold_bn(model)

    print(f"\nQuantizing to INT4 (group_size={GROUP_SIZE}, min_features={MIN_FEATURES})...")
    model = quantize_int4(model, group_size=GROUP_SIZE, min_features=MIN_FEATURES)

    # Verify on XPU before saving
    print("\nVerifying on XPU...")
    model = model.to("xpu", dtype=torch.bfloat16)
    with torch.no_grad():
        dummy = torch.randn(3, IMG_SIZE, IMG_SIZE,
                            device="xpu", dtype=torch.bfloat16)
        model([dummy])
    torch.xpu.synchronize()
    print("Verification passed.")

    # Move back to CPU before saving so file is not device-locked
    model = model.to("cpu")

    os.makedirs(os.path.dirname(int4_path), exist_ok=True)
    print(f"\nSaving INT4 model to: {int4_path}")
    torch.save({
        "model_state_dict": model.state_dict(),
        "img_size":         IMG_SIZE,
        "group_size":       GROUP_SIZE,
        "min_features":     MIN_FEATURES,
        "source_weights":   fp32_path,
        "quantization":     "weight_only_int4_bf16_compute",
    }, int4_path)

    fp32_mb = os.path.getsize(fp32_path) / 1024 / 1024
    int4_mb = os.path.getsize(int4_path) / 1024 / 1024
    print(f"\nDone!")
    print(f"  FP32 file size : {fp32_mb:.1f} MB")
    print(f"  INT4 file size : {int4_mb:.1f} MB")
    print(f"  Reduction      : {(1 - int4_mb / fp32_mb) * 100:.0f}%")


if __name__ == "__main__":
    convert_and_save()