"""
Re-quantize INT4 Model with Fixed Quantization Code
====================================================
This script re-creates the INT4 model from your FP32 weights using
the fixed quantization.py that properly handles dtype conversions.

Run this to fix your INT4 model:
    python requantize_int4.py
"""

import os
import torch
import torch.nn as nn
from ultralytics import YOLO
from quantization import fold_bn, quantize_int4

# ======================================================================
# CONFIG
# ======================================================================

FP32_WEIGHTS = r"F:\traffic images\yolov8_stuff\models\best32bit.pt"
INT4_OUTPUT  = r"F:\traffic images\yolov8_stuff\models\best_int4.pt"

IMG_SIZE     = 640
GROUP_SIZE   = 32
MIN_FEATURES = 16

# ======================================================================

def main():
    if not torch.xpu.is_available():
        print("Warning: XPU not available, using CPU")
        device = torch.device("cpu")
    else:
        device = torch.device("xpu")
        print(f"Using XPU: {torch.xpu.get_device_name(0)}")
    
    print(f"\nLoading FP32 model from: {FP32_WEIGHTS}")
    model = YOLO(FP32_WEIGHTS).model.eval()
    
    print("\nFolding BatchNorm layers...")
    model = fold_bn(model)
    
    print(f"\nQuantizing to INT4 (group_size={GROUP_SIZE}, min_features={MIN_FEATURES})...")
    model = quantize_int4(model, group_size=GROUP_SIZE, min_features=MIN_FEATURES)
    
    print("\nMoving to device and converting to BF16...")
    dtype = torch.bfloat16 if device.type != "cpu" else torch.float32
    model = model.to(device=device, dtype=dtype)
    
    print("\nWarming up...")
    with torch.no_grad():
        dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device, dtype=dtype)
        model(dummy)
    
    if device.type == "xpu":
        torch.xpu.synchronize()
    
    print(f"\nSaving INT4 model to: {INT4_OUTPUT}")
    torch.save({
        "model_state_dict": model.state_dict(),
        "img_size": IMG_SIZE,
        "group_size": GROUP_SIZE,
        "min_features": MIN_FEATURES,
        "source_weights": FP32_WEIGHTS,
    }, INT4_OUTPUT)
    
    print("\n✓ Done! Your INT4 model has been re-created with the fixed quantization code.")
    print(f"  Saved to: {INT4_OUTPUT}")
    print("\nYou can now run compare_models.py successfully!")

if __name__ == "__main__":
    main()
