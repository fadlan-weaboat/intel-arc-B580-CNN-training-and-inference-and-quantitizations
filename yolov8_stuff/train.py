"""
YOLOv8 INT4 XPU - Training
===========================
Edit the CONFIG section below to change training settings, then run:

    python train.py
"""

import os
import importlib
import torch
import torch.nn as nn
from ultralytics import YOLO
from quantization import fold_bn, quantize_int4


# ----------------------------------------------------------------------
# Monkey-patch Ultralytics for Intel XPU (torch+xpu, no CUDA)
# Patch 1 - select_device  : accepts "xpu" instead of rejecting it
# Patch 2 - check_amp      : skips torch.cuda.get_device_name probe
# Patch 3 - _get_memory    : skips torch.cuda.get_device_properties
# Patch 4 - _clear_memory  : skips the memory-based cache-clear logic
# ----------------------------------------------------------------------

def _patch_ultralytics_for_xpu():
    import ultralytics.utils.torch_utils as _tu
    import ultralytics.utils.checks as _checks
    import ultralytics.engine.trainer as _trainer

    # --- Patch 1: select_device ---
    _orig_select = _tu.select_device

    def _xpu_select_device(device="", batch=0, newline=False, verbose=True):
        if isinstance(device, str) and device.lower() == "xpu":
            if not torch.xpu.is_available():
                raise RuntimeError("Intel XPU requested but torch.xpu is not available.")
            print(f"XPU device selected: {torch.xpu.get_device_name(0)}")
            return torch.device("xpu")
        return _orig_select(device, batch, newline, verbose)

    _tu.select_device = _xpu_select_device
    for _mod in (
        "ultralytics.engine.trainer",
        "ultralytics.models.yolo.detect.train",
        "ultralytics.engine.validator",
        "ultralytics.models.yolo.detect.val",
    ):
        try:
            importlib.import_module(_mod).select_device = _xpu_select_device
        except Exception:
            pass

    # --- Patch 2: check_amp ---
    def _xpu_check_amp(model):
        print("check_amp: XPU build - skipping CUDA probe, AMP enabled.")
        return True  # set False here if you get NaN losses

    _checks.check_amp = _xpu_check_amp
    _trainer.check_amp = _xpu_check_amp

    # --- Patch 3 & 4: _get_memory / _clear_memory ---
    def _xpu_get_memory(self, fraction=False):
        try:
            props = torch.xpu.get_device_properties(self.device)
            total = props.total_memory
            used  = total - torch.xpu.memory_reserved(self.device)
            return used / total if fraction else used
        except Exception:
            return 0.0

    def _xpu_clear_memory(self, threshold=0.5):
        try:
            torch.xpu.synchronize()
        except Exception:
            pass

    _trainer.BaseTrainer._get_memory   = _xpu_get_memory
    _trainer.BaseTrainer._clear_memory = _xpu_clear_memory

    print("Ultralytics XPU patch applied.\n")


_patch_ultralytics_for_xpu()

import warnings
warnings.filterwarnings(
    "ignore",
    message=".*User provided device_type of 'cuda', but CUDA is not available.*"
)


# ======================================================================
# CONFIG  <-- change your settings here
# ======================================================================

BASE_MODEL   = "yolov8s.pt"          # yolov8n / s / m / l / x
DATA_YAML    = "traffic_data.yaml"
EPOCHS       = 50
BATCH_SIZE   = 16
IMG_SIZE     = 640
OUTPUT_DIR   = "F:\\traffic images\\yolov8_stuff\\runs\\detect\\models"
WORKERS      = 4
PATIENCE     = 20                    # early-stopping patience (epochs)

# INT4 post-training quantization settings
GROUP_SIZE   = 32
MIN_FEATURES = 16

# ======================================================================


def setup_dataset():
    project_dirs = [
        r'F:\traffic images\master_traffic_violation_dataset\test\images',
        r'F:\traffic images\master_traffic_violation_dataset\test\labels',
        r'F:\traffic images\master_traffic_violation_dataset\train\images',
        r'F:\traffic images\master_traffic_violation_dataset\train\labels',
        'models',
    ]

    for d in project_dirs:
        os.makedirs(d, exist_ok=True)

    yaml_content = """\
train: F:/traffic images/master_traffic_violation_dataset/train/images
val:   F:/traffic images/master_traffic_violation_dataset/test/images

nc: 4
names: ['WithHelmet', 'WithoutHelmet', 'TripleRiding', 'Plate']
"""

    with open(DATA_YAML, 'w') as f:
        f.write(yaml_content)

    print("Dataset ready - directory structure created and traffic_data.yaml written.\n")


class YOLOv8XPUTrainer:

    def __init__(self):
        if not torch.xpu.is_available():
            raise RuntimeError("Intel XPU not available.")

        os.makedirs(OUTPUT_DIR, exist_ok=True)

        print(f"XPU        : {torch.xpu.get_device_name(0)}")
        print(f"Base model : {BASE_MODEL}")
        print(f"Dataset    : {DATA_YAML}")
        print(f"Epochs     : {EPOCHS}  |  Batch: {BATCH_SIZE}  |  Img: {IMG_SIZE}px\n")

        self.trained_weights: str | None = None
        self.int4_weights: str | None = None

    def train(self) -> str:
        """Run full training on XPU. Returns path to best BF16 weights."""
        print("Starting training on XPU...")
        model = YOLO(BASE_MODEL)

        model.train(
            data      = DATA_YAML,
            epochs    = EPOCHS,
            imgsz     = IMG_SIZE,
            batch     = BATCH_SIZE,
            device    = "xpu",
            project   = OUTPUT_DIR,
            name      = "train",
            exist_ok  = True,
            amp       = True,
            workers   = WORKERS,
            patience  = PATIENCE,
            save      = True,
            plots     = True,
        )

        best = str(model.trainer.best)
        if not os.path.exists(best):
            best = str(model.trainer.last)

        self.trained_weights = best
        print(f"\nTraining complete. Best BF16 weights: {best}\n")
        return best

    def quantize_and_save(self, weights: str | None = None) -> str:
        """
        Load BF16 weights, fold BN, quantize to INT4, save to disk.
        Returns path to the saved INT4 weights file.
        """
        weights = weights or self.trained_weights
        if weights is None:
            raise RuntimeError(
                "No trained weights found. Run train() first "
                "or pass a weights path explicitly."
            )

        print(f"Loading BF16 weights: {weights}")
        model = YOLO(weights).model.eval()

        print("\nFolding BatchNorm...")
        model = fold_bn(model)

        print(f"\nQuantizing to INT4 (group_size={GROUP_SIZE}, "
              f"min_features={MIN_FEATURES})...")
        model = quantize_int4(model, group_size=GROUP_SIZE, min_features=MIN_FEATURES)

        print("\nMoving to XPU (BF16 compute)...")
        model = model.to("xpu", dtype=torch.bfloat16)

        # Warm-up pass to make sure everything works before saving
        print("Warming up...")
        with torch.no_grad():
            dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE,
                                device="xpu", dtype=torch.bfloat16)
            model(dummy)
        torch.xpu.synchronize()

        # Save INT4 weights to disk so infer.py can load without requantizing
        int4_path = os.path.join(OUTPUT_DIR, "best_int4.pt")
        torch.save({
            "model_state_dict": model.state_dict(),
            "img_size":         IMG_SIZE,
            "group_size":       GROUP_SIZE,
            "min_features":     MIN_FEATURES,
            "source_weights":   weights,
        }, int4_path)

        self.int4_weights = int4_path
        print(f"\nINT4 model saved to: {int4_path}")
        print("infer.py will load this directly - no requantization needed.\n")
        return int4_path

    def train_and_quantize(self) -> str:
        """Full pipeline: train in BF16, quantize to INT4, save. Returns INT4 path."""
        self.train()
        return self.quantize_and_save()


if __name__ == "__main__":
    setup_dataset()
    trainer = YOLOv8XPUTrainer()
    int4_path = trainer.train_and_quantize()
    print("All done.")
    print(f"  BF16 weights : {trainer.trained_weights}")
    print(f"  INT4 weights : {int4_path}")
    print("\nRun infer.py to use the INT4 model.")