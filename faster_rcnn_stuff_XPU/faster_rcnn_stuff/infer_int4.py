"""
infer_int4 - Fast inference from pre-saved INT4 weights
=========================================================
Run save_int4 first to generate best_int4.pt, then:

    python infer_int4

No quantization happens here - weights are loaded directly from disk.
Mirrors infer_int4 from the YOLOv8 project.
"""

import os, time
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
import cv2

# ----------------------------------------------------------------------
# XPU patch: ROI Align CPU fallback (no XPU kernel in torchvision)
# ----------------------------------------------------------------------

def _patch_roi_align_for_xpu():
    import torchvision.ops.poolers as _poolers
    import torchvision.ops as _ops

    _orig_roi_align = _ops.roi_align

    def _xpu_safe_roi_align(input, boxes, output_size,
                             spatial_scale=1.0, sampling_ratio=-1,
                             aligned=False):
        if input.device.type == "xpu":
            orig_dtype  = input.dtype
            input_cpu   = input.to(device="cpu", dtype=torch.float32)
            if isinstance(boxes, (list, tuple)):
                boxes_cpu = [b.to(device="cpu", dtype=torch.float32) for b in boxes]
            else:
                boxes_cpu = boxes.to(device="cpu", dtype=torch.float32)
            result = _orig_roi_align(input_cpu, boxes_cpu, output_size,
                                     spatial_scale, sampling_ratio, aligned)
            return result.to(device="xpu", dtype=orig_dtype)
        return _orig_roi_align(input, boxes, output_size,
                               spatial_scale, sampling_ratio, aligned)

    _ops.roi_align     = _xpu_safe_roi_align
    _poolers.roi_align = _xpu_safe_roi_align
    try:
        import torchvision.models.detection.roi_heads as _rh
        _rh.roi_align = _xpu_safe_roi_align
    except Exception:
        pass

    print("ROI Align XPU patch applied.")


_patch_roi_align_for_xpu()

from PIL import Image
from train import build_model, NUM_CLASSES, CLASS_NAMES, IMG_SIZE
from quantization import fold_bn, quantize_int4


# ======================================================================
# CONFIG  <-- change your settings here
# ======================================================================

INT4_WEIGHTS  = r"F:\traffic images\faster_rcnn_stuff_XPU\faster_rcnn_stuff\models\best_int4.pt"
SOURCE        = "0"         # "0" = webcam | path to image or video
SCORE_THRESH  = 0.50

# ======================================================================

COLORS = {
    "Plate":          (  0, 200, 255),
    "WithHelmet":     (  0, 220,   0),
    "WithoutHelmet":  (  0,   0, 255),
    "TripleRiding":   (255,   0, 200),
}


def load_int4_model(int4_path: str = INT4_WEIGHTS) -> tuple[nn.Module, int]:
    if not torch.xpu.is_available():
        raise RuntimeError("Intel XPU not available.")

    if not os.path.exists(int4_path):
        raise FileNotFoundError(
            f"INT4 weights not found: {int4_path}\n"
            f"Run save_int4 first to generate them."
        )

    print(f"XPU: {torch.xpu.get_device_name(0)}")
    print(f"Loading INT4 weights: {int4_path}\n")

    checkpoint   = torch.load(int4_path, map_location="cpu", weights_only=False)
    img_size     = checkpoint["img_size"]
    group_size   = checkpoint["group_size"]
    min_features = checkpoint["min_features"]
    source       = checkpoint["source_weights"]

    print(f"  Source weights : {source}")
    print(f"  IMG size       : {img_size}")
    print(f"  Group size     : {group_size}")
    print(f"  Quantization   : {checkpoint['quantization']}")

    # Rebuild architecture with the same INT4 layer structure, then
    # load the saved state dict — no requantization performed
    print(f"\nRebuilding architecture...")
    model = build_model(NUM_CLASSES)
    model.eval()
    model = fold_bn(model)
    model = quantize_int4(model, group_size=group_size, min_features=min_features)

    print("Loading INT4 state dict...")
    model.load_state_dict(checkpoint["model_state_dict"])
    print("Loaded. No requantization performed.")

    print("\nMoving to XPU...")
    model = model.to("xpu", dtype=torch.bfloat16).eval()

    print("Warming up...")
    with torch.no_grad():
        dummy = torch.randn(3, img_size, img_size,
                            device="xpu", dtype=torch.bfloat16)
        model([dummy])
    torch.xpu.synchronize()

    print("Model ready.\n")
    return model, img_size


def preprocess(frame_bgr, img_size):
    img_rgb      = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil          = Image.fromarray(img_rgb)
    w0, h0       = pil.size
    scale        = img_size / min(w0, h0)
    new_w, new_h = int(w0 * scale), int(h0 * scale)
    pil          = pil.resize((new_w, new_h), Image.BILINEAR)
    return TF.to_tensor(pil).to("xpu", dtype=torch.bfloat16), scale


def draw(frame_bgr, pred, scale):
    result = frame_bgr.copy()
    for box, label, score in zip(pred["boxes"], pred["labels"], pred["scores"]):
        if score < SCORE_THRESH:
            continue
        cls_name = CLASS_NAMES[label.item()]
        color    = COLORS.get(cls_name, (180, 180, 180))
        x1, y1, x2, y2 = (box.cpu() / scale).int().tolist()
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        txt = f"{cls_name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(result, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(result, txt, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return result


@torch.inference_mode()
def run_inference(model: nn.Module, img_size: int, source=SOURCE) -> None:
    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    print(f"Source: {source}  |  press Q to quit\n")
    frame_times = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0             = time.perf_counter()
        tensor, scale  = preprocess(frame, img_size)
        pred           = model([tensor])[0]
        result         = draw(frame, pred, scale)
        ms             = (time.perf_counter() - t0) * 1000
        frame_times.append(ms)

        cv2.putText(result, f"{ms:.1f}ms (INT4 XPU)",
                    (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        cv2.imshow("Faster R-CNN INT4 - Traffic Violation Detector", result)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    if frame_times:
        avg = sum(frame_times) / len(frame_times)
        print(f"\nAvg inference: {avg:.1f}ms  ({1000/avg:.1f} FPS)")


if __name__ == "__main__":
    model, img_size = load_int4_model()
    run_inference(model, img_size)