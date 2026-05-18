"""
infer_raw - Inference with selectable precision
=================================================
No quantization. Loads best.pt and runs at whatever precision you set.

    python infer_raw

Mirrors infer_raw from the YOLOv8 project.
"""

import os, time
import torch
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
from train import build_model, NUM_CLASSES, CLASS_NAMES, get_device, IMG_SIZE


# ======================================================================
# CONFIG  <-- change your settings here
# ======================================================================

WEIGHTS      = r"F:\traffic images\faster_rcnn_stuff_XPU\faster_rcnn_stuff\runs\detect\models\train\weights\best.pt"
SOURCE       = "0"          # "0" = webcam | path to image or video
SCORE_THRESH = 0.50

# Pick one:
#   "fp32"  - 32-bit float  (highest accuracy, most memory)
#   "bf16"  - bfloat16      (same memory as fp16, better range, native on Arc)
#   "fp16"  - 16-bit float  (good accuracy, half memory of fp32)
PRECISION    = "bf16"

# ======================================================================

DTYPE_MAP = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

COLORS = {
    "Plate":          (  0, 200, 255),
    "WithHelmet":     (  0, 220,   0),
    "WithoutHelmet":  (  0,   0, 255),
    "TripleRiding":   (255,   0, 200),
}


def load_model(weights: str = WEIGHTS, precision: str = PRECISION):
    if precision not in DTYPE_MAP:
        raise ValueError(f"Unknown precision '{precision}'. "
                         f"Choose from: {list(DTYPE_MAP.keys())}")

    device = get_device()
    dtype  = DTYPE_MAP[precision]

    print(f"Loading  : {weights}")
    print(f"Device   : {str(device).upper()}")
    print(f"Precision: {precision.upper()}\n")

    model = build_model(NUM_CLASSES)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.to(device=device, dtype=dtype).eval()

    print(f"Model ready on {str(device).upper()} in {precision.upper()}.\n")
    return model, device


def preprocess(frame_bgr, device, dtype):
    img_rgb      = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil          = Image.fromarray(img_rgb)
    w0, h0       = pil.size
    scale        = IMG_SIZE / min(w0, h0)
    new_w, new_h = int(w0 * scale), int(h0 * scale)
    pil          = pil.resize((new_w, new_h), Image.BILINEAR)
    tensor       = TF.to_tensor(pil).to(device=device, dtype=dtype)
    return tensor, scale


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
def run_inference(model, device, source=SOURCE) -> None:
    src   = int(source) if str(source).isdigit() else source
    cap   = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    dtype = next(model.parameters()).dtype
    print(f"Source: {source}  |  press Q to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t0     = time.perf_counter()
        tensor, scale = preprocess(frame, device, dtype)
        pred   = model([tensor])[0]
        result = draw(frame, pred, scale)
        ms     = (time.perf_counter() - t0) * 1000

        first = pred["boxes"]
        print(f"Output shape : {first.shape}  dtype: {first.dtype}  device: {first.device}")

        cv2.putText(result, f"{ms:.1f}ms  ({PRECISION.upper()})",
                    (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        cv2.imshow("Faster R-CNN – Traffic Violation Detector", result)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    model, device = load_model()
    run_inference(model, device)
