"""
Faster R-CNN inference — single image, folder, or live webcam/video.
Mirrors the interface of the YOLOv8 infer.py for easy comparison.

Usage:
    python infer.py                       # webcam
    python infer.py --source video.mp4
    python infer.py --source image.jpg
    python infer.py --source images/      # whole folder
"""

import os, time, argparse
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
from train import build_model, NUM_CLASSES, CLASS_NAMES, get_device, OUTPUT_DIR, IMG_SIZE

# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────
WEIGHTS      = os.path.join(OUTPUT_DIR, "train", "weights", "best.pt")
SCORE_THRESH = 0.50

COLORS = {
    "Plate":          (  0, 200, 255),
    "WithHelmet":     (  0, 220,   0),
    "WithoutHelmet":  (  0,   0, 255),
    "TripleRiding":   (255,   0, 200),
}

DEVICE = get_device()

# ─────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────
def load_model(weights_path: str):
    model = build_model(NUM_CLASSES)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.to(DEVICE).eval()
    print(f"Model loaded from {weights_path}")
    return model


def preprocess(frame_bgr):
    """BGR numpy frame → tensor on device. Returns tensor + scale factor."""
    img_rgb     = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil         = Image.fromarray(img_rgb)
    w0, h0      = pil.size
    scale       = IMG_SIZE / min(w0, h0)
    new_w, new_h = int(w0 * scale), int(h0 * scale)
    pil         = pil.resize((new_w, new_h), Image.BILINEAR)
    tensor      = TF.to_tensor(pil).to(DEVICE)
    return tensor, scale


@torch.inference_mode()
def predict(model, tensor):
    return model([tensor])[0]


def draw_predictions(frame_bgr, pred, scale):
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


# ─────────────────────────────────────────────────────────────
#  INFERENCE MODES
# ─────────────────────────────────────────────────────────────
def infer_image(model, path: str):
    frame  = cv2.imread(path)
    tensor, scale = preprocess(frame)
    pred   = predict(model, tensor)
    result = draw_predictions(frame, pred, scale)
    out    = os.path.splitext(path)[0] + "_pred" + os.path.splitext(path)[1]
    cv2.imwrite(out, result)
    dets = sum(1 for s in pred["scores"] if s >= SCORE_THRESH)
    print(f"  {dets} detections → saved {out}")


def infer_folder(model, folder: str):
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = [f for f in os.listdir(folder)
             if os.path.splitext(f)[1].lower() in exts]
    print(f"Running on {len(files)} images in {folder}")
    for fname in sorted(files):
        infer_image(model, os.path.join(folder, fname))


def infer_video(model, source):
    """source: 0 for webcam, or path to video file."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    print(f"Source FPS: {fps_in:.1f}  |  press Q to quit")

    frame_times = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0     = time.perf_counter()
        tensor, scale = preprocess(frame)
        pred   = predict(model, tensor)
        result = draw_predictions(frame, pred, scale)
        ms     = (time.perf_counter() - t0) * 1000
        frame_times.append(ms)

        cv2.putText(result, f"{ms:.1f}ms  ({1000/ms:.0f} FPS)",
                    (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        cv2.imshow("Faster R-CNN – Traffic Violation Detector", result)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    if frame_times:
        avg = sum(frame_times) / len(frame_times)
        print(f"\nAvg inference: {avg:.1f}ms  ({1000/avg:.1f} FPS)")


# ─────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",  default="0",
                        help="0=webcam | path to image, folder, or video file")
    parser.add_argument("--weights", default=WEIGHTS,
                        help="path to best.pt or best_int8.pt")
    parser.add_argument("--thresh",  type=float, default=SCORE_THRESH,
                        help="confidence threshold (default 0.5)")
    args = parser.parse_args()
    SCORE_THRESH = args.thresh

    model = load_model(args.weights)
    src   = args.source

    if src.isdigit():
        infer_video(model, int(src))
    elif os.path.isdir(src):
        infer_folder(model, src)
    elif os.path.isfile(src):
        ext = os.path.splitext(src)[1].lower()
        if ext in {".jpg", ".jpeg", ".png", ".bmp"}:
            infer_image(model, src)
        else:
            infer_video(model, src)
    else:
        print(f"Source not found: {src}")
