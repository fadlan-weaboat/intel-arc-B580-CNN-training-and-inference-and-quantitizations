"""
infer.py - Fast R-CNN inference
================================
Single image, folder, or live webcam/video.

    python infer.py                       # webcam
    python infer.py --source video.mp4
    python infer.py --source image.jpg
    python infer.py --source images/
"""

import os, time, argparse
os.environ["PYTORCH_ENABLE_XPU_FALLBACK"] = "1"  # allows roi_pool to fall back to CPU, time, argparse
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import cv2
import numpy as np
from PIL import Image
from train import build_model, NUM_CLASSES, CLASS_NAMES, get_device, OUTPUT_DIR, IMG_SIZE

# ======================================================================
# CONFIG
# ======================================================================

WEIGHTS      = os.path.join(OUTPUT_DIR, "train", "weights", "best.pt")
SCORE_THRESH = 0.50
NMS_THRESH   = 0.30
MAX_PROPOSALS = 2000

COLORS = {
    "Plate":         (  0, 200, 255),
    "WithHelmet":    (  0, 220,   0),
    "WithoutHelmet": (  0,   0, 255),
    "TripleRiding":  (255,   0, 200),
}

DEVICE = get_device()

# ======================================================================


def load_model(weights_path):
    model = build_model(NUM_CLASSES)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.to(DEVICE).eval()
    print(f"Model loaded from {weights_path}")
    return model


def selective_search(img_bgr, max_proposals=MAX_PROPOSALS):
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(img_bgr)
    ss.switchToSelectiveSearchFast()
    rects = ss.process()
    proposals = []
    for x, y, w, h in rects[:max_proposals]:
        proposals.append([x, y, x + w, y + h])
    return np.array(proposals, dtype=np.float32)


def preprocess(frame_bgr):
    img_rgb      = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil          = Image.fromarray(img_rgb)
    w0, h0       = pil.size
    scale        = IMG_SIZE / min(w0, h0)
    new_w, new_h = int(w0 * scale), int(h0 * scale)
    pil          = pil.resize((new_w, new_h), Image.BILINEAR)
    img_bgr_rs   = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    tensor       = TF.to_tensor(pil).to(DEVICE)
    return tensor, img_bgr_rs, scale


@torch.inference_mode()
def predict(model, tensor, img_bgr_rs):
    proposals = selective_search(img_bgr_rs)
    if len(proposals) == 0:
        return []

    img_t  = tensor.unsqueeze(0)
    props  = torch.tensor(proposals, dtype=torch.float32)
    rois   = torch.cat([torch.zeros(len(props), 1), props], dim=1).to(DEVICE)

    cls_logits, _ = model(img_t, rois)
    scores  = F.softmax(cls_logits, dim=1)
    labels  = scores.argmax(dim=1)
    conf    = scores.max(dim=1).values

    fg_mask = (labels > 0) & (conf >= SCORE_THRESH)
    if fg_mask.sum() == 0:
        return []

    boxes  = props[fg_mask.cpu()]
    labels = labels[fg_mask].cpu()
    conf   = conf[fg_mask].cpu()

    # NMS per class
    keep_boxes, keep_labels, keep_scores = [], [], []
    for cls in range(1, NUM_CLASSES):
        cls_mask = labels == cls
        if cls_mask.sum() == 0:
            continue
        b = boxes[cls_mask]
        s = conf[cls_mask]
        keep = torch.ops.torchvision.nms(b, s, NMS_THRESH)
        keep_boxes.append(b[keep])
        keep_labels.append(labels[cls_mask][keep])
        keep_scores.append(s[keep])

    if not keep_boxes:
        return []

    return list(zip(
        torch.cat(keep_boxes).tolist(),
        torch.cat(keep_labels).tolist(),
        torch.cat(keep_scores).tolist(),
    ))


def draw(frame_bgr, detections, scale):
    result = frame_bgr.copy()
    for box, label, score in detections:
        cls_name = CLASS_NAMES[label]
        color    = COLORS.get(cls_name, (180, 180, 180))
        x1, y1, x2, y2 = [int(v / scale) for v in box]
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        txt = f"{cls_name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(result, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(result, txt, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return result


def infer_image(model, path):
    frame = cv2.imread(path)
    tensor, img_bgr_rs, scale = preprocess(frame)
    dets   = predict(model, tensor, img_bgr_rs)
    result = draw(frame, dets, scale)
    out    = os.path.splitext(path)[0] + "_pred" + os.path.splitext(path)[1]
    cv2.imwrite(out, result)
    print(f"  {len(dets)} detections -> saved {out}")


def infer_folder(model, folder):
    exts  = {".jpg", ".jpeg", ".png", ".bmp"}
    files = [f for f in os.listdir(folder)
             if os.path.splitext(f)[1].lower() in exts]
    print(f"Running on {len(files)} images in {folder}")
    for fname in sorted(files):
        infer_image(model, os.path.join(folder, fname))


def infer_video(model, source):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {source}")
    print(f"Source: {source}  |  press Q to quit")
    frame_times = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t0 = time.perf_counter()
        tensor, img_bgr_rs, scale = preprocess(frame)
        dets   = predict(model, tensor, img_bgr_rs)
        result = draw(frame, dets, scale)
        ms     = (time.perf_counter() - t0) * 1000
        frame_times.append(ms)
        cv2.putText(result, f"{ms:.1f}ms ({1000/ms:.0f} FPS)",
                    (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        cv2.imshow("Fast R-CNN - Traffic Violation Detector", result)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    if frame_times:
        avg = sum(frame_times) / len(frame_times)
        print(f"\nAvg inference: {avg:.1f}ms  ({1000/avg:.1f} FPS)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",  default="0")
    parser.add_argument("--weights", default=WEIGHTS)
    parser.add_argument("--thresh",  type=float, default=SCORE_THRESH)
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