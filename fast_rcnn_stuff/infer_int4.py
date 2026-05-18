"""
infer_int4.py - Fast R-CNN INT4 inference
==========================================
Load pre-saved INT4 weights directly, no requantization.

    python infer_int4.py
"""

import os, time
os.environ["PYTORCH_ENABLE_XPU_FALLBACK"] = "1"  # allows roi_pool to fall back to CPU, time
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import cv2
import numpy as np
from PIL import Image
from train import build_model, NUM_CLASSES, CLASS_NAMES, IMG_SIZE
from quantization import fold_bn, quantize_int4


# ======================================================================
# CONFIG
# ======================================================================

INT4_WEIGHTS  = r"F:\traffic images\fast_rcnn_stuff\models\best_int4.pt"
SOURCE        = "0"
SCORE_THRESH  = 0.50
NMS_THRESH    = 0.30
MAX_PROPOSALS = 2000

# ======================================================================

COLORS = {
    "Plate":         (  0, 200, 255),
    "WithHelmet":    (  0, 220,   0),
    "WithoutHelmet": (  0,   0, 255),
    "TripleRiding":  (255,   0, 200),
}


def load_int4_model(int4_path=INT4_WEIGHTS):
    if not torch.xpu.is_available():
        raise RuntimeError("Intel XPU not available.")
    if not os.path.exists(int4_path):
        raise FileNotFoundError(f"INT4 weights not found: {int4_path}\nRun save_int4.py first.")

    print(f"XPU: {torch.xpu.get_device_name(0)}")
    print(f"Loading INT4 weights: {int4_path}\n")

    ckpt         = torch.load(int4_path, map_location="cpu", weights_only=False)
    img_size     = ckpt["img_size"]
    group_size   = ckpt["group_size"]
    min_features = ckpt["min_features"]

    print(f"  IMG size     : {img_size}")
    print(f"  Group size   : {group_size}")
    print(f"  Quantization : {ckpt['quantization']}")

    print("\nRebuilding architecture...")
    model = build_model(NUM_CLASSES)
    model.eval()
    model = fold_bn(model)
    model = quantize_int4(model, group_size=group_size, min_features=min_features)

    print("Loading INT4 state dict...")
    model.load_state_dict(ckpt["model_state_dict"])
    print("Loaded. No requantization performed.")

    model = model.to("xpu", dtype=torch.bfloat16)

    print("\nWarming up...")
    with torch.no_grad():
        dummy_img  = torch.randn(1, 3, img_size, img_size, device="xpu", dtype=torch.bfloat16)
        dummy_rois = torch.tensor([[0, 10, 10, 100, 100]], dtype=torch.bfloat16, device="xpu")
        model(dummy_img, dummy_rois)
    torch.xpu.synchronize()
    print("Model ready.\n")
    return model, img_size


def selective_search(img_bgr, max_proposals=MAX_PROPOSALS):
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(img_bgr)
    ss.switchToSelectiveSearchFast()
    rects = ss.process()
    return np.array([[x, y, x+w, y+h] for x,y,w,h in rects[:max_proposals]], dtype=np.float32)


def preprocess(frame_bgr, img_size):
    img_rgb      = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil          = Image.fromarray(img_rgb)
    w0, h0       = pil.size
    scale        = img_size / min(w0, h0)
    new_w, new_h = int(w0 * scale), int(h0 * scale)
    pil          = pil.resize((new_w, new_h), Image.BILINEAR)
    img_bgr_rs   = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    tensor       = TF.to_tensor(pil).to("xpu", dtype=torch.bfloat16)
    return tensor, img_bgr_rs, scale


@torch.inference_mode()
def predict(model, tensor, img_bgr_rs):
    proposals = selective_search(img_bgr_rs)
    if len(proposals) == 0:
        return []

    img_t  = tensor.unsqueeze(0)
    props  = torch.tensor(proposals, dtype=torch.bfloat16)
    rois   = torch.cat([torch.zeros(len(props), 1), props], dim=1).to("xpu", dtype=torch.bfloat16)

    cls_logits, _ = model(img_t, rois)
    scores  = F.softmax(cls_logits.float(), dim=1)
    labels  = scores.argmax(dim=1)
    conf    = scores.max(dim=1).values

    fg_mask = (labels > 0) & (conf >= SCORE_THRESH)
    if fg_mask.sum() == 0:
        return []

    boxes  = props[fg_mask.cpu()]
    labels = labels[fg_mask].cpu()
    conf   = conf[fg_mask].cpu()

    keep_boxes, keep_labels, keep_scores = [], [], []
    for cls in range(1, NUM_CLASSES):
        cls_mask = labels == cls
        if cls_mask.sum() == 0:
            continue
        b    = boxes[cls_mask].float()
        s    = conf[cls_mask]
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


def run_inference(model, img_size, source=SOURCE):
    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {source}")
    print(f"Source: {source}  |  press Q to quit\n")
    frame_times = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t0 = time.perf_counter()
        tensor, img_bgr_rs, scale = preprocess(frame, img_size)
        dets   = predict(model, tensor, img_bgr_rs)
        result = draw(frame, dets, scale)
        ms     = (time.perf_counter() - t0) * 1000
        frame_times.append(ms)
        cv2.putText(result, f"{ms:.1f}ms (Fast R-CNN INT4)",
                    (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        cv2.imshow("Fast R-CNN INT4 - Traffic Violation Detector", result)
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