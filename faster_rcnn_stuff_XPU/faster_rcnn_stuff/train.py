"""
Faster R-CNN traffic violation detector
========================================
Mirrors the folder/config style of the YOLOv8 version for direct comparison.

Dataset format : YOLO-style  (class cx cy w h, normalised 0-1)
Classes        : Plate | WithHelmet | WithoutHelmet | TripleRiding
Backbone       : ResNet-50 + FPN  (fasterrcnn_resnet50_fpn_v2, pretrained COCO)
Device target  : Intel XPU (IPEX) → CUDA → CPU

Edit the CONFIG section below, then run:
    python train.py
"""

import os, time, copy
import torch
import torchvision.transforms.functional as TF


# ----------------------------------------------------------------------
# XPU patch: torchvision ROI Align has no XPU kernel — it ships only
# CUDA and CPU implementations. We intercept the call, move tensors to
# CPU, run the op, then move the result back to XPU.
# This happens per-proposal so it is slow, but it works.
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

    _ops.roi_align        = _xpu_safe_roi_align
    _poolers.roi_align    = _xpu_safe_roi_align

    # torchvision also imports roi_align directly into roi_heads
    try:
        import torchvision.models.detection.roi_heads as _rh
        _rh.roi_align = _xpu_safe_roi_align
    except Exception:
        pass

    try:
        import torchvision.ops.poolers as _p
        _p.roi_align = _xpu_safe_roi_align
    except Exception:
        pass

    print("ROI Align XPU patch applied (CPU fallback for kernel op).")


_patch_roi_align_for_xpu()
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn_v2,
    FasterRCNN_ResNet50_FPN_V2_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.data import Dataset, DataLoader
from PIL import Image


# ======================================================================
# CONFIG  <-- change your settings here
# ======================================================================

TRAIN_IMAGES  = r"F:\traffic images\master_traffic_violation_dataset\train\images"
TRAIN_LABELS  = r"F:\traffic images\master_traffic_violation_dataset\train\labels"
VAL_IMAGES    = r"F:\traffic images\master_traffic_violation_dataset\test\images"
VAL_LABELS    = r"F:\traffic images\master_traffic_violation_dataset\test\labels"
OUTPUT_DIR    = r"F:\traffic images\faster_rcnn_stuff_XPU\faster_rcnn_stuff\runs\detect\models"

EPOCHS        = 2
BATCH_SIZE    = 8       # reduce to 2 if you run out of memory
IMG_SIZE      = 640     # resize shortest edge (matches YOLO run)
LR            = 0.005
MOMENTUM      = 0.9
WEIGHT_DECAY  = 0.0005
LR_STEP_SIZE  = 10      # drop LR every N epochs
LR_GAMMA      = 0.1
PATIENCE      = 20      # early stopping patience (same as YOLO run)

# ======================================================================

# class 0 is always background in Faster R-CNN
CLASS_NAMES  = ['__background__', 'Plate', 'WithHelmet', 'WithoutHelmet', 'TripleRiding']
NUM_CLASSES  = len(CLASS_NAMES)   # 5


# ──────────────────────────────────────────────────────────────────────
#  DEVICE  (XPU → CUDA → CPU)
# ──────────────────────────────────────────────────────────────────────
def get_device():
    if torch.xpu.is_available():
        print(f"XPU: {torch.xpu.get_device_name(0)}")
        return torch.device("xpu")
    if torch.cuda.is_available():
        print(f"CUDA: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    print("Device: CPU")
    return torch.device("cpu")

DEVICE = get_device()


# ──────────────────────────────────────────────────────────────────────
#  DATASET  (reads YOLO-format .txt labels)
# ──────────────────────────────────────────────────────────────────────
IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}

class TrafficDataset(Dataset):
    def __init__(self, img_dir: str, lbl_dir: str, img_size: int = IMG_SIZE):
        self.img_size = img_size
        self.samples  = []
        for fname in sorted(os.listdir(img_dir)):
            if os.path.splitext(fname)[1].lower() not in IMG_EXTENSIONS:
                continue
            stem     = os.path.splitext(fname)[0]
            img_path = os.path.join(img_dir, fname)
            lbl_path = os.path.join(lbl_dir, stem + ".txt")
            if os.path.exists(lbl_path):
                self.samples.append((img_path, lbl_path))
        print(f"  Loaded {len(self.samples)} samples from {img_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, lbl_path = self.samples[idx]

        # --- image ---
        img         = Image.open(img_path).convert("RGB")
        w0, h0      = img.size
        scale       = self.img_size / min(w0, h0)
        new_w, new_h = int(w0 * scale), int(h0 * scale)
        img         = img.resize((new_w, new_h), Image.BILINEAR)
        tensor      = TF.to_tensor(img)   # [3, H, W], float32 0-1

        # --- labels: YOLO (cx cy w h normalised) → absolute xyxy ---
        boxes, labels = [], []
        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id          = int(parts[0])
                cx, cy, bw, bh  = map(float, parts[1:])
                x1 = (cx - bw / 2) * new_w
                y1 = (cy - bh / 2) * new_h
                x2 = (cx + bw / 2) * new_w
                y2 = (cy + bh / 2) * new_h
                x1, x2 = max(0.0, x1), min(float(new_w), x2)
                y1, y2 = max(0.0, y1), min(float(new_h), y2)
                if x2 - x1 < 1 or y2 - y1 < 1:
                    continue
                boxes.append([x1, y1, x2, y2])
                labels.append(cls_id + 1)   # +1 for background offset

        if boxes:
            boxes_t  = torch.tensor(boxes,  dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.int64)
        else:
            boxes_t  = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,),   dtype=torch.int64)

        return tensor, {"boxes": boxes_t, "labels": labels_t,
                        "image_id": torch.tensor([idx])}


def collate_fn(batch):
    return tuple(zip(*batch))


# ──────────────────────────────────────────────────────────────────────
#  MODEL
# ──────────────────────────────────────────────────────────────────────
def build_model(num_classes: int = NUM_CLASSES):
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model   = fasterrcnn_resnet50_fpn_v2(weights=weights)
    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, num_classes)
    return model


# ──────────────────────────────────────────────────────────────────────
#  METRICS  (mAP50, 11-point interpolation)
# ──────────────────────────────────────────────────────────────────────
def _box_iou(a, b):
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    ix1    = torch.max(a[:, None, 0], b[None, :, 0])
    iy1    = torch.max(a[:, None, 1], b[None, :, 1])
    ix2    = torch.min(a[:, None, 2], b[None, :, 2])
    iy2    = torch.min(a[:, None, 3], b[None, :, 3])
    inter  = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)

@torch.inference_mode()
def evaluate_map50(model, loader, device, iou_thresh=0.5, score_thresh=0.5):
    model.eval()
    all_preds, all_targets = [], []
    for imgs, targets in loader:
        imgs = [img.to(device) for img in imgs]
        preds = model(imgs)
        all_preds.extend([{k: v.cpu() for k, v in p.items()} for p in preds])
        all_targets.extend(targets)

    aps = []
    for cls in range(1, NUM_CLASSES):
        tp_list, fp_list, n_gt = [], [], 0
        for pred, tgt in zip(all_preds, all_targets):
            gt    = tgt["boxes"][tgt["labels"] == cls]
            n_gt += len(gt)
            dets  = pred["boxes"][pred["labels"] == cls]
            sc    = pred["scores"][pred["labels"] == cls]
            dets, sc = dets[sc >= score_thresh], sc[sc >= score_thresh]
            dets  = dets[sc.argsort(descending=True)]
            used  = torch.zeros(len(gt), dtype=torch.bool)
            for box in dets:
                if len(gt) == 0:
                    tp_list.append(0); fp_list.append(1); continue
                iou, idx = _box_iou(box.unsqueeze(0), gt)[0].max(0)
                if iou >= iou_thresh and not used[idx]:
                    used[idx] = True; tp_list.append(1); fp_list.append(0)
                else:
                    tp_list.append(0); fp_list.append(1)
        if n_gt == 0:
            continue
        tp  = torch.tensor(tp_list, dtype=torch.float32).cumsum(0)
        fp  = torch.tensor(fp_list, dtype=torch.float32).cumsum(0)
        rec  = tp / (n_gt + 1e-6)
        prec = tp / (tp + fp + 1e-6)
        ap   = sum(
            (prec[rec >= t].max().item() if (rec >= t).any() else 0.0)
            for t in torch.linspace(0, 1, 11)
        ) / 11
        aps.append(ap)
    return sum(aps) / len(aps) if aps else 0.0


# ──────────────────────────────────────────────────────────────────────
#  TRAINER
# ──────────────────────────────────────────────────────────────────────
class FasterRCNNTrainer:
    def __init__(self):
        self.trained_weights: str | None = None
        os.makedirs(os.path.join(OUTPUT_DIR, "train", "weights"), exist_ok=True)

    def train(self) -> str:
        print("Building datasets...")
        train_ds = TrafficDataset(TRAIN_IMAGES, TRAIN_LABELS)
        val_ds   = TrafficDataset(VAL_IMAGES,   VAL_LABELS)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                  num_workers=2, collate_fn=collate_fn, pin_memory=True)
        val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False,
                                  num_workers=2, collate_fn=collate_fn)

        print("Building model (ResNet-50 + FPN, pretrained COCO)...")
        model     = build_model().to(DEVICE)
        optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad],
            lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY,
        )

        scheduler    = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=LR_STEP_SIZE, gamma=LR_GAMMA)
        best_map50   = 0.0
        patience_ctr = 0
        best_path    = os.path.join(OUTPUT_DIR, "train", "weights", "best.pt")
        last_path    = os.path.join(OUTPUT_DIR, "train", "weights", "last.pt")

        print(f"\nStarting training — {EPOCHS} epochs on {DEVICE}\n")

        # Resume from last.pt if it exists (handles XPU crash restarts)
        counter_file = last_path + ".epoch"
        start_epoch  = 1
        if os.path.exists(last_path):
            print(f"Found last.pt — resuming from checkpoint...")
            model.load_state_dict(torch.load(last_path, map_location="cpu"))
            if os.path.exists(counter_file):
                start_epoch = int(open(counter_file).read().strip()) + 1
            print(f"Resuming from epoch {start_epoch}\n")

        for epoch in range(start_epoch, EPOCHS + 1):
            model.train()
            epoch_loss  = 0.0
            t0          = time.time()
            n_batches   = len(train_loader)
            xpu_retries = 0
            batch_idx   = 0
            train_iter  = iter(train_loader)

            while batch_idx < n_batches:
                try:
                    imgs, targets = next(train_iter)
                    imgs    = [img.to(DEVICE) for img in imgs]
                    targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]
                    loss    = sum(model(imgs, targets).values())
                    optimizer.zero_grad(); loss.backward(); optimizer.step()
                    epoch_loss  += loss.item()
                    xpu_retries  = 0
                    if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == n_batches:
                        elapsed  = time.time() - t0
                        avg_loss = epoch_loss / (batch_idx + 1)
                        it_s     = (batch_idx + 1) / elapsed
                        eta      = (n_batches - batch_idx - 1) / it_s if it_s > 0 else 0
                        print(f"  [{batch_idx+1:>4}/{n_batches}]  loss={avg_loss:.4f}  "
                              f"{it_s:.2f}it/s  ETA={eta/60:.1f}min", flush=True)
                    if (batch_idx + 1) % 200 == 0:
                        torch.save(model.state_dict(), last_path)
                        open(counter_file, "w").write(str(epoch - 1))
                        print(f"  [checkpoint saved at batch {batch_idx+1}]", flush=True)
                    batch_idx += 1

                except RuntimeError as e:
                    if "UR error" in str(e) or "DEVICE_LOST" in str(e):
                        xpu_retries += 1
                        if xpu_retries > 5:
                            print(f"  XPU error persists after 5 retries — saving and stopping.")
                            torch.save(model.state_dict(), last_path)
                            open(counter_file, "w").write(str(epoch - 1))
                            raise
                        print(f"  XPU driver error on batch {batch_idx} — "
                              f"retry {xpu_retries}/5 (waiting 3s)...", flush=True)
                        time.sleep(3)
                        # skip the bad batch and continue from next one
                        train_iter = iter(train_loader)
                        for _ in range(batch_idx):
                            try: next(train_iter)
                            except StopIteration: break
                    else:
                        raise

            scheduler.step()

            map50   = evaluate_map50(model, val_loader, DEVICE)
            elapsed = time.time() - t0
            print(f"Epoch {epoch:>3}/{EPOCHS}  "
                  f"loss={epoch_loss/max(batch_idx, 1):.4f}  "
                  f"mAP50={map50:.4f}  "
                  f"lr={scheduler.get_last_lr()[0]:.5f}  "
                  f"time={elapsed:.1f}s")

            torch.save(model.state_dict(), last_path)
            open(counter_file, "w").write(str(epoch))
            if map50 > best_map50:
                best_map50 = map50
                torch.save(model.state_dict(), best_path)
                patience_ctr = 0
                print(f"  ✓ New best mAP50: {best_map50:.4f}  → saved best.pt")
            else:
                patience_ctr += 1
                if patience_ctr >= PATIENCE:
                    print(f"\nEarly stopping at epoch {epoch} (patience={PATIENCE})")
                    break

        self.trained_weights = best_path if os.path.exists(best_path) else last_path
        print(f"\nTraining complete.  Best mAP50: {best_map50:.4f}")
        print(f"Weights saved to  : {self.trained_weights}\n")
        return self.trained_weights


# ──────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    trainer = FasterRCNNTrainer()
    trainer.train()
    print("=" * 52)
    print("Training done!")
    print(f"  Weights : {trainer.trained_weights}")
    print(f"  Run save_int8 to quantize for deployment.")
    print("=" * 52)