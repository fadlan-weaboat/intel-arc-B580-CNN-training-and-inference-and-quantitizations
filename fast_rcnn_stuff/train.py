"""
Fast R-CNN traffic violation detector
======================================
Uses Selective Search (OpenCV) for region proposals + ResNet-50 + RoI Pool.

Dataset format : YOLO-style  (class cx cy w h, normalised 0-1)
Classes        : Plate | WithHelmet | WithoutHelmet | TripleRiding
Device target  : Intel XPU -> CUDA -> CPU

NOTE: Selective Search runs on CPU only. The CNN forward/backward runs on XPU.
Expect training to be significantly slower than Faster R-CNN due to CPU proposals.

Edit the CONFIG section below, then run:
    python train.py
"""

import os
os.environ["PYTORCH_ENABLE_XPU_FALLBACK"] = "1"  # allows XPU to fall back to CPU for unsupported ops (roi_pool)
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import torchvision.ops as ops
from torchvision.models import resnet50, ResNet50_Weights
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import cv2
import numpy as np


# ======================================================================
# CONFIG  <-- change your settings here
# ======================================================================

TRAIN_IMAGES  = r"F:\traffic images\master_traffic_violation_dataset\train\images"
TRAIN_LABELS  = r"F:\traffic images\master_traffic_violation_dataset\train\labels"
VAL_IMAGES    = r"F:\traffic images\master_traffic_violation_dataset\test\images"
VAL_LABELS    = r"F:\traffic images\master_traffic_violation_dataset\test\labels"
OUTPUT_DIR    = r"F:\traffic images\fast_rcnn_stuff\runs\detect\models"

EPOCHS        = 50
BATCH_SIZE    = 4       # images per batch
IMG_SIZE      = 640
LR            = 0.001
MOMENTUM      = 0.9
WEIGHT_DECAY  = 0.0005
LR_STEP_SIZE  = 10
LR_GAMMA      = 0.1
PATIENCE      = 20

# Selective Search + RoI settings
MAX_PROPOSALS  = 2000   # max region proposals per image from Selective Search
NMS_THRESH     = 0.3    # NMS on proposals before feeding to network
ROI_OUTPUT     = 7      # RoI Pool output size (7x7)
POS_IOU_THRESH = 0.5    # proposals with IoU >= this are positive (object)
NEG_IOU_THRESH = 0.1    # proposals with IoU < this are negative (background)
POS_RATIO      = 0.25   # fraction of sampled RoIs that should be positive
ROIS_PER_IMAGE = 64     # how many RoIs to sample per image for training

# ======================================================================

CLASS_NAMES = ['__background__', 'Plate', 'WithHelmet', 'WithoutHelmet', 'TripleRiding']
NUM_CLASSES = len(CLASS_NAMES)  # 5


# ----------------------------------------------------------------------
# Device
# ----------------------------------------------------------------------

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


# ----------------------------------------------------------------------
# Selective Search (CPU) — produces region proposals
# ----------------------------------------------------------------------

def selective_search(img_bgr: np.ndarray, max_proposals: int = MAX_PROPOSALS):
    """
    Run OpenCV Selective Search on a BGR image.
    Returns proposals as [x1, y1, x2, y2] in pixel coords.
    """
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(img_bgr)
    ss.switchToSelectiveSearchFast()
    rects = ss.process()   # [x, y, w, h]
    proposals = []
    for x, y, w, h in rects[:max_proposals]:
        proposals.append([x, y, x + w, y + h])
    return np.array(proposals, dtype=np.float32)


# ----------------------------------------------------------------------
# IoU helper
# ----------------------------------------------------------------------

def box_iou_np(boxes_a, boxes_b):
    """numpy IoU between [N,4] and [M,4] → [N,M]"""
    ax1, ay1, ax2, ay2 = boxes_a[:, 0], boxes_a[:, 1], boxes_a[:, 2], boxes_a[:, 3]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
    ix1 = np.maximum(ax1[:, None], bx1[None, :])
    iy1 = np.maximum(ay1[:, None], by1[None, :])
    ix2 = np.minimum(ax2[:, None], bx2[None, :])
    iy2 = np.minimum(ay2[:, None], by2[None, :])
    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------

IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}

class FastRCNNDataset(Dataset):
    def __init__(self, img_dir, lbl_dir, img_size=IMG_SIZE):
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

        # Load and resize image
        pil         = Image.open(img_path).convert("RGB")
        w0, h0      = pil.size
        scale       = self.img_size / min(w0, h0)
        new_w, new_h = int(w0 * scale), int(h0 * scale)
        pil         = pil.resize((new_w, new_h), Image.BILINEAR)
        tensor      = TF.to_tensor(pil)

        # BGR for Selective Search
        img_bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

        # Parse YOLO labels -> absolute xyxy
        gt_boxes, gt_labels = [], []
        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id         = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
                x1 = (cx - bw / 2) * new_w
                y1 = (cy - bh / 2) * new_h
                x2 = (cx + bw / 2) * new_w
                y2 = (cy + bh / 2) * new_h
                x1, x2 = max(0.0, x1), min(float(new_w), x2)
                y1, y2 = max(0.0, y1), min(float(new_h), y2)
                if x2 - x1 >= 1 and y2 - y1 >= 1:
                    gt_boxes.append([x1, y1, x2, y2])
                    gt_labels.append(cls_id + 1)  # +1 for background offset

        gt_boxes  = np.array(gt_boxes,  dtype=np.float32) if gt_boxes  else np.zeros((0, 4), dtype=np.float32)
        gt_labels = np.array(gt_labels, dtype=np.int64)   if gt_labels else np.zeros((0,),   dtype=np.int64)

        # Run Selective Search on CPU
        proposals = selective_search(img_bgr)

        return tensor, img_bgr, gt_boxes, gt_labels, proposals, (new_w, new_h)


def collate_fn(batch):
    return tuple(zip(*batch))


# ----------------------------------------------------------------------
# RoI sampling: assign labels and regression targets to proposals
# ----------------------------------------------------------------------

def sample_rois(proposals, gt_boxes, gt_labels,
                pos_thresh=POS_IOU_THRESH, neg_thresh=NEG_IOU_THRESH,
                rois_per_img=ROIS_PER_IMAGE, pos_ratio=POS_RATIO):
    """
    Assign each proposal a class label and bbox regression target.
    Returns sampled proposals, labels, and regression targets.
    """
    if len(gt_boxes) == 0:
        # No GT — all proposals are background
        n = min(rois_per_img, len(proposals))
        idx = np.random.choice(len(proposals), n, replace=False)
        sampled = proposals[idx]
        labels  = np.zeros(n, dtype=np.int64)
        targets = np.zeros((n, 4), dtype=np.float32)
        return sampled, labels, targets

    iou = box_iou_np(proposals, gt_boxes)  # [N_props, N_gt]
    best_gt_idx = iou.argmax(axis=1)       # best GT for each proposal
    best_iou    = iou[np.arange(len(proposals)), best_gt_idx]

    pos_mask = best_iou >= pos_thresh
    neg_mask = best_iou < neg_thresh

    n_pos = max(1, int(rois_per_img * pos_ratio))
    n_neg = rois_per_img - n_pos

    pos_idx = np.where(pos_mask)[0]
    neg_idx = np.where(neg_mask)[0]

    n_pos = min(n_pos, len(pos_idx))
    n_neg = min(n_neg, len(neg_idx))

    if n_pos > 0:
        pos_idx = np.random.choice(pos_idx, n_pos, replace=False)
    if n_neg > 0:
        neg_idx = np.random.choice(neg_idx, n_neg, replace=False)

    sampled_idx = np.concatenate([pos_idx, neg_idx])
    sampled     = proposals[sampled_idx]

    # Labels: positive gets GT class, negative gets 0 (background)
    labels = np.zeros(len(sampled_idx), dtype=np.int64)
    if n_pos > 0:
        labels[:n_pos] = gt_labels[best_gt_idx[pos_idx]]

    # Regression targets (parameterised offsets, only for positives)
    targets = np.zeros((len(sampled_idx), 4), dtype=np.float32)
    if n_pos > 0:
        src  = sampled[:n_pos]
        dst  = gt_boxes[best_gt_idx[pos_idx]]
        sw   = src[:, 2] - src[:, 0]
        sh   = src[:, 3] - src[:, 1]
        scx  = src[:, 0] + sw / 2
        scy  = src[:, 1] + sh / 2
        dw   = dst[:, 2] - dst[:, 0]
        dh   = dst[:, 3] - dst[:, 1]
        dcx  = dst[:, 0] + dw / 2
        dcy  = dst[:, 1] + dh / 2
        targets[:n_pos, 0] = (dcx - scx) / (sw + 1e-6)
        targets[:n_pos, 1] = (dcy - scy) / (sh + 1e-6)
        targets[:n_pos, 2] = np.log(dw / (sw + 1e-6) + 1e-6)
        targets[:n_pos, 3] = np.log(dh / (sh + 1e-6) + 1e-6)

    return sampled, labels, targets


# ----------------------------------------------------------------------
# Model: ResNet-50 backbone + RoI Pool + classifier head
# ----------------------------------------------------------------------

class FastRCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, roi_output=ROI_OUTPUT):
        super().__init__()
        self.num_classes = num_classes
        self.roi_output  = roi_output

        # ResNet-50 backbone, pretrained on ImageNet
        backbone      = resnet50(weights=ResNet50_Weights.DEFAULT)
        # Feature extractor: everything up to layer4
        self.features = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4,
        )
        feat_stride = 32   # ResNet-50 downsamples by 32x

        self.roi_pool  = ops.RoIPool(
            output_size=(roi_output, roi_output),
            spatial_scale=1.0 / feat_stride,
        )

        feat_channels = 2048   # layer4 output channels
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_channels * roi_output * roi_output, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )
        self.cls_head  = nn.Linear(4096, num_classes)
        self.bbox_head = nn.Linear(4096, num_classes * 4)

    def forward(self, images, rois):
        """
        images : [B, 3, H, W] tensor on device
        rois   : [N, 5] tensor [batch_idx, x1, y1, x2, y2] on device
        Returns: cls_logits [N, C], bbox_deltas [N, C*4]
        """
        feat   = self.features(images)
        # roi_pool does not support BFloat16; cast to float32 and back
        pooled = self.roi_pool(feat.float(), rois.float()).to(feat.dtype)
        fc     = self.classifier(pooled)
        return self.cls_head(fc), self.bbox_head(fc)


def build_model(num_classes=NUM_CLASSES):
    return FastRCNN(num_classes)


# ----------------------------------------------------------------------
# Loss
# ----------------------------------------------------------------------

def fast_rcnn_loss(cls_logits, bbox_deltas, labels_t, targets_t, n_pos):
    """
    cls_logits  : [N, C]
    bbox_deltas : [N, C*4]
    labels_t    : [N]  int64
    targets_t   : [N, 4] float
    n_pos       : number of positive RoIs (for bbox loss normalisation)
    """
    cls_loss = F.cross_entropy(cls_logits, labels_t)

    if n_pos == 0:
        return cls_loss, torch.tensor(0.0, device=cls_logits.device)

    # Bbox loss only on positives, for their GT class
    pos_mask   = labels_t[:n_pos] > 0   # should be all True for positives
    if pos_mask.sum() == 0:
        return cls_loss, torch.tensor(0.0, device=cls_logits.device)

    pos_labels = labels_t[:n_pos][pos_mask]
    pos_deltas = bbox_deltas[:n_pos][pos_mask]
    pos_tgts   = targets_t[:n_pos][pos_mask]

    # Select the 4 delta values for the GT class
    idx        = pos_labels.unsqueeze(1) * 4 + torch.arange(4, device=pos_labels.device)
    pred_delta = pos_deltas.gather(1, idx)

    bbox_loss  = F.smooth_l1_loss(pred_delta, pos_tgts, beta=1.0)
    return cls_loss, bbox_loss


# ----------------------------------------------------------------------
# Evaluation: mAP50
# ----------------------------------------------------------------------

def _box_iou_t(a, b):
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    ix1    = torch.max(a[:, None, 0], b[None, :, 0])
    iy1    = torch.max(a[:, None, 1], b[None, :, 1])
    ix2    = torch.min(a[:, None, 2], b[None, :, 2])
    iy2    = torch.min(a[:, None, 3], b[None, :, 3])
    inter  = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


@torch.inference_mode()
def evaluate_map50(model, loader, device, score_thresh=0.5, iou_thresh=0.5):
    model.eval()
    all_preds, all_targets = [], []

    for tensors, img_bgrs, gt_boxes_list, gt_labels_list, proposals_list, sizes in loader:
        for tensor, img_bgr, gt_boxes, gt_labels, proposals, (w, h) in zip(
                tensors, img_bgrs, gt_boxes_list, gt_labels_list, proposals_list, sizes):

            if len(proposals) == 0:
                all_preds.append({"boxes": torch.zeros(0,4), "labels": torch.zeros(0,dtype=torch.long), "scores": torch.zeros(0)})
                all_targets.append({"boxes": torch.tensor(gt_boxes), "labels": torch.tensor(gt_labels)})
                continue

            img_t  = tensor.unsqueeze(0).to(device)
            props  = torch.tensor(proposals, dtype=torch.float32)
            # RoI format: [batch_idx, x1, y1, x2, y2]
            rois   = torch.cat([torch.zeros(len(props), 1), props], dim=1).to(device)

            cls_logits, bbox_deltas = model(img_t, rois)
            scores  = F.softmax(cls_logits, dim=1)
            labels  = scores.argmax(dim=1)
            conf    = scores.max(dim=1).values

            fg_mask = (labels > 0) & (conf >= score_thresh)
            boxes   = props[fg_mask.cpu()]
            labels  = labels[fg_mask].cpu()
            conf    = conf[fg_mask].cpu()

            all_preds.append({"boxes": boxes, "labels": labels, "scores": conf})
            all_targets.append({
                "boxes":  torch.tensor(gt_boxes),
                "labels": torch.tensor(gt_labels),
            })

    aps = []
    for cls in range(1, NUM_CLASSES):
        tp_list, fp_list, n_gt = [], [], 0
        for pred, tgt in zip(all_preds, all_targets):
            gt    = tgt["boxes"][tgt["labels"] == cls]
            n_gt += len(gt)
            dets  = pred["boxes"][pred["labels"] == cls]
            sc    = pred["scores"][pred["labels"] == cls]
            if len(dets) == 0:
                continue
            dets  = dets[sc.argsort(descending=True)]
            used  = torch.zeros(len(gt), dtype=torch.bool)
            for box in dets:
                if len(gt) == 0:
                    tp_list.append(0); fp_list.append(1); continue
                iou, idx = _box_iou_t(box.unsqueeze(0), gt)[0].max(0)
                if iou >= iou_thresh and not used[idx]:
                    used[idx] = True; tp_list.append(1); fp_list.append(0)
                else:
                    tp_list.append(0); fp_list.append(1)
        if n_gt == 0:
            continue
        tp   = torch.tensor(tp_list, dtype=torch.float32).cumsum(0)
        fp   = torch.tensor(fp_list, dtype=torch.float32).cumsum(0)
        rec  = tp / (n_gt + 1e-6)
        prec = tp / (tp + fp + 1e-6)
        ap   = sum(
            prec[rec >= t].max().item() if (rec >= t).any() else 0.0
            for t in torch.linspace(0, 1, 11)
        ) / 11
        aps.append(ap)
    return sum(aps) / len(aps) if aps else 0.0


# ----------------------------------------------------------------------
# Trainer
# ----------------------------------------------------------------------

class FastRCNNTrainer:
    def __init__(self):
        self.trained_weights: str | None = None
        os.makedirs(os.path.join(OUTPUT_DIR, "train", "weights"), exist_ok=True)

    def train(self) -> str:
        print("Building datasets...")
        train_ds = FastRCNNDataset(TRAIN_IMAGES, TRAIN_LABELS)
        val_ds   = FastRCNNDataset(VAL_IMAGES,   VAL_LABELS)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                  num_workers=0, collate_fn=collate_fn)
        val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False,
                                  num_workers=0, collate_fn=collate_fn)

        print("Building model (Fast R-CNN: ResNet-50 + RoI Pool)...")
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
        counter_file = last_path + ".epoch"

        # Resume from last.pt if it exists
        start_epoch = 1
        if os.path.exists(last_path):
            print(f"Found last.pt — resuming from checkpoint...")
            model.load_state_dict(torch.load(last_path, map_location="cpu"))
            if os.path.exists(counter_file):
                start_epoch = int(open(counter_file).read().strip()) + 1
            print(f"Resuming from epoch {start_epoch}\n")

        print(f"\nStarting training — {EPOCHS} epochs on {DEVICE}")
        print(f"NOTE: Selective Search runs on CPU — this is expected to be slow.\n")

        for epoch in range(start_epoch, EPOCHS + 1):
            model.train()
            epoch_cls_loss  = 0.0
            epoch_bbox_loss = 0.0
            t0        = time.time()
            n_batches = len(train_loader)
            batch_idx = 0

            for tensors, img_bgrs, gt_boxes_list, gt_labels_list, proposals_list, sizes in train_loader:
                batch_cls_loss  = 0.0
                batch_bbox_loss = 0.0

                for tensor, gt_boxes, gt_labels, proposals in zip(
                        tensors, gt_boxes_list, gt_labels_list, proposals_list):

                    if len(proposals) == 0 or len(gt_boxes) == 0:
                        continue

                    # Sample RoIs and assign labels/targets on CPU
                    rois, labels, targets = sample_rois(proposals, gt_boxes, gt_labels)
                    n_pos = int((labels > 0).sum())

                    # Move to device
                    img_t     = tensor.unsqueeze(0).to(DEVICE)
                    rois_t    = torch.tensor(rois, dtype=torch.float32)
                    roi_input = torch.cat([torch.zeros(len(rois_t), 1), rois_t], dim=1).to(DEVICE)
                    labels_t  = torch.tensor(labels, dtype=torch.long).to(DEVICE)
                    targets_t = torch.tensor(targets, dtype=torch.float32).to(DEVICE)

                    cls_logits, bbox_deltas = model(img_t, roi_input)
                    cls_loss, bbox_loss     = fast_rcnn_loss(
                        cls_logits, bbox_deltas, labels_t, targets_t, n_pos)
                    loss = cls_loss + bbox_loss

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    batch_cls_loss  += cls_loss.item()
                    batch_bbox_loss += bbox_loss.item()

                epoch_cls_loss  += batch_cls_loss
                epoch_bbox_loss += batch_bbox_loss
                batch_idx       += 1

                if batch_idx % 50 == 0 or batch_idx == n_batches:
                    elapsed  = time.time() - t0
                    it_s     = batch_idx / elapsed
                    eta      = (n_batches - batch_idx) / it_s if it_s > 0 else 0
                    print(f"  [{batch_idx:>4}/{n_batches}]  "
                          f"cls={epoch_cls_loss/batch_idx:.4f}  "
                          f"bbox={epoch_bbox_loss/batch_idx:.4f}  "
                          f"{it_s:.2f}it/s  ETA={eta/60:.1f}min", flush=True)

                # Mid-epoch checkpoint every 200 batches
                if batch_idx % 200 == 0:
                    torch.save(model.state_dict(), last_path)
                    open(counter_file, "w").write(str(epoch - 1))
                    print(f"  [checkpoint saved at batch {batch_idx}]", flush=True)

            scheduler.step()

            map50   = evaluate_map50(model, val_loader, DEVICE)
            elapsed = time.time() - t0
            print(f"Epoch {epoch:>3}/{EPOCHS}  "
                  f"cls={epoch_cls_loss/max(batch_idx,1):.4f}  "
                  f"bbox={epoch_bbox_loss/max(batch_idx,1):.4f}  "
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


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------

if __name__ == "__main__":
    trainer = FastRCNNTrainer()
    trainer.train()
    print("=" * 52)
    print("Training done!")
    print(f"  Weights : {trainer.trained_weights}")
    print(f"  Run save_int4.py to quantize for deployment.")
    print("=" * 52)