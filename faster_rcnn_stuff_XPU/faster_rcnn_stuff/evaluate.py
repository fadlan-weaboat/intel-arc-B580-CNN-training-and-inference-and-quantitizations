"""
evaluate.py  —  Model Evaluation & Visualization
==================================================
Evaluates FP32 (best.pt) and/or INT4 (best_int4.pt) Faster R-CNN models
against a YOLO-format test dataset and produces a rich HTML report.

Metrics computed
----------------
  • mAP@50, mAP@75, mAP@[50:95]   (per-class and macro average)
  • Precision, Recall, F1           (per-class and macro average)
  • Inference speed (ms / image, FPS)
  • Model file size

Outputs
-------
  eval_results.html  —  self-contained report with charts
  eval_results.json  —  raw numbers for further analysis

Usage
-----
  python evaluate.py                         # uses CONFIG section below
  python evaluate.py --fp32  best.pt \\
                     --int4  best_int4.pt \\
                     --images path/to/images \\
                     --labels path/to/labels \\
                     --out    eval_results.html

Dependencies
------------
  torch, torchvision, Pillow, opencv-python, tqdm
  (same environment as train.py / infer.py)
"""

import os, sys, json, time, argparse, math
import torch
import torchvision.transforms.functional as TF
import cv2
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

# ======================================================================
# CONFIG  <-- set your paths here
# ======================================================================

FP32_WEIGHTS  = r"F:\traffic images\faster_rcnn_stuff_XPU\faster_rcnn_stuff\runs\detect\models\train\weights\best.pt"
INT4_WEIGHTS  = r"F:\traffic images\faster_rcnn_stuff_XPU\faster_rcnn_stuff\models\best_int4.pt"

VAL_IMAGES    = r"F:\traffic images\master_traffic_violation_dataset\valid\images"
VAL_LABELS    = r"F:\traffic images\master_traffic_violation_dataset\valid\labels"

OUTPUT_HTML   = "eval_results.html"
OUTPUT_JSON   = "eval_results.json"

SCORE_THRESH  = 0.50    # confidence threshold for predictions
IOU_THRESH    = 0.50    # IoU threshold for a TP match
BATCH_SIZE    = 1       # keep at 1 for accurate per-image timing

# ======================================================================
# XPU PATCH (mirrors infer.py — required before importing torchvision models)
# ======================================================================

def _patch_roi_align_for_xpu():
    import torchvision.ops.poolers as _poolers
    import torchvision.ops as _ops
    _orig = _ops.roi_align

    def _safe(input, boxes, output_size, spatial_scale=1.0,
              sampling_ratio=-1, aligned=False):
        if input.device.type == "xpu":
            orig_dtype = input.dtype
            input_cpu  = input.to(device="cpu", dtype=torch.float32)
            boxes_cpu  = ([b.to("cpu", dtype=torch.float32) for b in boxes]
                          if isinstance(boxes, (list, tuple))
                          else boxes.to("cpu", dtype=torch.float32))
            res = _orig(input_cpu, boxes_cpu, output_size,
                        spatial_scale, sampling_ratio, aligned)
            return res.to(device="xpu", dtype=orig_dtype)
        return _orig(input, boxes, output_size,
                     spatial_scale, sampling_ratio, aligned)

    _ops.roi_align = _poolers.roi_align = _safe
    try:
        import torchvision.models.detection.roi_heads as _rh
        _rh.roi_align = _safe
    except Exception:
        pass

_patch_roi_align_for_xpu()

# Now safe to import model helpers
from train import (build_model, NUM_CLASSES, CLASS_NAMES,
                   TrafficDataset, collate_fn, get_device, IMG_SIZE)
from quantization import fold_bn, quantize_int4


# ======================================================================
# DEVICE
# ======================================================================

DEVICE = get_device()


# ======================================================================
# MODEL LOADERS
# ======================================================================

def load_fp32(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"FP32 weights not found: {path}")
    print(f"\n[FP32] Loading {path}")
    model = build_model(NUM_CLASSES)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    # Support both plain state-dicts and full training checkpoints
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(DEVICE).eval()
    size_mb = os.path.getsize(path) / 1024 / 1024
    print(f"  File size : {size_mb:.1f} MB   Device: {DEVICE}")
    return model, size_mb


def load_int4(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"INT4 weights not found: {path}")
    print(f"\n[INT4] Loading {path}")
    ckpt         = torch.load(path, map_location="cpu", weights_only=False)
    group_size   = ckpt["group_size"]
    min_features = ckpt["min_features"]
    img_size     = ckpt["img_size"]

    model = build_model(NUM_CLASSES)
    model.eval()
    model = fold_bn(model)
    model = quantize_int4(model, group_size=group_size, min_features=min_features)
    model.load_state_dict(ckpt["model_state_dict"])

    # Move to best available device
    dtype = torch.bfloat16
    if DEVICE.type == "xpu":
        model = model.to("xpu", dtype=dtype)
    elif DEVICE.type == "cuda":
        model = model.to("cuda", dtype=dtype)
    else:
        model = model.to("cpu", dtype=dtype)
    model.eval()

    size_mb = os.path.getsize(path) / 1024 / 1024
    print(f"  File size : {size_mb:.1f} MB   Device: {DEVICE}")
    return model, size_mb, img_size


# ======================================================================
# DATASET
# ======================================================================

def build_val_loader(images_dir: str, labels_dir: str) -> DataLoader:
    ds = TrafficDataset(images_dir, labels_dir, img_size=IMG_SIZE)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                      num_workers=0, collate_fn=collate_fn)


# ======================================================================
# METRICS
# ======================================================================

def _box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """N×4  M×4  →  N×M IoU matrix"""
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    ix1 = torch.max(a[:, None, 0], b[None, :, 0])
    iy1 = torch.max(a[:, None, 1], b[None, :, 1])
    ix2 = torch.min(a[:, None, 2], b[None, :, 2])
    iy2 = torch.min(a[:, None, 3], b[None, :, 3])
    inter = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


def _ap_at_iou(all_preds, all_targets, cls_idx: int,
               iou_thresh: float, score_thresh: float) -> tuple:
    """Returns (AP, precision, recall, tp_total, fp_total, n_gt)"""
    tp_list, fp_list, score_list, n_gt = [], [], [], 0

    for pred, tgt in zip(all_preds, all_targets):
        gt   = tgt["boxes"][tgt["labels"] == cls_idx]
        n_gt += len(gt)

        mask  = (pred["labels"] == cls_idx) & (pred["scores"] >= score_thresh)
        dets  = pred["boxes"][mask]
        sc    = pred["scores"][mask]
        order = sc.argsort(descending=True)
        dets, sc = dets[order], sc[order]

        used = torch.zeros(len(gt), dtype=torch.bool)
        for box, s in zip(dets, sc):
            score_list.append(s.item())
            if len(gt) == 0:
                tp_list.append(0); fp_list.append(1); continue
            iou, idx = _box_iou(box.unsqueeze(0), gt)[0].max(0)
            if iou >= iou_thresh and not used[idx]:
                used[idx] = True
                tp_list.append(1); fp_list.append(0)
            else:
                tp_list.append(0); fp_list.append(1)

    if n_gt == 0:
        return 0.0, 0.0, 0.0, 0, 0, 0

    tp  = torch.tensor(tp_list, dtype=torch.float32).cumsum(0)
    fp  = torch.tensor(fp_list, dtype=torch.float32).cumsum(0)
    rec  = tp / (n_gt + 1e-6)
    prec = tp / (tp + fp + 1e-6)

    # 101-point interpolation (COCO-style) for smoother AP
    ap = 0.0
    for t in torch.linspace(0, 1, 101):
        p = prec[rec >= t].max().item() if (rec >= t).any() else 0.0
        ap += p
    ap /= 101

    # Final precision / recall at score_thresh
    final_tp = sum(tp_list)
    final_fp = sum(fp_list)
    prec_val = final_tp / (final_tp + final_fp + 1e-6)
    rec_val  = final_tp / (n_gt + 1e-6)

    return ap, prec_val, rec_val, int(final_tp), int(final_fp), n_gt


@torch.inference_mode()
def evaluate(model, loader, device, score_thresh=SCORE_THRESH,
             label="model") -> dict:
    """Full evaluation loop. Returns a results dict."""
    model.eval()
    all_preds, all_targets = [], []
    frame_times = []

    # Infer dtype from model params (handles bfloat16 INT4 models)
    try:
        dtype = next(model.parameters()).dtype
    except StopIteration:
        dtype = torch.float32

    print(f"\n[{label}] Running inference on {len(loader.dataset)} images...")
    for imgs, targets in tqdm(loader, desc=label, ncols=80):
        # Cast image to model dtype and move to device
        imgs_dev = [img.to(device=device, dtype=dtype) for img in imgs]

        t0 = time.perf_counter()
        preds = model(imgs_dev)
        # Sync for accurate timing
        if device.type == "xpu":
            torch.xpu.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        frame_times.append(ms)

        all_preds.extend([{k: v.cpu() for k, v in p.items()} for p in preds])
        all_targets.extend(targets)

    # Per-class metrics at IOU=0.50
    results_50, results_75, results_5095 = {}, {}, {}
    class_names = CLASS_NAMES[1:]  # skip __background__

    for cls_idx, cls_name in enumerate(class_names, start=1):
        ap50, prec, rec, tp, fp, n_gt = _ap_at_iou(
            all_preds, all_targets, cls_idx, 0.50, score_thresh)
        ap75, *_ = _ap_at_iou(
            all_preds, all_targets, cls_idx, 0.75, score_thresh)

        # mAP@[50:95:5]
        aps_5095 = []
        for t in [i/100 for i in range(50, 100, 5)]:
            ap_t, *_ = _ap_at_iou(all_preds, all_targets, cls_idx, t, score_thresh)
            aps_5095.append(ap_t)
        ap5095 = sum(aps_5095) / len(aps_5095)

        f1 = 2 * prec * rec / (prec + rec + 1e-6)
        results_50[cls_name]   = {"ap": ap50, "precision": prec,
                                  "recall": rec, "f1": f1,
                                  "tp": tp, "fp": fp, "n_gt": n_gt}
        results_75[cls_name]   = {"ap": ap75}
        results_5095[cls_name] = {"ap": ap5095}

    # Macro averages (only over classes present in GT)
    def macro(d, key="ap"):
        vals = [v[key] for v in d.values() if v.get("n_gt", 1) > 0]
        return sum(vals) / len(vals) if vals else 0.0

    avg_ms  = sum(frame_times) / len(frame_times) if frame_times else 0
    fps     = 1000 / avg_ms if avg_ms else 0

    return {
        "label":       label,
        "per_class":   results_50,
        "mAP50":       macro(results_50),
        "mAP75":       macro(results_75),
        "mAP50_95":    macro(results_5095),
        "precision":   macro(results_50, "precision"),
        "recall":      macro(results_50, "recall"),
        "f1":          macro(results_50, "f1"),
        "avg_ms":      avg_ms,
        "fps":         fps,
        "n_images":    len(loader.dataset),
        "per_class_75":    results_75,
        "per_class_5095":  results_5095,
    }


# ======================================================================
# HTML REPORT GENERATOR
# ======================================================================

def _color(i):
    palette = ["#4f8ef7", "#f96a3a", "#2ec4b6", "#e83e8c",
               "#ffc107", "#6f42c1", "#20c997"]
    return palette[i % len(palette)]


def generate_html(results_list: list, size_map: dict, output_path: str):
    cls_names = CLASS_NAMES[1:]
    n = len(results_list)
    labels_js = json.dumps([r["label"] for r in results_list])

    # ── Summary table rows ──────────────────────────────────────────────
    rows = ""
    for r in results_list:
        size_mb = size_map.get(r["label"], "—")
        size_str = f"{size_mb:.1f} MB" if isinstance(size_mb, float) else size_mb
        rows += f"""
        <tr>
          <td><b>{r['label']}</b></td>
          <td>{size_str}</td>
          <td>{r['mAP50']:.4f}</td>
          <td>{r['mAP75']:.4f}</td>
          <td>{r['mAP50_95']:.4f}</td>
          <td>{r['precision']:.4f}</td>
          <td>{r['recall']:.4f}</td>
          <td>{r['f1']:.4f}</td>
          <td>{r['avg_ms']:.1f} ms</td>
          <td>{r['fps']:.1f}</td>
        </tr>"""

    # ── Per-class AP@50 table ────────────────────────────────────────────
    pc_header = "".join(f"<th>{r['label']}<br>AP@50</th>" for r in results_list)
    pc_rows = ""
    for cls in cls_names:
        cells = "".join(
            f"<td>{r['per_class'][cls]['ap']:.4f}</td>"
            for r in results_list
        )
        pc_rows += f"<tr><td><b>{cls}</b></td>{cells}</tr>"

    # ── Precision / Recall / F1 per class ───────────────────────────────
    prf_header = "".join(
        f"<th colspan='3'>{r['label']}</th>" for r in results_list)
    prf_subheader = "<th>P</th><th>R</th><th>F1</th>" * n
    prf_rows = ""
    for cls in cls_names:
        cells = "".join(
            f"<td>{r['per_class'][cls]['precision']:.3f}</td>"
            f"<td>{r['per_class'][cls]['recall']:.3f}</td>"
            f"<td>{r['per_class'][cls]['f1']:.3f}</td>"
            for r in results_list
        )
        prf_rows += f"<tr><td><b>{cls}</b></td>{cells}</tr>"

    # ── Chart data helpers ───────────────────────────────────────────────
    def bar_data(key, sub=None):
        """Return JS arrays for per-class bar charts."""
        datasets = []
        for i, r in enumerate(results_list):
            if sub:
                vals = [r[sub][c]["ap"] for c in cls_names]
            else:
                vals = [r["per_class"][c][key] for c in cls_names]
            datasets.append(
                f'{{"label":"{r["label"]}","backgroundColor":"{_color(i)}",'
                f'"data":{json.dumps([round(v, 4) for v in vals])}}}'
            )
        return "[" + ",".join(datasets) + "]"

    # mAP comparison (summary bar chart)
    map_vals = {
        "mAP@50":    [round(r["mAP50"], 4)    for r in results_list],
        "mAP@75":    [round(r["mAP75"], 4)    for r in results_list],
        "mAP@50:95": [round(r["mAP50_95"], 4) for r in results_list],
        "Precision": [round(r["precision"], 4) for r in results_list],
        "Recall":    [round(r["recall"], 4)    for r in results_list],
        "F1":        [round(r["f1"], 4)        for r in results_list],
    }
    map_datasets = []
    for j, (metric, vals) in enumerate(map_vals.items()):
        map_datasets.append(
            f'{{"label":"{metric}","backgroundColor":"{_color(j)}",'
            f'"data":{json.dumps(vals)}}}'
        )
    map_datasets_js = "[" + ",".join(map_datasets) + "]"

    # Speed comparison
    speed_data = json.dumps([round(r["avg_ms"], 2) for r in results_list])
    fps_data   = json.dumps([round(r["fps"], 1)    for r in results_list])
    speed_colors = json.dumps([_color(i) for i in range(n)])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Faster R-CNN Evaluation Report</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Segoe UI', system-ui, sans-serif;
    background: #0f1117;
    color: #e2e8f0;
    min-height: 100vh;
  }}
  .hero {{
    background: linear-gradient(135deg, #1a1f35 0%, #12172b 100%);
    border-bottom: 1px solid #2d3748;
    padding: 2.5rem 2rem 2rem;
    text-align: center;
  }}
  .hero h1 {{ font-size: 2rem; font-weight: 700; color: #fff; }}
  .hero p  {{ color: #94a3b8; margin-top: .5rem; font-size: .95rem; }}
  .hero .badge {{
    display: inline-block; background: #1e40af; color: #93c5fd;
    border-radius: 20px; padding: .2rem .85rem; font-size: .8rem;
    margin: .6rem .25rem 0;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; padding: 2rem 1.5rem; }}
  h2 {{
    font-size: 1.15rem; font-weight: 600; color: #e2e8f0;
    margin: 2.5rem 0 1rem;
    padding-bottom: .5rem;
    border-bottom: 1px solid #2d3748;
  }}
  .cards {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 1rem;
    margin-bottom: 1rem;
  }}
  .card {{
    background: #1a1f35;
    border: 1px solid #2d3748;
    border-radius: 10px;
    padding: 1.1rem 1rem;
    text-align: center;
  }}
  .card .val {{ font-size: 1.6rem; font-weight: 700; color: #60a5fa; }}
  .card .lbl {{ font-size: .78rem; color: #64748b; margin-top: .3rem; }}
  .card .tag {{ font-size: .72rem; color: #94a3b8; margin-top: .15rem; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: .875rem;
    background: #1a1f35;
    border-radius: 10px;
    overflow: hidden;
    margin-bottom: 1.5rem;
  }}
  th {{
    background: #1e293b;
    color: #94a3b8;
    font-weight: 600;
    padding: .65rem .9rem;
    text-align: left;
    border-bottom: 1px solid #2d3748;
  }}
  td {{
    padding: .6rem .9rem;
    border-bottom: 1px solid #1e293b;
    color: #cbd5e1;
  }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: #1e293b55; }}
  .chart-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 1.5rem;
    margin-bottom: 1.5rem;
  }}
  .chart-box {{
    background: #1a1f35;
    border: 1px solid #2d3748;
    border-radius: 10px;
    padding: 1.25rem;
  }}
  .chart-box h3 {{
    font-size: .9rem; font-weight: 600;
    color: #94a3b8; margin-bottom: 1rem;
    text-transform: uppercase; letter-spacing: .04em;
  }}
  canvas {{ max-height: 300px; }}
  .footer {{
    text-align: center; color: #475569;
    font-size: .8rem; padding: 2rem 0 3rem;
    border-top: 1px solid #1e293b; margin-top: 2rem;
  }}
</style>
</head>
<body>
<div class="hero">
  <h1>Faster R-CNN — Evaluation Report</h1>
  <p>ResNet-50 + FPN  ·  Traffic Violation Detection</p>
  {"".join(f'<span class="badge">{r["label"]}</span>' for r in results_list)}
  <p style="margin-top:.6rem">
    Classes: {" · ".join(cls_names)}
  </p>
</div>

<div class="container">

  <!-- ── Metric cards per model ──────────────────────────────── -->
  {"".join(f'''
  <h2>{r["label"]} — Summary</h2>
  <div class="cards">
    <div class="card"><div class="val">{r["mAP50"]:.3f}</div><div class="lbl">mAP@50</div></div>
    <div class="card"><div class="val">{r["mAP75"]:.3f}</div><div class="lbl">mAP@75</div></div>
    <div class="card"><div class="val">{r["mAP50_95"]:.3f}</div><div class="lbl">mAP@50:95</div></div>
    <div class="card"><div class="val">{r["precision"]:.3f}</div><div class="lbl">Precision</div></div>
    <div class="card"><div class="val">{r["recall"]:.3f}</div><div class="lbl">Recall</div></div>
    <div class="card"><div class="val">{r["f1"]:.3f}</div><div class="lbl">F1 Score</div></div>
    <div class="card"><div class="val">{r["avg_ms"]:.1f}ms</div><div class="lbl">Avg Latency</div><div class="tag">{r["fps"]:.1f} FPS</div></div>
    <div class="card"><div class="val">{size_map.get(r["label"], "—"):.1f}</div><div class="lbl">File size (MB)</div></div>
  </div>
  ''' for r in results_list)}

  <!-- ── Overall comparison table ────────────────────────────── -->
  <h2>Model Comparison</h2>
  <table>
    <thead><tr>
      <th>Model</th><th>Size</th>
      <th>mAP@50</th><th>mAP@75</th><th>mAP@50:95</th>
      <th>Precision</th><th>Recall</th><th>F1</th>
      <th>Latency</th><th>FPS</th>
    </tr></thead>
    <tbody>{rows}</tbody>
  </table>

  <!-- ── Per-class AP table ──────────────────────────────────── -->
  <h2>Per-Class AP@50</h2>
  <table>
    <thead><tr><th>Class</th>{pc_header}</tr></thead>
    <tbody>{pc_rows}</tbody>
  </table>

  <!-- ── Per-class P / R / F1 table ─────────────────────────── -->
  <h2>Per-Class Precision / Recall / F1 (score ≥ {SCORE_THRESH})</h2>
  <table>
    <thead>
      <tr><th rowspan="2">Class</th>{prf_header}</tr>
      <tr>{prf_subheader}</tr>
    </thead>
    <tbody>{prf_rows}</tbody>
  </table>

  <!-- ── Charts ─────────────────────────────────────────────── -->
  <h2>Visualizations</h2>
  <div class="chart-grid">

    <div class="chart-box">
      <h3>Summary Metrics by Model</h3>
      <canvas id="mapChart"></canvas>
    </div>

    <div class="chart-box">
      <h3>Per-Class AP@50</h3>
      <canvas id="apChart"></canvas>
    </div>

    <div class="chart-box">
      <h3>Per-Class Precision</h3>
      <canvas id="precChart"></canvas>
    </div>

    <div class="chart-box">
      <h3>Per-Class Recall</h3>
      <canvas id="recChart"></canvas>
    </div>

    <div class="chart-box">
      <h3>Per-Class F1 Score</h3>
      <canvas id="f1Chart"></canvas>
    </div>

    <div class="chart-box">
      <h3>Inference Latency (ms/image)</h3>
      <canvas id="speedChart"></canvas>
    </div>

  </div>

</div>

<div class="footer">
  Generated by evaluate.py  ·  {len(results_list)} model(s) evaluated
</div>

<script>
const LABELS = {labels_js};
const CLS    = {json.dumps(cls_names)};

const chartDefaults = {{
  responsive: true,
  plugins: {{
    legend: {{ labels: {{ color: "#cbd5e1", font: {{ size: 12 }} }} }},
    tooltip: {{ callbacks: {{ label: ctx => ` ${{ctx.dataset.label}}: ${{ctx.parsed.y ?? ctx.parsed}}` }} }}
  }},
  scales: {{
    x: {{ ticks: {{ color: "#94a3b8" }}, grid: {{ color: "#1e293b" }} }},
    y: {{ ticks: {{ color: "#94a3b8" }}, grid: {{ color: "#1e293b" }}, beginAtZero: true }}
  }}
}};

// 1. Summary metrics grouped bar
new Chart(document.getElementById("mapChart"), {{
  type: "bar",
  data: {{ labels: LABELS, datasets: {map_datasets_js} }},
  options: {{ ...chartDefaults,
    scales: {{ ...chartDefaults.scales, y: {{ ...chartDefaults.scales.y, max: 1 }} }}
  }}
}});

// 2. Per-class AP@50
new Chart(document.getElementById("apChart"), {{
  type: "bar",
  data: {{ labels: CLS, datasets: {bar_data("ap")} }},
  options: {{ ...chartDefaults,
    scales: {{ ...chartDefaults.scales, y: {{ ...chartDefaults.scales.y, max: 1 }} }}
  }}
}});

// 3. Per-class Precision
new Chart(document.getElementById("precChart"), {{
  type: "bar",
  data: {{ labels: CLS, datasets: {bar_data("precision")} }},
  options: {{ ...chartDefaults,
    scales: {{ ...chartDefaults.scales, y: {{ ...chartDefaults.scales.y, max: 1 }} }}
  }}
}});

// 4. Per-class Recall
new Chart(document.getElementById("recChart"), {{
  type: "bar",
  data: {{ labels: CLS, datasets: {bar_data("recall")} }},
  options: {{ ...chartDefaults,
    scales: {{ ...chartDefaults.scales, y: {{ ...chartDefaults.scales.y, max: 1 }} }}
  }}
}});

// 5. Per-class F1
new Chart(document.getElementById("f1Chart"), {{
  type: "bar",
  data: {{ labels: CLS, datasets: {bar_data("f1")} }},
  options: {{ ...chartDefaults,
    scales: {{ ...chartDefaults.scales, y: {{ ...chartDefaults.scales.y, max: 1 }} }}
  }}
}});

// 6. Speed
new Chart(document.getElementById("speedChart"), {{
  type: "bar",
  data: {{
    labels: LABELS,
    datasets: [{{
      label: "Latency (ms)",
      backgroundColor: {speed_colors},
      data: {speed_data}
    }}]
  }},
  options: {{ ...chartDefaults, plugins: {{ legend: {{ display: false }} }} }}
}});
</script>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nHTML report saved → {output_path}")


# ======================================================================
# MAIN
# ======================================================================

def main():
    global SCORE_THRESH
    parser = argparse.ArgumentParser(
        description="Evaluate FP32 / INT4 Faster R-CNN on a test set")
    parser.add_argument("--fp32",   default=FP32_WEIGHTS,
                        help="path to best.pt (FP32 weights)")
    parser.add_argument("--int4",   default=INT4_WEIGHTS,
                        help="path to best_int4.pt (INT4 weights)")
    parser.add_argument("--images", default=VAL_IMAGES,
                        help="test image directory")
    parser.add_argument("--labels", default=VAL_LABELS,
                        help="test label directory")
    parser.add_argument("--out",    default=OUTPUT_HTML,
                        help="output HTML path")
    parser.add_argument("--json",   default=OUTPUT_JSON,
                        help="output JSON path")
    parser.add_argument("--thresh", type=float, default=SCORE_THRESH,
                        help="confidence threshold (default 0.5)")
    parser.add_argument("--no-fp32", action="store_true",
                        help="skip FP32 evaluation")
    parser.add_argument("--no-int4", action="store_true",
                        help="skip INT4 evaluation")
    args = parser.parse_args()

    SCORE_THRESH = args.thresh

    loader   = build_val_loader(args.images, args.labels)
    results  = []
    size_map = {}

    # ── FP32 ──────────────────────────────────────────────────────────
    if not args.no_fp32 and os.path.exists(args.fp32):
        model_fp32, sz = load_fp32(args.fp32)
        r = evaluate(model_fp32, loader, DEVICE,
                     score_thresh=SCORE_THRESH, label="FP32")
        r["size_mb"] = sz
        results.append(r)
        size_map["FP32"] = sz
        del model_fp32
    elif not args.no_fp32:
        print(f"[WARN] FP32 weights not found at: {args.fp32} — skipping.")

    # ── INT4 ──────────────────────────────────────────────────────────
    if not args.no_int4 and os.path.exists(args.int4):
        model_int4, sz, _ = load_int4(args.int4)
        r = evaluate(model_int4, loader, DEVICE,
                     score_thresh=SCORE_THRESH, label="INT4")
        r["size_mb"] = sz
        results.append(r)
        size_map["INT4"] = sz
        del model_int4
    elif not args.no_int4:
        print(f"[WARN] INT4 weights not found at: {args.int4} — skipping.")

    if not results:
        print("\nNo models evaluated. Check your weight paths and re-run.")
        sys.exit(1)

    # ── Save JSON ─────────────────────────────────────────────────────
    with open(args.json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"JSON results saved → {args.json}")

    # ── Generate report ───────────────────────────────────────────────
    generate_html(results, size_map, args.out)

    # ── Console summary ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"{'Model':<10}  {'mAP50':>7}  {'mAP75':>7}  {'mAP50:95':>9}"
          f"  {'P':>6}  {'R':>6}  {'F1':>6}  {'ms':>6}  {'FPS':>6}")
    print("-" * 60)
    for r in results:
        print(f"{r['label']:<10}  {r['mAP50']:>7.4f}  {r['mAP75']:>7.4f}"
              f"  {r['mAP50_95']:>9.4f}  {r['precision']:>6.4f}"
              f"  {r['recall']:>6.4f}  {r['f1']:>6.4f}"
              f"  {r['avg_ms']:>6.1f}  {r['fps']:>6.1f}")
    print("=" * 60)


if __name__ == "__main__":
    main()