"""
compare_models.py — INT4 vs FP32 YOLOv8 Model Comparison
==========================================================
Measures and visualises all relevant metrics between the quantized INT4
model and the original FP32/BF16 model.

Edit the CONFIG section, then run:

    python compare_models.py

Outputs
-------
  • Console table with every metric
  • compare_report.png  — multi-panel matplotlib figure saved alongside this script

Metrics covered
---------------
  Model health     : parameter counts, file size, memory footprint (RAM + VRAM)
  Numerical        : weight distribution (KL divergence, cosine similarity,
                     L2 norm error) per matched layer
  Speed            : warm-up latency, mean/std/min/max inference latency over N runs,
                     throughput (images/s)
  Detection quality: mAP@50, mAP@50-95, precision, recall (on validation split)
  Compression      : size reduction %, effective bits per parameter
"""

from __future__ import annotations

import os
import gc
import time
import json
import warnings
import statistics
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Any

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless — no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from ultralytics import YOLO


# ======================================================================
# XPU patch — mirrors train.py so model.val() accepts "xpu"
# ======================================================================

def _patch_ultralytics_for_xpu():
    import importlib
    import ultralytics.utils.torch_utils as _tu
    import ultralytics.utils.checks as _checks
    import ultralytics.engine.trainer as _trainer

    _orig_select = _tu.select_device

    def _xpu_select_device(device="", batch=0, newline=False, verbose=True):
        if isinstance(device, str) and device.lower() == "xpu":
            if not torch.xpu.is_available():
                raise RuntimeError("Intel XPU requested but torch.xpu is not available.")
            return torch.device("xpu")
        return _orig_select(device, batch, newline, verbose)

    _tu.select_device = _xpu_select_device
    for _mod in (
        "ultralytics.engine.trainer",
        "ultralytics.engine.validator",
        "ultralytics.models.yolo.detect.train",
        "ultralytics.models.yolo.detect.val",
    ):
        try:
            importlib.import_module(_mod).select_device = _xpu_select_device
        except Exception:
            pass

    def _xpu_check_amp(model):
        return True

    _checks.check_amp = _xpu_check_amp
    _trainer.check_amp = _xpu_check_amp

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


if torch.xpu.is_available():
    _patch_ultralytics_for_xpu()

import warnings as _w
_w.filterwarnings(
    "ignore",
    message=".*User provided device_type of 'cuda', but CUDA is not available.*"
)


# ======================================================================
# CONFIG  ← set your paths here
# ======================================================================

FP32_WEIGHTS  = r"F:\traffic images\yolov8_stuff\models\best32bit.pt"   # e.g. r"F:\traffic images\yolov8_stuff\models\best32bit.pt"
INT4_WEIGHTS  = r"F:\traffic images\yolov8_stuff\models\best_int4.pt"   # e.g. r"F:\traffic images\yolov8_stuff\models\best_int4.pt"

# Dataset directories — set these directly, no YAML file needed
TRAIN_DIR     = r"F:\traffic images\master_traffic_violation_dataset\train\images"   # e.g. r"F:\traffic images\master_traffic_violation_dataset\train\images"
VAL_DIRS      = [r"F:\traffic images\master_traffic_violation_dataset\valid\images"]

# Dataset class info (must match your training setup)
NC            = 4
NAMES         = ["WithHelmet", "WithoutHelmet", "TripleRiding", "Plate"]

# Inference benchmark settings
IMG_SIZE      = 640
BATCH_SIZE    = 1
N_WARMUP      = 10    # discarded warm-up passes
N_RUNS        = 100   # timed inference runs

# Which device to benchmark on ("xpu" / "cpu" / "cuda")
DEVICE        = "xpu"

# INT4 quantization settings (must match save_int4.py / train.py)
GROUP_SIZE    = 32
MIN_FEATURES  = 16

# Skip validation (mAP) if dataset is unavailable / slow
RUN_VALIDATION = True

# Output report path
REPORT_PNG    = Path(__file__).with_name("compare_report.png")
REPORT_JSON   = Path(__file__).with_name("compare_report.json")

# ======================================================================


# ------------------------------------------------------------------
# Validation helpers
# ------------------------------------------------------------------

def _validate_config():
    missing = []
    if not FP32_WEIGHTS:
        missing.append("FP32_WEIGHTS")
    if not INT4_WEIGHTS:
        missing.append("INT4_WEIGHTS")
    if RUN_VALIDATION:
        filled = [d for d in VAL_DIRS if d.strip()]
        if not filled:
            missing.append("at least one non-empty entry in VAL_DIRS")
    if missing:
        raise ValueError(
            "Please fill in the CONFIG section.\n"
            f"Missing: {', '.join(missing)}"
        )
    for p in [FP32_WEIGHTS, INT4_WEIGHTS]:
        if p and not Path(p).exists():
            raise FileNotFoundError(f"Weights not found: {p}")
    for p in VAL_DIRS:
        if p.strip() and not Path(p).exists():
            raise FileNotFoundError(f"VAL_DIRS path not found: {p}")


# ------------------------------------------------------------------
# Model loading
# ------------------------------------------------------------------

def _get_device() -> torch.device:
    if DEVICE == "xpu":
        if not torch.xpu.is_available():
            warnings.warn("XPU not available, falling back to CPU.")
            return torch.device("cpu")
        return torch.device("xpu")
    if DEVICE == "cuda":
        if not torch.cuda.is_available():
            warnings.warn("CUDA not available, falling back to CPU.")
            return torch.device("cpu")
        return torch.device("cuda")
    return torch.device("cpu")


def load_fp32_model(weights: str, device: torch.device) -> nn.Module:
    """Load FP32/BF16 YOLOv8 model."""
    print(f"[FP32] Loading {weights} ...")
    model = YOLO(weights).model.eval()
    dtype = torch.bfloat16 if str(device) == "xpu" else torch.float32
    model = model.to(device=device, dtype=dtype)
    print(f"[FP32] Ready on {device} ({dtype})\n")
    return model


def load_int4_model(weights: str, device: torch.device) -> nn.Module:
    """Load pre-saved INT4 model checkpoint."""
    from quantization import fold_bn, quantize_int4

    print(f"[INT4] Loading {weights} ...")
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    src   = ckpt["source_weights"]
    gs    = ckpt.get("group_size",   GROUP_SIZE)
    mf    = ckpt.get("min_features", MIN_FEATURES)

    print(f"[INT4] Rebuilding architecture from {src} ...")
    model = YOLO(src).model.eval()
    model = fold_bn(model)
    model = quantize_int4(model, group_size=gs, min_features=mf)
    model.load_state_dict(ckpt["model_state_dict"])

    dtype = torch.bfloat16 if str(device) != "cpu" else torch.float32
    model = model.to(device=device, dtype=dtype)
    print(f"[INT4] Ready on {device} ({dtype})\n")
    return model


# ------------------------------------------------------------------
# Metric dataclasses
# ------------------------------------------------------------------

@dataclass
class ModelSizeMetrics:
    file_size_mb:   float = 0.0
    param_count:    int   = 0
    param_mb:       float = 0.0   # actual bytes used for parameters

@dataclass
class LatencyMetrics:
    warmup_ms:   float = 0.0
    mean_ms:     float = 0.0
    std_ms:      float = 0.0
    min_ms:      float = 0.0
    max_ms:      float = 0.0
    p50_ms:      float = 0.0
    p95_ms:      float = 0.0
    throughput:  float = 0.0   # images / second

@dataclass
class WeightNumericsMetrics:
    # Per-layer metrics are stored as lists; summary stats are scalars
    cosine_similarities:  list[float] = field(default_factory=list)
    l2_relative_errors:   list[float] = field(default_factory=list)
    kl_divergences:       list[float] = field(default_factory=list)
    snr_db:               list[float] = field(default_factory=list)
    layer_names:          list[str]   = field(default_factory=list)

    mean_cosine:   float = 0.0
    mean_l2_rel:   float = 0.0
    mean_kl:       float = 0.0
    mean_snr_db:   float = 0.0

@dataclass
class ValidationMetrics:
    map50:    float = 0.0
    map5095:  float = 0.0
    precision: float = 0.0
    recall:   float = 0.0

@dataclass
class ComparisonReport:
    fp32: dict[str, Any]   = field(default_factory=dict)
    int4: dict[str, Any]   = field(default_factory=dict)
    numerics: dict         = field(default_factory=dict)
    speedup:  float        = 0.0
    size_reduction_pct: float = 0.0
    map50_delta:  float    = 0.0
    map5095_delta: float   = 0.0


# ------------------------------------------------------------------
# Size metrics
# ------------------------------------------------------------------

def measure_size(weights_path: str, model: nn.Module) -> ModelSizeMetrics:
    file_mb  = Path(weights_path).stat().st_size / 1024 / 1024
    n_params = sum(p.numel() for p in model.parameters())
    param_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 / 1024
    return ModelSizeMetrics(
        file_size_mb=round(file_mb, 2),
        param_count=n_params,
        param_mb=round(param_mb, 2),
    )


# ------------------------------------------------------------------
# Latency benchmark
# ------------------------------------------------------------------

def _sync(device: torch.device):
    if str(device) == "xpu":
        torch.xpu.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


def benchmark_latency(model: nn.Module, device: torch.device,
                      label: str) -> LatencyMetrics:
    dtype  = next(model.parameters()).dtype
    dummy  = torch.randn(BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE,
                         device=device, dtype=dtype)
    times: list[float] = []

    print(f"[{label}] Warming up ({N_WARMUP} passes)...")
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(N_WARMUP):
            model(dummy)
    _sync(device)
    warmup_ms = (time.perf_counter() - t0) / N_WARMUP * 1000

    print(f"[{label}] Benchmarking ({N_RUNS} passes)...")
    with torch.no_grad():
        for _ in range(N_RUNS):
            _sync(device)
            t0 = time.perf_counter()
            model(dummy)
            _sync(device)
            times.append((time.perf_counter() - t0) * 1000)

    times_sorted = sorted(times)
    n = len(times_sorted)
    return LatencyMetrics(
        warmup_ms  = round(warmup_ms, 3),
        mean_ms    = round(statistics.mean(times), 3),
        std_ms     = round(statistics.stdev(times), 3),
        min_ms     = round(min(times), 3),
        max_ms     = round(max(times), 3),
        p50_ms     = round(times_sorted[n // 2], 3),
        p95_ms     = round(times_sorted[int(n * 0.95)], 3),
        throughput = round(1000 / statistics.mean(times) * BATCH_SIZE, 2),
    )


# ------------------------------------------------------------------
# Weight numerics comparison
# ------------------------------------------------------------------

def _collect_named_weights(model: nn.Module) -> dict[str, torch.Tensor]:
    """
    Collect all weight tensors from Conv2d / Linear layers (as float32 CPU).
    For INT4 layers, dequantize first.
    """
    weights: dict[str, torch.Tensor] = {}

    for name, module in model.named_modules():
        try:
            from quantization import Int4WeightOnlyLinear, Int4WeightOnlyConv2d
            if isinstance(module, (Int4WeightOnlyLinear, Int4WeightOnlyConv2d)):
                w = module.dequantize_weight().detach().cpu().float()
                weights[name] = w
                continue
        except ImportError:
            pass

        if isinstance(module, (nn.Linear, nn.Conv2d)):
            weights[name] = module.weight.detach().cpu().float()

    return weights


def _kl_divergence_histograms(a: torch.Tensor, b: torch.Tensor,
                               bins: int = 256) -> float:
    """KL(a || b) using histogram approximation."""
    lo = min(a.min().item(), b.min().item())
    hi = max(a.max().item(), b.max().item())
    if lo == hi:
        return 0.0
    edges = torch.linspace(lo, hi, bins + 1)
    pa = torch.histc(a.flatten().float(), bins=bins, min=lo, max=hi) + 1e-9
    pb = torch.histc(b.flatten().float(), bins=bins, min=lo, max=hi) + 1e-9
    pa = pa / pa.sum()
    pb = pb / pb.sum()
    return (pa * (pa / pb).log()).sum().item()


def compare_weights(fp32_model: nn.Module,
                    int4_model: nn.Module) -> WeightNumericsMetrics:
    print("\n[Numerics] Collecting weights from both models...")
    fp32_w = _collect_named_weights(fp32_model)
    int4_w = _collect_named_weights(int4_model)

    common = sorted(set(fp32_w) & set(int4_w))
    print(f"  {len(common)} matched layers (of {len(fp32_w)} FP32 / {len(int4_w)} INT4)")

    m = WeightNumericsMetrics()

    for name in common:
        w_ref = fp32_w[name].flatten()
        w_q   = int4_w[name].flatten()

        # Pad / crop to same length (can differ slightly due to group padding)
        min_len = min(len(w_ref), len(w_q))
        w_ref = w_ref[:min_len]
        w_q   = w_q[:min_len]

        # Cosine similarity
        cos = torch.nn.functional.cosine_similarity(
            w_ref.unsqueeze(0), w_q.unsqueeze(0)
        ).item()

        # Relative L2 error
        l2_err   = (w_ref - w_q).norm().item()
        l2_ref   = w_ref.norm().item()
        l2_rel   = l2_err / (l2_ref + 1e-9)

        # KL divergence
        kl = _kl_divergence_histograms(w_ref, w_q)

        # SNR in dB
        signal_power = w_ref.pow(2).mean().item()
        noise_power  = (w_ref - w_q).pow(2).mean().item()
        snr = 10 * np.log10((signal_power + 1e-30) / (noise_power + 1e-30))

        m.layer_names.append(name)
        m.cosine_similarities.append(round(cos, 6))
        m.l2_relative_errors.append(round(l2_rel, 6))
        m.kl_divergences.append(round(kl, 6))
        m.snr_db.append(round(float(snr), 3))

    m.mean_cosine  = round(float(np.mean(m.cosine_similarities)), 6)
    m.mean_l2_rel  = round(float(np.mean(m.l2_relative_errors)), 6)
    m.mean_kl      = round(float(np.mean(m.kl_divergences)), 6)
    m.mean_snr_db  = round(float(np.mean(m.snr_db)), 3)
    return m


# ------------------------------------------------------------------
# Validation (mAP)
# ------------------------------------------------------------------

def _build_val_yaml() -> str:
    """
    Build a temporary YAML from the CONFIG variables and return its path.
    The caller is responsible for deleting it after use.
    """
    import yaml
    import tempfile

    val_paths = [d.replace("\\", "/") for d in VAL_DIRS if d.strip()]

    cfg = {
        "train": TRAIN_DIR.replace("\\", "/"),
        "val":   val_paths if len(val_paths) > 1 else val_paths[0],
        "nc":    NC,
        "names": NAMES,
    }

    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    )
    yaml.dump(cfg, tmp, default_flow_style=False, allow_unicode=True)
    tmp.close()
    return tmp.name


def _is_int4_checkpoint(weights: str) -> bool:
    """Return True if the file is our custom INT4 checkpoint (not a standard YOLO .pt)."""
    try:
        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        return isinstance(ckpt, dict) and "model_state_dict" in ckpt
    except Exception:
        return False


def _load_yolo_with_int4(weights: str) -> YOLO:
    """
    Build a YOLO object from the source weights stored inside the INT4 checkpoint,
    then hot-swap its model with the INT4 state dict so .val() works normally.
    """
    from quantization import fold_bn, quantize_int4

    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    src_weights  = ckpt["source_weights"]
    group_size   = ckpt.get("group_size",   GROUP_SIZE)
    min_features = ckpt.get("min_features", MIN_FEATURES)

    print(f"  [INT4 val] Rebuilding from {src_weights}")
    yolo = YOLO(src_weights)
    yolo.model = fold_bn(yolo.model.eval())
    yolo.model = quantize_int4(yolo.model, group_size=group_size,
                               min_features=min_features)
    
    # Load state dict
    yolo.model.load_state_dict(ckpt["model_state_dict"])
    
    # Move to XPU with BF16 - this should convert all floating point tensors
    device = _get_device()
    yolo.model = yolo.model.to(device=device, dtype=torch.bfloat16)
    
    # CRITICAL: Patch the model's forward to ensure dtype consistency
    # Wrap all Conv2d layers to cast bias on-the-fly
    def patch_conv2d_forward(module):
        if isinstance(module, nn.Conv2d):
            original_forward = module.forward
            def forward_with_dtype_fix(x):
                # Ensure bias matches input dtype
                if module.bias is not None and module.bias.dtype != x.dtype:
                    module.bias.data = module.bias.data.to(x.dtype)
                return original_forward(x)
            module.forward = forward_with_dtype_fix
        
        for child in module.children():
            patch_conv2d_forward(child)
    
    patch_conv2d_forward(yolo.model)
    
    yolo.model = yolo.model.eval()
    print(f"  [INT4 val] Model ready on {device} (BF16, with dtype patching)")
    return yolo


def run_validation(weights: str, label: str) -> ValidationMetrics:
    """Use Ultralytics YOLO.val() to compute mAP using the directories set in CONFIG."""
    filled = [d for d in VAL_DIRS if d.strip()]
    dirs_desc = ", ".join(Path(d).name for d in filled)
    print(f"\n[Val/{label}] Running validation on: {dirs_desc} ...")

    yaml_path = _build_val_yaml()
    try:
        if _is_int4_checkpoint(weights):
            model = _load_yolo_with_int4(weights)
        else:
            model = YOLO(weights)
        
        # Prevent Ultralytics from trying to fuse the model during validation
        # The INT4 model is already optimized and fusion would break it
        if hasattr(model.model, 'fuse'):
            original_fuse = model.model.fuse
            model.model.fuse = lambda *args, **kwargs: model.model  # No-op
        
        results = model.val(
            data=yaml_path,
            imgsz=IMG_SIZE,
            batch=BATCH_SIZE,
            device=DEVICE,
            verbose=False,
            plots=False,
            save=False,
        )
        
        # Restore original fuse method
        if hasattr(model.model, 'fuse'):
            model.model.fuse = original_fuse
    finally:
        try:
            Path(yaml_path).unlink()
        except Exception:
            pass

    box = results.box
    return ValidationMetrics(
        map50    = round(float(box.map50), 4),
        map5095  = round(float(box.map),   4),
        precision= round(float(box.mp),    4),
        recall   = round(float(box.mr),    4),
    )


# ------------------------------------------------------------------
# Memory helpers
# ------------------------------------------------------------------

def get_process_ram_mb() -> float:
    """Current process RSS in MB (cross-platform)."""
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024
    except ImportError:
        return 0.0


def get_xpu_vram_mb() -> float:
    try:
        return torch.xpu.memory_allocated() / 1024 / 1024
    except Exception:
        return 0.0


# ------------------------------------------------------------------
# Visualisation
# ------------------------------------------------------------------

COLORS = {"fp32": "#4C72B0", "int4": "#DD8452"}
LABEL  = {"fp32": "FP32/BF16 (original)", "int4": "INT4 (quantized)"}


def make_report_figure(report: ComparisonReport,
                        numerics: WeightNumericsMetrics) -> plt.Figure:
    fig = plt.figure(figsize=(22, 26), facecolor="#0f1117")
    gs  = gridspec.GridSpec(
        4, 3,
        figure=fig,
        hspace=0.50,
        wspace=0.35,
        top=0.93, bottom=0.04,
        left=0.06, right=0.97,
    )

    style = dict(color="white")
    ax_kw = dict(facecolor="#1c1f26")

    def _ax(row, col, colspan=1):
        if colspan == 3:
            return fig.add_subplot(gs[row, :])
        return fig.add_subplot(gs[row, col])

    def _style_ax(ax, title="", xlabel="", ylabel=""):
        ax.set_facecolor("#1c1f26")
        ax.tick_params(colors="white", labelsize=8)
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#555")
        if title:  ax.set_title(title, fontsize=10, pad=6)
        if xlabel: ax.set_xlabel(xlabel, fontsize=8)
        if ylabel: ax.set_ylabel(ylabel, fontsize=8)

    fp32 = report.fp32
    int4 = report.int4

    # ── Row 0, col 0: File size & param size bar chart ──────────────────
    ax = _ax(0, 0)
    categories = ["File size (MB)", "Param memory (MB)"]
    v_fp32 = [fp32["size"]["file_size_mb"], fp32["size"]["param_mb"]]
    v_int4 = [int4["size"]["file_size_mb"], int4["size"]["param_mb"]]
    x = np.arange(len(categories))
    w = 0.35
    ax.bar(x - w/2, v_fp32, w, color=COLORS["fp32"], label=LABEL["fp32"])
    ax.bar(x + w/2, v_int4, w, color=COLORS["int4"], label=LABEL["int4"])
    ax.set_xticks(x); ax.set_xticklabels(categories, fontsize=8, color="white")
    ax.legend(fontsize=7, labelcolor="white", facecolor="#1c1f26",
              edgecolor="#555")
    for bar in ax.patches:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{bar.get_height():.1f}", ha="center", va="bottom",
                color="white", fontsize=7)
    _style_ax(ax, "Model Size", "", "MB")

    # ── Row 0, col 1: Latency bar chart (mean ± std) ────────────────────
    ax = _ax(0, 1)
    lat_fp32 = fp32["latency"]
    lat_int4 = int4["latency"]
    metrics_lat = ["mean_ms", "p50_ms", "p95_ms"]
    labels_lat  = ["Mean", "P50", "P95"]
    v_fp32_l = [lat_fp32[m] for m in metrics_lat]
    v_int4_l = [lat_int4[m] for m in metrics_lat]
    x = np.arange(len(labels_lat))
    ax.bar(x - w/2, v_fp32_l, w, color=COLORS["fp32"],
           yerr=[0, 0, lat_fp32["std_ms"]], capsize=4,
           error_kw=dict(ecolor="white", elinewidth=1))
    ax.bar(x + w/2, v_int4_l, w, color=COLORS["int4"],
           yerr=[0, 0, lat_int4["std_ms"]], capsize=4,
           error_kw=dict(ecolor="white", elinewidth=1))
    ax.set_xticks(x); ax.set_xticklabels(labels_lat, color="white", fontsize=8)
    for bar in ax.patches:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f"{bar.get_height():.1f}", ha="center", va="bottom",
                color="white", fontsize=6.5)
    _style_ax(ax, "Inference Latency", "", "ms (lower = better)")

    # ── Row 0, col 2: Throughput + speedup ──────────────────────────────
    ax = _ax(0, 2)
    thrpt = [fp32["latency"]["throughput"], int4["latency"]["throughput"]]
    bars = ax.bar(["FP32/BF16", "INT4"], thrpt,
                  color=[COLORS["fp32"], COLORS["int4"]], width=0.4)
    for bar, v in zip(bars, thrpt):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{v:.1f}", ha="center", va="bottom", color="white", fontsize=9)
    ax.text(0.5, 0.94, f"Speedup: {report.speedup:.2f}×",
            transform=ax.transAxes, ha="center", color="#FFD700",
            fontsize=10, fontweight="bold")
    _style_ax(ax, "Throughput", "Model", "Images / second")

    # ── Row 1, col 0: mAP comparison ────────────────────────────────────
    ax = _ax(1, 0)
    if "val" in fp32 and "val" in int4:
        map_labels = ["mAP@50", "mAP@50-95", "Precision", "Recall"]
        map_fp32   = [fp32["val"]["map50"], fp32["val"]["map5095"],
                      fp32["val"]["precision"], fp32["val"]["recall"]]
        map_int4   = [int4["val"]["map50"], int4["val"]["map5095"],
                      int4["val"]["precision"], int4["val"]["recall"]]
        x = np.arange(len(map_labels))
        ax.bar(x - w/2, map_fp32, w, color=COLORS["fp32"])
        ax.bar(x + w/2, map_int4, w, color=COLORS["int4"])
        ax.set_xticks(x)
        ax.set_xticklabels(map_labels, fontsize=7.5, color="white", rotation=10)
        ax.set_ylim(0, 1.05)
        for bar in ax.patches:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}", ha="center", va="bottom",
                    color="white", fontsize=6.5)
    else:
        ax.text(0.5, 0.5, "Validation skipped\n(RUN_VALIDATION=False)",
                ha="center", va="center", color="#aaa", fontsize=9,
                transform=ax.transAxes)
    _style_ax(ax, "Detection Metrics (val set)")

    # ── Row 1, col 1: mAP delta bar ─────────────────────────────────────
    ax = _ax(1, 1)
    if "val" in fp32 and "val" in int4:
        deltas = {
            "mAP@50"  : report.map50_delta,
            "mAP@50-95": report.map5095_delta,
            "Precision": int4["val"]["precision"] - fp32["val"]["precision"],
            "Recall"   : int4["val"]["recall"]    - fp32["val"]["recall"],
        }
        dc = ["#22c55e" if v >= 0 else "#ef4444" for v in deltas.values()]
        ax.bar(list(deltas.keys()), list(deltas.values()), color=dc, width=0.5)
        ax.axhline(0, color="white", linewidth=0.8)
        ax.set_xticklabels(list(deltas.keys()), color="white",
                           fontsize=7.5, rotation=10)
        for k, v in zip(deltas.keys(), deltas.values()):
            ax.text(list(deltas.keys()).index(k), v + (0.001 if v >= 0 else -0.004),
                    f"{v:+.4f}", ha="center",
                    va="bottom" if v >= 0 else "top",
                    color="white", fontsize=7)
    else:
        ax.text(0.5, 0.5, "Validation skipped",
                ha="center", va="center", color="#aaa", fontsize=9,
                transform=ax.transAxes)
    _style_ax(ax, "INT4 − FP32 Metric Delta", "", "Δ (positive = INT4 better)")

    # ── Row 1, col 2: Size reduction pie ────────────────────────────────
    ax = _ax(1, 2)
    kept  = 100 - report.size_reduction_pct
    saved = report.size_reduction_pct
    wedge_colors = [COLORS["int4"], "#2a2d35"]
    wedges, texts, autotexts = ax.pie(
        [saved, kept],
        labels=["Saved", "Remaining"],
        autopct="%1.1f%%",
        colors=wedge_colors,
        startangle=90,
        textprops={"color": "white", "fontsize": 9},
    )
    for at in autotexts:
        at.set_color("white")
        at.set_fontsize(9)
    ax.set_title("File Size Reduction", color="white", fontsize=10, pad=6)

    # ── Row 2, col 0: Cosine similarity per layer ────────────────────────
    ax = _ax(2, 0)
    if numerics.cosine_similarities:
        cos_vals = numerics.cosine_similarities
        ax.plot(cos_vals, color=COLORS["int4"], linewidth=0.8, alpha=0.7)
        ax.axhline(numerics.mean_cosine, color="#FFD700", linewidth=1,
                   linestyle="--", label=f"Mean {numerics.mean_cosine:.4f}")
        ax.set_ylim(max(0, min(cos_vals) - 0.02), 1.01)
        ax.legend(fontsize=7, labelcolor="white", facecolor="#1c1f26",
                  edgecolor="#555")
    _style_ax(ax, "Cosine Similarity (per layer)", "Layer index", "Cosine similarity")

    # ── Row 2, col 1: Relative L2 error per layer ────────────────────────
    ax = _ax(2, 1)
    if numerics.l2_relative_errors:
        ax.plot(numerics.l2_relative_errors, color="#e74c3c",
                linewidth=0.8, alpha=0.7)
        ax.axhline(numerics.mean_l2_rel, color="#FFD700", linewidth=1,
                   linestyle="--", label=f"Mean {numerics.mean_l2_rel:.4f}")
        ax.legend(fontsize=7, labelcolor="white", facecolor="#1c1f26",
                  edgecolor="#555")
    _style_ax(ax, "Relative L2 Error (per layer)", "Layer index",
              "‖w_fp32 − w_int4‖ / ‖w_fp32‖")

    # ── Row 2, col 2: SNR (dB) per layer ─────────────────────────────────
    ax = _ax(2, 2)
    if numerics.snr_db:
        ax.plot(numerics.snr_db, color="#2ecc71", linewidth=0.8, alpha=0.7)
        ax.axhline(numerics.mean_snr_db, color="#FFD700", linewidth=1,
                   linestyle="--", label=f"Mean {numerics.mean_snr_db:.1f} dB")
        ax.legend(fontsize=7, labelcolor="white", facecolor="#1c1f26",
                  edgecolor="#555")
    _style_ax(ax, "Quantisation SNR (per layer)", "Layer index", "SNR (dB)")

    # ── Row 3, col 0-1: Weight distribution overlay ──────────────────────
    ax = fig.add_subplot(gs[3, :2])
    if numerics.layer_names:
        # Pick the layer with the lowest cosine similarity (most affected)
        worst_idx = int(np.argmin(numerics.cosine_similarities))
        worst_name = numerics.layer_names[worst_idx]
        print(f"[Viz] Weight distribution: layer '{worst_name}' "
              f"(lowest cosine={numerics.cosine_similarities[worst_idx]:.4f})")
        # Reload weights for this specific layer
        fp32_ws = _collect_named_weights(_fp32_ref)
        int4_ws = _collect_named_weights(_int4_ref)
        if worst_name in fp32_ws and worst_name in int4_ws:
            wf = fp32_ws[worst_name].flatten().numpy()
            wi = int4_ws[worst_name].flatten().numpy()
            bins = min(200, max(50, len(wf) // 100))
            lo = min(wf.min(), wi.min())
            hi = max(wf.max(), wi.max())
            ax.hist(wf, bins=bins, range=(lo, hi), color=COLORS["fp32"],
                    alpha=0.6, label=LABEL["fp32"], density=True)
            ax.hist(wi, bins=bins, range=(lo, hi), color=COLORS["int4"],
                    alpha=0.6, label=LABEL["int4"], density=True)
            ax.legend(fontsize=8, labelcolor="white", facecolor="#1c1f26",
                      edgecolor="#555")
            ax.set_title(
                f"Weight Distribution — layer '{worst_name}' "
                f"(worst cosine={numerics.cosine_similarities[worst_idx]:.4f})",
                color="white", fontsize=9, pad=6
            )
    _style_ax(ax, xlabel="Weight value", ylabel="Density")

    # ── Row 3, col 2: KL divergence per layer ────────────────────────────
    ax = _ax(3, 2)
    if numerics.kl_divergences:
        ax.plot(numerics.kl_divergences, color="#9b59b6",
                linewidth=0.8, alpha=0.7)
        ax.axhline(numerics.mean_kl, color="#FFD700", linewidth=1,
                   linestyle="--", label=f"Mean {numerics.mean_kl:.4f}")
        ax.legend(fontsize=7, labelcolor="white", facecolor="#1c1f26",
                  edgecolor="#555")
    _style_ax(ax, "KL Divergence (per layer)", "Layer index", "KL(FP32‖INT4)")

    # ── Super-title ───────────────────────────────────────────────────────
    fig.suptitle(
        "YOLOv8 Model Comparison  ·  FP32/BF16  vs  INT4",
        color="white", fontsize=14, fontweight="bold", y=0.97,
    )

    return fig


# ------------------------------------------------------------------
# Console report
# ------------------------------------------------------------------

_SEP = "─" * 68

def _section(title: str):
    print(f"\n{_SEP}")
    print(f"  {title}")
    print(_SEP)

def _row(label: str, fp32_val, int4_val, unit: str = "", delta_fn=None):
    delta = ""
    if delta_fn is not None:
        try:
            d = delta_fn(fp32_val, int4_val)
            delta = f"  ({d})"
        except Exception:
            pass
    print(f"  {label:<28} {str(fp32_val):>12}   {str(int4_val):>12}{unit}{delta}")

def print_console_report(report: ComparisonReport, numerics: WeightNumericsMetrics):
    fp32 = report.fp32
    int4 = report.int4

    _section("SIZE")
    print(f"  {'Metric':<28} {'FP32/BF16':>12}   {'INT4':>12}")
    print(f"  {'':-<54}")
    _row("File size",
         f"{fp32['size']['file_size_mb']:.2f} MB",
         f"{int4['size']['file_size_mb']:.2f} MB",
         f"   → {report.size_reduction_pct:.1f}% reduction")
    _row("Parameter count",
         f"{fp32['size']['param_count']:,}",
         f"{int4['size']['param_count']:,}")
    _row("Param memory (live)",
         f"{fp32['size']['param_mb']:.2f} MB",
         f"{int4['size']['param_mb']:.2f} MB")

    _section("LATENCY  (device=" + DEVICE + f", batch={BATCH_SIZE}, img={IMG_SIZE})")
    print(f"  {'Metric':<28} {'FP32/BF16':>12}   {'INT4':>12}")
    print(f"  {'':-<54}")
    lat_f, lat_i = fp32["latency"], int4["latency"]
    for key, lbl in [("mean_ms","Mean"), ("std_ms","Std"), ("min_ms","Min"),
                     ("p50_ms","P50"), ("p95_ms","P95"), ("max_ms","Max")]:
        _row(lbl + " latency", f"{lat_f[key]:.3f} ms", f"{lat_i[key]:.3f} ms")
    _row("Throughput",
         f"{lat_f['throughput']:.2f} img/s",
         f"{lat_i['throughput']:.2f} img/s",
         f"   → {report.speedup:.2f}× speedup")

    _section("WEIGHT NUMERICS  (across matched layers)")
    print(f"  Matched layers : {len(numerics.layer_names)}")
    print(f"  {'Metric':<28} {'Mean':>12}   {'Min':>12}   {'Max':>12}")
    print(f"  {'':-<60}")
    for vals, lbl in [
        (numerics.cosine_similarities, "Cosine similarity"),
        (numerics.l2_relative_errors,  "Relative L2 error"),
        (numerics.kl_divergences,      "KL divergence"),
        (numerics.snr_db,              "SNR (dB)"),
    ]:
        if vals:
            print(f"  {lbl:<28} {np.mean(vals):>12.4f}"
                  f"   {np.min(vals):>12.4f}   {np.max(vals):>12.4f}")

    if "val" in fp32 and "val" in int4:
        _section("DETECTION METRICS  (validation set)")
        print(f"  {'Metric':<28} {'FP32/BF16':>12}   {'INT4':>12}   {'Δ':>10}")
        print(f"  {'':-<66}")
        for key, lbl in [("map50","mAP@50"), ("map5095","mAP@50-95"),
                          ("precision","Precision"), ("recall","Recall")]:
            fv = fp32["val"][key]; iv = int4["val"][key]
            print(f"  {lbl:<28} {fv:>12.4f}   {iv:>12.4f}"
                  f"   {(iv-fv):>+10.4f}")

    print(f"\n{_SEP}")
    print(f"  Speedup          : {report.speedup:.2f}×")
    print(f"  Size reduction   : {report.size_reduction_pct:.1f}%")
    if "val" in fp32 and "val" in int4:
        print(f"  mAP@50 delta     : {report.map50_delta:+.4f}")
        print(f"  mAP@50-95 delta  : {report.map5095_delta:+.4f}")
    print(_SEP)


# ------------------------------------------------------------------
# Global model references (needed inside figure callback)
# ------------------------------------------------------------------
_fp32_ref: nn.Module = None
_int4_ref: nn.Module = None


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    global _fp32_ref, _int4_ref

    _validate_config()
    device = _get_device()
    print(f"\nDevice : {device}")
    print(f"FP32   : {FP32_WEIGHTS}")
    print(f"INT4   : {INT4_WEIGHTS}\n")

    # ── Load models ──────────────────────────────────────────────────
    fp32_model = load_fp32_model(FP32_WEIGHTS, device)
    int4_model = load_int4_model(INT4_WEIGHTS, device)
    _fp32_ref = fp32_model
    _int4_ref = int4_model

    # ── Size metrics ─────────────────────────────────────────────────
    print("[Size] Measuring ...")
    fp32_size = measure_size(FP32_WEIGHTS, fp32_model)
    int4_size = measure_size(INT4_WEIGHTS, int4_model)

    size_reduction = (
        (fp32_size.file_size_mb - int4_size.file_size_mb)
        / fp32_size.file_size_mb * 100
    )

    # ── Latency benchmarks ───────────────────────────────────────────
    print("\n[Latency] Benchmarking FP32 model ...")
    fp32_lat = benchmark_latency(fp32_model, device, "FP32")
    print("\n[Latency] Benchmarking INT4 model ...")
    int4_lat = benchmark_latency(int4_model, device, "INT4")
    speedup  = fp32_lat.mean_ms / int4_lat.mean_ms

    # ── Weight numerics ──────────────────────────────────────────────
    numerics = compare_weights(fp32_model, int4_model)

    # ── Free GPU memory before validation ────────────────────────────
    del fp32_model, int4_model
    gc.collect()
    try:
        torch.xpu.empty_cache()
    except Exception:
        pass

    # ── Validation ───────────────────────────────────────────────────
    fp32_val = int4_val = None
    if RUN_VALIDATION:
        fp32_val = run_validation(FP32_WEIGHTS, "FP32")
        int4_val = run_validation(INT4_WEIGHTS, "INT4")

    # ── Assemble report ──────────────────────────────────────────────
    report = ComparisonReport(
        fp32={
            "size":    asdict(fp32_size),
            "latency": asdict(fp32_lat),
            **({"val": asdict(fp32_val)} if fp32_val else {}),
        },
        int4={
            "size":    asdict(int4_size),
            "latency": asdict(int4_lat),
            **({"val": asdict(int4_val)} if int4_val else {}),
        },
        numerics=dict(
            mean_cosine  = numerics.mean_cosine,
            mean_l2_rel  = numerics.mean_l2_rel,
            mean_kl      = numerics.mean_kl,
            mean_snr_db  = numerics.mean_snr_db,
            matched_layers = len(numerics.layer_names),
        ),
        speedup=round(speedup, 3),
        size_reduction_pct=round(size_reduction, 2),
        map50_delta=(
            round(int4_val.map50 - fp32_val.map50, 4)
            if fp32_val and int4_val else 0.0
        ),
        map5095_delta=(
            round(int4_val.map5095 - fp32_val.map5095, 4)
            if fp32_val and int4_val else 0.0
        ),
    )

    # ── Console output ───────────────────────────────────────────────
    print_console_report(report, numerics)

    # ── Reload models on CPU for the weight-distribution plot ────────
    # (GPU refs were deleted above to free VRAM before validation)
    _fp32_ref = load_fp32_model(FP32_WEIGHTS, torch.device("cpu"))
    _int4_ref = load_int4_model(INT4_WEIGHTS, torch.device("cpu"))

    # ── Save JSON ────────────────────────────────────────────────────
    json_out = asdict(report)
    # Add per-layer data for downstream use
    json_out["per_layer"] = {
        "names"            : numerics.layer_names,
        "cosine_similarity": numerics.cosine_similarities,
        "l2_relative_error": numerics.l2_relative_errors,
        "kl_divergence"    : numerics.kl_divergences,
        "snr_db"           : numerics.snr_db,
    }
    with open(REPORT_JSON, "w") as f:
        json.dump(json_out, f, indent=2)
    print(f"\n[JSON] Saved → {REPORT_JSON}")

    # ── Plot ─────────────────────────────────────────────────────────
    print("[Plot] Generating figure ...")
    fig = make_report_figure(report, numerics)
    fig.savefig(REPORT_PNG, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Plot] Saved → {REPORT_PNG}")
    print("\nDone.")


if __name__ == "__main__":
    main()