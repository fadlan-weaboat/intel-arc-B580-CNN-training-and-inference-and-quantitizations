import torch
import torch.nn as nn
from ultralytics import YOLO
import os

"""loading data"""

project_dirs = [
    'F:\\traffic images\\master_traffic_violation_dataset\\test\\images',
    'F:\\traffic images\\master_traffic_violation_dataset\\test\\labels',
    'F:\\traffic images\\master_traffic_violation_dataset\\train\\images',
    'F:\\traffic images\\master_traffic_violation_dataset\\train\\labels',
    'F:\\traffic images\\master_traffic_violation_dataset\\models'
]

for d in project_dirs:
    os.makedirs(d, exist_ok=True)

yaml_content = f"""
train: {os.getcwd()}/datasets/traffic_project/train/images
val: {os.getcwd()}/datasets/traffic_project/val/images

nc: 4
names: ['WithHelmet', 'WithoutHelmet', 'TripleRiding', 'Plate']
"""

with open('traffic_data.yaml', 'w') as f:
    f.write(yaml_content)

print("Environment ready! Directory structure created and traffic_data.yaml generated.")

"""
YOLOv8 INT4 weight-only quantization for Intel XPU (PyTorch)"""

class Int4WeightOnlyLinear(nn.Module):
    """
    Drop-in nn.Linear replacement with INT4 weight-only quantization.

    Weights are packed as UINT4 (2-per-byte) and dequantized to BF16 on the
    fly during the forward pass. Pure PyTorch ops — no CUDA, no Triton, no IPEX.

    Quantization scheme: symmetric per-group absmax
      - signed INT4 range [-8, 7], stored as UINT4 [0, 15] with a +8 offset
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        group_size: int = 32,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.group_size   = group_size
        self.dtype        = dtype

        padded_in  = self._padded(in_features, group_size)
        num_groups = padded_in // group_size

        self.register_buffer("weight_packed",
            torch.zeros(out_features, padded_in // 2, dtype=torch.uint8))
        self.register_buffer("scales",
            torch.ones(out_features, num_groups, dtype=dtype))
        self.register_buffer("bias_buf",
            torch.zeros(out_features, dtype=dtype) if bias else None)

    @staticmethod
    def _padded(n: int, group_size: int) -> int:
        return ((n + group_size - 1) // group_size) * group_size

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        group_size: int = 32,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Int4WeightOnlyLinear":
        out_f, in_f = linear.weight.shape
        layer = cls(in_f, out_f, linear.bias is not None, group_size, dtype)
        layer.weight_packed, layer.scales = cls._quantize(
            linear.weight.detach().to(dtype), group_size
        )
        if linear.bias is not None:
            layer.bias_buf = linear.bias.detach().to(dtype)
        return layer

    @staticmethod
    def _quantize(
        weight: torch.Tensor,
        group_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out_f, in_f = weight.shape
        padded_in   = Int4WeightOnlyLinear._padded(in_f, group_size)

        if padded_in != in_f:
            weight = torch.nn.functional.pad(weight, (0, padded_in - in_f))

        num_groups = padded_in // group_size
        w_grouped  = weight.reshape(out_f, num_groups, group_size)
        scales     = w_grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
        w_uint4    = (w_grouped / scales).round().clamp(-8, 7).add(8).to(torch.uint8)
        w_flat     = w_uint4.reshape(out_f, padded_in)
        packed     = w_flat[:, 0::2] | (w_flat[:, 1::2] << 4)

        return packed, scales.squeeze(-1).to(weight.dtype)

    def dequantize_weight(self) -> torch.Tensor:
        packed  = self.weight_packed
        low     = (packed & 0xF).to(self.dtype)
        high    = ((packed >> 4) & 0xF).to(self.dtype)
        w_uint4 = torch.stack([low, high], dim=-1).reshape(self.out_features, -1)

        padded_in  = w_uint4.shape[1]
        num_groups = padded_in // self.group_size
        w_int4     = w_uint4 - 8.0
        w_grouped  = w_int4.reshape(self.out_features, num_groups, self.group_size)
        w_dequant  = (w_grouped * self.scales.unsqueeze(-1)).reshape(self.out_features, padded_in)

        return w_dequant[:, : self.in_features]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(
            x.to(self.dtype), self.dequantize_weight(), self.bias_buf
        )

    def extra_repr(self) -> str:
        return (f"in={self.in_features}, out={self.out_features}, "
                f"group_size={self.group_size}, dtype={self.dtype}")


class Int4WeightOnlyConv2d(nn.Module):
    """
    Drop-in nn.Conv2d replacement with INT4 weight-only quantization.

    The 4-D weight [out_ch, in_ch/groups, kH, kW] is flattened to 2-D for
    quantization, then reshaped back to 4-D on every forward pass.
    All conv hyperparameters are preserved.
    """

    def __init__(
        self,
        conv: nn.Conv2d,
        group_size: int = 32,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.dtype        = dtype
        self.group_size   = group_size
        self.weight_shape = conv.weight.shape

        self.in_channels  = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size  = conv.kernel_size
        self.stride       = conv.stride
        self.padding      = conv.padding
        self.dilation     = conv.dilation
        self.groups       = conv.groups

        w2d    = conv.weight.detach().to(dtype).reshape(self.out_channels, -1)
        packed, scales = Int4WeightOnlyLinear._quantize(w2d, group_size)

        self.register_buffer("weight_packed", packed)
        self.register_buffer("scales", scales)

        if conv.bias is not None:
            self.register_buffer("bias_buf", conv.bias.detach().to(dtype))
        else:
            self.bias_buf = None

    def dequantize_weight(self) -> torch.Tensor:
        packed  = self.weight_packed
        low     = (packed & 0xF).to(self.dtype)
        high    = ((packed >> 4) & 0xF).to(self.dtype)
        w_uint4 = torch.stack([low, high], dim=-1).reshape(self.out_channels, -1)

        flat_in    = self.weight_shape[1] * self.weight_shape[2] * self.weight_shape[3]
        padded_in  = w_uint4.shape[1]
        num_groups = padded_in // self.group_size

        w_int4    = w_uint4 - 8.0
        w_grouped = w_int4.reshape(self.out_channels, num_groups, self.group_size)
        w_dequant = (w_grouped * self.scales.unsqueeze(-1)).reshape(self.out_channels, padded_in)

        return w_dequant[:, :flat_in].reshape(self.weight_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.conv2d(
            x.to(self.dtype),
            self.dequantize_weight(),
            self.bias_buf,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )

    def extra_repr(self) -> str:
        kH, kW = self.kernel_size
        return (f"in={self.in_channels}, out={self.out_channels}, "
                f"kernel=({kH},{kW}), group_size={self.group_size}, dtype={self.dtype}")


# ----------------------------------------------------------------------
# BatchNorm folding
# ----------------------------------------------------------------------

def fold_bn(model: nn.Module) -> nn.Module:
    """
    Fuse Conv2d + BatchNorm2d pairs anywhere in the model tree.

    Handles two patterns:
      - Ultralytics Conv block: child.conv (Conv2d) + child.bn (BatchNorm2d)
      - nn.Sequential with a Conv2d immediately followed by BatchNorm2d

    Must be called BEFORE quantize_int4 so that BN scale/bias is baked
    into the conv weights rather than applied on top of dequantized values.
    """
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    for name, child in list(model.named_children()):

        # Ultralytics Conv block
        if (hasattr(child, "conv") and isinstance(child.conv, nn.Conv2d)
                and hasattr(child, "bn") and isinstance(child.bn, nn.BatchNorm2d)):
            child.conv = fuse_conv_bn_eval(child.conv, child.bn)
            child.bn   = nn.Identity()
            print(f"  ⊕ BN folded into {name}.conv")
            fold_bn(child)

        # Sequential Conv2d → BatchNorm2d
        elif isinstance(child, nn.Sequential):
            new_layers = []
            i = 0
            while i < len(child):
                layer = child[i]
                if (isinstance(layer, nn.Conv2d)
                        and i + 1 < len(child)
                        and isinstance(child[i + 1], nn.BatchNorm2d)):
                    new_layers.append(fuse_conv_bn_eval(layer, child[i + 1]))
                    print(f"  ⊕ BN folded in {name}[{i}]")
                    i += 2
                else:
                    new_layers.append(layer)
                    i += 1
            setattr(model, name, nn.Sequential(*new_layers))
            fold_bn(getattr(model, name))

        else:
            fold_bn(child)

    return model


# ----------------------------------------------------------------------
# Model-level quantization
# ----------------------------------------------------------------------

def quantize_int4(
    model: nn.Module,
    group_size: int = 32,
    min_features: int = 16,
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """
    Recursively replace nn.Linear and nn.Conv2d with INT4 quantized equivalents.

    Defaults are tuned for YOLOv8:
      - group_size=32  : better accuracy on the many small layers in YOLOv8
      - min_features=16: quantize more layers than the VGG default of 64
    """
    for name, child in list(model.named_children()):

        if isinstance(child, nn.Linear):
            if child.in_features >= min_features and child.out_features >= min_features:
                setattr(model, name,
                    Int4WeightOnlyLinear.from_linear(child, group_size, dtype))
                print(f"  ✓ Linear  {name:30s} {child.in_features:5d} → {child.out_features}")
            else:
                print(f"  – Linear  {name:30s} skipped (too small)")

        elif isinstance(child, nn.Conv2d):
            flat_in = child.in_channels * child.kernel_size[0] * child.kernel_size[1]
            if child.out_channels >= min_features and flat_in >= min_features:
                setattr(model, name, Int4WeightOnlyConv2d(child, group_size, dtype))
                kH, kW = child.kernel_size
                print(f"  ✓ Conv2d  {name:30s} {child.in_channels}x({kH},{kW}) → {child.out_channels}")
            else:
                print(f"  – Conv2d  {name:30s} skipped (too small: flat_in={flat_in})")

        else:
            quantize_int4(child, group_size, min_features, dtype)

    return model


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------

def load_yolov8_int4_xpu(
    model_name: str = "yolov8s.pt",
    group_size: int = 32,
    min_features: int = 16,
) -> nn.Module:
    """
    Load a YOLOv8 model, fold BatchNorm, quantize to INT4, and move to XPU.

    Args:
        model_name:   Ultralytics weights file — yolov8n.pt, yolov8s.pt,
                      yolov8m.pt, yolov8l.pt, or yolov8x.pt.
        group_size:   Quantization group size. 32 suits YOLOv8's small layers.
        min_features: Skip layers whose effective input dim is below this.
    """
    if not torch.xpu.is_available():
        raise RuntimeError("Intel XPU not available.")

    print(f"XPU: {torch.xpu.get_device_name(0)}\n")

    print(f"Loading {model_name}...")
    model = YOLO(model_name).model.eval()

    print("\nFolding BatchNorm into Conv weights...")
    model = fold_bn(model)

    print(f"\nQuantizing to INT4 (group_size={group_size}, min_features={min_features})...")
    model = quantize_int4(model, group_size=group_size, min_features=min_features)

    print("\nMoving to XPU (BF16)...")
    model = model.to("xpu", dtype=torch.bfloat16)

    print("Warming up...")
    with torch.no_grad():
        dummy = torch.randn(1, 3, 640, 640, device="xpu", dtype=torch.bfloat16)
        model(dummy)
    torch.xpu.synchronize()

    print("Model ready.\n")
    return model


def run_inference(model: nn.Module) -> None:
    dummy = torch.randn(1, 3, 640, 640, device="xpu", dtype=torch.bfloat16)
    with torch.no_grad():
        out = model(dummy)
    first = out[0] if isinstance(out, (list, tuple)) else out
    print(f"Output — shape: {first.shape}, dtype: {first.dtype}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="YOLOv8 INT4 XPU loader")
    parser.add_argument("--variant", default="yolov8s.pt",
                        help="YOLOv8 weights (yolov8n.pt / s / m / l / x)")
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--min-features", type=int, default=16)
    args = parser.parse_args()

    model = load_yolov8_int4_xpu(
        model_name=args.variant,
        group_size=args.group_size,
        min_features=args.min_features,
    )
    run_inference(model)
