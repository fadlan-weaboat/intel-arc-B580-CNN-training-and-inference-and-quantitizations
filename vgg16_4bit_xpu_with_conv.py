import torch
import torch.nn as nn
import torchvision.models as models


class Int4WeightOnlyLinear(nn.Module):
    """
    Drop-in nn.Linear replacement with INT4 weight-only quantization.

    Weights are packed as UINT4 (2-per-byte) and dequantized to BF16 on the
    fly during the forward pass. Pure PyTorch ops — no CUDA, no Triton, no IPEX.

    Quantization scheme: symmetric per-group absmax
      - group_size=128 balances accuracy vs overhead (same default as bitsandbytes)
      - signed INT4 range [-8, 7], stored as UINT4 [0, 15] with a +8 offset
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        group_size: int = 128,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.dtype = dtype

        padded_in = self._padded(in_features, group_size)
        num_groups = padded_in // group_size

        # 2 INT4 packed per byte → padded_in // 2 uint8 columns
        self.register_buffer("weight_packed",
            torch.zeros(out_features, padded_in // 2, dtype=torch.uint8))
        self.register_buffer("scales",
            torch.ones(out_features, num_groups, dtype=dtype))
        self.register_buffer("bias_buf",
            torch.zeros(out_features, dtype=dtype) if bias else None)

    @staticmethod
    def _padded(n: int, group_size: int) -> int:
        """Round n up to the nearest multiple of group_size (always even)."""
        return ((n + group_size - 1) // group_size) * group_size

    # ------------------------------------------------------------------
    # Quantization
    # ------------------------------------------------------------------

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        group_size: int = 128,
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
        padded_in = Int4WeightOnlyLinear._padded(in_f, group_size)

        if padded_in != in_f:
            weight = torch.nn.functional.pad(weight, (0, padded_in - in_f))

        num_groups = padded_in // group_size

        # [out, num_groups, group_size]
        w_grouped = weight.reshape(out_f, num_groups, group_size)

        # Per-group symmetric scale: absmax / 7  (signed int4 max)
        scales = w_grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0

        # Quantize → int4 signed [-8, 7] → shift to uint4 [0, 15]
        w_uint4 = (w_grouped / scales).round().clamp(-8, 7).add(8).to(torch.uint8)

        # Flatten and pack: [out, padded_in] → [out, padded_in // 2]
        w_flat = w_uint4.reshape(out_f, padded_in)
        packed = w_flat[:, 0::2] | (w_flat[:, 1::2] << 4)

        return packed, scales.squeeze(-1).to(weight.dtype)

    # ------------------------------------------------------------------
    # Dequantization
    # ------------------------------------------------------------------

    def dequantize_weight(self) -> torch.Tensor:
        packed = self.weight_packed                         # [out, padded_in // 2]

        low  = (packed & 0xF).to(self.dtype)
        high = ((packed >> 4) & 0xF).to(self.dtype)

        # Interleave back to [out, padded_in]
        w_uint4 = torch.stack([low, high], dim=-1).reshape(self.out_features, -1)

        padded_in = w_uint4.shape[1]
        num_groups = padded_in // self.group_size

        w_int4    = w_uint4 - 8.0
        w_grouped = w_int4.reshape(self.out_features, num_groups, self.group_size)
        w_dequant = (w_grouped * self.scales.unsqueeze(-1)) \
                        .reshape(self.out_features, padded_in)

        return w_dequant[:, : self.in_features]

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(
            x.to(self.dtype),
            self.dequantize_weight(),
            self.bias_buf,
        )

    def extra_repr(self) -> str:
        return (f"in={self.in_features}, out={self.out_features}, "
                f"group_size={self.group_size}, dtype={self.dtype}")


# ----------------------------------------------------------------------
# Conv2d INT4
# ----------------------------------------------------------------------

class Int4WeightOnlyConv2d(nn.Module):
    """
    Drop-in nn.Conv2d replacement with INT4 weight-only quantization.

    The 4-D weight [out_ch, in_ch/groups, kH, kW] is flattened to 2-D for
    quantization (reusing Int4WeightOnlyLinear._quantize), then reshaped back
    to 4-D on every dequantize call. All conv hyperparameters (stride, padding,
    dilation, groups) are preserved so it is a transparent replacement.
    """

    def __init__(
        self,
        conv: nn.Conv2d,
        group_size: int = 128,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.dtype       = dtype
        self.group_size  = group_size
        self.weight_shape = conv.weight.shape           # [out, in/g, kH, kW]

        # Conv hyperparams
        self.in_channels  = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size  = conv.kernel_size
        self.stride       = conv.stride
        self.padding      = conv.padding
        self.dilation     = conv.dilation
        self.groups       = conv.groups

        # Flatten weight to 2-D: [out_ch, in_ch/g * kH * kW]
        w2d = conv.weight.detach().to(dtype).reshape(self.out_channels, -1)
        packed, scales = Int4WeightOnlyLinear._quantize(w2d, group_size)

        self.register_buffer("weight_packed", packed)
        self.register_buffer("scales", scales)

        if conv.bias is not None:
            self.register_buffer("bias_buf", conv.bias.detach().to(dtype))
        else:
            self.bias_buf = None

    # ------------------------------------------------------------------
    # Dequantization
    # ------------------------------------------------------------------

    def dequantize_weight(self) -> torch.Tensor:
        packed = self.weight_packed

        low  = (packed & 0xF).to(self.dtype)
        high = ((packed >> 4) & 0xF).to(self.dtype)

        w_uint4 = torch.stack([low, high], dim=-1).reshape(self.out_channels, -1)

        # Original flat input dim (before padding)
        flat_in   = self.weight_shape[1] * self.weight_shape[2] * self.weight_shape[3]
        padded_in = w_uint4.shape[1]
        num_groups = padded_in // self.group_size

        w_int4    = w_uint4 - 8.0
        w_grouped = w_int4.reshape(self.out_channels, num_groups, self.group_size)
        w_dequant = (w_grouped * self.scales.unsqueeze(-1)) \
                        .reshape(self.out_channels, padded_in)

        # Trim padding and restore 4-D shape
        return w_dequant[:, :flat_in].reshape(self.weight_shape)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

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
# Model-level quantization
# ----------------------------------------------------------------------

def quantize_int4(
    model: nn.Module,
    group_size: int = 128,
    min_features: int = 64,
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """
    Recursively replace nn.Linear and nn.Conv2d layers with their INT4
    weight-only quantized equivalents.

    Layers are skipped when their effective input dimension is smaller than
    min_features — quantizing tiny layers saves negligible memory but adds
    dequantization overhead on every forward pass.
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
            # Flatten the kernel dimensions to get the effective input size
            flat_in = child.in_channels * child.kernel_size[0] * child.kernel_size[1]
            if child.out_channels >= min_features and flat_in >= min_features:
                setattr(model, name,
                    Int4WeightOnlyConv2d(child, group_size, dtype))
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

def load_vgg16_int4_xpu(group_size: int = 128) -> nn.Module:
    if not torch.xpu.is_available():
        raise RuntimeError("Intel XPU not available.")

    print(f"XPU: {torch.xpu.get_device_name(0)}\n")

    model = models.vgg16(weights=models.VGG16_Weights.DEFAULT).eval()

    print("Quantizing linear and conv layers to INT4 (weight-only)...")
    model = quantize_int4(model, group_size=group_size)

    print("\nMoving to XPU (BF16)...")
    model = model.to("xpu", dtype=torch.bfloat16)

    print("Warming up...")
    with torch.no_grad():
        dummy = torch.randn(1, 3, 224, 224, device="xpu", dtype=torch.bfloat16)
        model(dummy)
    torch.xpu.synchronize()

    print("Model ready.\n")
    return model


def run_inference(model: nn.Module) -> None:
    dummy = torch.randn(1, 3, 224, 224, device="xpu", dtype=torch.bfloat16)
    with torch.no_grad():
        out = model(dummy)
    print(f"Output — shape: {out.shape}, dtype: {out.dtype}")


if __name__ == "__main__":
    model = load_vgg16_int4_xpu(group_size=128)
    run_inference(model)
