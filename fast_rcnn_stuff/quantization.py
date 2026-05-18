"""
quantization.py - INT4 helper functions for Faster R-CNN
=========================================================
Used by save_int4 and infer_int4. Not meant to be run directly.

Ports the YOLOv8 custom INT4 implementation to Faster R-CNN.
The same weight-only INT4 scheme applies:
  - Weights stored as packed UINT4 (2 per byte)
  - Dequantized to BF16 on the fly during forward()
  - Compute always happens in BF16
  - fold_bn() fuses BatchNorm into Conv before quantizing
"""

import torch
import torch.nn as nn


# ----------------------------------------------------------------------
# INT4 Linear
# ----------------------------------------------------------------------

class Int4WeightOnlyLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True,
                 group_size=32, dtype=torch.bfloat16):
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
    def _padded(n, group_size):
        return ((n + group_size - 1) // group_size) * group_size

    @classmethod
    def from_linear(cls, linear, group_size=32, dtype=torch.bfloat16):
        out_f, in_f = linear.weight.shape
        layer = cls(in_f, out_f, linear.bias is not None, group_size, dtype)
        layer.weight_packed, layer.scales = cls._quantize(
            linear.weight.detach().to(dtype), group_size)
        if linear.bias is not None:
            layer.bias_buf = linear.bias.detach().to(dtype)
        return layer

    @staticmethod
    def _quantize(weight, group_size):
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

    def dequantize_weight(self):
        packed  = self.weight_packed
        low     = (packed & 0xF).to(self.dtype)
        high    = ((packed >> 4) & 0xF).to(self.dtype)
        w_uint4 = torch.stack([low, high], dim=-1).reshape(self.out_features, -1)
        padded_in  = w_uint4.shape[1]
        num_groups = padded_in // self.group_size
        w_int4    = w_uint4 - 8.0
        w_grouped = w_int4.reshape(self.out_features, num_groups, self.group_size)
        w_dequant = (w_grouped * self.scales.unsqueeze(-1)).reshape(self.out_features, padded_in)
        return w_dequant[:, :self.in_features]

    def forward(self, x):
        return torch.nn.functional.linear(
            x.to(self.dtype), self.dequantize_weight(), self.bias_buf)


# ----------------------------------------------------------------------
# INT4 Conv2d
# ----------------------------------------------------------------------

class Int4WeightOnlyConv2d(nn.Module):
    def __init__(self, conv, group_size=32, dtype=torch.bfloat16):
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

    def dequantize_weight(self):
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

    def forward(self, x):
        return torch.nn.functional.conv2d(
            x.to(self.dtype), self.dequantize_weight(), self.bias_buf,
            self.stride, self.padding, self.dilation, self.groups)


# ----------------------------------------------------------------------
# BatchNorm folding
# ----------------------------------------------------------------------

def fold_bn(model: nn.Module) -> nn.Module:
    """
    Fuse Conv2d + BatchNorm2d pairs anywhere in the model tree.
    Must be called BEFORE quantize_int4.
    """
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    for name, child in list(model.named_children()):
        if (hasattr(child, "conv") and isinstance(child.conv, nn.Conv2d)
                and hasattr(child, "bn") and isinstance(child.bn, nn.BatchNorm2d)):
            child.conv = fuse_conv_bn_eval(child.conv, child.bn)
            child.bn   = nn.Identity()
            fold_bn(child)
        elif isinstance(child, nn.Sequential):
            new_layers = []
            i = 0
            while i < len(child):
                layer = child[i]
                if (isinstance(layer, nn.Conv2d)
                        and i + 1 < len(child)
                        and isinstance(child[i + 1], nn.BatchNorm2d)):
                    new_layers.append(fuse_conv_bn_eval(layer, child[i + 1]))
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

def quantize_int4(model: nn.Module, group_size=32, min_features=16,
                  dtype=torch.bfloat16) -> nn.Module:
    """
    Recursively replace nn.Linear and nn.Conv2d with INT4 equivalents.
    Same defaults as the YOLOv8 version.
    """
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear):
            if child.in_features >= min_features and child.out_features >= min_features:
                setattr(model, name,
                    Int4WeightOnlyLinear.from_linear(child, group_size, dtype))
                print(f"  v Linear  {name:40s} {child.in_features:5d} -> {child.out_features}")
            else:
                print(f"  - Linear  {name:40s} skipped (too small)")
        elif isinstance(child, nn.Conv2d):
            flat_in = child.in_channels * child.kernel_size[0] * child.kernel_size[1]
            if child.out_channels >= min_features and flat_in >= min_features:
                setattr(model, name, Int4WeightOnlyConv2d(child, group_size, dtype))
                kH, kW = child.kernel_size
                print(f"  v Conv2d  {name:40s} {child.in_channels}x({kH},{kW}) -> {child.out_channels}")
            else:
                print(f"  - Conv2d  {name:40s} skipped (too small)")
        else:
            quantize_int4(child, group_size, min_features, dtype)
    return model
