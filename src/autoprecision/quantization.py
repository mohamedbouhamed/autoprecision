"""Reference weight-only quantization for dense matrices."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class PackedLinear(nn.Module):
    """Frozen weights. Unpack on each call for numerical experiments."""

    def __init__(self, weight: Tensor, bits: int, group_size: int):
        super().__init__()
        if weight.ndim != 2 or not weight.numel() or not weight.is_floating_point():
            raise ValueError("expected a nonempty floating-point matrix")
        if bits not in (4, 8, 16) or group_size <= 0:
            raise ValueError("expected 4, 8 or 16 bits and a positive group size")
        self.bits = bits
        self.width = weight.shape[1]
        self.group_size = group_size
        w = weight.detach().float()
        if bits == 16:
            self.register_buffer("codes", w.half())
            return
        padded = F.pad(w, (0, -self.width % group_size))
        groups = padded.reshape(len(w), -1, group_size)
        limit = (1 << (bits - 1)) - 1
        scale = groups.abs().amax(-1, keepdim=True) / limit
        scale = torch.where(scale == 0, 1.0, scale)
        self.register_buffer("scale", scale)
        codes = (groups / scale).round().clamp(-limit, limit).to(torch.int8)
        self.register_buffer("codes", self._pack(codes))

    def _pack(self, codes: Tensor) -> Tensor:
        if self.bits == 4:
            flat = F.pad(codes.flatten(), (0, codes.numel() % 2))
            unsigned = (flat + 8).to(torch.uint8)
            codes = unsigned[::2] | (unsigned[1::2] << 4)
        return codes

    @property
    def nbytes(self) -> int:
        return sum(b.numel() * b.element_size() for b in self.buffers())

    def unpack(self) -> Tensor:
        if self.bits == 16:
            return self.codes.float()
        codes = self.codes
        if self.bits == 4:
            pairs = torch.stack((codes & 15, codes >> 4), dim=-1)
            n = self.scale.numel() * self.group_size
            codes = pairs.flatten()[:n].view(*self.scale.shape[:2], -1).float() - 8
        return (codes * self.scale).flatten(1)[:, : self.width]

    def forward(self, x: Tensor) -> Tensor:
        if hasattr(self, "channel_scale"):
            x = x / self.channel_scale.to(x.dtype)
        return F.linear(x, self.unpack().to(x.dtype))


@torch.no_grad()
def calibrate(
    weight: Tensor, x: Tensor, bits: int = 4, group_size: int = 128, steps: int = 20
) -> tuple[PackedLinear, float]:
    """Search AWQ channel scales. Set steps=0 for round-to-nearest."""
    if steps < 0 or x.ndim < 2 or not x.numel() or x.shape[-1] != weight.shape[-1]:
        raise ValueError("invalid calibration shape or step count")
    x, weight = x.flatten(0, -2).float(), weight.float()
    target = F.linear(x, weight)
    magnitude = x.abs().mean(0).clamp_min(1e-6)
    best = PackedLinear(weight, bits, group_size)
    error = F.mse_loss(best(x), target).item()
    if bits != 16:
        for i in range(1, steps + 1):
            scale = magnitude.pow(i / steps)
            candidate = PackedLinear(weight * scale, bits, group_size)
            candidate.register_buffer("channel_scale", scale)
            loss = F.mse_loss(candidate(x), target).item()
            if loss < error:
                best, error = candidate, loss
    return best, error


@torch.no_grad()
def gptq(
    weight: Tensor, x: Tensor, group_size: int = 64, damping: float = 0.01
) -> PackedLinear:
    """GPTQ reference variant. Fixed symmetric INT4 scales, natural column order."""
    layer = PackedLinear(weight, 4, group_size)
    if x.ndim < 2 or not x.numel() or x.shape[-1] != layer.width or damping <= 0:
        raise ValueError("invalid calibration shape or damping")
    x = x.flatten(0, -2).float()
    gram = x.T @ x / len(x)
    diagonal = gram.diagonal()
    diagonal.add_(damping * diagonal.mean().clamp_min(1e-12))
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(gram))
    upper = torch.linalg.cholesky(inverse, upper=True)
    w = weight.float().clone()
    codes = torch.zeros_like(w, dtype=torch.int8)
    for start in range(0, layer.width, group_size):
        end = min(start + group_size, layer.width)
        scale = layer.scale[:, start // group_size, 0]
        block = w[:, start:end].contiguous()
        errors = torch.empty_like(block)
        for j in range(end - start):
            i = start + j
            column = block[:, j]
            q = (column / scale).round().clamp(-7, 7)
            codes[:, i] = q
            err = (column - q * scale) / upper[i, i]
            errors[:, j] = err
            block[:, j + 1 :].addr_(err, upper[i, i + 1 : end], alpha=-1)
        # Propagate this group's errors to all later groups in one GEMM.
        if end < layer.width:
            w[:, end:].addmm_(errors, upper[start:end, end:], alpha=-1)
    layer.codes = layer._pack(F.pad(codes, (0, -layer.width % group_size)))
    return layer
