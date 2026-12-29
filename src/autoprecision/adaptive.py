"""In-place conversion of bias-free transformer MLPs for inference."""

import re
import time
from decimal import Decimal
from statistics import median

import torch
from torch import Tensor, nn

from .allocation import Option, allocate
from .quantization import PackedLinear


def parse_bytes(value: int | str) -> int:
    if type(value) is int and value > 0:
        return value
    match = re.fullmatch(
        r"(\d+(?:\.\d+)?)\s*([KMG]?B|[KMG]IB)", str(value).strip().upper()
    )
    if match:
        number, unit = match.groups()
        factor = 1024 if "I" in unit else 1000
        amount = int(Decimal(number) * factor ** "BKMG".index(unit[0]))
        if amount > 0:
            return amount
    raise ValueError("expected positive bytes or a size such as 2GB or 128MiB")


def tensor_bytes(module: nn.Module) -> int:
    return sum(
        t.numel() * t.element_size() for t in (*module.parameters(), *module.buffers())
    )


class NativeLinear(nn.Module):
    """MPS packed kernels. INT4 uses groups of 64, INT8 one scale per row."""

    def __init__(self, weight: Tensor, bits: int):
        super().__init__()
        rows, width = weight.shape
        if width % 64 or rows % 8 or weight.dtype != torch.float16:
            raise ValueError(
                "MPS requires FP16, input multiple of 64 and output multiple of 8"
            )
        self.bits = bits
        w = weight.detach().float()
        if bits == 4:
            groups = w.view(rows, -1, 64)
            scale = (groups.abs().amax(-1) / 7).clamp_min(1e-7).half()
            codes = (
                ((groups / scale[..., None]).round().clamp(-7, 7) + 8).byte().view_as(w)
            )
            packed = torch._convert_weight_to_int4pack(
                (codes[:, ::2] << 4) | codes[:, 1::2], 2
            )
            scale = (
                torch.stack((scale, torch.zeros_like(scale)), dim=-1)
                .transpose(0, 1)
                .contiguous()
            )
        else:
            scale = (w.abs().amax(1) / 127).clamp_min(1e-7).half()
            packed = (w / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        self.register_buffer("codes", packed)
        self.register_buffer("scale", scale)

    def forward(self, x: Tensor) -> Tensor:
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        if self.bits == 4:
            out = torch._weight_int4pack_mm(flat, self.codes, 64, self.scale)
        else:
            out = torch._weight_int8pack_mm(flat, self.codes, self.scale)
        return out.view(*x.shape[:-1], -1)


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def benchmark_decode(
    model: nn.Module, ids: Tensor, steps: int = 8, repeats: int = 3
) -> dict:
    """Cached batch-one decoding. Prefill and one warm-up are excluded."""
    if min(steps, repeats) < 1 or ids.ndim != 2 or ids.size(0) != 1 or ids.size(1) < 2:
        raise ValueError(
            "expected one sequence of at least two tokens and positive counts"
        )
    device = next(model.parameters()).device
    ids = ids.to(device)
    times = []
    for _ in range(repeats + 1):
        cache = model(input_ids=ids[:, :-1], use_cache=True).past_key_values
        token = ids[:, -1:]
        sync(device)
        start = time.perf_counter()
        for _ in range(steps):
            output = model(input_ids=token, past_key_values=cache, use_cache=True)
            cache = output.past_key_values
            token = output.logits[:, -1].argmax(-1, keepdim=True)
        sync(device)
        times.append((time.perf_counter() - start) / steps)
        del output, cache
    seconds = median(times[1:])
    return {
        "device": str(device),
        "tensor_bytes": tensor_bytes(model),
        "ms_per_token": 1000 * seconds,
        "tokens_per_second": 1 / seconds,
        "samples_ms": [1000 * t for t in times[1:]],
    }


class AdaptiveQuantizer:
    """Budget counts all unique model parameters and buffers, excluding runtime workspace."""

    def __init__(self, memory_budget: int | str):
        self.budget = parse_bytes(memory_budget)
        self.model = None
        self.plan: dict[str, int] = {}

    @torch.no_grad()
    def quantize(
        self, model: nn.Module, calibration_ids: Tensor | None = None
    ) -> nn.Module:
        layers = {
            k: m
            for k, m in model.named_modules()
            if ".mlp." in "." + k and isinstance(m, nn.Linear)
        }
        if not layers or any(m.bias is not None for m in layers.values()):
            raise ValueError("expected unquantized bias-free .mlp. linear layers")
        if len({id(m.weight) for m in layers.values()}) != len(layers):
            raise ValueError("shared MLP weights are unsupported")
        device = next(model.parameters()).device
        if any(p.device != device for p in model.parameters()):
            raise ValueError("expected a single-device model")
        fixed = tensor_bytes(model) - sum(tensor_bytes(m) for m in layers.values())
        model.eval()
        inputs = {}

        def capture(layer, args):
            inputs[layer] = args[0].detach()

        if calibration_ids is not None:
            hooks = [m.register_forward_pre_hook(capture) for m in layers.values()]
            try:
                model(input_ids=calibration_ids.to(device), use_cache=False)
            finally:
                for hook in hooks:
                    hook.remove()
        choices = []
        options = []
        for layer in layers.values():
            w = layer.weight
            pair = {}
            scores = []
            for bits in (4, 8):
                packed = (
                    NativeLinear(w, bits)
                    if device.type == "mps"
                    else PackedLinear(w, bits, 64)
                )
                if calibration_ids is not None:
                    x = inputs[layer]
                    error = (
                        (packed(x).float() - layer(x).float()).square().mean().item()
                    )
                else:
                    # Score weight reconstruction without storing an identity matrix.
                    ref = PackedLinear(
                        w.cpu(),
                        bits,
                        w.shape[1] if device.type == "mps" and bits == 8 else 64,
                    )
                    error = (ref.unpack() - w.cpu().float()).square().mean().item()
                pair[bits] = packed.eval()
                scores.append(Option(str(bits), tensor_bytes(packed), error))
            choices.append(pair)
            options.append(scores)
        minimum = fixed + sum(min(o.nbytes for o in pair) for pair in options)
        if self.budget < minimum:
            raise ValueError(f"budget too small, minimum {minimum} bytes")
        plan = allocate(options, self.budget - fixed)
        selected = {k: int(o.name) for k, o in zip(layers, plan, strict=True)}
        try:
            for (key, bits), pair in zip(selected.items(), choices, strict=True):
                parent, _, name = key.rpartition(".")
                setattr(model.get_submodule(parent), name, pair[bits])
            if tensor_bytes(model) > self.budget:
                raise ValueError("shared parameters prevent meeting the budget")
        except Exception:
            for key, original in layers.items():
                parent, _, name = key.rpartition(".")
                setattr(model.get_submodule(parent), name, original)
            raise
        self.model = model
        self.plan = selected
        self.ids = (
            calibration_ids[:1]
            if calibration_ids is not None
            else torch.zeros((1, 16), dtype=torch.long)
        )
        return model

    def benchmark(
        self, input_ids: Tensor | None = None, steps: int = 8, repeats: int = 3
    ) -> dict:
        if self.model is None:
            raise RuntimeError("call quantize first")
        return benchmark_decode(
            self.model, self.ids if input_ids is None else input_ids, steps, repeats
        )
