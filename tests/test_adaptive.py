import pytest
import torch
from torch import nn

from autoprecision import AdaptiveQuantizer, tensor_bytes
from autoprecision.adaptive import NativeLinear, parse_bytes


def test_budget():
    assert parse_bytes("2GB") == 2_000_000_000
    assert parse_bytes("1.5 MiB") == 1572864
    with pytest.raises(ValueError):
        parse_bytes("-1MB")
    with pytest.raises(RuntimeError):
        AdaptiveQuantizer(1).benchmark()


def test_transaction():
    model = nn.Module()
    model.mlp = nn.Sequential(
        nn.Linear(64, 64, bias=False), nn.Linear(64, 64, bias=False)
    )
    with pytest.raises(ValueError, match="minimum"):
        AdaptiveQuantizer(1).quantize(model)
    assert isinstance(model.mlp[0], nn.Linear)
    q = AdaptiveQuantizer(6656)
    assert q.quantize(model) is model
    assert sorted(q.plan.values()) == [4, 8]
    assert tensor_bytes(model) == 6656


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS only")
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("tokens", [1, 32])
def test_native(bits, tokens):
    torch.manual_seed(24)
    w = torch.randn(576, 1536).half() / 40
    x = torch.randn(1, tokens, 1536).half()
    native = NativeLinear(w.to("mps"), bits)
    g = w.float().reshape(576, -1, 64 if bits == 4 else 1536)
    limit = 7 if bits == 4 else 127
    s = (g.abs().amax(-1, keepdim=True) / limit).half()
    ref = ((g / s).round().clamp(-limit, limit) * s).reshape_as(w)
    actual = native(x.to("mps")).float().cpu()
    torch.testing.assert_close(actual, x.float() @ ref.T, atol=0.006, rtol=0.004)
