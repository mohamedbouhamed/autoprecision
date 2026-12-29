import pytest
import torch

from autoprecision import PackedLinear, gptq


def test_diagonal_gram_reproduces_rounding_with_padding():
    w = torch.randn(7, 11, generator=torch.Generator().manual_seed(2))
    expected = PackedLinear(w, 4, 5)
    actual = gptq(w, torch.eye(11), 5)
    torch.testing.assert_close(actual.unpack(), expected.unpack())
    assert actual.nbytes == expected.nbytes


def test_compensation_crosses_groups():
    w = torch.tensor([[1.0, 0.06, 0.06, 1.0]])
    x = torch.tensor([[0.0, 1.0, 1.0, 0.0]])
    target = x @ w.T
    baseline = PackedLinear(w, 4, 2)
    corrected = gptq(w, x, 2)
    assert (corrected(x) - target).abs() < (baseline(x) - target).abs()
    with pytest.raises(ValueError):
        gptq(w, x, damping=0)
